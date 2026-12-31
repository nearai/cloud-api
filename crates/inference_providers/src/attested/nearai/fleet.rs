//! `Fleet` — the per-provider routing state for NEAR-AI model-proxy
//! backends: the prefix-affinity and rotation-index mappings used to send a
//! completion and its later signature fetch to the *same* backend through
//! model-proxy's per-TCP L4 load balancer.
//!
//! Extracted from `Provider` so this routing state lives in one place.
//!
//! Backend addressing is index-addressed: model-proxy publishes a synthetic SNI
//! `<canonical>-i<N>.<base>` that routes a fresh TCP to backend `N %
//! healthy_count` deterministically (`rotation.rs`). Slot `i` of `index_clients`
//! is a pooled, attestation-verified H2 client pinned to backend `i`. We keep a
//! per-index TTFT EMA so we can steer prefix-affinity routing away from a
//! pathologically slow backend.

use super::prefix_router::PrefixRouter;
use super::Config;
use crate::rotation;
use crate::spki_verifier::{FingerprintState, SharedTlsRoots};
use crate::BackendVerifier;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tokio::time::Instant;

/// EMA smoothing for per-backend TTFT: fast warmup then stable.
const TTFT_EWMA_ALPHA_WARMUP: f64 = 0.5;
const TTFT_EWMA_ALPHA_STABLE: f64 = 0.1;
// `pub(super)` so the parent module's tests can drive a backend past warmup.
pub(super) const TTFT_WARMUP_SAMPLES: u32 = 8;
/// A backend is "slow" (steer away) when its EMA exceeds this multiple of the
/// fastest peer's EMA AND the absolute floor below.
const TTFT_SLOW_RATIO: f64 = 2.0;
const TTFT_SLOW_FLOOR_MS: f64 = 500.0;
/// Largest pool prompt estimate whose TTFT feeds the EMA (the `size:le8k`
/// bucket): an uncached prefill this size costs about the slow floor, so a
/// cache miss on a longer prompt cannot mark a healthy backend slow.
const TTFT_LEARN_MAX_PROMPT_TOKENS: u64 = 8_000;
/// A stat with no new sample for this long is discarded, as on a restart, so
/// a backend that steering stopped sending traffic to is tried again.
pub(super) const TTFT_STAT_TTL: Duration = Duration::from_secs(300);
/// Keep a small first-turn burst for a reusable prefix on its deterministic
/// primary before spilling overlapping requests to another backend. This
/// preserves a single cache copy for ordinary traffic while preventing one hot
/// prefix from monopolizing a replica. The counter is process-local and tracks
/// only live requests; it never stores message content.
const PREFIX_AFFINITY_BURST: u32 = 4;
/// Minimum interval between warnings for a stale or unknown pinned key.
const UNKNOWN_KEY_WARN_INTERVAL_MS: u64 = 60_000;

#[derive(Default, Clone, Copy)]
pub(super) struct BackendStat {
    pub(super) ttft_ewma_ms: f64,
    pub(super) samples: u32,
    /// When the last sample was folded in; `None` before the first.
    pub(super) last_sample: Option<Instant>,
}

impl BackendStat {
    fn is_stale(&self, now: Instant) -> bool {
        self.last_sample
            .is_some_and(|at| now.saturating_duration_since(at) >= TTFT_STAT_TTL)
    }
}

/// Whether a request's TTFT should feed the backend EMA. With no pool
/// estimate (`None`) every request still feeds it.
pub(super) fn learns_ttft(prompt_tokens: Option<u64>) -> bool {
    prompt_tokens.is_none_or(|tokens| tokens <= TTFT_LEARN_MAX_PROMPT_TOKENS)
}

/// Fold a freshly observed TTFT sample into a backend's EMA. Shared by the
/// `Fleet::record_ttft` method and the provider-internal `TtftProbe` stream
/// wrapper (which only holds a clone of the `backend_stats` Arc, not `&Fleet`).
pub(super) fn update_ema(stat: &mut BackendStat, ttft_ms: f64) {
    if ttft_ms <= 0.0 {
        return;
    }
    let now = Instant::now();
    // Folding into a stale EMA at the stable alpha would re-mark the backend
    // slow on its first new sample; warm it up again instead.
    if stat.is_stale(now) {
        *stat = BackendStat::default();
    }
    stat.last_sample = Some(now);
    let alpha = if stat.samples < TTFT_WARMUP_SAMPLES {
        TTFT_EWMA_ALPHA_WARMUP
    } else {
        TTFT_EWMA_ALPHA_STABLE
    };
    stat.ttft_ewma_ms = if stat.samples == 0 {
        ttft_ms
    } else {
        alpha * ttft_ms + (1.0 - alpha) * stat.ttft_ewma_ms
    };
    stat.samples = stat.samples.saturating_add(1);
}

/// Poison-tolerant lock: a panicked holder shouldn't wedge routing — we only
/// ever mutate small maps under it, so recovering the inner value is safe.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

type PrefixLoads = HashMap<u64, Vec<u32>>;

/// Outcome of resolving a pinned pubkey against the discovery key map.
pub(super) enum KeyGroup {
    /// No map yet, or a homogeneous fleet: route unrestricted, silently.
    Unrestricted,
    /// The map is populated but does not know this key: route unrestricted
    /// and warn because the client may be holding a stale attestation.
    UnknownKey,
    /// Route only to these indices.
    Indices(Vec<usize>),
}

impl KeyGroup {
    fn indices(&self) -> Option<&[usize]> {
        match self {
            Self::Unrestricted | Self::UnknownKey => None,
            Self::Indices(indices) => Some(indices),
        }
    }
}

/// Reservation for one live affinity-routed request. Releasing is RAII-based
/// so cancellation, errors, and dropped streams cannot leak routing load.
pub(super) struct RouteLease {
    route_key: u64,
    index: usize,
    prefix_loads: Arc<Mutex<PrefixLoads>>,
}

impl RouteLease {
    pub(super) fn index(&self) -> usize {
        self.index
    }

    pub(super) fn route_key(&self) -> u64 {
        self.route_key
    }
}

impl Drop for RouteLease {
    fn drop(&mut self) {
        let mut loads = lock(&self.prefix_loads);
        let remove = if let Some(counts) = loads.get_mut(&self.route_key) {
            if let Some(count) = counts.get_mut(self.index) {
                *count = count.saturating_sub(1);
            }
            counts.iter().all(|count| *count == 0)
        } else {
            false
        };
        if remove {
            loads.remove(&self.route_key);
        }
    }
}

pub(super) struct Fleet {
    /// request_hash → rotation index during streaming (before the chat_id is
    /// known). Universal completion→signature index map for the streaming path.
    pub(super) pending_rotation: Mutex<HashMap<String, u64>>,
    pub(super) pending_ephemeral_receipts:
        Mutex<HashMap<String, super::ephemeral::ReceiptAlgorithm>>,
    pub(super) ephemeral_receipts: Mutex<HashMap<String, super::ephemeral::ReceiptAlgorithm>>,
    /// chat_id → rotation index for the signature fetch path, so the signature
    /// is fetched from the same backend that served the completion.
    pub(super) signature_rotation: Mutex<HashMap<String, u64>>,
    /// Most recent healthy backend count reported by discovery; bounds the
    /// rotation-SNI fan-out. Read with `Relaxed` (best-effort).
    pub(super) last_backend_count: AtomicUsize,
    /// Version of `last_backend_count` against discovery pushes: advanced by
    /// every applied push and held while it writes, so a push read before a
    /// newer one is discarded (`apply_discovery_push`).
    pub(super) count_generation: Mutex<u64>,
    /// Pre-parsed rotation parts from the provider's base_url. `None` for URLs
    /// that don't fit the rotation scheme (one-label host, IP literal, …) — then
    /// rotation is a no-op and the canonical-SNI path is used.
    rotation_parts: Option<rotation::UrlParts>,
    /// Successful backend discovery confirms custom indexed routing.
    /// Keep this capability through later empty/unavailable discovery results.
    indexed_routing_discovered: AtomicBool,
    /// Stateless prefix/conversation router. Stable keys are reduced modulo the
    /// live backend count, so every Cloud API process agrees on first-turn
    /// prefix primaries and established-conversation homes.
    pub(super) prefix_router: Arc<PrefixRouter>,
    /// Lazily-filled (or eagerly pre-created in legacy mode) per-backend-index
    /// verified clients, each pinning a persistent H2 connection and its
    /// observed capabilities to one verified backend. Slot `i` pins
    /// `<canonical>-i<i>.<base>` (backend i). Sized to `rotation::MAX_FANOUT`.
    /// The provider fills/clears these slots via inline attestation; Fleet just
    /// owns the storage.
    pub(super) index_clients: Vec<Mutex<Option<crate::VerifiedBackendClient>>>,
    /// Per-index time of the last inline verification that failed the TLS
    /// channel-binding check. Such a failure repeats for the same backend, so
    /// the index is not verified again until the backoff has passed (see
    /// `get_or_verify_index_client`). Same length as `index_clients`.
    pub(super) channel_binding_failed_at: Vec<Mutex<Option<tokio::time::Instant>>>,
    /// Per-backend-index TTFT EMA for latency-aware steering. Index == rotation
    /// index. Arc so the stream-measurement wrapper can update it after the
    /// Fleet method returns. Sized to MAX_FANOUT.
    pub(super) backend_stats: Arc<Mutex<Vec<BackendStat>>>,
    /// Live request counts by routing key and backend index. Entries exist only
    /// while a request is in flight and contain no prompt or response content.
    prefix_loads: Arc<Mutex<PrefixLoads>>,
    /// Pubkey (lowercase hex) to rotation indices that can serve it, from the
    /// last discovery cycle. Empty means no restriction. A backend-count
    /// change clears this because the index-to-backend binding is then stale.
    backend_keys: Arc<RwLock<HashMap<String, Vec<usize>>>>,
    pub(super) ephemeral_lookups: std::sync::Mutex<super::ephemeral::EphemeralLookupState>,
    pub(super) ephemeral_lookup_slots: tokio::sync::Semaphore,
    pub(super) ephemeral_routes: RwLock<super::ephemeral::EphemeralRoutes>,
    /// Lowercased signing public keys confirmed across every live backend of a
    /// complete homogeneous discovery cycle. Empty until a complete cycle
    /// proves homogeneity, cleared on backend-count change or divergence.
    known_backend_keys: Arc<RwLock<HashSet<String>>>,
    /// Epoch-ms of the last `UnknownKey` warning, so a client stuck on a stale
    /// attestation cannot flood the log from the request hot path.
    last_unknown_key_warn_ms: AtomicU64,
    /// Once one public ephemeral report is in, how long the others still have.
    pub(super) public_collection_grace: std::time::Duration,
    /// Replaces the control timeout as the collection deadline; only tests set it.
    pub(super) collection_timeout_override: Option<std::time::Duration>,
    /// Provider config (base_url, api_key, timeouts).
    pub(super) config: Config,
    /// General-purpose client for non-completion requests (attestation, models).
    pub(super) client: Client,
    /// Reuse the native roots when building a fresh report-collection client.
    pub(super) tls_roots: SharedTlsRoots,
    /// Completion-timeout, non-pinned client used for the canonical fallback
    /// (cold-start / non-rotation) and when inline index verification exhausts
    /// retries (graceful degradation).
    pub(super) fallback_client: Client,
    /// Bounds concurrent inline verifications (thundering-herd guard).
    pub(super) verification_semaphore: Arc<Semaphore>,
    /// TLS fingerprint pin state shared by the general client + all index and
    /// rotation clients.
    pub(super) fingerprint_state: Arc<RwLock<FingerprintState>>,
    /// Builds verified clients for lazy index init (None in legacy/test mode).
    pub(super) backend_verifier: Option<Arc<dyn BackendVerifier>>,
    /// Verbatim-request capability observed on a single non-rotation backend
    /// (`rotation_parts.is_none()`): 0 = Unknown, 1 = Legacy, 2 = Supported.
    /// Never set for multi-backend load-balanced canonical URLs so mixed fleets
    /// cannot send verbatim headers to old nodes.
    pub(super) fallback_verbatim: std::sync::atomic::AtomicU8,
    /// Per-rotation-index verbatim-request capability observed from `/v1/models`,
    /// inline verification, or chat responses: 0 = Unknown, 1 = Legacy, 2 = Supported.
    pub(super) index_verbatim: Vec<std::sync::atomic::AtomicU8>,
}

const VERBATIM_UNKNOWN: u8 = 0;
const VERBATIM_LEGACY: u8 = 1;
const VERBATIM_SUPPORTED: u8 = 2;
/// `Legacy` known only from a hint; a later hint with the header may upgrade it.
const VERBATIM_HINT_LEGACY: u8 = 3;

fn decode_verbatim_support(raw: u8) -> crate::VerbatimRequestSupport {
    match raw {
        VERBATIM_LEGACY | VERBATIM_HINT_LEGACY => crate::VerbatimRequestSupport::Legacy,
        VERBATIM_SUPPORTED => crate::VerbatimRequestSupport::Supported,
        _ => crate::VerbatimRequestSupport::Unknown,
    }
}

fn encode_verbatim_support(supported: bool) -> u8 {
    if supported {
        VERBATIM_SUPPORTED
    } else {
        VERBATIM_LEGACY
    }
}

impl Fleet {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        rotation_parts: Option<rotation::UrlParts>,
        prefix_router: Arc<PrefixRouter>,
        index_clients: Vec<Mutex<Option<crate::VerifiedBackendClient>>>,
        config: Config,
        client: Client,
        tls_roots: SharedTlsRoots,
        fallback_client: Client,
        verification_semaphore: Arc<Semaphore>,
        fingerprint_state: Arc<RwLock<FingerprintState>>,
        backend_verifier: Option<Arc<dyn BackendVerifier>>,
    ) -> Self {
        let channel_binding_failed_at = index_clients.iter().map(|_| Mutex::new(None)).collect();
        let index_verbatim = index_clients
            .iter()
            .map(|_| std::sync::atomic::AtomicU8::new(VERBATIM_UNKNOWN))
            .collect();
        Self {
            pending_rotation: Mutex::new(HashMap::new()),
            pending_ephemeral_receipts: Mutex::new(HashMap::new()),
            ephemeral_receipts: Mutex::new(HashMap::new()),
            signature_rotation: Mutex::new(HashMap::new()),
            last_backend_count: AtomicUsize::new(0),
            count_generation: Mutex::new(0),
            rotation_parts,
            indexed_routing_discovered: AtomicBool::new(false),
            public_collection_grace: std::time::Duration::from_secs(2),
            collection_timeout_override: None,
            prefix_router,
            index_clients,
            channel_binding_failed_at,
            backend_stats: Arc::new(Mutex::new(vec![
                BackendStat::default();
                rotation::MAX_FANOUT
            ])),
            prefix_loads: Arc::new(Mutex::new(HashMap::new())),
            backend_keys: Arc::new(RwLock::new(HashMap::new())),
            ephemeral_routes: RwLock::new(HashMap::new()),
            ephemeral_lookups: std::sync::Mutex::new(Default::default()),
            ephemeral_lookup_slots: tokio::sync::Semaphore::new(4),
            known_backend_keys: Arc::new(RwLock::new(HashSet::new())),
            last_unknown_key_warn_ms: AtomicU64::new(0),
            config,
            client,
            tls_roots,
            fallback_client,
            verification_semaphore,
            fingerprint_state,
            backend_verifier,
            fallback_verbatim: std::sync::atomic::AtomicU8::new(VERBATIM_UNKNOWN),
            index_verbatim,
        }
    }

    pub(super) fn fallback_verbatim_support(&self) -> crate::VerbatimRequestSupport {
        if self.rotation_parts.is_none() {
            return decode_verbatim_support(self.fallback_verbatim.load(Ordering::Acquire));
        }
        let count = self.rotation_count();
        if count == 0 {
            return crate::VerbatimRequestSupport::Unknown;
        }
        // Per index, the per-response observation wins; the verification
        // snapshot is consulted only while nothing has been observed.
        let all_supported = (0..count).all(|i| match self.index_verbatim(i) {
            crate::VerbatimRequestSupport::Unknown => {
                self.index_clients.get(i).is_some_and(|slot| {
                    lock(slot)
                        .as_ref()
                        .is_some_and(crate::VerifiedBackendClient::supports_verbatim_request)
                })
            }
            observed => observed.is_supported(),
        });
        if all_supported {
            crate::VerbatimRequestSupport::Supported
        } else {
            crate::VerbatimRequestSupport::Unknown
        }
    }

    pub(super) fn observe_fallback_verbatim(&self, supported: bool) {
        if self.rotation_parts.is_none() {
            self.fallback_verbatim
                .store(encode_verbatim_support(supported), Ordering::Release);
        }
    }

    /// Hint from a response that may not come from the proxy that handles
    /// inference (for example `GET /v1/models` served statically by a front
    /// proxy). It changes only state no inference response has set: the header
    /// present upgrades `Unknown` or a hint's `Legacy` to `Supported`; absent sets
    /// `Unknown` to `Legacy`. Inference responses use `observe_*_verbatim`.
    fn hint_slot(slot: &std::sync::atomic::AtomicU8, supported: bool) {
        let (from, to): (&[u8], u8) = if supported {
            (
                &[VERBATIM_UNKNOWN, VERBATIM_HINT_LEGACY],
                VERBATIM_SUPPORTED,
            )
        } else {
            (&[VERBATIM_UNKNOWN], VERBATIM_HINT_LEGACY)
        };
        for &current in from {
            if slot
                .compare_exchange(current, to, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    pub(super) fn observe_fallback_verbatim_hint(&self, supported: bool) {
        if self.rotation_parts.is_none() {
            Self::hint_slot(&self.fallback_verbatim, supported);
        }
    }

    pub(super) fn observe_index_verbatim_hint(&self, index: usize, supported: bool) {
        if let Some(slot) = self.index_verbatim.get(index) {
            Self::hint_slot(slot, supported);
        }
    }

    pub(super) fn index_verbatim(&self, index: usize) -> crate::VerbatimRequestSupport {
        self.index_verbatim
            .get(index)
            .map(|slot| decode_verbatim_support(slot.load(Ordering::Acquire)))
            .unwrap_or(crate::VerbatimRequestSupport::Unknown)
    }

    pub(super) fn observe_index_verbatim(&self, index: usize, supported: bool) {
        if let Some(slot) = self.index_verbatim.get(index) {
            slot.store(encode_verbatim_support(supported), Ordering::Release);
        }
    }

    pub(super) fn clear_index_verbatim(&self, index: usize) {
        if let Some(slot) = self.index_verbatim.get(index) {
            slot.store(VERBATIM_UNKNOWN, Ordering::Release);
        }
    }

    /// Select the idle preferred backend for a request: deterministic
    /// prefix-affinity with preemptive latency steering away from a backend
    /// whose TTFT EMA is pathological. The live request path uses
    /// `acquire_index`, which starts here and adds bounded hot-prefix spillover.
    /// Returns `None` when rotation is unavailable (count==0 / no rotation
    /// parts), so the caller uses the canonical fallback path.
    ///
    /// Index↔backend stability: `<canonical>-iN` routes to backend `N % count`
    /// at model-proxy by SNI (independent of which TCP connection we use), so a
    /// pinned index is stable — and the completion→signature pin holds — only
    /// while the healthy count AND backend membership are unchanged. A count
    /// change resets clients + EMA (see `store_backend_count`); a same-count
    /// membership change (one backend drops as another recovers) can silently
    /// remap index `i`, so an in-flight signature pin can briefly resolve to the
    /// wrong backend and 404. That window is small (signatures are fetched
    /// within the caller's FINALIZE_TIMEOUT, ~seconds; topology changes are
    /// ~5-min discovery cadence) and degrades gracefully (the missing signature
    /// is logged, the completion still streams). This matches the pre-existing
    /// rotation-fallback behavior; it is not introduced by index-addressing.
    ///
    /// Reachability: the prefix or conversation router returns a deterministic
    /// `u64`. Reducing it modulo `count` makes every live backend index
    /// reachable as the stateless primary. Process-local state affects only
    /// temporary first-turn spillover while requests overlap.
    #[cfg(test)]
    pub(super) fn select_index(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
    ) -> Option<usize> {
        let count = self.rotation_count();
        if count == 0 {
            return None;
        }
        let key_group = self.resolve_key_group(pinned_pub_key, count);
        let route_key = self.route_key(messages);
        self.candidate_indices(route_key, count, key_group.indices())
            .into_iter()
            .next()
    }

    /// Reserve a backend for this request.
    ///
    /// Initial requests keep reusable-prefix affinity with bounded,
    /// key-decorrelated spillover. Once assistant or tool history is present,
    /// the stable first two messages select a conversation home instead. That
    /// allows at most one deterministic handoff after the first turn and keeps
    /// all later growing-history requests on the same backend.
    pub(super) fn acquire_index(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
    ) -> Option<RouteLease> {
        let count = self.rotation_count();
        if count == 0 {
            return None;
        }
        let key_group = self.resolve_key_group(pinned_pub_key, count);
        if matches!(key_group, KeyGroup::UnknownKey) {
            self.warn_unknown_key(pinned_pub_key);
        }
        let allowed = key_group.indices();
        let has_history = has_conversation_history(messages);
        let route_key = self.route_key(messages);
        if messages.is_empty() {
            let index = allowed
                .and_then(|group| group.first())
                .copied()
                .unwrap_or(0);
            return Some(self.reserve_index(route_key, index));
        }
        let candidates = self.candidate_indices(route_key, count, allowed);
        if has_history {
            return Some(self.reserve_index(route_key, candidates[0]));
        }
        Some(self.acquire_candidates(route_key, count, &candidates))
    }

    /// Independent decision requests have no chat prefix. Hash the original
    /// request key and use the same bounded spillover as first-turn chat.
    pub(super) fn acquire_systemone_index(
        &self,
        request_hash: &str,
        pinned_pub_key: Option<&str>,
    ) -> Option<RouteLease> {
        let digest = Sha256::digest(request_hash.as_bytes());
        let route_key =
            u64::from_be_bytes(digest[..8].try_into().expect("SHA-256 has eight bytes"));
        self.acquire_index_for_route_key(route_key, pinned_pub_key)
    }

    /// Reserve a backend for a chat request: session affinity for encrypted
    /// chat first. An optional wire-body hash spreads requests without
    /// messages or a session hint across the key group instead of piling onto
    /// index 0.
    pub(super) fn acquire_chat_index(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
        session_affinity: Option<&crate::AffinityKey>,
        empty_messages_hash: Option<&str>,
    ) -> Option<RouteLease> {
        if let Some(affinity) = session_affinity {
            self.acquire_index_for_route_key(affinity.legacy_route_key(), pinned_pub_key)
        } else if messages.is_empty() {
            match empty_messages_hash {
                Some(hash) => self.acquire_systemone_index(hash, pinned_pub_key),
                None => self.acquire_index(messages, pinned_pub_key),
            }
        } else {
            self.acquire_index(messages, pinned_pub_key)
        }
    }

    fn acquire_index_for_route_key(
        &self,
        route_key: u64,
        pinned_pub_key: Option<&str>,
    ) -> Option<RouteLease> {
        let count = self.rotation_count();
        if count == 0 {
            return None;
        }
        let key_group = self.resolve_key_group(pinned_pub_key, count);
        if matches!(key_group, KeyGroup::UnknownKey) {
            self.warn_unknown_key(pinned_pub_key);
        }
        let candidates = self.candidate_indices(route_key, count, key_group.indices());
        Some(self.acquire_candidates(route_key, count, &candidates))
    }

    fn acquire_candidates(&self, route_key: u64, count: usize, candidates: &[usize]) -> RouteLease {
        let mut loads = lock(&self.prefix_loads);
        let counts = loads.entry(route_key).or_insert_with(|| vec![0; count]);
        if counts.len() < count {
            counts.resize(count, 0);
        }
        let index = candidates
            .iter()
            .copied()
            .find(|index| counts[*index] < PREFIX_AFFINITY_BURST)
            .unwrap_or_else(|| {
                candidates
                    .iter()
                    .enumerate()
                    .min_by_key(|(rank, index)| (counts[**index], *rank))
                    .map(|(_, index)| *index)
                    .expect("rotation count is non-zero")
            });
        counts[index] = counts[index].saturating_add(1);
        drop(loads);
        RouteLease {
            route_key,
            index,
            prefix_loads: self.prefix_loads.clone(),
        }
    }

    /// Reserve an explicit fallback index for the same prefix key.
    pub(super) fn reserve_index(&self, route_key: u64, index: usize) -> RouteLease {
        let mut loads = lock(&self.prefix_loads);
        let counts = loads.entry(route_key).or_default();
        if counts.len() <= index {
            counts.resize(index + 1, 0);
        }
        counts[index] = counts[index].saturating_add(1);
        drop(loads);
        RouteLease {
            route_key,
            index,
            prefix_loads: self.prefix_loads.clone(),
        }
    }

    #[cfg(test)]
    pub(super) fn active_prefix_loads(&self) -> usize {
        lock(&self.prefix_loads).len()
    }

    #[cfg(test)]
    pub(super) fn prefix_load(&self, route_key: u64, index: usize) -> u32 {
        lock(&self.prefix_loads)
            .get(&route_key)
            .and_then(|counts| counts.get(index).copied())
            .unwrap_or(0)
    }

    pub(super) fn route_key(&self, messages: &[crate::ChatMessage]) -> u64 {
        if has_conversation_history(messages) {
            self.prefix_router.route_conversation(messages)
        } else {
            self.prefix_router.route(messages)
        }
    }

    pub(super) fn candidate_indices(
        &self,
        route_key: u64,
        count: usize,
        allowed: Option<&[usize]>,
    ) -> Vec<usize> {
        let (preferred, indices) = match allowed {
            Some(group) if !group.is_empty() => (
                group[(route_key % group.len() as u64) as usize],
                group.to_vec(),
            ),
            Some(_) | None => (
                (route_key % count as u64) as usize,
                (0..count).collect::<Vec<_>>(),
            ),
        };
        let stats = lock(&self.backend_stats);
        let now = Instant::now();
        // Warmed EMA for index `i`, or None if out of range, not yet warmed,
        // or stale. `.get()` keeps this panic-free regardless of how `count`
        // relates to the stats vec length (it is `MAX_FANOUT` by construction).
        let ema = |i: usize| -> Option<f64> {
            stats
                .get(i)
                .filter(|s| {
                    s.samples >= TTFT_WARMUP_SAMPLES && s.ttft_ewma_ms > 0.0 && !s.is_stale(now)
                })
                .map(|s| s.ttft_ewma_ms)
        };
        let min_warm = indices
            .iter()
            .copied()
            .filter_map(ema)
            .fold(f64::MAX, f64::min);
        let is_slow = |index: usize| {
            ema(index).is_some_and(|value| {
                value > TTFT_SLOW_FLOOR_MS
                    && min_warm.is_finite()
                    && value > TTFT_SLOW_RATIO * min_warm
            })
        };
        let mut candidates: Vec<usize> = indices
            .into_iter()
            .filter(|index| !is_slow(*index))
            .collect();
        // Preserve the modulo primary, but give each colliding routing key a
        // different deterministic spill order. A simple ring makes all keys
        // with the same primary pile onto the same secondary under pressure.
        candidates.sort_by_key(|index| {
            (
                *index != preferred,
                Reverse(route_index_score(route_key, *index)),
                *index,
            )
        });
        if candidates.is_empty() {
            candidates.push(preferred);
        } else if is_slow(preferred) {
            // Preserve the existing behavior: when the deterministic primary
            // is pathological, lead with the fastest warmed healthy backend.
            if let Some(fastest) = candidates.iter().copied().min_by(|a, b| {
                ema(*a)
                    .unwrap_or(f64::MAX)
                    .partial_cmp(&ema(*b).unwrap_or(f64::MAX))
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                candidates.retain(|index| *index != fastest);
                candidates.insert(0, fastest);
            }
        }
        candidates
    }

    /// Record an observed TTFT (ms) for a backend index into its EMA.
    ///
    /// The streaming hot path measures TTFT lazily via the `TtftProbe` stream
    /// wrapper (which updates the EMA through `update_ema` without `&Fleet`), so
    /// this synchronous helper is currently used only by the unit tests that
    /// seed per-index latencies; it stays as the canonical record entry point.
    #[allow(dead_code)]
    pub(super) fn record_ttft(&self, index: usize, ttft_ms: f64) {
        if ttft_ms <= 0.0 {
            return;
        }
        let mut stats = lock(&self.backend_stats);
        let Some(s) = stats.get_mut(index) else {
            return;
        };
        update_ema(s, ttft_ms);
    }

    /// Ordering of indices to try as fallback after `tried` returned 5xx,
    /// fastest-EMA first (unwarmed backends sorted last, stable by index).
    ///
    /// When the request carries a pinned model pubkey and discovery resolved a
    /// key group for it, candidates are restricted to that group: a backend
    /// outside the group holds a different KMS-root-derived keypair and would
    /// fail to decrypt, turning a retryable 5xx into a misleading
    /// `400 "Decryption failed"`. An exhausted group yields an empty list, and
    /// the caller then surfaces the original 5xx.
    /// Like [`Self::fallback_indices_for`], but when `strict_v4_pin` is true
    /// and a `pinned_pub_key` was supplied, never falls back to unrestricted
    /// indices unless the fleet is a verified homogeneous fleet holding that
    /// exact key.
    pub(super) fn fallback_indices_for_with_policy(
        &self,
        tried: usize,
        pinned_pub_key: Option<&str>,
        strict_v4_pin: bool,
    ) -> Vec<usize> {
        let count = self.rotation_count();
        let key_group = if strict_v4_pin {
            match pinned_pub_key {
                Some(pub_key) => self.key_group(pub_key, count),
                None => KeyGroup::Unrestricted,
            }
        } else {
            self.resolve_key_group(pinned_pub_key, count)
        };
        let mut idxs: Vec<usize> = match key_group {
            KeyGroup::Indices(indices) => indices
                .into_iter()
                .filter(|&index| index != tried)
                .collect(),
            KeyGroup::UnknownKey if strict_v4_pin => Vec::new(),
            KeyGroup::Unrestricted if strict_v4_pin => match pinned_pub_key {
                Some(pub_key) => {
                    let normalized = pub_key.to_lowercase();
                    let known = self
                        .known_backend_keys
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains(&normalized);
                    if known {
                        (0..count).filter(|&index| index != tried).collect()
                    } else {
                        Vec::new()
                    }
                }
                None => (0..count).filter(|&index| index != tried).collect(),
            },
            KeyGroup::Unrestricted | KeyGroup::UnknownKey => {
                (0..count).filter(|&index| index != tried).collect()
            }
        };
        let stats = lock(&self.backend_stats);
        idxs.sort_by(|&a, &b| {
            let key = |i: usize| {
                let s = stats[i];
                if s.samples >= TTFT_WARMUP_SAMPLES && s.ttft_ewma_ms > 0.0 {
                    (0u8, s.ttft_ewma_ms)
                } else {
                    (1u8, 0.0)
                }
            };
            key(a)
                .partial_cmp(&key(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idxs
    }

    pub(super) fn fallback_indices_for(
        &self,
        tried: usize,
        pinned_pub_key: Option<&str>,
    ) -> Vec<usize> {
        self.fallback_indices_for_with_policy(tried, pinned_pub_key, false)
    }

    /// Enforce strict model-key pinning for E2EE v4 requests on rotation-enabled
    /// fleets. Returns `Ok(())` when rotation is disabled (single-endpoint URL)
    /// or when at least one live backend matches `pinned_pub_key`.
    ///
    /// - Cold discovery (`rotation_count() == 0`, or both `backend_keys` and
    ///   `known_backend_keys` are empty): returns retryable 503 instead of
    ///   falling back to the unpinned load balancer.
    /// - Divergent fleet (`backend_keys` non-empty): requires a live index
    ///   `< count` for `pinned_pub_key`, else returns `NoPubKeyProvider`.
    /// - Homogeneous fleet (`backend_keys` empty, `known_backend_keys`
    ///   non-empty): requires `pinned_pub_key` in `known_backend_keys`, else
    ///   returns `NoPubKeyProvider`.
    pub(super) fn ensure_strict_v4_pin(
        &self,
        pinned_pub_key: Option<&str>,
    ) -> Result<(), crate::CompletionError> {
        if self.rotation_parts.is_none() {
            return Ok(());
        }
        let Some(pub_key) = pinned_pub_key else {
            return Ok(());
        };
        let count = self.rotation_count();
        if count == 0 {
            return Err(crate::CompletionError::HttpError {
                status_code: 503,
                message: "Backend encryption key mapping not yet available; retry shortly"
                    .to_string(),
                is_external: false,
            });
        }
        let normalized = pub_key.to_lowercase();
        let backend_keys = self.backend_keys.read().unwrap_or_else(|e| e.into_inner());
        if !backend_keys.is_empty() {
            let has_live_match = backend_keys
                .get(&normalized)
                .is_some_and(|indices| indices.iter().any(|&idx| idx < count));
            if !has_live_match {
                return Err(crate::CompletionError::NoPubKeyProvider(
                    "No live backend holds the requested E2EE v4 model key".to_string(),
                ));
            }
            return Ok(());
        }
        drop(backend_keys);

        let known_keys = self
            .known_backend_keys
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if known_keys.is_empty() {
            return Err(crate::CompletionError::HttpError {
                status_code: 503,
                message: "Backend encryption key mapping not yet available; retry shortly"
                    .to_string(),
                is_external: false,
            });
        }
        if !known_keys.contains(&normalized) {
            return Err(crate::CompletionError::NoPubKeyProvider(
                "No live backend holds the requested E2EE v4 model key".to_string(),
            ));
        }
        Ok(())
    }

    /// Number of rotation-SNI indices to fan out across, clamped to the
    /// fan-out cap. `0` when rotation is disabled (no rotation parts) or
    /// discovery hasn't reported a backend count yet — the signal to use the
    /// canonical fallback path.
    pub(super) fn rotation_count(&self) -> usize {
        if self.rotation_parts.is_none() {
            return 0;
        }
        self.backend_count().min(rotation::MAX_FANOUT)
    }

    /// Indexed collection is available on the built-in proxy domain,
    /// including cold start, or after discovery confirms a custom proxy.
    /// A multi-label hostname alone can also be a direct vLLM endpoint.
    pub(super) fn attestation_rotation_parts(&self) -> Option<&rotation::UrlParts> {
        self.rotation_parts.as_ref().filter(|parts| {
            parts.base == "completions.near.ai"
                || self.indexed_routing_discovered.load(Ordering::Relaxed)
        })
    }

    /// Build the absolute URL `https://<canonical>-i<index>.<base><path>` for a
    /// rotation attempt at the given backend index. `None` only when rotation
    /// parts are missing — callers should have filtered via `rotation_count()`.
    pub(super) fn rotation_url(&self, index: u64, path: &str) -> Option<String> {
        let parts = self.rotation_parts.as_ref()?;
        let mut url = rotation::rotation_base_url(parts, index)?;
        url.set_path(path);
        Some(url.to_string())
    }

    /// Promote the pre-chat_id mapping (keyed by request_hash) onto the
    /// chat_id, so `get_signature` reuses the same backend index. Empty chat_id
    /// (orphan-cleanup) drains the pending rotation entry without writing
    /// `signature_rotation`.
    // NB: these inherent helpers are deliberately named differently from the
    // `InferenceProvider` trait methods (pin_chat_connection / ...). The trait
    // impl forwards to these; distinct names make that delegation unambiguous
    // and rule out the accidental-self-recursion footgun that a same-named
    // inherent/trait pair invites (cf. the get_attestation_report fix).
    pub(super) fn pin_chat(&self, request_hash: &str, chat_id: &str) {
        if let Some(algorithm) = lock(&self.pending_ephemeral_receipts).remove(request_hash) {
            if !chat_id.is_empty() {
                lock(&self.ephemeral_receipts).insert(chat_id.to_string(), algorithm);
            }
        }
        if let Some(index) = lock(&self.pending_rotation).remove(request_hash) {
            if !chat_id.is_empty() {
                lock(&self.signature_rotation).insert(chat_id.to_string(), index);
            }
        }
    }

    pub(super) fn unpin_chat(&self, chat_id: &str) {
        lock(&self.ephemeral_receipts).remove(chat_id);
        lock(&self.signature_rotation).remove(chat_id);
    }

    pub(super) fn store_backend_count(&self, count: usize) {
        if count > 0 {
            self.indexed_routing_discovered
                .store(true, Ordering::Relaxed);
        }
        let prev = self.last_backend_count.swap(count, Ordering::Relaxed);
        if prev != count {
            // index↔backend binding via `-iN` is only stable while the healthy
            // count is stable; drop pinned clients + EMA so we re-verify and
            // re-measure against the new mapping.
            //
            // Only clear clients in verifier mode: there, a `None` slot is
            // lazily re-verified on next use. In legacy/test mode (no verifier)
            // the slots are eagerly pre-created and there is nothing to re-create
            // them — clearing would wedge the provider with "no backend verifier
            // configured". Those legacy clients aren't backend-pinned by
            // attestation anyway, so leaving them is correct.
            if self.backend_verifier.is_some() {
                for slot in &self.index_clients {
                    *lock(slot) = None;
                }
            }
            // Index `i` may now reach a different backend.
            for failed_at in &self.channel_binding_failed_at {
                *lock(failed_at) = None;
            }
            for slot in &self.index_verbatim {
                slot.store(VERBATIM_UNKNOWN, Ordering::Release);
            }
            let mut stats = lock(&self.backend_stats);
            for s in stats.iter_mut() {
                *s = BackendStat::default();
            }
            self.backend_keys
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.known_backend_keys
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.ephemeral_routes
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
    }

    pub(super) fn set_known_backend_keys(&self, keys: HashSet<String>) {
        let normalized: HashSet<String> = keys.into_iter().map(|k| k.to_lowercase()).collect();
        *self
            .known_backend_keys
            .write()
            .unwrap_or_else(|e| e.into_inner()) = normalized;
    }

    pub(super) fn set_backend_keys(&self, map: HashMap<String, Vec<usize>>) {
        let mut backend_keys = self.backend_keys.write().unwrap_or_else(|e| e.into_inner());
        if *backend_keys == map {
            return;
        }

        // Only clear clients in verifier mode: there, a `None` slot is
        // lazily re-verified on next use. In legacy/test mode (no verifier)
        // the slots are eagerly pre-created and there is nothing to re-create
        // them — clearing would wedge the provider with "no backend verifier
        // configured". Those legacy clients aren't backend-pinned by
        // attestation anyway, so leaving them is correct.
        if self.backend_verifier.is_some() {
            for slot in &self.index_clients {
                *lock(slot) = None;
            }
        }
        for slot in &self.index_verbatim {
            slot.store(VERBATIM_UNKNOWN, Ordering::Release);
        }
        let mut stats = lock(&self.backend_stats);
        for stat in stats.iter_mut() {
            *stat = BackendStat::default();
        }
        *backend_keys = map;
    }

    /// See `InferenceProvider::count_generation`.
    pub(super) fn current_count_generation(&self) -> u64 {
        *lock(&self.count_generation)
    }

    /// See `InferenceProvider::apply_discovery`. An
    /// incomplete cycle without observed divergence neither establishes
    /// homogeneous coverage (leaving cold or post-count-change fleets
    /// fail-closed) nor clears previously verified routing state at an
    /// unchanged backend count.
    pub(super) fn apply_discovery_push(&self, push: crate::DiscoveryPush) -> bool {
        let mut generation = lock(&self.count_generation);
        if push.generation != *generation {
            return false;
        }
        *generation += 1;
        self.store_backend_count(push.count);
        if !push.keys.is_empty() {
            self.set_backend_keys(push.keys);
            self.set_known_backend_keys(HashSet::new());
        } else if push.count == 0 {
            self.set_backend_keys(HashMap::new());
            self.set_known_backend_keys(HashSet::new());
        } else if push.complete {
            self.set_backend_keys(HashMap::new());
            self.set_known_backend_keys(push.known_keys);
        }
        true
    }

    /// Rate-limited warning for a pinned key that discovery does not know.
    fn warn_unknown_key(&self, pinned_pub_key: Option<&str>) {
        if self.should_warn_unknown_key(epoch_ms()) {
            let pub_key_prefix: String = pinned_pub_key
                .unwrap_or_default()
                .chars()
                .take(16)
                .collect();
            tracing::warn!(
                pub_key_prefix = %pub_key_prefix,
                "No backend key group found for pinned model public key; routing unrestricted"
            );
        }
    }

    pub(super) fn should_warn_unknown_key(&self, now_ms: u64) -> bool {
        let mut last_warn_ms = self.last_unknown_key_warn_ms.load(Ordering::Relaxed);
        loop {
            if last_warn_ms != 0
                && now_ms.saturating_sub(last_warn_ms) < UNKNOWN_KEY_WARN_INTERVAL_MS
            {
                return false;
            }
            match self.last_unknown_key_warn_ms.compare_exchange(
                last_warn_ms,
                now_ms,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(observed) => last_warn_ms = observed,
            }
        }
    }

    fn resolve_key_group(&self, pinned_pub_key: Option<&str>, count: usize) -> KeyGroup {
        match pinned_pub_key.filter(|_| key_affinity_enabled()) {
            Some(pub_key) => self.key_group(pub_key, count),
            None => KeyGroup::Unrestricted,
        }
    }

    /// Return the routing policy for `pub_key`, bounded by the live count.
    pub(super) fn key_group(&self, pub_key: &str, count: usize) -> KeyGroup {
        let backend_keys = self.backend_keys.read().unwrap_or_else(|e| e.into_inner());
        if backend_keys.is_empty() {
            return KeyGroup::Unrestricted;
        }
        let normalized = pub_key.to_lowercase();
        let Some(group) = backend_keys.get(&normalized) else {
            return KeyGroup::UnknownKey;
        };
        let filtered: Vec<usize> = group
            .iter()
            .copied()
            .filter(|index| *index < count)
            .collect();
        if filtered.is_empty() {
            KeyGroup::UnknownKey
        } else {
            KeyGroup::Indices(filtered)
        }
    }

    /// Latest healthy backend count (best-effort, `Relaxed`).
    pub(super) fn backend_count(&self) -> usize {
        self.last_backend_count.load(Ordering::Relaxed)
    }
}

fn has_conversation_history(messages: &[crate::ChatMessage]) -> bool {
    messages.iter().skip(1).any(|message| {
        matches!(
            message.role,
            crate::MessageRole::Assistant | crate::MessageRole::Tool
        )
    })
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            elapsed
                .as_secs()
                .saturating_mul(1_000)
                .saturating_add(u64::from(elapsed.subsec_millis()))
        })
}

fn route_index_score(route_key: u64, index: usize) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(route_key.to_be_bytes());
    hasher.update((index as u64).to_be_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes(
        digest[..8]
            .try_into()
            .expect("SHA-256 digest always contains eight bytes"),
    )
}

pub(super) fn key_affinity_value_enabled(value: Option<&str>) -> bool {
    !matches!(value, Some("0" | "false" | "FALSE"))
}

/// Set `E2EE_BACKEND_KEY_AFFINITY=0` (or `false`) to disable pubkey-to-backend
/// affinity and restore pre-change routing. Default: enabled.
fn key_affinity_enabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| {
        let value = std::env::var("E2EE_BACKEND_KEY_AFFINITY").ok();
        key_affinity_value_enabled(value.as_deref())
    })
}
