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

use super::placement_report::{latency_tags, report_decision, PlacementRequest};
use super::prefix_router::PrefixRouter;
use super::Config;
use crate::placement_io::{
    PlacementHandles, RoutedAck, Write, METRIC_DURATION_MS, METRIC_ITL_MS, METRIC_TTFT_MS,
};
use crate::rotation;
use crate::spki_verifier::{FingerprintState, SharedTlsRoots};
use crate::BackendHosts;
use crate::BackendVerifier;
use arc_swap::{ArcSwap, ArcSwapOption};
use placement::consts::{FRESH_MAX_MS, MAX_FUTURE_SKEW_MS};
use placement::decision::{Decision, DecisionRecord, LegacyReason, PlaceInput};
use placement::score::{unseen_by_read, OwnRouted, Pending};
use placement::snapshot::Snapshot;
use placement::SlotId;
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

/// One request this node placed on a slot: its tokens, and when Valkey
/// acknowledged its routed-count write (unset while queued, or if dropped).
struct LedgerEntry {
    tok: u64,
    ack: RoutedAck,
}

/// This node's placed requests per replica slot, keyed by unix second.
type PlacementLedger = HashMap<u64, HashMap<SlotId, Vec<LedgerEntry>>>;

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
    /// The replica slot (host and replica index) placement chose on the
    /// backend at `index`; `None` for a legacy lease, which leaves the
    /// replica to the proxy.
    placed: Option<SlotId>,
    /// Where and how to record this request's stream latency; set only for
    /// requests on a Fleet whose hosts publish, while placement is installed.
    latency: Option<LeaseLatency>,
    prefix_loads: Arc<Mutex<PrefixLoads>>,
}

/// Timeout for one fast healthy-count read (`Fleet::poll_count`).
const COUNT_POLL_TIMEOUT: Duration = Duration::from_secs(3);

/// Stream-latency reporting for one request: the placement metrics sink,
/// the request's static `strategy`/`selection`/`size` tags and its model tag.
struct LeaseLatency {
    handles: Arc<PlacementHandles>,
    tags: [&'static str; 3],
    model_tag: String,
}

impl LeaseLatency {
    fn new(
        handles: &Arc<PlacementHandles>,
        tags: [&'static str; 3],
        request: &PlacementRequest,
    ) -> Self {
        Self {
            handles: handles.clone(),
            tags,
            model_tag: request.model_tag.clone(),
        }
    }

    fn record(&self, name: &str, ms: f64) {
        let [strategy, selection, size] = self.tags;
        self.handles.io.metrics().record_histogram(
            name,
            ms,
            &[strategy, selection, size, &self.model_tag],
        );
    }
}

/// Mean inter-token latency of a stream: `span_ms`, from its first to its
/// last token chunk, spread over the gaps between its `chunks` token chunks.
/// `None` below 2 chunks, where there is no gap to measure.
pub(super) fn mean_itl_ms(span_ms: f64, chunks: u64) -> Option<f64> {
    (chunks >= 2).then(|| span_ms.max(0.0) / (chunks - 1) as f64)
}

impl RouteLease {
    /// Records request-sent to first streamed chunk.
    pub(super) fn record_ttft_ms(&self, ms: f64) {
        if let Some(latency) = &self.latency {
            latency.record(METRIC_TTFT_MS, ms);
        }
    }

    /// Records request-sent to end of stream.
    pub(super) fn record_duration_ms(&self, ms: f64) {
        if let Some(latency) = &self.latency {
            latency.record(METRIC_DURATION_MS, ms);
        }
    }

    /// Records the stream's mean inter-token latency ([`mean_itl_ms`]).
    pub(super) fn record_itl_ms(&self, ms: f64) {
        if let Some(latency) = &self.latency {
            latency.record(METRIC_ITL_MS, ms);
        }
    }

    pub(super) fn index(&self) -> usize {
        self.index
    }

    /// The placed replica index, sent upstream as the replica hint.
    pub(super) fn replica(&self) -> Option<u32> {
        self.placed.as_ref().map(|slot| slot.replica)
    }

    /// The placed replica's host id, sent upstream with the replica hint.
    pub(super) fn replica_host(&self) -> Option<&str> {
        self.placed.as_ref().map(|slot| slot.host.as_str())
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
    /// every applied push and every count change the fast poll stores, and
    /// held while either writes, so a push read before a newer count is
    /// discarded (`apply_discovery_push`).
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
    // One observed ephemeral key per index and signing algorithm.
    pub(super) ephemeral_routes:
        RwLock<HashMap<(Option<usize>, super::ephemeral::ReceiptAlgorithm), String>>,
    /// Lowercased signing public keys confirmed across every live backend of a
    /// complete homogeneous discovery cycle. Empty until a complete cycle
    /// proves homogeneity, cleared on backend-count change or divergence.
    known_backend_keys: Arc<RwLock<HashSet<String>>>,
    /// Verified host map from the last discovery cycle (host_id -> backend
    /// index, plus attested keys); empty until the first cycle. Rebuilt
    /// wholesale each cycle. The placement hook maps a placed host to its
    /// index through this map. Every update is mirrored into the installed
    /// `PlacementHandles::hosts`, the map the Valkey reader verifies frames
    /// against.
    backend_hosts: Arc<ArcSwap<BackendHosts>>,
    /// Smart-placement handles; `None` (every request on the legacy path)
    /// until `set_placement`. Lock-free on the hot path.
    placement: ArcSwapOption<PlacementHandles>,
    /// This node's own placed requests per replica slot, bucketed by unix
    /// second. Only the current and previous second are kept, the same
    /// window the Valkey routed hash covers. Held from reading it into `place()` to
    /// reserving the chosen host (see `try_place`), never across an await.
    placement_ledger: Mutex<PlacementLedger>,
    /// Epoch-ms of the last `UnknownKey` warning, so a client stuck on a stale
    /// attestation cannot flood the log from the request hot path.
    last_unknown_key_warn_ms: AtomicU64,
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
            backend_hosts: Arc::new(ArcSwap::from_pointee(BackendHosts::default())),
            placement: ArcSwapOption::empty(),
            placement_ledger: Mutex::new(HashMap::new()),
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
            placed: None,
            latency: None,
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
            placed: None,
            latency: None,
            prefix_loads: self.prefix_loads.clone(),
        }
    }

    #[cfg(test)]
    pub(super) fn active_prefix_loads(&self) -> usize {
        lock(&self.prefix_loads).len()
    }

    fn route_key(&self, messages: &[crate::ChatMessage]) -> u64 {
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

    pub(super) fn set_backend_hosts(&self, hosts: BackendHosts) {
        let hosts = Arc::new(hosts);
        self.backend_hosts.store(hosts.clone());
        if let Some(handles) = self.placement.load().as_ref() {
            handles.hosts.store(hosts);
        }
    }

    /// Install smart placement. The current host map is copied into
    /// `handles.hosts` so a map pushed before installation is not lost.
    ///
    /// Each handle set belongs to exactly one Fleet (its hosts `ArcSwap` must
    /// have one writer). Installing handles already installed elsewhere is a
    /// wiring bug: it is refused (this Fleet stays on the legacy path).
    /// The installed placer's tier, if placement is installed.
    pub(super) fn placement_tier(&self) -> Option<placement::policy::Tier> {
        self.placement
            .load()
            .as_ref()
            .map(|handles| handles.placer.tier())
    }

    pub(super) fn set_placement(&self, handles: PlacementHandles) {
        if !handles.io.claim_install() {
            tracing::warn!(
                error_kind = "already_installed",
                "Placement handles refused; this provider stays on the legacy path"
            );
            debug_assert!(
                false,
                "placement handles already installed on another Fleet"
            );
            return;
        }
        let handles = Arc::new(handles);
        // Seed the reader's map before publishing, then re-seed after: this
        // closes a check-then-act race with a concurrent `set_backend_hosts`.
        // If that call's newest map lands in `self.backend_hosts` (and, since
        // `self.placement` isn't populated yet, is not mirrored into
        // `handles.hosts`) strictly between the check above and a single
        // post-publish copy, the single copy could overwrite the fresh map
        // with a stale snapshot taken before it. Seeding twice means any
        // push that isn't picked up by the pre-publish copy is guaranteed to
        // be picked up by the post-publish one, since `set_backend_hosts`
        // itself starts mirroring into `handles.hosts` the moment
        // `self.placement` is populated by the `store` below.
        if !Arc::ptr_eq(&handles.hosts, &self.backend_hosts) {
            handles.hosts.store(self.backend_hosts.load_full());
        }
        self.placement.store(Some(handles.clone()));
        if !Arc::ptr_eq(&handles.hosts, &self.backend_hosts) {
            handles.hosts.store(self.backend_hosts.load_full());
        }
    }

    /// Place a request on a replica slot, or fall through to `acquire_index`
    /// unchanged (`Ok(None)` there means rotation is unavailable: the
    /// canonical path). Every model is eligible. Placement is skipped
    /// entirely (no decision, log or metric) when it is not installed,
    /// rotation is unavailable, or no host behind this Fleet has ever
    /// published (no attested replica-report key). Published hosts whose
    /// state is unavailable are a real outage and still count as `Legacy`
    /// (`no_state`). A `Legacy` decision, an incomplete host map or
    /// snapshot, an unmapped host, or a host outside the pinned E2EE key
    /// group all run the existing path.
    #[cfg(test)]
    pub(super) fn acquire_index_placed(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
        request: &PlacementRequest,
    ) -> Option<RouteLease> {
        self.acquire_index_placed_with_hash(messages, pinned_pub_key, request, None)
    }

    /// After placement falls back, prefer session affinity for encrypted chat.
    /// An optional wire-body hash spreads requests without messages or a
    /// session hint across the key group instead of piling onto index 0.
    pub(super) fn acquire_index_placed_with_hash(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
        request: &PlacementRequest,
        empty_messages_hash: Option<&str>,
    ) -> Option<RouteLease> {
        if let Some(lease) = self.try_place(messages, pinned_pub_key, request, None) {
            return Some(lease);
        }
        let mut lease = if let Some(affinity) = &request.legacy_session_affinity {
            self.acquire_index_for_route_key(affinity.legacy_route_key(), pinned_pub_key)
        } else if messages.is_empty() {
            match empty_messages_hash {
                Some(hash) => self.acquire_systemone_index(hash, pinned_pub_key),
                None => self.acquire_index(messages, pinned_pub_key),
            }
        } else {
            self.acquire_index(messages, pinned_pub_key)
        };
        // A request placement did not place on a Fleet whose hosts
        // have published: its latency is still recorded, as
        // `legacy`, so the two paths compare. A Fleet no host of
        // which has ever published records nothing, so models
        // placement never sees stay out of the comparison.
        if let Some(lease) = lease.as_mut() {
            if let Some(handles) = self.placement.load().as_ref() {
                if handles.any_host_publishes() {
                    lease.latency = Some(LeaseLatency::new(
                        handles,
                        latency_tags(None, request.size),
                        request,
                    ));
                }
            }
        }
        lease
    }

    pub(super) fn reserve_ephemeral_index(
        &self,
        index: usize,
        messages: &[crate::ChatMessage],
        request: &PlacementRequest,
    ) -> RouteLease {
        if let Some(lease) = self.try_place(messages, None, request, Some(index)) {
            return lease;
        }

        let mut lease = self.reserve_index(self.route_key(messages), index);
        if let Some(handles) = self.placement.load().as_ref() {
            if handles.any_host_publishes() {
                lease.latency = Some(LeaseLatency::new(
                    handles,
                    latency_tags(None, request.size),
                    request,
                ));
            }
        }
        lease
    }

    fn try_place(
        &self,
        messages: &[crate::ChatMessage],
        pinned_pub_key: Option<&str>,
        request: &PlacementRequest,
        required_index: Option<usize>,
    ) -> Option<RouteLease> {
        let guard = self.placement.load();
        let handles = guard.as_ref()?;
        // No host behind this Fleet has ever published: nothing to place,
        // and nothing to report (see `acquire_index_placed`).
        if !handles.any_host_publishes() {
            return None;
        }
        let count = self.rotation_count();
        if count == 0 {
            return None;
        }
        let now_ms = epoch_ms();
        let now_s = now_ms / 1_000;
        let input = PlaceInput {
            model: request.model.clone(),
            // The pool's typed placement context: placement never
            // re-estimates the request size.
            prompt_tokens: request.prompt_tokens,
            prefill_heavy: request.prefill_heavy,
            priority: request.priority,
            affinity: request.affinity.clone(),
            affinity_source: request.affinity_source,
            now_ms,
        };
        let key_group = self.resolve_key_group(pinned_pub_key, count);

        // `snapshot` and `host_map_incomplete` are read-only against
        // lock-free state (an `ArcSwap` load and this Fleet's own backend
        // map), independent of the placement ledger, so both are computed
        // before taking the ledger lock below.
        let full_snapshot = handles.io.snapshot.load();
        // A pinned key permits placement only among replicas on its own host.
        let restricted;
        let snapshot = if let Some(index) = required_index {
            restricted = Snapshot {
                built_ms: full_snapshot.built_ms,
                replicas: full_snapshot
                    .replicas
                    .iter()
                    .filter(|replica| self.index_for_host(&replica.slot.host, count) == Some(index))
                    .cloned()
                    .collect(),
                routed: full_snapshot.routed.clone(),
                routed_read_ms: full_snapshot.routed_read_ms,
                pins: full_snapshot.pins.clone(),
                disabled: full_snapshot.disabled,
                host_boots: full_snapshot.host_boots.clone(),
                host_reported_ms: full_snapshot.host_reported_ms.clone(),
            };
            &restricted
        } else {
            &**full_snapshot
        };
        let incomplete = self.host_map_incomplete(&full_snapshot);
        let host_stale = !incomplete && self.host_map_has_stale_host(snapshot, now_ms);

        // One critical section from reading this node's own pending load to
        // reserving the chosen host in it, so concurrent requests on this
        // node each see the others' reservations and do not herd onto the
        // same "least loaded" host. `place()` is synchronous and O(replicas),
        // and nothing here awaits, so holding the ledger lock across just
        // that path (mine_in -> place -> index_for_host -> ledger_add) is
        // cheap and is the only way to make concurrent requests on this node
        // observe each other's reservations. Logging and Valkey writes
        // happen after the lock is released.
        let placed = {
            let mut ledger = lock(&self.placement_ledger);
            let mine = mine_in(&ledger, now_s, snapshot);
            let decision = handles
                .placer
                .place(&input, snapshot, &mine, &mut rand::rng());
            match decision {
                // A busy/capped verdict is only as good as the picture it was
                // made on: on a partial or stale picture it is demoted with the
                // same precedence and tags a `Place` gets below.
                Decision::Legacy {
                    reason:
                        LegacyReason::CapacityFull | LegacyReason::LaneFull | LegacyReason::LongFull,
                    mut record,
                } if incomplete || self.host_map_stale() => {
                    // A host map built for another backend count is as
                    // partial a picture as an incomplete one.
                    demote(&mut record, LegacyReason::Incomplete);
                    Err(record)
                }
                Decision::Legacy {
                    reason:
                        LegacyReason::CapacityFull | LegacyReason::LaneFull | LegacyReason::LongFull,
                    mut record,
                } if host_stale => {
                    demote_as(&mut record, HOST_STALE_REASON);
                    Err(record)
                }
                Decision::Legacy { record, .. } => Err(record),
                Decision::Place { mut record, .. } if incomplete => {
                    demote(&mut record, LegacyReason::Incomplete);
                    Err(record)
                }
                Decision::Place { mut record, .. } if host_stale => {
                    demote_as(&mut record, HOST_STALE_REASON);
                    Err(record)
                }
                Decision::Place {
                    slot,
                    mut record,
                    pin_write,
                } => match self.index_for_host(&slot.host, count) {
                    None => {
                        demote(&mut record, LegacyReason::HostUnmapped);
                        Err(record)
                    }
                    Some(index) if required_index.is_some_and(|required| required != index) => {
                        demote(&mut record, LegacyReason::HostUnmapped);
                        Err(record)
                    }
                    Some(index)
                        if key_group
                            .indices()
                            .is_some_and(|group| !group.contains(&index)) =>
                    {
                        demote(&mut record, LegacyReason::KeyGroup);
                        Err(record)
                    }
                    Some(_index)
                        if pinned_pub_key.is_some()
                            && !matches!(key_group, KeyGroup::Indices(_))
                            && !self
                                .backend_keys
                                .read()
                                .unwrap_or_else(|e| e.into_inner())
                                .is_empty() =>
                    {
                        demote(&mut record, LegacyReason::KeyGroup);
                        Err(record)
                    }
                    Some(index) => {
                        let ack = ledger_add(&mut ledger, slot.clone(), input.prompt_tokens, now_s);
                        Ok((slot, index, record, pin_write, ack))
                    }
                },
            }
        };
        let (slot, index, record, pin_write, ack) = match placed {
            Ok(placed) => placed,
            Err(record) => {
                report_decision(handles, &record, request);
                return None;
            }
        };
        if matches!(key_group, KeyGroup::UnknownKey) {
            self.warn_unknown_key(pinned_pub_key);
        }

        let mut lease = self.reserve_index(self.route_key(messages), index);
        lease.placed = Some(slot.clone());
        lease.latency = Some(LeaseLatency::new(
            handles,
            latency_tags(Some(&record), request.size),
            request,
        ));
        handles.io.record(Write::Routed {
            slot,
            tok: input.prompt_tokens,
            sec: now_s,
            ack,
        });
        if let Some((pin_id, pin_slot)) = pin_write {
            // The pin carries its host's current boot, so every node ignores
            // it once that host reboots (its cache is then cold).
            let boot = snapshot.host_boots.get(&pin_slot.host).cloned();
            handles.io.record(Write::Pin {
                id_hex: pin_id.to_hex(),
                slot: pin_slot,
                at_ms: now_ms,
                boot,
            });
        }
        report_decision(handles, &record, request);
        Some(lease)
    }

    /// True when placing would starve hosts the placer cannot see: the host
    /// map covers fewer hosts than this Fleet has backends (a partial proxy
    /// rollout, or indices without a replica key), or a mapped host has no
    /// replica view in `snapshot` (e.g. a restarted proxy whose new key is
    /// not discovered yet). O(hosts + replicas); no allocation beyond one set.
    fn host_map_incomplete(&self, snapshot: &Snapshot) -> bool {
        let hosts = self.backend_hosts.load();
        if hosts.index_by_host.len() < self.backend_count() {
            return true;
        }
        let seen: HashSet<&str> = snapshot
            .replicas
            .iter()
            .map(|v| v.slot.host.as_str())
            .collect();
        hosts
            .index_by_host
            .keys()
            .any(|host| !seen.contains(host.as_str()))
    }

    /// True when a mapped host's latest frame is too old (a silent host) or
    /// too far from this node's clock (a skewed one, see
    /// `METRIC_FRAME_AGE_MS`) to be trusted: `now - reported_at_ms` beyond
    /// `FRESH_MAX_MS`, or ahead by more than `MAX_FUTURE_SKEW_MS`. Such a
    /// host would silently starve while the rest of the fleet places, so the
    /// Fleet routes legacy. A host that is merely booting publishes fresh
    /// frames whose replicas are not ready or not yet sampled; the normal
    /// per-replica rules exclude those and they do not count. A frame
    /// rejected as Future never reaches the snapshot: its host is missing
    /// and `host_map_incomplete` covers it.
    fn host_map_has_stale_host(&self, snapshot: &Snapshot, now_ms: u64) -> bool {
        let hosts = self.backend_hosts.load();
        snapshot
            .host_reported_ms
            .iter()
            .filter(|(host, _)| hosts.index_by_host.contains_key(host.as_str()))
            .any(|(_, reported)| {
                now_ms.saturating_sub(*reported) > FRESH_MAX_MS
                    || *reported > now_ms.saturating_add(MAX_FUTURE_SKEW_MS)
            })
    }

    /// See `InferenceProvider::poll_backend_count`. Only a Fleet with
    /// placement installed and a host that has published is polled: the
    /// count matters to placement's host map alone (discovery keeps the
    /// legacy rotation's count fresh). The count is capped like discovery's.
    pub(super) async fn poll_count(&self, client: &Client) -> crate::CountPoll {
        let publishing = self
            .placement
            .load()
            .as_ref()
            .is_some_and(|handles| handles.any_host_publishes());
        let Some(parts) = self.rotation_parts.as_ref().filter(|_| publishing) else {
            return crate::CountPoll::Skipped;
        };
        match rotation::fetch_backend_count(client, parts, COUNT_POLL_TIMEOUT).await {
            rotation::CountFetch::Ok(healthy) => {
                let new = healthy.min(rotation::MAX_FANOUT);
                let mut generation = lock(&self.count_generation);
                let old = self.backend_count();
                if new != old {
                    self.store_backend_count(new);
                    *generation += 1;
                    crate::CountPoll::Changed { old, new }
                } else if self.backend_hosts.load().count != new {
                    crate::CountPoll::HostMapStale
                } else {
                    crate::CountPoll::Unchanged
                }
            }
            rotation::CountFetch::NoneRegistered | rotation::CountFetch::Err(_) => {
                crate::CountPoll::Failed
            }
        }
    }

    /// See `InferenceProvider::count_generation`.
    pub(super) fn current_count_generation(&self) -> u64 {
        *lock(&self.count_generation)
    }

    /// See `InferenceProvider::apply_discovery`. A cycle that was not
    /// complete and saw no replica-report key keeps the last non-empty key
    /// registry, so a publishing model does not go silent over a discovery
    /// hiccup; a complete cycle that saw none clears it. Likewise, an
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
        let mut hosts = push.hosts;
        if hosts.keys.by_host.is_empty() && !push.complete {
            hosts.keys = self.backend_hosts.load().keys.clone();
        }
        self.set_backend_hosts(hosts);
        true
    }

    /// The verified host map discovery pushed last.
    #[cfg(test)]
    pub(super) fn backend_hosts(&self) -> Arc<BackendHosts> {
        self.backend_hosts.load_full()
    }

    /// True when the pushed host map was built for a different backend
    /// count than this Fleet's current one, so its bindings are stale.
    fn host_map_stale(&self) -> bool {
        self.backend_hosts.load().count != self.backend_count()
    }

    /// The backend index `host` is bound to, when the pushed host map was
    /// built for this Fleet's current backend count (otherwise the binding
    /// is stale) and the index is within the rotation fan-out.
    fn index_for_host(&self, host: &str, count: usize) -> Option<usize> {
        if self.host_map_stale() {
            return None;
        }
        let hosts = self.backend_hosts.load();
        hosts
            .index_by_host
            .get(host)
            .copied()
            .filter(|index| *index < count)
    }

    /// This node's own placed load per replica slot over `{now_s - 1, now_s}`
    /// that the installed snapshot's routed read cannot hold yet: what
    /// `try_place` passes to the placer as `mine`.
    #[cfg(test)]
    pub(super) fn placement_mine(&self, now_s: u64) -> HashMap<SlotId, Pending> {
        let snapshot: Arc<Snapshot> = self
            .placement
            .load()
            .as_ref()
            .map(|handles| handles.io.snapshot.load_full())
            .unwrap_or_default();
        mine_in(&lock(&self.placement_ledger), now_s, &snapshot)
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

/// This node's own placed load per replica slot over `{now_s - 1, now_s}`
/// that a snapshot whose routed read was issued at `routed_read_ms` cannot
/// hold yet: per slot, [`unseen_by_read`] of its ledger entries. A slot
/// whose every entry is already in `routed` is left out. Takes the whole
/// snapshot so `try_place` and its test accessor read `routed_read_ms` in
/// exactly one place.
fn mine_in(ledger: &PlacementLedger, now_s: u64, snapshot: &Snapshot) -> HashMap<SlotId, Pending> {
    let routed_read_ms = snapshot.routed_read_ms;
    let window = now_s.saturating_sub(1)..=now_s;
    let mut own: HashMap<&SlotId, Vec<OwnRouted>> = HashMap::new();
    for (_, slots) in ledger.iter().filter(|(sec, _)| window.contains(*sec)) {
        for (slot, entries) in slots {
            own.entry(slot)
                .or_default()
                .extend(entries.iter().map(|entry| OwnRouted {
                    pending: Pending {
                        req: 1,
                        tok: entry.tok,
                    },
                    acked_ms: entry.ack.acked_ms(),
                }));
        }
    }
    own.into_iter()
        .map(|(slot, entries)| (slot.clone(), unseen_by_read(&entries, routed_read_ms)))
        .filter(|(_, pending)| pending.req > 0 || pending.tok > 0)
        .collect()
}

/// Reserves one placed request of `tok` tokens on `slot` in second `now_s`,
/// dropping seconds that left the window (and with them the entries of any
/// slot that has since left its host's frame). Returns the entry's
/// acknowledgement handle, for its routed write.
fn ledger_add(ledger: &mut PlacementLedger, slot: SlotId, tok: u64, now_s: u64) -> RoutedAck {
    ledger.retain(|sec, _| sec.saturating_add(1) >= now_s);
    let ack = RoutedAck::default();
    ledger
        .entry(now_s)
        .or_default()
        .entry(slot)
        .or_default()
        .push(LedgerEntry {
            tok,
            ack: ack.clone(),
        });
    ack
}

/// The `reason` of a decision sent to the legacy path because a mapped host
/// has a stale or skewed frame (`host_map_has_stale_host`).
const HOST_STALE_REASON: &str = "host_stale";

/// Turns a `Place` record into the `Legacy` one the caller fell back with.
fn demote(record: &mut DecisionRecord, reason: LegacyReason) {
    demote_as(record, reason.as_str());
}

/// [`demote`] with a reason the placer itself never gives.
fn demote_as(record: &mut DecisionRecord, reason: &'static str) {
    record.outcome = "legacy";
    record.reason = Some(reason);
    record.strategy = None;
    record.selection = None;
    record.rank = None;
    // The candidate was rejected: nothing below may describe a slot this
    // request did not use, or `METRIC_CHOSEN_BACKLOG` ("chosen slot, per
    // placed request") samples a record that was never placed. `eligible`
    // and `excluded` are left as-is: they still describe the scoring that
    // was actually done. Matches the shape of a placer-built Legacy record.
    record.slot = None;
    record.replica = None;
    record.home = None;
    record.pinned = None;
    record.chosen_score = None;
    record.home_score = None;
    record.best_score = None;
    record.pending_req = 0;
    record.pending_tok = 0;
    record.chosen_backlog_tokens = None;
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

#[cfg(test)]
mod demote_tests {
    use super::*;
    use placement::decision::{AffinitySource, Placer};
    use placement::frame::{Lifecycle, Load, ReplicaState};
    use placement::policy::Tier;
    use placement::score::Pending;
    use placement::snapshot::ReplicaView;

    const NOW: u64 = 10_000_000;

    fn slot(host: &str, replica: u32) -> SlotId {
        SlotId {
            host: host.to_string(),
            replica,
        }
    }

    /// A fully populated `Place` record, as the placer builds it for a
    /// single ready replica with a prefill backlog.
    fn placed_record() -> DecisionRecord {
        let snapshot = Snapshot {
            built_ms: NOW,
            replicas: vec![ReplicaView {
                slot: slot("host-a", 1),
                state: ReplicaState {
                    index: 1,
                    engine_sampled_at_ms: Some(NOW),
                    lifecycle_state: Lifecycle::Ready,
                    engine_version: None,
                    limits: Default::default(),
                    load: Load {
                        running: Some(0),
                        queued: Some(0),
                        prefill_backlog_tokens: Some(1_234),
                        ..Load::default()
                    },
                    proxy_inflight: 0,
                },
            }],
            ..Snapshot::default()
        };
        let input = PlaceInput {
            model: "z-ai/glm-5.3-flash".to_string(),
            prompt_tokens: 10,
            prefill_heavy: false,
            priority: 0,
            affinity: None,
            affinity_source: AffinitySource::None,
            now_ms: NOW,
        };
        let pending = HashMap::from([(slot("host-a", 1), Pending { req: 1, tok: 42 })]);
        match Placer::new([1u8; 32], Tier::Base).place(
            &input,
            &snapshot,
            &pending,
            &mut rand::rng(),
        ) {
            Decision::Place { record, .. } => record,
            Decision::Legacy { .. } => {
                panic!("one ready replica places")
            }
        }
    }

    #[test]
    fn demote_clears_the_rejected_candidate_shape() {
        // Given: a fully populated `Place` decision, as if the placer had
        // chosen a slot, right before the caller demotes it to legacy.
        let mut record = placed_record();
        assert_eq!(record.slot.as_deref(), Some("host-a#1"));
        assert_eq!(record.replica, Some(1));
        assert!(record.strategy.is_some());
        assert_eq!(record.pending_tok, 42);
        assert_eq!(record.chosen_backlog_tokens, Some(1_234));

        // When: the caller falls back to the legacy path.
        demote(&mut record, LegacyReason::HostUnmapped);

        // Then: the record matches the shape of a placer-built `Legacy`
        // record — no slot, no backlog, nothing describing a candidate this
        // request never used.
        assert_eq!(record.outcome, "legacy");
        assert_eq!(record.reason, Some(LegacyReason::HostUnmapped.as_str()));
        assert_eq!(record.strategy, None);
        assert_eq!(record.selection, None);
        assert_eq!(record.pending_tok, 0);
        assert_eq!(record.rank, None);
        assert_eq!(record.slot, None);
        assert_eq!(record.replica, None);
        assert_eq!(record.home, None);
        assert_eq!(record.pinned, None);
        assert_eq!(record.chosen_score, None);
        assert_eq!(record.home_score, None);
        assert_eq!(record.best_score, None);
        assert_eq!(record.pending_req, 0);
        assert_eq!(record.chosen_backlog_tokens, None);
        // `eligible` and `excluded` are left untouched: they still describe
        // the scoring that was actually done.
        assert_eq!(record.eligible, 1);
    }

    #[test]
    fn ledger_is_per_replica() {
        // Given: placements on two replicas of one host, and on one of them
        // again in the next second.
        let mut ledger = PlacementLedger::new();
        ledger_add(&mut ledger, slot("host-a", 0), 100, 50);
        ledger_add(&mut ledger, slot("host-a", 1), 7, 50);
        ledger_add(&mut ledger, slot("host-a", 0), 20, 51);

        // Then: each replica keeps its own pending load over the window.
        let mine = mine_in(&ledger, 51, &Snapshot::default());
        assert_eq!(mine.len(), 2);
        let pending = |r| mine.get(&slot("host-a", r)).map(|p| (p.req, p.tok));
        assert_eq!(pending(0), Some((2, 120)));
        assert_eq!(pending(1), Some((1, 7)));

        // A later second drops what left the window, per replica.
        ledger_add(&mut ledger, slot("host-a", 1), 5, 53);
        let mine = mine_in(&ledger, 53, &Snapshot::default());
        assert_eq!(mine.len(), 1);
        assert_eq!(
            mine.get(&slot("host-a", 1)).map(|p| (p.req, p.tok)),
            Some((1, 5))
        );
    }
}
