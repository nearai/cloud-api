use super::*;
use crate::attestation::BackendAttestationVerifier;
use inference_providers::nearai;
use inference_providers::rotation;
use inference_providers::spki_verifier::{canonical_spki_fingerprint, peer_spki_fingerprint};

pub(super) fn record_backend_key_divergence(
    metrics: Option<&dyn crate::metrics::MetricsServiceTrait>,
    model_name: &str,
    outcome: &DiscoveryOutcome,
) {
    let identity_count = outcome.distinct_identities().len();
    for algo in outcome.divergent_algos() {
        let distinct_keys = outcome.distinct_key_count_for_algo(&algo);
        let key_prefixes = outcome.key_prefixes_for_algo(&algo);
        warn!(
            model = %model_name,
            algo = %algo,
            distinct_keys,
            distinct_identities = identity_count,
            key_prefixes = ?key_prefixes,
            "Backend signing-key divergence discovered"
        );
        if let Some(metrics) = metrics {
            let model_tag = format!("model:{model_name}");
            let algo_tag = format!("algo:{algo}");
            metrics.record_count(
                crate::metrics::consts::METRIC_BACKEND_KEY_DIVERGENCE,
                1,
                &[&model_tag, &algo_tag],
            );
        }
    }
}

/// Result of comparing the certificate a backend presented on the connection
/// that carried its attestation report with the TLS fingerprint that the
/// verified report attests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChannelBinding {
    /// The connection presented the attested key.
    Match,
    /// The connection presented a different key than the attested one.
    Mismatch,
    /// The verified report attests no TLS fingerprint.
    Unattested,
    /// The connection's peer certificate could not be read.
    Missing,
}

impl ChannelBinding {
    pub(super) fn check(observed: &Result<String, String>, attested: Option<&str>) -> Self {
        match (observed, attested) {
            (Err(_), _) => Self::Missing,
            (Ok(_), None) => Self::Unattested,
            (Ok(observed), Some(attested)) if *observed == canonical_spki_fingerprint(attested) => {
                Self::Match
            }
            (Ok(_), Some(_)) => Self::Mismatch,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Mismatch => "mismatch",
            Self::Unattested => "unattested",
            Self::Missing => "missing",
        }
    }
}

/// `path` tag values of [`record_channel_binding`].
const CHANNEL_BINDING_PATH_INLINE_VERIFY: &str = "inline_verify";

const CHANNEL_BINDING_PATH_DISCOVERY: &str = "discovery";

fn record_channel_binding(
    metrics: Option<&dyn crate::metrics::MetricsServiceTrait>,
    model_name: &str,
    path: &'static str,
    result: ChannelBinding,
) {
    if let Some(metrics) = metrics {
        let model_tag = format!("model:{model_name}");
        let path_tag = format!("path:{path}");
        let result_tag = format!("result:{}", result.as_str());
        metrics.record_count(
            crate::metrics::consts::METRIC_BACKEND_CHANNEL_BINDING,
            1,
            &[&model_tag, &path_tag, &result_tag],
        );
    }
}

/// Observed and attested fingerprints shortened for log lines and errors.
fn channel_binding_log_fields(
    observed: &Result<String, String>,
    attested: Option<&str>,
) -> (String, String) {
    let prefix = |fp: &str| fp.chars().take(16).collect::<String>();
    let observed = match observed {
        Ok(fp) => prefix(fp),
        Err(e) => format!("unavailable ({e})"),
    };
    let attested = attested.map(prefix).unwrap_or_else(|| "none".to_string());
    (observed, attested)
}

/// Result of an attestation-discovery pass against a model URL.
///
/// `discover_model` mutates the shared `fingerprint_state` as a side effect
/// (pinning verified fingerprints — additively on partial coverage, replacing
/// the set on complete coverage). This struct summarizes what happened for
/// the caller's logging and decision-making.
#[derive(Debug)]
pub(super) struct DiscoveryOutcome {
    /// Healthy backend count reported by `GET /backends/count` this cycle.
    /// `0` means we couldn't get a count (model-proxy unreachable, 404, etc.)
    /// — see `failure_reasons` for the category. `discover_model` returns
    /// without issuing any rotation calls in that case.
    pub(super) backend_count: usize,
    /// Number of discovery HTTP calls that returned a response.
    pub(super) successful_calls: usize,
    /// Number of discovery HTTP calls that failed (timeout, transport error, 4xx/5xx).
    pub(super) failed_calls: usize,
    /// Number of previously-unknown verified fingerprints added to `fingerprint_state`
    /// during this pass.
    pub(super) new_fingerprints: usize,
    /// Total pinned fingerprints in `fingerprint_state` after this pass.
    pub(super) total_pinned: usize,
    /// One entry per verified discovery response this cycle. Keys are
    /// KMS-root-derived, so replicas under different roots serve different keys
    /// for the same model and algorithm.
    pub(super) backend_probes: Vec<BackendProbe>,
    /// Per-call verified TLS fingerprints observed in this pass, in launch
    /// order (the bounded probe collector preserves input order, not completion
    /// order). One entry per call, not per backend, so under
    /// complete coverage `observed_fingerprints.len() == backend_count *
    /// ALGOS.len()`. Every backend is called once per algo, so fingerprints
    /// repeat per index — the set of *distinct* fingerprints is
    /// `verified_this_round` (used for pin updates).
    pub(super) observed_fingerprints: Vec<String>,
    /// Per-call failure reasons that prevented a fingerprint observation, in
    /// launch order. Each entry is `"{category}: {detail}"` where category
    /// is one of: `count_connect`, `count_timeout`, `count_send`,
    /// `count_status`, `count_decode`, `client_build`, `query_encode`,
    /// `connect`, `send_timeout`, `request`, `send`, `timeout`, `status`,
    /// `malformed_json`, `verify`.
    /// Note: post-HTTP verify failures are included here even though the
    /// underlying call succeeded HTTP-wise, so
    /// `failure_reasons.len() == failed_calls + verify_failures` plus at
    /// most one `count_*` entry per cycle.
    pub(super) failure_reasons: Vec<String>,
    /// Number of HTTP-successful calls whose attestation verification failed
    /// (TDX quote rejection, report-data mismatch, etc.). These are *not*
    /// counted in `failed_calls`, which only covers transport-layer failures.
    pub(super) verify_failures: usize,
    /// True when this cycle achieved complete coverage of every healthy
    /// backend (no failures, every probe verified and channel-bound)
    /// and the pin set was REPLACED rather than augmented. Lets a backend that
    /// went unhealthy or had its cert rotated drop out of the pin set within
    /// one refresh interval. `false` on any partial cycle to avoid evicting fingerprints
    /// we just couldn't reconfirm.
    pub(super) replaced_state: bool,
}

/// A verified attestation probe and the TEE identity that derived its key.
/// Missing identity is fail-open: that index is never excluded from a group.
#[derive(Debug, Clone)]
pub(super) struct BackendProbe {
    pub(super) index: usize,
    pub(super) algo: String,
    pub(super) pubkey: String,
    pub(super) identity: Option<TeeIdentity>,
}

/// KMS root id and app id. Equal identities derive the same model keypair.
type TeeIdentity = (String, String);

pub(super) const ALGOS: [&str; 2] = ["ecdsa", "ed25519"];

/// Maximum attestation probes in flight per model-discovery pass.
pub(super) const PROBE_CONCURRENCY: usize = 8;

pub(super) fn probe_plan(backend_count: usize) -> Vec<(usize, &'static str)> {
    (0..backend_count)
        .flat_map(|backend_index| ALGOS.into_iter().map(move |algo| (backend_index, algo)))
        .collect()
}

pub(super) async fn collect_probe_results<F>(probe_futures: Vec<F>) -> Vec<F::Output>
where
    F: std::future::Future,
{
    use futures::stream::{self, StreamExt};

    // `buffered` bounds fan-out while retaining launch order; `buffer_unordered`
    // would corrupt observed-fingerprint, failure-reason, and pin-update accounting.
    stream::iter(probe_futures)
        .buffered(PROBE_CONCURRENCY)
        .collect()
        .await
}

impl DiscoveryOutcome {
    /// All distinct pubkeys observed this cycle, preserving probe order.
    pub(super) fn distinct_pubkeys(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.backend_probes
            .iter()
            .filter(|probe| seen.insert(probe.pubkey.clone()))
            .map(|probe| probe.pubkey.clone())
            .collect()
    }

    /// All lowercased signing public keys verified across every live backend
    /// on a complete homogeneous discovery cycle.
    ///
    /// Returns empty unless `replaced_state` is true, `divergent_algos()` is
    /// empty, and every `(index, algo)` pair in `0..backend_count` x `ALGOS`
    /// produced an accepted signing-key probe (which also enforces
    /// `ChannelBinding::Match`). This ensures strict E2EE v4 pinning never
    /// assumes homogeneity when a backend's signing key was rejected or missed.
    pub(super) fn homogeneous_pubkeys(&self) -> HashSet<String> {
        if !self.replaced_state || self.backend_count == 0 || !self.divergent_algos().is_empty() {
            return HashSet::new();
        }
        let mut covered_by_algo: HashMap<&str, HashSet<usize>> = HashMap::new();
        let mut keys = HashSet::new();
        for probe in &self.backend_probes {
            if probe.index >= self.backend_count || !ALGOS.contains(&probe.algo.as_str()) {
                continue;
            }
            let normalized = probe.pubkey.trim().to_lowercase();
            if normalized.is_empty() {
                continue;
            }
            covered_by_algo
                .entry(probe.algo.as_str())
                .or_default()
                .insert(probe.index);
            keys.insert(normalized);
        }
        let full_probe_coverage = ALGOS.iter().all(|algo| {
            covered_by_algo
                .get(algo)
                .is_some_and(|indices| indices.len() == self.backend_count)
        });
        if !full_probe_coverage {
            return HashSet::new();
        }
        keys
    }

    /// All distinct TEE identities observed this cycle, preserving probe order.
    pub(super) fn distinct_identities(&self) -> Vec<TeeIdentity> {
        let mut seen = HashSet::new();
        self.backend_probes
            .iter()
            .filter_map(|probe| {
                let identity = probe.identity.as_ref()?;
                seen.insert(identity.clone()).then(|| identity.clone())
            })
            .collect()
    }

    /// Algorithms for which more than one distinct key was observed.
    pub(super) fn divergent_algos(&self) -> Vec<String> {
        let mut algos = Vec::new();
        let mut keys_by_algo: HashMap<&str, HashSet<String>> = HashMap::new();
        for probe in &self.backend_probes {
            if !keys_by_algo.contains_key(probe.algo.as_str()) {
                algos.push(probe.algo.as_str());
            }
            keys_by_algo
                .entry(probe.algo.as_str())
                .or_default()
                .insert(probe.pubkey.to_lowercase());
        }
        algos
            .into_iter()
            .filter(|algo| keys_by_algo.get(algo).is_some_and(|keys| keys.len() > 1))
            .map(str::to_string)
            .collect()
    }

    pub(super) fn distinct_key_count_for_algo(&self, algo: &str) -> usize {
        self.backend_probes
            .iter()
            .filter(|probe| probe.algo == algo)
            .map(|probe| probe.pubkey.to_lowercase())
            .collect::<HashSet<_>>()
            .len()
    }

    pub(super) fn key_prefixes_for_algo(&self, algo: &str) -> Vec<String> {
        let mut seen = HashSet::new();
        self.backend_probes
            .iter()
            .filter(|probe| probe.algo == algo)
            .filter(|probe| seen.insert(probe.pubkey.to_lowercase()))
            .map(|probe| probe.pubkey.chars().take(16).collect())
            .collect()
    }

    /// Pubkey to backend indices that can derive it. An empty map is the
    /// explicit no-restriction signal for a homogeneous fleet.
    pub(super) fn key_index_map(&self) -> HashMap<String, Vec<usize>> {
        // Restrict only when some algo actually returned more than one distinct
        // key. That is the same condition `record_backend_key_divergence` alerts
        // on, so detection and enforcement cannot disagree. Gating on distinct
        // TEE identities instead would miss a divergent key whose probe had no
        // parseable identity, leaving that client unrestricted and landing its
        // ciphertext on a backend that cannot decrypt it.
        if self.divergent_algos().is_empty() {
            return HashMap::new();
        }

        let mut identities_by_index: HashMap<usize, Option<&TeeIdentity>> = HashMap::new();
        for probe in &self.backend_probes {
            identities_by_index
                .entry(probe.index)
                .and_modify(|identity| {
                    if identity.is_none() {
                        *identity = probe.identity.as_ref();
                    }
                })
                .or_insert_with(|| probe.identity.as_ref());
        }

        let mut processed = HashSet::new();
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for probe in &self.backend_probes {
            let normalized_pubkey = probe.pubkey.to_lowercase();
            if !processed.insert((probe.algo.as_str(), normalized_pubkey.clone())) {
                continue;
            }
            let key_identities: HashSet<&TeeIdentity> = self
                .backend_probes
                .iter()
                .filter(|candidate| {
                    candidate.algo == probe.algo
                        && candidate.pubkey.eq_ignore_ascii_case(&probe.pubkey)
                })
                .filter_map(|candidate| candidate.identity.as_ref())
                .collect();
            let key_has_unknown_identity = self.backend_probes.iter().any(|candidate| {
                candidate.algo == probe.algo
                    && candidate.pubkey.eq_ignore_ascii_case(&probe.pubkey)
                    && candidate.identity.is_none()
            });

            let indices = groups.entry(normalized_pubkey).or_default();
            for index in 0..self.backend_count {
                let same_algo: Vec<&BackendProbe> = self
                    .backend_probes
                    .iter()
                    .filter(|candidate| candidate.index == index && candidate.algo == probe.algo)
                    .collect();
                let include = if !same_algo.is_empty() {
                    // We probed this index for this algo, so we know what it serves.
                    // A direct observation always outranks identity inference: an index
                    // observed serving a different key must be excluded even when its
                    // identity did not parse.
                    same_algo
                        .iter()
                        .any(|candidate| candidate.pubkey.eq_ignore_ascii_case(&probe.pubkey))
                } else {
                    // No probe of this algo at this index — fall back to TEE identity,
                    // failing open when identity is unknown on either side.
                    match identities_by_index.get(&index).copied().flatten() {
                        None => true,
                        Some(identity) => {
                            key_has_unknown_identity || key_identities.contains(identity)
                        }
                    }
                };
                if include {
                    indices.push(index);
                }
            }
            indices.sort_unstable();
            indices.dedup();
        }
        groups
    }
}

pub(super) fn tee_identity(
    report: &serde_json::Map<String, serde_json::Value>,
) -> Option<TeeIdentity> {
    let info = report.get("info")?.as_object()?;
    let app_id = info.get("app_id")?.as_str()?.to_string();
    let key_provider_info = info.get("key_provider_info")?;
    let root_id = if let Some(object) = key_provider_info.as_object() {
        object.get("id")?.as_str()?.to_string()
    } else {
        let encoded = key_provider_info.as_str()?;
        serde_json::from_str::<serde_json::Value>(encoded)
            .ok()?
            .as_object()?
            .get("id")?
            .as_str()?
            .to_string()
    };
    Some((root_id, app_id))
}

/// Signing key and TEE identity reported by a verified discovery probe. These
/// report fields are not checked by the attestation verifier, so they are only
/// taken from a probe whose connection presented the attested certificate.
pub(super) fn backend_probe(
    binding: ChannelBinding,
    report: &serde_json::Map<String, serde_json::Value>,
    index: usize,
    algo: &str,
) -> Option<BackendProbe> {
    if binding != ChannelBinding::Match {
        return None;
    }
    let pubkey = report.get("signing_public_key")?.as_str()?;
    Some(BackendProbe {
        index,
        algo: algo.to_string(),
        pubkey: pubkey.to_string(),
        identity: tee_identity(report),
    })
}

/// Outcome of applying the cycle's verified fingerprints to a
/// `FingerprintState`. Split into its own type so the policy is testable
/// without spinning up a real attestation pipeline.
pub(super) struct PinUpdate {
    /// Fingerprints that weren't in the pin set before this cycle.
    pub(super) newly_pinned: Vec<String>,
    /// Fingerprints that were pinned before this cycle but are no longer
    /// pinned after the replacement. Empty in the additive path.
    pub(super) evicted: Vec<String>,
    /// Pinned count after the update.
    pub(super) total_pinned: usize,
    /// True iff the cycle achieved complete coverage and the pin set was
    /// replaced wholesale (vs. additively merged).
    pub(super) replaced: bool,
}

/// Apply this cycle's verified fingerprint set to the shared pin state.
///
/// Rule: replace the pin set with `verified` iff this cycle achieved
/// **complete coverage** — every probe (`backend_count * ALGOS.len()`)
/// verified on a connection presenting the attested certificate and no
/// failures occurred. Instances may share a certificate, so distinct
/// fingerprints are not counted. A backend serving a different certificate
/// than it attests may still need its old pin, so it blocks eviction. Otherwise
/// additively merge (only grow). This is what lets a backend that just went
/// unhealthy drop out of the pin set within one refresh interval, without
/// false evictions on transient per-call hiccups.
///
/// If the backend list changes mid-cycle, two indices can reach one backend
/// and a live backend can lose its pin. That is accepted: a request to it
/// repeats attestation and pins it again.
pub(super) fn apply_pin_update(
    state: &Arc<std::sync::RwLock<FingerprintState>>,
    verified: &HashSet<String>,
    probe_bindings: &[ChannelBinding],
    backend_count: usize,
    failed_calls: usize,
    verify_failures: usize,
) -> PinUpdate {
    let complete_coverage = backend_count > 0
        && failed_calls == 0
        && verify_failures == 0
        && probe_bindings.len() == backend_count * ALGOS.len()
        && probe_bindings.iter().all(|b| *b == ChannelBinding::Match);

    let mut state = state.write().unwrap_or_else(|e| e.into_inner());
    let before: HashSet<String> = match &*state {
        FingerprintState::Pinned(set) => set.clone(),
        _ => HashSet::new(),
    };

    if complete_coverage {
        let newly_pinned: Vec<String> = verified.difference(&before).cloned().collect();
        let evicted: Vec<String> = before.difference(verified).cloned().collect();
        state.replace_with(verified.clone());
        PinUpdate {
            newly_pinned,
            evicted,
            total_pinned: state.pinned_count(),
            replaced: true,
        }
    } else {
        let mut newly_pinned: Vec<String> = Vec::new();
        for fp in verified {
            let before_count = state.pinned_count();
            state.add_fingerprint(fp.clone());
            if state.pinned_count() > before_count {
                newly_pinned.push(fp.clone());
            }
        }
        PinUpdate {
            newly_pinned,
            evicted: Vec::new(),
            total_pinned: state.pinned_count(),
            replaced: false,
        }
    }
}

/// Budget of the pinned fast-path probe, from sending it to the end of its body.
pub(super) const PINNED_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Backend verifier that creates verified reqwest clients by connecting to a backend,
/// fetching its attestation report, and verifying the TDX quote + GPU evidence.
/// Used by `nearai::Provider` for lazy bucket client creation.
pub(super) struct PoolBackendVerifier {
    pub(super) api_key: Option<String>,
    pub(super) model_name: String,
    pub(super) tls_roots: SharedTlsRoots,
    pub(super) attestation_verifier: Arc<dyn BackendAttestationVerifier>,
    /// Shared fingerprint state — newly discovered fingerprints are pinned here
    /// so other providers and discovery cycles benefit.
    pub(super) fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
    /// The pool's metrics sink, read when a counter is emitted (it can be
    /// attached after this verifier is created).
    pub(super) metrics_service:
        Arc<std::sync::OnceLock<Arc<dyn crate::metrics::MetricsServiceTrait>>>,
}

#[async_trait::async_trait]
impl inference_providers::BackendVerifier for PoolBackendVerifier {
    async fn create_verified_client(
        &self,
        base_url: &str,
    ) -> Result<reqwest::Client, inference_providers::BackendVerifyError> {
        self.create_verified_client_with_capabilities(base_url)
            .await
            .map(|verified| verified.client)
    }

    async fn create_verified_client_with_capabilities(
        &self,
        base_url: &str,
    ) -> Result<inference_providers::VerifiedBackendClient, inference_providers::BackendVerifyError>
    {
        // Fast path: if discovery has already pinned fingerprints for this
        // model's backends, skip the per-bucket attestation round-trip. The
        // shared `fingerprint_state` is updated every discovery cycle (~5 min)
        // with fresh GPU evidence; that cadence is the right freshness signal
        // for the attestation chain. Per-bucket re-attestation is redundant
        // work that adds ~1-3s of cold-bucket tail latency for no security
        // benefit — TLS SPKI pinning already proves backend identity continuity.
        //
        // The probe uses `GET /v1/models` (cheap static response) rather than
        // `/v1/attestation/report` (triggers backend-side GPU evidence
        // collection and signing).
        let pinned_snapshot = {
            let guard = self
                .fingerprint_state
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let pinned_count = pinned_snapshot.pinned_count();
        if pinned_count > 0 {
            match self
                .try_pinned_fast_path(base_url, pinned_snapshot, PINNED_PROBE_TIMEOUT)
                .await
            {
                Ok(verified) => {
                    tracing::debug!(
                        pinned_count,
                        verbatim_request = ?verified.verbatim_request,
                        "Fast-path TLS probe succeeded, skipping attestation"
                    );
                    return Ok(verified);
                }
                Err(reason) => {
                    tracing::debug!(
                        reason = %reason,
                        "Fast-path TLS probe failed, falling back to full attestation"
                    );
                }
            }
        }

        // Slow path: no pinned fingerprints yet, or the fast-path probe failed
        // (unknown backend, TLS rejection, or HTTP error). Run the full
        // attestation chain.
        //
        // 1. Build a client with isolated Bootstrap state (accepts any WebPKI cert
        //    for the initial connection to discover the backend's fingerprint).
        let client_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        let client = self
            .build_bucket_client(client_state.clone())
            .map_err(|e| format!("Failed to build HTTP client: {e}"))?;

        // 2. Fetch attestation report — this establishes the H2 connection.
        //    Nonce must be 32-byte hex (same format as discover_model). No
        //    bearer token: the attestation endpoint is unauthenticated, and
        //    this connection has not been checked yet.
        let nonce_bytes: [u8; 32] = rand::random();
        let nonce = hex::encode(nonce_bytes);

        let qs = serde_urlencoded::to_string([
            ("model", self.model_name.as_str()),
            ("signing_algo", "ecdsa"),
            ("nonce", &nonce),
            ("include_tls_fingerprint", "true"),
        ])
        .map_err(|e| format!("Failed to build query string: {e}"))?;

        let url = format!("{base_url}/v1/attestation/report?{qs}");
        let response = tokio::time::timeout(Duration::from_secs(10), client.get(&url).send())
            .await
            .map_err(|_| "Attestation request timed out".to_string())?
            .map_err(|e| format!("Attestation request failed: {e}"))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown".to_string());
            return Err(format!("Attestation HTTP {status}: {body}").into());
        }

        // Read peer certificate and proxy capability header before `.json()`
        // consumes the response.
        let observed_fingerprint = peer_spki_fingerprint(&response);
        let supports_verbatim_request =
            inference_providers::attested::nearai::response_supports_verbatim_request(&response);

        let report: serde_json::Map<String, serde_json::Value> = response
            .json()
            .await
            .map_err(|e| format!("Failed to parse attestation response: {e}"))?;

        // 3. Verify the attestation report (TDX quote, GPU evidence, image hash).
        let verified = self
            .attestation_verifier
            .verify_attestation_report(&report, &nonce)
            .await
            .map_err(|e| format!("Attestation verification failed: {e}"))?;

        // 4. Channel binding: the report must attest the key of the certificate
        //    presented on this connection. The connection was accepted under
        //    Bootstrap (any WebPKI-valid certificate) and stays in the returned
        //    client's pool to carry inference, so the attested fingerprint is
        //    only meaningful for it if the two match. Otherwise (a different
        //    key, no attested fingerprint, or no readable peer certificate)
        //    nothing is pinned and the client is dropped.
        let binding = ChannelBinding::check(
            &observed_fingerprint,
            verified.tls_cert_fingerprint.as_deref(),
        );
        record_channel_binding(
            self.metrics_service.get().map(Arc::as_ref),
            &self.model_name,
            CHANNEL_BINDING_PATH_INLINE_VERIFY,
            binding,
        );
        if binding != ChannelBinding::Match {
            let (observed, attested) = channel_binding_log_fields(
                &observed_fingerprint,
                verified.tls_cert_fingerprint.as_deref(),
            );
            tracing::error!(
                model = %self.model_name,
                url = %base_url,
                result = binding.as_str(),
                observed_fingerprint = %observed,
                attested_fingerprint = %attested,
                "TLS channel binding check failed on the attestation connection; backend not pinned"
            );
            // Typed as non-retryable: the report and the certificate came from
            // the same connection, so another attempt fails the same way.
            return Err(inference_providers::BackendVerifyError::ChannelBinding(
                format!(
                    "TLS channel binding {}: peer SPKI {observed}, attested SPKI {attested}",
                    binding.as_str()
                ),
            ));
        }

        // 5. Pin the verified fingerprint in BOTH the shared state (so other
        //    providers benefit) AND the client's own state (so reconnections
        //    to a different backend are rejected — forces re-verification).
        //    Pinned in canonical form, which is what the TLS verifier compares.
        if let Some(ref fp) = verified
            .tls_cert_fingerprint
            .as_deref()
            .map(canonical_spki_fingerprint)
        {
            // Shared state
            {
                let mut shared = self
                    .fingerprint_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let before = shared.pinned_count();
                shared.add_fingerprint(fp.clone());
                if shared.pinned_count() > before {
                    info!(
                        fingerprint = %fp,
                        "Inline verification pinned new TLS fingerprint"
                    );
                }
            }
            // Client's own state: Bootstrap → Pinned({fp}).
            // If the H2 connection drops and reqwest silently reconnects,
            // the new handshake must match this specific fingerprint.
            // A reconnection to a different backend will fail, triggering
            // clear_bucket → re-verification.
            client_state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .add_fingerprint(fp.clone());
        }

        // 6. Return the client and observed capabilities. Its pooled connection
        //    is the one that carried the report, and step 4 checked that it
        //    presented the attested key. A reconnect must present that same key
        //    (client state is now Pinned({fp}) and TLS session resumption is
        //    disabled).
        Ok(inference_providers::VerifiedBackendClient {
            client,
            verbatim_request: inference_providers::VerbatimRequestSupport::from_header(
                supports_verbatim_request,
            ),
        })
    }
}

impl PoolBackendVerifier {
    /// Build a bucket-flavored `reqwest::Client` with TLS verification driven
    /// by the supplied `FingerprintState`. Centralizing this here means the
    /// fast and slow paths can't drift on pool/timeout/keepalive settings.
    ///
    /// `read_timeout` is the per-chunk idle timeout; for non-streaming chat
    /// completion the connection sits silent the entire inference time, so it
    /// must match the configured completion budget — otherwise a long
    /// reasoning request fires `read_timeout` (~300s) before our `.timeout()`
    /// (default 600s). `VLLM_PROVIDER_COMPLETION_TIMEOUT` env override applies
    /// here too. `bucket_keepalive::apply` keeps the H2 connection sticky to
    /// a single backend across long idle gaps.
    fn build_bucket_client(
        &self,
        state: Arc<std::sync::RwLock<FingerprintState>>,
    ) -> Result<reqwest::Client, reqwest::Error> {
        let read_timeout =
            Duration::from_secs(nearai::Config::completion_timeout_from_env().max(0) as u64);
        let builder = reqwest::Client::builder()
            .use_preconfigured_tls(self.tls_roots.build_config(state))
            // Exposes the peer certificate on each response; the slow path
            // compares it with the attested fingerprint.
            .tls_info(true)
            // Never follow redirects. A followed redirect would make the
            // attestation response (and its certificate) come from another
            // connection than the one to `base_url` that stays in the pool.
            // Backends do not redirect these requests.
            .redirect(reqwest::redirect::Policy::none())
            // Always connect directly. Through an HTTP proxy tunnel reqwest
            // exposes no TLS session information, so the check above would
            // fail for every backend.
            .no_proxy()
            .pool_max_idle_per_host(1)
            .http2_adaptive_window(true)
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(read_timeout);
        inference_providers::bucket_keepalive::apply(builder).build()
    }

    /// Fast path for `create_verified_client` when discovery has already pinned
    /// fingerprints for this model's backends.
    ///
    /// Builds a client seeded with the snapshot of known-good fingerprints,
    /// then sends a cheap `GET /v1/models` request to validate via TLS handshake
    /// that the backend's cert SPKI is in the pinned set. On success, returns
    /// the established client without fetching attestation. On TLS rejection
    /// (unknown backend) or HTTP error, returns Err so the caller can fall
    /// back to the full attestation path.
    ///
    /// The H2 connection sits inside the returned client's pool. Subsequent
    /// requests on the same `reqwest::Client` reuse it. If the H2 connection
    /// drops and reqwest reconnects, the TLS verifier accepts any cert whose
    /// SPKI is in the snapshot — meaning a reconnect *can* land on a different
    /// attested backend. This is a deliberate relaxation of the prior
    /// "narrowed to one fingerprint per bucket" behavior: both backends are
    /// attested, so a cross-backend reconnect is secure even if it costs a
    /// prefix-cache miss on that one request. Avoiding the attestation chain
    /// on every cold-bucket-fill is worth that tradeoff.
    pub(super) async fn try_pinned_fast_path(
        &self,
        base_url: &str,
        pinned_snapshot: FingerprintState,
        probe_timeout: Duration,
    ) -> Result<inference_providers::VerifiedBackendClient, String> {
        let client_state = Arc::new(std::sync::RwLock::new(pinned_snapshot));
        let client = self
            .build_bucket_client(client_state)
            .map_err(|e| format!("Failed to build HTTP client: {e}"))?;

        // `/v1/models` is assumed to accept the same bearer token used for
        // inference (or to be unauthenticated). If a backend ever required a
        // different key here, the probe would 401 and we'd fall back to the
        // slow path — same outcome, just slower. The probe's value comes from
        // the TLS handshake, not the response body.
        let url = format!("{base_url}/v1/models");
        let mut request = client.get(&url);
        if let Some(ref key) = self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        // Wrap the entire probe — request send, status check, and body drain —
        // in a single timeout (`PINNED_PROBE_TIMEOUT`). A single budget is simpler and more
        // correct than two separate timeouts: any stall anywhere in the probe
        // should abort and fall through to the slow path within 5 s total.
        //
        // Body drain is required so reqwest can return the H2 stream to the
        // connection pool for the subsequent inference request. /v1/models
        // returns a tiny static payload (~1 KB) so this completes instantly
        // in practice.
        let supports_verbatim_request = tokio::time::timeout(probe_timeout, async {
            let response = request
                .send()
                .await
                .map_err(|e| format!("Fast-path probe failed: {e}"))?;
            if !response.status().is_success() {
                let status = response.status();
                return Err(format!("Fast-path probe HTTP {status}"));
            }
            let verbatim =
                inference_providers::attested::nearai::response_supports_verbatim_request(
                    &response,
                );
            response
                .bytes()
                .await
                .map_err(|e| format!("Failed to drain probe body: {e}"))?;
            Ok(verbatim)
        })
        .await
        .map_err(|_| "Fast-path probe timed out".to_string())??;

        // No fingerprint is added to the shared `fingerprint_state` here —
        // the snapshot was already derived from it, so there is nothing new
        // to pin. Discovery (every ~5 min) remains the sole writer of the
        // shared state; contrast with the slow path's lines above that call
        // `shared.add_fingerprint` after a fresh attestation.
        Ok(inference_providers::VerifiedBackendClient {
            client,
            verbatim_request: inference_providers::VerbatimRequestSupport::from_header(
                supports_verbatim_request,
            ),
        })
    }
}

impl InferenceProviderPool {
    /// Run attestation-discovery calls against a model URL, each on its own
    /// minimal `reqwest::Client` (fresh TCP connection, isolated `FingerprintState`),
    /// covering every (backend_index, signing_algo) pair needed to harvest
    /// both ECDSA and Ed25519 signing pubkeys in the same pass.
    ///
    /// The number of calls is `backend_count * ALGOS.len()`: one per
    /// `(backend_index, algo)` pair. This covers every serving CVM's TLS
    /// fingerprint and every KMS-root-derived ECDSA and Ed25519 key. A
    /// single-backend model still issues exactly two calls, one per algo.
    ///
    /// Why a fresh client per call: reqwest with HTTP/2 multiplexes many
    /// concurrent requests onto a single TCP connection, which hashes to a
    /// single L4 backend. Separate clients force separate TCP handshakes,
    /// letting each call land on a different backend.
    ///
    /// Why rotation SNI per call: model-proxy publishes `<canonical>-i<N>.<base>`
    /// (see model-proxy PR #27). A fresh-TCP probe to that SNI is routed
    /// deterministically to `backends_sorted_by_address[N % healthy_count]`,
    /// bypassing the least-connections LB. We fetch the healthy count from
    /// `/backends/count`, then fan out calls across backend indices and
    /// algos. One cycle = full coverage.
    ///
    /// Full pair coverage is required because pubkeys are KMS-root-derived.
    /// Sampling only one algo per index is unsafe on a mixed-root fleet: it
    /// leaves the other algo's key for that root out of `pubkey_to_providers`,
    /// resurfacing 421 `NoPubKeyProvider` for a client pinned to the unsampled
    /// key. The fan-out is therefore `2N` calls per model per cycle instead of
    /// `max(N, 2)`. `backend_count` is capped before planning so the cap never
    /// truncates an index midway through its algo coverage.
    ///
    /// Why an isolated Bootstrap state per call: if discovery calls shared
    /// the caller's `fingerprint_state`, the first call that completed and
    /// pinned its backend's SPKI would transition the state to `Pinned({A})`,
    /// and peers hitting different backends would have their TLS handshakes
    /// rejected inside the SPKI verifier (fingerprint not in `{A}`). Each
    /// call therefore uses its own `Bootstrap` state for the TLS verifier,
    /// and verified fingerprints are merged into the caller's shared
    /// accumulator *after* the HTTP calls return.
    ///
    /// Why extract pubkeys here: the attestation report already contains
    /// `signing_public_key` for the requested `signing_algo`. The
    /// full-pair fan-out queries both ECDSA and Ed25519 on every backend each
    /// cycle. This is necessary because backends under different KMS roots
    /// return different keys for the same model and algo.
    ///
    /// Rapid eviction: when every probe of every healthy backend verified and
    /// was channel-bound, the pin set is REPLACED with the observed set — a
    /// backend that just went unhealthy or had its cert rotated is dropped
    /// from the pin set within one refresh interval. On partial coverage (any
    /// failed or unbound probe, or fewer verified probes than the reported
    /// healthy count requires) we fall back to additive merging so a transient hiccup doesn't evict verified
    /// fingerprints we just couldn't reconfirm.
    ///
    /// The caller owns the `fingerprint_state` Arc and decides when to
    /// transition it to `Blocked` (e.g., when `outcome.total_pinned == 0`
    /// on initial discovery).
    /// Build a DiscoveryOutcome representing "cycle bailed before issuing any
    /// rotation calls" (URL didn't parse, count fetch failed, etc.). Reads
    /// the current `total_pinned` from the shared state so callers see what
    /// remains pinned, but reports `successful_calls == 0` and never
    /// replaces the pin set.
    fn empty_outcome(
        fingerprint_state: &Arc<std::sync::RwLock<FingerprintState>>,
        backend_count: usize,
        failure_reasons: Vec<String>,
    ) -> DiscoveryOutcome {
        let total_pinned = fingerprint_state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pinned_count();
        DiscoveryOutcome {
            backend_count,
            successful_calls: 0,
            failed_calls: 0,
            new_fingerprints: 0,
            total_pinned,
            backend_probes: Vec::new(),
            observed_fingerprints: Vec::new(),
            failure_reasons,
            verify_failures: 0,
            replaced_state: false,
        }
    }

    /// A client for `GET /backends/count`. The count endpoint terminates TLS
    /// at the model-proxy base domain with a public certificate, so it is
    /// unpinned (Bootstrap): there is no per-backend SPKI to bind to.
    fn count_client(tls_roots: &SharedTlsRoots) -> reqwest::Result<reqwest::Client> {
        let count_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        reqwest::Client::builder()
            .use_preconfigured_tls(tls_roots.build_config(count_state))
            .connect_timeout(Duration::from_secs(3))
            .build()
    }

    pub(super) async fn discover_model(
        url: &str,
        model_name: &str,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        tls_roots: &SharedTlsRoots,
        verifier: &AttestationVerifier,
        metrics: Option<&dyn crate::metrics::MetricsServiceTrait>,
    ) -> DiscoveryOutcome {
        const PER_CALL_TIMEOUT: Duration = Duration::from_secs(10);
        const COUNT_TIMEOUT: Duration = Duration::from_secs(3);

        /// Query parameters for `/v1/attestation/report`. Matches
        /// `nearai::Provider::get_attestation_report`'s Query struct; duplicated
        /// here so discovery doesn't need a full nearai::Provider (which spins
        /// up 128 bucket clients per instance — very heavy).
        #[derive(serde::Serialize)]
        struct Query<'a> {
            model: &'a str,
            signing_algo: Option<&'a str>,
            nonce: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            include_tls_fingerprint: Option<bool>,
        }

        let mut failure_reasons: Vec<String> = Vec::new();

        // Pre-flight: parse the URL into its rotation parts. If the URL
        // doesn't conform (one-label host, IP literal, etc.) we can't issue
        // rotation calls; record the reason and return a no-op outcome.
        let url_parsed = match url::Url::parse(url) {
            Ok(u) => u,
            Err(e) => {
                failure_reasons.push(format!("url_parse: {e}"));
                return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
            }
        };
        let parts = match rotation::split_inference_url(&url_parsed) {
            Some(p) => p,
            None => {
                failure_reasons.push("url_parse: host is not a child of a multi-label base".into());
                return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
            }
        };

        // Step 1: fetch the healthy backend count.
        //
        // The count endpoint terminates TLS at completions.near.ai (model-proxy
        // base domain) with a normal Let's Encrypt cert, so an unpinned
        // (Bootstrap) verifier is appropriate — there's no per-backend SPKI
        // to bind to here. We reuse the existing tls_roots so we don't build
        // yet another crypto provider.
        let count_client = match Self::count_client(tls_roots) {
            Ok(c) => c,
            Err(e) => {
                failure_reasons.push(format!("count_client_build: {e}"));
                return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
            }
        };
        let backend_count =
            match rotation::fetch_backend_count(&count_client, &parts, COUNT_TIMEOUT).await {
                rotation::CountFetch::Ok(0) => {
                    // Authoritatively no healthy backends right now. Don't issue
                    // calls; don't replace the pin set (transient registry hiccup
                    // shouldn't evict verified state). Provider-level fail-closed
                    // paths handle the no-backend case at request time. Record
                    // `count_zero` so DD can distinguish this from a count-fetch
                    // failure (which would carry a `count_*:` reason instead).
                    failure_reasons
                        .push("count_zero: proxy reports 0 healthy backends".to_string());
                    return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
                }
                rotation::CountFetch::Ok(n) => n,
                rotation::CountFetch::NoneRegistered => {
                    failure_reasons.push(rotation::CountFetch::none_registered_reason());
                    return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
                }
                rotation::CountFetch::Err(reason) => {
                    failure_reasons.push(reason);
                    return Self::empty_outcome(&fingerprint_state, 0, failure_reasons);
                }
            };

        // Defense-in-depth: cap the fan-out. A bogus registry reading (race
        // during a deploy, partial split) could otherwise spawn an unbounded
        // number of fresh-TCP TLS handshakes per cycle per model. Shared
        // with nearai::Provider's traffic-time rotation gate so the cap is
        // defined exactly once.
        let backend_count = if backend_count > rotation::MAX_FANOUT {
            warn!(
                model = %model_name,
                url = %url,
                reported = backend_count,
                capped_at = rotation::MAX_FANOUT,
                "backend count from proxy exceeds sanity cap, truncating fan-out"
            );
            failure_reasons.push(format!(
                "count_capped: proxy reported {backend_count} > {}",
                rotation::MAX_FANOUT
            ));
            rotation::MAX_FANOUT
        } else {
            backend_count
        };

        // Every (index, algo) pair must be sampled: keys are KMS-root-derived,
        // so mixed-root backends serve different keys for the same algo.
        // Sampling one algo per index would leave half the fleet's keys
        // unregistered and resurface 421 NoPubKeyProvider for clients pinned
        // to an unsampled key.
        let futures = probe_plan(backend_count)
            .into_iter()
            .map(|(backend_index, signing_algo)| {
                let parts = parts.clone();
                let model = model_name.to_string();
                let tls_roots = tls_roots.clone();
                let algo = signing_algo.to_string();
                async move {
                    // Isolated Bootstrap state per call — see function doc.
                    let local_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
                    let rustls_config = tls_roots.build_config(local_state);

                    let client = match reqwest::Client::builder()
                        .use_preconfigured_tls(rustls_config)
                        .tls_info(true)
                        // The observed certificate must be the probed host's,
                        // on a direct connection (see `build_bucket_client`).
                        .redirect(reqwest::redirect::Policy::none())
                        .no_proxy()
                        .connect_timeout(Duration::from_secs(5))
                        .read_timeout(PER_CALL_TIMEOUT)
                        .build()
                    {
                        Ok(c) => c,
                        Err(e) => {
                            debug!(
                                model = %model,
                                index = backend_index,
                                algo = %algo,
                                "Failed to build discovery client"
                            );
                            return Err(format!("client_build: {e}"));
                        }
                    };

                    let mut request_url =
                        match rotation::rotation_base_url(&parts, backend_index as u64) {
                            Some(u) => u,
                            None => return Err("rotation_url_build: failed".to_string()),
                        };
                    request_url.set_path("/v1/attestation/report");

                    let nonce_bytes: [u8; 32] = rand::random();
                    let nonce = hex::encode(nonce_bytes);
                    let qs = match serde_urlencoded::to_string(&Query {
                        model: &model,
                        signing_algo: Some(&algo),
                        nonce: Some(&nonce),
                        include_tls_fingerprint: Some(true),
                    }) {
                        Ok(q) => q,
                        Err(e) => return Err(format!("query_encode: {e}")),
                    };
                    request_url.set_query(Some(&qs));

                    // No bearer token: the attestation endpoint is unauthenticated.
                    let req = client.get(request_url.clone());

                    let start = std::time::Instant::now();
                    let res = tokio::time::timeout(PER_CALL_TIMEOUT, req.send()).await;
                    let elapsed_ms = start.elapsed().as_millis() as u64;

                    let resp = match res {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => {
                            let category = if e.is_connect() {
                                "connect"
                            } else if e.is_timeout() {
                                "send_timeout"
                            } else if e.is_request() {
                                "request"
                            } else {
                                "send"
                            };
                            debug!(
                                model = %model,
                                index = backend_index,
                                algo = %algo,
                                elapsed_ms,
                                error_kind = category,
                                "Discovery call failed"
                            );
                            // reqwest::Error's Display embeds the request URL,
                            // which includes our random per-call `nonce` query
                            // param. Stripping it keeps `failure_reasons` low-
                            // cardinality for DD ingestion; the full error
                            // remains at DEBUG above.
                            return Err(format!("{category}: {}", e.without_url()));
                        }
                        Err(_) => {
                            debug!(
                                model = %model,
                                index = backend_index,
                                algo = %algo,
                                elapsed_ms,
                                "Discovery call timed out"
                            );
                            return Err(format!("timeout: {elapsed_ms}ms"));
                        }
                    };

                    if !resp.status().is_success() {
                        let status = resp.status().as_u16();
                        debug!(
                            model = %model,
                            index = backend_index,
                            algo = %algo,
                            status = status,
                            elapsed_ms,
                            "Discovery call returned non-2xx"
                        );
                        return Err(format!("status: {status}"));
                    }
                    // Read before `.json()` consumes the response.
                    let observed_fingerprint = peer_spki_fingerprint(&resp);
                    let report: serde_json::Map<String, serde_json::Value> = match resp.json().await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            debug!(
                                model = %model,
                                index = backend_index,
                                algo = %algo,
                                "Discovery call returned malformed JSON"
                            );
                            return Err(format!("malformed_json: {}", e.without_url()));
                        }
                    };
                    debug!(
                        model = %model,
                        index = backend_index,
                        algo = %algo,
                        elapsed_ms,
                        "Discovery call succeeded"
                    );
                    Ok((report, nonce, algo, backend_index, observed_fingerprint))
                }
            })
            .collect::<Vec<_>>();

        let results = collect_probe_results(futures).await;

        let mut successful_calls = 0usize;
        let mut failed_calls = 0usize;
        let mut backend_probes = Vec::new();
        let mut verified_this_round: HashSet<String> = HashSet::new();
        let mut observed_fingerprints: Vec<String> = Vec::new();
        let mut probe_bindings: Vec<ChannelBinding> = Vec::new();
        let mut verify_failures = 0usize;

        for r in results {
            let (report, nonce, algo, backend_index, observed_fingerprint) = match r {
                Ok(t) => t,
                Err(reason) => {
                    failed_calls += 1;
                    failure_reasons.push(reason);
                    continue;
                }
            };
            successful_calls += 1;

            match verifier.verify_attestation_report(&report, &nonce).await {
                Ok(verified) => {
                    // Same channel-binding comparison as the inline
                    // verification path. Pinning stays fail-open: the pin comes
                    // from the verified report and the probe connection is
                    // dropped without carrying inference. A mismatch here
                    // typically means a renewed certificate is attested while
                    // the old one is still being served. The report's signing
                    // key and TEE identity are not checked by the verifier, so
                    // they are only used from probes that pass the check.
                    let binding = ChannelBinding::check(
                        &observed_fingerprint,
                        verified.tls_cert_fingerprint.as_deref(),
                    );
                    record_channel_binding(
                        metrics,
                        model_name,
                        CHANNEL_BINDING_PATH_DISCOVERY,
                        binding,
                    );
                    probe_bindings.push(binding);
                    if binding != ChannelBinding::Match {
                        let (observed, attested) = channel_binding_log_fields(
                            &observed_fingerprint,
                            verified.tls_cert_fingerprint.as_deref(),
                        );
                        warn!(
                            model = %model_name,
                            url = %url,
                            backend_index,
                            algo = %algo,
                            result = binding.as_str(),
                            observed_fingerprint = %observed,
                            attested_fingerprint = %attested,
                            "TLS channel binding check failed on a discovery probe; its signing key is not used"
                        );
                    }
                    if let Some(ref vfp) = verified
                        .tls_cert_fingerprint
                        .as_deref()
                        .map(canonical_spki_fingerprint)
                    {
                        observed_fingerprints.push(vfp.clone());
                        verified_this_round.insert(vfp.clone());
                    }
                    // Keys are KMS-root-derived: replicas under different roots
                    // serve different keys for the same model and algorithm.
                    if let Some(probe) = backend_probe(binding, &report, backend_index, &algo) {
                        if probe.identity.is_none() {
                            warn!(
                                model = %model_name,
                                backend_index,
                                algo = %algo,
                                "Attestation report has no parseable TEE identity; backend remains eligible for every key group"
                            );
                        }
                        backend_probes.push(probe);
                    }
                }
                Err(e) => {
                    warn!(
                        model = %model_name,
                        url = %url,
                        algo = %algo,
                        error_kind = Self::verification_error_kind(&e),
                        "Attestation verification failed for discovered backend"
                    );
                    failure_reasons.push(format!("verify: {e}"));
                    verify_failures += 1;
                }
            }
        }

        let update = apply_pin_update(
            &fingerprint_state,
            &verified_this_round,
            &probe_bindings,
            backend_count,
            failed_calls,
            verify_failures,
        );
        for fp in &update.newly_pinned {
            info!(
                model = %model_name,
                url = %url,
                fingerprint = %fp,
                "Pinned new TLS SPKI fingerprint from attestation discovery"
            );
        }
        for fp in &update.evicted {
            info!(
                model = %model_name,
                url = %url,
                fingerprint = %fp,
                "Evicted TLS SPKI fingerprint — backend no longer in healthy set"
            );
        }
        let new_fingerprints = update.newly_pinned.len();
        let total_pinned = update.total_pinned;
        let replaced_state = update.replaced;

        DiscoveryOutcome {
            backend_count,
            successful_calls,
            failed_calls,
            new_fingerprints,
            total_pinned,
            backend_probes,
            observed_fingerprints,
            failure_reasons,
            verify_failures,
            replaced_state,
        }
    }
}
