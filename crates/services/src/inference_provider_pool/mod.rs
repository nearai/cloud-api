#[derive(Clone, Copy)]
enum BudgetOperation {
    Chat,
    Stream,
    Image,
    ImageEdit,
    Audio,
    SystemOne,
    #[cfg(test)]
    Test(&'static str),
}
impl BudgetOperation {
    fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat_completion",
            Self::Stream => "chat_completion_stream",
            Self::Image => "image_generation",
            Self::ImageEdit => "image_edit",
            Self::Audio => "audio_transcription",
            Self::SystemOne => "systemone",
            #[cfg(test)]
            Self::Test(name) => name,
        }
    }
    fn requires_admission(self) -> bool {
        match self {
            Self::Chat
            | Self::Stream
            | Self::Image
            | Self::ImageEdit
            | Self::Audio
            | Self::SystemOne => true,
            #[cfg(test)]
            Self::Test(_) => false,
        }
    }
}

// Existing routing-only tests use arbitrary labels; production dispatch requires the enum.
#[cfg(test)]
impl From<&'static str> for BudgetOperation {
    fn from(name: &'static str) -> Self {
        match name {
            "chat_completion" => Self::Chat,
            "chat_completion_stream" => Self::Stream,
            "image_generation" => Self::Image,
            "image_edit" => Self::ImageEdit,
            "audio_transcription" => Self::Audio,
            "systemone" => Self::SystemOne,
            other => Self::Test(other),
        }
    }
}

use crate::attestation::{AttestationVerifier, BackendAttestationVerifier, ReplicaReportKey};
use crate::common::encryption_headers;
use config::ExternalProvidersConfig;
use inference_providers::nearai;
use inference_providers::rotation;
use inference_providers::spki_verifier::{
    canonical_spki_fingerprint, peer_spki_fingerprint, FingerprintState, SharedTlsRoots,
};
use inference_providers::{
    is_client_audio_input_status,
    models::{AttestationError, CompletionError, RequestPriority},
    AnthropicRawError, AnthropicRawRequest, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, ChatCompletionParams, ExternalProvider, ExternalProviderConfig,
    ImageEditError, ImageEditParams, ImageEditResponseWithBytes, ImageGenerationError,
    ImageGenerationParams, ImageGenerationResponseWithBytes, InferenceProvider, ProviderConfig,
    RerankError, RerankParams, RerankResponse, StreamingResult, StreamingResultExt,
};
use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};
use tokio::sync::{Mutex, RwLock};
use tracing::{debug, info, warn};

mod context_routing;
pub(crate) use context_routing::estimate_input_with;
mod body_size;
pub use body_size::{body_requirement, CountedField, RequirementCounter};
pub use context_routing::expand_inference_endpoints;
mod long_context_gate;
pub use long_context_gate::limit_message as long_context_limit_message;

#[cfg(test)]
mod attestation_tests;
#[cfg(test)]
mod channel_binding_tests;
#[cfg(test)]
mod chutes_routing_tests;
#[cfg(test)]
mod long_context_gate_tests;
#[cfg(test)]
mod privacy_classify_tests;

mod provider_attribution;
pub(crate) mod route_limits;
use provider_attribution::{served_provider_attribution, ServedProviderResult};
pub use provider_attribution::{
    AttributedAnthropicRawResponse, AttributedChatCompletion, AttributedChatCompletionStream,
    AttributedImageEdit, AttributedImageGeneration, AttributedSystemOne,
};

type InferenceProviderTrait = dyn InferenceProvider + Send + Sync;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendModelMetadata {
    pub context_length: Option<i32>,
    pub max_output_length: Option<i32>,
}

impl BackendModelMetadata {
    fn from_provider_model(model: &inference_providers::ModelInfo) -> Self {
        Self {
            context_length: model.advertised_context_length(),
            max_output_length: model.advertised_max_output_length(),
        }
    }

    fn has_metadata(self) -> bool {
        self.context_length.is_some() || self.max_output_length.is_some()
    }

    fn merge_max(&mut self, other: Self) {
        merge_positive_max(&mut self.context_length, other.context_length);
        merge_positive_max(&mut self.max_output_length, other.max_output_length);
    }
}

fn merge_positive_max(stored: &mut Option<i32>, candidate: Option<i32>) {
    if let Some(candidate) = candidate.filter(|value| *value > 0) {
        *stored = Some(stored.map_or(candidate, |stored| stored.max(candidate)));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProviderAttemptResult {
    Success,
    Failed,
    ShortCircuited,
}

struct ProviderAttemptMetric<'a> {
    model_id: &'a str,
    provider_tier: inference_providers::ProviderTier,
    provider_source: inference_providers::ProviderSource,
    is_fallback: bool,
    operation_name: &'a str,
    attempt_result: ProviderAttemptResult,
    retry_decision: &'static str,
    retry_round: usize,
    attempt_index: usize,
}

const fn provider_tier_metric_tag(tier: inference_providers::ProviderTier) -> &'static str {
    match tier {
        inference_providers::ProviderTier::Near => "provider_tier:near",
        inference_providers::ProviderTier::Attested3p => "provider_tier:attested_3p",
        inference_providers::ProviderTier::NonAttested => "provider_tier:non_attested",
    }
}

const fn provider_source_metric_tag(source: inference_providers::ProviderSource) -> &'static str {
    match source {
        inference_providers::ProviderSource::Vllm => "provider_type:vllm",
        inference_providers::ProviderSource::External => "provider_type:external",
        inference_providers::ProviderSource::Chutes => "provider_type:chutes",
        inference_providers::ProviderSource::Tinfoil => "provider_type:tinfoil",
    }
}

const fn fallback_metric_tag(is_fallback: bool) -> &'static str {
    if is_fallback {
        "fallback:true"
    } else {
        "fallback:false"
    }
}

const fn attempt_result_metric_tag(result: ProviderAttemptResult) -> &'static str {
    match result {
        ProviderAttemptResult::Success => "attempt_result:success",
        ProviderAttemptResult::Failed => "attempt_result:failed",
        ProviderAttemptResult::ShortCircuited => "attempt_result:short_circuited",
    }
}

fn record_provider_attempt(
    metrics: Option<&Arc<dyn crate::metrics::MetricsServiceTrait>>,
    attempt: ProviderAttemptMetric<'_>,
) {
    if let Some(metrics) = metrics {
        let model_tag = format!("model:{}", attempt.model_id);
        let operation_tag = format!("operation:{}", attempt.operation_name);
        let retry_decision_tag = format!("retry_decision:{}", attempt.retry_decision);
        let retry_round_tag = format!("retry_round:{}", attempt.retry_round);
        let attempt_index_tag = format!("attempt_index:{}", attempt.attempt_index);
        let tag_refs = [
            model_tag.as_str(),
            provider_tier_metric_tag(attempt.provider_tier),
            provider_source_metric_tag(attempt.provider_source),
            fallback_metric_tag(attempt.is_fallback),
            operation_tag.as_str(),
            attempt_result_metric_tag(attempt.attempt_result),
            retry_decision_tag.as_str(),
            retry_round_tag.as_str(),
            attempt_index_tag.as_str(),
        ];
        metrics.record_count(
            crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS,
            1,
            &tag_refs,
        );
    }
}

/// Carry the routing pin to the provider for backend-key affinity. The NEAR
/// provider strips it in `prepare_encryption_headers` before serialising,
/// Chutes strips it in `request_body`, and the external provider strips it in
/// `strip_internal_keys`, so it never reaches an upstream request body.
fn reinsert_pubkey_pin(params: &mut ChatCompletionParams, pub_key: Option<&str>) {
    if let Some(pub_key) = pub_key {
        params.extra.insert(
            encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::Value::String(pub_key.to_string()),
        );
    }
}

fn record_backend_key_divergence(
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
enum ChannelBinding {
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
    fn check(observed: &Result<String, String>, attested: Option<&str>) -> Self {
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

/// Upper bound on leading SSE control events (keepalive comments, blank
/// lines — chunk-less `SSEEvent`s) consumed while peeking for the first
/// parsed chunk to establish sticky-routing. Real upstreams emit zero before
/// the first data chunk; the cap stops a misbehaving upstream from stalling
/// stream return or growing the stash unbounded (issue #701).
const MAX_LEADING_CONTROL_EVENTS: usize = 32;

/// EMA α for TTFT during warmup (first TTFT_WARMUP_SAMPLES observations).
const TTFT_EWMA_ALPHA_WARMUP: f64 = 0.5;
/// EMA α for TTFT after warmup (stable tracking).
const TTFT_EWMA_ALPHA_STABLE: f64 = 0.1;
/// Observations before switching from warmup to stable α.
const TTFT_WARMUP_SAMPLES: u32 = 8;
/// A provider is "latency-demoted" when its TTFT EMA exceeds this multiple
/// of the fastest peer's EMA (AND the absolute floor below).
const TTFT_SLOW_RATIO: f64 = 2.0;
/// Absolute TTFT floor (ms): no provider is latency-demoted unless its EMA
/// exceeds this, avoiding penalty for minor variance among fast backends.
const TTFT_SLOW_FLOOR_MS: f64 = 500.0;
/// Number of messages hashed from the front of the request for prefix-based
/// cache-hit routing (system prompt + first user turn covers most prefix cache).
pub const PREFIX_HASH_MESSAGES: usize = 2;

/// Per-provider latency and capacity state for adaptive routing.
#[derive(Default, Clone)]
struct ProviderLatencyState {
    /// Exponential moving average of TTFT in milliseconds.
    ttft_ewma_ms: f64,
    /// Number of TTFT samples used in the EMA (for warmup α adjustment).
    ttft_samples: u32,
    /// Maximum context length (tokens) this provider is configured to handle.
    /// None = no limit configured; treat as unlimited.
    max_context_tokens: Option<u32>,
}

/// Routing hints derived from the request content to guide provider selection.
pub struct ChatRoutingHints {
    /// Consistent hash of the first PREFIX_HASH_MESSAGES messages for KV-cache routing.
    /// When set, provider selection within the leading tier uses this hash instead of
    /// pure round-robin, so requests with the same prefix tend to land on the same backend.
    pub prefix_hash: Option<u64>,
    /// Estimated context requirement in tokens. Callers set a rough input
    /// estimate (bytes / 4 over the countable request text); for models whose
    /// providers declare multiple context capacities the pool refines it into
    /// `ceil(input_tokens × factor)` plus media/template overhead (input
    /// only: never `max_tokens`, never a tokenizer; see
    /// `refine_context_requirement`). Providers whose max_context_tokens <
    /// this value are sorted after capable providers.
    pub estimated_tokens: Option<u32>,
    /// Exclude providers explicitly registered as secondary fallbacks.
    /// This does not affect load balancing or retries within the primary fleet.
    pub fallback_disabled: bool,
    /// The requesting organization's scheduler priority
    /// (`organizations.request_priority`; negative = deprioritized). Defaults
    /// to `0`, today's behavior. Below `0`, the provider-attempt retry loop
    /// (`retry_with_fallback_caps`) pins the request to the single NEAR
    /// context tier its estimated size selects — see
    /// `context_routing::pin_near_tier_for_low_priority` — so a saturated
    /// tier's RETRYABLE error (5xx/timeout/queue-full) surfaces to the
    /// client instead of spilling onto the other NEAR tier. The existing
    /// context-length-400 fall-through to a larger declared NEAR sibling is
    /// unaffected by the pin (see `context_routing` module docs).
    pub request_priority: RequestPriority,
    /// Whether the requesting organization may use the model's long-context
    /// tier. Defaults to `true`, today's behavior. When `false` and the model
    /// has a long tier, a request above the base tier is rejected before any
    /// provider call and the long tier is never a candidate (see
    /// `long_context_gate`).
    pub long_context_allowed: bool,
}

impl Default for ChatRoutingHints {
    fn default() -> Self {
        Self {
            prefix_hash: None,
            estimated_tokens: None,
            fallback_disabled: false,
            request_priority: 0,
            long_context_allowed: true,
        }
    }
}

/// Callback for reporting observed TTFT (ms) back to the pool for future routing.
/// The pool creates this when returning a stream from chat_completion_stream and
/// passes it to InterceptStream, which calls it once on Drop.
pub type ProviderLatencyReporter = Arc<dyn Fn(i32) + Send + Sync>;

/// How often the refresh task re-reads the healthy backend count of every
/// Fleet whose placement hosts have published. Model-proxy maps rotation
/// index `-i<N>` over its live healthy set, so a join, leave or health
/// change can remap indices long before the next full discovery.
const COUNT_POLL_INTERVAL: Duration = Duration::from_secs(10);

/// The most often a count change re-runs discovery for one model, counted
/// from its last successful reload.
const COUNT_REDISCOVERY_DEBOUNCE: Duration = Duration::from_secs(30);

/// Count-driven rediscovery bookkeeping, owned by the count poll: models
/// whose count changed (or whose host map was built for another count) stay
/// pending until a reload succeeds, one reload per model is in flight at a
/// time, and a model reloads at most once per [`COUNT_REDISCOVERY_DEBOUNCE`]
/// after a success. A failed reload is retried on the next tick.
#[derive(Default)]
struct CountRediscovery {
    pending: HashSet<String>,
    in_flight: HashSet<String>,
    last_ok: HashMap<String, std::time::Instant>,
}

impl CountRediscovery {
    fn mark_pending(&mut self, models: impl IntoIterator<Item = String>) {
        self.pending.extend(models);
    }

    /// The pending models to reload now, each marked in flight.
    fn take_due(&mut self, now: std::time::Instant) -> Vec<String> {
        let due: Vec<String> = self
            .pending
            .iter()
            .filter(|model| !self.in_flight.contains(*model))
            .filter(|model| {
                self.last_ok.get(*model).is_none_or(|at| {
                    now.saturating_duration_since(*at) >= COUNT_REDISCOVERY_DEBOUNCE
                })
            })
            .cloned()
            .collect();
        self.in_flight.extend(due.iter().cloned());
        due
    }

    /// Records the end of `model`'s reload: a success clears it from
    /// pending and starts its debounce; a failure leaves it pending.
    fn finish(&mut self, model: &str, ok: bool, now: std::time::Instant) {
        self.in_flight.remove(model);
        if ok {
            self.pending.remove(model);
            self.last_ok.insert(model.to_string(), now);
        }
    }
}

/// Aborts a background task when dropped: the count poll lives exactly as
/// long as the refresh task that spawned it.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Finishes a count-driven reload in [`CountRediscovery`] when dropped, as a
/// failure unless marked done, so a panicking reload never leaves its model
/// in flight forever.
struct RediscoveryRun {
    state: Arc<std::sync::Mutex<CountRediscovery>>,
    model: String,
    ok: bool,
}

impl RediscoveryRun {
    fn record(&mut self, ok: bool) {
        self.ok = ok;
    }
}

impl Drop for RediscoveryRun {
    fn drop(&mut self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).finish(
            &self.model,
            self.ok,
            std::time::Instant::now(),
        );
    }
}

/// Trait for fetching external model configurations from a data source (e.g., database).
/// This decouples the InferenceProviderPool from the database crate (hexagonal architecture).
#[async_trait::async_trait]
pub trait ExternalModelsSource: Send + Sync {
    async fn fetch_external_models(&self) -> Result<Vec<(String, serde_json::Value)>, String>;

    /// Fetch models that have a direct inference URL configured.
    /// Returns (model_name, inference_url, context_length) triples for active models with inference_url set.
    /// These models are routed directly to the URL, bypassing the discovery server.
    async fn fetch_inference_url_models(
        &self,
    ) -> Result<Vec<(String, String, Option<u32>)>, String>;
}

/// Result of an attestation-discovery pass against a model URL.
///
/// `discover_model` mutates the shared `fingerprint_state` as a side effect
/// (pinning verified fingerprints — additively on partial coverage, replacing
/// the set on complete coverage). This struct summarizes what happened for
/// the caller's logging and decision-making.
#[derive(Debug)]
struct DiscoveryOutcome {
    /// Healthy backend count reported by `GET /backends/count` this cycle.
    /// `0` means we couldn't get a count (model-proxy unreachable, 404, etc.)
    /// — see `failure_reasons` for the category. `discover_model` returns
    /// without issuing any rotation calls in that case.
    backend_count: usize,
    /// Number of discovery HTTP calls that returned a response.
    successful_calls: usize,
    /// Number of discovery HTTP calls that failed (timeout, transport error, 4xx/5xx).
    failed_calls: usize,
    /// Number of previously-unknown verified fingerprints added to `fingerprint_state`
    /// during this pass.
    new_fingerprints: usize,
    /// Total pinned fingerprints in `fingerprint_state` after this pass.
    total_pinned: usize,
    /// One entry per verified discovery response this cycle. Keys are
    /// KMS-root-derived, so replicas under different roots serve different keys
    /// for the same model and algorithm.
    backend_probes: Vec<BackendProbe>,
    /// Per-call verified TLS fingerprints observed in this pass, in launch
    /// order (the bounded probe collector preserves input order, not completion
    /// order). One entry per call, not per backend, so under
    /// complete coverage `observed_fingerprints.len() == backend_count *
    /// ALGOS.len()`. Every backend is called once per algo, so fingerprints
    /// repeat per index — the set of *distinct* fingerprints is
    /// `verified_this_round` (used for pin updates).
    observed_fingerprints: Vec<String>,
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
    failure_reasons: Vec<String>,
    /// Number of HTTP-successful calls whose attestation verification failed
    /// (TDX quote rejection, report-data mismatch, etc.). These are *not*
    /// counted in `failed_calls`, which only covers transport-layer failures.
    verify_failures: usize,
    /// True when this cycle achieved complete coverage of every healthy
    /// backend (no failures, every index produced a verified fingerprint,
    /// no duplicate fingerprints across indices) and the pin set was
    /// REPLACED rather than augmented. Lets a backend that went unhealthy
    /// or had its cert rotated drop out of the pin set within one refresh
    /// interval. `false` on any partial cycle to avoid evicting fingerprints
    /// we just couldn't reconfirm.
    replaced_state: bool,
}

/// A verified attestation probe and the TEE identity that derived its key.
/// Missing identity is fail-open: that index is never excluded from a group.
#[derive(Debug, Clone)]
struct BackendProbe {
    index: usize,
    algo: String,
    pubkey: String,
    identity: Option<TeeIdentity>,
    /// The host's attested per-boot replica-report signing key, if the
    /// verified attestation carried one. Only ever `Some` from a verified
    /// probe — `backend_probes` holds verified probes exclusively.
    replica_key: Option<ReplicaReportKey>,
}

/// KMS root id and app id. Equal identities derive the same model keypair.
type TeeIdentity = (String, String);

const ALGOS: [&str; 2] = ["ecdsa", "ed25519"];

/// Maximum attestation probes in flight per model-discovery pass.
const PROBE_CONCURRENCY: usize = 8;

fn probe_plan(backend_count: usize) -> Vec<(usize, &'static str)> {
    (0..backend_count)
        .flat_map(|backend_index| ALGOS.into_iter().map(move |algo| (backend_index, algo)))
        .collect()
}

async fn collect_probe_results<F>(probe_futures: Vec<F>) -> Vec<F::Output>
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
    fn distinct_pubkeys(&self) -> Vec<String> {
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
    fn homogeneous_pubkeys(&self) -> HashSet<String> {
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
    fn distinct_identities(&self) -> Vec<TeeIdentity> {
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
    fn divergent_algos(&self) -> Vec<String> {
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

    fn distinct_key_count_for_algo(&self, algo: &str) -> usize {
        self.backend_probes
            .iter()
            .filter(|probe| probe.algo == algo)
            .map(|probe| probe.pubkey.to_lowercase())
            .collect::<HashSet<_>>()
            .len()
    }

    fn key_prefixes_for_algo(&self, algo: &str) -> Vec<String> {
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
    fn key_index_map(&self) -> HashMap<String, Vec<usize>> {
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

    /// Verified `host_id -> backend index` map plus attested keys, built only
    /// from probes carrying a verified replica-report key. The two algos per
    /// index carry the same key, so this dedups per index before folding into
    /// the host map. A host observed at two different indices is ambiguous
    /// (e.g. a stale index binding mid-rotation), so it is dropped from both
    /// the map and the key registry: its frames are then never accepted and
    /// the model goes legacy until the next discovery resolves it.
    fn backend_hosts(&self) -> inference_providers::BackendHosts {
        let mut index_by_host: HashMap<String, usize> = HashMap::new();
        let mut keys: HashMap<String, Vec<placement::snapshot::HostKey>> = HashMap::new();
        let mut seen_indices: HashSet<usize> = HashSet::new();
        let mut duplicates: HashSet<String> = HashSet::new();

        for probe in &self.backend_probes {
            let Some(replica_key) = probe.replica_key.as_ref() else {
                continue;
            };

            // Parse the key before consuming the index: a malformed key on
            // one algo's probe then falls through to the sibling probe at
            // the same index instead of masking it. This also keeps us from
            // creating an empty `keys` entry for a host whose only probe
            // failed to parse, since the `keys` entry is only inserted below
            // once a key has successfully parsed.
            let key_bytes = match hex::decode(&replica_key.public_key_hex) {
                Ok(bytes) => bytes,
                Err(_) => {
                    debug!(
                        host_id = %replica_key.host_id,
                        key_id = %replica_key.key_id,
                        why = "hex_decode",
                        "replica-report key failed to parse; probe excluded from the placement registry"
                    );
                    continue;
                }
            };
            let Ok(key_bytes) = <[u8; 32]>::try_from(key_bytes.as_slice()) else {
                debug!(
                    host_id = %replica_key.host_id,
                    key_id = %replica_key.key_id,
                    why = "length",
                    "replica-report key failed to parse; probe excluded from the placement registry"
                );
                continue;
            };
            let verifying_key = match ed25519_dalek::VerifyingKey::from_bytes(&key_bytes) {
                Ok(key) => key,
                Err(_) => {
                    debug!(
                        host_id = %replica_key.host_id,
                        key_id = %replica_key.key_id,
                        why = "point",
                        "replica-report key failed to parse; probe excluded from the placement registry"
                    );
                    continue;
                }
            };

            if !seen_indices.insert(probe.index) {
                continue;
            }

            if let Some(first_index) = index_by_host.get(&replica_key.host_id).copied() {
                if first_index != probe.index {
                    debug!(
                        host_id = %replica_key.host_id,
                        first_index,
                        second_index = probe.index,
                        "duplicate_host: host reported at two backend indices, dropping it"
                    );
                    duplicates.insert(replica_key.host_id.clone());
                }
            } else {
                index_by_host.insert(replica_key.host_id.clone(), probe.index);
            }

            let host_keys = keys.entry(replica_key.host_id.clone()).or_default();
            if host_keys
                .iter()
                .any(|existing| existing.key_id == replica_key.key_id)
            {
                continue;
            }
            host_keys.push(placement::snapshot::HostKey {
                key_id: replica_key.key_id.clone(),
                key: verifying_key,
            });
        }

        for host in &duplicates {
            index_by_host.remove(host);
            keys.remove(host);
        }

        inference_providers::BackendHosts {
            index_by_host,
            keys: placement::snapshot::KeyRegistry { by_host: keys },
            count: self.backend_count,
        }
    }
}

fn tee_identity(report: &serde_json::Map<String, serde_json::Value>) -> Option<TeeIdentity> {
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
/// `replica_key` is the replica-report key from that same verified report; it
/// is kept under the same gate so placement only trusts keys attested over the
/// connection that carried the report.
fn backend_probe(
    binding: ChannelBinding,
    report: &serde_json::Map<String, serde_json::Value>,
    index: usize,
    algo: &str,
    replica_key: Option<&ReplicaReportKey>,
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
        replica_key: replica_key.cloned(),
    })
}

/// Outcome of applying the cycle's verified fingerprints to a
/// `FingerprintState`. Split into its own type so the policy is testable
/// without spinning up a real attestation pipeline.
struct PinUpdate {
    /// Fingerprints that weren't in the pin set before this cycle.
    newly_pinned: Vec<String>,
    /// Fingerprints that were pinned before this cycle but are no longer
    /// pinned after the replacement. Empty in the additive path.
    evicted: Vec<String>,
    /// Pinned count after the update.
    total_pinned: usize,
    /// True iff the cycle achieved complete coverage and the pin set was
    /// replaced wholesale (vs. additively merged).
    replaced: bool,
}

/// Apply this cycle's verified fingerprint set to the shared pin state.
///
/// Rule: replace the pin set with `verified` iff this cycle achieved
/// **complete coverage** — every healthy backend produced exactly one
/// verified fingerprint and no failures occurred. Otherwise additively
/// merge (only grow). This is what lets a backend that just went unhealthy
/// drop out of the pin set within one refresh interval, without false
/// evictions on transient per-call hiccups.
fn apply_pin_update(
    state: &Arc<std::sync::RwLock<FingerprintState>>,
    verified: &HashSet<String>,
    backend_count: usize,
    failed_calls: usize,
    verify_failures: usize,
) -> PinUpdate {
    let complete_coverage = backend_count > 0
        && failed_calls == 0
        && verify_failures == 0
        && verified.len() == backend_count;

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

/// Combined provider mappings updated atomically to prevent race conditions
/// Both mappings are updated together under a single lock to ensure consistency
#[derive(Clone)]
struct ProviderMappings {
    /// Map of model name -> list of providers (for load balancing)
    model_to_providers: HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
    /// Map of model signing public key -> list of providers (for load balancing when multiple instances share the same key)
    pubkey_to_providers: HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
}

impl ProviderMappings {
    fn new() -> Self {
        Self {
            model_to_providers: HashMap::new(),
            pubkey_to_providers: HashMap::new(),
        }
    }
}

/// What the pool needs to start placement for a provider. Holds the Valkey
/// password, so it intentionally has no `Debug`.
struct PoolPlacement {
    password: String,
    /// Where the placement Valkey is (config, not secret).
    endpoint: inference_providers::placement_io::ValkeyEndpoint,
    /// Keys each tier's placer's follow pins (see `Placer::new`).
    pin_secret: [u8; 32],
    /// Keys request affinity in the completion service. Derived here, once,
    /// with the pin secret, so the two can never disagree.
    affinity_secret: [u8; 32],
}

#[derive(Clone)]
pub struct InferenceProviderPool {
    /// Optional API key for authenticating with inference backends
    api_key: Option<String>,
    /// All providers (inference_url + external), updated atomically
    provider_mappings: Arc<RwLock<ProviderMappings>>,
    /// Configuration for external providers (API keys, timeouts, etc.)
    external_configs: ExternalProvidersConfig,
    /// Round-robin index for each model.
    /// Uses std::sync::RwLock because operations are instant HashMap lookups/inserts.
    load_balancer_index: Arc<std::sync::RwLock<HashMap<String, usize>>>,
    /// Map of chat_id -> provider for sticky routing
    chat_id_mapping: Arc<RwLock<HashMap<String, Arc<InferenceProviderTrait>>>>,
    /// Background task handle for periodic provider refresh from database
    refresh_task_handle: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
    /// Serializes external-provider reloads and versions admin-triggered loads.
    /// A periodic refresh snapshots this value before reading the database and
    /// may apply its result only if no newer admin load has completed first.
    external_provider_reload_generation: Arc<Mutex<u64>>,
    /// Per-provider consecutive failure count, keyed by Arc pointer address.
    /// Providers with high failure counts are deprioritized in load balancing.
    /// Counts reset to 0 on success and are cleaned up on refresh.
    /// Uses std::sync::RwLock (not tokio) because all operations are non-blocking
    /// HashMap lookups/inserts — no .await while holding the lock.
    provider_failure_counts: Arc<std::sync::RwLock<HashMap<usize, u32>>>,
    /// Per-provider latency and capacity state for adaptive routing.
    /// Keyed by Arc pointer address (same convention as provider_failure_counts).
    provider_load_state: Arc<std::sync::RwLock<HashMap<usize, ProviderLatencyState>>>,
    /// Cache of inference_url → serving provider. When a model's URL hasn't changed
    /// across refreshes, the existing provider (and its warm reqwest::Client with
    /// pooled TLS connections) is reused instead of creating a new one.
    inference_url_providers: Arc<RwLock<HashMap<String, Arc<InferenceProviderTrait>>>>,
    /// Per-URL TLS fingerprint state, shared with the serving provider for that URL.
    /// Updated by discovery (both initial and cumulative) so new backend fingerprints
    /// are added over time without replacing the serving provider. Present only for
    /// URLs whose serving provider was created by this pool via `load_inference_url_models`.
    inference_url_fingerprint_states:
        Arc<RwLock<HashMap<String, Arc<std::sync::RwLock<FingerprintState>>>>>,
    /// Shared rustls root store + crypto provider, loaded once at pool creation.
    /// Attestation discovery uses this to build minimal `reqwest::Client`s without
    /// re-parsing ~150KB of native cert DER per call.
    tls_roots: SharedTlsRoots,
    /// Attestation verifier for TDX quote, GPU evidence, and image hash verification.
    attestation_verifier: Arc<AttestationVerifier>,
    /// Models registered out-of-band (not from the DB-backed discovery sources),
    /// e.g. the config-pinned Chutes provider. These are excluded from
    /// `remove_stale_providers` so a refresh tick — whose `valid_model_names` is
    /// built solely from the DB sources — does not wipe them.
    pinned_models: Arc<std::sync::RwLock<std::collections::HashSet<String>>>,
    /// Out-of-band (config-pinned) providers keyed by model name — the source of
    /// truth for the pinned (attested third-party, e.g. Chutes) tier. On every
    /// discovery refresh the rebuilt provider list for a model becomes
    /// `[fresh discovered..] + [these]`, so a NEAR-served model refreshes its own
    /// backends while the attested Chutes fallback is never dropped or overwritten.
    /// Distinct from [`Self::pinned_models`] (just the name set the no-overwrite /
    /// no-evict / no-stale-remove guards consult).
    pinned_providers: Arc<std::sync::RwLock<HashMap<String, Vec<Arc<InferenceProviderTrait>>>>>,
    /// Optional metrics sink for tiered-routing visibility (set once after
    /// construction via [`Self::set_metrics_service`]; absent in tests). The pool
    /// is the only layer that knows which trust tier served a request and whether
    /// it was a fallback, so the per-tier / fallback counter is emitted from here.
    /// Shared with each `PoolBackendVerifier`, so a verifier created before the
    /// sink is attached still reports to it.
    metrics_service: Arc<std::sync::OnceLock<Arc<dyn crate::metrics::MetricsServiceTrait>>>,
    /// Smart-placement install state, set once at startup when the placement
    /// secret is configured ([`Self::set_placement`]). Applied to every
    /// covered base-tier provider this pool creates, at startup and on later
    /// discovery refreshes alike. Unset: every provider stays legacy.
    placement: Arc<std::sync::OnceLock<PoolPlacement>>,
    /// The live placement tuning every placer of this pool reads. Written by
    /// `placement_settings::PlacementSettingsService`; the defaults until it
    /// loads a stored setting, and for good when placement is off.
    placement_tuning: Arc<arc_swap::ArcSwap<placement::Tuning>>,
    /// Attested third-party sources an admin has switched off (admin setting
    /// `attested_3p`). Chat routing and attestation reports skip them. Empty here; the
    /// runtime settings seed it closed until the first served value is applied.
    attested_3p_disabled: Arc<arc_swap::ArcSwap<inference_providers::DisabledSources>>,
    /// Providers explicitly registered as fallbacks, keyed by model id. This
    /// role is configuration metadata rather than an inference from whichever
    /// providers happen to be live, so it survives primary discovery failures
    /// and temporary primary-fleet disappearance.
    fallback_providers: Arc<std::sync::RwLock<HashMap<String, Vec<Arc<InferenceProviderTrait>>>>>,
    /// Configured long-context tier boundary (base capacity) per model, from
    /// the catalog's `long_context` expansion (see `long_context_gate`).
    /// Written only while holding the `provider_mappings` write lock, together
    /// with the providers it describes, so a reader holding the read lock sees
    /// a boundary and providers from the same load.
    long_context_boundaries: Arc<std::sync::RwLock<HashMap<String, u32>>>,
}

/// Stable routing role assigned when an out-of-band provider is registered.
/// A primary remains usable on its own; a fallback can be excluded by an
/// organization's request policy even before any primary is live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderPoolRole {
    Primary,
    Fallback,
}

impl ProviderPoolRole {
    /// Derive an out-of-band provider's stable role from catalog ownership.
    /// A separate inference URL is always a primary fleet; otherwise the
    /// provider owning the catalog row is directly usable as the primary.
    pub fn from_catalog(
        provider_source: inference_providers::ProviderSource,
        catalog_provider_type: &str,
        has_inference_url: bool,
    ) -> Self {
        if has_inference_url || provider_source.as_str() != catalog_provider_type {
            Self::Fallback
        } else {
            Self::Primary
        }
    }
}

/// Backend verifier that creates verified reqwest clients by connecting to a backend,
/// fetching its attestation report, and verifying the TDX quote + GPU evidence.
/// Used by `nearai::Provider` for lazy bucket client creation.
struct PoolBackendVerifier {
    api_key: Option<String>,
    model_name: String,
    tls_roots: SharedTlsRoots,
    attestation_verifier: Arc<dyn BackendAttestationVerifier>,
    /// Shared fingerprint state — newly discovered fingerprints are pinned here
    /// so other providers and discovery cycles benefit.
    fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
    /// The pool's metrics sink, read when a counter is emitted (it can be
    /// attached after this verifier is created).
    metrics_service: Arc<std::sync::OnceLock<Arc<dyn crate::metrics::MetricsServiceTrait>>>,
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
            match self.try_pinned_fast_path(base_url, pinned_snapshot).await {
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
    async fn try_pinned_fast_path(
        &self,
        base_url: &str,
        pinned_snapshot: FingerprintState,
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
        // in a single 5-second timeout. A single budget is simpler and more
        // correct than two separate timeouts: any stall anywhere in the probe
        // should abort and fall through to the slow path within 5 s total.
        //
        // Body drain is required so reqwest can return the H2 stream to the
        // connection pool for the subsequent inference request. /v1/models
        // returns a tiny static payload (~1 KB) so this completes instantly
        // in practice.
        let supports_verbatim_request = tokio::time::timeout(Duration::from_secs(5), async {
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
    /// Create a new pool with optional API key for backend authentication
    pub fn new(api_key: Option<String>, external_configs: ExternalProvidersConfig) -> Self {
        // Single source of truth for the PCCS endpoint: build the NEAR verifier
        // from the parsed config's `pccs_url` rather than re-reading `PCCS_URL`
        // from the environment, so it can't diverge from the Chutes verifier
        // (which is constructed from the same config field).
        let pccs_url = external_configs.pccs_url.clone();
        Self {
            api_key,
            provider_mappings: Arc::new(RwLock::new(ProviderMappings::new())),
            external_configs,
            load_balancer_index: Arc::new(std::sync::RwLock::new(HashMap::new())),
            chat_id_mapping: Arc::new(RwLock::new(HashMap::new())),
            refresh_task_handle: Arc::new(Mutex::new(None)),
            external_provider_reload_generation: Arc::new(Mutex::new(0)),
            provider_failure_counts: Arc::new(std::sync::RwLock::new(HashMap::new())),
            provider_load_state: Arc::new(std::sync::RwLock::new(HashMap::new())),
            inference_url_providers: Arc::new(RwLock::new(HashMap::new())),
            inference_url_fingerprint_states: Arc::new(RwLock::new(HashMap::new())),
            tls_roots: SharedTlsRoots::load(),
            attestation_verifier: Arc::new(AttestationVerifier::near_with_pccs(pccs_url)),
            pinned_models: Arc::new(std::sync::RwLock::new(std::collections::HashSet::new())),
            pinned_providers: Arc::new(std::sync::RwLock::new(HashMap::new())),
            metrics_service: Arc::new(std::sync::OnceLock::new()),
            placement: Arc::new(std::sync::OnceLock::new()),
            placement_tuning: Arc::new(arc_swap::ArcSwap::from_pointee(
                placement::Tuning::default(),
            )),
            attested_3p_disabled: Arc::new(arc_swap::ArcSwap::from_pointee(
                inference_providers::DisabledSources::default(),
            )),
            fallback_providers: Arc::new(std::sync::RwLock::new(HashMap::new())),
            long_context_boundaries: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    /// The handle to the disabled attested third-party sources (see the field).
    pub fn attested_3p_disabled(
        &self,
    ) -> Arc<arc_swap::ArcSwap<inference_providers::DisabledSources>> {
        self.attested_3p_disabled.clone()
    }

    /// Drop providers whose source an admin has switched off (`attested_3p`
    /// kill switch). No-op fast path when nothing is disabled.
    fn drop_disabled_sources(
        &self,
        providers: Vec<Arc<InferenceProviderTrait>>,
    ) -> Vec<Arc<InferenceProviderTrait>> {
        let disabled = **self.attested_3p_disabled.load();
        if disabled == inference_providers::DisabledSources::default() {
            return providers;
        }
        providers
            .into_iter()
            .filter(|p| !disabled.contains(p.provider_source()))
            .collect()
    }

    /// The handle to the live placement tuning (see the field).
    pub fn placement_tuning(&self) -> Arc<arc_swap::ArcSwap<placement::Tuning>> {
        self.placement_tuning.clone()
    }

    /// Enable smart placement: `password` authenticates to the placement
    /// Valkey at `endpoint`, and the pin and affinity secrets are derived
    /// from it (`secrets_from`). Call once at startup, before models load,
    /// and only when both are configured. A second call is a no-op.
    pub fn set_placement(
        &self,
        password: String,
        endpoint: inference_providers::placement_io::ValkeyEndpoint,
    ) {
        let (affinity_secret, pin_secret) = crate::completions::affinity::secrets_from(&password);
        let _ = self.placement.set(PoolPlacement {
            password,
            endpoint,
            pin_secret,
            affinity_secret,
        });
    }

    /// Whether [`Self::set_placement`] was called.
    pub fn has_placement(&self) -> bool {
        self.placement.get().is_some()
    }

    /// The affinity secret derived by [`Self::set_placement`], or `None`
    /// when placement is off. The single source for the completion service.
    pub fn affinity_secret(&self) -> Option<[u8; 32]> {
        self.placement.get().map(|p| p.affinity_secret)
    }

    /// A new handle set (own `PlacementIo`, host map and `tier` placer) for
    /// one provider, or `None` when placement is not configured. Starts
    /// background tasks, so call it only for a provider that will install
    /// the handles.
    fn placement_handles(
        &self,
        tier: placement::policy::Tier,
    ) -> Option<inference_providers::placement_io::PlacementHandles> {
        let install = self.placement.get()?;
        let metrics: Arc<dyn crate::metrics::MetricsServiceTrait> = self
            .metrics_service
            .get()
            .cloned()
            .unwrap_or_else(|| Arc::new(crate::metrics::MockMetricsService));
        Some(inference_providers::placement_io::PlacementHandles::start(
            install.password.clone(),
            &install.endpoint,
            Arc::new(placement::decision::Placer::with_tuning(
                install.pin_secret,
                tier,
                self.placement_tuning.clone(),
            )),
            metrics,
        ))
    }

    /// The `(model, inference_url)` entries that get smart placement, with
    /// each entry's tier: every entry of every model. There is no model
    /// allow-list: a Fleet whose hosts publish no replica frames keeps an
    /// empty snapshot, its reader issues no Valkey reads, and its requests
    /// take the legacy path. An entry is `Long` when its declared capacity
    /// is above the model's `context_routing::base_capacity`, the same
    /// boundary that makes a request heavy, and `Base` otherwise. The tier
    /// comes from capacities, not entry order, so heavy and `Long` cannot
    /// disagree (with 3+ capacities every tier above base is `Long`).
    fn placement_targets(
        models: &[(String, String, Option<u32>)],
    ) -> HashMap<(String, String), placement::policy::Tier> {
        let mut caps: HashMap<&str, Vec<Option<u32>>> = HashMap::new();
        for (model, _, cap) in models {
            caps.entry(model.as_str()).or_default().push(*cap);
        }
        models
            .iter()
            .map(|(model, url, cap)| {
                let base = context_routing::base_capacity(caps[model.as_str()].iter().copied());
                let tier = match (base, cap) {
                    (Some(base), Some(cap)) if *cap > base => placement::policy::Tier::Long,
                    _ => placement::policy::Tier::Base,
                };
                ((model.clone(), url.clone()), tier)
            })
            .collect()
    }

    /// Attach a metrics sink for tiered-routing/fallback visibility. Set once
    /// during app setup (the pool is shared as `Arc` immediately, so this uses
    /// interior mutability rather than a `new()` arg — keeping the many test
    /// `InferenceProviderPool::new(...)` call sites untouched). A second call is
    /// a no-op.
    pub fn set_metrics_service(&self, metrics: Arc<dyn crate::metrics::MetricsServiceTrait>) {
        let _ = self.metrics_service.set(metrics);
    }

    /// Invalidate any periodic database snapshot that began before a completed
    /// admin model write. Call this before reconciling the new row into the live
    /// provider mappings, including deactivations that do not load a replacement.
    pub async fn invalidate_periodic_provider_refreshes(&self) {
        let mut generation = self.external_provider_reload_generation.lock().await;
        *generation = generation.wrapping_add(1);
    }

    fn is_registered_fallback_provider(
        &self,
        model_id: &str,
        provider: &Arc<InferenceProviderTrait>,
    ) -> bool {
        self.fallback_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(model_id)
            .is_some_and(|fallbacks| {
                fallbacks
                    .iter()
                    .any(|candidate| Arc::ptr_eq(candidate, provider))
            })
    }

    /// Preserve the existing telemetry definition of "fallback" independently
    /// from request policy. Policy only excludes explicitly registered secondary
    /// providers, while these metrics also describe retries and tier failover.
    fn served_via_fallback(
        &self,
        model_id: &str,
        attempt: usize,
        provider: &Arc<InferenceProviderTrait>,
        has_near_primary: bool,
    ) -> bool {
        let registered_fallback = self.is_registered_fallback_provider(model_id, provider);
        if registered_fallback || attempt > 0 {
            return true;
        }
        let tier = provider.tier();
        if has_near_primary {
            return tier != inference_providers::ProviderTier::Near;
        }
        tier != inference_providers::ProviderTier::Near
            && self
                .fallback_providers
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(model_id)
    }

    /// Load external providers (OpenAI, Anthropic, Gemini, etc.) into provider_mappings.
    pub async fn load_external_providers(
        &self,
        models: Vec<(String, serde_json::Value)>,
    ) -> Result<(), String> {
        let mut generation = self.external_provider_reload_generation.lock().await;
        *generation = generation.wrapping_add(1);
        let result = self.load_external_providers_inner(models).await;
        drop(generation);
        result
    }

    async fn load_external_providers_inner(
        &self,
        models: Vec<(String, serde_json::Value)>,
    ) -> Result<(), String> {
        let mut success_count = 0;
        let mut error_count = 0;

        let pinned = self
            .pinned_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut mappings = self.provider_mappings.write().await;
        for (model_name, provider_config) in models {
            // Never overwrite a pinned (out-of-band, attested) provider with a
            // DB-discovered external one (the external refresh routes here).
            if pinned.contains(&model_name) {
                warn!(model = %model_name, "Skipping external provider for a pinned (attested) model");
                continue;
            }
            match self.create_external_provider(&model_name, provider_config) {
                Ok((provider, backend_type)) => {
                    mappings
                        .model_to_providers
                        .insert(model_name.clone(), vec![provider]);
                    info!(model = %model_name, backend = %backend_type, "Registered external provider");
                    success_count += 1;
                }
                Err(e) => {
                    // A rejected external-config update must not leave an older
                    // route serving. Unknown or misspelled fields may represent
                    // a failed attempt to add a mandatory privacy restriction.
                    mappings.model_to_providers.remove(&model_name);
                    warn!(model = %model_name, error_message_len = e.len(), "Failed to register external provider");
                    error_count += 1;
                }
            }
        }

        info!(
            success = success_count,
            errors = error_count,
            "Loaded external providers"
        );

        if error_count > 0 && success_count == 0 {
            Err(format!(
                "All {} external provider(s) failed to load",
                error_count
            ))
        } else {
            Ok(())
        }
    }

    /// Check if a model has a registered provider
    pub async fn has_provider(&self, model_name: &str) -> bool {
        let mappings = self.provider_mappings.read().await;
        mappings.model_to_providers.contains_key(model_name)
    }

    /// Remove a provider by model name. Used when admin deactivates a model.
    /// Also cleans up pubkey_to_providers, load_balancer_index, and provider_failure_counts.
    pub async fn unregister_provider(&self, model_name: &str) -> bool {
        // If it was pinned, also clear the pin — otherwise DB discovery could
        // never re-register a model with this name (the insert guards skip pinned).
        self.pinned_models
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(model_name);
        // Drop any out-of-band (secondary) pinned providers too, so a later
        // discovery refresh doesn't re-attach a now-unregistered Chutes fallback.
        self.pinned_providers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(model_name);
        let mut mappings = self.provider_mappings.write().await;
        let removed_providers = mappings.model_to_providers.remove(model_name);
        if let Some(removed) = &removed_providers {
            // Prune pubkey entries pointing to the removed providers
            let removed_ptrs: std::collections::HashSet<usize> = removed
                .iter()
                .map(|p| Arc::as_ptr(p) as *const () as usize)
                .collect();
            mappings.pubkey_to_providers.retain(|_, providers| {
                providers
                    .retain(|p| !removed_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize)));
                !providers.is_empty()
            });

            // Check whether any other model still references these providers.
            // A provider Arc can serve multiple model names (e.g. aliases), so we
            // must not evict its URL-cache entries if it is still live elsewhere.
            let still_live_ptrs: std::collections::HashSet<usize> = mappings
                .model_to_providers
                .values()
                .flat_map(|ps| ps.iter().map(|p| Arc::as_ptr(p) as *const () as usize))
                .collect();
            let exclusively_removed: std::collections::HashSet<usize> = removed_ptrs
                .iter()
                .copied()
                .filter(|ptr| !still_live_ptrs.contains(ptr))
                .collect();

            // Clean up load balancer index and failure counts for removed providers
            self.load_balancer_index
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(model_name);
            self.provider_failure_counts
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|key, _| !removed_ptrs.contains(key));

            // Evict stale URL-cache and fingerprint-state entries for providers that
            // are no longer referenced by any model.  This prevents a subsequent
            // partial `load_inference_url_models` call (admin PATCH URL change) from
            // seeing a warm cache entry for the old URL and skipping re-attestation,
            // which would leave a stale provider Arc in the cache pointing to a model
            // that no longer exists.
            if !exclusively_removed.is_empty() {
                {
                    let mut cache = self.inference_url_providers.write().await;
                    cache.retain(|_, p| {
                        !exclusively_removed.contains(&(Arc::as_ptr(p) as *const () as usize))
                    });
                }
                {
                    let mut states = self.inference_url_fingerprint_states.write().await;
                    let url_cache = self.inference_url_providers.read().await;
                    states.retain(|url, _| url_cache.contains_key(url));
                }
            }

            info!(model = %model_name, "Unregistered provider");
        }
        removed_providers.is_some()
    }

    /// Register a provider for a model manually (useful for testing with mock providers)
    /// Also populates model_pub_key_mapping by fetching the attestation report
    /// Fetches attestation reports for both ECDSA and Ed25519 to support both signing algorithms
    pub async fn register_provider(&self, model_id: String, provider: Arc<InferenceProviderTrait>) {
        // Fetch signing public keys for both algorithms
        // Use "mock" as URL identifier for logging (since this is typically used for mock providers)
        let (pub_key_updates, _has_valid_attestation, _attestation_reports) =
            Self::fetch_signing_public_keys_for_both_algorithms(&provider, &model_id, "mock").await;

        // Atomic update: update both mappings together under a single lock
        let mut mappings = self.provider_mappings.write().await;
        mappings
            .model_to_providers
            .insert(model_id, vec![provider.clone()]);
        for (key, provider) in pub_key_updates {
            mappings
                .pubkey_to_providers
                .entry(key)
                .or_default()
                .push(provider);
        }
    }

    /// Reserve `model_ids` as pinned (verifiable) **before** any external/discovery
    /// load, WITHOUT attaching a provider. Fail-closed guard for configured Chutes
    /// canonical ids: marking them pinned makes [`Self::load_external_providers`]
    /// (and every periodic refresh) skip them, so a plaintext external/OpenRouter
    /// row sharing a canonical id can never register — even if the Chutes provider
    /// later fails to build (missing key / construction error). A reserved id with
    /// no attested provider then fails closed (404); it never silently serves
    /// plaintext for a model an operator configured as verifiable.
    pub fn reserve_pinned_models(&self, model_ids: &[String]) {
        let mut pinned = self
            .pinned_models
            .write()
            .unwrap_or_else(|e| e.into_inner());
        for id in model_ids {
            pinned.insert(id.clone());
        }
    }

    /// Registers an out-of-band provider with an explicit, provider-neutral
    /// routing role. The provider is recorded in [`Self::pinned_providers`] so
    /// each discovery refresh re-attaches it after rebuilding discovered
    /// backends, and its name is added to [`Self::pinned_models`] so refresh
    /// guards never evict it. The configured role remains stable even while a
    /// primary provider is absent.
    ///
    /// Unlike [`Self::register_provider`], this does NOT run signing-key attestation
    /// discovery (Chutes has no signing-address pubkey and verifies its backend
    /// per request) and so does NOT populate `pubkey_to_providers`. Providers
    /// that enforce keys during request-time discovery can opt into routing via
    /// `supports_per_request_pubkey_routing`, independently of that signing-key map.
    pub async fn register_pinned_provider(
        &self,
        model_id: String,
        provider: Arc<InferenceProviderTrait>,
        max_context_tokens: Option<u32>,
        role: ProviderPoolRole,
    ) {
        let ptr = Arc::as_ptr(&provider) as *const () as usize;
        // Declared context window (e.g. a configured model suffix) so
        // context-length routing knows whether this provider can take a long
        // request. `None` = no declared limit (never filtered by size).
        if let Some(ctx) = max_context_tokens {
            let mut states = self
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states.entry(ptr).or_default().max_context_tokens = Some(ctx);
        }
        self.pinned_models
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.clone());
        {
            // Dedup by Arc pointer here too (symmetric with model_to_providers
            // below) so a repeated registration can't stack duplicate providers
            // that every refresh would re-attach.
            let mut pinned_providers = self
                .pinned_providers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let entry = pinned_providers.entry(model_id.clone()).or_default();
            if !entry
                .iter()
                .any(|p| Arc::as_ptr(p) as *const () as usize == ptr)
            {
                entry.push(provider.clone());
            }
        }
        if role == ProviderPoolRole::Fallback {
            let mut fallback_providers = self
                .fallback_providers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let entry = fallback_providers.entry(model_id.clone()).or_default();
            if !entry
                .iter()
                .any(|p| Arc::as_ptr(p) as *const () as usize == ptr)
            {
                entry.push(provider.clone());
            }
        } else {
            let mut fallback_providers = self
                .fallback_providers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = fallback_providers.get_mut(&model_id) {
                entry.retain(|candidate| !Arc::ptr_eq(candidate, &provider));
                if entry.is_empty() {
                    fallback_providers.remove(&model_id);
                }
            }
        }
        let mut mappings = self.provider_mappings.write().await;
        let entry = mappings
            .model_to_providers
            .entry(model_id.clone())
            .or_default();
        // Avoid a duplicate if this exact Arc is somehow already present.
        if !entry
            .iter()
            .any(|p| Arc::as_ptr(p) as *const () as usize == ptr)
        {
            entry.push(provider);
        }
    }

    /// Reclassify every pinned provider for a model from the current catalog
    /// routing configuration. An inference URL represents a separate primary
    /// fleet; without one, a pinned provider is primary only when its concrete
    /// provider source owns the catalog row.
    ///
    /// This is called after live admin catalog updates so request policy does
    /// not retain the role that happened to be assigned at process startup.
    pub fn refresh_pinned_provider_roles_from_catalog(
        &self,
        model_id: &str,
        catalog_provider_type: &str,
        has_inference_url: bool,
    ) {
        let pinned = self
            .pinned_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(model_id)
            .cloned()
            .unwrap_or_default();
        if pinned.is_empty() {
            return;
        }

        let mut fallback_providers = self
            .fallback_providers
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let fallbacks = pinned
            .into_iter()
            .filter(|provider| {
                ProviderPoolRole::from_catalog(
                    provider.provider_source(),
                    catalog_provider_type,
                    has_inference_url,
                ) == ProviderPoolRole::Fallback
            })
            .collect::<Vec<_>>();
        if fallbacks.is_empty() {
            fallback_providers.remove(model_id);
        } else {
            fallback_providers.insert(model_id.to_string(), fallbacks);
        }
    }

    /// Backward-compatible convenience for callers that explicitly register a
    /// pinned fallback. Standalone providers should use
    /// [`Self::register_pinned_provider`] with [`ProviderPoolRole::Primary`].
    pub async fn register_pinned_secondary_provider(
        &self,
        model_id: String,
        provider: Arc<InferenceProviderTrait>,
        max_context_tokens: Option<u32>,
    ) {
        self.register_pinned_provider(
            model_id,
            provider,
            max_context_tokens,
            ProviderPoolRole::Fallback,
        )
        .await;
    }

    /// Whether `model_name` is currently registered as a **pinned** (out-of-band)
    /// provider. The admin PATCH path uses this to avoid tearing down a pinned
    /// provider (e.g. Chutes): pinned providers are registered from config at
    /// startup and are not re-registered by the DB-discovery (inference-url /
    /// external) paths, so unregistering one on a metadata/activation update would
    /// leave an active catalog row with no serving provider until restart.
    pub fn is_pinned(&self, model_name: &str) -> bool {
        self.pinned_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(model_name)
    }

    /// Register multiple providers for multiple models (useful for testing)
    /// Also populates model_pub_key_mapping by fetching attestation reports
    /// Fetches attestation reports for both ECDSA and Ed25519 to support both signing algorithms
    pub async fn register_providers(&self, providers: Vec<(String, Arc<InferenceProviderTrait>)>) {
        // Phase 1: Collect attestation reports and public keys (no locks held)
        let mut pub_key_updates: Vec<(String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut model_providers: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();

        for (model_id, provider) in providers {
            // Fetch signing public keys for both algorithms to populate model_pub_key_mapping
            // Use "mock" as URL identifier for logging (since this is typically used for mock providers)
            let (keys, _has_valid_attestation, _attestation_reports) =
                Self::fetch_signing_public_keys_for_both_algorithms(&provider, &model_id, "mock")
                    .await;
            pub_key_updates.extend(keys);

            model_providers.entry(model_id).or_default().push(provider);
        }

        // Phase 2: Atomic bulk update of both mappings under a single lock
        // This ensures consistency - both mappings are updated together
        {
            let pinned = self
                .pinned_models
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let mut mappings = self.provider_mappings.write().await;
            for (model_id, providers) in model_providers {
                // Don't clobber a pinned (attested) provider (see register_pinned_secondary_provider).
                if pinned.contains(&model_id) {
                    warn!(model = %model_id, "Skipping register_providers for a pinned model");
                    continue;
                }
                mappings.model_to_providers.insert(model_id, providers);
            }
            for (key, provider) in pub_key_updates {
                mappings
                    .pubkey_to_providers
                    .entry(key)
                    .or_default()
                    .push(provider);
            }
        }
    }

    /// Fetch signing public keys for both ECDSA and Ed25519 algorithms
    ///
    /// Attempts to fetch attestation reports for both signing algorithms and returns
    /// all available signing public keys. Requests `include_tls_fingerprint=true` so
    /// the attestation binds the TLS certificate SPKI to the TDX report.
    ///
    /// # Arguments
    /// * `provider` - The inference provider to fetch the attestation reports from
    /// * `model_name` - The model name to request attestation for
    /// * `url` - Optional URL for logging purposes (can be empty string if not available)
    ///
    /// # Returns
    /// * Tuple of (signing_public_keys, has_valid_attestation, attestation_reports) where:
    ///   - `signing_public_keys`: Vector of (signing_public_key, provider) tuples for all available algorithms
    ///   - `has_valid_attestation`: True if at least one attestation report was successfully fetched
    ///   - `attestation_reports`: The raw attestation reports for further verification (TDX, GPU, image hash)
    async fn fetch_signing_public_keys_for_both_algorithms(
        provider: &Arc<InferenceProviderTrait>,
        model_name: &str,
        url: &str,
    ) -> (
        Vec<(String, Arc<InferenceProviderTrait>)>,
        bool,
        Vec<serde_json::Map<String, serde_json::Value>>,
    ) {
        let mut pub_key_updates = Vec::new();
        let mut has_valid_attestation = false;
        let mut attestation_reports = Vec::new();

        // Fetch for ECDSA
        if let Some(attestation_report) = Self::fetch_attestation_report_with_retry_for_algo(
            provider,
            model_name,
            url,
            Some("ecdsa"),
        )
        .await
        {
            has_valid_attestation = true;
            if let Some(signing_public_key) = attestation_report
                .get("signing_public_key")
                .and_then(|v| v.as_str())
            {
                pub_key_updates.push((signing_public_key.to_string(), provider.clone()));
            }
            attestation_reports.push(attestation_report);
        }

        // Fetch for Ed25519
        if let Some(attestation_report) = Self::fetch_attestation_report_with_retry_for_algo(
            provider,
            model_name,
            url,
            Some("ed25519"),
        )
        .await
        {
            has_valid_attestation = true;
            if let Some(signing_public_key) = attestation_report
                .get("signing_public_key")
                .and_then(|v| v.as_str())
            {
                pub_key_updates.push((signing_public_key.to_string(), provider.clone()));
            }
            attestation_reports.push(attestation_report);
        }

        (pub_key_updates, has_valid_attestation, attestation_reports)
    }

    /// Fetch attestation report with retries for a specific signing algorithm
    ///
    /// Retries up to 3 times with exponential backoff (100ms, 200ms, 400ms).
    /// This prevents providers from being excluded from the pool due to transient network issues.
    ///
    /// # Arguments
    /// * `provider` - The inference provider to fetch the attestation report from
    /// * `model_name` - The model name to request attestation for
    /// * `url` - Optional URL for logging purposes (can be empty string if not available)
    /// * `signing_algo` - Optional signing algorithm ("ecdsa" or "ed25519")
    ///
    /// # Returns
    /// * `Some(attestation_report)` if successful after retries
    /// * `None` if all retry attempts failed
    async fn fetch_attestation_report_with_retry_for_algo(
        provider: &Arc<InferenceProviderTrait>,
        model_name: &str,
        url: &str,
        signing_algo: Option<&str>,
    ) -> Option<serde_json::Map<String, serde_json::Value>> {
        const MAX_ATTEMPTS: u32 = 3;
        const INITIAL_DELAY_MS: u64 = 100;

        for attempt in 0..MAX_ATTEMPTS {
            match provider
                .get_attestation_report(
                    model_name.to_string(),
                    signing_algo.map(|s| s.to_string()),
                    None,
                    None,
                    true,
                )
                .await
            {
                Ok(report) => {
                    if attempt > 0 {
                        tracing::debug!(
                            model = %model_name,
                            url = %url,
                            attempt = attempt + 1,
                            "Successfully fetched attestation report after retry"
                        );
                    }
                    return Some(report);
                }
                Err(e) => {
                    if attempt < MAX_ATTEMPTS - 1 {
                        // Exponential backoff: 100ms, 200ms, 400ms
                        let delay_ms = INITIAL_DELAY_MS * (1 << attempt);
                        tracing::debug!(
                            model = %model_name,
                            url = %url,
                            attempt = attempt + 1,
                            max_attempts = MAX_ATTEMPTS,
                            delay_ms = delay_ms,
                            error_kind = Self::attestation_error_kind(&e),
                            "Failed to fetch attestation report, retrying..."
                        );
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    } else {
                        tracing::warn!(
                            model = %model_name,
                            url = %url,
                            attempts = MAX_ATTEMPTS,
                            error_kind = Self::attestation_error_kind(&e),
                            "Provider failed to return attestation report after retries, excluding from pool"
                        );
                    }
                }
            }
        }

        None
    }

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
    /// Rapid eviction: when every healthy backend's distinct fingerprint was
    /// verified and no probe failed, the pin set is REPLACED with the observed
    /// set — a backend that just went unhealthy or had its cert rotated is
    /// dropped from the pin set within one refresh interval. On partial
    /// coverage (any failure, or fewer distinct fingerprints than the reported
    /// healthy count) we fall back to additive merging so a transient hiccup
    /// doesn't evict verified fingerprints we just couldn't reconfirm.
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

    /// One fast count poll over every inference_url provider (see
    /// `InferenceProvider::poll_backend_count`; only Fleets whose placement
    /// hosts have published are read). A changed count is stored by the
    /// provider at once, which makes its placement legacy until
    /// rediscovery. Returns the models whose count changed or whose host
    /// map was built for another count: both need a rediscovery.
    async fn poll_backend_counts(&self, client: &reqwest::Client) -> Vec<String> {
        let providers: Vec<Arc<InferenceProviderTrait>> = self
            .inference_url_providers
            .read()
            .await
            .values()
            .cloned()
            .collect();
        let polls = futures::future::join_all(
            providers
                .iter()
                .map(|provider| provider.poll_backend_count(client)),
        )
        .await;
        use inference_providers::CountPoll;
        let changed: Vec<(usize, CountPoll)> = providers
            .iter()
            .zip(polls)
            .filter(|(_, poll)| matches!(poll, CountPoll::Changed { .. } | CountPoll::HostMapStale))
            .map(|(provider, poll)| (Arc::as_ptr(provider) as *const () as usize, poll))
            .collect();
        if changed.is_empty() {
            return Vec::new();
        }
        let mappings = self.provider_mappings.read().await;
        let mut models = Vec::new();
        for (model, list) in &mappings.model_to_providers {
            let poll = list.iter().find_map(|p| {
                let ptr = Arc::as_ptr(p) as *const () as usize;
                changed
                    .iter()
                    .find(|(c, _)| *c == ptr)
                    .map(|(_, poll)| *poll)
            });
            match poll {
                Some(CountPoll::Changed { old, new }) => {
                    info!(model = %model, old, new, "count_changed");
                    models.push(model.clone());
                }
                Some(_) => models.push(model.clone()),
                None => {}
            }
        }
        models
    }

    /// Re-run discovery for `model` after a count change: its catalog
    /// entries are reloaded as a partial batch, the same path an admin PATCH
    /// takes, so every probe runs exactly as in the periodic refresh. `false`
    /// when the catalog could not be read (the model stays pending). A model
    /// no longer in the catalog has nothing to reload: `true`.
    async fn rediscover_model(&self, source: &dyn ExternalModelsSource, model: &str) -> bool {
        match source.fetch_inference_url_models().await {
            Ok(models) => {
                let entries: Vec<_> = models
                    .into_iter()
                    .filter(|(name, _, _)| name == model)
                    .collect();
                if !entries.is_empty() {
                    self.load_inference_url_models(entries, true).await;
                }
                true
            }
            Err(e) => {
                warn!(
                    model = %model,
                    error_message_len = e.len(),
                    "Failed to read inference_url models for count-change rediscovery"
                );
                false
            }
        }
    }

    /// The fast count poll: every [`COUNT_POLL_INTERVAL`], read the healthy
    /// count of every Fleet whose placement hosts have published, and spawn
    /// a rediscovery for each model that needs one (see
    /// [`CountRediscovery`]). Runs beside the periodic refresh, so a long
    /// refresh never stalls it, and reloads run off this task.
    async fn count_poll_loop(
        pool: Arc<Self>,
        source: Arc<dyn ExternalModelsSource>,
        client: reqwest::Client,
    ) {
        let state = Arc::new(std::sync::Mutex::new(CountRediscovery::default()));
        let mut ticker = tokio::time::interval(COUNT_POLL_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            if !pool.has_placement() {
                continue;
            }
            let changed = pool.poll_backend_counts(&client).await;
            let due = {
                let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
                state.mark_pending(changed);
                state.take_due(std::time::Instant::now())
            };
            for model in due {
                let pool = pool.clone();
                let source = source.clone();
                let mut run = RediscoveryRun {
                    state: state.clone(),
                    model,
                    ok: false,
                };
                tokio::spawn(async move {
                    let ok = pool.rediscover_model(source.as_ref(), &run.model).await;
                    run.record(ok);
                });
            }
        }
    }

    async fn discover_model(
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
                    if let Some(probe) = backend_probe(
                        binding,
                        &report,
                        backend_index,
                        &algo,
                        verified.replica_report_key.as_ref(),
                    ) {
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

    async fn get_providers_for_model(
        &self,
        model_id: &str,
    ) -> Option<Vec<Arc<InferenceProviderTrait>>> {
        let mappings = self.provider_mappings.read().await;
        mappings.model_to_providers.get(model_id).cloned()
    }

    /// Store a mapping of chat_id to provider.
    /// `pub(crate)` (not `pub`) so attestation lifecycle unit tests can seed a
    /// chat_id → provider pin; production writes stay inside this module.
    pub(crate) async fn store_chat_id_mapping(
        &self,
        chat_id: String,
        provider: Arc<dyn InferenceProvider + Send + Sync>,
    ) {
        // The answer of this provider call is billed under the request's current attempt.
        crate::usage_sink::note_served_chat(&chat_id);
        let mut mapping = self.chat_id_mapping.write().await;
        mapping.insert(chat_id.clone(), provider);
        tracing::debug!("Stored chat_id mapping: {}", chat_id);
    }

    /// Lookup provider by chat_id
    pub async fn get_provider_by_chat_id(
        &self,
        chat_id: &str,
    ) -> Option<Arc<dyn InferenceProvider + Send + Sync>> {
        let mapping = self.chat_id_mapping.read().await;
        mapping.get(chat_id).cloned()
    }

    /// Return the trust tier of the provider that served a given streaming completion.
    /// The pool stores a chat_id → provider mapping when a stream starts; callers
    /// (e.g. the API route building response headers) can use this to know whether
    /// the request was served by NEAR's own fleet or a Chutes fallback.
    ///
    /// Returns `None` if no mapping exists (e.g. stream failed before the first chunk
    /// carried a chat_id).
    pub async fn get_serving_provider_for_chat_id(
        &self,
        chat_id: &str,
    ) -> Option<inference_providers::ServingProvider> {
        let mapping = self.chat_id_mapping.read().await;
        mapping
            .get(chat_id)
            .map(|p| inference_providers::ServingProvider::of(p.as_ref()))
    }

    /// Get providers with load balancing support
    ///
    /// This function handles provider selection based on model_id and optional model_pub_key:
    /// - Gets providers by model_id first
    /// - If model_pub_key is provided: Filters providers by public key
    /// - Applies round-robin load balancing
    ///
    /// Returns providers with the round-robin selected one first, followed by others for fallback.
    async fn get_providers_with_fallback(
        &self,
        model_id: &str,
        model_pub_key: Option<&str>,
        hints: &ChatRoutingHints,
    ) -> Option<Vec<Arc<InferenceProviderTrait>>> {
        let mappings = self.provider_mappings.read().await;

        // Get providers by model_id first
        let model_providers = mappings.model_to_providers.get(model_id)?.clone();
        // Drop the long-context tier from the model's whole provider set,
        // before the signing-key filter below: a pinned key must not reach it.
        let model_providers = if hints.long_context_allowed {
            model_providers
        } else {
            self.drop_long_context_tier(model_id, model_providers)
        };

        // Filter by model_pub_key if provided
        let providers = if let Some(pub_key) = model_pub_key {
            // Use the existing 'mappings' lock instead of acquiring it again
            let pub_key_providers = mappings.pubkey_to_providers.get(pub_key);

            // Signing-key providers must be in both maps. A provider with
            // request-time key discovery (Chutes) enforces the exact pin itself;
            // do not cache its rotating instance keys in the signing-key map.
            let filtered: Vec<Arc<InferenceProviderTrait>> = model_providers
                .iter()
                .filter(|model_provider| {
                    pub_key_providers.is_some_and(|providers| {
                        providers
                            .iter()
                            .any(|pub_provider| Arc::ptr_eq(model_provider, pub_provider))
                    }) || model_provider.supports_per_request_pubkey_routing(pub_key)
                })
                .cloned()
                .collect();

            if filtered.is_empty() {
                return None;
            }

            filtered
        } else {
            model_providers
        };
        drop(mappings);

        // Trust-tier safety: a model that can be served by an attested provider
        // (NEAR's own fleet `Near`, or an attested third party like Chutes
        // `Attested3p`) is a *verifiable* model and must NEVER fall back to a
        // non-attested (plaintext) provider — that would silently break the
        // verifiable promise. So whenever any attested provider is present, drop
        // every `NonAttested` one: a verifiable request then fails closed (only
        // attested providers are ever tried) instead of downgrading to plaintext
        // when the attested backends are unhealthy. Pure non-attested models (no
        // attested provider at all, e.g. OpenAI/Anthropic) are unaffected.
        let providers = if providers.iter().any(|p| p.tier().is_attested()) {
            providers
                .into_iter()
                .filter(|p| p.tier().is_attested())
                .collect::<Vec<_>>()
        } else {
            providers
        };

        // An admitted request is served only by what its route allows: a provider whose type
        // a route candidate names, or a provider registered as a fallback for the model when
        // the route allows fallback (an attested third party behind the platform's own fleet
        // is such a fallback; the route lists catalog rows, not it). The route's fallback
        // permission holds on every path, not only where the caller passes it as a hint.
        let route = crate::usage_sink::admitted_route();
        let fallback_disabled =
            hints.fallback_disabled || route.as_ref().is_some_and(|route| !route.fallback);
        let providers = if fallback_disabled {
            providers
                .into_iter()
                .filter(|candidate| !self.is_registered_fallback_provider(model_id, candidate))
                .collect()
        } else {
            providers
        };
        let providers = match &route {
            Some(route) => providers
                .into_iter()
                .filter(|candidate| {
                    route.names(candidate.provider_source())
                        || self.is_registered_fallback_provider(model_id, candidate)
                })
                .collect(),
            None => providers,
        };

        let providers = self.drop_disabled_sources(providers);

        if providers.is_empty() {
            // The model exists, but its only eligible providers were excluded by
            // request policy. Preserve that distinction from an unknown model.
            return Some(providers);
        }

        if providers.len() == 1 {
            return Some(providers);
        }

        // Order providers by (context fit, health, trust tier, latency, best-fit
        // capacity), then round-robin WITHIN the leading group. The leading group is
        // the providers tied on that full key: typically a NEAR-served model's own
        // healthy, fast attested fleet of one capacity. Requests rotate evenly
        // among them and only fall through to the next tier (an attested third
        // party like Chutes), to slower or demoted providers, when the leading
        // group can't fulfill the request. Rotating within the group (rather than
        // over the full list before sorting) keeps same-tier load balancing even.
        //   tier rank: Near (0) < Attested3p (1) < NonAttested (2)
        const MAX_CONSECUTIVE_FAILURES: u32 = 10;
        fn tier_rank(p: &Arc<InferenceProviderTrait>) -> u8 {
            match p.tier() {
                inference_providers::ProviderTier::Near => 0,
                inference_providers::ProviderTier::Attested3p => 1,
                inference_providers::ProviderTier::NonAttested => 2,
            }
        }
        // (context_overflow, demoted, tier_rank, latency_demoted): prefer capable, healthy, NEAR, fast.
        let (mut ordered, group_len) = {
            let counts = self
                .provider_failure_counts
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let states = self
                .provider_load_state
                .read()
                .unwrap_or_else(|e| e.into_inner());

            // Warmed-up TTFT minimum per trust tier: latency demotion compares a
            // provider only with its own tier, so a fast attested fallback can
            // never demote NEAR (spec §3.8, reverses #838's cross-tier soft demotion).
            let mut min_ttft_by_tier: HashMap<inference_providers::ProviderTier, f64> =
                HashMap::new();
            for p in providers.iter() {
                let ptr = Arc::as_ptr(p) as *const () as usize;
                if let Some(s) = states
                    .get(&ptr)
                    .filter(|s| s.ttft_samples >= TTFT_WARMUP_SAMPLES && s.ttft_ewma_ms > 0.0)
                {
                    let e = min_ttft_by_tier.entry(p.tier()).or_insert(f64::MAX);
                    *e = e.min(s.ttft_ewma_ms);
                }
            }

            // Sort key: (context_overflow, hard_demoted, tier_rank, latency_demoted,
            // capacity_rank, source_rank). Lower = preferred. Tier ranks above latency so backups
            // stay backups: a slow-but-healthy NEAR still leads an attested fallback,
            // while a slow replica still sheds to faster siblings of its own tier.
            // The trailing capacity rank makes
            // ordering BEST-FIT within an otherwise-equal group: for a model with
            // two NEAR tiers (e.g. glm-5.2's 262k fleet + single-host 1M tier),
            // short requests prefer the smaller/plentiful fleet instead of
            // round-robining onto the long-context host, which stays their
            // retryable-5xx failover and the primary home for oversized requests
            // (whose context_overflow flag sorts the small fleet last). Inside the
            // OVERFLOW group the rank inverts to biggest-capacity-first: when the
            // (over-)estimate exceeds every declared window, the provider closest
            // to fitting — which may well serve the real, smaller request — must
            // be tried before a guaranteed-400 small fleet. Models whose providers
            // all share one capacity (or declare none) order exactly as before.
            let key_of = |p: &Arc<InferenceProviderTrait>| -> (u8, u8, u8, u8, u32, u8) {
                let ptr = Arc::as_ptr(p) as *const () as usize;
                let failures = counts.get(&ptr).copied().unwrap_or(0);
                let (ttft_ewma_ms, ttft_samples, max_context_tokens) = states
                    .get(&ptr)
                    .map(|s| (s.ttft_ewma_ms, s.ttft_samples, s.max_context_tokens))
                    .unwrap_or((0.0, 0, None));

                let demoted = u8::from(failures >= MAX_CONSECUTIVE_FAILURES);
                // Provider can't handle the estimated request size.
                let context_overflow = u8::from(
                    hints
                        .estimated_tokens
                        .zip(max_context_tokens)
                        .is_some_and(|(req, cap)| req > cap),
                );
                // Provider's TTFT EMA is significantly worse than the fastest peer of its tier.
                let min_ttft_ms = min_ttft_by_tier.get(&p.tier()).copied().unwrap_or(f64::MAX);
                let latency_demoted = u8::from(
                    ttft_samples >= TTFT_WARMUP_SAMPLES
                        && ttft_ewma_ms > TTFT_SLOW_FLOOR_MS
                        && min_ttft_ms.is_finite()
                        && ttft_ewma_ms > TTFT_SLOW_RATIO * min_ttft_ms,
                );
                let capacity = max_context_tokens.unwrap_or(u32::MAX);
                let capacity_rank = if context_overflow == 1 {
                    // Nothing fits (per the estimate): closest-to-fitting first.
                    u32::MAX - capacity
                } else {
                    // Fitting providers: smallest sufficient window first.
                    capacity
                };
                // Tie-break after best-fit: Chutes (0) is the first failover, so the
                // rotated leading group never mixes it with Tinfoil (1).
                let source_rank =
                    u8::from(p.provider_source() == inference_providers::ProviderSource::Tinfoil);
                (
                    context_overflow,
                    demoted,
                    tier_rank(p),
                    latency_demoted,
                    capacity_rank,
                    source_rank,
                )
            };
            let mut ordered = providers;
            ordered.sort_by_key(&key_of); // stable sort
            let head_key = key_of(&ordered[0]);
            let group_len = ordered.iter().take_while(|p| key_of(p) == head_key).count();
            (ordered, group_len)
        };

        // Select within the leading group. When the request carries a prefix hash
        // (computed from the first message(s)), use it for consistent placement so
        // same-prefix requests land on the same backend — maximising KV-cache hits.
        // Fall back to round-robin for requests without a meaningful prefix.
        if group_len > 1 {
            let index_key = if let Some(pub_key) = model_pub_key {
                format!("pubkey:{}", pub_key)
            } else {
                format!("id:{}", model_id)
            };
            let rot = if let Some(hash) = hints.prefix_hash {
                // Consistent prefix-based placement: don't advance the round-robin counter.
                (hash as usize) % group_len
            } else {
                let mut indices = self
                    .load_balancer_index
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let index = indices.entry(index_key).or_insert(0);
                let r = *index % group_len;
                *index = (*index + 1) % group_len;
                r
            };
            ordered[..group_len].rotate_left(rot);
        }

        tracing::debug!(
            providers_count = ordered.len(),
            leading_group = group_len,
            "Prepared providers for fallback (tier, then latency, then capacity; round-robin within leading group)"
        );

        Some(ordered)
    }

    /// Sanitize a CompletionError by preserving its variant structure while sanitizing messages
    fn sanitize_completion_error(error: CompletionError, model_id: &str) -> CompletionError {
        // Helper to sanitize message and format with model_id context
        let sanitize_and_format = |msg: &str| -> String {
            let sanitized = Self::sanitize_error_message(msg);
            format!("Provider failed for model '{}': {}", model_id, sanitized)
        };

        match error {
            CompletionError::Admission { .. } => error,
            CompletionError::HttpError {
                status_code: 409,
                ref message,
                is_external: false,
            } if message == inference_providers::attested::nearai::ephemeral::STALE_MODEL_KEY => {
                error
            }
            CompletionError::HttpError {
                status_code: 429 | 503,
                ref message,
                is_external: false,
            } if message == inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE => error,
            CompletionError::HttpError {
                status_code,
                message,
                is_external,
            } => {
                // For HttpError, sanitize the message and include model_id context
                // Preserve status_code and is_external for proper error mapping
                CompletionError::HttpError {
                    status_code,
                    message: sanitize_and_format(&message),
                    is_external,
                }
            }
            CompletionError::CompletionError(msg) => {
                CompletionError::CompletionError(sanitize_and_format(&msg))
            }
            CompletionError::InvalidResponse(msg) => {
                CompletionError::InvalidResponse(sanitize_and_format(&msg))
            }
            CompletionError::Unknown(msg) => CompletionError::Unknown(sanitize_and_format(&msg)),
            CompletionError::ClientMediaError(msg) => {
                CompletionError::ClientMediaError(sanitize_and_format(&msg))
            }
            CompletionError::NoPubKeyProvider(msg) => {
                CompletionError::NoPubKeyProvider(sanitize_and_format(&msg))
            }
            CompletionError::E2eeReplay(msg) => {
                CompletionError::E2eeReplay(sanitize_and_format(&msg))
            }
            // Timeout carries no caller-controlled string, so there's nothing to
            // sanitize. Keep the structured fields intact so the route handler can
            // surface a precise message.
            CompletionError::Timeout {
                operation,
                timeout_seconds,
            } => CompletionError::Timeout {
                operation,
                timeout_seconds,
            },
        }
    }

    /// Stable label for a CompletionError variant, for log indexing.
    /// Safe to log: contains no caller-controlled content.
    fn classify_error_kind(error: &CompletionError) -> &'static str {
        match error {
            CompletionError::Admission { .. } => "admission",
            CompletionError::CompletionError(_) => "completion_error",
            CompletionError::HttpError { status_code, .. } => match status_code {
                500..=599 => "http_5xx",
                429 => "http_429",
                408 => "http_408",
                400..=499 => "http_4xx",
                _ => "http_other",
            },
            CompletionError::InvalidResponse(_) => "invalid_response",
            CompletionError::Unknown(_) => "unknown",
            CompletionError::ClientMediaError(_) => "client_media_error",
            CompletionError::NoPubKeyProvider(_) => "no_pubkey_provider",
            CompletionError::E2eeReplay(_) => "e2ee_replay",
            CompletionError::Timeout { .. } => "timeout",
        }
    }

    /// Inference engines (vLLM, SGLang) return HTTP 500 when they fail to
    /// fetch or decode a multimodal media URL supplied by the client. The
    /// upstream status is 5xx but the *cause* is a permanent client-input
    /// error — retrying the same payload re-runs the same fetch and produces
    /// the same failure. Treat these as non-retryable so one broken URL
    /// from a client doesn't get amplified into 4x backend work.
    fn is_client_media_fetch_error(message: &str) -> bool {
        // ASCII-only lowercase: the markers are all ASCII and this path can
        // run at high volume during a malformed-media incident.
        let lower = message.to_ascii_lowercase();
        // Pure decode-side failures: the engine fetched the bytes but could not
        // parse them. There is NO fetch HTTP status involved — these are
        // unconditionally permanent client-input faults (a corrupt/unsupported
        // payload re-decodes identically). NOTE: `loading image/video data` is
        // deliberately NOT here. It is the SGLang/vLLM *prefix* for BOTH a decode
        // failure (`... cannot identify image file`, caught here) AND a fetch
        // failure (`... NNN Client Error`, status-gated below). Treating it as
        // decode-only would mis-map a transient `loading IMAGE data ... 503
        // Client Error` to a client 400 — the exact regression the status gate
        // exists to prevent (PR #721 review).
        if lower.contains("cannot identify image file")
            || lower.contains("failed to open input buffer")
        {
            return true;
        }
        // Fetch-side failures: the engine reached out to the client-supplied URL
        // and the *remote host* answered. Only an explicit upstream 4xx is a
        // permanent client-input fault (Wikimedia's 400 for a disallowed
        // User-Agent, a 403, a 404 for a stale URL — retrying the identical URL
        // re-triggers the same rejection). A 5xx (or an indeterminate status)
        // from the remote host is a transient backend problem and MUST remain
        // retryable, so we gate every fetch-side marker on a determinable 4xx.
        // See cloud-api#606 (positive 4xx) and PR #721 review (5xx must retry).
        let has_fetch_marker = lower.contains("failed to fetch image")
            || lower.contains("failed to fetch video")
            || lower.contains("error fetching image")
            || lower.contains("error fetching video")
            || lower.contains("failed to load image")
            || lower.contains("failed to load video")
            || lower.contains("clientresponseerror")
            || lower.contains("client error:")
            // aiohttp wrapper format observed when the inference engine collapses
            // a client-fetch status into a 500: `HTTP error 500: NNN, message=...`.
            || lower.contains("http error 500:")
            // SGLang/vLLM media-load prefix that carries a fetch status in its
            // fetch-failure form (`loading IMAGE data ... NNN Client Error`); the
            // decode form (`... cannot identify image file`) has no status and is
            // already caught above, so status-gating these here is safe.
            || lower.contains("loading image data")
            || lower.contains("loading video data");
        has_fetch_marker
            && Self::extract_fetch_status(&lower).is_some_and(|s| (400..500).contains(&s))
    }

    /// Extract the *upstream fetch* HTTP status embedded in an inference-engine
    /// error message, across the phrasings vLLM/SGLang/aiohttp produce:
    ///
    /// - aiohttp wrapper: `HTTP error 500: 503, message='...', url='http...'`
    /// - aiohttp exception: `ClientResponseError, status=503, message='...'`
    /// - aiohttp `raise_for_status()` str: `400, message='Bad Request', url='...'`
    /// - requests/urllib: `503 Client Error: ... for url: http...`
    ///
    /// Returns `None` when no status is determinable (then the caller keeps the
    /// error retryable). Input is expected ASCII-lowercased.
    fn extract_fetch_status(lower: &str) -> Option<u16> {
        // Each pattern captures the *upstream fetch* status from one specific
        // phrasing. We deliberately do NOT match a bare 3-digit number: the
        // aiohttp wrapper's outer envelope is always "http error 500:", and we
        // must capture the inner status (e.g. the `400` in `HTTP error 500:
        // 400, ...`), never the outer 500. Pattern 4 (`NNN, message=`) is
        // anchored to the literal `, message=` that immediately follows the
        // status in aiohttp's `ClientResponseError.__str__`; the wrapper's outer
        // `500` is followed by `: `, not `, message=`, so it can never match it.
        static FETCH_STATUS: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        let re = FETCH_STATUS.get_or_init(|| {
            Regex::new(
                // 1. aiohttp wrapper:            `http error 500: 400, message=`
                // 2. aiohttp exception:          `clientresponseerror, status=400`
                // 3. requests/urllib:            `400 client error: ... for url`
                // 4. aiohttp raise_for_status(): `400, message='bad request', url=`
                r"http error 500:\s*(\d{3})\b|status=(\d{3})\b|\b(\d{3}) client error:|\b(\d{3}), message=",
            )
            .expect("static regex compiles")
        });
        for caps in re.captures_iter(lower) {
            let code = caps
                .get(1)
                .or_else(|| caps.get(2))
                .or_else(|| caps.get(3))
                .or_else(|| caps.get(4))
                .and_then(|m| m.as_str().parse::<u16>().ok());
            if let Some(code) = code {
                if (400..600).contains(&code) {
                    return Some(code);
                }
            }
        }
        None
    }

    /// A provider's "this model isn't served here" response — OpenAI-compatible
    /// engines (vLLM/SGLang) answer an unknown model with a 404/400 like
    /// "The model `X` does not exist." Unlike a genuine client 4xx (bad params),
    /// this is NOT the request's fault: a *different* provider for the same
    /// canonical id (e.g. a Chutes fallback) may serve the model. So the inner
    /// loop falls through to the next provider instead of fast-returning, while
    /// staying non-retryable for the round (re-hitting the same provider would
    /// just repeat the answer, and it's not a backend-health signal).
    ///
    /// Fixes nearai/cloud-api#797: a NEAR backend that didn't recognize a renamed
    /// canonical id (`z-ai/glm-5.1`) 4xx'd and the request never reached the
    /// configured Chutes fallback.
    fn is_model_not_found_error(status_code: u16, message: &str) -> bool {
        if status_code != 400 && status_code != 404 {
            return false;
        }
        let m = message.to_ascii_lowercase();
        m.contains("model_not_found")
            || (m.contains("model") && (m.contains("does not exist") || m.contains("not found")))
    }

    /// A 400 whose body says the input exceeds THIS backend's context window
    /// (vLLM/SGLang phrasings: "maximum context length", "longer than the
    /// model's context length", "input length ... exceeds"). With tiered
    /// context routing, a sibling provider may have a bigger window — so,
    /// like [`Self::is_model_not_found_error`], this escapes the 4xx
    /// fast-return and falls through to the next provider. It stays
    /// non-retryable (same provider is never re-tried, failure counter
    /// untouched — the backend is healthy, the request just doesn't fit).
    /// These bodies carry token counts, never message content. A wording
    /// miss simply restores the old fast-return behavior.
    fn is_context_length_exceeded_error(status_code: u16, message: &str) -> bool {
        if status_code != 400 {
            return false;
        }
        let m = message.to_ascii_lowercase();
        m.contains("maximum context length")
            || (m.contains("context length") && (m.contains("exceed") || m.contains("longer than")))
            || (m.contains("input length") && m.contains("exceed"))
    }

    /// Single source of truth for the retry decision: the inner retry loop
    /// gates on `starts_with("retryable_")`, and the terminal error log emits
    /// the label directly so the rationale is visible in production logs.
    fn classify_retry_decision(error: &CompletionError) -> &'static str {
        match error {
            CompletionError::Admission { .. } => "non_retryable_admission",
            CompletionError::CompletionError(msg) => {
                let lower = msg.to_lowercase();
                let is_inference_timeout = (lower.contains("operation timed out")
                    || lower.contains("timed out after"))
                    && !lower.contains("connect");
                if is_inference_timeout {
                    "non_retryable_inference_timeout"
                } else if lower.contains("connection")
                    || lower.contains("connect")
                    || lower.contains("reset")
                    || lower.contains("broken pipe")
                    || lower.contains("decoding response body")
                    || lower.contains("body error")
                {
                    "retryable_connection_keyword"
                } else {
                    "non_retryable_no_keyword_match"
                }
            }
            CompletionError::HttpError {
                status_code,
                message,
                ..
            } => {
                if *status_code >= 500 {
                    // Engines (vLLM, SGLang) return 500 when they fail to fetch
                    // or decode a client-supplied multimodal media URL. These
                    // are permanent client-input errors — the same payload
                    // can't succeed on retry. Don't amplify load by 4x.
                    if Self::is_client_media_fetch_error(message) {
                        "non_retryable_client_media_error"
                    } else {
                        "retryable_http_5xx"
                    }
                } else if *status_code == 429 {
                    "retryable_http_429"
                } else if *status_code == 408 {
                    // 408 escapes the inner-loop early-return for 4xx so the next
                    // provider is tried, but the outer is_retryable still returns
                    // false (only 5xx/429 retry the round). Distinct label so this
                    // shows up clearly in logs.
                    "non_retryable_http_408"
                } else {
                    "non_retryable_http"
                }
            }
            CompletionError::Timeout { .. } => "non_retryable_explicit_timeout",
            CompletionError::ClientMediaError(_) => "non_retryable_client_media_error",
            CompletionError::NoPubKeyProvider(_) => "non_retryable_no_pubkey_provider",
            CompletionError::E2eeReplay(_) => "non_retryable_e2ee_replay",
            CompletionError::InvalidResponse(_) => "non_retryable_invalid_response",
            CompletionError::Unknown(_) => "non_retryable_unknown",
        }
    }

    /// Category label for a privacy-filter error, safe to log. Drops the
    /// upstream response body (which `HttpError.message` carries verbatim)
    /// so a misbehaving filter that echoes its input doesn't route customer
    /// PII into application logs.
    fn privacy_classify_error_category(
        err: &inference_providers::PrivacyClassifyError,
    ) -> &'static str {
        use inference_providers::PrivacyClassifyError as E;
        match err {
            E::HttpError { status_code, .. } => match status_code {
                401 | 403 => "unauthorized",
                429 => "rate_limited",
                503 => "unavailable",
                504 => "timeout",
                500..=599 => "server_error",
                400..=499 => "client_error",
                _ => "http_other",
            },
            E::Overloaded { .. } => "unavailable",
            E::RequestFailed(_) => "request_failed",
        }
    }

    /// Category label for a rerank, embeddings or score provider error,
    /// derived from its HTTP status (`None` when the request itself failed).
    fn provider_error_category(status_code: Option<u16>) -> &'static str {
        match status_code {
            Some(401 | 403) => "unauthorized",
            Some(429) => "rate_limited",
            Some(503) => "unavailable",
            Some(500..=599) => "server_error",
            Some(400..=499) => "client_error",
            Some(_) => "http_other",
            None => "request_failed",
        }
    }

    /// Kind label for an attestation report error.
    fn attestation_error_kind(error: &AttestationError) -> &'static str {
        match error {
            AttestationError::FetchError(_) => "fetch_error",
            AttestationError::InvalidResponse(_) => "invalid_response",
            AttestationError::SigningAddressNotFound(_) => "signing_address_not_found",
            AttestationError::ProviderNotFound(_) => "provider_not_found",
            AttestationError::Unknown(_) => "unknown",
        }
    }

    /// Kind label for an attestation verification error.
    fn verification_error_kind(
        error: &crate::attestation::AttestationVerificationError,
    ) -> &'static str {
        use crate::attestation::AttestationVerificationError as E;
        match error {
            E::MissingField(_) => "missing_field",
            E::InvalidFormat(_) => "invalid_format",
            E::TdxVerificationFailed(_) => "tdx_verification_failed",
            E::ReportDataMismatch(_) => "report_data_mismatch",
            E::RtmrMismatch(_) => "rtmr_mismatch",
            E::ImageHashMismatch(_) => "image_hash_mismatch",
            E::GpuVerificationFailed(_) => "gpu_verification_failed",
        }
    }

    /// HTTP status carried by a completion error, if any.
    fn completion_error_status(error: &CompletionError) -> Option<u16> {
        match error {
            CompletionError::HttpError { status_code, .. } => Some(*status_code),
            _ => None,
        }
    }

    /// Length of the message a completion error carries.
    fn completion_error_message_len(error: &CompletionError) -> usize {
        match error {
            CompletionError::HttpError { message, .. }
            | CompletionError::Admission { message, .. }
            | CompletionError::CompletionError(message)
            | CompletionError::InvalidResponse(message)
            | CompletionError::Unknown(message)
            | CompletionError::ClientMediaError(message)
            | CompletionError::NoPubKeyProvider(message)
            | CompletionError::E2eeReplay(message) => message.len(),
            CompletionError::Timeout { .. } => 0,
        }
    }

    /// Sanitize error message by removing sensitive information like IP addresses, URLs, and internal details
    fn sanitize_error_message(error: &str) -> String {
        let mut sanitized = error.to_string();

        // Remove URLs (http://..., https://...)
        let url_regex = Regex::new(r"https?://[^\s)]+").unwrap();
        sanitized = url_regex
            .replace_all(&sanitized, "[URL_REDACTED]")
            .to_string();

        // Remove standalone IP addresses with ports (e.g., 192.168.0.1:8000)
        let ip_port_regex = Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}:\d+\b").unwrap();
        sanitized = ip_port_regex
            .replace_all(&sanitized, "[IP_REDACTED]")
            .to_string();

        // Remove standalone IP addresses (e.g., 192.168.0.1)
        let ip_regex = Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b").unwrap();
        sanitized = ip_regex
            .replace_all(&sanitized, "[IP_REDACTED]")
            .to_string();

        // Remove specific error details that might leak internal structure
        sanitized = sanitized.replace(
            "error sending request for url",
            "provider connection failed",
        );

        sanitized
    }

    /// Streaming ops: prefer streaming-capable providers. A NEAR-served model's
    /// Chutes fallback may have streaming disabled (`CHUTES_ENABLE_STREAMING` off);
    /// keeping it in the list means a retryable NEAR failure falls through to
    /// Chutes, whose "streaming not enabled" error would overwrite the retryable
    /// NEAR decision — masking the real error AND suppressing NEAR's backoff retry.
    /// So when the operation streams and ANY provider can stream, drop the ones that
    /// can't. If NONE can stream (e.g. a Chutes-only model with streaming off), keep
    /// the list as-is so the provider's own clear error still surfaces.
    /// Operation names (as passed to [`Self::retry_with_fallback`]) that produce a
    /// streamed response and therefore need a streaming-capable provider. Kept as an
    /// EXPLICIT list rather than a `_stream` name-suffix convention so a new
    /// streaming op must be added here deliberately (a silently-misnamed op no longer
    /// skips the filter); `streaming_operations_list_is_explicit` locks it in.
    const STREAMING_OPERATIONS: &'static [&'static str] = &["chat_completion_stream"];

    fn filter_streaming_capable(
        providers: Vec<Arc<InferenceProviderTrait>>,
        operation_name: &str,
    ) -> Vec<Arc<InferenceProviderTrait>> {
        if Self::STREAMING_OPERATIONS.contains(&operation_name)
            && providers.iter().any(|p| p.supports_streaming())
        {
            providers
                .into_iter()
                .filter(|p| p.supports_streaming())
                .collect()
        } else {
            providers
        }
    }

    /// Mirror of [`Self::filter_streaming_capable`] for client-facing E2EE: when a
    /// request carries `x_client_pub_key` (`needs_client_e2ee`) and ANY provider can
    /// serve it, drop the ones that can't (e.g. Chutes, which rejects client-E2EE
    /// non-retryably) — so a retryable NEAR failure doesn't fall through to that hard
    /// rejection, which would mask the NEAR error and suppress its retry. If NONE can
    /// (a Chutes-only model), the list is kept so the clear rejection still surfaces.
    fn filter_client_e2ee_capable(
        providers: Vec<Arc<InferenceProviderTrait>>,
        needs_client_e2ee: bool,
    ) -> Vec<Arc<InferenceProviderTrait>> {
        if needs_client_e2ee && providers.iter().any(|p| p.supports_client_e2ee()) {
            providers
                .into_iter()
                .filter(|p| p.supports_client_e2ee())
                .collect()
        } else {
            providers
        }
    }

    /// Combine the discovered (e.g. NEAR) providers for the models in THIS cycle
    /// with the out-of-band pinned providers (e.g. Chutes), upholding the invariant
    /// that DB discovery can never DROP or overwrite a pinned (attested) provider:
    /// each discovered model keeps its providers PLUS any pinned providers for it,
    /// re-appended and deduped by Arc pointer (`[fresh NEAR..] + [Chutes]`).
    ///
    /// This is **re-append only** and touches ONLY the models present in
    /// `discovered`, so it is safe for a PARTIAL batch (a registration that names only
    /// some models): models not in the batch are untouched. The stale-prune of pinned ids that have *left* discovery lives in
    /// [`Self::prune_stale_pinned`], which is complete-set-only.
    ///
    /// Pure (no I/O / no locks) so the merge logic is unit-testable.
    fn merge_discovered_and_pinned(
        discovered: HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
        pinned: &HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
    ) -> Vec<(String, Vec<Arc<InferenceProviderTrait>>)> {
        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;
        let mut out: Vec<(String, Vec<Arc<InferenceProviderTrait>>)> = Vec::new();
        for (name, mut providers) in discovered {
            if let Some(extra) = pinned.get(&name) {
                let present: std::collections::HashSet<usize> =
                    providers.iter().map(&ptr).collect();
                for p in extra {
                    if !present.contains(&ptr(p)) {
                        providers.push(p.clone());
                    }
                }
            }
            out.push((name, providers));
        }
        out
    }

    /// Complete-set-only counterpart to [`Self::merge_discovered_and_pinned`]: given
    /// the COMPLETE set of model names served by this discovery cycle, rebuild any
    /// pinned id ABSENT from it as pinned-only — dropping a now-stale discovered
    /// (e.g. NEAR) backend that has left discovery, so the attested fallback serves
    /// immediately instead of being tried tier-first until ~10 failure-demotions.
    /// Dropped provider Arcs are pruned from `pubkey_to_providers` and the failure
    /// counters so they don't linger as orphaned / `NoPubKeyProvider`-routable entries.
    ///
    /// MUST be called ONLY on the complete-discovery path (the periodic refresh via
    /// [`Self::sync_inference_url_models`]), NEVER on a partial batch (a registration
    /// that names only some models) — otherwise it would reset models merely absent
    /// from the batch to pinned-only.
    async fn prune_stale_pinned(&self, complete_names: &std::collections::HashSet<String>) {
        let pinned_providers = self
            .pinned_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if pinned_providers.is_empty() {
            return;
        }
        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;
        let mut dropped: std::collections::HashSet<usize> = std::collections::HashSet::new();
        {
            let mut mappings = self.provider_mappings.write().await;
            for (name, pinned) in &pinned_providers {
                if complete_names.contains(name) {
                    continue; // still discovery-served; the merge handled it this cycle
                }
                let pinned_ptrs: std::collections::HashSet<usize> =
                    pinned.iter().map(&ptr).collect();
                let cur_ptrs: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .get(name)
                    .map(|cur| cur.iter().map(&ptr).collect())
                    .unwrap_or_default();
                for &p in cur_ptrs.difference(&pinned_ptrs) {
                    dropped.insert(p);
                }
                // Rewrite only when the current list isn't already exactly the pinned
                // set (compare pointer SETS, not lengths — a future partial overwrite
                // could match on length but differ in membership).
                if cur_ptrs != pinned_ptrs {
                    mappings
                        .model_to_providers
                        .insert(name.clone(), pinned.clone());
                }
            }
            // Shared-Arc guard: providers are cached per-URL, so two model names can
            // share one Arc. Don't prune a dropped pointer's pubkey/counter entries
            // if that exact Arc still backs another (still-served) model — that would
            // transiently break the sibling's pubkey-routed selection.
            if !dropped.is_empty() {
                let still_referenced: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .values()
                    .flat_map(|ps| ps.iter().map(&ptr))
                    .collect();
                dropped.retain(|p| !still_referenced.contains(p));
            }
            if !dropped.is_empty() {
                mappings.pubkey_to_providers.retain(|_, ps| {
                    ps.retain(|p| !dropped.contains(&ptr(p)));
                    !ps.is_empty()
                });
            }
        }
        if !dropped.is_empty() {
            self.provider_failure_counts
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|k, _| !dropped.contains(k));
        }
    }

    /// Generic retry helper that tries each provider in order with automatic fallback.
    /// Returns both the result and the provider that succeeded (for chat_id mapping).
    /// If model_pub_key is provided, routes to the specific provider by signing public key.
    /// Thin wrapper that requests no extra capability (see [`Self::retry_with_fallback_caps`]).
    async fn retry_with_fallback<T, F, Fut>(
        &self,
        model_id: &str,
        operation: impl Into<BudgetOperation>,
        model_pub_key: Option<&str>,
        provider_fn: F,
    ) -> Result<ServedProviderResult<T>, CompletionError>
    where
        F: Fn(Arc<InferenceProviderTrait>) -> Fut,
        Fut: std::future::Future<Output = Result<T, CompletionError>>,
    {
        self.retry_with_fallback_caps(
            model_id,
            operation,
            model_pub_key,
            false,
            &ChatRoutingHints::default(),
            provider_fn,
        )
        .await
    }

    /// As [`Self::retry_with_fallback`], but filters the provider list to those that
    /// can serve the request's capabilities before the fallback loop: streaming
    /// (by `operation_name`) and — when `needs_client_e2ee` — client-facing E2EE. A
    /// capability-incapable provider is dropped only when a capable sibling exists,
    /// so it can't mask the primary's failure / suppress retry, while a model whose
    /// only provider lacks the capability still surfaces that provider's clear error.
    /// System One requires an explicit capability: unlike chat variants, there
    /// is no compatible default transport, so an empty capable set fails here.
    async fn retry_with_fallback_caps<T, F, Fut>(
        &self,
        model_id: &str,
        operation: impl Into<BudgetOperation>,
        model_pub_key: Option<&str>,
        needs_client_e2ee: bool,
        hints: &ChatRoutingHints,
        provider_fn: F,
    ) -> Result<ServedProviderResult<T>, CompletionError>
    where
        F: Fn(Arc<InferenceProviderTrait>) -> Fut,
        Fut: std::future::Future<Output = Result<T, CompletionError>>,
    {
        self.retry_with_fallback_inner(
            model_id,
            operation,
            model_pub_key,
            needs_client_e2ee,
            false,
            false,
            hints,
            provider_fn,
        )
        .await
    }

    async fn resolve_ephemeral_provider(
        &self,
        model_id: &str,
        model_pub_key: Option<&str>,
        hints: &ChatRoutingHints,
    ) -> Result<Arc<InferenceProviderTrait>, CompletionError> {
        let pin = model_pub_key.ok_or_else(|| {
            CompletionError::NoPubKeyProvider("Missing ephemeral model key".into())
        })?;
        let providers = self
            .get_providers_with_fallback(model_id, None, hints)
            .await
            .unwrap_or_default();
        let providers: Vec<_> = providers
            .into_iter()
            .filter(|provider| provider.tier() == inference_providers::ProviderTier::Near)
            .collect();
        if providers.is_empty() {
            return Err(CompletionError::HttpError {
                status_code: 400,
                message: "Ephemeral model keys require a NEAR provider".into(),
                is_external: false,
            });
        }
        let mut discovery_error = None;
        for provider in providers {
            match provider.resolve_ephemeral_model_key(model_id, pin).await {
                Ok(true) => return Ok(provider),
                Ok(false) => {}
                Err(error) => {
                    discovery_error = Some(Self::sanitize_completion_error(error, model_id));
                }
            }
        }
        Err(
            discovery_error.unwrap_or_else(|| CompletionError::HttpError {
                status_code: 409,
                message: inference_providers::attested::nearai::ephemeral::STALE_MODEL_KEY
                    .to_string(),
                is_external: false,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn retry_with_fallback_inner<T, F, Fut>(
        &self,
        model_id: &str,
        operation: impl Into<BudgetOperation>,
        model_pub_key: Option<&str>,
        needs_client_e2ee: bool,
        is_e2ee_v4: bool,
        ephemeral: bool,
        hints: &ChatRoutingHints,
        provider_fn: F,
    ) -> Result<ServedProviderResult<T>, CompletionError>
    where
        F: Fn(Arc<InferenceProviderTrait>) -> Fut,
        Fut: std::future::Future<Output = Result<T, CompletionError>>,
    {
        let operation = operation.into();
        let operation_name = operation.name();
        let candidates = if ephemeral {
            Some(vec![
                self.resolve_ephemeral_provider(model_id, model_pub_key, hints)
                    .await?,
            ])
        } else {
            self.get_providers_with_fallback(model_id, model_pub_key, hints)
                .await
        };
        let providers = match candidates {
            Some(p) => p,
            None => {
                if let Some(pub_key) = model_pub_key {
                    let (available_pubkeys, model_provider_count) = {
                        let mappings = self.provider_mappings.read().await;
                        let pubkeys: Vec<String> = mappings
                            .pubkey_to_providers
                            .keys()
                            .map(|k| {
                                let prefix: String = k.chars().take(16).collect();
                                format!("{}...({})", prefix, k.len())
                            })
                            .collect();
                        let count = mappings
                            .model_to_providers
                            .get(model_id)
                            .map(|v| v.len())
                            .unwrap_or(0);
                        (pubkeys, count)
                    };
                    let model_pub_key_prefix: String = pub_key.chars().take(16).collect();
                    tracing::warn!(
                        model_id = %model_id,
                        model_pub_key_prefix = %model_pub_key_prefix,
                        model_pub_key_len = pub_key.len(),
                        available_pubkeys = ?available_pubkeys,
                        model_provider_count = model_provider_count,
                        operation = operation_name,
                        "No provider found for model public key"
                    );
                    return Err(CompletionError::NoPubKeyProvider(format!(
                        "No provider found for model {} with public key '{}...'",
                        model_id,
                        pub_key.chars().take(32).collect::<String>()
                    )));
                } else {
                    let mappings = self.provider_mappings.read().await;
                    let available_models: Vec<_> = mappings.model_to_providers.keys().collect();
                    tracing::error!(
                        model_id = %model_id,
                        available_models = ?available_models,
                        operation = operation_name,
                        "Model not found in provider pool"
                    );
                    return Err(CompletionError::CompletionError(format!(
                        "Model '{model_id}' not found in any configured provider"
                    )));
                }
            }
        };

        let providers = Self::filter_streaming_capable(providers, operation_name);
        let providers = Self::filter_client_e2ee_capable(providers, needs_client_e2ee);
        let providers = if operation_name == "systemone" {
            let capable: Vec<_> = providers
                .into_iter()
                .filter(|provider| provider.supports_systemone())
                .collect();
            if capable.is_empty() {
                return Err(CompletionError::CompletionError(format!(
                    "No System One provider available for model '{model_id}'"
                )));
            }
            capable
        } else {
            providers
        };
        let has_near_primary = providers
            .iter()
            .any(|provider| provider.tier() == inference_providers::ProviderTier::Near);
        // Declared context capacities of the candidates, for the context-tier
        // metric tags on the success counter below. `context_tier:long` means
        // the request's estimated context requirement exceeded at least one
        // candidate's window — i.e. tiered context routing constrained the
        // choice (glm-5.2 >262k traffic shows up here).
        let ctx_caps: HashMap<usize, Option<u32>> = {
            let states = self
                .provider_load_state
                .read()
                .unwrap_or_else(|e| e.into_inner());
            providers
                .iter()
                .map(|p| {
                    let ptr = Arc::as_ptr(p) as *const () as usize;
                    (ptr, states.get(&ptr).and_then(|s| s.max_context_tokens))
                })
                .collect()
        };
        let context_tier_long = hints.estimated_tokens.is_some_and(|req| {
            context_routing::exceeds_declared_capacity(u64::from(req), ctx_caps.values().copied())
        });

        // Negative-priority organizations never fall back to the OTHER NEAR
        // context tier on a RETRYABLE error (module docs on
        // `context_routing::pin_near_tier_for_low_priority`). Computed here
        // from the UNPRUNED `providers`/`ctx_caps` above (so the
        // `context_tier` tag and the context-length-400 self-heal below,
        // which both read `ctx_caps`, are unaffected by the pin) and
        // enforced per-attempt in the provider loop below, not by narrowing
        // the candidate list — that would also suppress the self-heal.
        let pinned_near_capacity = hints
            .estimated_tokens
            .filter(|_| hints.request_priority < 0)
            .and_then(|estimated_tokens| {
                let candidates: Vec<(bool, Option<u32>)> = providers
                    .iter()
                    .map(|p| {
                        let is_near = p.tier() == inference_providers::ProviderTier::Near;
                        let cap = ctx_caps
                            .get(&(Arc::as_ptr(p) as *const () as usize))
                            .copied()
                            .flatten();
                        (is_near, cap)
                    })
                    .collect();
                context_routing::pin_near_tier_for_low_priority(&candidates, estimated_tokens)
            });
        if let Some(pinned) = pinned_near_capacity {
            let dropped = providers
                .iter()
                .filter(|p| {
                    p.tier() == inference_providers::ProviderTier::Near
                        && ctx_caps
                            .get(&(Arc::as_ptr(p) as *const () as usize))
                            .copied()
                            .flatten()
                            .is_some_and(|cap| cap != pinned)
                })
                .count();
            if dropped > 0 {
                // Numbers only — never content (see CLAUDE.md logging rules).
                tracing::info!(
                    model_id = %model_id,
                    request_priority = hints.request_priority,
                    estimated_tokens = hints.estimated_tokens,
                    pinned_capacity = pinned,
                    dropped,
                    "Pinning low-priority request to its selected NEAR context tier; \
                     retryable errors will not fall back to the other tier"
                );
            }
        }

        let attempt_order = if let Some(pinned) = pinned_near_capacity {
            if let Some(last_pinned) = providers.iter().rposition(|provider| {
                provider.tier() == inference_providers::ProviderTier::Near
                    && ctx_caps
                        .get(&(Arc::as_ptr(provider) as *const () as usize))
                        .copied()
                        .flatten()
                        == Some(pinned)
            }) {
                let mut ordered = Vec::with_capacity(providers.len());
                let mut deferred = Vec::new();
                for (index, provider) in providers.iter().enumerate() {
                    let unpinned_near = provider.tier() == inference_providers::ProviderTier::Near
                        && ctx_caps
                            .get(&(Arc::as_ptr(provider) as *const () as usize))
                            .copied()
                            .flatten()
                            .is_some_and(|capacity| capacity != pinned);
                    if index < last_pinned && unpinned_near {
                        deferred.push(index);
                    } else {
                        ordered.push(index);
                        if index == last_pinned {
                            ordered.append(&mut deferred);
                        }
                    }
                }
                ordered
            } else {
                (0..providers.len()).collect()
            }
        } else {
            (0..providers.len()).collect()
        };

        tracing::info!(
            model_id = %model_id,
            providers_count = providers.len(),
            operation = operation_name,
            "Attempting {} with {} provider(s)",
            operation_name,
            providers.len()
        );

        // Exponential backoff retry for transient errors.
        // Most models have only 1 provider (via model-proxy), so provider fallback alone doesn't help.
        //
        // Connection/5xx: 500ms → 1s → 2s → 4s (4 retries)
        // 429 rate limit:   1s  → 2s → 4s → 8s (4 retries)
        const MAX_RETRIES: usize = 3;
        const CONNECTION_INITIAL_DELAY: Duration = Duration::from_millis(500);
        const CONNECTION_MAX_DELAY: Duration = Duration::from_secs(4);
        const RATE_LIMIT_INITIAL_DELAY: Duration = Duration::from_secs(1);
        const RATE_LIMIT_MAX_DELAY: Duration = Duration::from_secs(8);

        // Track the last error (preserving its structure for proper status code mapping)
        let mut last_error: Option<CompletionError> = None;
        // Retry decision computed from the RAW error before sanitization redacts
        // URLs to `[URL_REDACTED]`. Sharing one decision across the retry gate,
        // the failure-counter gate, and the terminal log keeps them consistent
        // and prevents the regex matchers in classify_retry_decision from
        // being defeated by sanitization.
        let mut last_retry_decision: Option<&'static str> = None;
        let mut total_attempts: usize = 0;
        let mut retry_count: usize = 0;
        let started_at = std::time::Instant::now();
        // Snapshot the full model→providers count once. Reading it again at the
        // failure path can race with a concurrent provider refresh, which would
        // give an inconsistent number relative to `providers_tried`.
        let model_provider_count = self
            .provider_mappings
            .read()
            .await
            .model_to_providers
            .get(model_id)
            .map(|v| v.len())
            .unwrap_or(0);

        loop {
            let mut allow_larger_near = false;
            let mut allow_any_near = false;
            // Try each provider in order until one succeeds
            for (attempt, &provider_index) in attempt_order.iter().enumerate() {
                let provider = &providers[provider_index];
                if let Some(pinned) = pinned_near_capacity {
                    if provider.tier() == inference_providers::ProviderTier::Near {
                        if let Some(cap) = ctx_caps
                            .get(&(Arc::as_ptr(provider) as *const () as usize))
                            .copied()
                            .flatten()
                        {
                            let is_pinned_tier = cap == pinned;
                            let allowed_fall_through =
                                allow_any_near || (allow_larger_near && cap > pinned);
                            if !is_pinned_tier && !allowed_fall_through {
                                continue;
                            }
                        }
                    }
                }

                total_attempts += 1;
                tracing::debug!(
                    model_id = %model_id,
                    attempt = attempt + 1,
                    total_providers = providers.len(),
                    retry = retry_count,
                    operation = operation_name,
                    "Trying provider {} of {} (retry {})",
                    attempt + 1,
                    providers.len(),
                    retry_count
                );

                // Admission failures are local: do not retry them as provider failures.
                let dispatch = || {
                    // From here a cancel by the client is owed to the provider.
                    crate::usage_sink::sent_to(provider.provider_source());
                    crate::usage_sink::mark_dispatched();
                    route_limits::bound_attempt(
                        crate::usage_sink::attempt_limits(provider.provider_source()).timeout_ms,
                        |seconds| route_limits::completion_timeout(operation_name, seconds),
                        provider_fn(provider.clone()),
                    )
                };
                let result = if operation.requires_admission() {
                    crate::usage::budget::run_provider_attempt(provider.provider_source(), dispatch)
                        .await
                        .map_err(crate::usage::budget::completion_error)?
                } else {
                    dispatch().await
                };
                if result.is_err() {
                    inference_providers::retry_admission::attempt_failed().await;
                }
                match result {
                    Ok(result) => {
                        // Reset failure counter on success
                        {
                            let mut counts = self
                                .provider_failure_counts
                                .write()
                                .unwrap_or_else(|e| e.into_inner());
                            let key = Arc::as_ptr(provider) as *const () as usize;
                            counts.insert(key, 0);
                        }
                        // Visibility into tiered routing: which trust tier actually
                        // served, and whether we fell back off the primary. `attempt`
                        // catches transient same-order fallback. The tier/source check
                        // catches sustained NEAR outages where the failure counter has
                        // demoted NEAR behind a healthy fallback provider.
                        let tier = provider.tier();
                        let is_fallback = !ephemeral
                            && self.served_via_fallback(
                                model_id,
                                attempt,
                                provider,
                                has_near_primary,
                            );
                        let provider_source = provider.provider_source();
                        tracing::info!(
                            model_id = %model_id,
                            attempt = attempt + 1,
                            retry = retry_count,
                            operation = operation_name,
                            provider_tier = tier.as_str(),
                            is_fallback,
                            "Successfully completed request with provider"
                        );
                        record_provider_attempt(
                            self.metrics_service.get(),
                            ProviderAttemptMetric {
                                model_id,
                                provider_tier: tier,
                                provider_source,
                                is_fallback,
                                operation_name,
                                attempt_result: ProviderAttemptResult::Success,
                                retry_decision: "none",
                                retry_round: retry_count,
                                attempt_index: attempt + 1,
                            },
                        );
                        // Emit a fallback counter (every served request, tagged) so
                        // dashboards can show Chutes-served traffic and the
                        // NEAR→fallback rate per model. Recorded here — the only point
                        // that knows the serving provider's tier and the attempt index.
                        if let Some(metrics) = self.metrics_service.get() {
                            let provider_ctx = ctx_caps
                                .get(&(Arc::as_ptr(provider) as *const () as usize))
                                .copied()
                                .flatten()
                                .map(|cap| cap.to_string())
                                .unwrap_or_else(|| "unbounded".to_string());
                            metrics.record_count(
                                crate::metrics::consts::METRIC_PROVIDER_REQUESTS,
                                1,
                                &[
                                    &format!("model:{model_id}"),
                                    &format!("provider_tier:{}", tier.as_str()),
                                    &format!("fallback:{is_fallback}"),
                                    &format!("operation:{operation_name}"),
                                    // Which capacity tier served, and whether the
                                    // request was context-constrained (dashboards:
                                    // long-tier share + who serves >262k traffic).
                                    &format!("provider_ctx:{provider_ctx}"),
                                    &format!(
                                        "context_tier:{}",
                                        if context_tier_long { "long" } else { "default" }
                                    ),
                                ],
                            );
                        }
                        return Ok(ServedProviderResult {
                            value: result,
                            provider: provider.clone(),
                            provider_attribution: served_provider_attribution(
                                provider.as_ref(),
                                is_fallback,
                            ),
                        });
                    }
                    Err(e @ CompletionError::Admission { .. }) => return Err(e),
                    Err(e) if ephemeral => {
                        // Discovery selected one key holder. Return every dispatch
                        // failure through the same path without trying inference again.
                        record_provider_attempt(
                            self.metrics_service.get(),
                            ProviderAttemptMetric {
                                model_id,
                                provider_tier: provider.tier(),
                                provider_source: provider.provider_source(),
                                is_fallback: false,
                                operation_name,
                                attempt_result: ProviderAttemptResult::ShortCircuited,
                                retry_decision: "ephemeral_single_attempt",
                                retry_round: retry_count,
                                attempt_index: attempt + 1,
                            },
                        );
                        return Err(Self::sanitize_completion_error(e, model_id));
                    }
                    Err(e @ CompletionError::E2eeReplay(_)) => {
                        // If an E2EE v4 retry collided with a backend's replay
                        // cache after an earlier retryable refusal, surface the
                        // prior retryable error instead of a client 400.
                        if let Some(prior) = last_error.take() {
                            return Err(prior);
                        }
                        return Err(Self::sanitize_completion_error(e, model_id));
                    }
                    Err(e) => {
                        let tier = provider.tier();
                        let provider_source = provider.provider_source();
                        let is_fallback =
                            self.served_via_fallback(model_id, attempt, provider, has_near_primary);

                        // For HTTP client errors (4xx), don't retry with other providers.
                        // The request itself is invalid (e.g., too many tokens), so retrying won't help.
                        // Exception: 429 (rate limit) and 408 (request timeout) are retryable
                        // as other providers may have capacity or better connectivity.
                        // NOTE: Don't increment the failure counter for non-retryable 4xx —
                        // these indicate invalid requests, not unhealthy providers.
                        let mut context_400_fell_through = false;
                        if let CompletionError::HttpError {
                            status_code,
                            message,
                            ..
                        } = &e
                        {
                            // A "model not found" 4xx means THIS provider doesn't
                            // serve the model — fall through to the next provider
                            // (e.g. a Chutes fallback under the same canonical id)
                            // instead of fast-returning, just like 408/429.
                            // (nearai/cloud-api#797.) It is NOT marked retryable
                            // below, so the round isn't re-run against this same
                            // provider and the failure counter isn't bumped; if no
                            // other provider serves it, the error still propagates
                            // after the loop.
                            // A context-length 400 gets the same treatment — but
                            // ONLY when a sibling with a strictly larger DECLARED
                            // window exists (glm-5.2 262k fleet → 1M tier): an
                            // under-estimated request then self-heals, the
                            // incapable backend having rejected before prefill.
                            // Without such a sibling (single-capacity model, or a
                            // fallback with no/equal declared window) the request
                            // can't fit anywhere else either, so keep today's
                            // fast-return: the engine's actionable "maximum
                            // context length is N" error surfaces immediately
                            // instead of being replaced by a fallback's after a
                            // wasted full-payload re-upload.
                            let larger_ctx_sibling_exists = ctx_caps
                                .get(&(Arc::as_ptr(provider) as *const () as usize))
                                .copied()
                                .flatten()
                                .is_some_and(|mine| {
                                    ctx_caps
                                        .values()
                                        .any(|c| c.is_some_and(|other| other > mine))
                                });
                            let ctx_400_falls_through = larger_ctx_sibling_exists
                                && Self::is_context_length_exceeded_error(*status_code, message);
                            context_400_fell_through = ctx_400_falls_through;
                            if (400..=499).contains(status_code)
                                && *status_code != 429
                                && *status_code != 408
                                && !Self::is_model_not_found_error(*status_code, message)
                                && !ctx_400_falls_through
                            {
                                tracing::warn!(
                                    model_id = %model_id,
                                    attempt = attempt + 1,
                                    status_code,
                                    error_kind = Self::classify_error_kind(&e),
                                    retry_decision = "non_retryable_client_4xx",
                                    error_message_len = message.len(),
                                    operation = operation_name,
                                    "Client error from provider, not retrying"
                                );
                                record_provider_attempt(
                                    self.metrics_service.get(),
                                    ProviderAttemptMetric {
                                        model_id,
                                        provider_tier: tier,
                                        provider_source,
                                        is_fallback,
                                        operation_name,
                                        attempt_result: ProviderAttemptResult::ShortCircuited,
                                        retry_decision: "non_retryable_client_4xx",
                                        retry_round: retry_count,
                                        attempt_index: attempt + 1,
                                    },
                                );
                                return Err(Self::sanitize_completion_error(e, model_id));
                            }
                        }

                        // Classify the retry decision on the RAW error (before
                        // sanitize_completion_error redacts URLs). Used for the
                        // failure-counter gate below, the retry gate after this
                        // loop, and the terminal "All providers failed" log.
                        let retry_decision = Self::classify_retry_decision(&e);
                        let is_retryable_error = retry_decision.starts_with("retryable_");
                        if let Some(pinned) = pinned_near_capacity {
                            let is_pinned_tier_provider = provider.tier()
                                == inference_providers::ProviderTier::Near
                                && ctx_caps
                                    .get(&(Arc::as_ptr(provider) as *const () as usize))
                                    .copied()
                                    .flatten()
                                    == Some(pinned);
                            if is_pinned_tier_provider {
                                allow_larger_near |= context_400_fell_through;
                                allow_any_near |= !context_400_fell_through && !is_retryable_error;
                            }
                        }

                        // For E2EE v4 requests, only retry across providers/rounds
                        // on positive pre-execution refusals (429, 503, or
                        // pre-dispatch connect/TLS failure) so ambiguous 5xx
                        // (such as a post-inference signing 500 or read timeout)
                        // never re-executes on another replica sharing the model key.
                        if is_e2ee_v4 {
                            let safe_v4_retry = match &e {
                                CompletionError::HttpError { status_code, .. } => {
                                    *status_code == 429 || *status_code == 503
                                }
                                CompletionError::CompletionError(msg) => {
                                    msg.contains("does not match any attested fingerprint")
                                        || msg.contains("TLS connections blocked")
                                        || msg.contains("tcp connect error")
                                        || msg.contains("Connection refused")
                                }
                                _ => false,
                            };
                            if !safe_v4_retry {
                                record_provider_attempt(
                                    self.metrics_service.get(),
                                    ProviderAttemptMetric {
                                        model_id,
                                        provider_tier: tier,
                                        provider_source,
                                        is_fallback,
                                        operation_name,
                                        attempt_result: ProviderAttemptResult::ShortCircuited,
                                        retry_decision,
                                        retry_round: retry_count,
                                        attempt_index: attempt + 1,
                                    },
                                );
                                return Err(Self::sanitize_completion_error(e, model_id));
                            }
                        }

                        // A System One 2xx with an invalid body/receipt has already
                        // performed inference. A read timeout is likewise ambiguous.
                        // Do not issue another paid inference on a sibling or let a
                        // later error turn either failure into a whole-round retry.
                        if operation_name == "systemone"
                            && matches!(
                                e,
                                CompletionError::InvalidResponse(_)
                                    | CompletionError::Timeout { .. }
                            )
                        {
                            record_provider_attempt(
                                self.metrics_service.get(),
                                ProviderAttemptMetric {
                                    model_id,
                                    provider_tier: tier,
                                    provider_source,
                                    is_fallback,
                                    operation_name,
                                    attempt_result: ProviderAttemptResult::ShortCircuited,
                                    retry_decision,
                                    retry_round: retry_count,
                                    attempt_index: attempt + 1,
                                },
                            );
                            return Err(Self::sanitize_completion_error(e, model_id));
                        }

                        // Short-circuit on client-media-fetch failures the same
                        // way as the 4xx fast-return above: the bad client URL
                        // cannot succeed on any provider, so don't try the rest
                        // — and don't let a later provider's retryable 5xx flip
                        // the outer gate back to "retry the whole round," which
                        // would re-hit this same payload on this same provider.
                        if retry_decision == "non_retryable_client_media_error" {
                            tracing::warn!(
                                model_id = %model_id,
                                attempt = attempt + 1,
                                status_code = Self::completion_error_status(&e),
                                error_kind = Self::classify_error_kind(&e),
                                retry_decision,
                                error_message_len = Self::completion_error_message_len(&e),
                                operation = operation_name,
                                "Client media-fetch failure, not retrying or trying other providers"
                            );
                            record_provider_attempt(
                                self.metrics_service.get(),
                                ProviderAttemptMetric {
                                    model_id,
                                    provider_tier: tier,
                                    provider_source,
                                    is_fallback,
                                    operation_name,
                                    attempt_result: ProviderAttemptResult::ShortCircuited,
                                    retry_decision,
                                    retry_round: retry_count,
                                    attempt_index: attempt + 1,
                                },
                            );
                            // Carry the decision as a typed variant (classified
                            // here on the RAW body) so the status mapping maps it
                            // to 400 directly, instead of re-deriving it from the
                            // sanitized, URL-redacted message (which would miss
                            // the URL-bearing forms). sanitize redacts the carried
                            // diagnostic text for safe logging.
                            return Err(Self::sanitize_completion_error(
                                CompletionError::ClientMediaError(e.to_string()),
                                model_id,
                            ));
                        }

                        record_provider_attempt(
                            self.metrics_service.get(),
                            ProviderAttemptMetric {
                                model_id,
                                provider_tier: tier,
                                provider_source,
                                is_fallback,
                                operation_name,
                                attempt_result: ProviderAttemptResult::Failed,
                                retry_decision,
                                retry_round: retry_count,
                                attempt_index: attempt + 1,
                            },
                        );

                        // Increment failure counter only for retryable errors —
                        // backend-health signals (5xx, timeouts, network errors).
                        // Non-retryable client-input causes (e.g. a 5xx whose body
                        // says "loading IMAGE data … cannot identify image file")
                        // would otherwise demote a healthy backend on every broken
                        // client URL.
                        if is_retryable_error {
                            let mut counts = self
                                .provider_failure_counts
                                .write()
                                .unwrap_or_else(|e| e.into_inner());
                            let key = Arc::as_ptr(provider) as *const () as usize;
                            let counter = counts.entry(key).or_insert(0);
                            *counter = counter.saturating_add(1);
                        }

                        // Log the failure as bounded fields.
                        let error_kind = Self::classify_error_kind(&e);
                        tracing::warn!(
                            model_id = %model_id,
                            attempt = attempt + 1,
                            retry = retry_count,
                            status_code = Self::completion_error_status(&e),
                            error_kind,
                            retry_decision,
                            error_message_len = Self::completion_error_message_len(&e),
                            operation = operation_name,
                            "Provider failed, will try next provider if available"
                        );

                        // Sanitize and preserve the last error with its structure intact.
                        // Carry the raw-error retry decision so downstream gates and the
                        // terminal log don't re-classify the sanitized form.
                        //
                        // Exception: a context-length 400 that fell through from a
                        // smaller-window provider is an EXPECTED rejection on the way
                        // to a bigger sibling — it must not clobber an earlier
                        // retryable error from a provider that actually fits. E.g. a
                        // long request whose 1M tier 503s (queue full) and whose base
                        // fleet then 400s: keeping the 503 lets the outer round retry
                        // the saturated capable tier and, if it stays saturated,
                        // surfaces a retryable 503 to the client instead of a
                        // misleading "maximum context length" 400 for a request that
                        // is genuinely servable.
                        let keep_prior_retryable = context_400_fell_through
                            && last_retry_decision.is_some_and(|d| d.starts_with("retryable_"));
                        if !keep_prior_retryable {
                            last_error = Some(Self::sanitize_completion_error(e, model_id));
                            last_retry_decision = Some(retry_decision);
                        }
                    }
                }
            }

            // Retry on connection failures, server errors (5xx), and rate limits (429).
            // CompletionError::CompletionError can also contain non-transient errors
            // (e.g., JSON parse failures), so check for connection-related keywords.
            //
            // CompletionError::Timeout (per-call timeout fired against our own vLLM
            // backend) is explicitly NOT retryable: the request was sent and the
            // model is presumably still chewing on it. Retrying the same prompt at
            // the same backend will hit the same wall — and 4× a long completion
            // timeout is an expensive way to surface the same answer.
            //
            // Connect-level timeouts ARE retryable, though: they indicate the
            // request hadn't reached the backend yet, so a retry has a real shot
            // at succeeding. reqwest stringifies these as
            // "error sending request: operation timed out (connect)", so we look
            // for "connect" alongside the timeout signature to keep them retryable.
            //
            // The actual classification lives in `classify_retry_decision` (used
            // for both the retry gate and log labels) so the two can't drift.
            // Use the decision computed from the *raw* error in the loop body —
            // sanitize_completion_error has since redacted URLs to
            // [URL_REDACTED], which would defeat the matcher's url='https?://
            // anchor.
            let is_retryable = last_retry_decision
                .map(|d| d.starts_with("retryable_"))
                .unwrap_or(false);

            if !is_retryable || retry_count >= MAX_RETRIES {
                break;
            }
            retry_count += 1;

            let is_rate_limit = matches!(
                &last_error,
                Some(CompletionError::HttpError { status_code, .. }) if *status_code == 429
            );
            let delay = if is_rate_limit {
                let exp = RATE_LIMIT_INITIAL_DELAY.saturating_mul(1 << (retry_count - 1).min(3));
                exp.min(RATE_LIMIT_MAX_DELAY)
            } else {
                let exp = CONNECTION_INITIAL_DELAY.saturating_mul(1 << (retry_count - 1).min(3));
                exp.min(CONNECTION_MAX_DELAY)
            };
            let reason = if is_rate_limit {
                "rate limit (429)"
            } else {
                "transient error"
            };
            tracing::info!(
                model_id = %model_id,
                retry = retry_count,
                delay_ms = delay.as_millis() as u64,
                operation = operation_name,
                "Retrying after {}", reason
            );
            tokio::time::sleep(delay).await;
        }
        // Pull the diagnostic fields once so both branches share them.
        // These reveal *why* we stopped retrying — without them, the error log
        // alone can't tell apart "1 attempt because non-retryable" from
        // "1 attempt because only 1 provider matched the pubkey" from
        // "exhausted MAX_RETRIES on a retryable error".
        let error_kind = last_error
            .as_ref()
            .map(Self::classify_error_kind)
            .unwrap_or("none");
        // Use the decision computed from the raw error in the loop body, not a
        // re-classification of the sanitized last_error (URLs there are
        // [URL_REDACTED] which would defeat the matcher's url-anchored regex).
        let retry_decision = last_retry_decision.unwrap_or("none");
        let elapsed_ms = started_at.elapsed().as_millis();
        if let Some(pub_key) = model_pub_key {
            tracing::error!(
                model_id = %model_id,
                model_pub_key_prefix = %pub_key.chars().take(16).collect::<String>(),
                providers_tried = providers.len(),
                model_provider_count,
                pubkey_filtered = true,
                total_attempts,
                retry_count,
                error_kind,
                retry_decision,
                elapsed_ms,
                operation = operation_name,
                "All providers failed for model with public key"
            );
        } else {
            tracing::error!(
                model_id = %model_id,
                providers_tried = providers.len(),
                model_provider_count,
                pubkey_filtered = false,
                total_attempts,
                retry_count,
                error_kind,
                retry_decision,
                elapsed_ms,
                operation = operation_name,
                "All providers failed for model"
            );
        }

        // Return the last error, preserving its HttpError variant for proper status code mapping
        match last_error {
            Some(CompletionError::HttpError {
                status_code,
                message,
                is_external,
            }) => Err(CompletionError::HttpError {
                status_code,
                message: if providers.len() > 1 {
                    format!(
                        "All {} provider(s) failed for model '{}'. Last error: {}",
                        providers.len(),
                        model_id,
                        message
                    )
                } else {
                    message
                },
                is_external,
            }),
            Some(other_error) => Err(other_error),
            None => Err(CompletionError::CompletionError(format!(
                "No providers available for model '{}'",
                model_id
            ))),
        }
    }

    /// Collect one report from the first successful provider for ITA's single
    /// GPU evidence set. Keep this separate from Gateway fleet collection:
    /// different fleets may report different GPU architectures.
    pub(crate) async fn get_single_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        let providers = self
            .get_providers_for_model(&model)
            .await
            .ok_or_else(|| AttestationError::ProviderNotFound(model.clone()))?;
        let mut last_error = None;
        for provider in self.drop_disabled_sources(providers) {
            match provider
                .get_attestation_report(
                    model.clone(),
                    signing_algo.clone(),
                    nonce.clone(),
                    signing_address.clone(),
                    include_tls_fingerprint,
                )
                .await
            {
                Ok(mut report) => {
                    report.remove("all_attestations");
                    return Ok(report);
                }
                Err(error) => {
                    debug!(
                        model = %model,
                        error_kind = Self::attestation_error_kind(&error),
                        "Provider returned error for ITA attestation request, trying next"
                    );
                    last_error = Some(error);
                }
            }
        }
        Err(last_error
            .map(|error| AttestationError::FetchError(error.to_string()))
            .unwrap_or_else(|| AttestationError::ProviderNotFound(model)))
    }

    async fn attestation_providers_for_model(
        &self,
        model: &str,
        long_context_allowed: bool,
        ephemeral: bool,
    ) -> Result<Vec<Arc<InferenceProviderTrait>>, AttestationError> {
        // Select and filter under one guard so the boundary and providers match.
        let mappings = self.provider_mappings.read().await;
        let providers = mappings
            .model_to_providers
            .get(model)
            .cloned()
            .ok_or_else(|| AttestationError::ProviderNotFound(model.to_owned()))?;

        Ok(if long_context_allowed && ephemeral {
            if let Some(boundary) = self.long_context_base_capacity(model) {
                let states = self
                    .provider_load_state
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                let long: Vec<_> = providers
                    .iter()
                    .filter(|provider| {
                        let ptr = Arc::as_ptr(provider) as *const () as usize;
                        provider.tier() == inference_providers::ProviderTier::Near
                            && states
                                .get(&ptr)
                                .and_then(|state| state.max_context_tokens)
                                .is_some_and(|capacity| capacity > boundary)
                    })
                    .cloned()
                    .collect();
                if long.is_empty() {
                    providers
                } else {
                    long
                }
            } else {
                providers
            }
        } else if long_context_allowed {
            providers
        } else {
            self.drop_long_context_tier(model, providers)
        })
    }

    pub async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
        long_context_allowed: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        let providers = self
            .attestation_providers_for_model(&model, long_context_allowed, true)
            .await?;
        use futures::StreamExt as _;

        let mut collections = futures::stream::FuturesUnordered::new();
        for provider in providers
            .iter()
            .filter(|provider| provider.tier() == inference_providers::ProviderTier::Near)
        {
            collections.push(provider.get_ephemeral_attestation_reports(
                model.clone(),
                signing_algo.clone(),
                nonce.clone(),
                signing_address.clone(),
            ));
        }
        let mut deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut reports = Vec::new();
        let mut last_error = None;
        loop {
            let result = match tokio::time::timeout_at(deadline, collections.next()).await {
                Ok(Some(result)) => result,
                Ok(None) => break,
                Err(_) => {
                    last_error = Some(AttestationError::FetchError(
                        "Ephemeral discovery timed out".into(),
                    ));
                    break;
                }
            };
            match result {
                Ok(batch) => {
                    if reports.is_empty() && !batch.is_empty() {
                        deadline =
                            deadline.min(tokio::time::Instant::now() + Duration::from_secs(2));
                    }
                    reports.extend(batch.into_iter().map(|mut report| {
                        report.remove("all_attestations");
                        report
                    }));
                }
                Err(error) => last_error = Some(error),
            }
        }

        if reports.is_empty() {
            return Err(last_error.unwrap_or(AttestationError::ProviderNotFound(model)));
        }
        Ok(reports)
    }

    /// `provider_filter`: when `Some`, only providers matching the filter (NEAR tier,
    /// or attested 3P of the given source) are tried. NEAR reports cover every
    /// registered NEAR fleet for the model; other sources retain first-success
    /// selection. A failed NEAR collection can fall back to another source when
    /// the filter permits it, but reports from different sources are never mixed.
    ///
    /// `signing_algo` is forwarded to each backend verbatim. Backends accept
    /// only lowercase `ecdsa` / `ed25519`, so callers must pass a normalized
    /// value (the attestation service does).
    ///
    /// `long_context_allowed`: when `false`, the model's long-context tier is
    /// left out, as it is for that organization's requests (see
    /// `long_context_gate`).
    ///
    /// A NEAR fleet with no serving backends is left out of the report, but any
    /// other fleet failure still fails the whole NEAR group.
    #[allow(clippy::too_many_arguments)]
    pub async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
        provider_filter: Option<inference_providers::ProviderFilter>,
        long_context_allowed: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        let all_providers = self
            .attestation_providers_for_model(&model, long_context_allowed, false)
            .await?;

        let all_providers = self.drop_disabled_sources(all_providers);

        // Apply provider filter when requested.
        let providers: Vec<_> = match provider_filter {
            Some(f) => all_providers
                .into_iter()
                .filter(|p| f.matches(p.as_ref()))
                .collect(),
            None => all_providers,
        };

        if providers.is_empty() {
            return Err(AttestationError::ProviderNotFound(model));
        }

        // A model can have multiple NEAR inference URLs/context tiers, each
        // backed by several CVMs. Collect the entire NEAR group at its first
        // position in the existing provider order. Never merge a partial group
        // with a fallback source, or collapse CVMs that share a signing key.
        let mut last_error = None;
        let mut tried_near = false;
        for provider in &providers {
            let is_near = provider.tier() == inference_providers::ProviderTier::Near;
            let targets = if is_near {
                if tried_near {
                    continue;
                }
                tried_near = true;
                providers
                    .iter()
                    .filter(|p| p.tier() == inference_providers::ProviderTier::Near)
                    .collect::<Vec<_>>()
            } else {
                vec![provider]
            };
            let mut reports = Vec::new();
            let mut failure = None;
            let mut excluded_by_signer = false;
            // Fleets come from model configuration. Collect them concurrently
            // so their timeouts do not add up, retaining provider order in the
            // response and in failure selection.
            let collections = futures::future::join_all(targets.into_iter().map(|target| {
                target.get_attestation_reports(
                    model.clone(),
                    signing_algo.clone(),
                    nonce.clone(),
                    signing_address.clone(),
                    include_tls_fingerprint,
                )
            }))
            .await;
            for (fleet_index, result) in collections.into_iter().enumerate() {
                match result {
                    Ok(batch) if !batch.is_empty() => {
                        reports.extend(batch.into_iter().map(|mut report| {
                            report.remove("all_attestations");
                            report
                        }));
                    }
                    // A signer filter can legitimately exclude an entire fleet.
                    Err(AttestationError::SigningAddressNotFound(_))
                        if signing_address.is_some() =>
                    {
                        excluded_by_signer = true;
                        debug!(
                            model = %model,
                            fleet_index,
                            "Attestation fleet excluded: no backend matches the signing address"
                        );
                    }
                    // A fleet with no serving backends has nothing to attest and
                    // receives no traffic, so it is left out of the report.
                    Err(AttestationError::ProviderNotFound(_)) => {
                        debug!(
                            model = %model,
                            fleet_index,
                            "Attestation fleet skipped: no serving backends"
                        );
                    }
                    result => {
                        failure = Some(match result {
                            Err(error) => error,
                            Ok(_) => AttestationError::InvalidResponse(
                                "Provider returned an empty attestation collection".to_string(),
                            ),
                        });
                        break;
                    }
                }
            }
            if failure.is_none() && !reports.is_empty() {
                return Ok(reports);
            }
            let error = failure.unwrap_or_else(|| {
                if excluded_by_signer {
                    AttestationError::SigningAddressNotFound(
                        signing_address.clone().unwrap_or_default(),
                    )
                } else {
                    AttestationError::ProviderNotFound(model.clone())
                }
            });
            debug!(
                model = %model,
                error_kind = Self::attestation_error_kind(&error),
                "Provider attestation collection failed, trying the next source"
            );
            last_error = Some(error);
        }

        Err(last_error
            .map(|e| AttestationError::FetchError(e.to_string()))
            .unwrap_or_else(|| AttestationError::ProviderNotFound(model)))
    }

    /// Set `hints.estimated_tokens` to the prompt estimate the routing sort
    /// compares against provider capacities:
    /// `ceil(countable_input × factor) + media/template overhead`. Input
    /// only: `max_tokens` never changes the tier, and no tokenizer is called.
    ///
    /// Runs ONLY for models whose providers declare ≥2 distinct context
    /// capacities (e.g. glm-5.2's 262k fleet + 1M tier) — for every other
    /// model this is a no-op and the hint keeps its original (PR #838)
    /// semantics, so their routing is unchanged. The estimate is computed
    /// here, from the full request (text + tools + media + template
    /// overhead), NOT taken from the service-side hint — keeping the richer
    /// accounting scoped to multi-tier models only.
    async fn refine_context_requirement(
        &self,
        model_id: &str,
        params: &ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        let Some(caps) = self.declared_capacities(model_id).await else {
            return;
        };

        let distinct: std::collections::BTreeSet<u32> =
            caps.iter().filter_map(|(_, c)| *c).collect();
        if distinct.len() < 2 {
            // Single-capacity (or undeclared) model: no tier decision to make;
            // leave the hint untouched so existing routing is unchanged.
            return;
        }

        let estimate = context_routing::estimate_input(params);
        let required = context_routing::requirement(&estimate).min(u32::MAX as u64) as u32;
        hints.estimated_tokens = Some(required);

        // Numbers only — never content (see CLAUDE.md logging rules).
        if context_routing::is_heavy(u64::from(required), caps.iter().map(|(_, cap)| *cap)) {
            tracing::info!(
                model_id = %model_id,
                required_tokens = required,
                "Request exceeds the base tier's context window; routing to a longer-context provider"
            );
        } else {
            tracing::debug!(
                model_id = %model_id,
                required_tokens = required,
                "Refined context requirement for tier routing"
            );
        }
    }

    /// Each of `model_id`'s providers with its declared context capacity
    /// (`None` when undeclared), or `None` for an unknown model.
    async fn declared_capacities(
        &self,
        model_id: &str,
    ) -> Option<Vec<(Arc<InferenceProviderTrait>, Option<u32>)>> {
        let providers = self
            .provider_mappings
            .read()
            .await
            .model_to_providers
            .get(model_id)?
            .clone();
        let states = self
            .provider_load_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        Some(
            providers
                .into_iter()
                .map(|p| {
                    let ptr = Arc::as_ptr(&p) as *const () as usize;
                    let cap = states.get(&ptr).and_then(|s| s.max_context_tokens);
                    (p, cap)
                })
                .collect(),
        )
    }

    /// Refine `hints` for the tier sort and set `params.placement`'s size and
    /// class from the same formula, for every model: placement uses it wherever the model's hosts publish frames.
    /// Both chat paths call this.
    async fn apply_context_routing(
        &self,
        model_id: &str,
        params: &mut ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        self.refine_context_requirement(model_id, params, hints)
            .await;
        // NEAR tiers only: the same provider set `placement_targets` draws
        // the tier boundary from, so an attested fallback's (smaller) window
        // never shifts the heavy class away from the Fleets' tiers.
        let caps: Vec<Option<u32>> = self
            .declared_capacities(model_id)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|(provider, _)| provider.tier() == inference_providers::ProviderTier::Near)
            .map(|(_, cap)| cap)
            .collect();
        params.placement = context_routing::placement_context(&caps, params);
    }

    pub async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
        hints: ChatRoutingHints,
    ) -> Result<StreamingResult, CompletionError> {
        Ok(self
            .chat_completion_stream_with_attribution(params, request_hash, hints)
            .await?
            .stream)
    }

    pub async fn chat_completion_stream_with_attribution(
        &self,
        mut params: ChatCompletionParams,
        request_hash: String,
        mut hints: ChatRoutingHints,
    ) -> Result<AttributedChatCompletionStream, CompletionError> {
        let model_id = params.model.clone();

        // Extract model_pub_key from params.extra for routing
        let model_pub_key_str = params
            .extra
            .remove(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let model_pub_key = model_pub_key_str.as_deref();

        // Client-facing E2EE intent: keep such requests on a capable (NEAR) provider
        // so a retryable NEAR failure doesn't fall through to Chutes' hard rejection.
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        let needs_client_e2ee = is_e2ee_v4
            || params
                .extra
                .contains_key(encryption_headers::CLIENT_PUB_KEY);

        // Turn the rough input estimate into the prompt-size requirement
        // (no-op for single-capacity models), and give placement its typed
        // context.
        self.apply_context_routing(&model_id, &mut params, &mut hints)
            .await;
        self.reject_above_long_context_limit(&params, &hints)?;

        let mut params_for_provider = params.clone();
        reinsert_pubkey_pin(&mut params_for_provider, model_pub_key_str.as_deref());

        tracing::debug!(
            model = %model_id,
            "Starting chat completion stream request"
        );

        let served = self
            .retry_with_fallback_inner(
                &model_id,
                BudgetOperation::Stream,
                model_pub_key,
                needs_client_e2ee,
                is_e2ee_v4,
                params.extra.get(encryption_headers::KEY_MODE).and_then(|mode| mode.as_str()) == Some("ephemeral"),
                &hints,
                |provider| {
                    let mut params = params_for_provider.clone();
                    route_limits::cap_attempt_output(
                        &mut params,
                        crate::usage_sink::attempt_limits(provider.provider_source()).max_tokens,
                    );
                    let request_hash = request_hash.clone();
                    async move {
                        let stream = provider
                            .chat_completion_stream(params, request_hash.clone())
                            .await?;
                        // Dropped while the first chunk is awaited (the route's bound, a client
                        // that leaves), the attempt must not leave the provider's per-request
                        // entries behind; a retryable error ends the attempt the same way.
                        let unclaimed = route_limits::UnclaimedStream::new(
                            provider.clone(),
                            request_hash.clone(),
                        );
                        let mut peekable = StreamingResultExt::peekable(stream);
                        let mut leading_control = Vec::new();
                        use futures::StreamExt as _;
                        while leading_control.len() < MAX_LEADING_CONTROL_EVENTS
                            && matches!(peekable.peek().await, Some(Ok(event)) if event.chunk.is_none())
                        {
                            if let Some(event) = peekable.next().await {
                                leading_control.push(event);
                            }
                        }
                        if let Some(Err(error)) = peekable.peek().await {
                            if Self::classify_retry_decision(error).starts_with("retryable_") {
                                return Err(error.clone());
                            }
                        }
                        unclaimed.disarm();
                        let primed: StreamingResult = if leading_control.is_empty() {
                            Box::pin(peekable)
                        } else {
                            Box::pin(futures::stream::iter(leading_control).chain(peekable))
                        };
                        Ok(primed)
                    }
                },
            )
            .await?;
        let stream = served.value;
        let provider = served.provider.clone();
        let provider_attribution = served.provider_attribution;

        // Create TTFT reporter: called by InterceptStream on Drop to feed back
        // the observed TTFT for this provider, enabling latency-aware routing on
        // future requests for the same model.
        let load_state = self.provider_load_state.clone();
        let provider_ptr = Arc::as_ptr(&provider) as *const () as usize;
        let latency_reporter: ProviderLatencyReporter = Arc::new(move |ttft_ms: i32| {
            if ttft_ms <= 0 {
                return;
            }
            let mut states = load_state.write().unwrap_or_else(|e| e.into_inner());
            let state = states.entry(provider_ptr).or_default();
            let alpha = if state.ttft_samples < TTFT_WARMUP_SAMPLES {
                TTFT_EWMA_ALPHA_WARMUP
            } else {
                TTFT_EWMA_ALPHA_STABLE
            };
            state.ttft_ewma_ms = if state.ttft_ewma_ms == 0.0 {
                ttft_ms as f64
            } else {
                alpha * ttft_ms as f64 + (1.0 - alpha) * state.ttft_ewma_ms
            };
            state.ttft_samples = state.ttft_samples.saturating_add(1);
        });

        // Store chat_id mapping for sticky routing by peeking at the first event
        // Must be synchronous to ensure attestation service can find the provider
        let mut peekable = StreamingResultExt::peekable(stream);
        let mut pinned = false;

        // Control events (blank lines, comments — no parsed chunk) may
        // precede the first data chunk. Consume and stash them so the peek
        // below sees the first parsed chunk; they are re-attached in order
        // since their raw bytes are part of the signed stream (issue #701).
        // Bounded by MAX_LEADING_CONTROL_EVENTS so a keepalive-only upstream
        // can't stall stream return or grow the stash unbounded — past the
        // cap we return the stream without pinning a sticky-routing mapping.
        let mut leading_control: Vec<Result<inference_providers::SSEEvent, CompletionError>> =
            Vec::new();
        {
            use futures::StreamExt as _;
            while leading_control.len() < MAX_LEADING_CONTROL_EVENTS
                && matches!(peekable.peek().await, Some(Ok(event)) if event.chunk.is_none())
            {
                if let Some(ev) = peekable.next().await {
                    leading_control.push(ev);
                }
            }
        }

        let first_error = match peekable.peek().await {
            Some(Ok(event)) => {
                if let Some(inference_providers::StreamChunk::Chat(chat_chunk)) = &event.chunk {
                    let chat_id = chat_chunk.id.clone();
                    tracing::info!(
                        chat_id = %chat_id,
                        "Storing chat_id mapping for streaming completion"
                    );
                    // Pin the dedicated TLS connection so signature fetches
                    // reuse the same connection that served this completion.
                    provider.pin_chat_connection(&request_hash, &chat_id);
                    pinned = true;
                    self.store_chat_id_mapping(chat_id, provider.clone()).await;
                }
                None
            }
            Some(Err(error)) => Some(error.clone()),
            None => None,
        };
        if !pinned {
            // Clean up orphaned pending client when peek fails or yields no chat_id
            provider.pin_chat_connection(&request_hash, "");
            provider.unpin_chat_connection("");
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        let stream: StreamingResult = if leading_control.is_empty() {
            Box::pin(peekable)
        } else {
            use futures::StreamExt as _;
            Box::pin(futures::stream::iter(leading_control).chain(peekable))
        };
        Ok(AttributedChatCompletionStream {
            stream,
            provider_attribution,
            latency_reporter,
        })
    }

    pub async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
        Ok(self
            .chat_completion_with_attribution(params, request_hash)
            .await?
            .response)
    }

    pub async fn chat_completion_with_attribution(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<AttributedChatCompletion, CompletionError> {
        self.chat_completion_with_attribution_and_hints(
            params,
            request_hash,
            ChatRoutingHints::default(),
        )
        .await
    }

    pub async fn chat_completion_with_attribution_and_hints(
        &self,
        mut params: ChatCompletionParams,
        request_hash: String,
        mut hints: ChatRoutingHints,
    ) -> Result<AttributedChatCompletion, CompletionError> {
        let model_id = params.model.clone();
        // Non-streaming requests may carry policy hints such as
        // `fallback_disabled`, but do not carry the stream-side prefix hash or
        // token estimate. Multi-capacity models still get context routing
        // because the refinement below computes its own estimate.
        // Extract model_pub_key from params.extra for routing before any cloning.
        // This ensures the key is removed from params.extra so it won't be passed to the provider,
        // and we have a stable reference for routing even if retries occur.
        let model_pub_key_str = params
            .extra
            .remove(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let model_pub_key = model_pub_key_str.as_deref();

        // Client-facing E2EE intent: keep such requests on a capable (NEAR) provider
        // so a retryable NEAR failure doesn't fall through to Chutes' hard rejection.
        let needs_client_e2ee = params
            .extra
            .contains_key(encryption_headers::CLIENT_PUB_KEY);

        // Turn the rough input estimate into the prompt-size requirement
        // (no-op for single-capacity models), and give placement its typed
        // context.
        self.apply_context_routing(&model_id, &mut params, &mut hints)
            .await;
        self.reject_above_long_context_limit(&params, &hints)?;

        tracing::debug!(
            model = %model_id,
            "Starting chat completion request"
        );

        // Carry the pin only in the dispatched clone so pool-side context refinement
        // continues to see params with the routing-only field removed.
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        let mut params_for_provider = params.clone();
        reinsert_pubkey_pin(&mut params_for_provider, model_pub_key_str.as_deref());

        let served = self
            .retry_with_fallback_inner(
                &model_id,
                BudgetOperation::Chat,
                model_pub_key,
                needs_client_e2ee || is_e2ee_v4,
                is_e2ee_v4,
                params
                    .extra
                    .get(encryption_headers::KEY_MODE)
                    .and_then(|mode| mode.as_str())
                    == Some("ephemeral"),
                &hints,
                |provider| {
                    let mut params = params_for_provider.clone();
                    route_limits::cap_attempt_output(
                        &mut params,
                        crate::usage_sink::attempt_limits(provider.provider_source()).max_tokens,
                    );
                    let request_hash = request_hash.clone();
                    async move { provider.chat_completion(params, request_hash).await }
                },
            )
            .await?;
        let response = served.value;
        let provider = served.provider;
        let provider_attribution = served.provider_attribution;

        // Store the chat_id mapping SYNCHRONOUSLY before returning
        // This ensures the attestation service can find the provider
        let chat_id = response.response.id.clone();
        tracing::info!(
            chat_id = %chat_id,
            "Storing chat_id mapping for non-streaming completion"
        );
        self.store_chat_id_mapping(chat_id.clone(), provider).await;
        tracing::debug!(
            chat_id = %chat_id,
            "Stored chat_id mapping before returning response"
        );

        Ok(AttributedChatCompletion {
            response,
            provider_attribution,
        })
    }

    /// Generate images using the specified model
    pub async fn image_generation(
        &self,
        params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        Ok(self
            .image_generation_with_attribution(params, request_hash)
            .await?
            .response)
    }

    pub async fn systemone_with_attribution(
        &self,
        request: inference_providers::SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
        fallback_disabled: bool,
        long_context_allowed: bool,
    ) -> Result<AttributedSystemOne, CompletionError> {
        self.reject_systemone_above_long_context_limit(&request, long_context_allowed)?;
        let hints = ChatRoutingHints {
            fallback_disabled,
            long_context_allowed,
            ..Default::default()
        };
        let served = self
            .retry_with_fallback_caps(
                &request.model,
                BudgetOperation::SystemOne,
                model_pub_key,
                false,
                &hints,
                |provider| {
                    let request = request.clone();
                    let request_hash = request_hash.clone();
                    async move {
                        let response = provider
                            .systemone(request, request_hash, model_pub_key)
                            .await?;
                        if provider.tier().is_attested() && provider.supports_chat_signatures() {
                            response.provider_decision_id()?;
                        }
                        Ok(response)
                    }
                },
            )
            .await?;
        // Classify the provider that actually served this call, including fallback.
        // Catalog flags and the trait's historical signature default are insufficient.
        let provider_signs =
            served.provider.tier().is_attested() && served.provider.supports_chat_signatures();
        let (decision_id, signature_kind) = if provider_signs {
            (
                served.value.provider_decision_id()?.to_owned(),
                crate::attestation::SignatureKind::ProviderTee,
            )
        } else {
            (
                served
                    .value
                    .decision_id
                    .clone()
                    .unwrap_or_else(|| format!("decision-{}", uuid::Uuid::new_v4())),
                crate::attestation::SignatureKind::Gateway,
            )
        };
        if !provider_signs {
            // No chat-id mapping for a gateway-signed decision; its answer is still billed
            // under the request's current attempt.
            crate::usage_sink::note_served_chat(&decision_id);
        }
        if provider_signs {
            // Providers may promote a pending request pin here. NEAR's System
            // One transport already pinned the successful response ID directly,
            // so its implementation is a no-op for this call.
            served
                .provider
                .pin_chat_connection(&request_hash, &decision_id);
            self.store_chat_id_mapping(decision_id.clone(), served.provider)
                .await;
        }
        Ok(AttributedSystemOne {
            response: served.value,
            provider_attribution: served.provider_attribution,
            decision_id,
            signature_kind,
        })
    }

    pub async fn image_generation_with_attribution(
        &self,
        mut params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<AttributedImageGeneration, ImageGenerationError> {
        let model_id = params.model.clone();

        // Extract model_pub_key from params.extra for provider-pool selection,
        // then re-insert it into the dispatched clone so the NEAR fleet adapter
        // pins the exact backend holding that key (matching chat completions).
        let model_pub_key_str = params
            .extra
            .remove(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let model_pub_key = model_pub_key_str.as_deref();
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        let needs_client_e2ee = is_e2ee_v4
            || params
                .extra
                .contains_key(encryption_headers::CLIENT_PUB_KEY);

        tracing::debug!(
            model = %model_id,
            "Starting image generation request"
        );

        let mut cloned_params = params.clone();
        if let Some(pin) = model_pub_key_str.as_deref() {
            cloned_params.extra.insert(
                encryption_headers::MODEL_PUB_KEY.to_string(),
                serde_json::Value::String(pin.to_string()),
            );
        }

        let served = self
            .retry_with_fallback_inner(
                &model_id,
                BudgetOperation::Image,
                model_pub_key,
                needs_client_e2ee,
                is_e2ee_v4,
                false,
                &ChatRoutingHints::default(),
                |provider| {
                    let params = cloned_params.clone();
                    let request_hash = request_hash.clone();
                    async move {
                        provider
                            .image_generation(params, request_hash)
                            .await
                            .map_err(|e| match e {
                                ImageGenerationError::E2eeReplay(message) => {
                                    CompletionError::E2eeReplay(message)
                                }
                                ImageGenerationError::HttpError {
                                    status_code: 400,
                                    message,
                                } if inference_providers::extract_error_code(&message)
                                    .as_deref()
                                    == Some("e2ee_replay") =>
                                {
                                    CompletionError::E2eeReplay(message)
                                }
                                ImageGenerationError::HttpError {
                                    status_code: 421,
                                    message,
                                } => CompletionError::NoPubKeyProvider(message),
                                ImageGenerationError::HttpError {
                                    status_code,
                                    message,
                                } => CompletionError::HttpError {
                                    status_code,
                                    message,
                                    is_external: false,
                                },
                                ImageGenerationError::GenerationError(msg) => {
                                    CompletionError::CompletionError(msg)
                                }
                            })
                    }
                },
            )
            .await
            .map_err(|e| match e {
                CompletionError::Admission {
                    status_code,
                    message,
                }
                | CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => ImageGenerationError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::E2eeReplay(message) => ImageGenerationError::E2eeReplay(message),
                CompletionError::NoPubKeyProvider(message) => ImageGenerationError::HttpError {
                    status_code: 421,
                    message,
                },
                CompletionError::Timeout {
                    timeout_seconds, ..
                } => ImageGenerationError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(timeout_seconds),
                },
                other => ImageGenerationError::GenerationError(other.to_string()),
            })?;
        let response = served.value;
        let provider = served.provider;
        let provider_attribution = served.provider_attribution;

        // Store the chat_id mapping so attestation service can find the provider
        // (same pattern as chat_completion)
        let image_id = response.response.id.clone();
        tracing::info!(
            image_id = %image_id,
            "Storing chat_id mapping for image generation"
        );
        self.store_chat_id_mapping(image_id, provider).await;

        Ok(AttributedImageGeneration {
            response,
            provider_attribution,
        })
    }

    pub async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        let model_id = params.model.clone();
        let file_size_kb = params.file_bytes.len() / 1024;

        tracing::debug!(
            model = %model_id,
            filename_len = params.filename.len(),
            file_size_kb = file_size_kb,
            "Starting audio transcription request"
        );

        let served = self
            .retry_with_fallback(&model_id, BudgetOperation::Audio, None, |provider| {
                let params = params.clone();
                let request_hash = request_hash.clone();
                async move {
                    provider
                        .audio_transcription(params, request_hash)
                        .await
                        // Classify the provider's failure so the structured HTTP
                        // status survives retry/fallback only where that is
                        // correct. Genuine client-input 4xx (400/413/415/422)
                        // stay structured: the route returns invalid_request_error
                        // and the pool fast-returns without wasting fallback on a
                        // payload that fails everywhere. 5xx/429 stay structured
                        // too, so retry, failover, and the service status mapping
                        // work. Provider-infra 4xx — 401/403 (our creds), 404
                        // (missing/stale route), 408 (timeout) — are NOT client
                        // input: drop them to a generic provider failure so the
                        // request can fall through to other providers and surfaces
                        // as a 5xx server error, not misleading bad-audio guidance.
                        // is_external=false: this is our own vLLM whisper backend.
                        .map_err(|e| match e {
                            AudioTranscriptionError::HttpError {
                                status_code,
                                message,
                            } if is_client_audio_input_status(status_code)
                                || status_code >= 500
                                || status_code == 429 =>
                            {
                                CompletionError::HttpError {
                                    status_code,
                                    message,
                                    is_external: false,
                                }
                            }
                            AudioTranscriptionError::HttpError {
                                status_code,
                                message,
                            } => CompletionError::CompletionError(format!(
                                "HTTP error {status_code}: {message}"
                            )),
                            AudioTranscriptionError::Admission {
                                status_code,
                                message,
                            } => CompletionError::Admission {
                                status_code,
                                message,
                            },
                            AudioTranscriptionError::TranscriptionError(msg) => {
                                CompletionError::CompletionError(msg)
                            }
                        })
                }
            })
            .await
            .map_err(|e| match e {
                // Carry the structured status back out for the codes kept
                // structured above (client-input 4xx, 5xx, 429) so the service
                // layer maps them per-code (client 4xx -> invalid_request_error,
                // 5xx -> 502, 503 -> overloaded, 429 -> rate limit). Infra 4xx
                // were already downgraded to a generic provider failure and fall
                // through the `other` arm to a 502 server error.
                CompletionError::Admission {
                    status_code,
                    message,
                } => AudioTranscriptionError::Admission {
                    status_code,
                    message,
                },
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => AudioTranscriptionError::HttpError {
                    status_code,
                    message: Self::sanitize_error_message(&message),
                },
                other => AudioTranscriptionError::TranscriptionError(Self::sanitize_error_message(
                    &other.to_string(),
                )),
            })?;
        let response = served.value;

        tracing::info!(
            model = %model_id,
            duration = ?response.duration,
            "Audio transcription completed successfully"
        );

        Ok(response)
    }

    pub async fn image_edit(
        &self,
        params: ImageEditParams,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        Ok(self
            .image_edit_with_attribution(params, request_hash)
            .await?
            .response)
    }

    pub async fn image_edit_with_attribution(
        &self,
        params: ImageEditParams,
        request_hash: String,
    ) -> Result<AttributedImageEdit, ImageEditError> {
        let model_id = params.model.clone();

        tracing::debug!(
            model = %model_id,
            "Starting image edit request"
        );

        // Wrap params in Arc to enable cheap cloning across retries.
        // Since image data is already Arc<Vec<u8>>, cloning the params struct is now O(1).
        // Each retry clones the Arc pointer (8 bytes) instead of the entire struct.
        let params = Arc::new(params);

        let served = self
            .retry_with_fallback(&model_id, BudgetOperation::ImageEdit, None, |provider| {
                let params = params.clone();
                let request_hash = request_hash.clone();
                async move {
                    provider
                        .image_edit(params, request_hash)
                        .await
                        .map_err(|e| CompletionError::CompletionError(e.to_string()))
                }
            })
            .await
            .map_err(|e| match e {
                CompletionError::Admission {
                    status_code,
                    message,
                } => ImageEditError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => ImageEditError::HttpError {
                    status_code,
                    message,
                },
                CompletionError::Timeout {
                    timeout_seconds, ..
                } => ImageEditError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(timeout_seconds),
                },
                other => ImageEditError::EditError(other.to_string()),
            })?;
        let response = served.value;
        let provider = served.provider;
        let provider_attribution = served.provider_attribution;

        // Store the chat_id mapping so attestation service can find the provider
        // (same pattern as image_generation)
        let image_id = response.response.id.clone();
        tracing::info!(
            image_id = %image_id,
            "Storing chat_id mapping for image edit"
        );
        self.store_chat_id_mapping(image_id, provider).await;

        Ok(AttributedImageEdit {
            response,
            provider_attribution,
        })
    }

    pub async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError> {
        let model_id = params.model.clone();
        let model_pub_key = params
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");

        tracing::debug!(
            model = %model_id,
            document_count = params.documents.len(),
            "Starting rerank request"
        );

        let providers = match self
            .get_providers_with_fallback(&model_id, model_pub_key, &ChatRoutingHints::default())
            .await
        {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(RerankError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(RerankError::GenerationError(format!(
                    "Model '{}' not found in provider pool",
                    model_id
                )));
            }
        };

        // Try reranking with each provider (with fallback)
        let mut last_error: Option<RerankError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_limits(provider.provider_source()).timeout_ms,
                |seconds| RerankError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.rerank(params.clone()),
            )
            .await
            {
                Ok(response) => {
                    tracing::info!(
                        model = %model_id,
                        result_count = response.results.len(),
                        "Rerank completed successfully"
                    );
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        RerankError::E2eeReplay(message) => Some(message.as_str()),
                        RerankError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            if !is_e2ee_v4 {
                                return Err(RerankError::GenerationError(
                                    Self::sanitize_error_message(&prior.to_string()),
                                ));
                            }
                            return Err(match prior {
                                RerankError::HttpError {
                                    status_code,
                                    message,
                                } => RerankError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                RerankError::E2eeReplay(msg) => {
                                    RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
                                }
                                RerankError::GenerationError(msg) => {
                                    RerankError::GenerationError(Self::sanitize_error_message(&msg))
                                }
                            });
                        }
                        return Err(RerankError::E2eeReplay(Self::sanitize_error_message(
                            replay_msg,
                        )));
                    }
                    let (status_code, message) = match &e {
                        RerankError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        RerankError::E2eeReplay(message) => (Some(400), message.as_str()),
                        RerankError::GenerationError(message) => (None, message.as_str()),
                    };
                    tracing::warn!(
                        model = %model_id,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Rerank failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            RerankError::HttpError {
                                status_code,
                                message,
                            } => RerankError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            RerankError::E2eeReplay(msg) => {
                                RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
                            }
                            RerankError::GenerationError(msg) => {
                                RerankError::GenerationError(Self::sanitize_error_message(&msg))
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        if !is_e2ee_v4 {
            // Preserve the legacy pre-v4 contract: exhausted provider attempts
            // return GenerationError (surfaced as a generic HTTP 502).
            let error_msg = last_error
                .map(|e| Self::sanitize_error_message(&e.to_string()))
                .unwrap_or_else(|| "No providers available for reranking".to_string());
            return Err(RerankError::GenerationError(error_msg));
        }

        // Under E2EE v4, preserve HttpError status code instead of masking as 502.
        Err(match last_error {
            Some(RerankError::HttpError {
                status_code,
                message,
            }) => RerankError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(RerankError::E2eeReplay(msg)) => {
                RerankError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(RerankError::GenerationError(msg)) => {
                RerankError::GenerationError(Self::sanitize_error_message(&msg))
            }
            None => {
                RerankError::GenerationError("No providers available for reranking".to_string())
            }
        })
    }

    pub async fn embeddings(
        &self,
        model: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
        let model_pub_key = extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        tracing::debug!(model = %model, "Starting embeddings request");

        let providers = match self
            .get_providers_with_fallback(model, model_pub_key, &ChatRoutingHints::default())
            .await
        {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(inference_providers::EmbeddingError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(inference_providers::EmbeddingError::RequestFailed(format!(
                    "Model '{}' not found in provider pool",
                    model
                )));
            }
        };

        // Try with each provider (with fallback)
        let mut last_error: Option<inference_providers::EmbeddingError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_limits(provider.provider_source()).timeout_ms,
                |seconds| inference_providers::EmbeddingError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.embeddings_raw(body.clone(), extra.clone()),
            )
            .await
            {
                Ok(response) => {
                    tracing::info!(model = %model, "Embeddings completed successfully");
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        inference_providers::EmbeddingError::E2eeReplay(message) => {
                            Some(message.as_str())
                        }
                        inference_providers::EmbeddingError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            return Err(match prior {
                                inference_providers::EmbeddingError::HttpError {
                                    status_code,
                                    message,
                                } => inference_providers::EmbeddingError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                inference_providers::EmbeddingError::E2eeReplay(msg) => {
                                    inference_providers::EmbeddingError::E2eeReplay(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                                inference_providers::EmbeddingError::RequestFailed(msg) => {
                                    inference_providers::EmbeddingError::RequestFailed(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                            });
                        }
                        return Err(inference_providers::EmbeddingError::E2eeReplay(
                            Self::sanitize_error_message(replay_msg),
                        ));
                    }
                    let (status_code, message) = match &e {
                        inference_providers::EmbeddingError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        inference_providers::EmbeddingError::E2eeReplay(message) => {
                            (Some(400), message.as_str())
                        }
                        inference_providers::EmbeddingError::RequestFailed(message) => {
                            (None, message.as_str())
                        }
                    };
                    tracing::warn!(
                        model = %model,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Embeddings failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            inference_providers::EmbeddingError::HttpError {
                                status_code,
                                message,
                            } => inference_providers::EmbeddingError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            inference_providers::EmbeddingError::E2eeReplay(msg) => {
                                inference_providers::EmbeddingError::E2eeReplay(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                            inference_providers::EmbeddingError::RequestFailed(msg) => {
                                inference_providers::EmbeddingError::RequestFailed(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        // Preserve the HttpError variant so the caller can see the upstream
        // status code and propagate a meaningful response (e.g. 400 for a
        // client-side parameter error). Collapsing to RequestFailed loses the
        // status code and forces every upstream error to surface as 502.
        Err(match last_error {
            Some(inference_providers::EmbeddingError::HttpError {
                status_code,
                message,
            }) => inference_providers::EmbeddingError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(inference_providers::EmbeddingError::E2eeReplay(msg)) => {
                inference_providers::EmbeddingError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(inference_providers::EmbeddingError::RequestFailed(msg)) => {
                inference_providers::EmbeddingError::RequestFailed(Self::sanitize_error_message(
                    &msg,
                ))
            }
            None => inference_providers::EmbeddingError::RequestFailed(
                "No providers available for embeddings".to_string(),
            ),
        })
    }

    /// Dispatch native Responses once, without falling back to Chat Completions.
    pub async fn responses_raw(
        &self,
        model: &str,
        mut body: serde_json::Value,
        fallback_enabled: bool,
    ) -> Result<
        (
            inference_providers::responses_raw::ResponsesRawResponse,
            crate::usage::ProviderAttribution,
        ),
        CompletionError,
    > {
        let providers = self
            .get_providers_with_fallback(
                model,
                None,
                &ChatRoutingHints {
                    fallback_disabled: !fallback_enabled,
                    ..Default::default()
                },
            )
            .await
            .ok_or_else(|| {
                CompletionError::CompletionError("No native Responses provider".into())
            })?;
        let provider = providers
            .into_iter()
            .find(|p| p.supports_responses_raw())
            .ok_or_else(|| {
                CompletionError::CompletionError("No native Responses provider".into())
            })?;
        let attribution = served_provider_attribution(
            provider.as_ref(),
            self.is_registered_fallback_provider(model, &provider),
        );
        crate::usage::budget::before_attempt()
            .await
            .map_err(crate::usage::budget::completion_error)?;
        crate::usage_sink::sent_to(provider.provider_source());
        let limits = crate::usage_sink::attempt_limits(provider.provider_source());
        route_limits::cap_body_field(&mut body, "max_output_tokens", limits.max_tokens);
        let response = route_limits::bound_attempt(
            limits.timeout_ms,
            |seconds| route_limits::completion_timeout("responses_raw", seconds),
            provider.responses_raw(body),
        )
        .await;
        if response.is_err() {
            inference_providers::retry_admission::attempt_failed().await;
        }
        let response = response?;
        Ok((response, attribution))
    }

    /// Dispatch one native Anthropic request without retrying or crossing
    /// protocol/provider boundaries.
    pub async fn anthropic_raw(
        &self,
        model: &str,
        mut request: AnthropicRawRequest,
    ) -> Result<AttributedAnthropicRawResponse, AnthropicRawError> {
        tracing::debug!(model = %model, endpoint = ?request.endpoint, "Starting native Anthropic request");

        let providers = self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
            .await
            .ok_or(AnthropicRawError::UnsupportedProvider)?;
        let provider = providers
            .into_iter()
            .find(|provider| provider.supports_anthropic_raw())
            .ok_or(AnthropicRawError::UnsupportedProvider)?;

        let provider_attribution = served_provider_attribution(provider.as_ref(), false);
        if request.endpoint == inference_providers::AnthropicRawEndpoint::Messages {
            crate::usage::budget::before_attempt().await.map_err(|e| {
                AnthropicRawError::Budget {
                    status_code: crate::usage::budget::admission_status(&e),
                    message: crate::usage::budget::public_message(&e),
                }
            })?;
        }
        crate::usage_sink::sent_to(provider.provider_source());
        let limits = crate::usage_sink::attempt_limits(provider.provider_source());
        if request.endpoint == inference_providers::AnthropicRawEndpoint::Messages {
            route_limits::cap_body_field(&mut request.body, "max_tokens", limits.max_tokens);
        }
        let response = route_limits::bound_attempt(
            limits.timeout_ms,
            |seconds| AnthropicRawError::Transport(route_limits::timeout_message(seconds)),
            provider.anthropic_raw(request),
        )
        .await;
        if response.is_err() {
            inference_providers::retry_admission::attempt_failed().await;
        }
        let response = response?;

        Ok(AttributedAnthropicRawResponse {
            response,
            provider_attribution,
        })
    }

    pub async fn privacy_classify(
        &self,
        model: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
        tracing::debug!(model = %model, "Starting privacy classify request");

        let providers = match self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
            .await
        {
            Some(p) => p,
            None => {
                return Err(inference_providers::PrivacyClassifyError::RequestFailed(
                    format!("Model '{}' not found in provider pool", model),
                ));
            }
        };

        // Each provider is tried at most once. An overloaded (503) provider
        // did not process the request, so the next provider may serve it; if
        // none does, the overload is reported (with its Retry-After) rather
        // than a later provider's server or connection failure. A client 4xx
        // still wins, since retrying the same payload cannot succeed. A 504
        // means the work may still be running upstream, so it is returned
        // without trying others.
        let mut last_error = None;
        let mut overloaded = None;
        let mut client_error = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_limits(provider.provider_source()).timeout_ms,
                |seconds| inference_providers::PrivacyClassifyError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.privacy_classify_raw(body.clone(), extra.clone()),
            )
            .await
            {
                Ok(response) => {
                    tracing::debug!(model = %model, "Privacy classify completed successfully");
                    return Ok(response);
                }
                Err(e) => {
                    // Privacy-filter error messages may embed the upstream
                    // response body (HttpError carries the verbatim text).
                    // A misbehaving filter that echoes its input would
                    // route customer PII straight to application logs.
                    // Log only the category + status code.
                    let error_category = Self::privacy_classify_error_category(&e);
                    match e {
                        inference_providers::PrivacyClassifyError::HttpError {
                            status_code: 504,
                            ..
                        } => {
                            tracing::warn!(
                                model = %model,
                                error_category,
                                "Privacy classify timed out upstream, not retrying"
                            );
                            return Err(Self::sanitize_privacy_classify_error(e));
                        }
                        inference_providers::PrivacyClassifyError::Overloaded { .. } => {
                            overloaded = Some(e);
                        }
                        // Kept apart so a later provider's failure cannot
                        // replace it.
                        inference_providers::PrivacyClassifyError::HttpError {
                            status_code: 400..=499,
                            ..
                        } => {
                            client_error.get_or_insert(e);
                        }
                        _ => last_error = Some(e),
                    }
                    tracing::warn!(
                        model = %model,
                        error_category,
                        "Privacy classify failed with provider, trying next"
                    );
                }
            }
        }

        Err(match client_error.or(overloaded).or(last_error) {
            Some(e) => Self::sanitize_privacy_classify_error(e),
            None => inference_providers::PrivacyClassifyError::RequestFailed(
                "No providers available for privacy classify".to_string(),
            ),
        })
    }

    /// Final error for the caller: only the status code (and an overload's
    /// Retry-After) is kept; the upstream response text is dropped. The status
    /// stays an `HttpError` so callers can tell a client 4xx from an outage.
    fn sanitize_privacy_classify_error(
        err: inference_providers::PrivacyClassifyError,
    ) -> inference_providers::PrivacyClassifyError {
        use inference_providers::PrivacyClassifyError as E;
        match err {
            E::HttpError { status_code, .. } => E::HttpError {
                status_code,
                message: format!("PII detector returned HTTP {status_code}"),
            },
            E::RequestFailed(_) => E::RequestFailed("PII detector unreachable".to_string()),
            overloaded @ E::Overloaded { .. } => overloaded,
        }
    }

    pub async fn score(
        &self,
        params: inference_providers::ScoreParams,
        request_hash: String,
    ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
        let model_id = params.model.clone();
        let model_pub_key = params
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str());
        let is_e2ee_v4 = params
            .extra
            .get(encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");

        tracing::debug!(model = %model_id, "Starting score request");

        let providers = match self
            .get_providers_with_fallback(&model_id, model_pub_key, &ChatRoutingHints::default())
            .await
        {
            Some(p) => p,
            None => {
                if model_pub_key.is_some() {
                    return Err(inference_providers::ScoreError::HttpError {
                        status_code: 421,
                        message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                    });
                }
                return Err(inference_providers::ScoreError::GenerationError(format!(
                    "Model '{}' not found in provider pool",
                    model_id
                )));
            }
        };

        // Try scoring with each provider (with fallback)
        let mut last_error: Option<inference_providers::ScoreError> = None;
        for provider in providers {
            crate::usage_sink::sent_to(provider.provider_source());
            match route_limits::bound_attempt(
                crate::usage_sink::attempt_limits(provider.provider_source()).timeout_ms,
                |seconds| inference_providers::ScoreError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.score(params.clone(), request_hash.clone()),
            )
            .await
            {
                Ok(response) => {
                    tracing::info!(
                        model = %model_id,
                        "Score completed successfully"
                    );
                    return Ok(response);
                }
                Err(e) => {
                    let replay_message = match &e {
                        inference_providers::ScoreError::E2eeReplay(message) => {
                            Some(message.as_str())
                        }
                        inference_providers::ScoreError::HttpError {
                            status_code: 400,
                            message,
                        } if inference_providers::extract_error_code(message).as_deref()
                            == Some("e2ee_replay") =>
                        {
                            Some(message.as_str())
                        }
                        _ => None,
                    };
                    if let Some(replay_msg) = replay_message {
                        if let Some(prior) = last_error.take() {
                            if !is_e2ee_v4 {
                                return Err(inference_providers::ScoreError::GenerationError(
                                    Self::sanitize_error_message(&prior.to_string()),
                                ));
                            }
                            return Err(match prior {
                                inference_providers::ScoreError::HttpError {
                                    status_code,
                                    message,
                                } => inference_providers::ScoreError::HttpError {
                                    status_code,
                                    message: Self::sanitize_error_message(&message),
                                },
                                inference_providers::ScoreError::E2eeReplay(msg) => {
                                    inference_providers::ScoreError::E2eeReplay(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                                inference_providers::ScoreError::GenerationError(msg) => {
                                    inference_providers::ScoreError::GenerationError(
                                        Self::sanitize_error_message(&msg),
                                    )
                                }
                            });
                        }
                        return Err(inference_providers::ScoreError::E2eeReplay(
                            Self::sanitize_error_message(replay_msg),
                        ));
                    }
                    let (status_code, message) = match &e {
                        inference_providers::ScoreError::HttpError {
                            status_code,
                            message,
                        } => (Some(*status_code), message.as_str()),
                        inference_providers::ScoreError::E2eeReplay(message) => {
                            (Some(400), message.as_str())
                        }
                        inference_providers::ScoreError::GenerationError(message) => {
                            (None, message.as_str())
                        }
                    };
                    tracing::warn!(
                        model = %model_id,
                        status_code,
                        error_category = Self::provider_error_category(status_code),
                        error_message_len = message.len(),
                        "Score failed with provider"
                    );
                    // Under E2EE v4, only fail over across providers on
                    // guaranteed pre-execution 429/503. Preserve legacy
                    // multi-provider fallback for plaintext and v1-v3 requests.
                    if is_e2ee_v4 && !matches!(status_code, Some(429) | Some(503)) {
                        return Err(match e {
                            inference_providers::ScoreError::HttpError {
                                status_code,
                                message,
                            } => inference_providers::ScoreError::HttpError {
                                status_code,
                                message: Self::sanitize_error_message(&message),
                            },
                            inference_providers::ScoreError::E2eeReplay(msg) => {
                                inference_providers::ScoreError::E2eeReplay(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                            inference_providers::ScoreError::GenerationError(msg) => {
                                inference_providers::ScoreError::GenerationError(
                                    Self::sanitize_error_message(&msg),
                                )
                            }
                        });
                    }
                    last_error = Some(e);
                }
            }
        }

        if !is_e2ee_v4 {
            // Preserve the legacy pre-v4 contract: exhausted provider attempts
            // return GenerationError (surfaced as a generic HTTP 502).
            let error_msg = last_error
                .map(|e| Self::sanitize_error_message(&e.to_string()))
                .unwrap_or_else(|| "No providers available for scoring".to_string());
            return Err(inference_providers::ScoreError::GenerationError(error_msg));
        }

        // Under E2EE v4, preserve HttpError status code instead of masking as 502.
        Err(match last_error {
            Some(inference_providers::ScoreError::HttpError {
                status_code,
                message,
            }) => inference_providers::ScoreError::HttpError {
                status_code,
                message: Self::sanitize_error_message(&message),
            },
            Some(inference_providers::ScoreError::E2eeReplay(msg)) => {
                inference_providers::ScoreError::E2eeReplay(Self::sanitize_error_message(&msg))
            }
            Some(inference_providers::ScoreError::GenerationError(msg)) => {
                inference_providers::ScoreError::GenerationError(Self::sanitize_error_message(&msg))
            }
            None => inference_providers::ScoreError::GenerationError(
                "No providers available for scoring".to_string(),
            ),
        })
    }

    /// Create an external provider from a model name and provider config JSON.
    /// Returns a tuple of (provider Arc, backend_type string) without inserting it into any map.
    fn create_external_provider(
        &self,
        model_name: &str,
        provider_config: serde_json::Value,
    ) -> Result<(Arc<InferenceProviderTrait>, String), String> {
        let mut provider_config = provider_config;
        inference_providers::non_attested::external::validate_external_provider_config(
            &provider_config,
        )
        .map_err(str::to_string)?;

        // Extract and remove per-model api_key after validating the complete raw
        // shape, then deserialize the remaining backend-specific configuration.
        let per_model_api_key = provider_config
            .as_object_mut()
            .and_then(|obj| obj.remove("api_key"))
            .and_then(|v| v.as_str().map(String::from));
        // Admin reads return the key as "***". A row that stored that
        // placeholder has no real key, so fail closed rather than send it
        // upstream or fall back to a server key.
        if per_model_api_key.as_deref() == Some(crate::admin::REDACTED_API_KEY) {
            tracing::error!(
                model = %model_name,
                "providerConfig.api_key is the redaction placeholder; provider not registered"
            );
            return Err(
                "providerConfig.api_key is the redaction placeholder \"***\", not a key; \
                 set the real key in the model's provider configuration"
                    .to_string(),
            );
        }
        let config: ProviderConfig = serde_json::from_value(provider_config)
            .map_err(|e| format!("Failed to parse provider config: {e}"))?;

        let (backend_type, base_url) = match &config {
            ProviderConfig::OpenAiCompatible { base_url, .. } => ("openai_compatible", base_url),
            ProviderConfig::Anthropic { base_url, .. } => ("anthropic", base_url),
            ProviderConfig::Gemini { base_url, .. } => ("gemini", base_url),
            ProviderConfig::TypeSafe { base_url, .. } => ("typesafe", base_url),
        };
        let backend_type = backend_type.to_string();

        let api_key = per_model_api_key
            .or_else(|| {
                self.external_configs
                    .get_api_key(&backend_type, base_url)
                    .map(|s| s.to_string())
            })
            .ok_or_else(|| {
                format!(
                    "No API key configured for backend type '{}'. \
                     Server keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, TYPESAFE_API_KEY) \
                     are only used for their provider's official HTTPS host; \
                     for any other base_url include 'api_key' in the model's providerConfig",
                    backend_type
                )
            })?;

        let external_config = ExternalProviderConfig {
            model_name: model_name.to_string(),
            provider_config: config,
            api_key,
            timeout_seconds: self.external_configs.timeout_seconds,
        };

        let provider =
            Arc::new(ExternalProvider::new(external_config)) as Arc<InferenceProviderTrait>;
        Ok((provider, backend_type))
    }

    /// Return the set of model names currently registered in provider_mappings.
    pub async fn registered_model_names(&self) -> Vec<String> {
        let mappings = self.provider_mappings.read().await;
        mappings.model_to_providers.keys().cloned().collect()
    }

    fn metadata_for_registered_model(
        model_name: &str,
        response: &inference_providers::models::ModelsResponse,
    ) -> BackendModelMetadata {
        let mut exact_metadata = BackendModelMetadata::default();
        for model in response.data.iter().filter(|model| model.id == model_name) {
            exact_metadata.merge_max(BackendModelMetadata::from_provider_model(model));
        }
        if exact_metadata.has_metadata() {
            return exact_metadata;
        }

        if response.data.len() == 1 {
            return response
                .data
                .first()
                .map(BackendModelMetadata::from_provider_model)
                .unwrap_or_default();
        }

        BackendModelMetadata::default()
    }

    pub async fn max_model_metadata_by_model(&self) -> HashMap<String, BackendModelMetadata> {
        let model_providers: Vec<(String, Vec<Arc<InferenceProviderTrait>>)> = {
            let mappings = self.provider_mappings.read().await;
            mappings
                .model_to_providers
                .iter()
                .map(|(model_name, providers)| (model_name.clone(), providers.clone()))
                .collect()
        };

        let tasks: Vec<_> = model_providers
            .into_iter()
            .flat_map(|(model_name, providers)| {
                providers.into_iter().map(move |provider| {
                    let model_name = model_name.clone();
                    async move {
                        let response = provider.models().await;
                        (model_name, response)
                    }
                })
            })
            .collect();

        let mut max_metadata: HashMap<String, BackendModelMetadata> = HashMap::new();
        for (model_name, result) in futures::future::join_all(tasks).await {
            match result {
                Ok(response) => {
                    let metadata = Self::metadata_for_registered_model(&model_name, &response);
                    if metadata.has_metadata() {
                        max_metadata
                            .entry(model_name)
                            .and_modify(|stored| stored.merge_max(metadata))
                            .or_insert(metadata);
                    }
                }
                Err(error) => {
                    warn!(
                        model = %model_name,
                        error_kind = match &error {
                            inference_providers::models::ListModelsError::FetchError(_) => "fetch_error",
                            inference_providers::models::ListModelsError::InvalidResponse => "invalid_response",
                            inference_providers::models::ListModelsError::Unknown => "unknown",
                        },
                        "Failed to fetch backend model metadata"
                    );
                }
            }
        }

        max_metadata
    }

    pub async fn max_context_lengths_by_model(&self) -> HashMap<String, i32> {
        self.max_model_metadata_by_model()
            .await
            .into_iter()
            .filter_map(|(model_name, metadata)| {
                metadata
                    .context_length
                    .map(|context_length| (model_name, context_length))
            })
            .collect()
    }

    async fn external_provider_reload_generation(&self) -> u64 {
        *self.external_provider_reload_generation.lock().await
    }

    /// Apply one periodic external-provider snapshot and stale cleanup only if
    /// no admin-triggered external reload completed after the snapshot began.
    /// The generation lock covers both replacement and cleanup, so an admin
    /// reload cannot be removed by the tail end of an older refresh cycle.
    async fn apply_periodic_provider_refresh(
        &self,
        external_models: Option<Vec<(String, serde_json::Value)>>,
        valid_model_names: &std::collections::HashSet<String>,
        expected_generation: u64,
    ) -> Result<bool, String> {
        let generation = self.external_provider_reload_generation.lock().await;
        if *generation != expected_generation {
            debug!(
                expected_generation,
                current_generation = *generation,
                "Skipping stale periodic provider refresh after an admin reload"
            );
            return Ok(false);
        }

        let load_result = if let Some(models) = external_models {
            self.load_external_providers_inner(models).await
        } else {
            Ok(())
        };
        self.remove_stale_providers(valid_model_names).await;
        drop(generation);
        load_result.map(|()| true)
    }

    /// Drop the per-provider failure counters for providers replaced this refresh.
    ///
    /// `candidate_ptrs` is the over-approximate "replaced" set built from the old
    /// `model_to_providers` (it can include a pinned provider, which is never in the
    /// URL-cache reused set). `live_ptrs` is the set of pointers still backing some
    /// model after the merge. A counter is pruned only when its provider is a
    /// candidate AND no longer live — so a still-served pinned fallback, or an Arc
    /// shared by another still-served model, keeps its consecutive-failure counter
    /// and can stay demoted. Pure so the invariant is unit-testable without driving
    /// the (network/attestation-bound) refresh path.
    fn prune_replaced_failure_counts(
        counts: &mut HashMap<usize, u32>,
        candidate_ptrs: &std::collections::HashSet<usize>,
        live_ptrs: &std::collections::HashSet<usize>,
    ) {
        counts.retain(|ptr, _| live_ptrs.contains(ptr) || !candidate_ptrs.contains(ptr));
    }

    /// Load (or refresh) a set of inference_url models into the provider pool.
    ///
    /// Reuses the existing provider (and its warm TLS connections) for each model
    /// whose inference_url hasn't changed since last load; creates new providers
    /// only for models whose URL changed or that are new.
    ///
    /// The `partial` flag controls whether this is a merge or a replace.
    /// Pass `partial = true` from the admin PATCH path to upsert only the
    /// provided models without evicting untouched entries.  Pass
    /// `partial = false` from the periodic sync / startup paths to replace
    /// the URL-provider cache wholesale and prune stale entries.
    pub async fn load_inference_url_models(
        &self,
        models: Vec<(String, String, Option<u32>)>,
        partial: bool,
    ) {
        if models.is_empty() {
            return;
        }

        let api_key = self.api_key.clone();
        let pool_load_state = self.provider_load_state.clone();

        // Check which models can reuse their existing provider (URL unchanged)
        let placement_targets = Self::placement_targets(&models);
        let existing_cache = self.inference_url_providers.read().await;
        let mut reused: Vec<(String, String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut needs_creation: Vec<(String, String, Option<u32>)> = Vec::new();

        for (model_name, url, context_length) in &models {
            // A catalog change can move a URL across the tier boundary; a
            // placer's tier is fixed, so such a provider is recreated with
            // fresh handles for its new tier (the old one, and its reader,
            // go when it is dropped).
            let wanted_tier = placement_targets.get(&(model_name.clone(), url.clone()));
            let existing = existing_cache.get(url).filter(|existing| {
                match (existing.placement_tier(), wanted_tier) {
                    (Some(installed), Some(wanted)) => installed == *wanted,
                    _ => true,
                }
            });
            if let Some(existing) = existing {
                // Keep the declared capacity fresh on reuse too — an admin
                // PATCH that only changes context numbers (same URLs) must
                // take effect without provider recreation.
                if let Some(ctx) = context_length {
                    let ptr = Arc::as_ptr(existing) as *const () as usize;
                    let mut states = pool_load_state.write().unwrap_or_else(|e| e.into_inner());
                    states.entry(ptr).or_default().max_context_tokens = Some(*ctx);
                }
                reused.push((model_name.clone(), url.clone(), existing.clone()));
            } else {
                needs_creation.push((model_name.clone(), url.clone(), *context_length));
            }
        }
        drop(existing_cache);

        if !needs_creation.is_empty() {
            info!(
                new = needs_creation.len(),
                reused = reused.len(),
                "Creating new providers for changed/new inference URLs"
            );
        }

        // Phase 1: Create providers for new/changed URLs, probe attestation, and verify.
        // Discovery uses rotation SNI (model-proxy PR #27): fetch the healthy
        // backend count, then fan out one fresh-TCP call per backend index.
        // One cycle = full coverage. The serving provider shares the per-URL
        // `FingerprintState` with discovery, so every pin propagates.
        let verifier = self.attestation_verifier.clone();
        let tls_roots = self.tls_roots.clone();
        let metrics_service = self.metrics_service.get().cloned();
        let metrics_sink = self.metrics_service.clone();
        let endpoint_futures: Vec<_> = needs_creation
            .iter()
            .map(|(model_name, url, context_length)| {
                // Every tier of every model gets placement, each provider
                // with its own handle set (one writer per host map) and a
                // placer for its tier. A handle set whose hosts never
                // publish stays idle: no Valkey connection or reads.
                let placement = placement_targets
                    .get(&(model_name.clone(), url.clone()))
                    .and_then(|tier| self.placement_handles(*tier));
                let model_name = model_name.clone();
                let url = url.clone();
                let context_length = *context_length;
                let api_key = api_key.clone();
                let verifier = verifier.clone();
                let tls_roots = tls_roots.clone();
                let pool_load_state = pool_load_state.clone();
                let metrics_service = metrics_service.clone();
                let metrics_sink = metrics_sink.clone();
                async move {
                    let state =
                        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));

                    let outcome = Self::discover_model(
                        &url,
                        &model_name,
                        state.clone(),
                        &tls_roots,
                        &verifier,
                        metrics_service.as_deref(),
                    )
                    .await;
                    record_backend_key_divergence(
                        metrics_service.as_deref(),
                        &model_name,
                        &outcome,
                    );

                    // Serving provider with inline backend verification.
                    // Bucket clients are created lazily: on first use, the verifier
                    // connects to a backend, verifies attestation, and pins the
                    // fingerprint. This eliminates failures from undiscovered backends.
                    let backend_verifier = Arc::new(PoolBackendVerifier {
                        api_key: api_key.clone(),
                        model_name: model_name.clone(),
                        tls_roots: tls_roots.clone(),
                        attestation_verifier: verifier.clone(),
                        fingerprint_state: state.clone(),
                        metrics_service: metrics_sink,
                    });
                    let serving_provider =
                        Arc::new(nearai::Provider::new_with_verifier(
                            nearai::Config::new(url.clone(), api_key.clone(), None),
                            state.clone(),
                            backend_verifier,
                        ));

                    // Seed the provider's backend_count cache so traffic-time
                    // rotation-SNI fallback knows how many indices to iterate
                    // on the first 5xx — without this, the very first 5xx
                    // before any refresh cycle would skip rotation entirely.
                    serving_provider.set_backend_count(outcome.backend_count);
                    serving_provider.set_backend_keys(outcome.key_index_map());
                    serving_provider.set_known_backend_keys(outcome.homogeneous_pubkeys());
                    serving_provider.set_backend_hosts(outcome.backend_hosts());
                    if let Some(handles) = placement {
                        let tier = handles.placer.tier();
                        serving_provider.set_placement(handles);
                        info!(
                            model = %model_name,
                            tier = tier.as_str(),
                            "Smart placement installed on provider"
                        );
                    }

                    // Store the configured context length so latency routing can
                    // filter out providers that can't serve oversized requests.
                    if let Some(ctx_tokens) = context_length {
                        let ptr = Arc::as_ptr(&serving_provider) as *const () as usize;
                        let mut states = pool_load_state
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        states.entry(ptr).or_default().max_context_tokens =
                            Some(ctx_tokens);
                    }

                    if outcome.total_pinned == 0 {
                        // Fail closed: reject all TLS until a future refresh's
                        // cumulative discovery pins at least one fingerprint.
                        serving_provider.block_connections();
                        warn!(
                            model = %model_name,
                            url = %url,
                            successful_calls = outcome.successful_calls,
                            failed_calls = outcome.failed_calls,
                            verify_failures = outcome.verify_failures,
                            failure_reason_count = outcome.failure_reasons.len(),
                            "No TLS fingerprints pinned during initial discovery — provider will reject connections until attestation succeeds"
                        );
                    } else {
                        info!(
                            model = %model_name,
                            url = %url,
                            backend_count = outcome.backend_count,
                            successful_calls = outcome.successful_calls,
                            failed_calls = outcome.failed_calls,
                            verify_failures = outcome.verify_failures,
                            new_fingerprints = outcome.new_fingerprints,
                            total_pinned = outcome.total_pinned,
                            replaced_state = outcome.replaced_state,
                            distinct_keys = outcome.distinct_pubkeys().len(),
                            distinct_identities = outcome.distinct_identities().len(),
                            divergent_algo_count = outcome.divergent_algos().len(),
                            observed_fingerprint_count = outcome.observed_fingerprints.len(),
                            failure_reason_count = outcome.failure_reasons.len(),
                            "Initial attestation discovery complete"
                        );
                        // Pre-warm all bucket clients in the background so the
                        // inline verification cost is paid at startup rather than
                        // on the first request to each bucket.
                        serving_provider.clone().pre_warm();
                    }

                    let serving_trait =
                        serving_provider.clone() as Arc<InferenceProviderTrait>;
                    let pub_keys: Vec<(String, Arc<InferenceProviderTrait>)> = outcome
                        .distinct_pubkeys()
                        .into_iter()
                        .map(|pk| (pk, serving_trait.clone()))
                        .collect();

                    (
                        model_name,
                        url,
                        serving_trait,
                        pub_keys,
                        outcome.total_pinned as u32,
                        state,
                    )
                }
            })
            .collect();

        use futures::stream::{self, StreamExt};
        let new_results: Vec<_> = stream::iter(endpoint_futures)
            .buffer_unordered(20)
            .collect()
            .await;

        // Phase 2: Merge reused and new providers, update mappings.
        let mut model_providers: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
        let mut pub_key_updates: Vec<(String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut new_url_cache: HashMap<String, Arc<InferenceProviderTrait>> = HashMap::new();

        // Reused providers (URL unchanged — keep warm TLS connections).
        //
        // For providers whose per-URL `FingerprintState` is tracked (normal prod
        // case), run a small cumulative-discovery pass: N fresh attestation calls
        // with their own reqwest clients, hitting (hopefully) different L4 backends.
        // This accumulates verified TLS fingerprints over time into the shared
        // `FingerprintState`, and harvests signing pubkeys from any responses. A
        // single initial discovery only sees the backend(s) the first few TCP
        // connections happen to hash to; subsequent cycles cover the rest. Once a
        // backend's fingerprint is pinned it stays pinned for the life of the
        // provider (Pinned state only grows).
        //
        // Cumulative discovery also serves as PR #537's self-heal: if a provider
        // has no pubkey mapping (lost during a failed initial fetch), the pubkeys
        // harvested here backfill the mapping. If discovery turns up nothing at
        // all AND the mapping is still missing, evict the URL so it's recreated
        // from a fresh Bootstrap state next cycle.
        //
        // For reused providers WITHOUT tracked fingerprint state (e.g., mock
        // providers injected directly into the cache by tests), fall back to the
        // legacy per-algo refetch path which works against the trait object.
        {
            // Snapshot `pubkey_to_providers` as an immutable set of `(pubkey,
            // provider_ptr)` pairs. Using pairs (not just pointers) is key:
            // a provider can be registered for one algo (ECDSA) but missing
            // the other (Ed25519) — we want to backfill the missing algo's
            // pubkey without skipping just because *some* mapping exists.
            //
            // Kept immutable during the classify loop. A previous revision
            // used `known_ptrs.insert(ptr)` to deduplicate, which mutated the
            // set as we iterated; when two models shared one provider the
            // second iteration wrongly saw "already mapped" because the first
            // iteration had just inserted. Dedup of per-provider work is now
            // tracked separately in `processed_ptrs` below.
            let (mapped_ptrs, existing_pubkey_entries): (HashSet<usize>, HashSet<(String, usize)>) = {
                let mappings = self.provider_mappings.read().await;
                let ptrs = mappings
                    .pubkey_to_providers
                    .values()
                    .flatten()
                    .map(|p| Arc::as_ptr(p) as *const () as usize)
                    .collect();
                let pairs = mappings
                    .pubkey_to_providers
                    .iter()
                    .flat_map(|(pk, providers)| {
                        let pk = pk.clone();
                        providers
                            .iter()
                            .map(move |p| (pk.clone(), Arc::as_ptr(p) as *const () as usize))
                    })
                    .collect();
                (ptrs, pairs)
            };

            // Snapshot tracked fingerprint states — releasing the lock before
            // we await so we don't block other refresh operations.
            let tracked_states: HashMap<String, Arc<std::sync::RwLock<FingerprintState>>> = {
                let map = self.inference_url_fingerprint_states.read().await;
                map.clone()
            };

            // Classify each reused provider and build parallel work queues.
            // Running the per-provider discovery/refetch calls concurrently
            // keeps refresh latency bounded regardless of pool size — with
            // dozens of models, a sequential loop could add minutes per
            // cycle and starve the background refresh task.
            #[derive(Debug)]
            enum ReusedClassification {
                /// Blocked state — short-circuit, no network call, evict.
                EvictBlocked,
                /// Cumulative discovery with the tracked fingerprint_state.
                Discover(Arc<std::sync::RwLock<FingerprintState>>),
                /// Legacy refetch — no tracked fingerprint_state but provider
                /// has no pubkey mapping either. Falls back to the per-algo
                /// refetch path against the trait object (preserves the old
                /// behavior for test-injected MockProviders).
                LegacyRefetch,
                /// No action — provider is healthy; nothing to do this cycle.
                Skip,
            }

            use futures::FutureExt;

            type DiscoveryTask = futures::future::BoxFuture<
                'static,
                (
                    String,
                    String,
                    Arc<InferenceProviderTrait>,
                    u64,
                    DiscoveryOutcome,
                ),
            >;
            type LegacyTask = futures::future::BoxFuture<
                'static,
                (String, String, Vec<(String, Arc<InferenceProviderTrait>)>),
            >;

            let mut urls_to_evict: Vec<String> = Vec::new();
            let mut evicted_models: Vec<String> = Vec::new();
            let mut evicted_provider_ptrs: HashSet<usize> = HashSet::new();
            let mut discovery_tasks: Vec<DiscoveryTask> = Vec::new();
            let mut legacy_tasks: Vec<LegacyTask> = Vec::new();

            // `processed_ptrs` is only used to deduplicate work per provider
            // (the same Arc can back multiple models). Membership lookups
            // against `mapped_ptrs` use the immutable snapshot above.
            let mut processed_ptrs: HashSet<usize> = HashSet::new();

            for (model_name, url, provider) in &reused {
                let ptr = Arc::as_ptr(provider) as *const () as usize;
                let already_processed = !processed_ptrs.insert(ptr);
                if already_processed {
                    // Same provider already classified under another model in
                    // this loop — skip to avoid enqueuing duplicate work.
                    continue;
                }
                let provider_has_any_pubkey_mapping = mapped_ptrs.contains(&ptr);

                let classification = match tracked_states.get(url) {
                    Some(state) => {
                        let is_blocked = matches!(
                            *state.read().unwrap_or_else(|e| e.into_inner()),
                            FingerprintState::Blocked
                        );
                        if is_blocked {
                            ReusedClassification::EvictBlocked
                        } else {
                            // Always run cumulative discovery for tracked
                            // providers: accumulates fingerprints and merges
                            // any missing-algo pubkeys below. The old
                            // "only-if-missing" gate let partial pubkey
                            // mappings (e.g. ECDSA registered, Ed25519
                            // missing) persist forever.
                            ReusedClassification::Discover(state.clone())
                        }
                    }
                    None => {
                        if !provider_has_any_pubkey_mapping {
                            ReusedClassification::LegacyRefetch
                        } else {
                            ReusedClassification::Skip
                        }
                    }
                };

                match classification {
                    ReusedClassification::EvictBlocked => {
                        warn!(
                            model = %model_name,
                            url = %url,
                            "Reused provider is in Blocked state — evicting for fresh recreation"
                        );
                        urls_to_evict.push(url.clone());
                        evicted_models.push(model_name.clone());
                        evicted_provider_ptrs.insert(ptr);
                    }
                    ReusedClassification::Discover(state) => {
                        let model_name = model_name.clone();
                        let url = url.clone();
                        let provider = provider.clone();
                        // Read before the cycle starts: a count the fast
                        // poll stores meanwhile makes this cycle's push stale.
                        let generation = provider.count_generation();
                        let metrics_service = metrics_service.clone();
                        let verifier = verifier.clone();
                        let tls_roots = tls_roots.clone();
                        // No inter-model stagger: rotation routes each call
                        // to a distinct backend, so per-backend GPU evidence
                        // pressure per cycle is exactly one attestation,
                        // regardless of how many models refresh together.
                        discovery_tasks.push(
                            async move {
                                let outcome = Self::discover_model(
                                    &url,
                                    &model_name,
                                    state,
                                    &tls_roots,
                                    &verifier,
                                    metrics_service.as_deref(),
                                )
                                .await;
                                (model_name, url, provider, generation, outcome)
                            }
                            .boxed(),
                        );
                    }
                    ReusedClassification::LegacyRefetch => {
                        let model_name = model_name.clone();
                        let url = url.clone();
                        let provider = provider.clone();
                        legacy_tasks.push(
                            async move {
                                let (keys, _, _) =
                                    Self::fetch_signing_public_keys_for_both_algorithms(
                                        &provider,
                                        &model_name,
                                        &url,
                                    )
                                    .await;
                                (model_name, url, keys)
                            }
                            .boxed(),
                        );
                    }
                    ReusedClassification::Skip => {}
                }
            }

            use futures::stream::{self as fstream, StreamExt};

            // Run both buckets in parallel. Concurrency cap (10) is smaller
            // than the new-provider path's 20 because cumulative discovery
            // isn't critical-path and we don't want to pile on during refresh.
            //
            // Drained manually with `while let Some(x) = stream.next().await`
            // instead of `.collect::<Vec<_>>()` because the collector's HRTB
            // inference trips on tuples containing trait objects like
            // `Arc<dyn InferenceProvider + Send + Sync>` in this context.
            let drive_discovery = async {
                let mut stream = fstream::iter(discovery_tasks).buffer_unordered(10);
                let mut out = Vec::new();
                while let Some(x) = stream.next().await {
                    out.push(x);
                }
                out
            };
            let drive_legacy = async {
                let mut stream = fstream::iter(legacy_tasks).buffer_unordered(10);
                let mut out = Vec::new();
                while let Some(x) = stream.next().await {
                    out.push(x);
                }
                out
            };
            let (discovery_results, legacy_results) = tokio::join!(drive_discovery, drive_legacy);

            for (model_name, url, provider, generation, outcome) in discovery_results {
                record_backend_key_divergence(
                    self.metrics_service.get().map(Arc::as_ref),
                    &model_name,
                    &outcome,
                );
                if outcome.new_fingerprints > 0 || outcome.replaced_state {
                    info!(
                        model = %model_name,
                        url = %url,
                        backend_count = outcome.backend_count,
                        new_fingerprints = outcome.new_fingerprints,
                        total_pinned = outcome.total_pinned,
                        verify_failures = outcome.verify_failures,
                        replaced_state = outcome.replaced_state,
                        observed_fingerprint_count = outcome.observed_fingerprints.len(),
                        failure_reason_count = outcome.failure_reasons.len(),
                        "Cumulative discovery expanded pinned backend set"
                    );
                } else {
                    info!(
                        model = %model_name,
                        url = %url,
                        backend_count = outcome.backend_count,
                        successful_calls = outcome.successful_calls,
                        failed_calls = outcome.failed_calls,
                        verify_failures = outcome.verify_failures,
                        total_pinned = outcome.total_pinned,
                        replaced_state = outcome.replaced_state,
                        observed_fingerprint_count = outcome.observed_fingerprints.len(),
                        failure_reason_count = outcome.failure_reasons.len(),
                        "Cumulative discovery cycle (no new fingerprints)"
                    );
                }

                // Refresh the provider's backend_count cache so the
                // rotation-SNI traffic fallback uses the latest known healthy
                // count. A `count_zero` cycle yields 0 — that's still a
                // useful update because it disables rotation fallback for
                // this provider until the next cycle proves at least one
                // backend healthy again.
                //
                // Applied as one versioned push: a count the fast poll stored
                // after this cycle began is newer, so the push is discarded
                // (the poll keeps the model pending for rediscovery).
                let applied = provider.apply_discovery(inference_providers::DiscoveryPush {
                    generation,
                    count: outcome.backend_count,
                    keys: outcome.key_index_map(),
                    known_keys: outcome.homogeneous_pubkeys(),
                    hosts: outcome.backend_hosts(),
                    complete: outcome.replaced_state,
                });
                if !applied {
                    info!(
                        model = %model_name,
                        backend_count = outcome.backend_count,
                        "Discovery push older than a polled backend count; discarded"
                    );
                }

                let ptr = Arc::as_ptr(&provider) as *const () as usize;
                let provider_has_any_pubkey_mapping = mapped_ptrs.contains(&ptr);

                // Merge any pubkeys we harvested. Dedup by (pubkey, provider)
                // pair so we don't accumulate duplicates when an algo's
                // mapping already exists but another algo was missing.
                let mut backfilled = 0usize;
                for pk in outcome.distinct_pubkeys() {
                    if !existing_pubkey_entries.contains(&(pk.clone(), ptr)) {
                        backfilled += 1;
                        pub_key_updates.push((pk, provider.clone()));
                    }
                }
                if backfilled > 0 {
                    info!(
                        model = %model_name,
                        url = %url,
                        backfilled_pubkeys = backfilled,
                        "Added signing keys for reused provider via cumulative discovery"
                    );
                }

                // Evict only when the provider has no mapping AT ALL and this
                // round produced none either — a complete failure. Providers
                // with partial mappings keep serving while we retry other
                // algos on the next cycle.
                if backfilled == 0 && !provider_has_any_pubkey_mapping && outcome.total_pinned == 0
                {
                    warn!(
                        model = %model_name,
                        url = %url,
                        successful_calls = outcome.successful_calls,
                        failed_calls = outcome.failed_calls,
                        "Reused provider has no pubkey mapping and cumulative discovery found nothing — evicting for fresh recreation"
                    );
                    urls_to_evict.push(url);
                    evicted_models.push(model_name);
                    evicted_provider_ptrs.insert(ptr);
                }
            }

            for (model_name, url, keys) in legacy_results {
                if keys.is_empty() {
                    warn!(
                        model = %model_name,
                        url = %url,
                        "Legacy refetch failed — evicting from cache for fresh recreation"
                    );
                    // Find the provider Arc for this model so we can prune its
                    // pubkey mappings at eviction time.
                    if let Some((_, _, provider)) =
                        reused.iter().find(|(_, u, _)| u == &url).cloned()
                    {
                        evicted_provider_ptrs.insert(Arc::as_ptr(&provider) as *const () as usize);
                    }
                    urls_to_evict.push(url);
                    evicted_models.push(model_name);
                } else {
                    info!(
                        model = %model_name,
                        pub_keys = keys.len(),
                        "Legacy refetch recovered signing keys"
                    );
                    pub_key_updates.extend(keys);
                }
            }

            if !urls_to_evict.is_empty() {
                let evict_set: HashSet<&str> = urls_to_evict.iter().map(|u| u.as_str()).collect();
                reused.retain(|(_, url, _)| !evict_set.contains(url.as_str()));

                {
                    // Never evict a pinned (out-of-band, attested) model — a DB
                    // inference-url model sharing its name (e.g. a Blocked
                    // fingerprint) must not remove the pinned provider, which the
                    // insert guards would then refuse to restore. Mirrors the
                    // guards on the insert paths and remove_stale_providers.
                    let pinned = self
                        .pinned_models
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let mut mappings = self.provider_mappings.write().await;
                    for model in &evicted_models {
                        if pinned.contains(model) {
                            warn!(model = %model, "Skipping eviction of a pinned (attested) provider");
                            continue;
                        }
                        mappings.model_to_providers.remove(model);
                    }
                    // Prune pubkey_to_providers of entries pointing at the
                    // evicted provider Arcs. Otherwise evicted providers stay
                    // alive via their pubkey mapping (keeping their reqwest
                    // clients and, via mapped_ptrs on future refreshes, being
                    // incorrectly classified as "mapped").
                    if !evicted_provider_ptrs.is_empty() {
                        mappings.pubkey_to_providers.retain(|_, providers| {
                            providers.retain(|p| {
                                !evicted_provider_ptrs
                                    .contains(&(Arc::as_ptr(p) as *const () as usize))
                            });
                            !providers.is_empty()
                        });
                    }
                }
                {
                    let mut cache = self.inference_url_providers.write().await;
                    for url in &urls_to_evict {
                        cache.remove(url);
                    }
                }
                {
                    let mut states = self.inference_url_fingerprint_states.write().await;
                    for url in &urls_to_evict {
                        states.remove(url);
                    }
                }
                info!(
                    count = urls_to_evict.len(),
                    "Evicted blocked/dead providers from cache — will recreate next refresh"
                );
            }
        }

        for (model_name, url, provider) in &reused {
            model_providers
                .entry(model_name.clone())
                .or_default()
                .push(provider.clone());
            new_url_cache.insert(url.clone(), provider.clone());
        }

        // Newly created providers
        let mut new_fingerprint_states: HashMap<String, Arc<std::sync::RwLock<FingerprintState>>> =
            HashMap::new();
        for (model_name, url, provider, pub_keys, pinned_count, state) in &new_results {
            info!(
                model = %model_name,
                url = %url,
                pub_keys = pub_keys.len(),
                pinned_fingerprints = pinned_count,
                "Registered inference_url model"
            );
            model_providers
                .entry(model_name.clone())
                .or_default()
                .push(provider.clone());
            pub_key_updates.extend(pub_keys.iter().cloned());
            new_url_cache.insert(url.clone(), provider.clone());
            new_fingerprint_states.insert(url.clone(), state.clone());
        }

        // In partial mode (admin PATCH), identify stale URL-cache entries for models
        // whose `inference_url` is changing.  Two cases arise:
        //
        // 1. Non-pinned models: the admin route calls `unregister_provider` before
        //    this function, which already evicts the old URL entries from both caches
        //    (see the cleanup added to `unregister_provider`).  No further action
        //    needed here for that case.
        //
        // 2. Pinned models: the admin route skips `unregister_provider` for pinned
        //    models (a model with a Chutes fallback, for example).  For those models
        //    the old NEAR provider is still in `model_to_providers` when we arrive
        //    here.  We capture the old provider pointers for models being replaced,
        //    excluding reused providers, and use them to evict the corresponding old
        //    URL entries from the caches.
        //
        // Lock ordering: we read `provider_mappings` here (before the write below),
        // drop it, then separately read `inference_url_providers` — no two locks are
        // held simultaneously.
        let stale_url_cache_entries: std::collections::HashSet<String> = if partial {
            let reused_ptrs: std::collections::HashSet<usize> = reused
                .iter()
                .map(|(_, _, p)| Arc::as_ptr(p) as *const () as usize)
                .collect();
            let new_urls: std::collections::HashSet<&str> =
                new_url_cache.keys().map(|u| u.as_str()).collect();
            let old_ptrs: std::collections::HashSet<usize> = {
                let mappings = self.provider_mappings.read().await;
                let mut ptrs = std::collections::HashSet::new();
                for model_name in model_providers.keys() {
                    if let Some(old) = mappings.model_to_providers.get(model_name) {
                        for p in old {
                            let ptr = Arc::as_ptr(p) as *const () as usize;
                            if !reused_ptrs.contains(&ptr) {
                                ptrs.insert(ptr);
                            }
                        }
                    }
                }
                ptrs
            };
            if old_ptrs.is_empty() {
                std::collections::HashSet::new()
            } else {
                let cache = self.inference_url_providers.read().await;
                cache
                    .iter()
                    .filter_map(|(url, p)| {
                        let ptr = Arc::as_ptr(p) as *const () as usize;
                        if old_ptrs.contains(&ptr) && !new_urls.contains(url.as_str()) {
                            Some(url.clone())
                        } else {
                            None
                        }
                    })
                    .collect()
            }
        } else {
            std::collections::HashSet::new()
        };

        // Atomic update: replace model providers and rebuild pubkey mappings
        {
            let mut mappings = self.provider_mappings.write().await;

            // Collect reused provider ptrs so we can exclude them from pruning.
            // Reused providers keep the same Arc, so their pubkey mappings are still valid.
            let reused_provider_ptrs: std::collections::HashSet<usize> = reused
                .iter()
                .map(|(_, _, p)| Arc::as_ptr(p) as *const () as usize)
                .collect();

            // Collect old provider ptrs for models being replaced, so we can prune pubkeys.
            // Exclude reused providers — they keep their existing pubkey mappings.
            let mut old_provider_ptrs = std::collections::HashSet::new();
            for model_name in model_providers.keys() {
                if let Some(old) = mappings.model_to_providers.get(model_name) {
                    for p in old {
                        let ptr = Arc::as_ptr(p) as *const () as usize;
                        if !reused_provider_ptrs.contains(&ptr) {
                            old_provider_ptrs.insert(ptr);
                        }
                    }
                }
            }

            // Combine the discovered (NEAR) providers with the out-of-band pinned
            // (Chutes) ones so discovery can never DROP or overwrite a pinned
            // provider — see [`Self::merge_discovered_and_pinned`]. This is the exact
            // substitution-prevention the pinning exists for.
            let pinned_providers = self
                .pinned_providers
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let published: HashSet<String> = model_providers.keys().cloned().collect();
            for (model_name, providers) in
                Self::merge_discovered_and_pinned(model_providers, &pinned_providers)
            {
                mappings.model_to_providers.insert(model_name, providers);
            }
            // Publish the configured long-context boundaries of the models whose
            // providers were just replaced, under the same lock: a reader never
            // sees one load's boundary with another load's providers.
            let published_entries: Vec<(String, String, Option<u32>)> = models
                .iter()
                .filter(|(model_name, _, _)| published.contains(model_name))
                .cloned()
                .collect();
            self.record_long_context_boundaries(&published_entries);

            if !old_provider_ptrs.is_empty() {
                mappings.pubkey_to_providers.retain(|_, providers| {
                    providers.retain(|p| {
                        !old_provider_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize))
                    });
                    !providers.is_empty()
                });
                // Prune the per-provider failure counters for genuinely-replaced
                // providers. `old_provider_ptrs` OVER-approximates "replaced": a
                // pinned (Chutes) provider is collected into it on every refresh — it
                // isn't in the URL-cache `reused_provider_ptrs` set — yet it is
                // re-merged into `model_to_providers` just above, and one Arc can back
                // several models. So filter against the post-merge live pointers
                // (mirrors `prune_stale_pinned`'s shared-Arc guard): a counter is
                // dropped only when its provider is replaced AND no longer referenced.
                // Without this the prune would reset a still-served pinned fallback's
                // consecutive-failure counter every refresh, so it could never stay
                // demoted (demotion needs >=10 consecutive failures); the map is also
                // keyed by Arc pointer address, so a stale entry could let a future
                // provider at a recycled address inherit a demotion-level count.
                let live_ptrs: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .values()
                    .flat_map(|ps| ps.iter().map(|p| Arc::as_ptr(p) as *const () as usize))
                    .collect();
                Self::prune_replaced_failure_counts(
                    &mut self
                        .provider_failure_counts
                        .write()
                        .unwrap_or_else(|e| e.into_inner()),
                    &old_provider_ptrs,
                    &live_ptrs,
                );
            }

            for (key, provider) in pub_key_updates {
                mappings
                    .pubkey_to_providers
                    .entry(key)
                    .or_default()
                    .push(provider);
            }
        }

        // Log pubkey mapping state for debugging E2EE routing issues
        let (pubkey_count, pubkey_summaries) = {
            let mappings = self.provider_mappings.read().await;
            let count = mappings.pubkey_to_providers.len();
            let summaries: Vec<String> = mappings
                .pubkey_to_providers
                .iter()
                .take(10)
                .map(|(k, v)| {
                    let prefix: String = k.chars().take(16).collect();
                    format!("{}...({}chars,{}providers)", prefix, k.len(), v.len())
                })
                .collect();
            (count, summaries)
        };
        info!(
            pubkey_mapping_count = pubkey_count,
            pubkey_summaries = ?pubkey_summaries,
            "pubkey_to_providers state after update"
        );

        // Update the URL→provider cache.
        //
        // Partial mode (admin PATCH): merge new entries into the existing map
        // so that untouched models keep their warm providers and fingerprint
        // state.  Full mode (periodic sync): replace the map entirely so that
        // URLs for models that have been removed are pruned.
        {
            let mut cache = self.inference_url_providers.write().await;
            if partial {
                // Evict stale URL entries for models whose inference_url changed.
                // Without this, the old URL key would stay warm in the cache even
                // after the model's URL was updated via a PATCH, leaking state.
                for url in &stale_url_cache_entries {
                    cache.remove(url);
                }
                // Merge: only insert/replace the URLs we just processed.
                for (url, provider) in new_url_cache {
                    cache.insert(url, provider);
                }
            } else {
                *cache = new_url_cache;
            }
        }

        // Rebuild the URL → FingerprintState map so its key set exactly
        // matches the active inference_url set:
        // - Newly-created URLs take the freshly-discovered state.
        // - Reused URLs keep their existing entries (cumulative discovery
        //   mutated the Arc in place).
        // - URLs no longer in the active set are pruned on a full sync —
        //   prevents a slow leak of stale per-URL state as models are added
        //   and removed.  On a partial sync we only insert new states and
        //   leave existing ones untouched, except stale entries for models
        //   whose URL changed are evicted to match the URL cache cleanup above.
        {
            let mut states = self.inference_url_fingerprint_states.write().await;
            if partial {
                for url in &stale_url_cache_entries {
                    states.remove(url);
                }
            }
            for (url, state) in new_fingerprint_states {
                states.insert(url, state);
            }
            if !partial {
                let active_urls = self.inference_url_providers.read().await;
                states.retain(|url, _| active_urls.contains_key(url));
            }
        }

        info!(
            total = models.len(),
            reused = reused.len(),
            created = new_results.len(),
            "Loaded inference_url models"
        );
    }

    /// Refresh inference_url models from the database.
    /// Existing entries in provider_mappings are overwritten with new providers.
    async fn sync_inference_url_models(&self, models: Vec<(String, String, Option<u32>)>) {
        // Complete-set discovery path (periodic refresh): re-append pinned providers
        // for the discovered models (inside load_inference_url_models's merge), then
        // prune any pinned id that has LEFT discovery to pinned-only. The complete
        // name set is captured here so it works even when `models` is empty (the
        // last NEAR backend disappeared and every pinned id must drop its stale NEAR)
        // — load_inference_url_models early-returns on empty, so the prune is what
        // rebuilds those. Only the refresh calls this; the admin PATCH path calls
        // load_inference_url_models directly (partial batch, no prune).
        let complete_names: std::collections::HashSet<String> =
            models.iter().map(|(name, _, _)| name.clone()).collect();
        self.load_inference_url_models(models, false).await;
        self.prune_stale_pinned(&complete_names).await;
        self.prune_long_context_boundaries(&complete_names).await;
    }

    /// Remove models from provider_mappings that are not in `valid_model_names`.
    /// Also cleans up load_balancer_index and provider_failure_counts for removed providers.
    async fn remove_stale_providers(&self, valid_model_names: &std::collections::HashSet<String>) {
        // Skip ids that have an actual pinned PROVIDER (e.g. a registered Chutes
        // fallback) — they're served out-of-band and aren't in the DB-backed
        // `valid_model_names`. A *reserved-only* id (in `pinned_models` for the
        // fail-closed external block, but with no provider because Chutes failed to
        // build / the key was missing) is deliberately NOT skipped: if NEAR also
        // drops it, it has no serving provider and must be removed (fail-closed 404)
        // with full cleanup rather than lingering as a dead NEAR mapping.
        let pinned: std::collections::HashSet<String> = self
            .pinned_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        let mut mappings = self.provider_mappings.write().await;

        let stale_models: Vec<String> = mappings
            .model_to_providers
            .keys()
            .filter(|k| !valid_model_names.contains(k.as_str()) && !pinned.contains(k.as_str()))
            .cloned()
            .collect();

        if stale_models.is_empty() {
            return;
        }

        // Collect provider ptrs being removed for ancillary cleanup
        let mut removed_ptrs = std::collections::HashSet::new();
        for model_name in &stale_models {
            if let Some(providers) = mappings.model_to_providers.remove(model_name) {
                for p in &providers {
                    removed_ptrs.insert(Arc::as_ptr(p) as *const () as usize);
                }
            }
        }

        // Prune pubkey entries
        mappings.pubkey_to_providers.retain(|_, providers| {
            providers.retain(|p| !removed_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize)));
            !providers.is_empty()
        });

        // Drop mappings lock before touching std::sync locks
        drop(mappings);

        // Clean up load balancer indices and failure counts
        {
            let mut lb = self
                .load_balancer_index
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for model_name in &stale_models {
                lb.remove(model_name);
            }
        }
        self.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|key, _| !removed_ptrs.contains(key));
        self.provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|key, _| !removed_ptrs.contains(key));

        info!(
            removed = stale_models.len(),
            models = ?stale_models,
            "Removed stale providers not in database"
        );
    }

    /// Start a periodic background task that refreshes all providers from the database.
    ///
    /// Refreshes both inference_url models (VLlm providers) and external providers
    /// (OpenAI, Anthropic, etc.) on each tick. Removes providers for models that
    /// are no longer in the database.
    ///
    /// The first tick is skipped because providers are already loaded at startup.
    /// If `refresh_interval_secs` is 0, this is a no-op.
    pub async fn start_refresh_task(
        self: Arc<Self>,
        source: Arc<dyn ExternalModelsSource>,
        refresh_interval_secs: u64,
    ) {
        if refresh_interval_secs == 0 {
            debug!("Provider refresh disabled (interval is 0)");
            return;
        }

        let handle = tokio::spawn({
            let pool = self.clone();
            async move {
                let mut interval =
                    tokio::time::interval(tokio::time::Duration::from_secs(refresh_interval_secs));
                // Skip the first immediate tick (providers already loaded at startup)
                interval.tick().await;
                // The fast count poll, for Fleets whose placement hosts have
                // published, runs as its own task for as long as this one.
                let _count_poll = match Self::count_client(&pool.tls_roots) {
                    Ok(client) => Some(AbortOnDrop(tokio::spawn(Self::count_poll_loop(
                        pool.clone(),
                        source.clone(),
                        client,
                    )))),
                    Err(_) => {
                        warn!("Backend count poll client failed to build; count poll disabled");
                        None
                    }
                };
                loop {
                    interval.tick().await;
                    debug!("Running periodic provider refresh");

                    let mut valid_model_names = std::collections::HashSet::new();

                    // Refresh inference_url models
                    match source.fetch_inference_url_models().await {
                        Ok(models) => {
                            for (name, _, _) in &models {
                                valid_model_names.insert(name.clone());
                            }
                            pool.sync_inference_url_models(models).await;
                        }
                        Err(e) => {
                            warn!(
                                error_message_len = e.len(),
                                "Failed to refresh inference_url models"
                            );
                            // On failure, keep all existing inference_url models
                            // (we don't know which are still valid)
                            let mappings = pool.provider_mappings.read().await;
                            valid_model_names.extend(mappings.model_to_providers.keys().cloned());
                            drop(mappings);
                        }
                    }

                    // Snapshot before the database read. If an admin PATCH
                    // reloads an external model while this read is in flight,
                    // its newer provider must win over this periodic snapshot.
                    let external_generation = pool.external_provider_reload_generation().await;
                    let external_models = match source.fetch_external_models().await {
                        Ok(models) => {
                            for (name, _) in &models {
                                valid_model_names.insert(name.clone());
                            }
                            Some(models)
                        }
                        Err(e) => {
                            warn!(
                                error_message_len = e.len(),
                                "Failed to refresh external providers"
                            );
                            // On failure, keep all existing providers
                            let mappings = pool.provider_mappings.read().await;
                            valid_model_names.extend(mappings.model_to_providers.keys().cloned());
                            drop(mappings);
                            None
                        }
                    };

                    if let Err(e) = pool
                        .apply_periodic_provider_refresh(
                            external_models,
                            &valid_model_names,
                            external_generation,
                        )
                        .await
                    {
                        warn!(
                            error_message_len = e.len(),
                            "Failed to sync external providers"
                        );
                    }
                }
            }
        });

        let mut task_handle = self.refresh_task_handle.lock().await;
        *task_handle = Some(handle);
        info!(
            "Provider refresh task started with interval: {} seconds",
            refresh_interval_secs
        );
    }

    /// Shutdown the inference provider pool and cleanup all resources
    pub async fn shutdown(&self) {
        info!("Initiating inference provider pool shutdown");

        // Cancel the refresh task
        let mut task_handle = self.refresh_task_handle.lock().await;
        if let Some(handle) = task_handle.take() {
            handle.abort();
            info!("Refresh task cancelled");
        }
        drop(task_handle);

        // Clear all state
        let model_count = {
            let mut mappings = self.provider_mappings.write().await;
            let count = mappings.model_to_providers.len();
            *mappings = ProviderMappings::new();
            count
        };

        self.load_balancer_index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.chat_id_mapping.write().await.clear();
        self.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.inference_url_providers.write().await.clear();

        info!(model_count, "Inference provider pool shutdown completed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::with_test_budget;

    fn provider_model(
        model_id: &str,
        context_length: Option<i32>,
        max_output_length: Option<i32>,
    ) -> inference_providers::ModelInfo {
        inference_providers::ModelInfo {
            id: model_id.to_string(),
            object: "model".to_string(),
            created: 0,
            owned_by: "test".to_string(),
            context_length,
            max_model_len: None,
            max_output_length,
            top_provider: None,
        }
    }

    struct FailingModelsProvider;

    #[async_trait::async_trait]
    impl inference_providers::InferenceProvider for FailingModelsProvider {
        async fn models(
            &self,
        ) -> Result<
            inference_providers::models::ModelsResponse,
            inference_providers::models::ListModelsError,
        > {
            Err(inference_providers::models::ListModelsError::FetchError(
                "test metadata failure".to_string(),
            ))
        }

        async fn chat_completion_stream(
            &self,
            _params: ChatCompletionParams,
            _request_hash: String,
        ) -> Result<StreamingResult, CompletionError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn chat_completion(
            &self,
            _params: ChatCompletionParams,
            _request_hash: String,
        ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn text_completion_stream(
            &self,
            _params: inference_providers::CompletionParams,
        ) -> Result<StreamingResult, CompletionError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn image_generation(
            &self,
            _params: ImageGenerationParams,
            _request_hash: String,
        ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn image_edit(
            &self,
            _params: Arc<ImageEditParams>,
            _request_hash: String,
        ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn score(
            &self,
            _params: inference_providers::ScoreParams,
            _request_hash: String,
        ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn rerank(&self, _params: RerankParams) -> Result<RerankResponse, RerankError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn embeddings_raw(
            &self,
            _body: bytes::Bytes,
            _extra: std::collections::HashMap<String, serde_json::Value>,
        ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn privacy_classify_raw(
            &self,
            _body: bytes::Bytes,
            _extra: std::collections::HashMap<String, serde_json::Value>,
        ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn get_signature(
            &self,
            _chat_id: &str,
            _signing_algo: Option<String>,
        ) -> Result<inference_providers::ChatSignature, CompletionError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn get_attestation_report(
            &self,
            _model: String,
            _signing_algo: Option<String>,
            _nonce: Option<String>,
            _signing_address: Option<String>,
            _include_tls_fingerprint: bool,
        ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }

        async fn audio_transcription(
            &self,
            _params: AudioTranscriptionParams,
            _request_hash: String,
        ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
            panic!("FailingModelsProvider only supports models() in tests")
        }
    }

    #[tokio::test]
    async fn max_model_metadata_by_model_prefers_exact_backend_model_id_match() {
        let model_id = "test/model".to_string();
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let provider = Arc::new(inference_providers::mock::MockProvider::with_models(vec![
            provider_model("test/other", Some(131_072), Some(16_384)),
            provider_model(&model_id, Some(32_768), Some(4_096)),
        ]));

        pool.register_provider(model_id.clone(), provider).await;
        let metadata = pool.max_model_metadata_by_model().await;

        assert_eq!(
            metadata.get(&model_id),
            Some(&BackendModelMetadata {
                context_length: Some(32_768),
                max_output_length: Some(4_096),
            })
        );
    }

    #[tokio::test]
    async fn max_model_metadata_by_model_uses_single_model_fallback() {
        let model_id = "test/canonical".to_string();
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let provider = Arc::new(inference_providers::mock::MockProvider::with_models(vec![
            provider_model("backend/internal", Some(65_536), Some(8_192)),
        ]));

        pool.register_provider(model_id.clone(), provider).await;
        let metadata = pool.max_model_metadata_by_model().await;

        assert_eq!(
            metadata.get(&model_id),
            Some(&BackendModelMetadata {
                context_length: Some(65_536),
                max_output_length: Some(8_192),
            })
        );
    }

    #[tokio::test]
    async fn max_model_metadata_by_model_uses_max_across_two_providers() {
        let model_id = "test/model".to_string();
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.register_provider(
            model_id.clone(),
            Arc::new(inference_providers::mock::MockProvider::with_models(vec![
                provider_model(&model_id, Some(32_768), Some(8_192)),
            ])),
        )
        .await;
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            Arc::new(inference_providers::mock::MockProvider::with_models(vec![
                provider_model(&model_id, Some(65_536), Some(4_096)),
            ])),
            None,
        )
        .await;

        let metadata = pool.max_model_metadata_by_model().await;

        assert_eq!(
            metadata.get(&model_id),
            Some(&BackendModelMetadata {
                context_length: Some(65_536),
                max_output_length: Some(8_192),
            })
        );
    }

    #[tokio::test]
    async fn max_model_metadata_by_model_ignores_zero_and_negative_values() {
        let model_id = "test/model".to_string();
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.register_provider(
            model_id.clone(),
            Arc::new(inference_providers::mock::MockProvider::with_models(vec![
                provider_model(&model_id, Some(0), Some(-1)),
            ])),
        )
        .await;

        let metadata = pool.max_model_metadata_by_model().await;

        assert!(!metadata.contains_key(&model_id));
    }

    #[tokio::test]
    async fn max_model_metadata_by_model_provider_errors_do_not_prevent_other_providers() {
        let model_id = "test/model".to_string();
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.register_provider(
            model_id.clone(),
            Arc::new(inference_providers::mock::MockProvider::with_models(vec![
                provider_model(&model_id, Some(32_768), Some(4_096)),
            ])),
        )
        .await;
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            Arc::new(FailingModelsProvider),
            None,
        )
        .await;

        let metadata = pool.max_model_metadata_by_model().await;

        assert_eq!(
            metadata.get(&model_id),
            Some(&BackendModelMetadata {
                context_length: Some(32_768),
                max_output_length: Some(4_096),
            })
        );
    }

    #[test]
    fn discovery_probe_plan_covers_every_backend_algo_pair() {
        // Given: representative single- and multi-backend fleet sizes.
        for backend_count in [1, 2, 4] {
            // When: discovery builds its probe plan.
            let plan = probe_plan(backend_count);
            let actual = plan.iter().copied().collect::<HashSet<_>>();
            let expected = (0..backend_count)
                .flat_map(|index| {
                    ["ecdsa", "ed25519"]
                        .into_iter()
                        .map(move |algo| (index, algo))
                })
                .collect::<HashSet<_>>();

            // Then: every pair appears exactly once.
            assert_eq!(
                actual, expected,
                "incomplete plan for {backend_count} backends"
            );
            assert_eq!(plan.len(), actual.len(), "duplicate probe pair");
        }
    }

    #[tokio::test]
    async fn discovery_probe_collection_caps_concurrency_and_preserves_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Given: probe plans below, at, and above the per-model concurrency cap.
        for backend_count in [1, 2, 4, 8] {
            let expected = probe_plan(backend_count);
            let in_flight = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let futures = expected
                .iter()
                .copied()
                .map(|pair| {
                    let in_flight = Arc::clone(&in_flight);
                    let peak = Arc::clone(&peak);
                    async move {
                        let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(active, Ordering::SeqCst);
                        tokio::task::yield_now().await;
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        pair
                    }
                })
                .collect();

            // When: discovery collects the plan through its production seam.
            let actual = collect_probe_results(futures).await;

            // Then: every result stays in launch order and no more than eight run at once.
            assert_eq!(actual, expected);
            assert_eq!(
                peak.load(Ordering::SeqCst),
                actual.len().min(PROBE_CONCURRENCY)
            );
        }
    }

    fn backend_probe(
        index: usize,
        algo: &str,
        pubkey: &str,
        identity: Option<(&str, &str)>,
    ) -> BackendProbe {
        BackendProbe {
            index,
            algo: algo.to_string(),
            pubkey: pubkey.to_string(),
            identity: identity.map(|(root_id, app_id)| (root_id.to_string(), app_id.to_string())),
            replica_key: None,
        }
    }

    fn backend_probe_with_key(
        index: usize,
        algo: &str,
        pubkey: &str,
        replica_key: ReplicaReportKey,
    ) -> BackendProbe {
        BackendProbe {
            index,
            algo: algo.to_string(),
            pubkey: pubkey.to_string(),
            identity: None,
            replica_key: Some(replica_key),
        }
    }

    fn fake_replica_report_key(
        signing_key: &ed25519_dalek::SigningKey,
        host_id: &str,
    ) -> ReplicaReportKey {
        let verifying_key = signing_key.verifying_key();
        ReplicaReportKey {
            key_id: placement::frame::key_id(&verifying_key),
            public_key_hex: hex::encode(verifying_key.to_bytes()),
            boot_id: "boot-1".to_string(),
            host_id: host_id.to_string(),
        }
    }

    fn discovery_outcome_with_probes(
        backend_count: usize,
        backend_probes: Vec<BackendProbe>,
    ) -> DiscoveryOutcome {
        DiscoveryOutcome {
            backend_count,
            successful_calls: backend_probes.len(),
            failed_calls: 0,
            new_fingerprints: 0,
            total_pinned: backend_count,
            backend_probes,
            observed_fingerprints: Vec::new(),
            failure_reasons: Vec::new(),
            verify_failures: 0,
            replaced_state: false,
        }
    }

    #[test]
    fn partial_probe_coverage_on_a_homogeneous_fleet_does_not_restrict() {
        // Given: some probes failed, leaving only one observed algo per index,
        // while every successful response carries the same TEE identity.
        let identity = Some(("root-a", "app-a"));
        let outcome = discovery_outcome_with_probes(
            4,
            vec![
                backend_probe(0, "ecdsa", "key-a", identity),
                backend_probe(1, "ed25519", "key-b", identity),
                backend_probe(2, "ecdsa", "key-a", identity),
                backend_probe(3, "ed25519", "key-b", identity),
            ],
        );

        // When: key groups and divergence are derived.
        let key_index_map = outcome.key_index_map();

        // Then: homogeneous identity is the explicit unrestricted signal. In
        // particular, ecdsa key-a must not be restricted to observed {0, 2}.
        assert_eq!(key_index_map, HashMap::new());
        assert!(!key_index_map.contains_key("key-a"));
        assert!(outcome.divergent_algos().is_empty());
    }

    #[test]
    fn divergent_keys_restrict_when_one_identity_is_unknown() {
        // Given: one ecdsa probe has a parsed identity while the other reports
        // a distinct key but no parseable identity.
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-b", None),
            ],
        );

        // When.
        let key_index_map = outcome.key_index_map();

        // Then: key divergence activates affinity even though identity parsing
        // did not succeed for every probe.
        assert!(!key_index_map.is_empty());
        assert_eq!(key_index_map.get("key-a"), Some(&vec![0]));
        assert_eq!(key_index_map.get("key-b"), Some(&vec![1]));
    }

    #[test]
    fn homogeneous_keys_with_unknown_identities_do_not_restrict_the_fleet() {
        // Given: some probes have no parseable identity, but each algorithm
        // still reports only one distinct key.
        let outcome = discovery_outcome_with_probes(
            3,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-a", None),
                backend_probe(2, "ed25519", "key-b", None),
            ],
        );

        // When.
        let key_index_map = outcome.key_index_map();

        // Then: unknown identity alone never enables affinity restrictions.
        assert!(outcome.divergent_algos().is_empty());
        assert!(key_index_map.is_empty());
    }

    #[test]
    fn mixed_roots_group_every_algo_by_tee_identity() {
        // Given: two roots each answer one ecdsa and one ed25519 probe.
        let outcome = discovery_outcome_with_probes(
            4,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
                backend_probe(2, "ed25519", "key-c", Some(("root-1", "app"))),
                backend_probe(3, "ed25519", "key-d", Some(("root-2", "app"))),
            ],
        );

        // When.
        let key_index_map = outcome.key_index_map();

        // Then: unprobed algo/index pairs are filled from identity, not from
        // whichever indices happened to serve each algorithm.
        assert_eq!(key_index_map.get("key-a"), Some(&vec![0, 2]));
        assert_eq!(key_index_map.get("key-b"), Some(&vec![1, 3]));
        assert_eq!(key_index_map.get("key-c"), Some(&vec![0, 2]));
        assert_eq!(key_index_map.get("key-d"), Some(&vec![1, 3]));
        assert_eq!(
            outcome.divergent_algos(),
            vec!["ecdsa".to_string(), "ed25519".to_string()]
        );
    }

    #[test]
    fn mixed_root_two_backends_registers_all_four_keys() {
        // Given: each of two backend indices is under a different KMS root.
        let probes = probe_plan(2)
            .into_iter()
            .map(|(index, algo)| {
                let (pubkey, identity) = match (index, algo) {
                    (0, "ecdsa") => ("root-a-ecdsa", ("root-a", "app")),
                    (0, "ed25519") => ("root-a-ed25519", ("root-a", "app")),
                    (1, "ecdsa") => ("root-b-ecdsa", ("root-b", "app")),
                    (1, "ed25519") => ("root-b-ed25519", ("root-b", "app")),
                    _ => unreachable!("probe plan returned an unsupported pair"),
                };
                backend_probe(index, algo, pubkey, Some(identity))
            })
            .collect();
        let outcome = discovery_outcome_with_probes(2, probes);

        // When: discovery produces registration keys and affinity groups.
        let distinct_pubkeys = outcome.distinct_pubkeys();
        let key_index_map = outcome.key_index_map();

        // Then: no root/algo key can miss pubkey_to_providers registration.
        assert_eq!(
            distinct_pubkeys,
            vec![
                "root-a-ecdsa".to_string(),
                "root-a-ed25519".to_string(),
                "root-b-ecdsa".to_string(),
                "root-b-ed25519".to_string(),
            ]
        );
        assert!(distinct_pubkeys
            .iter()
            .all(|pubkey| key_index_map.contains_key(pubkey)));
    }

    #[test]
    fn backend_key_divergence_emits_one_event_per_divergent_algo() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue};

        // Given: one algorithm has two distinct KMS-root-derived keys.
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-a", "app"))),
                backend_probe(1, "ecdsa", "key-b", Some(("root-b", "app"))),
            ],
        );
        let metrics = CapturingMetricsService::new();

        // When: divergence telemetry is recorded.
        record_backend_key_divergence(Some(&metrics), "test/model", &outcome);

        // Then: one event is emitted and the distinct-key level stays log-only.
        let recorded = metrics.get_metrics();
        assert_eq!(recorded.len(), 1);
        assert!(matches!(recorded[0].value, MetricValue::Count(1)));
        assert!(
            !matches!(recorded[0].value, MetricValue::Count(2)),
            "distinct_keys must not be encoded as the counter value"
        );
        assert_eq!(
            recorded[0].tags,
            vec!["model:test/model".to_string(), "algo:ecdsa".to_string()]
        );
        assert!(
            recorded[0]
                .tags
                .iter()
                .all(|tag| !tag.starts_with("distinct_keys:")),
            "distinct_keys must not be encoded as a metric tag"
        );
    }

    #[test]
    fn unknown_identity_never_excludes_an_index_from_any_key_group() {
        // Given: index 2 has an older report with no usable TEE identity.
        let outcome = discovery_outcome_with_probes(
            3,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
                backend_probe(2, "ed25519", "key-c", None),
            ],
        );

        // When.
        let key_index_map = outcome.key_index_map();

        // Then: unknown identity fails open for every group.
        assert!(key_index_map.values().all(|indices| indices.contains(&2)));
    }

    #[test]
    fn distinct_pubkeys_keeps_divergent_keys_for_one_algo() {
        // Given: the same algo returns a different key under each root.
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
            ],
        );

        // When / Then: neither key is collapsed by first-write-wins behavior.
        assert_eq!(
            outcome.distinct_pubkeys(),
            vec!["key-a".to_string(), "key-b".to_string()]
        );
    }

    #[test]
    fn key_index_map_normalizes_keys_without_changing_probe_pubkeys() {
        // Given: each KMS root returns the same key with different casing.
        let outcome = discovery_outcome_with_probes(
            4,
            vec![
                backend_probe(0, "ecdsa", "AbCd", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "EfGh", Some(("root-2", "app"))),
                backend_probe(2, "ecdsa", "aBcD", Some(("root-1", "app"))),
                backend_probe(3, "ecdsa", "eFgH", Some(("root-2", "app"))),
            ],
        );

        // When: raw registration keys and fleet-local index groups are derived.
        let distinct_pubkeys = outcome.distinct_pubkeys();
        let key_index_map = outcome.key_index_map();

        // Then: registration preserves exactly what clients pin, while fleet
        // affinity normalizes and groups equivalent keys case-insensitively.
        assert_eq!(
            distinct_pubkeys,
            vec![
                "AbCd".to_string(),
                "EfGh".to_string(),
                "aBcD".to_string(),
                "eFgH".to_string(),
            ]
        );
        assert_eq!(key_index_map.get("abcd"), Some(&vec![0, 2]));
        assert_eq!(key_index_map.get("efgh"), Some(&vec![1, 3]));
        assert_eq!(key_index_map.len(), 2);
    }

    #[test]
    fn homogeneous_pubkeys_requires_complete_discovery_and_no_divergence() {
        let identity = Some(("root-1", "app"));

        // Incomplete discovery (e.g. only one root probed on a multi-replica
        // fleet): homogeneous_pubkeys MUST stay empty so strict v4 fails closed.
        let incomplete = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "0xAbCd", identity),
                backend_probe(0, "ed25519", "EfGh", identity),
            ],
        );
        assert!(incomplete.key_index_map().is_empty());
        assert!(incomplete.homogeneous_pubkeys().is_empty());

        // Even if replaced_state is true (e.g. backend 1's fingerprint verified
        // while its TLS channel binding mismatched so backend_probe() dropped
        // its signing key), missing per-backend probe coverage MUST stay empty.
        let mut channel_binding_gap = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "0xAbCd", identity),
                backend_probe(0, "ed25519", "EfGh", identity),
            ],
        );
        channel_binding_gap.replaced_state = true;
        assert!(channel_binding_gap.key_index_map().is_empty());
        assert!(channel_binding_gap.homogeneous_pubkeys().is_empty());

        // Missing one algorithm on a backend also fails closed even with replaced_state = true.
        let mut missing_algo = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "0xAbCd", identity),
                backend_probe(0, "ed25519", "EfGh", identity),
                backend_probe(1, "ecdsa", "0xabcd", identity),
            ],
        );
        missing_algo.replaced_state = true;
        assert!(missing_algo.key_index_map().is_empty());
        assert!(missing_algo.homogeneous_pubkeys().is_empty());

        // Complete homogeneous discovery: key_index_map stays empty while
        // homogeneous_pubkeys carries every lowercased verified signing key.
        let mut complete = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "0xAbCd", identity),
                backend_probe(0, "ed25519", "EfGh", identity),
                backend_probe(1, "ecdsa", "0xabcd", identity),
                backend_probe(1, "ed25519", "efgh", identity),
            ],
        );
        complete.replaced_state = true;
        assert!(complete.key_index_map().is_empty());
        assert_eq!(
            complete.homogeneous_pubkeys(),
            HashSet::from(["0xabcd".to_string(), "efgh".to_string()])
        );

        // Complete divergent discovery: key_index_map is populated and
        // homogeneous_pubkeys stays empty.
        let mut divergent = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
            ],
        );
        divergent.replaced_state = true;
        assert!(!divergent.key_index_map().is_empty());
        assert!(divergent.homogeneous_pubkeys().is_empty());
    }

    #[test]
    fn discovery_outcome_maps_host_to_index() {
        // Given: two verified hosts, each probed under both algos (same key
        // both times), plus one index with no verified key.
        let key_a = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let key_b = ed25519_dalek::SigningKey::from_bytes(&[9u8; 32]);
        let replica_key_a = fake_replica_report_key(&key_a, "host-a");
        let replica_key_b = fake_replica_report_key(&key_b, "host-b");
        let outcome = discovery_outcome_with_probes(
            3,
            vec![
                backend_probe_with_key(0, "ecdsa", "key-a", replica_key_a.clone()),
                backend_probe_with_key(0, "ed25519", "key-a", replica_key_a.clone()),
                backend_probe_with_key(1, "ecdsa", "key-b", replica_key_b.clone()),
                backend_probe_with_key(1, "ed25519", "key-b", replica_key_b.clone()),
                backend_probe(2, "ecdsa", "key-c", None),
                backend_probe(2, "ed25519", "key-c", None),
            ],
        );

        // When: the verified host map is built for providers.
        let hosts = outcome.backend_hosts();

        // Then: only the two verified hosts are mapped, index 2 (no key) is
        // absent, and each host has exactly one attested key despite two probes.
        assert_eq!(hosts.index_by_host.get("host-a"), Some(&0));
        assert_eq!(hosts.index_by_host.get("host-b"), Some(&1));
        assert_eq!(hosts.index_by_host.len(), 2);
        assert_eq!(hosts.keys.by_host.get("host-a").map(Vec::len), Some(1));
        assert_eq!(hosts.keys.by_host.get("host-b").map(Vec::len), Some(1));
        assert_eq!(hosts.count, 3);
        assert_eq!(
            hosts.keys.by_host.get("host-a").unwrap()[0].key,
            key_a.verifying_key()
        );
    }

    #[test]
    fn backend_hosts_registry_verifies_the_proxy_golden_frame() {
        // Given: the proxy's attested replica-report key (the golden
        // fixture's key [7u8; 32]) observed at one backend.
        let key = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let outcome = discovery_outcome_with_probes(
            1,
            vec![backend_probe_with_key(
                0,
                "ecdsa",
                "key-a",
                fake_replica_report_key(&key, "host-a"),
            )],
        );
        let golden: placement::frame::Envelope = serde_json::from_str(include_str!(
            "../../../placement/tests/fixtures/host_frame_v1.json"
        ))
        .unwrap();

        // When: the pool's host map feeds ingest.
        let hosts = outcome.backend_hosts();
        let views = placement::snapshot::Ingest::new()
            // Any clock after the fixture's engine time: this test is about
            // key discovery, not freshness.
            .accept("host-a", &golden, &hosts.keys, u64::MAX)
            .expect("proxy-sealed frame verifies against the discovered key");

        // Then: one view per replica the host frame carries.
        assert_eq!(hosts.index_by_host.get("host-a"), Some(&0));
        assert_eq!(
            views.iter().map(|v| v.slot.replica).collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn malformed_key_falls_through_to_sibling_probe_at_same_index() {
        // Given: two probes at the same index (the two algos), the first
        // carrying a key that fails to parse and the second carrying a
        // valid key for the same host.
        let key = ed25519_dalek::SigningKey::from_bytes(&[9u8; 32]);
        let mut bad_key = fake_replica_report_key(&key, "host-a");
        bad_key.public_key_hex = "not-hex".to_string();
        let good_key = fake_replica_report_key(&key, "host-a");
        let outcome = discovery_outcome_with_probes(
            1,
            vec![
                backend_probe_with_key(0, "ecdsa", "key-a", bad_key),
                backend_probe_with_key(0, "ed25519", "key-a", good_key),
            ],
        );

        // When.
        let hosts = outcome.backend_hosts();

        // Then: the malformed probe does not mask its sibling — the host
        // ends up mapped, with the valid key in the registry.
        assert_eq!(hosts.index_by_host.get("host-a"), Some(&0));
        let keys = hosts.keys.by_host.get("host-a").expect("host key present");
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].key, key.verifying_key());
    }

    #[test]
    fn duplicate_host_is_dropped() {
        // Given: the same attested host_id is reported at two different
        // backend indices in the same discovery cycle (e.g. a stale index
        // binding mid-rotation), next to an unambiguous host.
        let key_a = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let key_b = ed25519_dalek::SigningKey::from_bytes(&[8u8; 32]);
        let replica_key = fake_replica_report_key(&key_a, "host-a");
        let outcome = discovery_outcome_with_probes(
            3,
            vec![
                backend_probe_with_key(1, "ecdsa", "key-a", replica_key.clone()),
                backend_probe_with_key(0, "ecdsa", "key-a", replica_key.clone()),
                backend_probe_with_key(
                    2,
                    "ecdsa",
                    "key-b",
                    fake_replica_report_key(&key_b, "host-b"),
                ),
            ],
        );

        // When.
        let hosts = outcome.backend_hosts();

        // Then: the ambiguous host is gone from both the map and the key
        // registry, regardless of probe order; the other host is kept.
        assert_eq!(hosts.index_by_host.get("host-a"), None);
        assert!(!hosts.keys.by_host.contains_key("host-a"));
        assert_eq!(hosts.index_by_host.get("host-b"), Some(&2));
        assert!(hosts.keys.by_host.contains_key("host-b"));
        assert_eq!(hosts.index_by_host.len(), 1);
    }

    #[test]
    fn two_hosts_claiming_one_index_keep_only_the_first() {
        // Given: two different attested hosts reported at the same backend
        // index (the index-to-backend binding moved mid-cycle).
        let key_a = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
        let key_b = ed25519_dalek::SigningKey::from_bytes(&[8u8; 32]);
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe_with_key(
                    0,
                    "ecdsa",
                    "key-a",
                    fake_replica_report_key(&key_a, "host-a"),
                ),
                backend_probe_with_key(
                    0,
                    "ed25519",
                    "key-b",
                    fake_replica_report_key(&key_b, "host-b"),
                ),
            ],
        );

        // When.
        let hosts = outcome.backend_hosts();

        // Then: the index maps to one host only, and the other host has no
        // attested key, so its frames never ingest and placement can never
        // pick it (the reader skips it; the Fleet sees an incomplete map
        // until discovery settles, and falls back).
        assert_eq!(hosts.index_by_host.get("host-a"), Some(&0));
        assert_eq!(hosts.index_by_host.get("host-b"), None);
        assert!(!hosts.keys.by_host.contains_key("host-b"));
        let keys = hosts
            .keys
            .by_host
            .get("host-a")
            .expect("host-a key present");
        assert_eq!(keys.len(), 1);
        assert_eq!(
            keys[0].key_id,
            placement::frame::key_id(&key_a.verifying_key())
        );
    }

    #[test]
    fn case_variant_pubkeys_do_not_diverge() {
        // Given: one algorithm returns the same key in different ASCII cases
        // from backends with the same TEE identity.
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "AbCd", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "abcd", Some(("root-1", "app"))),
            ],
        );

        // When: diagnostic divergence and key count are derived.
        let divergent_algos = outcome.divergent_algos();
        let distinct_key_count = outcome.distinct_key_count_for_algo("ecdsa");

        // Then: key casing alone does not report a divergent fleet.
        assert!(divergent_algos.is_empty());
        assert_eq!(distinct_key_count, 1);
    }

    #[test]
    fn key_prefixes_and_count_deduplicate_case_variants_consistently() {
        // Given: one algorithm returns the same key in two cases.
        let outcome = discovery_outcome_with_probes(
            2,
            vec![
                backend_probe(0, "ecdsa", "AbCdEf0123456789", Some(("root-1", "app"))),
                backend_probe(1, "ecdsa", "aBcDeF0123456789", Some(("root-1", "app"))),
            ],
        );

        // When: diagnostic prefixes and the adjacent key count are derived.
        let key_prefixes = outcome.key_prefixes_for_algo("ecdsa");
        let distinct_key_count = outcome.distinct_key_count_for_algo("ecdsa");

        // Then: the original backend casing is retained without contradicting the count.
        assert_eq!(key_prefixes, vec!["AbCdEf0123456789".to_string()]);
        assert_eq!(key_prefixes.len(), distinct_key_count);
        assert_eq!(distinct_key_count, 1);
    }

    #[test]
    fn tee_identity_accepts_object_and_json_string_key_provider_info() {
        // Given: current and older inference-proxy report shapes.
        let object_report = serde_json::json!({
            "info": {
                "app_id": "app-a",
                "key_provider_info": {"name": "kms", "id": "root-a"}
            }
        })
        .as_object()
        .expect("test report is an object")
        .clone();
        let string_report = serde_json::json!({
            "info": {
                "app_id": "app-b",
                "key_provider_info": "{\"name\":\"kms\",\"id\":\"root-b\"}"
            }
        })
        .as_object()
        .expect("test report is an object")
        .clone();

        // When / Then.
        assert_eq!(
            tee_identity(&object_report),
            Some(("root-a".to_string(), "app-a".to_string()))
        );
        assert_eq!(
            tee_identity(&string_report),
            Some(("root-b".to_string(), "app-b".to_string()))
        );
    }

    /// Helper for `apply_pin_update` tests: build a state, run the policy,
    /// return the (PinUpdate, current pinned-set) pair.
    fn run_pin_update(
        initial: Option<&[&str]>,
        observed: &[&str],
        backend_count: usize,
        failed_calls: usize,
        verify_failures: usize,
    ) -> (PinUpdate, HashSet<String>) {
        let state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        if let Some(initial) = initial {
            let mut guard = state.write().unwrap();
            for fp in initial {
                guard.add_fingerprint((*fp).to_string());
            }
        }
        let verified: HashSet<String> = observed.iter().map(|s| (*s).to_string()).collect();
        let update = apply_pin_update(
            &state,
            &verified,
            backend_count,
            failed_calls,
            verify_failures,
        );
        let after = match &*state.read().unwrap() {
            FingerprintState::Pinned(s) => s.clone(),
            _ => HashSet::new(),
        };
        (update, after)
    }

    #[test]
    fn pin_update_complete_coverage_replaces_set() {
        // Steady state: pin set already has 5 fingerprints, cycle reconfirms
        // all 5. Coverage is complete → replace (no-op replacement).
        let (update, after) = run_pin_update(
            Some(&["a", "b", "c", "d", "e"]),
            &["a", "b", "c", "d", "e"],
            5,
            0,
            0,
        );
        assert!(update.replaced);
        assert_eq!(update.total_pinned, 5);
        assert!(update.newly_pinned.is_empty());
        assert!(update.evicted.is_empty());
        assert_eq!(after.len(), 5);
    }

    #[test]
    fn pin_update_complete_coverage_evicts_dead_backend() {
        // Backend "e" just went unhealthy → count drops to 4, cycle observes
        // 4 distinct fingerprints, full coverage → replace → "e" is gone.
        let (update, after) = run_pin_update(
            Some(&["a", "b", "c", "d", "e"]),
            &["a", "b", "c", "d"],
            4,
            0,
            0,
        );
        assert!(update.replaced);
        assert_eq!(update.total_pinned, 4);
        assert!(update.newly_pinned.is_empty());
        assert_eq!(update.evicted, vec!["e".to_string()]);
        assert!(!after.contains("e"));
        assert!(after.contains("a"));
    }

    #[test]
    fn pin_update_partial_cycle_keeps_existing_fingerprints() {
        // One backend failed mid-cycle (failed_calls=1). We observed 4 of 5
        // healthy. Cannot safely evict the missing one — additive merge.
        let (update, after) = run_pin_update(
            Some(&["a", "b", "c", "d", "e"]),
            &["a", "b", "c", "d"],
            5,
            1,
            0,
        );
        assert!(!update.replaced);
        assert_eq!(update.total_pinned, 5, "no eviction on partial cycle");
        assert!(after.contains("e"));
    }

    #[test]
    fn pin_update_partial_cycle_with_new_fingerprint_grows_additively() {
        // A previously-unknown backend showed up mid-cycle (perhaps the
        // count grew). One other call failed, so coverage is partial — but
        // we still pin the new fingerprint we did verify.
        let (update, after) = run_pin_update(Some(&["a", "b"]), &["a", "b", "f"], 4, 1, 0);
        assert!(!update.replaced);
        assert_eq!(update.newly_pinned, vec!["f".to_string()]);
        assert_eq!(update.total_pinned, 3);
        assert!(after.contains("f"));
    }

    #[test]
    fn pin_update_duplicate_observations_are_not_complete_coverage() {
        // backend_count=5 but the proxy routed two of our calls to the same
        // backend (e.g. registry race during a deploy). We only see 4
        // distinct fingerprints — fall back to additive so we don't drop
        // the missing one.
        let (update, _after) = run_pin_update(
            Some(&["a", "b", "c", "d", "e"]),
            &["a", "a", "b", "c", "d"],
            5,
            0,
            0,
        );
        assert!(!update.replaced);
        assert_eq!(update.total_pinned, 5);
    }

    #[test]
    fn pin_update_verify_failure_blocks_replacement() {
        // Realistic per-cycle shape: 4 fan-outs, 3 verified, 1 verify
        // failure. backend_count == verified.len() can't both hold when
        // verify_failures > 0, so the policy must treat this as partial
        // and keep the stale 'e' from a previous cycle pinned.
        let (update, after) =
            run_pin_update(Some(&["a", "b", "c", "d", "e"]), &["a", "b", "c"], 4, 0, 1);
        assert!(!update.replaced);
        assert_eq!(
            update.total_pinned, 5,
            "stale 'e' is kept; we couldn't verify the cycle was complete"
        );
        assert!(after.contains("e"));
    }

    #[test]
    fn pin_update_zero_backend_count_is_partial() {
        // backend_count=0 means we couldn't get a count or proxy reports
        // no healthy backends — never replace.
        let (update, after) = run_pin_update(Some(&["a", "b"]), &[], 0, 0, 0);
        assert!(!update.replaced);
        assert_eq!(after.len(), 2, "must not evict on zero-count cycle");
    }

    #[test]
    fn pin_update_from_bootstrap_first_full_coverage() {
        // First-ever discovery: state starts Bootstrap, all calls succeed,
        // full coverage. Result is Pinned with exactly the observed set.
        let (update, after) = run_pin_update(None, &["a", "b", "c"], 3, 0, 0);
        assert!(update.replaced);
        assert_eq!(update.newly_pinned.len(), 3);
        assert!(update.evicted.is_empty());
        assert_eq!(after.len(), 3);
    }

    #[test]
    fn test_classify_error_kind() {
        let cases: &[(CompletionError, &str)] = &[
            (
                CompletionError::CompletionError("anything".to_string()),
                "completion_error",
            ),
            (
                CompletionError::HttpError {
                    status_code: 502,
                    message: String::new(),
                    is_external: false,
                },
                "http_5xx",
            ),
            (
                CompletionError::HttpError {
                    status_code: 429,
                    message: String::new(),
                    is_external: false,
                },
                "http_429",
            ),
            (
                CompletionError::HttpError {
                    status_code: 408,
                    message: String::new(),
                    is_external: false,
                },
                "http_408",
            ),
            (
                CompletionError::HttpError {
                    status_code: 404,
                    message: String::new(),
                    is_external: false,
                },
                "http_4xx",
            ),
            (
                CompletionError::HttpError {
                    status_code: 200,
                    message: String::new(),
                    is_external: false,
                },
                "http_other",
            ),
            (
                CompletionError::InvalidResponse(String::new()),
                "invalid_response",
            ),
            (CompletionError::Unknown(String::new()), "unknown"),
            (
                CompletionError::NoPubKeyProvider(String::new()),
                "no_pubkey_provider",
            ),
            (
                CompletionError::Timeout {
                    operation: String::new(),
                    timeout_seconds: 0,
                },
                "timeout",
            ),
        ];
        for (err, want) in cases {
            assert_eq!(
                InferenceProviderPool::classify_error_kind(err),
                *want,
                "wrong kind for {err:?}"
            );
        }
    }

    #[test]
    fn provider_error_fields_are_bounded() {
        let text = "x".repeat(37);
        let http = CompletionError::HttpError {
            status_code: 400,
            message: text.clone(),
            is_external: false,
        };
        assert_eq!(
            InferenceProviderPool::completion_error_status(&http),
            Some(400)
        );
        assert_eq!(
            InferenceProviderPool::completion_error_message_len(&http),
            37
        );

        let media = CompletionError::ClientMediaError(text);
        assert_eq!(InferenceProviderPool::completion_error_status(&media), None);
        assert_eq!(
            InferenceProviderPool::completion_error_message_len(&media),
            37
        );

        let timeout = CompletionError::Timeout {
            operation: String::new(),
            timeout_seconds: 1,
        };
        assert_eq!(
            InferenceProviderPool::completion_error_message_len(&timeout),
            0
        );

        for (status, want) in [
            (Some(401), "unauthorized"),
            (Some(403), "unauthorized"),
            (Some(429), "rate_limited"),
            (Some(503), "unavailable"),
            (Some(500), "server_error"),
            (Some(422), "client_error"),
            (Some(200), "http_other"),
            (None, "request_failed"),
        ] {
            assert_eq!(
                InferenceProviderPool::provider_error_category(status),
                want,
                "wrong category for {status:?}"
            );
        }
    }

    #[test]
    fn test_classify_retry_decision() {
        // The "Failed to create verified client … Attestation request timed out"
        // string is what we suspect is leaking through as non-retryable on prod;
        // pin its label here so a later refactor can't silently change it.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
                "Failed to create verified client after 3 attempts: Attestation request timed out"
                    .to_string()
            )),
            "non_retryable_no_keyword_match",
        );
        // "operation timed out" without "connect" → inference timeout, non-retryable.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
                "vLLM: operation timed out after 90s".to_string()
            )),
            "non_retryable_inference_timeout",
        );
        // Same string with "connect" present → retryable.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
                "error sending request: operation timed out (connect)".to_string()
            )),
            "retryable_connection_keyword",
        );
        // Plain connection-keyword match.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
                "connection reset by peer".to_string()
            )),
            "retryable_connection_keyword",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
                "error decoding response body".to_string()
            )),
            "retryable_connection_keyword",
        );
        // HTTP statuses.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 503,
                message: String::new(),
                is_external: false,
            }),
            "retryable_http_5xx",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 429,
                message: String::new(),
                is_external: false,
            }),
            "retryable_http_429",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 408,
                message: String::new(),
                is_external: false,
            }),
            "non_retryable_http_408",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 404,
                message: String::new(),
                is_external: false,
            }),
            "non_retryable_http",
        );
        // Explicit timeout variant.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::Timeout {
                operation: "chat".to_string(),
                timeout_seconds: 90,
            }),
            "non_retryable_explicit_timeout",
        );
        // Other variants are explicitly non-retryable (no catch-all so a new
        // CompletionError variant fails to compile until classified here).
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::NoPubKeyProvider(
                String::new()
            )),
            "non_retryable_no_pubkey_provider",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::InvalidResponse(
                String::new()
            )),
            "non_retryable_invalid_response",
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(
                &CompletionError::Unknown(String::new())
            ),
            "non_retryable_unknown",
        );

        // Upstream 5xx caused by a broken client media URL — must NOT retry
        // (would otherwise amplify load 4x on every broken URL the client sends).
        // Test fixtures use dummy URLs; the matcher only depends on the marker
        // substrings (`loading IMAGE/VIDEO data`, `cannot identify image file`,
        // `Failed to open input buffer`, aiohttp wrapper shape).

        // SGLang gemma4 image-load failure shape:
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: Error while loading data ImageData(url='https://example.test/img.jpg'): 403 Client Error: Forbidden for url: ...".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // vLLM Qwen3.5-122B torchcodec video-load failure shape:
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading VIDEO data at index 0: Error while loading data https://example.test/vid: SingleStreamDecoder, Failed to open input buffer: Invalid data found when processing input".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // PIL UnidentifiedImageError (client sent base64 mp4 as image_url):
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: Error while loading data ...: cannot identify image file <_io.BytesIO object at 0x7f151d152b10>".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // aiohttp wrapper format: 500 wrapping a 4xx (client fetch failed):
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "HTTP error 500: 404, message='Not Found', url='https://example.test/img'"
                    .to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // aiohttp wrapper format: 500 wrapping a 5xx (transient backend) — MUST
        // remain retryable. The new check requires the wrapped status to be a
        // 4xx; this guards against the regression PierreLeGuen flagged.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "HTTP error 500: 503, message='Service Unavailable', url='https://example.test/backend'".to_string(),
                is_external: false,
            }),
            "retryable_http_5xx",
        );
        // 5xx WITHOUT the media-fetch markers — still retryable (real backend hiccup).
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "engine: KV cache full, retract".to_string(),
                is_external: false,
            }),
            "retryable_http_5xx",
        );
        // Generic 5xx message that happens to contain a url=... but no
        // wrapper-shape and no media markers — still retryable.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message:
                    "internal: failed to dial postgres url='postgres://...' message='conn refused'"
                        .to_string(),
                is_external: false,
            }),
            "retryable_http_5xx",
        );

        // cloud-api#606: Wikimedia (and other hosts with a User-Agent policy)
        // return 400 to the inference engine's default UA. The engine collapses
        // that client-fetch 400 into a 500. This is a permanent client-input
        // fault — the same URL re-fetched with the same UA fails identically —
        // so it must be non-retryable and surface as a 4xx, not a 502.
        // aiohttp-wrapper shape wrapping a 400:
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "HTTP error 500: 400, message='Bad Request', url='https://upload.wikimedia.org/wikipedia/commons/x.jpg'".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // SGLang "loading IMAGE data ... 400 Client Error: Bad Request" shape:
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: 400 Client Error: Bad Request for url: https://upload.wikimedia.org/wikipedia/commons/x.jpg".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
        // vLLM MediaConnector fetch-side phrasings (no aiohttp wrapper, no
        // "loading IMAGE data" prefix) — the broadened markers must catch them,
        // but ONLY when they carry an explicit upstream 4xx (PR #721 review). A
        // bare "Failed to fetch image from <url>" with no status is covered by
        // the negative cases below (stays retryable).
        for msg in [
            "Error fetching image: ClientResponseError, status=400, message='Bad Request'",
            "Failed to load image from url: 403 Client Error: Forbidden for url: https://host/x.png",
            "Internal Server Error: Failed to fetch image: 404 Client Error: Not Found for url: https://upload.wikimedia.org/x.jpg",
            // aiohttp `ClientResponseError.__str__` from raise_for_status():
            // `NNN, message='...', url='...'` (no `status=`, no `Client Error:`).
            // PR #721 review 3 (PierreLeGuen) — the Wikimedia default-UA 400 takes
            // this exact shape and must be non-retryable, not a 502.
            "Failed to fetch image: 400, message='Bad Request', url='https://upload.wikimedia.org/wikipedia/commons/x.jpg'",
            "ClientResponseError: 403, message='Forbidden', url='https://host/x.png'",
        ] {
            assert_eq!(
                InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                    status_code: 500,
                    message: msg.to_string(),
                    is_external: false,
                }),
                "non_retryable_client_media_error",
                "expected non-retryable client-media error for: {msg}",
            );
        }

        // PR #721 review (PierreLeGuen): fetch-side markers wrapping a 5xx — or
        // carrying NO determinable status — describe a transient remote-host
        // failure, NOT a permanent client-input fault. They MUST stay retryable
        // so we don't mask a backend hiccup as a 400 client-media error.
        for msg in [
            // aiohttp ClientResponseError carrying a 5xx → retry.
            "Error fetching image: ClientResponseError, status=503, message='Service Unavailable'",
            "Failed to fetch image: ClientResponseError, status=500, message='Internal Server Error'",
            // requests/urllib phrasing carrying a 5xx → retry.
            "Failed to load image from url: 502 Client Error: Bad Gateway for url: https://host/x.png",
            // Fetch marker with no determinable status → retry (can't prove 4xx).
            "Error fetching image: ClientResponseError, message='connection closed'",
            "Failed to fetch image from https://upload.wikimedia.org/x.jpg",
            // aiohttp raise_for_status() str form carrying a 5xx → retry (the
            // `NNN, message=` parser must keep these retryable). PR #721 review 3.
            "Failed to fetch image: 503, message='Service Unavailable', url='https://host/x.jpg'",
            "ClientResponseError: 502, message='Bad Gateway', url='https://host/x.png'",
            // aiohttp wrapper around a 5xx → retry (regression guard, kept here too).
            "Error fetching image: HTTP error 500: 503, message='Service Unavailable', url='https://host/x.jpg'",
            // SGLang "loading IMAGE/VIDEO data" prefix wrapping a transient 5xx →
            // retry. This is the case the 2nd #721 review (PierreLeGuen) flagged:
            // these markers were previously treated as decode-only and would
            // short-circuit a 503 into a client 400.
            "Internal server error: An exception occurred while loading IMAGE data at index 0: 503 Client Error: Service Unavailable for url: https://upload.wikimedia.org/x.jpg",
            "Internal server error: An exception occurred while loading VIDEO data at index 0: 502 Client Error: Bad Gateway for url: https://host/v.mp4",
        ] {
            assert_eq!(
                InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                    status_code: 500,
                    message: msg.to_string(),
                    is_external: false,
                }),
                "retryable_http_5xx",
                "fetch-side error without a 4xx must stay retryable: {msg}",
            );
        }
        // Positive control alongside the negatives: same ClientResponseError
        // phrasing but with an explicit 4xx → non-retryable client-media.
        for msg in [
            "Error fetching image: ClientResponseError, status=403, message='Forbidden'",
            "Error fetching video: ClientResponseError, status=404, message='Not Found'",
        ] {
            assert_eq!(
                InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                    status_code: 500,
                    message: msg.to_string(),
                    is_external: false,
                }),
                "non_retryable_client_media_error",
                "fetch-side error with an explicit 4xx must be client-media: {msg}",
            );
        }

        // Classification is now driven by the embedded upstream status, not by
        // the URL surviving redaction. sanitize_error_message only redacts the
        // URL/IP, so the `404` status survives and the sanitized aiohttp wrapper
        // STILL classifies as a non-retryable client-media error. This is more
        // robust than the prior URL-anchored regex: the verdict no longer depends
        // on classifying before sanitization. (The production flow still
        // classifies on the raw body — see test_client_media_error_verdict_survives_sanitize.)
        let raw_wrapped_4xx =
            "HTTP error 500: 404, message='Not Found', url='https://example.test/img'".to_string();
        let sanitized = InferenceProviderPool::sanitize_error_message(&raw_wrapped_4xx);
        assert!(
            sanitized.contains("[URL_REDACTED]"),
            "sanitize_error_message should redact URLs (got: {sanitized})"
        );
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: sanitized,
                is_external: false,
            }),
            "non_retryable_client_media_error",
            "embedded 404 survives sanitization, so the wrapper still classifies \
             as a non-retryable client-media error (status-driven, not URL-driven)",
        );
    }

    #[test]
    fn test_client_media_error_verdict_survives_sanitize() {
        // The media short-circuit classifies on the RAW body, then carries the
        // verdict as a typed ClientMediaError so the status mapping doesn't have
        // to re-derive it from the sanitized message. The embedded 404 here is a
        // genuine 4xx client-media fault, so it classifies non-retryable on the
        // raw body and is carried as a typed variant regardless of redaction.
        let raw = CompletionError::HttpError {
            status_code: 500,
            message: "HTTP error 500: 404, message='Not Found', url='https://example.test/img.jpg'"
                .to_string(),
            is_external: false,
        };
        // Detected as a client-media error on the raw body.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&raw),
            "non_retryable_client_media_error",
        );
        // What the short-circuit returns: ClientMediaError(raw), sanitized.
        let carried = InferenceProviderPool::sanitize_completion_error(
            CompletionError::ClientMediaError(raw.to_string()),
            "test-model",
        );
        match carried {
            // Verdict preserved → map_provider_error maps it to 400 directly.
            CompletionError::ClientMediaError(msg) => {
                assert!(
                    msg.contains("[URL_REDACTED]"),
                    "URL must be redacted: {msg}"
                );
                assert!(!msg.contains("https://"), "raw URL must not survive: {msg}");
            }
            other => panic!("expected ClientMediaError to survive sanitize, got {other:?}"),
        }
        // And it still classifies non-retryable as a typed variant.
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::ClientMediaError(
                "x".to_string()
            )),
            "non_retryable_client_media_error",
        );
    }

    #[test]
    fn ephemeral_dispatch_error_sanitization_preserves_recovery_codes() {
        let error = CompletionError::HttpError {
            status_code: 422,
            message: "Provider rejected https://example.test/resource".to_string(),
            is_external: false,
        };

        let sanitized = InferenceProviderPool::sanitize_completion_error(error, "test-model");

        assert!(matches!(
            sanitized,
            CompletionError::HttpError {
                status_code: 422,
                message,
                is_external: false,
            } if message.contains("[URL_REDACTED]") && !message.contains("example.test")
        ));

        for status_code in [429, 503] {
            let code =
                inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE;
            let error = CompletionError::HttpError {
                status_code,
                message: code.into(),
                is_external: false,
            };
            let sanitized = InferenceProviderPool::sanitize_completion_error(error, "test-model");
            assert!(
                matches!(sanitized, CompletionError::HttpError {status_code: actual, message, ..}
                if actual == status_code && message == code)
            );
        }

        let stale_code = inference_providers::attested::nearai::ephemeral::STALE_MODEL_KEY;
        let stale = CompletionError::HttpError {
            status_code: 409,
            message: stale_code.to_string(),
            is_external: false,
        };

        let sanitized = InferenceProviderPool::sanitize_completion_error(stale, "test-model");

        assert!(matches!(
            sanitized,
            CompletionError::HttpError {
                status_code: 409,
                message,
                is_external: false,
            } if message == stale_code
        ));
    }

    #[test]
    fn test_sanitize_error_message() {
        // Test URL sanitization
        let error = "Failed to perform completion: error sending request for url (http://192.168.0.1:8000/v1/chat/completions)";
        let sanitized = InferenceProviderPool::sanitize_error_message(error);
        assert!(!sanitized.contains("http://"));
        assert!(!sanitized.contains("192.168.0.1"));
        assert!(sanitized.contains("[URL_REDACTED]"));
        assert!(sanitized.contains("provider connection failed"));

        // Test IP with port sanitization
        let error = "Connection failed to 192.168.1.100:8080";
        let sanitized = InferenceProviderPool::sanitize_error_message(error);
        assert!(!sanitized.contains("192.168.1.100"));
        assert!(!sanitized.contains("8080"));
        assert!(sanitized.contains("[IP_REDACTED]"));

        // Test standalone IP sanitization
        let error = "Server at 10.0.0.1 is unreachable";
        let sanitized = InferenceProviderPool::sanitize_error_message(error);
        assert!(!sanitized.contains("10.0.0.1"));
        assert!(sanitized.contains("[IP_REDACTED]"));

        // Test HTTPS URLs
        let error = "Failed to connect to https://api.example.com/v1/endpoint";
        let sanitized = InferenceProviderPool::sanitize_error_message(error);
        assert!(!sanitized.contains("https://api.example.com"));
        assert!(sanitized.contains("[URL_REDACTED]"));

        // Test complex error message (like the one from the screenshot)
        let error = "Failed to perform completion: All 2 provider(s) failed for model 'Qwen/Qwen3-30B-A3B-Instruct-2507' during chat_completion: Provider 1: Failed to perform completion: error sending request for url (http://192.168.0.1:8000/v1/chat/completions): Provider 2: Failed to perform completion: HTTP 401 Unauthorized";
        let sanitized = InferenceProviderPool::sanitize_error_message(error);
        assert!(!sanitized.contains("http://"));
        assert!(!sanitized.contains("192.168.0.1"));
        assert!(!sanitized.contains("8000"));
        assert!(!sanitized.contains("/v1/chat/completions"));
        assert!(sanitized.contains("[URL_REDACTED]"));
        assert!(sanitized.contains("provider connection failed"));

        // Model name should still be present
        assert!(sanitized.contains("Qwen/Qwen3-30B-A3B-Instruct-2507"));

        // HTTP status should still be present (not sensitive)
        assert!(sanitized.contains("401 Unauthorized"));

        // Test that "not found" keywords are preserved for error detection
        // This is important because route handlers check for "not found" to return 404 errors
        let error_not_found =
            "Model 'Qwen/Qwen3-Reranker-0.6B' not found at http://192.168.0.1:8000";
        let sanitized_not_found = InferenceProviderPool::sanitize_error_message(error_not_found);
        assert!(
            sanitized_not_found.contains("not found"),
            "Keywords 'not found' must be preserved for error detection"
        );
        assert!(!sanitized_not_found.contains("http://"));
        assert!(!sanitized_not_found.contains("192.168.0.1"));

        let error_does_not_exist =
            "Model 'gpt-4' does not exist on the server https://api.example.com";
        let sanitized_exists = InferenceProviderPool::sanitize_error_message(error_does_not_exist);
        assert!(
            sanitized_exists.contains("does not exist"),
            "Keywords 'does not exist' must be preserved for error detection"
        );
        assert!(!sanitized_exists.contains("https://api.example.com"));
    }

    #[tokio::test]
    async fn text_admission_failure_does_not_retry_or_change_provider_health() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.register_provider(
            "admission-test".into(),
            Arc::new(inference_providers::mock::MockProvider::new()),
        )
        .await;
        let calls = std::sync::atomic::AtomicUsize::new(0);
        for operation in ["chat_completion", "chat_completion_stream"] {
            let result = pool
                .retry_with_fallback("admission-test", operation, None, |_| async {
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                })
                .await;
            assert!(matches!(
                result,
                Err(CompletionError::Admission {
                    status_code: 503,
                    ..
                })
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert!(pool.provider_failure_counts.read().unwrap().is_empty());
        }
        // Non-text requests have no monetary scope and still reach their provider once.
        for status_code in [403, 429, 503] {
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let result = crate::test_utils::with_test_budget(pool.retry_with_fallback(
                "admission-test",
                "chat_completion",
                None,
                |_| async {
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Err::<(), _>(CompletionError::Admission {
                        status_code,
                        message: "local admission".into(),
                    })
                },
            ))
            .await;
            assert!(
                matches!(result, Err(CompletionError::Admission { status_code: actual, .. }) if actual == status_code)
            );
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(pool.provider_failure_counts.read().unwrap().is_empty());
        }
        pool.retry_with_fallback("admission-test", "embeddings", None, |_| async {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_streaming_chat_id_mapping_available_immediately() {
        use futures_util::StreamExt;
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        let mock_provider = Arc::new(MockProvider::new());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        pool.register_provider(model_id.clone(), mock_provider)
            .await;

        let params = inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: 0,
            model: model_id,
            messages: vec![inference_providers::ChatMessage {
                reasoning_content: None,
                role: inference_providers::MessageRole::User,
                content: Some(serde_json::Value::String("Hello".to_string())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: Some(true),
            tools: None,
            max_completion_tokens: None,
            n: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: None,
            seed: None,
            tool_choice: None,
            parallel_tool_calls: None,
            metadata: None,
            store: None,
            stream_options: None,
            service_tier: None,
            modalities: None,
            original_request: None,
            upstream_cache_salt: None,
            raw_body: None,
            extra: std::collections::HashMap::new(),
        };

        let mut stream = with_test_budget(pool.chat_completion_stream(
            params,
            "test-request-hash".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("Should create stream");

        let first_event = stream.next().await.unwrap().unwrap();
        let chat_id = match first_event.chunk {
            Some(inference_providers::StreamChunk::Chat(chunk)) => chunk.id,
            _ => panic!("Expected chat chunk"),
        };

        // Mapping must be available immediately (no race with spawn)
        assert!(pool.get_provider_by_chat_id(&chat_id).await.is_some());

        while stream.next().await.is_some() {}
        assert!(pool.get_provider_by_chat_id(&chat_id).await.is_some());
    }

    #[tokio::test]
    async fn test_first_stream_error_is_returned_before_stream() {
        use inference_providers::mock::MockProvider;

        // Given
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let mock_provider = Arc::new(MockProvider::new());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        mock_provider
            .set_stream_error_override(Some(CompletionError::HttpError {
                status_code: 400,
                message: "Grammar error: unsupported schema keyword".to_string(),
                is_external: true,
            }))
            .await;
        pool.register_provider(model_id.clone(), mock_provider.clone())
            .await;
        let params = inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: 0,
            model: model_id,
            messages: vec![inference_providers::ChatMessage {
                reasoning_content: None,
                role: inference_providers::MessageRole::User,
                content: Some(serde_json::Value::String("Hello".to_string())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: Some(true),
            tools: None,
            max_completion_tokens: None,
            n: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: None,
            seed: None,
            tool_choice: None,
            parallel_tool_calls: None,
            metadata: None,
            store: None,
            stream_options: None,
            service_tier: None,
            modalities: None,
            original_request: None,
            upstream_cache_salt: None,
            raw_body: None,
            extra: std::collections::HashMap::new(),
        };

        // When
        let result = with_test_budget(pool.chat_completion_stream(
            params,
            "test-request-hash".to_string(),
            ChatRoutingHints::default(),
        ))
        .await;

        // Then
        match result {
            Err(CompletionError::HttpError {
                status_code,
                message,
                is_external,
            }) => {
                assert_eq!(status_code, 400);
                assert_eq!(message, "Grammar error: unsupported schema keyword");
                assert!(is_external);
            }
            Err(other) => panic!("Expected HttpError, got {other:?}"),
            Ok(_) => panic!("Expected the pool to return the first stream error"),
        }
        assert_eq!(mock_provider.unpinned_chat_ids(), vec![String::new()]);
    }

    // ==================== Provider Tests ====================

    #[tokio::test]
    async fn test_load_external_provider_openai() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test-key".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await;

        assert!(result.is_ok());
        assert!(pool.has_provider("gpt-4").await);
    }

    #[tokio::test]
    async fn test_load_external_provider_anthropic() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: None,
                anthropic_api_key: Some("sk-ant-test".to_string()),
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool.load_external_providers(vec![
            ("claude-3-opus".to_string(), serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"})),
        ]).await;

        assert!(result.is_ok());
        assert!(pool.has_provider("claude-3-opus").await);
    }

    #[tokio::test]
    async fn test_load_external_provider_missing_api_key() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        let result = pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await;

        assert!(result.is_err());
        assert!(result.unwrap_err().contains("failed to load"));
    }

    #[tokio::test]
    async fn test_server_api_key_is_not_sent_to_another_host() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test-key".to_string()),
                typesafe_api_key: Some("ts-test-key".to_string()),
                ..Default::default()
            },
        );

        for (model, config) in [
            (
                "aggregator-model",
                serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://openrouter.ai/api/v1"}),
            ),
            (
                "aggregator-decisions",
                serde_json::json!({"backend": "typesafe",
                "base_url": "https://openrouter.ai/api/v1"}),
            ),
        ] {
            let result = pool
                .load_external_providers(vec![(model.to_string(), config)])
                .await;
            assert!(result.is_err(), "{model}");
            assert!(!pool.has_provider(model).await, "{model}");
        }

        pool.load_external_providers(vec![(
            "aggregator-model".to_string(),
            serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://openrouter.ai/api/v1", "api_key": "sk-per-model"}),
        )])
        .await
        .unwrap();
        assert!(pool.has_provider("aggregator-model").await);
    }

    #[tokio::test]
    async fn test_placeholder_api_key_fails_closed() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test-key".to_string()),
                ..Default::default()
            },
        );
        let config = |api_key: &str| {
            serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://api.openai.com/v1", "api_key": api_key})
        };
        pool.load_external_providers(vec![("placeholder-key".to_string(), config("sk-real"))])
            .await
            .unwrap();
        assert!(pool.has_provider("placeholder-key").await);

        // Neither sent upstream nor replaced by the server key.
        let result = pool
            .load_external_providers(vec![("placeholder-key".to_string(), config("***"))])
            .await;
        assert!(result.is_err());
        assert!(!pool.has_provider("placeholder-key").await);
    }

    #[tokio::test]
    async fn test_load_external_provider_invalid_config() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool.load_external_providers(vec![
            ("test-model".to_string(), serde_json::json!({"backend": "unknown_backend", "base_url": "https://example.com"})),
        ]).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_invalid_external_config_removes_existing_provider() {
        for config in [
            serde_json::json!({"backend": "anthropic", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"provider": {"zdr": true}}}),
            serde_json::json!({"backend": "gemini", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"provider": {"zdr": true}}}),
            serde_json::json!({"backend": "openai_compatible", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"model": "override"}}),
            serde_json::json!({"backend": "openai_compatible", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforce_request_body": {"provider": {"zdr": true}}}),
            serde_json::json!({"base_url": "https://example.com", "api_key": "synthetic-test-key",
                "enforced_body": {"provider": {"zdr": true}}}),
        ] {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            pool.load_external_providers(vec![(
                "policy-test".into(),
                serde_json::json!({
                    "backend": "openai_compatible", "base_url": "https://example.com",
                    "api_key": "synthetic-test-key"
                }),
            )])
            .await
            .unwrap();
            assert!(pool.has_provider("policy-test").await);
            assert!(pool
                .load_external_providers(vec![("policy-test".into(), config)])
                .await
                .is_err());
            assert!(!pool.has_provider("policy-test").await);
        }
    }

    #[tokio::test]
    async fn test_has_provider_for_registered_model() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        let mock_provider = Arc::new(MockProvider::new());
        pool.register_provider("vllm-model".to_string(), mock_provider)
            .await;

        assert!(pool.has_provider("vllm-model").await);
        assert!(!pool.has_provider("unknown-model").await);
    }

    #[tokio::test]
    async fn test_load_external_providers_batch() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: Some("sk-ant-test".to_string()),
                gemini_api_key: Some("AIza-test".to_string()),
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
            ("claude-3".to_string(), serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"})),
            ("gemini-pro".to_string(), serde_json::json!({"backend": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta"})),
        ]).await;

        assert!(result.is_ok());
        assert!(pool.has_provider("gpt-4").await);
        assert!(pool.has_provider("claude-3").await);
        assert!(pool.has_provider("gemini-pro").await);
    }

    #[tokio::test]
    async fn test_load_external_providers_partial_failure() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
            ("claude-3".to_string(), serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"})),
        ]).await;

        assert!(result.is_ok());
        assert!(pool.has_provider("gpt-4").await);
        assert!(!pool.has_provider("claude-3").await);
    }

    #[tokio::test]
    async fn test_shutdown_clears_providers() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

        assert!(pool.has_provider("gpt-4").await);
        pool.shutdown().await;
        assert!(!pool.has_provider("gpt-4").await);
    }

    #[tokio::test]
    async fn test_unregister_provider() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

        assert!(pool.has_provider("gpt-4").await);
        assert!(pool.unregister_provider("gpt-4").await);
        assert!(!pool.has_provider("gpt-4").await);
        assert!(!pool.unregister_provider("gpt-4").await);
    }

    #[tokio::test]
    async fn test_unregister_nonexistent_provider() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        assert!(!pool.unregister_provider("nonexistent-model").await);
    }

    #[tokio::test]
    async fn pinned_provider_survives_refresh() {
        use inference_providers::mock::MockProvider;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        // A DB-discovered provider + a config-pinned (e.g. Chutes) provider.
        pool.register_provider("db-model".to_string(), Arc::new(MockProvider::new()))
            .await;
        pool.register_pinned_secondary_provider(
            "chutes-model".to_string(),
            Arc::new(MockProvider::new()),
            None,
        )
        .await;

        // A refresh tick's `valid_model_names` comes only from the DB sources, so
        // it knows "db-model" but not the config-pinned "chutes-model".
        let mut valid = std::collections::HashSet::new();
        valid.insert("db-model".to_string());
        pool.remove_stale_providers(&valid).await;

        assert!(
            pool.has_provider("chutes-model").await,
            "pinned provider must survive a refresh that doesn't list it"
        );
        assert!(pool.has_provider("db-model").await);

        // Sanity: a non-pinned model absent from the valid set IS removed.
        pool.register_provider("ephemeral".to_string(), Arc::new(MockProvider::new()))
            .await;
        pool.remove_stale_providers(&valid).await;
        assert!(
            !pool.has_provider("ephemeral").await,
            "non-pinned stale model must be removed"
        );
        assert!(pool.has_provider("chutes-model").await);
    }

    #[tokio::test]
    async fn pinned_provider_not_overwritten_by_discovery() {
        use inference_providers::mock::MockProvider;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        let pinned: Arc<InferenceProviderTrait> = Arc::new(MockProvider::new());
        pool.register_pinned_secondary_provider("chutes-model".to_string(), pinned.clone(), None)
            .await;

        // A DB-discovered external model with the SAME id must NOT replace the
        // attested, per-request-verified pinned provider.
        let _ = pool
            .load_external_providers(vec![(
                "chutes-model".to_string(),
                serde_json::json!({
                    "backend": "openai_compatible",
                    "base_url": "https://example.com/v1",
                    "api_key": "sk-x"
                }),
            )])
            .await;

        let got = pool
            .get_providers_for_model("chutes-model")
            .await
            .expect("model still registered");
        assert_eq!(got.len(), 1);
        assert!(
            Arc::ptr_eq(&got[0], &pinned),
            "DB discovery must not overwrite a pinned (attested) provider"
        );
    }

    #[tokio::test]
    async fn is_pinned_reports_pinned_models_and_guards_admin_unregister() {
        use inference_providers::mock::MockProvider;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        pool.register_pinned_secondary_provider(
            "chutes-model".to_string(),
            Arc::new(MockProvider::new()),
            None,
        )
        .await;
        pool.register_provider("db-model".to_string(), Arc::new(MockProvider::new()))
            .await;

        assert!(pool.is_pinned("chutes-model"));
        assert!(!pool.is_pinned("db-model"));
        assert!(!pool.is_pinned("absent-model"));

        // Regression for the admin PATCH unregister guard (admin.rs): a PATCH
        // carrying `provider_type` (e.g. "chutes") would otherwise unregister the
        // provider, and the inference-url/external re-registration below would NOT
        // restore a pinned one — leaving an active catalog row with no provider.
        // The guard skips pinned models, so the pinned provider must survive.
        for model in ["chutes-model", "db-model"] {
            let provider_type_present = true; // PATCH includes provider_type
            if !pool.is_pinned(model) && provider_type_present {
                pool.unregister_provider(model).await;
            }
        }
        assert!(
            pool.has_provider("chutes-model").await,
            "pinned provider must survive an admin PATCH carrying provider_type"
        );
        assert!(
            !pool.has_provider("db-model").await,
            "a non-pinned provider is still unregistered on a provider_type change"
        );
    }

    /// A NEAR-served (verifiable) model orders its own attested fleet first, an
    /// attested third party (Chutes) as fallback, and NEVER includes a
    /// non-attested (plaintext) provider — even when one is registered under the
    /// same canonical id (e.g. a stray OpenRouter/external row).
    #[tokio::test]
    async fn verifiable_model_prefers_near_then_chutes_and_never_plaintext() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "zai-org/GLM-5.1-FP8".to_string();

        // Insert in deliberately-wrong order to prove tier sorting + the filter.
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::NonAttested)),
            None,
        )
        .await;
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
            None,
        )
        .await;
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
            None,
        )
        .await;

        let providers = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("model has providers");
        let tiers: Vec<ProviderTier> = providers.iter().map(|p| p.tier()).collect();
        assert_eq!(
            tiers,
            vec![ProviderTier::Near, ProviderTier::Attested3p],
            "verifiable model: NEAR primary, Chutes fallback, NON-attested dropped entirely"
        );
    }

    #[tokio::test]
    async fn disabled_source_is_excluded_from_chat_and_attestation() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{DisabledSources, ProviderFilter, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "m-ks".to_string();
        let near: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let chutes: Arc<InferenceProviderTrait> = Arc::new(
            MockProvider::new()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        pool.register_pinned_secondary_provider(model.clone(), near.clone(), None)
            .await;
        pool.register_pinned_secondary_provider(model.clone(), chutes.clone(), None)
            .await;

        let before = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(before.iter().any(|p| Arc::ptr_eq(p, &chutes)));
        // Baseline: the Chutes attestation report succeeds before disabling.
        pool.get_attestation_report(
            model.clone(),
            None,
            None,
            None,
            false,
            Some(ProviderFilter::Source(ProviderSource::Chutes)),
            true,
        )
        .await
        .expect("attestation succeeds before the source is disabled");

        let mut d = DisabledSources::default();
        d.insert(ProviderSource::Chutes);
        pool.attested_3p_disabled().store(Arc::new(d));

        let order = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(!order.is_empty());
        assert!(order.iter().all(|p| !Arc::ptr_eq(p, &chutes)));
        let err = pool
            .get_attestation_report(
                model.clone(),
                None,
                None,
                None,
                false,
                Some(ProviderFilter::Source(ProviderSource::Chutes)),
                true,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, AttestationError::ProviderNotFound(_)));
    }

    #[tokio::test]
    async fn disabled_sole_3p_source_returns_empty_not_unknown_model() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{DisabledSources, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "m-ks-sole".to_string();
        let chutes: Arc<InferenceProviderTrait> = Arc::new(
            MockProvider::new()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        pool.register_pinned_secondary_provider(model.clone(), chutes, None)
            .await;
        let mut d = DisabledSources::default();
        d.insert(ProviderSource::Chutes);
        pool.attested_3p_disabled().store(Arc::new(d));

        let r = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await;
        assert_eq!(
            r.map(|v| v.len()),
            Some(0),
            "known model, no eligible provider"
        );
    }

    /// Registers `specs` as Attested3p mocks of the given source and declared
    /// ctx, in order, and returns the pool plus the providers.
    async fn attested_3p_pool(
        model: &str,
        specs: &[(inference_providers::ProviderSource, Option<u32>)],
    ) -> (InferenceProviderPool, Vec<Arc<InferenceProviderTrait>>) {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let providers: Vec<Arc<InferenceProviderTrait>> = specs
            .iter()
            .map(|(src, _)| {
                Arc::new(
                    MockProvider::new()
                        .with_tier(ProviderTier::Attested3p)
                        .with_provider_source(*src),
                ) as Arc<InferenceProviderTrait>
            })
            .collect();
        for (p, (_, ctx)) in providers.iter().zip(specs) {
            pool.register_pinned_secondary_provider(model.to_string(), p.clone(), None)
                .await;
            if let Some(ctx) = ctx {
                pool.set_declared_ctx(p, *ctx);
            }
        }
        (pool, providers)
    }

    #[tokio::test]
    async fn equal_capacity_chutes_always_precedes_tinfoil() {
        use inference_providers::ProviderSource::{Chutes, Tinfoil};
        // Tinfoil registered first so a mixed rotation would surface it first.
        let (pool, p) = attested_3p_pool(
            "m-src-a",
            &[(Tinfoil, Some(200_000)), (Chutes, Some(200_000))],
        )
        .await;
        for _ in 0..8 {
            let order = pool
                .get_providers_with_fallback("m-src-a", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[0], &p[1]), "Chutes must lead");
            assert!(Arc::ptr_eq(&order[1], &p[0]));
        }
    }

    #[tokio::test]
    async fn tinfoil_with_smaller_sufficient_ctx_still_precedes_chutes() {
        use inference_providers::ProviderSource::{Chutes, Tinfoil};
        let (pool, p) = attested_3p_pool(
            "m-src-b",
            &[(Chutes, Some(1_000_000)), (Tinfoil, Some(128_000))],
        )
        .await;
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-src-b", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[0], &p[1]), "best-fit Tinfoil leads");
        }
    }

    #[tokio::test]
    async fn same_source_attested_replicas_still_rotate() {
        use inference_providers::ProviderSource::{Chutes, Tinfoil};
        let (pool, p) = attested_3p_pool(
            "m-src-c",
            &[
                (Chutes, Some(200_000)),
                (Chutes, Some(200_000)),
                (Tinfoil, Some(200_000)),
            ],
        )
        .await;
        let mut leaders = std::collections::HashSet::new();
        for _ in 0..6 {
            let order = pool
                .get_providers_with_fallback("m-src-c", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[2], &p[2]), "Tinfoil stays last");
            leaders.insert(Arc::as_ptr(&order[0]) as *const () as usize);
        }
        assert_eq!(leaders.len(), 2, "both Chutes replicas must lead in turn");
    }

    #[tokio::test]
    async fn disabled_tinfoil_is_excluded_but_chutes_stays() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{DisabledSources, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "m-ks-tin".to_string();
        let mk = |src| -> Arc<InferenceProviderTrait> {
            Arc::new(
                MockProvider::new()
                    .with_tier(ProviderTier::Attested3p)
                    .with_provider_source(src),
            )
        };
        let chutes = mk(ProviderSource::Chutes);
        let tinfoil = mk(ProviderSource::Tinfoil);
        pool.register_pinned_secondary_provider(model.clone(), chutes.clone(), None)
            .await;
        pool.register_pinned_secondary_provider(model.clone(), tinfoil.clone(), None)
            .await;
        let mut d = DisabledSources::default();
        d.insert(ProviderSource::Tinfoil);
        pool.attested_3p_disabled().store(Arc::new(d));

        let order = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(order.iter().any(|p| Arc::ptr_eq(p, &chutes)));
        assert!(order.iter().all(|p| !Arc::ptr_eq(p, &tinfoil)));
    }

    /// A Chutes-only model (NEAR does not serve it) has the single attested
    /// provider as primary.
    #[tokio::test]
    async fn chutes_only_model_serves_as_single_attested_primary() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "moonshotai/kimi-k2.6".to_string();
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
            None,
        )
        .await;

        let providers = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("model has providers");
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].tier(), ProviderTier::Attested3p);
    }

    /// A model with NO attested provider (a plain external model) is unaffected by
    /// the verifiable filter and is still served by its non-attested provider.
    #[tokio::test]
    async fn non_verifiable_model_is_served_by_its_non_attested_provider() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "openai/gpt-4o".to_string();
        pool.register_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::NonAttested)),
        )
        .await;

        let providers = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("model has providers");
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].tier(), ProviderTier::NonAttested);
    }

    /// `register_pinned_secondary_provider` PUSHES (coexists) rather than
    /// overwriting: a DB-discovered NEAR provider and the pinned Chutes fallback
    /// live under one canonical id, NEAR ordered first.
    #[tokio::test]
    async fn pinned_secondary_chutes_coexists_with_db_near_provider() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "zai-org/GLM-5.1-FP8".to_string();

        // NEAR registered via the DB-discovery path (overwrite semantics)...
        pool.register_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
        )
        .await;
        // ...then Chutes pinned as a secondary (push, not overwrite).
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
            None,
        )
        .await;

        assert!(pool.is_pinned(&model));
        let providers = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("model has providers");
        let tiers: Vec<ProviderTier> = providers.iter().map(|p| p.tier()).collect();
        assert_eq!(
            tiers,
            vec![ProviderTier::Near, ProviderTier::Attested3p],
            "DB NEAR provider and pinned Chutes secondary must coexist, NEAR first"
        );
    }

    /// Streaming-capability filter (review #2 / F1): for a streaming op, a Chutes
    /// fallback with streaming disabled is dropped when a streaming-capable NEAR
    /// sibling exists — so a NEAR failure doesn't fall through to Chutes' hard
    /// "streaming disabled" error. A non-streaming op is untouched; a model whose
    /// only provider can't stream keeps it so the clear error still surfaces.
    #[test]
    fn filter_streaming_capable_prefers_streaming_providers() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let near = Arc::new(MockProvider::new().with_tier(ProviderTier::Near))
            as Arc<InferenceProviderTrait>;
        let chutes_no_stream = Arc::new(
            MockProvider::new()
                .with_tier(ProviderTier::Attested3p)
                .with_streaming_support(false),
        ) as Arc<InferenceProviderTrait>;

        // Streaming op, NEAR can stream + Chutes can't → Chutes dropped.
        let out = InferenceProviderPool::filter_streaming_capable(
            vec![near.clone(), chutes_no_stream.clone()],
            "chat_completion_stream",
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].tier(), ProviderTier::Near);

        // Non-streaming op → no filtering, both kept.
        let out = InferenceProviderPool::filter_streaming_capable(
            vec![near.clone(), chutes_no_stream.clone()],
            "chat_completion",
        );
        assert_eq!(out.len(), 2);

        // Streaming op, the ONLY provider can't stream → kept (clear error surfaces).
        let out = InferenceProviderPool::filter_streaming_capable(
            vec![chutes_no_stream.clone()],
            "chat_completion_stream",
        );
        assert_eq!(out.len(), 1);
    }

    /// The shared merge is re-append-only and PARTIAL-BATCH SAFE (review round 2,
    /// Pierre's blocking): it re-attaches pinned providers for the DISCOVERED models
    /// and never emits/rebuilds a pinned id absent from this batch — so a partial
    /// inference_url batch can't reset unrelated NEAR+Chutes models to Chutes-only.
    #[test]
    fn merge_discovered_and_pinned_reappends_and_leaves_absent_pinned_untouched() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;
        use std::collections::HashMap;

        let near = Arc::new(MockProvider::new().with_tier(ProviderTier::Near))
            as Arc<InferenceProviderTrait>;
        let chutes = Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p))
            as Arc<InferenceProviderTrait>;

        let mut pinned: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
        pinned.insert("near+chutes".to_string(), vec![chutes.clone()]);
        pinned.insert("other-pinned".to_string(), vec![chutes.clone()]);

        // A PARTIAL batch: only "near+chutes" is discovered this call.
        let mut discovered: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
        discovered.insert("near+chutes".to_string(), vec![near.clone()]);

        let merged: HashMap<String, Vec<ProviderTier>> =
            InferenceProviderPool::merge_discovered_and_pinned(discovered, &pinned)
                .into_iter()
                .map(|(k, v)| (k, v.iter().map(|p| p.tier()).collect()))
                .collect();

        // Discovered model: NEAR refreshed + Chutes re-attached (never dropped).
        assert_eq!(
            merged.get("near+chutes"),
            Some(&vec![ProviderTier::Near, ProviderTier::Attested3p])
        );
        // A pinned model NOT in this batch must NOT be emitted (left untouched) —
        // the partial-batch safety the admin PATCH path depends on.
        assert!(!merged.contains_key("other-pinned"));
        assert_eq!(merged.len(), 1);
    }

    fn glm_two_tier_models() -> Vec<(String, String, Option<u32>)> {
        let covered = "z-ai/glm-5.3-flash";
        let long_context = serde_json::json!({"long_context": {
            "inference_url": "https://long.example",
            "max_context_tokens": 1_048_576,
            "base_max_context_tokens": 100_000,
        }});
        let mut models =
            expand_inference_endpoints("other/model", "https://other.example", None, None);
        models.extend(expand_inference_endpoints(
            covered,
            "https://base.example",
            Some(1_048_576),
            Some(&long_context),
        ));
        models
    }

    /// Placement installs on every entry of a two-tier model, each with its
    /// tier: `Long` when its declared capacity is above the model's base
    /// capacity.
    #[test]
    fn placement_targets_include_long_tier() {
        use placement::policy::Tier;
        let covered = "z-ai/glm-5.3-flash".to_string();
        let models = glm_two_tier_models();
        assert_eq!(models.len(), 3, "the GLM row expands into base + long");

        let targets = InferenceProviderPool::placement_targets(&models);
        assert_eq!(
            targets.get(&(covered.clone(), "https://base.example".to_string())),
            Some(&Tier::Base)
        );
        assert_eq!(
            targets.get(&(covered, "https://long.example".to_string())),
            Some(&Tier::Long)
        );
    }

    /// There is no model allow-list: every entry of every model is a
    /// placement target, so a new model needs no code change.
    #[test]
    fn placement_targets_cover_every_model() {
        use placement::policy::Tier;
        let models = glm_two_tier_models();
        let targets = InferenceProviderPool::placement_targets(&models);
        assert_eq!(targets.len(), models.len());
        for (model, url, _) in &models {
            assert!(
                targets.contains_key(&(model.clone(), url.clone())),
                "{model} {url}"
            );
        }
        assert_eq!(
            targets.get(&(
                "other/model".to_string(),
                "https://other.example".to_string()
            )),
            Some(&Tier::Base)
        );
    }

    #[test]
    fn single_tier_model_has_base_only() {
        use placement::policy::Tier;
        let covered = "z-ai/glm-5.3-flash";
        let models =
            expand_inference_endpoints(covered, "https://base.example", Some(100_000), None);
        let targets = InferenceProviderPool::placement_targets(&models);
        assert_eq!(
            targets,
            HashMap::from([(
                (covered.to_string(), "https://base.example".to_string()),
                Tier::Base
            )])
        );
    }

    /// With three declared capacities every tier above base is `Long`, and a
    /// request is heavy exactly when it does not fit base, so "heavy" and
    /// "Long" come from the one boundary and cannot disagree.
    #[test]
    fn three_capacities_tier_and_heavy_agree() {
        use placement::policy::Tier;
        let covered = "z-ai/glm-5.3-flash".to_string();
        let caps = [100_000u32, 262_144, 1_048_576];
        let models: Vec<(String, String, Option<u32>)> = caps
            .iter()
            .map(|cap| {
                (
                    covered.clone(),
                    format!("https://t{cap}.example"),
                    Some(*cap),
                )
            })
            .collect();
        let targets = InferenceProviderPool::placement_targets(&models);
        let tier = |cap: u32| targets[&(covered.clone(), format!("https://t{cap}.example"))];
        assert_eq!(
            [tier(100_000), tier(262_144), tier(1_048_576)],
            [Tier::Base, Tier::Long, Tier::Long]
        );

        let declared: Vec<Option<u32>> = caps.iter().copied().map(Some).collect();
        for (context_tokens, heavy) in [
            (90_000, false),
            (100_000, false),
            (150_000, true),
            (500_000, true),
        ] {
            assert_eq!(
                context_routing::is_heavy(context_tokens, declared.iter().copied()),
                heavy,
                "context {context_tokens}"
            );
        }
    }

    /// `heavy` (placement's class) never applies to a single-tier model.
    #[test]
    fn context_tier_long_uses_base_capacity() {
        let two = [Some(262_144), None, Some(1_048_576)];
        assert!(!context_routing::is_heavy(262_144, two));
        assert!(context_routing::is_heavy(262_145, two));
        assert!(!context_routing::is_heavy(2_000_000, [Some(262_144)]));
        assert!(!context_routing::is_heavy(2_000_000, [None, None]));
    }

    /// The `context_tier:long` metric tag keeps its original predicate (the
    /// requirement exceeds at least one declared capacity), so an oversized
    /// request on a single-capacity model is still tagged, though it is not
    /// heavy for placement.
    #[test]
    fn context_tier_tag_covers_single_capacity_oversized_request() {
        let single = [Some(262_144), Some(262_144)];
        assert!(context_routing::exceeds_declared_capacity(262_145, single));
        assert!(!context_routing::is_heavy(262_145, single));
        assert!(!context_routing::exceeds_declared_capacity(262_144, single));
        assert!(!context_routing::exceeds_declared_capacity(
            2_000_000,
            [None, None]
        ));
        let two = [Some(262_144), None, Some(1_048_576)];
        assert!(context_routing::exceeds_declared_capacity(262_145, two));
        assert!(!context_routing::exceeds_declared_capacity(262_144, two));
    }

    /// A catalog change that moves a reused URL across the tier boundary
    /// (here: the long block becomes valid, so the URL is now the long
    /// tier) recreates its provider with a placer for the new tier, instead
    /// of keeping the tier fixed at creation.
    /// A placement Valkey endpoint that never connects: TLS without a CA is
    /// a config error, so handle sets started with it stay inert.
    fn inert_endpoint() -> inference_providers::placement_io::ValkeyEndpoint {
        inference_providers::placement_io::ValkeyEndpoint {
            host: "203.0.113.7".to_string(),
            port: 6379,
            tls: true,
            ca_pem: None,
        }
    }

    #[tokio::test]
    async fn reused_provider_gets_new_tier_after_catalog_change() {
        use placement::policy::Tier;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.set_placement("router-password".to_string(), inert_endpoint());
        let covered = "z-ai/glm-5.3-flash".to_string();
        let base_url = "https://glm-base.invalid".to_string();
        let long_url = "https://glm-long.invalid".to_string();

        // The long URL's provider was created while it was a base-tier entry.
        let stale: Arc<InferenceProviderTrait> = Arc::new(nearai::Provider::new(
            nearai::Config::new(long_url.clone(), None, Some(1)),
        ));
        stale.set_placement(pool.placement_handles(Tier::Base).expect("handles"));
        assert_eq!(stale.placement_tier(), Some(Tier::Base));
        pool.inference_url_providers
            .write()
            .await
            .insert(long_url.clone(), stale.clone());

        pool.load_inference_url_models(
            vec![
                (covered.clone(), base_url, Some(100_000)),
                (covered, long_url.clone(), Some(1_048_576)),
            ],
            true,
        )
        .await;

        let cache = pool.inference_url_providers.read().await;
        let current = cache.get(&long_url).expect("long URL provider");
        assert!(
            !Arc::ptr_eq(current, &stale),
            "the stale-tier provider is replaced"
        );
        assert_eq!(current.placement_tier(), Some(Tier::Long));
    }

    #[tokio::test]
    async fn long_fleet_placer_has_long_tier() {
        use placement::policy::Tier;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.set_placement("router-password".to_string(), inert_endpoint());
        let base = pool.placement_handles(Tier::Base).expect("handles");
        let long = pool.placement_handles(Tier::Long).expect("handles");
        assert_eq!(base.placer.tier(), Tier::Base);
        assert_eq!(long.placer.tier(), Tier::Long);
    }

    #[tokio::test]
    async fn placement_handles_need_the_secret() {
        use placement::policy::Tier;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        assert!(!pool.has_placement());
        assert!(pool.placement_handles(Tier::Base).is_none());

        assert!(pool.affinity_secret().is_none());

        pool.set_placement("router-password".to_string(), inert_endpoint());
        assert!(pool.has_placement());
        let (affinity, _) = crate::completions::affinity::secrets_from("router-password");
        assert_eq!(pool.affinity_secret(), Some(affinity));
        // Each call starts a separate handle set (one per Fleet), with its
        // own placer. The inert endpoint (no CA) keeps it off the network.
        let first = pool.placement_handles(Tier::Base).expect("handles");
        let second = pool.placement_handles(Tier::Base).expect("handles");
        assert!(!Arc::ptr_eq(&first.hosts, &second.hosts));
        assert!(!Arc::ptr_eq(&first.placer, &second.placer));
    }

    /// Serves a fixed inference_url catalog and counts its reads.
    struct CountingSource {
        models: Vec<(String, String, Option<u32>)>,
        fetches: std::sync::atomic::AtomicUsize,
        /// When set, every catalog read fails.
        fail: std::sync::atomic::AtomicBool,
    }

    impl CountingSource {
        fn fetches(&self) -> usize {
            self.fetches.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl ExternalModelsSource for CountingSource {
        async fn fetch_external_models(&self) -> Result<Vec<(String, serde_json::Value)>, String> {
            Ok(Vec::new())
        }

        async fn fetch_inference_url_models(
            &self,
        ) -> Result<Vec<(String, String, Option<u32>)>, String> {
            self.fetches
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("catalog unavailable".to_string());
            }
            Ok(self.models.clone())
        }
    }

    /// A count change re-runs discovery for just its model, from the
    /// catalog, and records the successful reload.
    #[tokio::test]
    async fn count_change_triggers_debounced_rediscovery() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let a_url = "https://m-a.completions.invalid".to_string();
        let b_url = "https://m-b.completions.invalid".to_string();
        let source = CountingSource {
            models: vec![
                ("m-a".to_string(), a_url.clone(), None),
                ("m-b".to_string(), b_url.clone(), None),
            ],
            fetches: Default::default(),
            fail: Default::default(),
        };
        assert!(pool.rediscover_model(&source, "m-a").await);
        assert_eq!(source.fetches(), 1);
        let states = pool.inference_url_fingerprint_states.read().await;
        assert!(states.contains_key(&a_url), "m-a rediscovered");
        assert!(!states.contains_key(&b_url), "only the changed model");
        drop(states);

        // A catalog read failure is not a reload.
        source.fail.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(!pool.rediscover_model(&source, "m-a").await);
    }

    /// A changed count is kept pending until a reload succeeds: a failed
    /// reload is retried on the next tick, a successful one debounces the
    /// model for `COUNT_REDISCOVERY_DEBOUNCE`, a change inside that window is
    /// retried once it elapses, and one model is never in flight twice.
    #[test]
    fn debounced_or_failed_rediscovery_is_retried() {
        let mut state = CountRediscovery::default();
        let t0 = std::time::Instant::now();
        let secs = std::time::Duration::from_secs;
        assert!(state.take_due(t0).is_empty());

        state.mark_pending(["m-a".to_string()]);
        assert_eq!(state.take_due(t0), vec!["m-a".to_string()]);
        // In flight: not handed out again.
        state.mark_pending(["m-a".to_string()]);
        assert!(state.take_due(t0 + secs(1)).is_empty());
        // Failed: retried on the next tick.
        state.finish("m-a", false, t0 + secs(2));
        assert_eq!(state.take_due(t0 + secs(2)), vec!["m-a".to_string()]);
        state.finish("m-a", true, t0 + secs(3));
        assert!(state.take_due(t0 + secs(3)).is_empty(), "done");

        // A new change inside the debounce window waits for it, then runs.
        state.mark_pending(["m-a".to_string()]);
        assert!(state.take_due(t0 + secs(10)).is_empty());
        let due = t0 + secs(3) + COUNT_REDISCOVERY_DEBOUNCE;
        assert_eq!(state.take_due(due), vec!["m-a".to_string()]);
    }

    /// A provider whose poll reports a changed count, or a host map built
    /// for another count, is mapped back to its model(s).
    #[tokio::test]
    async fn poll_backend_counts_maps_changed_providers_to_models() {
        use inference_providers::mock::MockProvider;
        use inference_providers::CountPoll;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let providers = [
            ("m-changed", CountPoll::Changed { old: 4, new: 5 }),
            ("m-stale", CountPoll::HostMapStale),
            ("m-same", CountPoll::Unchanged),
            ("m-failed", CountPoll::Failed),
        ];
        for (model, poll) in providers {
            let provider =
                Arc::new(MockProvider::new().with_count_poll(poll)) as Arc<InferenceProviderTrait>;
            pool.inference_url_providers
                .write()
                .await
                .insert(format!("https://{model}.invalid"), provider.clone());
            pool.provider_mappings
                .write()
                .await
                .model_to_providers
                .insert(model.to_string(), vec![provider]);
        }
        let mut changed = pool.poll_backend_counts(&reqwest::Client::new()).await;
        changed.sort();
        assert_eq!(
            changed,
            vec!["m-changed".to_string(), "m-stale".to_string()]
        );
    }

    /// The refresh failure-counter prune (review round 3, Pierre's blocking) must
    /// NOT reset a still-served pinned (Chutes) fallback's consecutive-failure
    /// counter. `old_provider_ptrs` over-approximates "replaced" — a pinned provider
    /// lands in it every refresh (it's never in the URL-cache reused set) yet stays
    /// in `model_to_providers` — so the prune is filtered against the post-merge live
    /// pointers. Without that filter a persistently-failing Chutes fallback would be
    /// re-promoted every ~5 min and could never stay demoted.
    #[test]
    fn prune_replaced_failure_counts_keeps_live_pinned_and_shared_drops_replaced() {
        use std::collections::{HashMap, HashSet};

        // 1 = replaced NEAR provider: a candidate, no longer live  -> pruned
        // 2 = pinned Chutes fallback: a candidate (not in reused set) but STILL live
        //     after the merge                                       -> kept
        // 3 = Arc shared with another still-served model: candidate but live -> kept
        // 4 = untouched provider for an unrelated model: not a candidate    -> kept
        let mut counts: HashMap<usize, u32> = [(1usize, 12u32), (2, 9), (3, 7), (4, 3)]
            .into_iter()
            .collect();
        let candidates: HashSet<usize> = [1usize, 2, 3].into_iter().collect();
        let live: HashSet<usize> = [2usize, 3, 4].into_iter().collect();

        InferenceProviderPool::prune_replaced_failure_counts(&mut counts, &candidates, &live);

        assert!(
            !counts.contains_key(&1),
            "a genuinely-replaced provider's counter must be pruned"
        );
        assert_eq!(
            counts.get(&2),
            Some(&9),
            "a still-served pinned fallback must keep its counter (would have caught the round-3 bug)"
        );
        assert_eq!(
            counts.get(&3),
            Some(&7),
            "a still-referenced shared Arc must keep its counter"
        );
        assert_eq!(
            counts.get(&4),
            Some(&3),
            "an untouched provider's counter must survive"
        );
    }

    /// Complete-set stale-prune (review round 2): on the refresh path, a pinned id
    /// absent from the COMPLETE discovery set is rebuilt pinned-only (dropping a
    /// stale NEAR backend), while one still present is left coexisting.
    #[tokio::test]
    async fn prune_stale_pinned_rebuilds_absent_pinned_only() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;
        use std::collections::HashSet;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "zai-org/GLM-5.1-FP8".to_string();
        pool.register_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
        )
        .await;
        pool.register_pinned_secondary_provider(
            model.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
            None,
        )
        .await;

        // Still discovery-served → coexistence preserved.
        let mut complete = HashSet::new();
        complete.insert(model.clone());
        pool.prune_stale_pinned(&complete).await;
        let tiers: Vec<ProviderTier> = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("providers")
            .iter()
            .map(|p| p.tier())
            .collect();
        assert_eq!(tiers, vec![ProviderTier::Near, ProviderTier::Attested3p]);

        // NEAR dropped it (absent from the complete set) → rebuilt pinned-only.
        pool.prune_stale_pinned(&HashSet::new()).await;
        let tiers: Vec<ProviderTier> = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("providers")
            .iter()
            .map(|p| p.tier())
            .collect();
        assert_eq!(tiers, vec![ProviderTier::Attested3p]);
    }

    /// The streaming-operations list is explicit (review round 2 minor): the known
    /// streaming op routed through `retry_with_fallback` must be registered, so a
    /// rename/new op can't silently bypass the streaming-capability filter.
    #[test]
    fn streaming_operations_list_is_explicit() {
        assert!(InferenceProviderPool::STREAMING_OPERATIONS.contains(&"chat_completion_stream"));
    }

    /// Client-E2EE capability filter (review round 3 blocking): when a request needs
    /// client-facing E2EE and a capable (NEAR) provider exists, a non-capable Chutes
    /// fallback is dropped — so a NEAR failure can't fall through to Chutes' hard
    /// "client E2EE not supported" rejection. When the request doesn't need it, or no
    /// provider supports it, the list is unchanged (clear error still surfaces).
    #[test]
    fn filter_client_e2ee_capable_prefers_capable_providers() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let near = Arc::new(MockProvider::new().with_tier(ProviderTier::Near))
            as Arc<InferenceProviderTrait>;
        let chutes_no_client_e2ee = Arc::new(
            MockProvider::new()
                .with_tier(ProviderTier::Attested3p)
                .with_client_e2ee_support(false),
        ) as Arc<InferenceProviderTrait>;

        // needs client-E2EE, NEAR supports it + Chutes doesn't → Chutes dropped.
        let out = InferenceProviderPool::filter_client_e2ee_capable(
            vec![near.clone(), chutes_no_client_e2ee.clone()],
            true,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].tier(), ProviderTier::Near);

        // request doesn't need client-E2EE → no filtering.
        let out = InferenceProviderPool::filter_client_e2ee_capable(
            vec![near.clone(), chutes_no_client_e2ee.clone()],
            false,
        );
        assert_eq!(out.len(), 2);

        // needs it, but the ONLY provider can't → kept (clear rejection surfaces).
        let out = InferenceProviderPool::filter_client_e2ee_capable(
            vec![chutes_no_client_e2ee.clone()],
            true,
        );
        assert_eq!(out.len(), 1);
    }

    /// Reserved-only cleanup (review round 3 important): a fail-closed RESERVATION
    /// (in `pinned_models` but with no actual pinned provider — Chutes failed to
    /// build) must NOT be exempt from stale removal. If NEAR also drops it, it's
    /// removed entirely (fail-closed 404). A real pinned provider still survives.
    #[tokio::test]
    async fn reserved_only_pinned_id_is_removed_when_stale_but_real_pinned_survives() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;
        use std::collections::HashSet;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        // Reserved-only: reserved (fail-closed) + a NEAR provider, but Chutes never
        // built, so it is NOT in pinned_providers.
        let reserved_only = "reserved/only".to_string();
        pool.reserve_pinned_models(std::slice::from_ref(&reserved_only));
        pool.register_provider(
            reserved_only.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
        )
        .await;

        // Real pinned: has an actual Chutes provider.
        let real_pinned = "real/pinned".to_string();
        pool.register_pinned_secondary_provider(
            real_pinned.clone(),
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
            None,
        )
        .await;

        // A refresh where NEAR serves neither (empty valid set).
        pool.remove_stale_providers(&HashSet::new()).await;

        assert!(
            !pool.has_provider(&reserved_only).await,
            "reserved-only id (no pinned provider) must be removed when stale — fail-closed"
        );
        assert!(
            pool.has_provider(&real_pinned).await,
            "a real pinned (Chutes) provider must survive stale removal"
        );
    }

    /// Fail-closed reservation (review #1): a configured Chutes canonical id is
    /// reserved BEFORE external load, so a colliding plaintext external/OpenRouter
    /// row can never register for it — even if the Chutes provider fails to build.
    /// The model serves only attested providers or fails closed (no plaintext).
    #[tokio::test]
    async fn reserved_canonical_id_blocks_plaintext_external_collision() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test-key".to_string()),
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );
        let model = "zai-org/GLM-5.1-FP8".to_string();

        // Fail-closed: reserve the canonical id up front (Chutes build may fail, so
        // no attested provider is ever registered for it).
        pool.reserve_pinned_models(std::slice::from_ref(&model));

        // A plaintext external row collides on the same canonical id.
        let _ = pool
            .load_external_providers(vec![(
                model.clone(),
                serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"}),
            )])
            .await;

        assert!(
            !pool.has_provider(&model).await,
            "a reserved (verifiable) canonical id must NOT get a plaintext external provider"
        );
    }

    /// Verify that reused providers (URL unchanged) keep their pubkey mappings
    /// after load_inference_url_models refreshes.
    ///
    /// Regression test: previously, reused provider Arc pointers were collected
    /// as "old" and pruned from pubkey_to_providers, but never re-added because
    /// only new providers had their pub_keys collected. This caused E2EE routing
    /// to fail after the first refresh cycle.
    #[tokio::test]
    async fn test_reused_providers_keep_pubkey_mapping() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "test-model".to_string();

        // Register a provider with known pubkeys
        let mock_provider = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock_provider.clone())
            .await;

        // Verify pubkey routing works initially
        let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        {
            let mappings = pool.provider_mappings.read().await;
            assert!(
                mappings.pubkey_to_providers.contains_key(ecdsa_key),
                "ECDSA key should be in pubkey_to_providers after registration"
            );
            let providers = mappings.pubkey_to_providers.get(ecdsa_key).unwrap();
            assert_eq!(providers.len(), 1);
            assert!(Arc::ptr_eq(
                &providers[0],
                &(mock_provider.clone() as Arc<InferenceProviderTrait>)
            ));
        }

        // Now simulate what load_inference_url_models does when a provider is reused:
        // 1. The same Arc is added to model_providers
        // 2. Old ptrs are collected (including the reused one)
        // 3. pubkey_to_providers is pruned
        // 4. Only NEW provider pubkeys are re-added
        //
        // We simulate this by calling the internal logic path with
        // the same provider being "reused" (same Arc pointer).
        {
            let mut mappings = pool.provider_mappings.write().await;

            // Simulated reused provider
            let reused_provider = mock_provider.clone() as Arc<InferenceProviderTrait>;
            let reused_ptr = Arc::as_ptr(&reused_provider) as *const () as usize;

            // Build reused set (the fix)
            let reused_ptrs: std::collections::HashSet<usize> = [reused_ptr].into_iter().collect();

            // Collect "old" provider ptrs, excluding reused ones
            let mut old_provider_ptrs = std::collections::HashSet::new();
            if let Some(old) = mappings.model_to_providers.get(&model_id) {
                for p in old {
                    let ptr = Arc::as_ptr(p) as *const () as usize;
                    if !reused_ptrs.contains(&ptr) {
                        old_provider_ptrs.insert(ptr);
                    }
                }
            }

            // Replace model providers with "new" list (same Arc)
            mappings
                .model_to_providers
                .insert(model_id.clone(), vec![reused_provider]);

            // Prune old (non-reused) provider pubkeys
            if !old_provider_ptrs.is_empty() {
                mappings.pubkey_to_providers.retain(|_, providers| {
                    providers.retain(|p| {
                        !old_provider_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize))
                    });
                    !providers.is_empty()
                });
            }

            // Verify: reused provider's pubkey mapping should still exist
            assert!(
                mappings.pubkey_to_providers.contains_key(ecdsa_key),
                "ECDSA key should be PRESERVED for reused providers after refresh"
            );
        }
    }

    /// Verify that the self-healing recovery path re-fetches pubkeys for reused
    /// providers that are missing from pubkey_to_providers.
    ///
    /// Regression test: if the initial pubkey fetch failed during provider creation
    /// (transient network error), the provider was cached in inference_url_providers
    /// but had no pubkey mappings. Subsequent refreshes reused the provider and never
    /// retried the pubkey fetch, leaving E2EE permanently broken for that model.
    #[tokio::test]
    async fn test_reused_provider_missing_pubkeys_are_refetched() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "test-model".to_string();

        // Register a provider with known pubkeys
        let mock_provider = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock_provider.clone())
            .await;

        let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // Verify pubkeys exist after registration
        {
            let mappings = pool.provider_mappings.read().await;
            assert!(
                mappings.pubkey_to_providers.contains_key(ecdsa_key),
                "ECDSA key should exist after registration"
            );
        }

        // Simulate the bug: clear pubkey mappings (as if initial fetch failed)
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.pubkey_to_providers.clear();
        }

        // Seed the URL cache so the provider is "reused" on next load
        let url = "https://test.completions.near.ai".to_string();
        {
            let mut cache = pool.inference_url_providers.write().await;
            cache.insert(
                url.clone(),
                mock_provider.clone() as Arc<InferenceProviderTrait>,
            );
        }

        // Call load_inference_url_models — the provider should be reused and
        // the self-healing path should detect missing pubkeys and re-fetch them.
        pool.load_inference_url_models(vec![(model_id.clone(), url, None)], false)
            .await;

        // Verify pubkeys were recovered
        {
            let mappings = pool.provider_mappings.read().await;
            assert!(
                mappings.pubkey_to_providers.contains_key(ecdsa_key),
                "ECDSA key should be RECOVERED after refresh via self-healing path"
            );
        }

        // Verify E2EE routing works
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", Some(ecdsa_key), |_provider| async {
                Ok(())
            })
            .await;
        assert!(
            result.is_ok(),
            "E2EE routing should work after pubkey recovery, got: {:?}",
            result.err()
        );
    }

    /// Test that E2EE routing via pubkey works end-to-end after register_provider.
    /// This exercises: register_provider → fetch attestation → store pubkey → route by pubkey.
    #[tokio::test]
    async fn test_e2ee_pubkey_routing_after_register() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "test-e2ee-model".to_string();

        // Register provider (fetches attestation, stores pubkeys)
        let mock_provider = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock_provider)
            .await;

        // The mock provider returns this ECDSA key
        let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        // Test 1: routing WITHOUT pubkey should work
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, |_provider| async { Ok(()) })
            .await;
        assert!(result.is_ok(), "Routing without pubkey should succeed");

        // Test 2: routing WITH correct pubkey should work
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", Some(ecdsa_key), |_provider| async {
                Ok(())
            })
            .await;
        assert!(
            result.is_ok(),
            "Routing with correct ECDSA pubkey should succeed, got: {:?}",
            result.err()
        );

        // Test 3: routing with WRONG pubkey should fail
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(
                &model_id,
                "test_op",
                Some("deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000"),
                |_provider| async { Ok(()) },
            )
            .await;
        assert!(result.is_err(), "Routing with wrong pubkey should fail");
    }

    #[tokio::test]
    async fn chat_completion_carries_model_pub_key_to_provider() {
        use inference_providers::mock::MockProvider;

        // Given: a registered provider and a request pinned to its ECDSA key.
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        let mock = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock.clone()).await;
        let pinned_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut params = fallback_params(&model_id);
        params.extra.insert(
            encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::Value::String(pinned_key.to_string()),
        );

        // When: the request crosses the non-streaming pool boundary.
        with_test_budget(pool.chat_completion(params, "test-request-hash".to_string()))
            .await
            .expect("provider was called");

        // Then: the dispatched clone still carries the routing pin.
        let received = mock.last_chat_params().await.expect("provider was called");
        assert_eq!(
            received
                .extra
                .get(encryption_headers::MODEL_PUB_KEY)
                .and_then(|value| value.as_str()),
            Some(pinned_key),
            "pin must reach the provider or backend-key affinity is inert",
        );
    }

    #[tokio::test]
    async fn chat_completion_stream_carries_model_pub_key_to_provider() {
        use inference_providers::mock::MockProvider;

        // Given: a registered provider and a streaming request pinned to its ECDSA key.
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        let mock = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock.clone()).await;
        let pinned_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut params = fallback_params(&model_id);
        params.stream = Some(true);
        params.extra.insert(
            encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::Value::String(pinned_key.to_string()),
        );

        // When: the request crosses the streaming pool boundary.
        let _stream = with_test_budget(pool.chat_completion_stream(
            params,
            "test-request-hash".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("provider was called");

        // Then: the dispatched clone still carries the routing pin.
        let received = mock.last_chat_params().await.expect("provider was called");
        assert_eq!(
            received
                .extra
                .get(encryption_headers::MODEL_PUB_KEY)
                .and_then(|value| value.as_str()),
            Some(pinned_key),
            "pin must reach the provider or backend-key affinity is inert",
        );
    }

    #[tokio::test]
    async fn test_reload_external_providers() {
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: Some("sk-test".to_string()),
                anthropic_api_key: None,
                gemini_api_key: None,
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

        assert!(pool.has_provider("gpt-4").await);

        // Sync with partial failures
        assert!(pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
            ("claude-3".to_string(), serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"})),
        ]).await.is_ok());

        assert!(pool.has_provider("gpt-4").await);
        assert!(!pool.has_provider("claude-3").await);
    }

    #[tokio::test]
    async fn stale_periodic_snapshot_cannot_replace_or_remove_admin_reload() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let stale_config = serde_json::json!({
            "backend": "openai_compatible",
            "base_url": "https://old.example.com/v1",
            "api_key": "synthetic-test-key"
        });
        pool.load_external_providers(vec![("policy-test".into(), stale_config.clone())])
            .await
            .unwrap();

        // This is the generation a periodic task records before fetching its
        // now-stale database snapshot.
        let periodic_generation = pool.external_provider_reload_generation().await;

        let enforced_config = serde_json::json!({
            "backend": "openai_compatible",
            "base_url": "https://new.example.com/v1",
            "api_key": "synthetic-test-key",
            "enforced_request_body": {"provider": {"zdr": true}}
        });
        pool.load_external_providers(vec![
            ("policy-test".into(), enforced_config),
            (
                "admin-only".into(),
                serde_json::json!({
                    "backend": "openai_compatible",
                    "base_url": "https://admin.example.com/v1",
                    "api_key": "synthetic-test-key"
                }),
            ),
        ])
        .await
        .unwrap();
        let admin_provider = {
            let mappings = pool.provider_mappings.read().await;
            mappings.model_to_providers["policy-test"][0].clone()
        };

        let valid_names = HashSet::from(["policy-test".to_string()]);
        let applied = pool
            .apply_periodic_provider_refresh(
                Some(vec![("policy-test".into(), stale_config)]),
                &valid_names,
                periodic_generation,
            )
            .await
            .unwrap();

        assert!(!applied, "the stale periodic snapshot must be discarded");
        let mappings = pool.provider_mappings.read().await;
        assert!(Arc::ptr_eq(
            &mappings.model_to_providers["policy-test"][0],
            &admin_provider
        ));
        assert!(
            mappings.model_to_providers.contains_key("admin-only"),
            "stale cleanup must not remove a model loaded by the newer admin update"
        );
    }

    // ==================== 4xx Retry Behavior Tests ====================

    /// Helper to create a pool with a registered mock provider
    async fn pool_with_mock_provider() -> (InferenceProviderPool, String) {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let mock_provider = Arc::new(inference_providers::mock::MockProvider::new());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        pool.register_provider(model_id.clone(), mock_provider)
            .await;
        (pool, model_id)
    }

    #[tokio::test]
    async fn test_4xx_error_does_not_retry() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
                Err(CompletionError::HttpError {
                    status_code: 400,
                    message: "Bad request".to_string(),
                    is_external: false,
                })
            })
            .await;

        assert!(result.is_err());
        let err = result.err().expect("Expected an error");
        match err {
            CompletionError::HttpError { status_code, .. } => {
                assert_eq!(status_code, 400);
            }
            other => panic!("Expected HttpError, got: {:?}", other),
        }
        assert!(
            pool.provider_failure_counts
                .read()
                .expect("provider failure counts lock")
                .is_empty(),
            "client 4xx responses must not mark a provider unhealthy"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn provider_error_logs_keep_diagnostics_without_upstream_content() {
        use crate::completions::{ports, CompletionServiceImpl};
        use crate::test_utils::CapturedLogs;

        for (status, message, expected_status, diagnostic) in [
            (
                400,
                "PROVIDER_BODY_SENTINEL",
                400,
                "Client error from provider",
            ),
            (
                500,
                "PROVIDER_BODY_SENTINEL",
                502,
                "Provider failed, will try next provider",
            ),
            (
                500,
                "cannot identify image file <_io.BytesIO PROVIDER_BODY_SENTINEL>",
                400,
                "Client media-fetch failure",
            ),
        ] {
            let (pool, model_id) = pool_with_mock_provider().await;
            let logs = CapturedLogs::default();
            let _subscriber = tracing::subscriber::set_default(logs.subscriber());
            let result: Result<ServedProviderResult<()>, _> = pool
                .retry_with_fallback(&model_id, "test_op", None, |_provider| async move {
                    Err(CompletionError::HttpError {
                        status_code: status,
                        message: message.to_owned(),
                        is_external: false,
                    })
                })
                .await;
            let error = result.err().expect("provider must fail");
            let mapped = CompletionServiceImpl::map_provider_error(
                &model_id,
                &error,
                "test_op",
                uuid::Uuid::nil(),
            );
            match mapped {
                ports::CompletionError::InvalidParams(message) => {
                    assert_eq!(expected_status, 400);
                    if status == 400 {
                        assert!(message.contains("PROVIDER_BODY_SENTINEL"));
                    }
                }
                ports::CompletionError::ProviderError {
                    status_code,
                    message,
                } => {
                    assert_eq!(status_code, expected_status);
                    assert!(!message.contains("PROVIDER_BODY_SENTINEL"));
                }
                other => panic!("unexpected mapped error: {other:?}"),
            }

            let captured = logs.contents();
            assert!(captured.contains(diagnostic), "{captured}");
            assert!(captured.contains(&model_id), "{captured}");
            assert!(captured.contains("error_kind="), "{captured}");
            assert!(!captured.contains("PROVIDER_BODY_SENTINEL"), "{captured}");
        }
    }

    #[tokio::test]
    async fn embeddings_error_logs_exclude_upstream_content() {
        use crate::test_utils::CapturedLogs;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let provider = Arc::new(inference_providers::mock::MockProvider::new());
        provider
            .set_embedding_error_override(Some(inference_providers::EmbeddingError::HttpError {
                status_code: 400,
                message: "EMBEDDING_BODY_SENTINEL".to_owned(),
            }))
            .await;
        pool.register_provider("test-embedding".to_owned(), provider)
            .await;
        let logs = CapturedLogs::default();
        let _subscriber = tracing::subscriber::set_default(logs.subscriber());
        let result = pool
            .embeddings("test-embedding", bytes::Bytes::new(), Default::default())
            .await;
        assert!(matches!(
            result,
            Err(inference_providers::EmbeddingError::HttpError {
                status_code: 400,
                ..
            })
        ));
        let captured = logs.contents();
        assert!(
            captured.contains("Embeddings failed with provider"),
            "{captured}"
        );
        assert!(captured.contains("status_code=400"), "{captured}");
        assert!(!captured.contains("EMBEDDING_BODY_SENTINEL"), "{captured}");
    }

    /// Multi-provider, alternating-error test pinning Pierre's blocker: provider
    /// A returns a non-retryable client-media 5xx, provider B (if reached)
    /// would return a retryable 5xx. Without the short-circuit, the for-loop
    /// would walk through both providers; B's `retryable_*` decision would
    /// then flip the outer gate to retry, and the round would loop hitting
    /// provider A with the same bad payload again (~8 attempts across 4
    /// rounds × 2 providers). With the short-circuit, provider A's media
    /// failure returns immediately and B is never tried.
    #[tokio::test(start_paused = true)]
    async fn test_client_media_error_short_circuits_across_providers() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
        // Register two providers — Pierre's exact scenario shape.
        for _ in 0..2 {
            pool.register_provider(
                model_id.clone(),
                Arc::new(inference_providers::mock::MockProvider::new()),
            )
            .await;
        }

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n == 0 {
                        // Provider A: non-retryable client-media 5xx.
                        Err(CompletionError::HttpError {
                            status_code: 500,
                            message: "Internal server error: An exception occurred \
                                      while loading IMAGE data at index 0: cannot \
                                      identify image file <_io.BytesIO ...>"
                                .to_string(),
                            is_external: false,
                        })
                    } else {
                        // Provider B (and any further round) would be a transient 502.
                        Err(CompletionError::HttpError {
                            status_code: 502,
                            message: "Bad gateway".to_string(),
                            is_external: false,
                        })
                    }
                }
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "client-media 5xx from the first provider must short-circuit immediately; \
             the second provider must not be tried and the round must not retry"
        );
        // And the returned error must be the typed client-media verdict from the
        // first provider (classified on its raw 500 body, carried so the status
        // layer maps it to 400) — not a 502 from a later provider.
        match result.err().expect("err") {
            CompletionError::ClientMediaError(_) => {}
            other => panic!("Expected ClientMediaError, got: {:?}", other),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_429_error_retries_with_exponential_backoff() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        // 429 should retry with exponential backoff across all rounds
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::HttpError {
                        status_code: 429,
                        message: "Rate limit exceeded".to_string(),
                        is_external: false,
                    })
                }
            })
            .await;

        assert!(result.is_err());
        // Should have tried 4 times (1 provider × 4 rounds with exponential backoff)
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            4,
            "429 errors should be retried with exponential backoff across all rounds"
        );
        let err = result.err().expect("Expected an error");
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("Provider failed for model"),
            "Expected sanitized error (went through retry path), got: {}",
            err_msg
        );
    }

    #[tokio::test]
    async fn test_408_error_retries_with_fallback() {
        let (pool, model_id) = pool_with_mock_provider().await;

        // 408 should NOT short-circuit - it should fall through to the normal retry path
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
                Err(CompletionError::HttpError {
                    status_code: 408,
                    message: "Request timeout".to_string(),
                    is_external: false,
                })
            })
            .await;

        assert!(result.is_err());
        let err = result.err().expect("Expected an error");
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("Provider failed for model"),
            "Expected sanitized error (went through retry path), got: {}",
            err_msg
        );
    }

    #[tokio::test(start_paused = true)]
    async fn test_connection_error_retries_with_exponential_backoff() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::CompletionError(
                        "error sending request: connection refused".to_string(),
                    ))
                }
            })
            .await;

        assert!(result.is_err());
        // Should have tried 4 times (1 provider × 4 rounds with exponential backoff)
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            4,
            "Connection errors should be retried with exponential backoff"
        );
    }

    #[tokio::test]
    async fn test_non_connection_error_does_not_retry() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::CompletionError(
                        "Failed to parse JSON response".to_string(),
                    ))
                }
            })
            .await;

        assert!(result.is_err());
        // Non-connection errors should NOT be retried
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "Non-connection errors should not be retried"
        );
    }

    /// Per-call timeouts surface as `CompletionError::Timeout` and must NOT
    /// trigger the retry loop: re-sending the same request to the same backend
    /// hits the same wall, and 4× a 600s timeout would be 40 minutes of waste.
    #[tokio::test]
    async fn test_timeout_error_does_not_retry() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::Timeout {
                        operation: "chat_completion".to_string(),
                        timeout_seconds: 600,
                    })
                }
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "Timeout errors must short-circuit the retry loop"
        );
        // Variant must survive sanitization for the route handler to map it to 504.
        match result.err().expect("Expected an error") {
            CompletionError::Timeout {
                operation,
                timeout_seconds,
            } => {
                assert_eq!(operation, "chat_completion");
                assert_eq!(timeout_seconds, 600);
            }
            other => panic!("Expected CompletionError::Timeout, got: {:?}", other),
        }
    }

    /// Connect-level timeouts surface as string-form errors containing both
    /// "operation timed out" and "connect". They must remain retryable — the
    /// request hadn't reached the backend yet, so a retry has a real shot at
    /// succeeding (different bucket, fresh attestation).
    #[tokio::test(start_paused = true)]
    async fn test_connect_timeout_string_is_retryable() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::CompletionError(
                        "error sending request for url (https://x): operation timed out (connect)"
                            .to_string(),
                    ))
                }
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            4,
            "connect-timeout should retry the full 4 rounds (1 initial + 3 retries)"
        );
    }

    /// A timeout that arrives via `CompletionError::CompletionError(msg)` (e.g. an
    /// external provider that didn't get the new variant treatment) is also
    /// non-retryable — same logic applies regardless of which variant wraps it.
    #[tokio::test]
    async fn test_string_form_timeout_does_not_retry() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::CompletionError(
                        "error sending request: operation timed out".to_string(),
                    ))
                }
            })
            .await;

        assert!(result.is_err());
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "String-form 'operation timed out' errors must not be retried"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn test_5xx_error_retries_with_exponential_backoff() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::HttpError {
                        status_code: 502,
                        message: "Bad gateway".to_string(),
                        is_external: false,
                    })
                }
            })
            .await;

        assert!(result.is_err());
        // 5xx should be retried with exponential backoff (4 rounds)
        assert_eq!(
            attempt_count.load(std::sync::atomic::Ordering::Relaxed),
            4,
            "5xx errors should be retried with exponential backoff"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn test_retry_succeeds_on_second_attempt() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n == 0 {
                        Err(CompletionError::CompletionError(
                            "error sending request: connection refused".to_string(),
                        ))
                    } else {
                        Ok(())
                    }
                }
            })
            .await;

        assert!(result.is_ok(), "Should succeed on retry");
        assert_eq!(attempt_count.load(std::sync::atomic::Ordering::Relaxed), 2,);
    }

    #[tokio::test]
    async fn test_4xx_error_is_sanitized() {
        let (pool, model_id) = pool_with_mock_provider().await;

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
                Err(CompletionError::HttpError {
                    status_code: 400,
                    message: "Error at http://192.168.0.1:8000/v1/chat/completions".to_string(),
                    is_external: false,
                })
            })
            .await;

        assert!(result.is_err());
        let err = result.err().expect("Expected an error");
        match err {
            CompletionError::HttpError { message, .. } => {
                assert!(
                    !message.contains("192.168.0.1"),
                    "Error message should be sanitized, but contained IP: {}",
                    message
                );
                assert!(
                    message.contains("[URL_REDACTED]"),
                    "Error message should contain redacted URL marker: {}",
                    message
                );
            }
            other => panic!("Expected HttpError, got: {:?}", other),
        }
    }

    /// Verify that when pubkey re-fetch fails for a reused provider (e.g., because
    /// the provider's TLS connections are blocked), the provider is evicted from the
    /// URL cache so it gets recreated from scratch on the next refresh cycle.
    ///
    /// Regression test for the staging deadlock: when all attestation discovery calls
    /// fail during provider creation, block_connections() is called. The blocked
    /// provider is cached, and on subsequent refreshes it's "reused" — but the
    /// re-fetch goes through the same blocked provider, failing forever.
    #[tokio::test]
    async fn test_blocked_provider_evicted_from_cache_on_refetch_failure() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "test-blocked-model".to_string();
        let url = "https://blocked-test.completions.near.ai".to_string();

        // Create a mock provider and register it with pubkeys
        let mock_provider = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock_provider.clone())
            .await;

        // Seed the URL cache so it's "reused" on next load
        {
            let mut cache = pool.inference_url_providers.write().await;
            cache.insert(
                url.clone(),
                mock_provider.clone() as Arc<InferenceProviderTrait>,
            );
        }

        // Clear pubkey mappings (simulates initial fetch failure)
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.pubkey_to_providers.clear();
        }

        // Now make attestation fail (simulates blocked provider)
        mock_provider.set_fail_attestation(true);

        // Load — the provider is reused, pubkeys are missing, re-fetch fails
        pool.load_inference_url_models(vec![(model_id.clone(), url.clone(), None)], false)
            .await;

        // The URL should have been evicted from the cache
        {
            let cache = pool.inference_url_providers.read().await;
            assert!(
                !cache.contains_key(&url),
                "Blocked provider URL should be evicted from cache after failed re-fetch, \
                 but it's still present. This means the provider will be 'reused' forever \
                 and never recreated."
            );
        }

        // The evicted model should also be removed from model_to_providers
        // so it doesn't serve requests with a blocked provider during this cycle.
        {
            let mappings = pool.provider_mappings.read().await;
            assert!(
                !mappings.model_to_providers.contains_key(&model_id),
                "Evicted model should be removed from model_to_providers"
            );
        }

        // Simulate next refresh cycle — now the URL is not in the cache,
        // so it goes through needs_creation (fresh bootstrap TLS provider).
        // The nearai::Provider creation will fail (test URL not reachable), but
        // the important thing is it was NOT reused from the blocked cache.
        let cache_before = {
            let cache = pool.inference_url_providers.read().await;
            cache.contains_key(&url)
        };
        assert!(
            !cache_before,
            "URL should still be absent from cache before second load"
        );
    }

    /// A reused provider whose per-URL `FingerprintState` is `Blocked` cannot
    /// recover via cumulative discovery (every TLS handshake would be rejected
    /// by the pinned verifier). The refresh must detect the Blocked state,
    /// short-circuit before making network calls, and evict all three
    /// tracking maps so the next cycle creates a fresh Bootstrap provider.
    #[tokio::test]
    async fn test_reused_provider_with_blocked_fingerprint_state_is_evicted() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "test-blocked-state-model".to_string();
        let url = "https://blocked-state.completions.near.ai".to_string();

        let mock = Arc::new(MockProvider::new());
        pool.register_provider(model_id.clone(), mock.clone()).await;

        // Seed URL cache, tracked fingerprint state (Blocked), and pubkey
        // mappings — so the reused path has everything it needs and would
        // otherwise not trip the legacy refetch branch.
        {
            let mut cache = pool.inference_url_providers.write().await;
            cache.insert(url.clone(), mock.clone() as Arc<InferenceProviderTrait>);
        }
        {
            let mut states = pool.inference_url_fingerprint_states.write().await;
            states.insert(
                url.clone(),
                Arc::new(std::sync::RwLock::new(FingerprintState::Blocked)),
            );
        }
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings
                .pubkey_to_providers
                .insert("pretend-pubkey".to_string(), vec![mock.clone()]);
        }

        pool.load_inference_url_models(vec![(model_id.clone(), url.clone(), None)], false)
            .await;

        // Blocked URL evicted from URL cache
        {
            let cache = pool.inference_url_providers.read().await;
            assert!(
                !cache.contains_key(&url),
                "URL with Blocked fingerprint state should be evicted from URL cache"
            );
        }
        // Evicted from fingerprint state map too
        {
            let states = pool.inference_url_fingerprint_states.read().await;
            assert!(
                !states.contains_key(&url),
                "URL with Blocked fingerprint state should be evicted from fingerprint_states map"
            );
        }
        // Model removed from provider mappings
        {
            let mappings = pool.provider_mappings.read().await;
            assert!(
                !mappings.model_to_providers.contains_key(&model_id),
                "Model backed by a Blocked provider should be removed from model_to_providers"
            );
        }
    }

    // -------------------------------------------------------------------
    // Fast-path tests for `PoolBackendVerifier`
    //
    // The fast path runs an HTTP probe against `/v1/models` and returns
    // the client without re-attestation when the TLS handshake succeeds.
    // These tests use plain HTTP (the rustls verifier is only consulted
    // for HTTPS URLs, so the TLS-pinning layer is short-circuited) and a
    // hand-rolled TCP responder — same pattern as
    // `crates/inference_providers/src/vllm/mod.rs`. The goal is to verify
    // the control flow (Bootstrap → skip fast path; pinned + 200 → return;
    // pinned + 5xx → fall back; pinned + hang → time out and fall back),
    // not the TLS verifier itself which has its own tests.
    // -------------------------------------------------------------------

    use inference_providers::spki_verifier::SharedTlsRoots;
    use inference_providers::BackendVerifier as _;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Behavior of the mock HTTP server when `/v1/models` is hit.
    #[derive(Clone, Copy)]
    enum ModelsBehavior {
        /// Reply with the given status code and body.
        Reply(u16, &'static str),
        /// Accept the TCP connection but never reply — exercises the
        /// 5-second probe timeout.
        Hang,
    }

    struct FastPathTestServer {
        addr: std::net::SocketAddr,
        models_hits: Arc<AtomicUsize>,
        attestation_hits: Arc<AtomicUsize>,
        _acceptor: tokio::task::JoinHandle<()>,
    }

    /// Spawn a minimal HTTP/1.1 responder. `/v1/attestation/report` always
    /// returns 500 (so the slow-path call from the Bootstrap test errors
    /// out quickly); `/v1/models` is governed by `models_behavior`.
    async fn start_fast_path_server(models_behavior: ModelsBehavior) -> FastPathTestServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let models_hits = Arc::new(AtomicUsize::new(0));
        let attestation_hits = Arc::new(AtomicUsize::new(0));
        let m = models_hits.clone();
        let a = attestation_hits.clone();
        let acceptor = tokio::spawn(async move {
            // Sockets that we choose to leave hanging — kept alive so the
            // peer reads "no data yet" rather than an immediate EOF.
            let mut held = Vec::new();
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let n = match sock.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => continue,
                };
                let head = String::from_utf8_lossy(&buf[..n.min(256)]);
                let path = head
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("");
                if path.starts_with("/v1/models") {
                    m.fetch_add(1, AtomicOrdering::SeqCst);
                    match models_behavior {
                        ModelsBehavior::Reply(status, body) => {
                            let resp = format!(
                                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        }
                        ModelsBehavior::Hang => {
                            held.push(sock);
                        }
                    }
                } else if path.starts_with("/v1/attestation") {
                    a.fetch_add(1, AtomicOrdering::SeqCst);
                    let body = "{\"error\":\"test\"}";
                    let resp = format!(
                        "HTTP/1.1 500 X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });
        FastPathTestServer {
            addr,
            models_hits,
            attestation_hits,
            _acceptor: acceptor,
        }
    }

    fn pinned_state(fps: &[&str]) -> FingerprintState {
        let mut s = FingerprintState::Bootstrap;
        for fp in fps {
            s.add_fingerprint((*fp).to_string());
        }
        s
    }

    fn make_verifier(state: FingerprintState) -> PoolBackendVerifier {
        PoolBackendVerifier {
            api_key: None,
            model_name: "test-model".to_string(),
            tls_roots: SharedTlsRoots::load(),
            attestation_verifier: Arc::new(AttestationVerifier::new(HashSet::new(), None, false)),
            fingerprint_state: Arc::new(std::sync::RwLock::new(state)),
            metrics_service: Default::default(),
        }
    }

    #[tokio::test]
    async fn fast_path_returns_client_on_200() {
        let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
        let verifier = make_verifier(pinned_state(&["aa", "bb"]));
        let base_url = format!("http://{}", server.addr);
        let result = verifier
            .try_pinned_fast_path(&base_url, pinned_state(&["aa", "bb"]))
            .await;
        assert!(result.is_ok(), "expected Ok, got {result:?}");
        assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(server.attestation_hits.load(AtomicOrdering::SeqCst), 0);
    }

    #[tokio::test]
    async fn fast_path_returns_err_on_http_5xx() {
        let server = start_fast_path_server(ModelsBehavior::Reply(503, "down")).await;
        let verifier = make_verifier(pinned_state(&["aa"]));
        let base_url = format!("http://{}", server.addr);
        let result = verifier
            .try_pinned_fast_path(&base_url, pinned_state(&["aa"]))
            .await;
        let err = result.expect_err("expected Err on HTTP 503");
        assert!(
            err.contains("503"),
            "err should mention status code, got: {err}"
        );
        assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
    }

    #[tokio::test]
    async fn create_verified_client_skips_fast_path_in_bootstrap() {
        // Bootstrap state → fast path must not be invoked, slow path runs
        // instead. We don't care that the slow path fails (mock /v1/attestation
        // returns 500); we only assert which endpoint(s) were hit.
        let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
        let verifier = make_verifier(FingerprintState::Bootstrap);
        let base_url = format!("http://{}", server.addr);
        let _ = verifier.create_verified_client(&base_url).await;
        assert_eq!(
            server.models_hits.load(AtomicOrdering::SeqCst),
            0,
            "fast path probe must not run when fingerprint_state is Bootstrap"
        );
        assert!(
            server.attestation_hits.load(AtomicOrdering::SeqCst) >= 1,
            "slow path should have attempted /v1/attestation/report"
        );
    }

    #[tokio::test]
    async fn create_verified_client_uses_fast_path_when_pinned() {
        let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
        let verifier = make_verifier(pinned_state(&["aa"]));
        let base_url = format!("http://{}", server.addr);
        let client = verifier
            .create_verified_client(&base_url)
            .await
            .expect("fast path should succeed");
        // Successful fast path means the slow path is never reached.
        assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(
            server.attestation_hits.load(AtomicOrdering::SeqCst),
            0,
            "slow path must not run when fast path succeeds"
        );
        drop(client);
    }

    /// Probe must time out within ~5 s when the backend accepts the
    /// connection but never replies, and the error message must surface
    /// the timeout reason so the fallback debug log is informative.
    #[tokio::test]
    async fn fast_path_returns_err_on_timeout() {
        let server = start_fast_path_server(ModelsBehavior::Hang).await;
        let verifier = make_verifier(pinned_state(&["aa"]));
        let base_url = format!("http://{}", server.addr);
        let start = std::time::Instant::now();
        let result = verifier
            .try_pinned_fast_path(&base_url, pinned_state(&["aa"]))
            .await;
        let elapsed = start.elapsed();
        let err = result.expect_err("expected Err on hanging probe");
        assert!(
            err.contains("timed out"),
            "err should mention timeout, got: {err}"
        );
        // The probe budget is 5 s. Allow scheduler jitter but make sure
        // we're not waiting on a longer timeout by mistake.
        assert!(
            elapsed < Duration::from_secs(7),
            "probe should give up within ~5s, took {elapsed:?}"
        );
        assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
    }

    // ==================== Embeddings Error Propagation Tests ====================

    #[tokio::test]
    async fn test_embeddings_preserves_http_error_status_code() {
        // Upstream rejects an embedding request with HTTP 400 (e.g. unsupported
        // `dimensions` param). The pool MUST preserve the HttpError variant so
        // the route can return HTTP 400 — not collapse it to RequestFailed,
        // which previously caused every upstream error to surface as HTTP 502.
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "Qwen/Qwen3-Embedding-0.6B".to_string();
        let mock = Arc::new(MockProvider::new_accept_all());
        mock.set_embedding_error_override(Some(inference_providers::EmbeddingError::HttpError {
            status_code: 400,
            message: "dimensions parameter is not supported for this model".to_string(),
        }))
        .await;
        pool.register_provider(model_id.clone(), mock).await;

        let body = bytes::Bytes::from(
            r#"{"model":"Qwen/Qwen3-Embedding-0.6B","input":"hi","dimensions":256}"#,
        );
        let result = pool
            .embeddings(&model_id, body, std::collections::HashMap::new())
            .await;

        match result {
            Err(inference_providers::EmbeddingError::HttpError {
                status_code,
                message,
            }) => {
                assert_eq!(status_code, 400);
                assert!(
                    message.contains("dimensions parameter is not supported"),
                    "Expected upstream message to be preserved, got: {message}"
                );
            }
            other => panic!("Expected HttpError(400, ...), got: {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_embeddings_request_failed_stays_request_failed() {
        // Non-HTTP errors (e.g. network/connection failure) should still
        // surface as RequestFailed so the route maps them to 502.
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "Qwen/Qwen3-Embedding-0.6B".to_string();
        let mock = Arc::new(MockProvider::new_accept_all());
        mock.set_embedding_error_override(Some(
            inference_providers::EmbeddingError::RequestFailed(
                "connection reset by peer".to_string(),
            ),
        ))
        .await;
        pool.register_provider(model_id.clone(), mock).await;

        let result = pool
            .embeddings(
                &model_id,
                bytes::Bytes::from(r#"{"model":"x","input":"hi"}"#),
                std::collections::HashMap::new(),
            )
            .await;

        match result {
            Err(inference_providers::EmbeddingError::RequestFailed(msg)) => {
                assert!(msg.contains("connection reset"));
            }
            other => panic!("Expected RequestFailed, got: {:?}", other),
        }
    }

    // ==================== Per-request NEAR→Chutes fallback ====================
    //
    // These exercise the END-TO-END per-request fallback through
    // `chat_completion` (→ `retry_with_fallback_caps`), the behavior a staging
    // backend-drain could NOT validate: cloud-api holds sticky keepalive
    // connections to NEAR backends, so a model-proxy registry change never makes
    // the live request fail. The fallback only triggers on a genuine
    // request-level failure, which is deterministic to inject with a mock.

    fn fallback_params(model: &str) -> inference_providers::ChatCompletionParams {
        inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: 0,
            model: model.to_string(),
            messages: vec![inference_providers::ChatMessage {
                reasoning_content: None,
                role: inference_providers::MessageRole::User,
                content: Some(serde_json::Value::String("hello".to_string())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: Some(false),
            tools: None,
            max_completion_tokens: None,
            n: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: None,
            seed: None,
            tool_choice: None,
            parallel_tool_calls: None,
            metadata: None,
            store: None,
            stream_options: None,
            service_tier: None,
            modalities: None,
            original_request: None,
            upstream_cache_salt: None,
            raw_body: None,
            extra: std::collections::HashMap::new(),
        }
    }

    /// A retryable NEAR primary failure (upstream 5xx) MUST fall through to the
    /// Chutes (Attested3p) provider within the SAME request — the client sees a
    /// success, not the NEAR error. Also asserts NEAR is attempted first (it's
    /// the primary tier) and that the fallback is immediate (no long backoff
    /// before trying the next tier).
    #[tokio::test]
    async fn near_5xx_falls_back_to_chutes_within_one_request() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        // NEAR primary: always returns a retryable upstream 5xx.
        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "backend overloaded".to_string(),
            is_external: true,
        }))
        .await;

        // Chutes fallback: healthy, returns a recognizable response.
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-chutes-fallback"))
            .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let mut params = fallback_params(&model_id);
        params.request_priority = -2;
        let started = std::time::Instant::now();
        let resp = with_test_budget(pool.chat_completion(params, "test-hash".to_string()))
            .await
            .expect("NEAR 5xx must fall back to Chutes, not fail the client request");
        let elapsed = started.elapsed();

        // NEAR was attempted first (primary tier), not skipped.
        assert!(
            near.last_chat_params().await.is_some(),
            "NEAR (primary) must be attempted before falling back"
        );
        // Chutes actually served the request.
        assert!(
            chutes.last_chat_params().await.is_some(),
            "Chutes must serve the fallback after the NEAR 5xx"
        );
        assert_eq!(near.last_chat_params().await.unwrap().request_priority, -2);
        assert_eq!(
            chutes.last_chat_params().await.unwrap().request_priority,
            -2
        );
        let body = String::from_utf8_lossy(&resp.raw_bytes);
        assert!(
            body.contains("served-by-chutes-fallback"),
            "response must be the Chutes one, got: {body}"
        );
        // Fallback is within the same round (next provider tried immediately) —
        // no client-facing retry/backoff latency.
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "fallback should be immediate, took {elapsed:?}"
        );
    }

    /// A Tinfoil 401/402/403 (our key or billing) is mapped by the provider to a
    /// retryable external 503, so it never short-circuits past Chutes and the
    /// client never sees an upstream auth error. This test injects the 503 the
    /// provider produces; the real status -> 503 mapping is exercised by
    /// `inference_providers::attested::tinfoil::tests::upstream_statuses_map_per_spec`.
    #[tokio::test]
    async fn tinfoil_auth_failure_falls_through_to_chutes() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        let unavailable = || CompletionError::HttpError {
            status_code: 503,
            message: "Tinfoil temporarily unavailable (upstream_auth)".to_string(),
            is_external: true,
        };
        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "backend overloaded".to_string(),
            is_external: true,
        }))
        .await;
        let tinfoil = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Tinfoil),
        );
        tinfoil.set_error_override(Some(unavailable())).await;
        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-chutes"))
            .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    tinfoil.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        // Tinfoil's smaller window sorts it ahead of Chutes (best-fit precedes the
        // Chutes-first source tie-break), so it is attempted first and must fall through.
        pool.set_declared_ctx(&(tinfoil.clone() as Arc<InferenceProviderTrait>), 128_000);
        pool.set_declared_ctx(&(chutes.clone() as Arc<InferenceProviderTrait>), 1_000_000);

        let resp = with_test_budget(
            pool.chat_completion(fallback_params(&model_id), "test-hash".to_string()),
        )
        .await
        .expect("a Tinfoil auth failure must fall through to Chutes");
        assert!(near.last_chat_params().await.is_some());
        assert!(tinfoil.last_chat_params().await.is_some());
        assert!(chutes.last_chat_params().await.is_some());
        assert!(String::from_utf8_lossy(&resp.raw_bytes).contains("served-by-chutes"));
    }

    /// When the NEAR primary AND the Chutes fallback both fail with a retryable
    /// 5xx, the error must SURFACE to the client — the pool must not invent a
    /// false success once every provider is exhausted.
    #[tokio::test]
    async fn all_providers_5xx_surfaces_error() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();
        let err = || CompletionError::HttpError {
            status_code: 503,
            message: "down".to_string(),
            is_external: true,
        };

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(err())).await;
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        chutes.set_error_override(Some(err())).await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let result = with_test_budget(
            pool.chat_completion(fallback_params(&model_id), "test-hash".to_string()),
        )
        .await;
        assert!(
            result.is_err(),
            "all providers failing must surface an error, not a false success"
        );
        // Both tiers were genuinely attempted.
        assert!(near.last_chat_params().await.is_some());
        assert!(chutes.last_chat_params().await.is_some());
    }

    /// A healthy NEAR primary serves the request itself; the Chutes fallback must
    /// NOT be invoked when the primary succeeds (no needless fallback / billing).
    #[tokio::test]
    async fn healthy_near_serves_without_invoking_chutes() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-near-primary"))
            .await;
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let resp = with_test_budget(
            pool.chat_completion(fallback_params(&model_id), "test-hash".to_string()),
        )
        .await
        .expect("healthy NEAR must serve");
        let body = String::from_utf8_lossy(&resp.raw_bytes);
        assert!(
            body.contains("served-by-near-primary"),
            "NEAR must serve, got: {body}"
        );
        assert!(
            chutes.last_chat_params().await.is_none(),
            "Chutes must NOT be invoked when the NEAR primary succeeds"
        );
    }

    /// nearai/cloud-api#797: a NEAR provider that returns a "model not found"
    /// 4xx (OpenAI-compatible engines do this for an unrecognized model id, e.g.
    /// a renamed canonical the backend hasn't picked up) must fall through to the
    /// Chutes fallback — NOT fast-return as a client error. Both 404 and 400
    /// phrasings are exercised.
    #[tokio::test]
    async fn near_model_not_found_falls_back_to_chutes() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        for (status_code, message) in [
            (404u16, "The model `z-ai/glm-5.1` does not exist."),
            (400u16, "The model `z-ai/glm-5.1` does not exist."),
        ] {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let model_id = "z-ai/glm-5.1".to_string();

            let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            near.set_error_override(Some(CompletionError::HttpError {
                status_code,
                message: message.to_string(),
                is_external: true,
            }))
            .await;

            let chutes =
                Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
            chutes
                .when(RequestMatcher::Any)
                .respond_with(ResponseTemplate::new("served-by-chutes-fallback"))
                .await;

            {
                let mut m = pool.provider_mappings.write().await;
                m.model_to_providers.insert(
                    model_id.clone(),
                    vec![
                        near.clone() as Arc<InferenceProviderTrait>,
                        chutes.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }

            let resp = with_test_budget(
                pool.chat_completion(fallback_params(&model_id), "test-hash".to_string()),
            )
            .await
            .unwrap_or_else(|e| {
                panic!("NEAR {status_code} model-not-found must fall back to Chutes, got: {e}")
            });
            assert!(
                near.last_chat_params().await.is_some(),
                "NEAR must be attempted first ({status_code})"
            );
            assert!(
                chutes.last_chat_params().await.is_some(),
                "Chutes must serve after NEAR model-not-found ({status_code})"
            );
            let body = String::from_utf8_lossy(&resp.raw_bytes);
            assert!(
                body.contains("served-by-chutes-fallback"),
                "response must be Chutes's ({status_code}), got: {body}"
            );
        }
    }

    #[test]
    fn context_length_exceeded_matcher_covers_engine_phrasings_only() {
        for (status, msg, expect) in [
            // vLLM/OpenAI-compatible phrasing.
            (400u16, "This model's maximum context length is 262144 tokens.", true),
            // SGLang phrasings.
            (400, "the input (300000 tokens) is longer than the model's context length (262144 tokens)", true),
            (400, "Requested input length 300000 exceeds the maximum allowed", true),
            (400, "max_tokens exceeds the model's context length", true),
            // Same wording on a non-400 must not match (5xx has its own path).
            (503, "maximum context length", false),
            // Unrelated 400s must not match.
            (400, "Invalid value for 'temperature': must be between 0 and 2", false),
            (400, "The model `x` does not exist.", false),
        ] {
            assert_eq!(
                InferenceProviderPool::is_context_length_exceeded_error(status, msg),
                expect,
                "status={status} msg={msg}"
            );
        }
    }

    /// Tiered context routing: a 400 whose body says the input exceeds THIS
    /// backend's context window must fall through to the next provider (a
    /// bigger-window sibling or the Chutes fallback) instead of fast-returning
    /// — an under-estimated long request self-heals. Covers both the vLLM and
    /// SGLang phrasings.
    #[tokio::test]
    async fn near_context_length_400_falls_through_to_bigger_provider() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        for message in [
            "This model's maximum context length is 262144 tokens. However, you requested 300000 tokens. Please reduce the length of the messages or completion.",
            "the input (300000 tokens) is longer than the model's context length (262144 tokens)",
            "Requested input length 300000 exceeds the maximum allowed",
        ] {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let model_id = "z-ai/glm-5.2".to_string();

            let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            base.set_error_override(Some(CompletionError::HttpError {
                status_code: 400,
                message: message.to_string(),
                is_external: true,
            }))
            .await;

            let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            long.when(RequestMatcher::Any)
                .respond_with(ResponseTemplate::new("served-by-long-tier"))
                .await;

            {
                let mut m = pool.provider_mappings.write().await;
                m.model_to_providers.insert(
                    model_id.clone(),
                    vec![
                        base.clone() as Arc<InferenceProviderTrait>,
                        long.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            // The fall-through requires a sibling with a strictly larger
            // DECLARED window — declare the two tiers' capacities.
            {
                let mut states = pool
                    .provider_load_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                states
                    .entry(Arc::as_ptr(&base) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(262_144);
                states
                    .entry(Arc::as_ptr(&long) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(1_048_576);
            }

            let resp = with_test_budget(pool
                .chat_completion(fallback_params(&model_id), "test-hash".to_string()))
                .await
                .unwrap_or_else(|e| {
                    panic!("context-length 400 must fall through to the bigger provider, got: {e} (message: {message})")
                });
            let body = String::from_utf8_lossy(&resp.raw_bytes);
            assert!(
                body.contains("served-by-long-tier"),
                "response must come from the bigger-window sibling, got: {body}"
            );
            // Not a health signal: the base fleet's failure counter must not move.
            let counts = pool
                .provider_failure_counts
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let base_ptr = Arc::as_ptr(&base) as *const () as usize;
            assert_eq!(
                counts.get(&base_ptr).copied().unwrap_or(0),
                0,
                "context-length 400 must not bump the failure counter"
            );
        }
    }

    /// Guard for existing models (e.g. GLM-5.1 + a Chutes fallback with no
    /// declared window): a context-length 400 with NO strictly-larger
    /// declared sibling must keep today's fast-return — no full-payload
    /// re-upload to a fallback that can't fit the request either, and the
    /// engine's actionable error stays the terminal one.
    #[tokio::test]
    async fn context_length_400_without_bigger_sibling_fast_returns() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "zai-org/GLM-5.1-FP8".to_string();

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 202752 tokens.".to_string(),
            is_external: true,
        }))
        .await;
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        // NEAR declares its window; Chutes declares none (unknown ≠ larger).
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&near) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(202_752);
        }

        let result = pool
            .chat_completion(fallback_params(&model_id), "test-hash".to_string())
            .await;
        assert!(result.is_err(), "context-length 400 must propagate");
        assert!(
            chutes.last_chat_params().await.is_none(),
            "no fall-through without a strictly larger declared window"
        );
    }

    /// A context-length 400 falling through from the (too-small) base fleet
    /// must not clobber an earlier RETRYABLE error from the capable tier: a
    /// long request whose 1M tier 503s (queue full) and whose base fleet then
    /// 400s must terminate with the retryable 503 — the request is genuinely
    /// servable once the long tier drains — not a misleading "maximum context
    /// length" client error that would stop the caller from retrying.
    #[tokio::test]
    async fn context_400_fall_through_does_not_clobber_retryable_error() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.2".to_string();

        let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        long.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "queue full".to_string(),
            is_external: true,
        }))
        .await;
        let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 262144 tokens.".to_string(),
            is_external: true,
        }))
        .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    base.clone() as Arc<InferenceProviderTrait>,
                    long.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }

        // ~1.2MB of text → the internally-computed requirement (~360k) puts
        // the request in the long tier: order [long(503), base(400)].
        let mut params = fallback_params(&model_id);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(1_200_000)));

        let err = with_test_budget(pool.chat_completion(params, "test-hash".to_string()))
            .await
            .expect_err("both providers fail");
        assert!(
            base.last_chat_params().await.is_some(),
            "base must have been tried via the fall-through"
        );
        match err {
            CompletionError::HttpError { status_code, .. } => assert_eq!(
                status_code, 503,
                "the capable tier's retryable 503 must be the terminal error, not the base 400"
            ),
            other => panic!("expected the long tier's HttpError(503), got: {other}"),
        }
    }

    /// Best-fit capacity ordering: for a model with two NEAR tiers (262k fleet
    /// + 1M host) and a Chutes fallback, short requests must prefer the small
    /// fleet (the 1M host stays failover), and requests that don't fit 262k
    /// must sort the small fleet last while keeping NEAR-before-Chutes for the
    /// capable tiers.
    #[tokio::test]
    async fn context_capacity_orders_best_fit_within_tier() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "z-ai/glm-5.2".to_string();

        let base: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let long: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let chutes: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model.clone(),
                vec![long.clone(), chutes.clone(), base.clone()],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
            states
                .entry(Arc::as_ptr(&chutes) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }

        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;

        // Short request: base fleet first, long tier as failover, Chutes last.
        let short = pool
            .get_providers_with_fallback(
                &model,
                None,
                &ChatRoutingHints {
                    prefix_hash: None,
                    estimated_tokens: Some(10_000),
                    ..Default::default()
                },
            )
            .await
            .expect("providers");
        assert_eq!(
            short.iter().map(&ptr).collect::<Vec<_>>(),
            vec![ptr(&base), ptr(&long), ptr(&chutes)],
            "short requests: best-fit NEAR first, long tier failover, Chutes last"
        );

        // Long request (doesn't fit 262k): long tier first, Chutes next, base last.
        let long_req = pool
            .get_providers_with_fallback(
                &model,
                None,
                &ChatRoutingHints {
                    prefix_hash: None,
                    estimated_tokens: Some(300_000),
                    ..Default::default()
                },
            )
            .await
            .expect("providers");
        assert_eq!(
            long_req.iter().map(&ptr).collect::<Vec<_>>(),
            vec![ptr(&long), ptr(&chutes), ptr(&base)],
            "long requests: 1M NEAR tier first, capable Chutes fallback, overflowing fleet last"
        );

        // No estimate: pure tier/capacity order, no overflow flags.
        let no_hint = pool
            .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
            .await
            .expect("providers");
        assert_eq!(
            no_hint.iter().map(&ptr).collect::<Vec<_>>(),
            vec![ptr(&base), ptr(&long), ptr(&chutes)],
            "without an estimate the smaller fleet still leads within the NEAR tier"
        );

        // Over-estimate exceeding EVERY window (e.g. inflated heuristic on a
        // ~950k-token request): closest-to-fitting NEAR provider first — the
        // real request may well fit its 1M window — never the guaranteed-400
        // small fleet.
        let oversize = pool
            .get_providers_with_fallback(
                &model,
                None,
                &ChatRoutingHints {
                    prefix_hash: None,
                    estimated_tokens: Some(2_000_000),
                    ..Default::default()
                },
            )
            .await
            .expect("providers");
        assert_eq!(
            oversize.iter().map(&ptr).collect::<Vec<_>>(),
            vec![ptr(&long), ptr(&base), ptr(&chutes)],
            "all-overflow: biggest window first within the NEAR tier"
        );
    }

    /// `get_providers_with_fallback` must NOT prune or reorder candidates
    /// based on `request_priority` — the negative-priority pin (module docs
    /// on `context_routing::pin_near_tier_for_low_priority`) is enforced
    /// per-attempt by the PROVIDER-ATTEMPT RETRY LOOP instead (see
    /// `low_priority_retry_does_not_fall_back_across_near_tiers` and
    /// `low_priority_context_400_still_falls_through_to_larger_near_tier`
    /// below). Pruning here, before the retry loop's `ctx_caps` snapshot is
    /// taken, was review finding 1 on #1117: it silently deleted the
    /// context-length-400 self-heal for every negative-priority request,
    /// because the dropped sibling's declared capacity was no longer visible
    /// to `larger_ctx_sibling_exists`.
    #[tokio::test]
    async fn get_providers_with_fallback_ignores_request_priority() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "z-ai/glm-5.3-flash".to_string();

        let base: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let long: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let chutes: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model.clone(),
                vec![long.clone(), chutes.clone(), base.clone()],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
            states
                .entry(Arc::as_ptr(&chutes) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }

        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;

        // Short request (fits base) and oversized-for-base request (fits
        // only long): both must return the SAME candidate list, in the SAME
        // best-fit order, whether priority is -2 or 0.
        for estimated_tokens in [10_000, 300_000] {
            let mut orders = Vec::new();
            for request_priority in [-2, 0] {
                let providers = pool
                    .get_providers_with_fallback(
                        &model,
                        None,
                        &ChatRoutingHints {
                            request_priority,
                            estimated_tokens: Some(estimated_tokens),
                            ..Default::default()
                        },
                    )
                    .await
                    .expect("providers");
                orders.push(providers.iter().map(&ptr).collect::<Vec<_>>());
            }
            assert_eq!(
                orders[0], orders[1],
                "estimated_tokens={estimated_tokens}: request_priority must not \
                 change get_providers_with_fallback's candidate list or order"
            );
            assert_eq!(
                orders[0].len(),
                3,
                "estimated_tokens={estimated_tokens}: no candidate may be dropped here"
            );
        }
    }

    /// End-to-end: a negative-priority request whose selected (long) NEAR
    /// tier 503s must NOT fall through to the base fleet — the retryable
    /// error surfaces to the client instead of spilling onto the
    /// interactive fleet (the 2026-09-21 incident this change fixes).
    /// Contrasts with `context_400_fall_through_does_not_clobber_retryable_error`
    /// above, which exercises the SAME fixture at the default (>= 0)
    /// priority and asserts the opposite: base IS tried.
    #[tokio::test]
    async fn low_priority_retry_does_not_fall_back_across_near_tiers() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.2".to_string();

        let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        long.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "queue full".to_string(),
            is_external: true,
        }))
        .await;
        let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 262144 tokens.".to_string(),
            is_external: true,
        }))
        .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    base.clone() as Arc<InferenceProviderTrait>,
                    long.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }

        // Same ~1.2MB fixture as the priority-agnostic test above: the
        // internally-computed requirement (~360k) selects the long tier.
        let mut params = fallback_params(&model_id);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(1_200_000)));

        let result = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            params,
            "test-hash".to_string(),
            ChatRoutingHints {
                request_priority: -2,
                ..Default::default()
            },
        ))
        .await;
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("the long tier's 503 must surface, not a base success"),
        };

        assert!(
            long.last_chat_params().await.is_some(),
            "the size-selected (long) tier must still be tried"
        );
        assert!(
            base.last_chat_params().await.is_none(),
            "negative priority: the base tier must NEVER be tried as a fallback"
        );
        match err {
            CompletionError::HttpError { status_code, .. } => {
                assert_eq!(
                    status_code, 503,
                    "the long tier's retryable error must surface"
                )
            }
            other => panic!("expected the long tier's HttpError(503), got: {other}"),
        }
    }

    /// Regression test for review finding 1 on #1117: the negative-priority
    /// pin must block only the RETRYABLE-error spill between NEAR tiers
    /// (previous test), never the existing context-length-400 self-heal. A
    /// request whose ESTIMATE fits the pinned (base) tier but whose ACTUAL
    /// size does not — a byte-heuristic under-estimate — must still fall through to the
    /// larger declared NEAR sibling, exactly as it would at priority >= 0
    /// (`context_400_fall_through_does_not_clobber_retryable_error` above).
    #[tokio::test]
    async fn low_priority_context_400_still_falls_through_to_larger_near_tier() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.2".to_string();

        let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 262144 tokens.".to_string(),
            is_external: true,
        }))
        .await;
        // No error override: the long tier serves successfully.
        let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    base.clone() as Arc<InferenceProviderTrait>,
                    long.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }
        pool.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Arc::as_ptr(&base) as *const () as usize, 10);

        // ~833KB of text -> internally-computed requirement is ~250k,
        // comfortably inside base's 262144 window, so the pin selects base —
        // but base still 400s on the actual (under-estimated) request.
        let mut params = fallback_params(&model_id);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(833_334)));

        let result = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            params,
            "test-hash".to_string(),
            ChatRoutingHints {
                request_priority: -2,
                ..Default::default()
            },
        ))
        .await;

        match result {
            Ok(_) => {}
            Err(e) => panic!(
                "the long provider must be attempted and serve the \
                 context-400 fall-through, got error: {e}"
            ),
        }
        assert!(
            base.last_chat_params().await.is_some(),
            "the pinned (base) tier must still be tried first"
        );
        assert!(
            long.last_chat_params().await.is_some(),
            "the larger declared NEAR sibling must be tried after the pinned \
             tier's context-length 400, even at negative priority"
        );
    }

    #[tokio::test]
    async fn low_priority_model_not_found_can_fall_through_to_other_near_tier() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.2".to_string();
        let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 404,
            message: "model not found".to_string(),
            is_external: true,
        }))
        .await;
        let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    base.clone() as Arc<InferenceProviderTrait>,
                    long.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&base) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }
        let mut params = fallback_params(&model_id);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(833_334)));
        let result = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            params,
            "test-hash".to_string(),
            ChatRoutingHints {
                request_priority: -2,
                ..Default::default()
            },
        ))
        .await;
        if let Err(error) = result {
            panic!("model-not-found fall-through should reach the other NEAR tier: {error}");
        }
        assert!(base.last_chat_params().await.is_some());
        assert!(long.last_chat_params().await.is_some());
    }

    #[tokio::test]
    async fn low_priority_context_400_survives_same_tier_retryable_failure() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.2".to_string();
        let base_rejects = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base_rejects
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 400,
                message: "This model's maximum context length is 262144 tokens.".to_string(),
                is_external: true,
            }))
            .await;
        let base_busy = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        base_busy
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "queue full".to_string(),
                is_external: true,
            }))
            .await;
        let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    base_rejects.clone() as Arc<InferenceProviderTrait>,
                    base_busy.clone() as Arc<InferenceProviderTrait>,
                    long.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for provider in [&base_rejects, &base_busy] {
                states
                    .entry(Arc::as_ptr(provider) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(262_144);
            }
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }
        pool.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Arc::as_ptr(&base_busy) as *const () as usize, 10);

        let mut params = fallback_params(&model_id);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(833_334)));
        let result = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            params,
            "test-hash".to_string(),
            ChatRoutingHints {
                request_priority: -2,
                ..Default::default()
            },
        ))
        .await;
        if let Err(error) = result {
            panic!("context fall-through should survive a busy same-tier provider: {error}");
        }
        assert!(base_rejects.last_chat_params().await.is_some());
        assert!(base_busy.last_chat_params().await.is_some());
        assert!(long.last_chat_params().await.is_some());
    }

    /// The requirement refinement only activates for models whose providers
    /// declare ≥2 distinct capacities — for every other model the hint is
    /// left exactly as the caller set it (byte-identical routing). For
    /// multi-tier models the hint becomes
    /// ceil(countable × safety_factor) + overhead (never `max_tokens`),
    /// computed from the request itself (whatever the incoming hint was).
    #[tokio::test]
    async fn refine_context_requirement_gates_on_multi_capacity() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model = "z-ai/glm-5.2".to_string();

        let base: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        let long: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers
                .insert(model.clone(), vec![base.clone(), long.clone()]);
        }

        // 400k bytes of text → countable = 100_000 tokens; 1 message → 4
        // tokens overhead; max_tokens 8_000 is ignored.
        let mut params = fallback_params(&model);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(400_000)));
        params.max_tokens = Some(8_000);

        // Homogeneous capacities: refinement must leave the hint untouched
        // (both the None non-streaming form and a caller-set estimate).
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for p in [&base, &long] {
                states
                    .entry(Arc::as_ptr(p) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(262_144);
            }
        }
        let mut hints = ChatRoutingHints::default();
        pool.refine_context_requirement(&model, &params, &mut hints)
            .await;
        assert_eq!(
            hints.estimated_tokens, None,
            "single-capacity model: hint must stay untouched"
        );

        // Heterogeneous capacities: requirement computed from the request.
        {
            let mut states = pool
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            states
                .entry(Arc::as_ptr(&long) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(1_048_576);
        }
        let mut hints = ChatRoutingHints::default();
        pool.refine_context_requirement(&model, &params, &mut hints)
            .await;
        assert_eq!(
            hints.estimated_tokens,
            Some((100_000f64 * context_routing::safety_factor()).ceil() as u32 + 4),
            "multi-capacity model: requirement = ceil(countable × factor) + overhead"
        );
    }

    // ==================== Tier ranks above latency (spec §3.8) ====================

    impl InferenceProviderPool {
        /// Seed a warmed-up TTFT EWMA for `p`.
        fn seed_ttft(&self, p: &Arc<InferenceProviderTrait>, ewma_ms: f64) {
            let mut states = self
                .provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let s = states
                .entry(Arc::as_ptr(p) as *const () as usize)
                .or_default();
            s.ttft_samples = TTFT_WARMUP_SAMPLES;
            s.ttft_ewma_ms = ewma_ms;
        }

        /// Seed a consecutive-failure count for `p`.
        fn seed_failures(&self, p: &Arc<InferenceProviderTrait>, failures: u32) {
            self.provider_failure_counts
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(Arc::as_ptr(p) as *const () as usize, failures);
        }

        /// Declare a context window for `p`.
        fn set_declared_ctx(&self, p: &Arc<InferenceProviderTrait>, ctx: u32) {
            self.provider_load_state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .entry(Arc::as_ptr(p) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(ctx);
        }
    }

    /// A pool serving `model` from the given (tier, declared ctx) providers,
    /// registered in order.
    async fn tiered_pool(
        model: &str,
        specs: &[(inference_providers::ProviderTier, Option<u32>)],
    ) -> (
        InferenceProviderPool,
        Vec<Arc<inference_providers::mock::MockProvider>>,
    ) {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let providers: Vec<Arc<MockProvider>> = specs
            .iter()
            .map(|(tier, _)| Arc::new(MockProvider::new_accept_all().with_tier(*tier)))
            .collect();
        let as_trait: Vec<Arc<InferenceProviderTrait>> = providers
            .iter()
            .map(|p| p.clone() as Arc<InferenceProviderTrait>)
            .collect();
        pool.provider_mappings
            .write()
            .await
            .model_to_providers
            .insert(model.to_string(), as_trait.clone());
        for (p, (_, ctx)) in as_trait.iter().zip(specs) {
            if let Some(ctx) = ctx {
                pool.set_declared_ctx(p, *ctx);
            }
        }
        (pool, providers)
    }

    fn as_trait(p: &Arc<inference_providers::mock::MockProvider>) -> Arc<InferenceProviderTrait> {
        p.clone() as Arc<InferenceProviderTrait>
    }

    async fn pool_with_near_and_chutes(
        model: &str,
    ) -> (
        InferenceProviderPool,
        Arc<InferenceProviderTrait>,
        Arc<InferenceProviderTrait>,
    ) {
        use inference_providers::ProviderTier::{Attested3p, Near};
        let (pool, p) = tiered_pool(model, &[(Near, None), (Attested3p, None)]).await;
        (pool, as_trait(&p[0]), as_trait(&p[1]))
    }

    async fn pool_with_near_and_two_backups(
        model: &str,
        ctx1: Option<u32>,
        ctx2: Option<u32>,
    ) -> (
        InferenceProviderPool,
        Arc<InferenceProviderTrait>,
        Arc<InferenceProviderTrait>,
        Arc<InferenceProviderTrait>,
    ) {
        use inference_providers::ProviderTier::{Attested3p, Near};
        let (pool, p) = tiered_pool(
            model,
            &[(Near, None), (Attested3p, ctx1), (Attested3p, ctx2)],
        )
        .await;
        (pool, as_trait(&p[0]), as_trait(&p[1]), as_trait(&p[2]))
    }

    #[tokio::test]
    async fn latency_demoted_near_still_precedes_healthy_attested_3p() {
        use inference_providers::ProviderTier::{Attested3p, Near};
        // Slow NEAR registered FIRST so registration order contradicts the
        // expected order: only latency demotion can put near_fast ahead.
        let (pool, p) =
            tiered_pool("m-lat-1", &[(Near, None), (Near, None), (Attested3p, None)]).await;
        let (near_slow, near_fast, chutes) = (as_trait(&p[0]), as_trait(&p[1]), as_trait(&p[2]));
        // near_slow is latency-demoted within NEAR (3000 > 2*200 && > 500).
        pool.seed_ttft(&near_fast, 200.0);
        pool.seed_ttft(&near_slow, 3000.0);
        pool.seed_ttft(&chutes, 100.0);
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-lat-1", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert_eq!(order.len(), 3);
            assert!(Arc::ptr_eq(&order[0], &near_fast));
            assert!(
                Arc::ptr_eq(&order[1], &near_slow),
                "latency-demoted NEAR must still precede a healthy 3P"
            );
            assert!(Arc::ptr_eq(&order[2], &chutes));
        }
    }

    #[tokio::test]
    async fn slow_near_replica_still_demoted_behind_fast_near_sibling() {
        use inference_providers::ProviderTier::Near;
        // Slow replica registered first (see test above).
        let (pool, p) = tiered_pool("m-lat-2", &[(Near, None), (Near, None)]).await;
        let (near_slow, near_fast) = (as_trait(&p[0]), as_trait(&p[1]));
        pool.seed_ttft(&near_fast, 200.0);
        pool.seed_ttft(&near_slow, 3000.0);
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-lat-2", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert_eq!(order.len(), 2);
            assert!(Arc::ptr_eq(&order[0], &near_fast));
            assert!(Arc::ptr_eq(&order[1], &near_slow));
        }
    }

    #[tokio::test]
    async fn latency_cold_tier_never_demoted() {
        use inference_providers::ProviderTier::{Attested3p, Near};
        // (a) A warmed NEAR next to a cold NEAR (no samples): the warmed one is
        // its own tier minimum, so nothing is demoted and the pair keeps
        // rotating (both appear first across calls).
        let (pool, p) = tiered_pool("m-cold-a", &[(Near, None), (Near, None)]).await;
        let warm = as_trait(&p[0]);
        pool.seed_ttft(&warm, 3000.0);
        let mut leaders = Vec::new();
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-cold-a", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            leaders.push(Arc::ptr_eq(&order[0], &warm));
        }
        assert!(
            leaders.contains(&true) && leaders.contains(&false),
            "warm and cold NEAR must stay tied and rotate, got {leaders:?}"
        );

        // (b) A warmed NEAR next to a cold Attested3p: NEAR stays first.
        let (pool, p) = tiered_pool("m-cold-b", &[(Attested3p, None), (Near, None)]).await;
        let (cold_3p, warm_near) = (as_trait(&p[0]), as_trait(&p[1]));
        pool.seed_ttft(&warm_near, 3000.0);
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-cold-b", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[0], &warm_near));
            assert!(Arc::ptr_eq(&order[1], &cold_3p));
        }
    }

    #[tokio::test]
    async fn fast_3p_does_not_latency_demote_near_baseline_is_per_tier() {
        use inference_providers::ProviderTier::{Attested3p, Near};
        // Slow NEAR (3000ms) registered before a faster NEAR (700ms), plus a
        // 100ms backup. With a GLOBAL baseline (100ms) both NEAR providers are
        // latency-demoted, tie, and rotate. With a per-tier baseline (700ms)
        // only the 3000ms one is demoted, so the 700ms NEAR leads every call.
        let (pool, p) =
            tiered_pool("m-lat-3", &[(Near, None), (Near, None), (Attested3p, None)]).await;
        let (near_slow, near_mid, chutes) = (as_trait(&p[0]), as_trait(&p[1]), as_trait(&p[2]));
        pool.seed_ttft(&near_slow, 3000.0);
        pool.seed_ttft(&near_mid, 700.0);
        pool.seed_ttft(&chutes, 100.0);
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-lat-3", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert_eq!(order.len(), 3);
            assert!(Arc::ptr_eq(&order[0], &near_mid));
            assert!(Arc::ptr_eq(&order[1], &near_slow));
            assert!(Arc::ptr_eq(&order[2], &chutes));
        }
    }

    /// End-to-end through the retry loop: a latency-demoted-looking NEAR
    /// (slow, but the only NEAR) must serve the request, not a faster
    /// Attested3p backup, and the result must not be attributed as fallback.
    #[tokio::test]
    async fn chat_completion_keeps_slow_near_ahead_of_attested_backup() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "m-e2e-slow-near".to_string();
        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        let backup = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        let near_dyn = as_trait(&near);
        let backup_dyn = as_trait(&backup);
        pool.register_provider(model_id.clone(), near_dyn.clone())
            .await;
        pool.register_pinned_secondary_provider(model_id.clone(), backup_dyn.clone(), None)
            .await;
        pool.seed_ttft(&near_dyn, 3000.0);
        pool.seed_ttft(&backup_dyn, 100.0);

        let served = with_test_budget(pool.chat_completion_stream_with_attribution(
            fallback_params(&model_id),
            "slow-near".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("slow NEAR must still serve");
        assert!(near.last_chat_params().await.is_some());
        assert!(
            backup.last_chat_params().await.is_none(),
            "faster attested backup must not serve while NEAR is available"
        );
        assert!(!served.provider_attribution.served_via_fallback);
    }

    #[tokio::test]
    async fn hard_demoted_near_lets_3p_lead() {
        let (pool, near, chutes) = pool_with_near_and_chutes("m-lat-4").await;
        pool.seed_failures(&near, 10); // MAX_CONSECUTIVE_FAILURES
        let order = pool
            .get_providers_with_fallback("m-lat-4", None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert_eq!(order.len(), 2);
        assert!(Arc::ptr_eq(&order[0], &chutes));
        assert!(Arc::ptr_eq(&order[1], &near));
    }

    #[tokio::test]
    async fn equal_window_backups_keep_registration_order_behind_near() {
        let (pool, near, b1, b2) =
            pool_with_near_and_two_backups("m-tie", Some(262_144), Some(262_144)).await;
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-tie", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[0], &near));
            assert!(Arc::ptr_eq(&order[1], &b1));
            assert!(Arc::ptr_eq(&order[2], &b2));
        }
    }

    #[tokio::test]
    async fn distinct_backup_windows_route_oversized_to_fitting_backup() {
        let (pool, near, b1, b2) =
            pool_with_near_and_two_backups("m-ref", Some(262_144), Some(1_048_576)).await;
        pool.set_declared_ctx(&near, 131_072);
        let hints = ChatRoutingHints {
            estimated_tokens: Some(500_000),
            ..Default::default()
        };
        let order = pool
            .get_providers_with_fallback("m-ref", None, &hints)
            .await
            .unwrap();
        assert_eq!(order.len(), 3);
        assert!(Arc::ptr_eq(&order[0], &b2));
        assert!(Arc::ptr_eq(&order[1], &near));
        assert!(Arc::ptr_eq(&order[2], &b1));
    }

    /// A pool serving `model` from NEAR mock providers with the given
    /// declared capacities, in that registration order.
    async fn capacity_pool(
        model: &str,
        caps: &[u32],
    ) -> (
        InferenceProviderPool,
        Vec<Arc<inference_providers::mock::MockProvider>>,
    ) {
        let specs: Vec<_> = caps
            .iter()
            .map(|c| (inference_providers::ProviderTier::Near, Some(*c)))
            .collect();
        tiered_pool(model, &specs).await
    }

    /// `fallback_params` with `bytes` of text (countable = bytes / 4).
    fn sized_params(model: &str, bytes: usize) -> inference_providers::ChatCompletionParams {
        let mut params = fallback_params(model);
        params.messages[0].content = Some(serde_json::Value::String("a".repeat(bytes)));
        params
    }

    /// The expected prompt tokens of `sized_params` (one message: 4 tokens
    /// of template overhead).
    fn heuristic_requirement(bytes: usize) -> u64 {
        ((bytes / 4) as f64 * context_routing::safety_factor()).ceil() as u64 + 4
    }

    async fn served_placement(
        provider: &inference_providers::mock::MockProvider,
    ) -> inference_providers::PlacementContext {
        provider
            .last_chat_params()
            .await
            .expect("provider was called")
            .placement
    }

    #[tokio::test]
    async fn pool_sets_placement_context_for_two_tier_model() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
        let (base, long) = (&providers[0], &providers[1]);

        // Short: fits the base tier, so it is not heavy.
        let mut short = sized_params(model, 4_000);
        short.max_tokens = Some(2_000);
        let _stream = with_test_budget(pool.chat_completion_stream(
            short,
            "h1".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("served");
        let ctx = served_placement(base).await;
        assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(4_000)));
        assert!(!ctx.prefill_heavy);

        // Heavy iff the prompt > base_capacity: 400k bytes → ~120k tokens of
        // input, over the 100k base window.
        let mut heavy = sized_params(model, 400_000);
        heavy.max_tokens = Some(8_000);
        let _stream = with_test_budget(pool.chat_completion_stream(
            heavy,
            "h2".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("served");
        let ctx = served_placement(long).await;
        let prompt = heuristic_requirement(400_000);
        assert_eq!(ctx.prompt_tokens, Some(prompt));
        assert!(prompt > 100_000);
        assert!(ctx.prefill_heavy);
    }

    #[tokio::test]
    async fn single_tier_model_is_never_heavy() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, providers) = capacity_pool(model, &[100_000]).await;

        // Oversized for the only tier: still sized, never heavy.
        let _stream = with_test_budget(pool.chat_completion_stream(
            sized_params(model, 600_000),
            "h".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("served");
        let ctx = served_placement(&providers[0]).await;
        assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(600_000)));
        assert!(!ctx.prefill_heavy);
    }

    /// Output length never enters routing: a short prompt with a huge
    /// `max_tokens` stays on the base tier, and is not prefill-heavy.
    #[tokio::test]
    async fn max_tokens_does_not_change_tier() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
        let (base, long) = (&providers[0], &providers[1]);

        let mut params = sized_params(model, 4_000);
        params.max_tokens = Some(900_000);
        params.max_completion_tokens = Some(900_000);
        let mut hints = ChatRoutingHints::default();
        pool.apply_context_routing(model, &mut params, &mut hints)
            .await;
        let prompt = heuristic_requirement(4_000);
        assert_eq!(hints.estimated_tokens.map(u64::from), Some(prompt));
        assert_eq!(params.placement.prompt_tokens, Some(prompt));
        assert!(!params.placement.prefill_heavy);

        let _stream = with_test_budget(pool.chat_completion_stream(
            params,
            "h".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("served");
        assert!(
            base.last_chat_params().await.is_some(),
            "a short prompt sorts base first"
        );
        assert!(
            long.last_chat_params().await.is_none(),
            "max_tokens must not push a short prompt to the long tier"
        );
    }

    /// Routing never asks a backend for a token count (the trait has no such
    /// method): a prompt right at the base capacity is sized by the byte
    /// estimate alone, with no band or factor switch around the boundary.
    #[tokio::test]
    async fn routing_never_calls_count_tokens() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, _providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
        for bytes in [280_000usize, 330_000, 400_000] {
            let mut params = sized_params(model, bytes);
            let mut hints = ChatRoutingHints::default();
            pool.apply_context_routing(model, &mut params, &mut hints)
                .await;
            let prompt = heuristic_requirement(bytes);
            assert_eq!(hints.estimated_tokens.map(u64::from), Some(prompt));
            assert_eq!(params.placement.prompt_tokens, Some(prompt));
            assert_eq!(params.placement.prefill_heavy, prompt > 100_000);
        }
    }

    /// Every model gets its placement context: there is no allow-list.
    #[tokio::test]
    async fn any_model_gets_placement_context() {
        let model = "acme/any-new-model";
        let (pool, providers) = capacity_pool(model, &[262_144, 1_048_576]).await;

        let _stream = with_test_budget(pool.chat_completion_stream(
            sized_params(model, 1_200_000),
            "h".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("served");
        let ctx = served_placement(&providers[1]).await;
        assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(1_200_000)));
        assert!(ctx.prefill_heavy);
    }

    #[tokio::test]
    async fn non_streaming_path_sets_placement_context() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, providers) = capacity_pool(model, &[100_000, 1_048_576]).await;

        let mut params = sized_params(model, 400_000);
        // The service's affinity survives the pool's context.
        params.placement.affinity = Some(placement::affinity::AffinityKey::from_bytes([1; 16]));
        params.placement.affinity_source = placement::decision::AffinitySource::Header;
        with_test_budget(pool.chat_completion(params, "h".to_string()))
            .await
            .expect("served");
        let ctx = served_placement(&providers[1]).await;
        assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(400_000)));
        assert!(ctx.prefill_heavy);
        assert!(ctx.affinity.is_some());
        assert_eq!(
            ctx.affinity_source,
            placement::decision::AffinitySource::Header
        );
    }

    /// An attested fallback with a smaller declared window than the NEAR
    /// base must not lower the heavy boundary: heavy is decided on the NEAR
    /// tiers' capacities, the same set that decides each Fleet's tier.
    #[tokio::test]
    async fn fallback_capacity_does_not_skew_heavy() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let model = "z-ai/glm-5.3-flash";
        let (pool, _providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        pool.provider_mappings
            .write()
            .await
            .model_to_providers
            .get_mut(model)
            .unwrap()
            .push(fallback.clone() as Arc<InferenceProviderTrait>);
        pool.provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(Arc::as_ptr(&fallback) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(50_000);

        // ~72k tokens: over the fallback's 50k, within the NEAR base's 100k.
        let mut params = sized_params(model, 240_000);
        let mut hints = ChatRoutingHints::default();
        pool.apply_context_routing(model, &mut params, &mut hints)
            .await;
        let prompt = params.placement.prompt_tokens.expect("sized");
        assert!(prompt > 50_000 && prompt <= 100_000, "{prompt}");
        assert!(!params.placement.prefill_heavy);
    }

    /// Refine and placement share one formula: the tier sort's requirement
    /// is the placement context's `prompt_tokens`.
    #[tokio::test]
    async fn refine_and_placement_share_one_requirement() {
        let model = "z-ai/glm-5.3-flash";
        let (pool, _providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
        let mut params = sized_params(model, 400_000);
        params.max_completion_tokens = Some(3_000);
        let mut hints = ChatRoutingHints::default();
        pool.apply_context_routing(model, &mut params, &mut hints)
            .await;
        assert_eq!(
            hints.estimated_tokens.map(u64::from),
            params.placement.prompt_tokens
        );
    }

    #[test]
    fn base_capacity_is_the_smallest_of_two_or_more_declared() {
        use context_routing::base_capacity;
        assert_eq!(base_capacity([]), None);
        assert_eq!(base_capacity([Some(100_000)]), None);
        assert_eq!(base_capacity([Some(100_000), Some(100_000), None]), None);
        assert_eq!(
            base_capacity([None, Some(1_048_576), Some(100_000)]),
            Some(100_000)
        );
        assert_eq!(
            base_capacity([Some(262_144), Some(100_000), Some(1_048_576)]),
            Some(100_000)
        );
    }

    /// `register_pinned_secondary_provider` records the declared context
    /// window (CHUTES_MODELS `@<n>` suffix) so capacity ordering sees it.
    #[tokio::test]
    async fn pinned_secondary_provider_records_declared_capacity() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let chutes: Arc<InferenceProviderTrait> =
            Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p));
        pool.register_pinned_secondary_provider(
            "z-ai/glm-5.2".to_string(),
            chutes.clone(),
            Some(1_048_576),
        )
        .await;

        let states = pool
            .provider_load_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let cap = states
            .get(&(Arc::as_ptr(&chutes) as *const () as usize))
            .and_then(|s| s.max_context_tokens);
        assert_eq!(cap, Some(1_048_576));
    }

    /// Guard against over-reaching the #797 fix: a GENUINE client 4xx (bad
    /// params, not model-not-found) must still fast-return without trying the
    /// fallback — retrying an invalid request on Chutes would only waste it.
    #[tokio::test]
    async fn genuine_client_4xx_does_not_fall_back() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        // NOTE: deliberately NOT a context-length message — those now fall
        // through to a bigger-window sibling (see
        // `near_context_length_400_falls_through_to_bigger_provider`).
        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "Invalid value for 'temperature': must be between 0 and 2".to_string(),
            is_external: true,
        }))
        .await;
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let result = pool
            .chat_completion(fallback_params(&model_id), "test-hash".to_string())
            .await;
        assert!(result.is_err(), "a genuine client 4xx must propagate");
        assert!(
            chutes.last_chat_params().await.is_none(),
            "Chutes must NOT be tried for a genuine client 4xx"
        );
    }

    /// Observability: the pool emits `cloud_api.provider.requests` tagged with the
    /// serving tier and a `fallback` flag, so dashboards can see Chutes-served
    /// traffic and the NEAR→fallback rate. A NEAR-5xx→Chutes request must record
    /// `provider_tier:attested_3p, fallback:true`; a healthy NEAR primary must
    /// record `provider_tier:near, fallback:false`.
    #[tokio::test]
    async fn provider_requests_metric_tags_tier_and_fallback() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
        use crate::metrics::consts::METRIC_PROVIDER_REQUESTS;
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        // Helper: run one request through a pool wired with capturing metrics and
        // return the recorded provider-requests tag sets.
        async fn served_tags(near_fails: bool) -> Vec<Vec<String>> {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let metrics = Arc::new(CapturingMetricsService::new());
            pool.set_metrics_service(metrics.clone());
            let model_id = "z-ai/glm-5.1".to_string();

            let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            if near_fails {
                near.set_error_override(Some(CompletionError::HttpError {
                    status_code: 503,
                    message: "overloaded".to_string(),
                    is_external: true,
                }))
                .await;
            } else {
                near.when(RequestMatcher::Any)
                    .respond_with(ResponseTemplate::new("near"))
                    .await;
            }
            let chutes =
                Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
            chutes
                .when(RequestMatcher::Any)
                .respond_with(ResponseTemplate::new("chutes"))
                .await;
            {
                let mut m = pool.provider_mappings.write().await;
                m.model_to_providers.insert(
                    model_id.clone(),
                    vec![
                        near.clone() as Arc<InferenceProviderTrait>,
                        chutes.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            with_test_budget(pool.chat_completion(fallback_params(&model_id), "h".to_string()))
                .await
                .expect("served");

            metrics
                .get_metrics()
                .into_iter()
                .filter(|m| m.name == METRIC_PROVIDER_REQUESTS)
                .inspect(|m| assert!(matches!(m.value, MetricValue::Count(1))))
                .map(|m| m.tags)
                .collect()
        }

        let fb = served_tags(true).await;
        assert_eq!(fb.len(), 1, "exactly one provider-requests metric");
        assert_eq!(
            fb[0],
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:attested_3p".to_string(),
                "fallback:true".to_string(),
                "operation:chat_completion".to_string(),
                // No declared capacities and no size constraint in this setup.
                "provider_ctx:unbounded".to_string(),
                "context_tier:default".to_string(),
            ]
        );

        let primary = served_tags(false).await;
        assert_eq!(primary.len(), 1, "exactly one provider-requests metric");
        assert_eq!(
            primary[0],
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "provider_ctx:unbounded".to_string(),
                "context_tier:default".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn provider_attempts_metric_records_success_attempt() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
        use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        near.when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("near-success"))
            .await;

        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![near.clone() as Arc<InferenceProviderTrait>],
            );
        }

        with_test_budget(pool.chat_completion(fallback_params(&model_id), "h".to_string()))
            .await
            .expect("NEAR primary should serve");

        let attempt_metrics: Vec<_> = metrics
            .get_metrics()
            .into_iter()
            .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
            .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
            .collect();
        assert_eq!(
            attempt_metrics.len(),
            1,
            "exactly one provider-attempt metric"
        );
        assert_eq!(
            attempt_metrics[0].tags,
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "provider_type:vllm".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:success".to_string(),
                "retry_decision:none".to_string(),
                "retry_round:0".to_string(),
                "attempt_index:1".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn provider_attempts_metric_records_failed_retry_and_chutes_success() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
        use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "overloaded".to_string(),
            is_external: true,
        }))
        .await;

        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("chutes-success"))
            .await;

        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        with_test_budget(pool.chat_completion(fallback_params(&model_id), "h".to_string()))
            .await
            .expect("Chutes fallback should serve after retryable NEAR failure");

        let attempt_metrics: Vec<_> = metrics
            .get_metrics()
            .into_iter()
            .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
            .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
            .collect();
        assert_eq!(
            attempt_metrics.len(),
            2,
            "exactly two provider-attempt metrics"
        );
        assert_eq!(
            attempt_metrics[0].tags,
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "provider_type:vllm".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:failed".to_string(),
                "retry_decision:retryable_http_5xx".to_string(),
                "retry_round:0".to_string(),
                "attempt_index:1".to_string(),
            ]
        );
        assert_eq!(
            attempt_metrics[1].tags,
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:attested_3p".to_string(),
                "provider_type:chutes".to_string(),
                "fallback:true".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:success".to_string(),
                "retry_decision:none".to_string(),
                "retry_round:0".to_string(),
                "attempt_index:2".to_string(),
            ]
        );
        assert!(
            !attempt_metrics
                .iter()
                .flat_map(|metric| metric.tags.iter())
                .any(|tag| tag.contains("overloaded")),
            "provider-attempt metric tags must not include raw provider errors: {attempt_metrics:?}"
        );
    }

    /// An admitted request reaches only the providers its route allows: a provider whose type
    /// a candidate names, and a registered fallback only when the route allows fallback, on
    /// every path. A pinned (ephemeral) request whose route names no NEAR type is refused
    /// before any key discovery.
    #[tokio::test]
    async fn an_admitted_request_is_dispatched_only_to_providers_its_route_allows() {
        use crate::usage_sink::test_support::{facts, install_sink};
        use cloud_platform_events::registry::Tier;
        use cloud_platform_events::ServedProviderType as Ty;
        use inference_providers::{MockProvider, ProviderSource};

        let _installed = install_sink(1);
        let model = "test-model";
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(inference_providers::ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        pool.register_provider(model.to_string(), near).await;
        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(inference_providers::ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        pool.register_pinned_secondary_provider(model.to_string(), chutes, None)
            .await;
        let admitted = |types: &[Ty], fallback: bool| {
            let mut facts = facts(types.len() as u32, 0, Tier::Headroom);
            facts.allowed.dispatch.fallback_enabled = fallback;
            for (candidate, ty) in facts.allowed.route.iter_mut().zip(types) {
                candidate.provider_type = *ty;
            }
            crate::usage_sink::request_usage(facts)
        };
        let sources = |types: &'static [Ty], fallback: bool| {
            let pool = &pool;
            async move {
                crate::usage_sink::with_request_usage(
                    admitted(types, fallback),
                    pool.get_providers_with_fallback(model, None, &ChatRoutingHints::default()),
                )
                .await
                .unwrap_or_default()
                .iter()
                .map(|p| p.provider_source())
                .collect::<Vec<_>>()
            }
        };

        // No fallback flag: the registered fallback is left out, whatever the route's length.
        assert_eq!(
            sources(&[Ty::Vllm], false).await,
            vec![ProviderSource::Vllm]
        );
        let mut two = sources(&[Ty::Vllm, Ty::External], false).await;
        two.sort_by_key(|s| s.as_str());
        assert_eq!(two, vec![ProviderSource::Vllm]);
        // Fallback allowed: the registered fallback joins the fleet the route names.
        let mut both = sources(&[Ty::Vllm], true).await;
        both.sort_by_key(|s| s.as_str());
        assert_eq!(both, vec![ProviderSource::Chutes, ProviderSource::Vllm]);
        // A route that names no candidate of the fleet's type: nothing is dispatched.
        assert!(sources(&[Ty::External], false).await.is_empty());

        let pinned = crate::usage_sink::with_request_usage(
            admitted(&[Ty::External], true),
            pool.resolve_ephemeral_provider(
                model,
                Some(&"ab".repeat(32)),
                &ChatRoutingHints::default(),
            ),
        )
        .await;
        assert!(matches!(
            pinned,
            Err(CompletionError::HttpError {
                status_code: 400,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn ephemeral_model_without_near_provider_is_a_bad_request() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let result = pool
            .resolve_ephemeral_provider(
                "test-model",
                Some(&"ab".repeat(32)),
                &ChatRoutingHints::default(),
            )
            .await;

        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 400,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn ephemeral_inference_records_one_provider_attempt() {
        use crate::metrics::capturing::CapturingMetricsService;
        use crate::metrics::consts::{METRIC_PROVIDER_ATTEMPTS, METRIC_PROVIDER_REQUESTS};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let backend = MockServer::start().await;
        let model = "test-model";
        let key = "ab".repeat(32);
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "key_mode": "ephemeral",
                "model_name": model,
                "signing_algo": "ed25519",
                "signing_public_key": key,
            })))
            .expect(2)
            .mount(&backend)
            .await;

        for fail in [false, true] {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let metrics = Arc::new(CapturingMetricsService::new());
            pool.set_metrics_service(metrics.clone());
            let provider = Arc::new(nearai::Provider::new(nearai::Config::new(
                backend.uri(),
                None,
                Some(2),
            )));
            pool.provider_mappings
                .write()
                .await
                .model_to_providers
                .insert(model.to_string(), vec![provider]);
            let dispatches = AtomicUsize::new(0);

            let result = with_test_budget(pool.retry_with_fallback_inner(
                model,
                BudgetOperation::Chat,
                Some(&key),
                true,
                true,
                true,
                &ChatRoutingHints::default(),
                |_| {
                    dispatches.fetch_add(1, Ordering::Relaxed);
                    std::future::ready(if fail {
                        Err(CompletionError::HttpError {
                            status_code: 503,
                            message: "temporarily unavailable".into(),
                            is_external: false,
                        })
                    } else {
                        Ok(())
                    })
                },
            ))
            .await;

            assert_eq!(result.is_err(), fail);
            assert_eq!(dispatches.load(Ordering::Relaxed), 1);
            let captured = metrics.get_metrics();
            let attempts: Vec<_> = captured
                .iter()
                .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
                .collect();
            assert_eq!(attempts.len(), 1);
            let outcome = if fail {
                "attempt_result:short_circuited"
            } else {
                "attempt_result:success"
            };
            assert!(attempts[0].tags.iter().any(|tag| tag == outcome));
            assert_eq!(
                captured
                    .iter()
                    .filter(|metric| metric.name == METRIC_PROVIDER_REQUESTS)
                    .count(),
                usize::from(!fail)
            );
        }
        backend.verify().await;
    }

    #[tokio::test]
    async fn provider_attempts_metric_records_all_failed_retries() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
        use crate::metrics::consts::{METRIC_PROVIDER_ATTEMPTS, METRIC_PROVIDER_REQUESTS};
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "near overloaded".to_string(),
            is_external: true,
        }))
        .await;

        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "chutes overloaded".to_string(),
                is_external: true,
            }))
            .await;

        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let result =
            with_test_budget(pool.chat_completion(fallback_params(&model_id), "h".to_string()))
                .await;

        assert!(
            result.is_err(),
            "all providers failing must return an error"
        );
        let captured_metrics = metrics.get_metrics();
        let attempt_metrics: Vec<_> = captured_metrics
            .iter()
            .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
            .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
            .collect();
        assert_eq!(
            attempt_metrics.len(),
            8,
            "MAX_RETRIES=3 means 4 rounds x 2 providers"
        );

        let mut expected_tags = Vec::new();
        for retry_round in 0..=3 {
            expected_tags.push(vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "provider_type:vllm".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:failed".to_string(),
                "retry_decision:retryable_http_5xx".to_string(),
                format!("retry_round:{retry_round}"),
                "attempt_index:1".to_string(),
            ]);
            expected_tags.push(vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:attested_3p".to_string(),
                "provider_type:chutes".to_string(),
                "fallback:true".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:failed".to_string(),
                "retry_decision:retryable_http_5xx".to_string(),
                format!("retry_round:{retry_round}"),
                "attempt_index:2".to_string(),
            ]);
        }
        assert_eq!(
            attempt_metrics
                .iter()
                .map(|metric| metric.tags.clone())
                .collect::<Vec<_>>(),
            expected_tags
        );
        assert!(
            attempt_metrics
                .iter()
                .flat_map(|metric| metric.tags.iter())
                .all(|tag| tag.contains("attempt_result:failed")
                    || !tag.starts_with("attempt_result:")),
            "all all-provider-fail attempt records must be failed: {attempt_metrics:?}"
        );
        assert!(
            !captured_metrics
                .iter()
                .any(|metric| metric.name == METRIC_PROVIDER_REQUESTS),
            "provider-requests metric must remain served-only on total failure: {captured_metrics:?}"
        );
    }

    #[tokio::test]
    async fn provider_attempts_metric_records_short_circuit_failures() {
        use crate::metrics::capturing::{CapturingMetricsService, MetricValue, RecordedMetric};
        use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderSource, ProviderTier};

        fn provider_attempt_metrics(metrics: &CapturingMetricsService) -> Vec<RecordedMetric> {
            metrics
                .get_metrics()
                .into_iter()
                .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
                .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
                .collect()
        }

        fn assert_no_forbidden_attempt_labels(attempt_metrics: &[RecordedMetric]) {
            let forbidden_fragments = [
                ["org", "_id"].concat(),
                ["workspace", "_id"].concat(),
                ["api", "_key"].concat(),
                ["api", "-key"].concat(),
                ["tok", "en"].concat(),
                ["author", "ization"].concat(),
                ["pro", "mpt"].concat(),
                ["res", "ponse"].concat(),
                ["u", "rl"].concat(),
                ["bo", "dy"].concat(),
                ["sign", "ature"].concat(),
                ["oa", "uth"].concat(),
                ["em", "ail"].concat(),
                ["error", "_detail"].concat(),
                ["cannot identify ", "image file"].concat(),
            ];
            let leaked_tags: Vec<_> = attempt_metrics
                .iter()
                .flat_map(|metric| metric.tags.iter())
                .filter(|tag| {
                    forbidden_fragments
                        .iter()
                        .any(|fragment| tag.contains(fragment.as_str()))
                })
                .collect();
            assert!(
                leaked_tags.is_empty(),
                "provider-attempt metric tags must stay bounded and private: {leaked_tags:?}"
            );
        }

        let model_id = "z-ai/glm-5.1".to_string();

        let genuine_4xx_pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let genuine_4xx_metrics = Arc::new(CapturingMetricsService::new());
        genuine_4xx_pool.set_metrics_service(genuine_4xx_metrics.clone());
        let genuine_4xx_near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        genuine_4xx_near
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 400,
                message: "requested length exceeds the model context".to_string(),
                is_external: true,
            }))
            .await;
        let genuine_4xx_chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        genuine_4xx_chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("must-not-be-tried"))
            .await;
        {
            let mut mappings = genuine_4xx_pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    genuine_4xx_near.clone() as Arc<InferenceProviderTrait>,
                    genuine_4xx_chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let genuine_4xx_result = with_test_budget(
            genuine_4xx_pool.chat_completion(fallback_params(&model_id), "h".to_string()),
        )
        .await;
        assert!(
            genuine_4xx_result.is_err(),
            "genuine client 4xx must still return the provider error"
        );
        assert!(
            genuine_4xx_chutes.last_chat_params().await.is_none(),
            "fallback provider must not be tried for genuine client 4xx"
        );
        let genuine_4xx_attempts = provider_attempt_metrics(&genuine_4xx_metrics);
        assert_eq!(genuine_4xx_attempts.len(), 1);
        assert_eq!(
            genuine_4xx_attempts[0].tags,
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "provider_type:vllm".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:short_circuited".to_string(),
                "retry_decision:non_retryable_client_4xx".to_string(),
                "retry_round:0".to_string(),
                "attempt_index:1".to_string(),
            ]
        );
        assert_no_forbidden_attempt_labels(&genuine_4xx_attempts);

        let client_media_pool =
            InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let client_media_metrics = Arc::new(CapturingMetricsService::new());
        client_media_pool.set_metrics_service(client_media_metrics.clone());
        let client_media_near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        client_media_near
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: cannot identify image file".to_string(),
                is_external: true,
            }))
            .await;
        let client_media_chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        client_media_chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("must-not-be-tried"))
            .await;
        {
            let mut mappings = client_media_pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    client_media_near.clone() as Arc<InferenceProviderTrait>,
                    client_media_chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let client_media_result = with_test_budget(
            client_media_pool.chat_completion(fallback_params(&model_id), "h".to_string()),
        )
        .await;
        assert!(
            matches!(
                client_media_result,
                Err(CompletionError::ClientMediaError(_))
            ),
            "client media failures must keep returning the typed client-media verdict"
        );
        assert!(
            client_media_chutes.last_chat_params().await.is_none(),
            "fallback provider must not be tried for client-media short-circuit"
        );
        let client_media_attempts = provider_attempt_metrics(&client_media_metrics);
        assert_eq!(client_media_attempts.len(), 1);
        assert_eq!(
            client_media_attempts[0].tags,
            vec![
                "model:z-ai/glm-5.1".to_string(),
                "provider_tier:near".to_string(),
                "provider_type:vllm".to_string(),
                "fallback:false".to_string(),
                "operation:chat_completion".to_string(),
                "attempt_result:short_circuited".to_string(),
                "retry_decision:non_retryable_client_media_error".to_string(),
                "retry_round:0".to_string(),
                "attempt_index:1".to_string(),
            ]
        );
        assert_no_forbidden_attempt_labels(&client_media_attempts);
    }

    #[tokio::test]
    async fn demoted_near_chutes_first_success_is_still_fallback_attribution() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-demotion-fallback"))
            .await;

        let near_provider = near.clone() as Arc<InferenceProviderTrait>;
        let chutes_provider = chutes.clone() as Arc<InferenceProviderTrait>;
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![near_provider.clone(), chutes_provider],
            );
        }
        {
            let near_key = Arc::as_ptr(&near_provider) as *const () as usize;
            pool.provider_failure_counts
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(near_key, 10);
        }

        let served = with_test_budget(
            pool.chat_completion_with_attribution(fallback_params(&model_id), "h".to_string()),
        )
        .await
        .expect("demoted NEAR should allow Chutes to serve");

        let body = String::from_utf8_lossy(&served.response.raw_bytes);
        assert!(
            body.contains("served-by-demotion-fallback"),
            "Chutes should serve while demoted NEAR is behind it, got: {body}"
        );
        assert!(
            near.last_chat_params().await.is_none(),
            "demoted NEAR should not be attempted before healthy Chutes succeeds"
        );
        assert!(
            chutes.last_chat_params().await.is_some(),
            "Chutes should be the first successful provider"
        );
        assert_eq!(
            served.provider_attribution.served_provider_tier,
            Some(crate::usage::ServedProviderTier::Attested3p)
        );
        assert_eq!(
            served.provider_attribution.served_provider_type,
            Some(crate::usage::ServedProviderType::Chutes)
        );
        assert!(
            served.provider_attribution.served_via_fallback,
            "Chutes/attested_3p service under a demoted NEAR primary must be fallback even at attempt index 0"
        );
    }

    #[tokio::test]
    async fn pinned_only_chutes_preserves_fallback_attribution_after_near_disappears() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{ProviderSource, ProviderTier};
        use std::collections::HashSet;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        );
        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-pinned-chutes"))
            .await;

        pool.register_provider(model_id.clone(), near).await;
        pool.register_pinned_secondary_provider(model_id.clone(), chutes, None)
            .await;
        pool.prune_stale_pinned(&HashSet::new()).await;

        let served = with_test_budget(
            pool.chat_completion_with_attribution(fallback_params(&model_id), "h".to_string()),
        )
        .await
        .expect("pinned Chutes should serve after NEAR disappears");

        let body = String::from_utf8_lossy(&served.response.raw_bytes);
        assert!(
            body.contains("served-by-pinned-chutes"),
            "pinned Chutes should serve, got: {body}"
        );
        assert_eq!(
            served.provider_attribution.served_provider_tier,
            Some(crate::usage::ServedProviderTier::Attested3p)
        );
        assert_eq!(
            served.provider_attribution.served_provider_type,
            Some(crate::usage::ServedProviderType::Chutes)
        );
        assert!(
            served.provider_attribution.served_via_fallback,
            "a Chutes provider pinned for a former NEAR model must remain attributed as fallback after pruning"
        );
    }

    #[tokio::test]
    async fn chutes_only_pinned_model_remains_primary_attribution() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "chutes-only/model".to_string();

        let chutes = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-primary-chutes"))
            .await;

        pool.register_pinned_provider(model_id.clone(), chutes, None, ProviderPoolRole::Primary)
            .await;

        let served = with_test_budget(
            pool.chat_completion_with_attribution(fallback_params(&model_id), "h".to_string()),
        )
        .await
        .expect("Chutes-only model should serve");

        let body = String::from_utf8_lossy(&served.response.raw_bytes);
        assert!(
            body.contains("served-by-primary-chutes"),
            "Chutes-only model should serve, got: {body}"
        );
        assert_eq!(
            served.provider_attribution.served_provider_tier,
            Some(crate::usage::ServedProviderTier::Attested3p)
        );
        assert_eq!(
            served.provider_attribution.served_provider_type,
            Some(crate::usage::ServedProviderType::Chutes)
        );
        assert!(
            !served.provider_attribution.served_via_fallback,
            "a true Chutes-only model should not be labeled as NEAR fallback"
        );
    }

    #[tokio::test]
    async fn live_catalog_changes_refresh_pinned_provider_policy_role() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{ProviderSource, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/live-catalog-role".to_string();
        let pinned = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(ProviderSource::Chutes),
        );
        let pinned_provider = pinned as Arc<InferenceProviderTrait>;

        pool.register_pinned_provider(
            model_id.clone(),
            pinned_provider.clone(),
            None,
            ProviderPoolRole::Primary,
        )
        .await;

        let disabled = ChatRoutingHints {
            fallback_disabled: true,
            ..Default::default()
        };
        let standalone = pool
            .get_providers_with_fallback(&model_id, None, &disabled)
            .await
            .expect("registered model");
        assert_eq!(standalone.len(), 1);
        assert!(Arc::ptr_eq(&standalone[0], &pinned_provider));

        pool.refresh_pinned_provider_roles_from_catalog(&model_id, "chutes", true);
        let paired = pool
            .get_providers_with_fallback(&model_id, None, &disabled)
            .await
            .expect("registered model");
        assert!(
            paired.is_empty(),
            "an inference URL makes the pin a fallback"
        );

        pool.refresh_pinned_provider_roles_from_catalog(&model_id, "vllm", false);
        let provider_owned_elsewhere = pool
            .get_providers_with_fallback(&model_id, None, &disabled)
            .await
            .expect("registered model");
        assert!(
            provider_owned_elsewhere.is_empty(),
            "a different catalog provider type keeps the pin classified as fallback"
        );

        pool.refresh_pinned_provider_roles_from_catalog(&model_id, "chutes", false);
        let standalone_again = pool
            .get_providers_with_fallback(&model_id, None, &disabled)
            .await
            .expect("registered model");
        assert_eq!(standalone_again.len(), 1);
        assert!(Arc::ptr_eq(&standalone_again[0], &pinned_provider));
    }

    #[tokio::test]
    async fn native_responses_honors_fallback_policy_and_attribution() {
        use inference_providers::{
            mock::MockProvider, responses_raw::ResponsesRawResponse, ProviderTier,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let calls = Arc::new(AtomicUsize::new(0));
        let captured = calls.clone();
        let primary = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::NonAttested));
        let fallback = Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::NonAttested)
                .with_responses_handler(move |_| {
                    captured.fetch_add(1, Ordering::SeqCst);
                    ResponsesRawResponse {
                        status: reqwest::StatusCode::OK,
                        headers: Default::default(),
                        body: Box::pin(futures::stream::empty()),
                    }
                }),
        );
        let model = "native/policy";
        pool.register_provider(model.into(), primary).await;
        pool.register_pinned_secondary_provider(model.into(), fallback.clone(), None)
            .await;
        assert!(with_test_budget(pool.responses_raw(
            model,
            serde_json::json!({"store":false}),
            false
        ))
        .await
        .is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let (_, attribution) =
            with_test_budget(pool.responses_raw(model, serde_json::json!({"store":false}), true))
                .await
                .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(attribution.served_via_fallback);
        pool.register_provider("native/primary".into(), fallback)
            .await;
        let (_, attribution) = with_test_budget(pool.responses_raw(
            "native/primary",
            serde_json::json!({"store":false}),
            false,
        ))
        .await
        .unwrap();
        assert!(!attribution.served_via_fallback);
    }

    #[tokio::test]
    async fn request_policy_controls_registered_fallback_for_non_streaming_requests() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/non-streaming".to_string();
        let primary = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        primary
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "primary unavailable".to_string(),
                is_external: true,
            }))
            .await;
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        fallback
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-registered-fallback"))
            .await;

        pool.register_provider(
            model_id.clone(),
            primary.clone() as Arc<InferenceProviderTrait>,
        )
        .await;
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            fallback.clone() as Arc<InferenceProviderTrait>,
            None,
        )
        .await;

        let disabled = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            fallback_params(&model_id),
            "disabled".to_string(),
            ChatRoutingHints {
                fallback_disabled: true,
                ..Default::default()
            },
        ))
        .await;
        assert!(disabled.is_err(), "the primary error must surface");
        assert!(primary.last_chat_params().await.is_some());
        assert!(
            fallback.last_chat_params().await.is_none(),
            "disabled policy must not invoke the registered fallback"
        );

        let enabled =
            with_test_budget(pool.chat_completion_with_attribution(
                fallback_params(&model_id),
                "enabled".to_string(),
            ))
            .await
            .expect("default policy should allow the registered fallback");
        assert!(fallback.last_chat_params().await.is_some());
        assert!(enabled.provider_attribution.served_via_fallback);
    }

    #[tokio::test]
    async fn disabled_policy_excludes_configured_fallback_before_primary_discovery() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/primary-not-discovered".to_string();
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

        // Registration order must not define the role. Startup can register a
        // configured fallback before its primary is successfully discovered.
        pool.register_pinned_provider(
            model_id.clone(),
            fallback.clone() as Arc<InferenceProviderTrait>,
            None,
            ProviderPoolRole::Fallback,
        )
        .await;

        let disabled = pool
            .get_providers_with_fallback(
                &model_id,
                None,
                &ChatRoutingHints {
                    fallback_disabled: true,
                    ..Default::default()
                },
            )
            .await
            .expect("configured model remains known");
        assert!(disabled.is_empty());

        let enabled = pool
            .get_providers_with_fallback(&model_id, None, &ChatRoutingHints::default())
            .await
            .expect("configured fallback remains available when permitted");
        assert_eq!(enabled.len(), 1);
        assert!(Arc::ptr_eq(
            &enabled[0],
            &(fallback as Arc<InferenceProviderTrait>)
        ));
    }

    #[tokio::test]
    async fn request_policy_controls_registered_fallback_for_streaming_requests() {
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/streaming".to_string();
        let primary = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        primary
            .set_stream_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "primary unavailable".to_string(),
                is_external: true,
            }))
            .await;
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

        pool.register_provider(
            model_id.clone(),
            primary.clone() as Arc<InferenceProviderTrait>,
        )
        .await;
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            fallback.clone() as Arc<InferenceProviderTrait>,
            None,
        )
        .await;

        let disabled = with_test_budget(pool.chat_completion_stream_with_attribution(
            fallback_params(&model_id),
            "disabled".to_string(),
            ChatRoutingHints {
                fallback_disabled: true,
                ..Default::default()
            },
        ))
        .await;
        assert!(disabled.is_err(), "the primary stream error must surface");
        assert!(
            fallback.last_chat_params().await.is_none(),
            "disabled policy must not invoke the registered fallback stream"
        );

        let enabled = with_test_budget(pool.chat_completion_stream_with_attribution(
            fallback_params(&model_id),
            "enabled".to_string(),
            ChatRoutingHints::default(),
        ))
        .await
        .expect("default policy should allow the registered fallback stream");
        assert!(fallback.last_chat_params().await.is_some());
        assert!(enabled.provider_attribution.served_via_fallback);
    }

    #[tokio::test]
    async fn disabled_policy_survives_primary_demotion_and_disappearance() {
        use inference_providers::mock::MockProvider;
        use inference_providers::ProviderTier;
        use std::collections::HashSet;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/disappearing-primary".to_string();
        let primary = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        let primary_provider = primary.clone() as Arc<InferenceProviderTrait>;

        pool.register_provider(model_id.clone(), primary_provider.clone())
            .await;
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            fallback.clone() as Arc<InferenceProviderTrait>,
            None,
        )
        .await;

        pool.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Arc::as_ptr(&primary_provider) as *const () as usize, 10);
        let disabled_hints = ChatRoutingHints {
            fallback_disabled: true,
            ..Default::default()
        };
        let demoted = pool
            .get_providers_with_fallback(&model_id, None, &disabled_hints)
            .await
            .expect("known model");
        assert_eq!(demoted.len(), 1);
        assert!(Arc::ptr_eq(&demoted[0], &primary_provider));

        pool.prune_stale_pinned(&HashSet::new()).await;
        let disappeared = pool
            .get_providers_with_fallback(&model_id, None, &disabled_hints)
            .await
            .expect("known model with all candidates excluded by policy");
        assert!(disappeared.is_empty());
        let result = pool
            .chat_completion_with_attribution_and_hints(
                fallback_params(&model_id),
                "no-primary".to_string(),
                disabled_hints,
            )
            .await;
        assert!(result.is_err());
        assert!(fallback.last_chat_params().await.is_none());
    }

    #[tokio::test]
    async fn disabled_policy_keeps_primary_peer_retry_and_single_provider_models() {
        use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "policy/primary-peers".to_string();
        let first = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        first
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "first primary unavailable".to_string(),
                is_external: true,
            }))
            .await;
        let second = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        second
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-primary-peer"))
            .await;
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model_id.clone(),
                vec![
                    first.clone() as Arc<InferenceProviderTrait>,
                    second.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        pool.register_pinned_secondary_provider(
            model_id.clone(),
            fallback.clone() as Arc<InferenceProviderTrait>,
            None,
        )
        .await;

        let served = with_test_budget(pool.chat_completion_with_attribution_and_hints(
            fallback_params(&model_id),
            "primary-retry".to_string(),
            ChatRoutingHints {
                fallback_disabled: true,
                ..Default::default()
            },
        ))
        .await
        .expect("a primary peer should serve after another primary fails");
        assert!(first.last_chat_params().await.is_some());
        assert!(second.last_chat_params().await.is_some());
        assert!(fallback.last_chat_params().await.is_none());
        assert_eq!(
            served.provider_attribution.served_provider_tier,
            Some(crate::usage::ServedProviderTier::Near)
        );

        let single_pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let single_model = "policy/single-provider".to_string();
        let only_provider =
            Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        only_provider
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-only-provider"))
            .await;
        single_pool
            .register_pinned_provider(
                single_model.clone(),
                only_provider.clone() as Arc<InferenceProviderTrait>,
                None,
                ProviderPoolRole::Primary,
            )
            .await;

        let single = with_test_budget(single_pool.chat_completion_with_attribution_and_hints(
            fallback_params(&single_model),
            "single".to_string(),
            ChatRoutingHints {
                fallback_disabled: true,
                ..Default::default()
            },
        ))
        .await
        .expect("a model that has never had a primary peer remains directly usable");
        assert!(only_provider.last_chat_params().await.is_some());
        assert!(!single.provider_attribution.served_via_fallback);
    }

    #[tokio::test]
    async fn provider_requests_metric_not_emitted_when_all_providers_fail() {
        use crate::metrics::capturing::CapturingMetricsService;
        use crate::metrics::consts::METRIC_PROVIDER_REQUESTS;
        use inference_providers::mock::MockProvider;
        use inference_providers::{CompletionError, ProviderTier};

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "near overloaded".to_string(),
            is_external: true,
        }))
        .await;

        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        chutes
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "chutes overloaded".to_string(),
                is_external: true,
            }))
            .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let result = pool
            .chat_completion(fallback_params(&model_id), "h".to_string())
            .await;

        assert!(
            result.is_err(),
            "all providers failing must return an error"
        );
        let provider_request_metrics: Vec<_> = metrics
            .get_metrics()
            .into_iter()
            .filter(|m| m.name == METRIC_PROVIDER_REQUESTS)
            .collect();
        assert!(
            provider_request_metrics.is_empty(),
            "provider-requests metric must only count served requests, got: {provider_request_metrics:?}"
        );
    }

    /// When `load_inference_url_models` is called in partial mode (`partial = true`),
    /// it must merge into the existing URL-provider cache and fingerprint-state map
    /// rather than replacing them.  Providers for models not in the input set must
    /// be preserved so they do not need to re-attest on the next periodic refresh.
    ///
    /// Regression test for issue #775: `batch_upsert_models` was calling
    /// `load_inference_url_models` with only the PATCHed models, which caused the
    /// full URL cache and fingerprint-state map to be replaced by a subset, evicting
    /// all untouched providers and forcing unnecessary re-attestation.
    #[tokio::test]
    async fn test_partial_load_preserves_untouched_providers() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        // Pre-seed the URL cache with two "existing" models as if they were
        // loaded during a prior full sync.
        let untouched_url = "https://untouched.completions.near.ai".to_string();
        let untouched_provider = Arc::new(MockProvider::new());

        let patched_model = "model-patched".to_string();
        let patched_url = "https://patched.completions.near.ai".to_string();
        let patched_provider = Arc::new(MockProvider::new());

        {
            let mut cache = pool.inference_url_providers.write().await;
            cache.insert(
                untouched_url.clone(),
                untouched_provider.clone() as Arc<InferenceProviderTrait>,
            );
            cache.insert(
                patched_url.clone(),
                patched_provider.clone() as Arc<InferenceProviderTrait>,
            );
        }

        // Also seed fingerprint states for both.
        {
            let mut states = pool.inference_url_fingerprint_states.write().await;
            states.insert(
                untouched_url.clone(),
                Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
            );
            states.insert(
                patched_url.clone(),
                Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
            );
        }

        // Partial load — only the patched model is included.
        pool.load_inference_url_models(
            vec![(patched_model.clone(), patched_url.clone(), None)],
            true,
        )
        .await;

        // The untouched model's URL must still be present in the URL cache.
        {
            let cache = pool.inference_url_providers.read().await;
            assert!(
                cache.contains_key(&untouched_url),
                "partial load must not evict untouched provider from URL cache"
            );
        }

        // The untouched model's fingerprint state must also be preserved.
        {
            let states = pool.inference_url_fingerprint_states.read().await;
            assert!(
                states.contains_key(&untouched_url),
                "partial load must not prune fingerprint state for untouched provider"
            );
        }
    }

    /// When a model's `inference_url` changes via a partial PATCH, the old URL key must
    /// be evicted from `inference_url_providers` and `inference_url_fingerprint_states`.
    ///
    /// Without the fix, the old URL would stay warm in both maps after a URL change,
    /// pointing to a stale/leaked provider that is no longer registered for any model.
    ///
    /// Regression test for the lloydmak99 "changes requested" review on PR #802.
    #[tokio::test]
    async fn test_partial_load_evicts_old_url_on_url_change() {
        use inference_providers::mock::MockProvider;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

        let model_name = "my-model".to_string();
        let old_url = "https://old.completions.near.ai".to_string();
        let new_url = "https://new.completions.near.ai".to_string();

        // Seed the pool as if a prior full sync registered the model at old_url.
        let old_provider = Arc::new(MockProvider::new()) as Arc<InferenceProviderTrait>;
        {
            let mut cache = pool.inference_url_providers.write().await;
            cache.insert(old_url.clone(), old_provider.clone());
        }
        {
            let mut states = pool.inference_url_fingerprint_states.write().await;
            states.insert(
                old_url.clone(),
                Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
            );
        }
        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings
                .model_to_providers
                .insert(model_name.clone(), vec![old_provider.clone()]);
        }

        // Simulate the admin PATCH path: unregister (removes from model_to_providers),
        // then call load_inference_url_models in partial mode with the new URL.
        pool.unregister_provider(&model_name).await;

        // Partial load with the new URL — as if the admin PATCH changed inference_url.
        pool.load_inference_url_models(vec![(model_name.clone(), new_url.clone(), None)], true)
            .await;

        // The new URL must be present in the URL cache.
        {
            let cache = pool.inference_url_providers.read().await;
            assert!(
                cache.contains_key(&new_url),
                "new URL must be present in the URL cache after a URL change"
            );
        }

        // The old URL must have been evicted from the URL cache.
        {
            let cache = pool.inference_url_providers.read().await;
            assert!(
                !cache.contains_key(&old_url),
                "old URL must be evicted from the URL cache when inference_url changes"
            );
        }

        // The old URL's fingerprint state must also have been evicted.
        {
            let states = pool.inference_url_fingerprint_states.read().await;
            assert!(
                !states.contains_key(&old_url),
                "old URL fingerprint state must be evicted when inference_url changes"
            );
        }

        // The new URL's fingerprint state must be present (freshly created).
        {
            let states = pool.inference_url_fingerprint_states.read().await;
            assert!(
                states.contains_key(&new_url),
                "new URL fingerprint state must be created after a URL change"
            );
        }
    }

    struct V4NonChatProbeProvider {
        calls: std::sync::atomic::AtomicUsize,
        saw_model_pub_key: std::sync::Mutex<Vec<Option<String>>>,
        http_status: u16,
        replay: bool,
    }

    impl V4NonChatProbeProvider {
        fn new(http_status: u16) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                saw_model_pub_key: std::sync::Mutex::new(Vec::new()),
                http_status,
                replay: false,
            }
        }

        fn new_replay() -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                saw_model_pub_key: std::sync::Mutex::new(Vec::new()),
                http_status: 400,
                replay: true,
            }
        }
    }

    #[async_trait::async_trait]
    impl inference_providers::InferenceProvider for V4NonChatProbeProvider {
        async fn models(
            &self,
        ) -> Result<
            inference_providers::models::ModelsResponse,
            inference_providers::models::ListModelsError,
        > {
            Ok(inference_providers::models::ModelsResponse {
                object: "list".to_string(),
                data: vec![],
            })
        }

        async fn chat_completion_stream(
            &self,
            _params: ChatCompletionParams,
            _request_hash: String,
        ) -> Result<StreamingResult, CompletionError> {
            unreachable!()
        }

        async fn chat_completion(
            &self,
            _params: ChatCompletionParams,
            _request_hash: String,
        ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
            unreachable!()
        }

        async fn text_completion_stream(
            &self,
            _params: inference_providers::CompletionParams,
        ) -> Result<StreamingResult, CompletionError> {
            unreachable!()
        }

        async fn image_generation(
            &self,
            params: ImageGenerationParams,
            _request_hash: String,
        ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let pin = params
                .extra
                .get(crate::common::encryption_headers::MODEL_PUB_KEY)
                .and_then(|v| v.as_str())
                .map(str::to_string);
            self.saw_model_pub_key.lock().unwrap().push(pin);
            if self.replay {
                return Err(ImageGenerationError::E2eeReplay(
                    "Duplicate encrypted request nonce".to_string(),
                ));
            }
            Err(ImageGenerationError::HttpError {
                status_code: self.http_status,
                message: "Invalid encrypted request".to_string(),
            })
        }

        async fn image_edit(
            &self,
            _params: Arc<ImageEditParams>,
            _request_hash: String,
        ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
            unreachable!()
        }

        async fn score(
            &self,
            _params: inference_providers::ScoreParams,
            _request_hash: String,
        ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.replay {
                return Err(inference_providers::ScoreError::E2eeReplay(
                    "Duplicate encrypted request nonce".to_string(),
                ));
            }
            Err(inference_providers::ScoreError::HttpError {
                status_code: self.http_status,
                message: "Invalid encrypted request".to_string(),
            })
        }

        async fn rerank(&self, _params: RerankParams) -> Result<RerankResponse, RerankError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.replay {
                return Err(RerankError::E2eeReplay(
                    "Duplicate encrypted request nonce".to_string(),
                ));
            }
            Err(RerankError::HttpError {
                status_code: self.http_status,
                message: "Invalid encrypted request".to_string(),
            })
        }

        async fn embeddings_raw(
            &self,
            _body: bytes::Bytes,
            _extra: std::collections::HashMap<String, serde_json::Value>,
        ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.replay {
                return Err(inference_providers::EmbeddingError::E2eeReplay(
                    "Duplicate encrypted request nonce".to_string(),
                ));
            }
            Err(inference_providers::EmbeddingError::HttpError {
                status_code: self.http_status,
                message: "Invalid encrypted request".to_string(),
            })
        }

        async fn privacy_classify_raw(
            &self,
            _body: bytes::Bytes,
            _extra: std::collections::HashMap<String, serde_json::Value>,
        ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
            unreachable!()
        }

        async fn get_signature(
            &self,
            _chat_id: &str,
            _signing_algo: Option<String>,
        ) -> Result<inference_providers::ChatSignature, CompletionError> {
            unreachable!()
        }

        async fn get_attestation_report(
            &self,
            _model: String,
            _signing_algo: Option<String>,
            _nonce: Option<String>,
            _signing_address: Option<String>,
            _include_tls_fingerprint: bool,
        ) -> Result<
            serde_json::Map<String, serde_json::Value>,
            inference_providers::models::AttestationError,
        > {
            unreachable!()
        }

        async fn audio_transcription(
            &self,
            _params: inference_providers::AudioTranscriptionParams,
            _request_hash: String,
        ) -> Result<
            inference_providers::AudioTranscriptionResponse,
            inference_providers::AudioTranscriptionError,
        > {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn test_pool_v4_non_chat_preserves_pin_and_stops_on_http_400() {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let p1 = Arc::new(V4NonChatProbeProvider::new(400));
        let p2 = Arc::new(V4NonChatProbeProvider::new(400));
        let model = "v4-nonchat-model".to_string();
        let pub_key = "aa".repeat(32);

        {
            let mut mappings = pool.provider_mappings.write().await;
            mappings.model_to_providers.insert(
                model.clone(),
                vec![
                    p1.clone() as Arc<InferenceProviderTrait>,
                    p2.clone() as Arc<InferenceProviderTrait>,
                ],
            );
            mappings.pubkey_to_providers.insert(
                pub_key.clone(),
                vec![p1.clone() as Arc<InferenceProviderTrait>],
            );
        }

        let v4_extra = || {
            let mut extra = std::collections::HashMap::new();
            extra.insert(
                crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
                serde_json::json!("4"),
            );
            extra.insert(
                crate::common::encryption_headers::MODEL_PUB_KEY.to_string(),
                serde_json::json!(pub_key),
            );
            extra
        };

        // 1. Image generation preserves MODEL_PUB_KEY pin and surfaces HTTP 400 (not 500).
        let img_err = match with_test_budget(pool.image_generation_with_attribution(
            ImageGenerationParams {
                model: model.clone(),
                prompt: String::new(),
                n: None,
                size: None,
                response_format: None,
                quality: None,
                style: None,
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
                )),
            },
            "img-hash".to_string(),
        ))
        .await
        {
            Ok(_) => panic!("expected image_generation_with_attribution to return HttpError 400"),
            Err(err) => err,
        };
        assert!(
            matches!(
                img_err,
                ImageGenerationError::HttpError {
                    status_code: 400,
                    ..
                }
            ),
            "expected HttpError 400, got {img_err:?}"
        );
        assert_eq!(
            p1.saw_model_pub_key.lock().unwrap().as_slice(),
            &[Some(pub_key.clone())],
            "image_generation_with_attribution must forward MODEL_PUB_KEY pin to provider"
        );
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        // 2. Rerank stops on HTTP 400 without retrying p2 or masking as GenerationError(502).
        let rerank_err = pool
            .rerank(RerankParams {
                model: model.clone(),
                query: String::new(),
                documents: vec![],
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
                )),
            })
            .await
            .unwrap_err();
        assert!(
            matches!(
                rerank_err,
                RerankError::HttpError {
                    status_code: 400,
                    ..
                }
            ),
            "expected RerankError::HttpError 400, got {rerank_err:?}"
        );
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        // 3. Score stops on HTTP 400 without retrying p2 or masking as GenerationError(502).
        let score_err = pool
            .score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: String::new(),
                    text_2: String::new(),
                    extra: v4_extra(),
                    raw_body: Some(bytes::Bytes::from_static(
                        br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
                    )),
                },
                "score-hash".to_string(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                score_err,
                inference_providers::ScoreError::HttpError {
                    status_code: 400,
                    ..
                }
            ),
            "expected ScoreError::HttpError 400, got {score_err:?}"
        );
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_pre_v4_non_chat_preserves_provider_fallback_on_404() {
        use inference_providers::mock::MockProvider;

        let model = "legacy-fallback-model".to_string();
        let make_pool = || {
            let model = model.clone();
            async move {
                let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
                let p1 = Arc::new(V4NonChatProbeProvider::new(404));
                let p2 = Arc::new(MockProvider::new_accept_all());
                {
                    let mut mappings = pool.provider_mappings.write().await;
                    mappings.model_to_providers.insert(
                        model,
                        vec![
                            p1.clone() as Arc<InferenceProviderTrait>,
                            p2.clone() as Arc<InferenceProviderTrait>,
                        ],
                    );
                }
                (pool, p1)
            }
        };

        let legacy_modes = [
            std::collections::HashMap::new(),
            std::collections::HashMap::from([(
                crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
                serde_json::json!("3"),
            )]),
        ];

        // Plaintext and v1-v3 requests must fall back to p2 when p1 returns 404.
        for extra in legacy_modes {
            let (pool, p1) = make_pool().await;
            assert!(pool
                .embeddings(
                    &model,
                    bytes::Bytes::from_static(br#"{"model":"legacy-fallback-model","input":"hi"}"#),
                    extra.clone(),
                )
                .await
                .is_ok());

            let (pool, p1_rerank) = make_pool().await;
            assert!(pool
                .rerank(RerankParams {
                    model: model.clone(),
                    query: "q".to_string(),
                    documents: vec!["d".to_string()],
                    extra: extra.clone(),
                    raw_body: None,
                })
                .await
                .is_ok());

            let (pool, p1_score) = make_pool().await;
            assert!(pool
                .score(
                    inference_providers::ScoreParams {
                        model: model.clone(),
                        text_1: "a".to_string(),
                        text_2: "b".to_string(),
                        extra,
                        raw_body: None,
                    },
                    "score-hash".to_string(),
                )
                .await
                .is_ok());

            assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(p1_rerank.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(p1_score.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        }

        // Under E2EE v4, HTTP 404 on p1 stops immediately without falling back to p2.
        let v4_extra = std::collections::HashMap::from([(
            crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::json!("4"),
        )]);
        let (pool, p1) = make_pool().await;
        assert!(matches!(
            pool.embeddings(
                &model,
                bytes::Bytes::from_static(
                    br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
                ),
                v4_extra.clone(),
            )
            .await,
            Err(inference_providers::EmbeddingError::HttpError {
                status_code: 404,
                ..
            })
        ));
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let (pool, p1) = make_pool().await;
        assert!(matches!(
            pool.rerank(RerankParams {
                model: model.clone(),
                query: String::new(),
                documents: vec![],
                extra: v4_extra.clone(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
                )),
            })
            .await,
            Err(RerankError::HttpError {
                status_code: 404,
                ..
            })
        ));
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let (pool, p1) = make_pool().await;
        assert!(matches!(
            pool.score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: String::new(),
                    text_2: String::new(),
                    extra: v4_extra,
                    raw_body: Some(bytes::Bytes::from_static(
                        br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
                    )),
                },
                "score-hash".to_string(),
            )
            .await,
            Err(inference_providers::ScoreError::HttpError {
                status_code: 404,
                ..
            })
        ));
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_pre_v4_rerank_and_score_all_providers_failed_returns_generation_error() {
        let model = "legacy-all-failed-model".to_string();
        let make_pool = || {
            let model = model.clone();
            async move {
                let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
                let p1 = Arc::new(V4NonChatProbeProvider::new(404));
                let p2 = Arc::new(V4NonChatProbeProvider::new(404));
                {
                    let mut mappings = pool.provider_mappings.write().await;
                    mappings.model_to_providers.insert(
                        model,
                        vec![
                            p1.clone() as Arc<InferenceProviderTrait>,
                            p2.clone() as Arc<InferenceProviderTrait>,
                        ],
                    );
                }
                (pool, p1, p2)
            }
        };

        let legacy_modes = [
            std::collections::HashMap::new(),
            std::collections::HashMap::from([(
                crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
                serde_json::json!("3"),
            )]),
        ];

        for extra in legacy_modes {
            let (pool, p1, p2) = make_pool().await;
            let rerank_err = pool
                .rerank(RerankParams {
                    model: model.clone(),
                    query: "q".to_string(),
                    documents: vec!["d".to_string()],
                    extra: extra.clone(),
                    raw_body: None,
                })
                .await
                .unwrap_err();
            assert!(
                matches!(rerank_err, RerankError::GenerationError(_)),
                "pre-v4 all-providers-failed rerank must return GenerationError, got {rerank_err:?}"
            );
            assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

            let (pool, p1, p2) = make_pool().await;
            let score_err = pool
                .score(
                    inference_providers::ScoreParams {
                        model: model.clone(),
                        text_1: "a".to_string(),
                        text_2: "b".to_string(),
                        extra,
                        raw_body: None,
                    },
                    "score-hash".to_string(),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(
                    score_err,
                    inference_providers::ScoreError::GenerationError(_)
                ),
                "pre-v4 all-providers-failed score must return GenerationError, got {score_err:?}"
            );
            assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
    }

    #[tokio::test]
    async fn test_v4_native_endpoints_preserve_typed_e2ee_replay_and_prior_retry_error() {
        let model = "v4-replay-native-model".to_string();
        let v4_extra = || {
            std::collections::HashMap::from([(
                crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
                serde_json::json!("4"),
            )])
        };
        let make_pool = |p1: Arc<V4NonChatProbeProvider>, p2: Arc<V4NonChatProbeProvider>| {
            let model = model.clone();
            async move {
                let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
                {
                    let mut mappings = pool.provider_mappings.write().await;
                    mappings.model_to_providers.insert(
                        model,
                        vec![
                            p1 as Arc<InferenceProviderTrait>,
                            p2 as Arc<InferenceProviderTrait>,
                        ],
                    );
                }
                pool
            }
        };

        // First-attempt replay preserves typed E2eeReplay without falling over to p2.
        let p2 = Arc::new(V4NonChatProbeProvider::new(500));
        let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
        assert!(matches!(
            pool.embeddings(
                &model,
                bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                ),
                v4_extra(),
            )
            .await,
            Err(inference_providers::EmbeddingError::E2eeReplay(_))
        ));

        let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
        assert!(matches!(
            pool.rerank(RerankParams {
                model: model.clone(),
                query: String::new(),
                documents: vec![],
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                )),
            })
            .await,
            Err(RerankError::E2eeReplay(_))
        ));

        let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
        assert!(matches!(
            pool.score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: String::new(),
                    text_2: String::new(),
                    extra: v4_extra(),
                    raw_body: Some(bytes::Bytes::from_static(
                        br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                    )),
                },
                "score-hash".to_string(),
            )
            .await,
            Err(inference_providers::ScoreError::E2eeReplay(_))
        ));

        let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
        assert!(matches!(
            with_test_budget(pool.image_generation_with_attribution(
                ImageGenerationParams {
                    model: model.clone(),
                    prompt: String::new(),
                    n: None,
                    size: None,
                    quality: None,
                    style: None,
                    response_format: None,
                    extra: v4_extra(),
                    raw_body: Some(bytes::Bytes::from_static(
                        br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                    )),
                },
                "img-hash".to_string(),
            ))
            .await,
            Err(ImageGenerationError::E2eeReplay(_))
        ));
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        // Replay after an earlier retryable 503 surfaces the prior 503 instead of E2eeReplay.
        let pool = make_pool(
            Arc::new(V4NonChatProbeProvider::new(503)),
            Arc::new(V4NonChatProbeProvider::new_replay()),
        )
        .await;
        assert!(matches!(
            pool.embeddings(
                &model,
                bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                ),
                v4_extra(),
            )
            .await,
            Err(inference_providers::EmbeddingError::HttpError {
                status_code: 503,
                ..
            })
        ));

        let pool = make_pool(
            Arc::new(V4NonChatProbeProvider::new(503)),
            Arc::new(V4NonChatProbeProvider::new_replay()),
        )
        .await;
        assert!(matches!(
            pool.rerank(RerankParams {
                model: model.clone(),
                query: String::new(),
                documents: vec![],
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                )),
            })
            .await,
            Err(RerankError::HttpError {
                status_code: 503,
                ..
            })
        ));

        let pool = make_pool(
            Arc::new(V4NonChatProbeProvider::new(503)),
            Arc::new(V4NonChatProbeProvider::new_replay()),
        )
        .await;
        assert!(matches!(
            pool.score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: String::new(),
                    text_2: String::new(),
                    extra: v4_extra(),
                    raw_body: Some(bytes::Bytes::from_static(
                        br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                    )),
                },
                "score-hash".to_string(),
            )
            .await,
            Err(inference_providers::ScoreError::HttpError {
                status_code: 503,
                ..
            })
        ));
    }
}
