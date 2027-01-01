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

use crate::attestation::{AttestationVerifier, BackendAttestationVerifier};
use crate::common::encryption_headers;
use config::ExternalProvidersConfig;
use inference_providers::nearai;
use inference_providers::rotation;
use inference_providers::spki_verifier::{
    canonical_spki_fingerprint, peer_spki_fingerprint, FingerprintState, SharedTlsRoots,
};
use inference_providers::{
    is_client_audio_input_status,
    models::{AttestationError, CompletionError},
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
pub use body_size::{
    body_input_tokens, body_requirement, CountedField, RemoteDocuments, RequirementCounter,
    HEAD_SCALAR_KEYS,
};

#[cfg(test)]
mod attestation_tests;
#[cfg(test)]
mod channel_binding_tests;
#[cfg(test)]
mod chutes_routing_tests;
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

/// Replace Python object representations in provider errors while retaining the surrounding text.
pub fn scrub_python_object_reprs(message: &str) -> String {
    static OBJECT_REPR: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        // The pattern is a fixed literal exercised by the message sanitizer tests.
        Regex::new(r"<(?:[^<>]|<[^<>]*>)+\s+at\s+0x[0-9a-fA-F]+>")
            .expect("valid Python object repr pattern")
    });
    OBJECT_REPR.replace_all(message, "<object>").into_owned()
}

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
#[derive(Default)]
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
}

/// Callback for reporting observed TTFT (ms) back to the pool for future routing.
/// The pool creates this when returning a stream from chat_completion_stream and
/// passes it to InterceptStream, which calls it once on Drop.
pub type ProviderLatencyReporter = Arc<dyn Fn(i32) + Send + Sync>;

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

    /// Fetch active rows whose `provider_type` is an attested third party
    /// (`chutes` / `tinfoil`). The row says who serves the model.
    ///
    /// Required: a read failure must be an `Err` (the pool then keeps the live
    /// providers); `Ok(vec![])` means "no active rows", which the pool also
    /// treats as a failed read while attested providers are held.
    async fn fetch_attested_3p_models(&self) -> Result<Vec<Attested3pRow>, String>;
}

/// An active catalog row served by an attested third party.
#[derive(Debug, Clone)]
pub struct Attested3pRow {
    pub model_name: String,
    pub provider_type: String,
    /// Non-secret provider configuration; `upstream_model` names the model id
    /// the third party knows.
    pub provider_config: Option<serde_json::Value>,
    pub context_length: i32,
}

/// Builds and replaces attested third-party providers from catalog rows.
/// Implemented by the API layer, which owns provider keys and verifiers; the
/// pool calls it at startup and on every periodic refresh with the complete
/// set of active rows, so rows added, removed or changed take effect without
/// a restart.
pub trait Attested3pReconciler: Send + Sync {
    fn reconcile<'a>(
        &'a self,
        pool: &'a InferenceProviderPool,
        rows: Vec<Attested3pRow>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>>;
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
    /// backend (no failures, every probe verified and channel-bound)
    /// and the pin set was REPLACED rather than augmented. Lets a backend that
    /// went unhealthy or had its cert rotated drop out of the pin set within
    /// one refresh interval. `false` on any partial cycle to avoid evicting fingerprints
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
fn backend_probe(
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
fn apply_pin_update(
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

#[derive(Clone)]
pub struct InferenceProviderPool {
    /// Optional API key for authenticating with inference backends
    api_key: Option<String>,
    /// All providers (inference_url + external), updated atomically
    provider_mappings: Arc<RwLock<ProviderMappings>>,
    /// Configuration for external providers (API keys, timeouts, etc.)
    external_configs: ExternalProvidersConfig,
    /// Replaces both initial retry backoffs when set; unset in production.
    retry_initial_delay: std::sync::OnceLock<Duration>,
    /// Round-robin index for each model.
    /// Uses std::sync::RwLock because operations are instant HashMap lookups/inserts.
    load_balancer_index: Arc<std::sync::RwLock<HashMap<String, usize>>>,
    /// Map of chat_id -> provider for sticky routing
    chat_id_mapping: Arc<RwLock<HashMap<String, Arc<InferenceProviderTrait>>>>,
    /// Keep only the capability result for recent unsigned embeddings, never the provider.
    unsigned_embeddings: moka::future::Cache<String, ()>,
    /// Background task handle for periodic provider refresh from database
    refresh_task_handle: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
    /// Builds attested third-party providers from catalog rows (set once at startup).
    attested_3p_reconciler: Arc<std::sync::OnceLock<Arc<dyn Attested3pReconciler>>>,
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
    /// Attested third-party sources an admin has switched off (admin setting
    /// `attested_3p`). Chat routing and attestation reports skip them. Empty here; the
    /// runtime settings seed it closed until the first served value is applied.
    attested_3p_disabled: Arc<arc_swap::ArcSwap<inference_providers::DisabledSources>>,
}

/// Budget of the pinned fast-path probe, from sending it to the end of its body.
const PINNED_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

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
    async fn try_pinned_fast_path(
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
            retry_initial_delay: std::sync::OnceLock::new(),
            load_balancer_index: Arc::new(std::sync::RwLock::new(HashMap::new())),
            chat_id_mapping: Arc::new(RwLock::new(HashMap::new())),
            unsigned_embeddings: moka::future::Cache::builder()
                .max_capacity(8192)
                .time_to_live(Duration::from_secs(300))
                .build(),
            refresh_task_handle: Arc::new(Mutex::new(None)),
            attested_3p_reconciler: Arc::new(std::sync::OnceLock::new()),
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
            attested_3p_disabled: Arc::new(arc_swap::ArcSwap::from_pointee(
                inference_providers::DisabledSources::default(),
            )),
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

    /// Shorten the retry backoff, so that tests can reach the retries without waiting for
    /// them. A second call is a no-op.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn set_retry_initial_delay(&self, delay: Duration) {
        let _ = self.retry_initial_delay.set(delay);
    }

    /// Attach a metrics sink for tiered-routing/fallback visibility. Set once
    /// during app setup (the pool is shared as `Arc` immediately, so this uses
    /// interior mutability rather than a `new()` arg — keeping the many test
    /// `InferenceProviderPool::new(...)` call sites untouched). A second call is
    /// a no-op.
    pub fn set_metrics_service(&self, metrics: Arc<dyn crate::metrics::MetricsServiceTrait>) {
        let _ = self.metrics_service.set(metrics);
    }

    /// Telemetry definition of "fallback": a retry after a failed attempt, or a
    /// non-NEAR provider serving while a NEAR primary exists for the model.
    fn served_via_fallback(
        &self,
        attempt: usize,
        provider: &Arc<InferenceProviderTrait>,
        has_near_primary: bool,
    ) -> bool {
        if attempt > 0 {
            return true;
        }
        has_near_primary && provider.tier() != inference_providers::ProviderTier::Near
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

    /// Number of providers registered for `model_name`.
    #[cfg(any(test, feature = "test-utils"))]
    pub async fn provider_count(&self, model_name: &str) -> usize {
        let mappings = self.provider_mappings.read().await;
        mappings
            .model_to_providers
            .get(model_name)
            .map_or(0, Vec::len)
    }

    /// Whether any provider is registered for `model_name`.
    #[cfg(any(test, feature = "test-utils"))]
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
    #[cfg(any(test, feature = "test-utils"))]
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

    /// Registers an out-of-band provider. The provider is recorded in [`Self::pinned_providers`] so
    /// each discovery refresh re-attaches it after rebuilding discovered
    /// backends, and its name is added to [`Self::pinned_models`] so refresh
    /// guards never evict it.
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

    /// Install the attested third-party reconciler (first call wins).
    pub fn set_attested_3p_reconciler(&self, reconciler: Arc<dyn Attested3pReconciler>) {
        let _ = self.attested_3p_reconciler.set(reconciler);
    }

    /// Reconcile attested third-party providers with the active catalog rows.
    /// A failed read keeps whatever is live, and so does a successful but empty
    /// read while attested providers are held (treated like a failed read).
    pub async fn sync_attested_3p_providers(&self, source: &dyn ExternalModelsSource) {
        let Some(reconciler) = self.attested_3p_reconciler.get() else {
            return;
        };
        match source.fetch_attested_3p_models().await {
            Ok(rows) => {
                let held = self
                    .pinned_models
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                if rows.is_empty() && held > 0 {
                    warn!(
                        failure_kind = "empty_catalog",
                        held_providers = held,
                        "Attested catalog returned no rows; keeping existing providers"
                    );
                    return;
                }
                reconciler.reconcile(self, rows).await
            }
            Err(e) => warn!(
                error_message_len = e.len(),
                "Failed to refresh attested 3P models"
            ),
        }
    }

    /// Whether `model_name` is currently registered as a **pinned** (out-of-band)
    /// provider. The admin PATCH path uses this to avoid tearing down a pinned
    /// provider (e.g. Chutes): pinned providers are registered from config at
    /// startup and are not re-registered by the DB-discovery (inference-url /
    /// external) paths, so unregistering one on a metadata/activation update would
    /// leave an active catalog row with no serving provider until restart.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn is_pinned(&self, model_name: &str) -> bool {
        self.pinned_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(model_name)
    }

    /// Register multiple providers for multiple models (useful for testing)
    /// Also populates model_pub_key_mapping by fetching attestation reports
    /// Fetches attestation reports for both ECDSA and Ed25519 to support both signing algorithms
    #[cfg(any(test, feature = "test-utils"))]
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
                // Don't clobber a pinned (attested) provider (see register_pinned_provider).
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

    /// Called after the embedding signature fetch or explicit unpin. A later
    /// signature miss only needs to know whether the provider supported signing.
    pub async fn finish_embedding(&self, id: &str) {
        let provider = self.chat_id_mapping.write().await.remove(id);
        if let Some(provider) = provider {
            if !provider.supports_chat_signatures() {
                self.unsigned_embeddings.insert(id.to_owned(), ()).await;
            } else {
                self.unsigned_embeddings.invalidate(id).await;
            }
        }
    }

    pub(crate) async fn serving_provider_lacks_signatures(&self, id: &str) -> bool {
        match self.get_provider_by_chat_id(id).await {
            Some(provider) => !provider.supports_chat_signatures(),
            None => self.unsigned_embeddings.contains_key(id),
        }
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

        // An admitted request is served only by a provider whose type a route
        // candidate names.
        let route = crate::usage_sink::admitted_route();
        let providers = match &route {
            Some(route) => providers
                .into_iter()
                .filter(|candidate| route.names(candidate.provider_source()))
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
        // (context_overflow, demoted, tier_rank, latency_demoted, capacity_rank, source_rank):
        // prefer capable, healthy, NEAR, fast, best-fit window.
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
            // capacity_rank, source_rank). Lower = preferred. Tier ranks above latency
            // so backups stay backups: a slow-but-healthy NEAR still leads an attested
            // fallback, while a slow replica still sheds to faster siblings of its own
            // tier. The trailing capacity rank orders BEST-FIT within an otherwise-equal
            // group: providers of one trust tier that declare different windows (an
            // attested third-party fallback next to another, say) are tried smallest
            // sufficient window first. Inside the OVERFLOW group the rank inverts to
            // biggest-window-first: when the (over-)estimate exceeds every declared
            // window, the provider closest to fitting is tried before a guaranteed-400
            // one. Providers sharing one window (or declaring none) order exactly as
            // before.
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
    /// model's context length", "input length ... exceeds"). A sibling
    /// provider (a third-party fallback, say) may have a bigger window — so,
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
            AttestationError::NotSupported(_) => "not_supported",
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
            E::SnpVerificationFailed(_) => "snp_verification_failed",
            E::SnpKdsUnavailable(_) => "snp_kds_unavailable",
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
    pub fn sanitize_error_message(error: &str) -> String {
        let mut sanitized = scrub_python_object_reprs(error);

        // Remove URLs (http://..., https://...)
        let url_regex = Regex::new(r"https?://[^\s)]+").expect("the literal pattern is valid");
        sanitized = url_regex
            .replace_all(&sanitized, "[URL_REDACTED]")
            .to_string();

        // Remove standalone IP addresses with ports (e.g., 192.168.0.1:8000)
        let ip_port_regex = Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}:\d+\b")
            .expect("the literal pattern is valid");
        sanitized = ip_port_regex
            .replace_all(&sanitized, "[IP_REDACTED]")
            .to_string();

        // Remove standalone IP addresses (e.g., 192.168.0.1)
        let ip_regex =
            Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b").expect("the literal pattern is valid");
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

    async fn non_chat_providers(
        &self,
        model: &str,
        key: Option<&str>,
        ephemeral: bool,
    ) -> Result<Option<Vec<Arc<InferenceProviderTrait>>>, (u16, String)> {
        let hints = ChatRoutingHints::default();
        if !ephemeral {
            return Ok(self.get_providers_with_fallback(model, key, &hints).await);
        }

        let pinned = self
            .resolve_ephemeral_provider(model, key, &hints)
            .await
            .map_err(|error| match error {
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } => (status_code, message),
                _ => (503, "Ephemeral provider unavailable".to_string()),
            })?;

        Ok(Some(vec![pinned]))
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

    #[expect(
        clippy::too_many_arguments,
        reason = "one retry loop parameterised by operation, routing and provider call"
    )]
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
        // Declared context capacities of the candidates: the `provider_ctx`
        // metric tag and the context-length-400 fall-through below read them.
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
            // Try each provider in order until one succeeds
            for (attempt, provider) in providers.iter().enumerate() {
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
                        crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                        |seconds| route_limits::completion_timeout(operation_name, seconds),
                        provider_fn(provider.clone()),
                    )
                };
                let result = dispatch().await;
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
                            && self.served_via_fallback(attempt, provider, has_near_primary);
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
                                    &format!("provider_ctx:{provider_ctx}"),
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
                            self.served_via_fallback(attempt, provider, has_near_primary);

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
                            // window exists (e.g. a third-party fallback with a
                            // larger window): an under-estimated request then self-heals, the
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
                        // long request whose larger-window provider 503s (queue full) and
                        // whose smaller-window one then 400s: keeping the 503 lets the outer round retry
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
            let initial = self.retry_initial_delay.get().copied();
            let delay = if is_rate_limit {
                let exp = initial
                    .unwrap_or(RATE_LIMIT_INITIAL_DELAY)
                    .saturating_mul(1 << (retry_count - 1).min(3));
                exp.min(RATE_LIMIT_MAX_DELAY)
            } else {
                let exp = initial
                    .unwrap_or(CONNECTION_INITIAL_DELAY)
                    .saturating_mul(1 << (retry_count - 1).min(3));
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
                    last_error = Some(Self::more_telling_attestation_error(last_error, error));
                }
            }
        }
        Err(last_error.unwrap_or(AttestationError::ProviderNotFound(model)))
    }

    /// Pick the error to report when several providers were tried. A fetch
    /// failure on our side outranks "no provider", "no such signer" and "cannot
    /// be attested", so a later provider that merely lacks the signer or
    /// never attests cannot hide it.
    /// "No provider" outranks "no such signer": a provider
    /// with nothing serving may be the one that holds the signer.
    fn more_telling_attestation_error(
        kept: Option<AttestationError>,
        next: AttestationError,
    ) -> AttestationError {
        fn rank(error: &AttestationError) -> u8 {
            match error {
                AttestationError::NotSupported(_) => 0,
                AttestationError::SigningAddressNotFound(_) => 1,
                AttestationError::ProviderNotFound(_) => 2,
                AttestationError::FetchError(_)
                | AttestationError::InvalidResponse(_)
                | AttestationError::Unknown(_) => 3,
            }
        }
        match kept {
            Some(kept) if rank(&kept) > rank(&next) => kept,
            _ => next,
        }
    }

    async fn attestation_providers_for_model(
        &self,
        model: &str,
    ) -> Result<Vec<Arc<InferenceProviderTrait>>, AttestationError> {
        self.provider_mappings
            .read()
            .await
            .model_to_providers
            .get(model)
            .cloned()
            .ok_or_else(|| AttestationError::ProviderNotFound(model.to_owned()))
    }

    pub async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        let providers = self.attestation_providers_for_model(&model).await?;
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
                    last_error = Some(Self::more_telling_attestation_error(
                        last_error,
                        AttestationError::FetchError("Ephemeral discovery timed out".into()),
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
                Err(error) => {
                    last_error = Some(Self::more_telling_attestation_error(last_error, error));
                }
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
    /// A NEAR fleet with no serving backends is left out of the report, but any
    /// other fleet failure still fails the whole NEAR group.
    pub async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
        provider_filter: Option<inference_providers::ProviderFilter>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        let all_providers = self.attestation_providers_for_model(&model).await?;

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

        // A model can have multiple NEAR inference URLs, each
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
            last_error = Some(Self::more_telling_attestation_error(last_error, error));
        }

        Err(last_error.unwrap_or(AttestationError::ProviderNotFound(model)))
    }

    /// Set `hints.estimated_tokens` to the prompt estimate the routing sort
    /// compares against provider capacities:
    /// `ceil(countable_input × factor) + media/template overhead`. Input
    /// only: `max_tokens` is never counted, and no tokenizer is called.
    ///
    /// Runs ONLY for models whose providers declare ≥2 distinct context
    /// capacities (a third-party fallback with its own window) — for every other
    /// model this is a no-op and the hint keeps its original (PR #838)
    /// semantics, so their routing is unchanged. The estimate is computed
    /// here, from the full request (text + tools + media + template
    /// overhead), NOT taken from the service-side hint — keeping the richer
    /// accounting scoped to models with differing windows only.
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
        tracing::debug!(
            model_id = %model_id,
            required_tokens = required,
            "Refined context requirement"
        );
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

    /// Refine `hints` for the capacity sort and set `params.routing`'s size
    /// from the same formula, for every model: it gates TTFT learning.
    /// Both chat paths call this.
    async fn apply_context_routing(
        &self,
        model_id: &str,
        params: &mut ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        self.refine_context_requirement(model_id, params, hints)
            .await;
        params.routing = context_routing::routing_context(params);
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
        // (no-op for single-capacity models), and set the typed routing
        // context.
        self.apply_context_routing(&model_id, &mut params, &mut hints)
            .await;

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
                    let params = params_for_provider.clone();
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

        let pending = route_limits::UnclaimedStream::new(provider, request_hash);
        let stream = pending.track(stream, self.clone());
        let mut peekable = StreamingResultExt::peekable(stream);

        // Control events (blank lines, comments — no parsed chunk) may
        // precede the first data chunk. Consume and stash them so the peek
        // below sees the first parsed chunk; they are re-attached in order
        // since their raw bytes are part of the signed stream (issue #701).
        // Bounded by MAX_LEADING_CONTROL_EVENTS so a keepalive-only upstream
        // can't stall stream return or grow the stash unbounded — past the
        // cap the routing wrapper can still discover the ID during consumption.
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

        if let Some(Err(error)) = peekable.peek().await {
            return Err(error.clone());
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
        // Non-streaming requests may carry policy hints, but do not carry the
        // stream-side prefix hash or token estimate. Multi-capacity models still get context routing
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
        // (no-op for single-capacity models), and set the typed routing
        // context.
        self.apply_context_routing(&model_id, &mut params, &mut hints)
            .await;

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
                    let params = params_for_provider.clone();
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
    ) -> Result<AttributedSystemOne, CompletionError> {
        let hints = ChatRoutingHints::default();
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
                params
                    .extra
                    .get(encryption_headers::KEY_MODE)
                    .and_then(|value| value.as_str())
                    == Some("ephemeral"),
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

        let ephemeral = params
            .extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(&model_id, model_pub_key, ephemeral)
            .await
            .map_err(|(status_code, message)| RerankError::HttpError {
                status_code,
                message,
            })? {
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
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| RerankError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.rerank(params.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        self.store_chat_id_mapping(response.id.clone(), provider.clone())
                            .await;
                    }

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

        let ephemeral = extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(model, model_pub_key, ephemeral)
            .await
            .map_err(
                |(status_code, message)| inference_providers::EmbeddingError::HttpError {
                    status_code,
                    message,
                },
            )? {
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
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| inference_providers::EmbeddingError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.embeddings_raw(body.clone(), extra.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        let pq = is_e2ee_v4
                            && matches!(
                                extra
                                    .get(encryption_headers::SIGNING_ALGO)
                                    .and_then(|v| v.as_str()),
                                Some("ml-dsa-65" | "ml-dsa-87")
                            );
                        match inference_providers::v4_receipt_id(&response) {
                            Ok(id) => self.store_chat_id_mapping(id, provider.clone()).await,
                            // A completed PQ response is still billable without a receipt.
                            Err(_) if pq => {}
                            Err(error) => {
                                return Err(inference_providers::EmbeddingError::RequestFailed(
                                    error,
                                ))
                            }
                        }
                    } else if let Some(embedding_id) =
                        inference_providers::extract_json_response_id(&response)
                    {
                        self.store_chat_id_mapping(embedding_id, provider).await;
                    }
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
        body: serde_json::Value,
    ) -> Result<
        (
            inference_providers::responses_raw::ResponsesRawResponse,
            crate::usage::ProviderAttribution,
        ),
        CompletionError,
    > {
        let providers = self
            .get_providers_with_fallback(model, None, &ChatRoutingHints::default())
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
        let attribution = served_provider_attribution(provider.as_ref(), false);
        crate::usage_sink::sent_to(provider.provider_source());
        let response = route_limits::bound_attempt(
            crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
            |seconds| route_limits::completion_timeout("responses_raw", seconds),
            provider.responses_raw(body),
        )
        .await;
        let response = response?;
        Ok((response, attribution))
    }

    /// Dispatch one native Anthropic request without retrying or crossing
    /// protocol/provider boundaries.
    pub async fn anthropic_raw(
        &self,
        model: &str,
        request: AnthropicRawRequest,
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
        crate::usage_sink::sent_to(provider.provider_source());
        let response = route_limits::bound_attempt(
            crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
            |seconds| AnthropicRawError::Transport(route_limits::timeout_message(seconds)),
            provider.anthropic_raw(request),
        )
        .await;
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
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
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

        let ephemeral = params
            .extra
            .get(encryption_headers::KEY_MODE)
            .and_then(|mode| mode.as_str())
            == Some("ephemeral");
        let providers = match self
            .non_chat_providers(&model_id, model_pub_key, ephemeral)
            .await
            .map_err(
                |(status_code, message)| inference_providers::ScoreError::HttpError {
                    status_code,
                    message,
                },
            )? {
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
                crate::usage_sink::attempt_timeout_ms(provider.provider_source()),
                |seconds| inference_providers::ScoreError::HttpError {
                    status_code: 504,
                    message: route_limits::timeout_message(seconds),
                },
                provider.score(params.clone(), request_hash.clone()),
            )
            .await
            {
                Ok(response) => {
                    if ephemeral {
                        self.store_chat_id_mapping(response.id.clone(), provider.clone())
                            .await;
                    }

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

        // Extract and remove per-model api_key / api_key_ref after validating the
        // complete raw shape, then deserialize the remaining backend-specific
        // configuration.
        let per_model_api_key = provider_config
            .as_object_mut()
            .and_then(|obj| obj.remove("api_key"))
            .and_then(|v| v.as_str().map(String::from));
        let api_key_ref = provider_config
            .as_object_mut()
            .and_then(|obj| obj.remove("api_key_ref"))
            .and_then(|v| v.as_str().map(String::from));
        // A row that names its key is served only with that key: never a stored
        // key (including the "***" placeholder) or a server key in its place.
        if let Some(key_ref) = api_key_ref {
            let Some(key) = self.external_configs.provider_keys.get(&key_ref) else {
                tracing::warn!(
                    model = %model_name,
                    api_key_ref = %key_ref,
                    "api_key_ref not in EXTERNAL_PROVIDER_KEYS; provider not registered"
                );
                return Err(format!(
                    "api_key_ref '{key_ref}' is not configured in EXTERNAL_PROVIDER_KEYS"
                ));
            };
            let config: ProviderConfig = serde_json::from_value(provider_config)
                .map_err(|e| format!("Failed to parse provider config: {e}"))?;
            return Ok(self.build_external_provider(model_name, config, key.clone()));
        }
        // The catalog returns a stored key as "***", so a row with a key and no
        // `api_key_ref` has no usable key here. Fail closed rather than send the
        // placeholder upstream or fall back to a server key.
        if per_model_api_key.as_deref() == Some(crate::common::REDACTED_API_KEY) {
            tracing::warn!(
                model = %model_name,
                "providerConfig has a stored api_key but no api_key_ref; provider not registered. \
                 Set api_key_ref on the model's providerConfig"
            );
            return Err("providerConfig has a stored api_key but no api_key_ref; \
                 set api_key_ref to a key configured in EXTERNAL_PROVIDER_KEYS"
                .to_string());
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
                     for any other base_url set 'api_key_ref' in the model's providerConfig",
                    backend_type
                )
            })?;

        Ok(self.build_external_provider(model_name, config, api_key))
    }

    fn build_external_provider(
        &self,
        model_name: &str,
        config: ProviderConfig,
        api_key: String,
    ) -> (Arc<InferenceProviderTrait>, String) {
        let backend_type = match &config {
            ProviderConfig::OpenAiCompatible { .. } => "openai_compatible",
            ProviderConfig::Anthropic { .. } => "anthropic",
            ProviderConfig::Gemini { .. } => "gemini",
            ProviderConfig::TypeSafe { .. } => "typesafe",
        }
        .to_string();
        let external_config = ExternalProviderConfig {
            model_name: model_name.to_string(),
            provider_config: config,
            api_key,
            timeout_seconds: self.external_configs.timeout_seconds,
        };
        let provider =
            Arc::new(ExternalProvider::new(external_config)) as Arc<InferenceProviderTrait>;
        (provider, backend_type)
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

        // A successful but empty catalog while the pool holds providers is treated like
        // a failed read: keep the mappings. A cold start with an empty catalog stays empty.
        if valid_model_names.is_empty()
            && !self
                .provider_mappings
                .read()
                .await
                .model_to_providers
                .is_empty()
        {
            warn!(
                failure_kind = "empty_catalog",
                "Catalog returned no models; keeping existing providers"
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
        let existing_cache = self.inference_url_providers.read().await;
        let mut reused: Vec<(String, String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut needs_creation: Vec<(String, String, Option<u32>)> = Vec::new();

        for (model_name, url, context_length) in &models {
            if let Some(existing) = existing_cache.get(url) {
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
                        // Read before the cycle starts: a push applied
                        // meanwhile makes this cycle's push stale.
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
                // Applied as one versioned push: if another push landed after
                // this cycle began, it is newer, so this one is discarded.
                let applied = provider.apply_discovery(inference_providers::DiscoveryPush {
                    generation,
                    count: outcome.backend_count,
                    keys: outcome.key_index_map(),
                    known_keys: outcome.homogeneous_pubkeys(),
                    complete: outcome.replaced_state,
                });
                if !applied {
                    info!(
                        model = %model_name,
                        backend_count = outcome.backend_count,
                        "Discovery push older than an applied one; discarded"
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
            for (model_name, providers) in
                Self::merge_discovered_and_pinned(model_providers, &pinned_providers)
            {
                mappings.model_to_providers.insert(model_name, providers);
            }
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

                    pool.sync_attested_3p_providers(source.as_ref()).await;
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
        self.unsigned_embeddings.invalidate_all();
        self.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.inference_url_providers.write().await.clear();

        info!(model_count, "Inference provider pool shutdown completed");
    }
}

#[cfg(test)]
mod tests;
