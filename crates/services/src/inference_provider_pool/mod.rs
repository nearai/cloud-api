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

mod discovery;
mod error_classify;
mod refresh;
#[cfg(test)]
use discovery::{
    apply_pin_update, backend_probe, collect_probe_results, probe_plan, tee_identity, BackendProbe,
    ChannelBinding, PinUpdate, ALGOS, PINNED_PROBE_TIMEOUT, PROBE_CONCURRENCY,
};
use discovery::{record_backend_key_divergence, DiscoveryOutcome, PoolBackendVerifier};
pub use error_classify::scrub_python_object_reprs;
use error_classify::{record_provider_attempt, ProviderAttemptMetric, ProviderAttemptResult};
pub use refresh::{Attested3pReconciler, Attested3pRow, ExternalModelsSource};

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
