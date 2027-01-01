use super::error_classify::{
    record_provider_attempt, ProviderAttemptMetric, ProviderAttemptResult,
};
use super::provider_attribution::served_provider_attribution;
use super::provider_attribution::ServedProviderResult;
use super::*;
use inference_providers::models::CompletionError;
use inference_providers::ChatCompletionParams;

#[derive(Clone, Copy)]
pub(super) enum BudgetOperation {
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

/// EMA α for TTFT during warmup (first TTFT_WARMUP_SAMPLES observations).
pub(super) const TTFT_EWMA_ALPHA_WARMUP: f64 = 0.5;

/// EMA α for TTFT after warmup (stable tracking).
pub(super) const TTFT_EWMA_ALPHA_STABLE: f64 = 0.1;

/// Observations before switching from warmup to stable α.
pub(super) const TTFT_WARMUP_SAMPLES: u32 = 8;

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
pub(super) struct ProviderLatencyState {
    /// Exponential moving average of TTFT in milliseconds.
    pub(super) ttft_ewma_ms: f64,
    /// Number of TTFT samples used in the EMA (for warmup α adjustment).
    pub(super) ttft_samples: u32,
    /// Maximum context length (tokens) this provider is configured to handle.
    /// None = no limit configured; treat as unlimited.
    pub(super) max_context_tokens: Option<u32>,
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

impl InferenceProviderPool {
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

    /// Get providers with load balancing support
    ///
    /// This function handles provider selection based on model_id and optional model_pub_key:
    /// - Gets providers by model_id first
    /// - If model_pub_key is provided: Filters providers by public key
    /// - Applies round-robin load balancing
    ///
    /// Returns providers with the round-robin selected one first, followed by others for fallback.
    pub(super) async fn get_providers_with_fallback(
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
    pub(super) const STREAMING_OPERATIONS: &'static [&'static str] = &["chat_completion_stream"];

    pub(super) fn filter_streaming_capable(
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
    pub(super) fn filter_client_e2ee_capable(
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
    pub(super) async fn retry_with_fallback<T, F, Fut>(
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
    pub(super) async fn retry_with_fallback_caps<T, F, Fut>(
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

    pub(super) async fn non_chat_providers(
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

    pub(super) async fn resolve_ephemeral_provider(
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
    pub(super) async fn retry_with_fallback_inner<T, F, Fut>(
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
    pub(super) async fn refine_context_requirement(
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
    pub(super) async fn apply_context_routing(
        &self,
        model_id: &str,
        params: &mut ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        self.refine_context_requirement(model_id, params, hints)
            .await;
        params.routing = context_routing::routing_context(params);
    }
}
