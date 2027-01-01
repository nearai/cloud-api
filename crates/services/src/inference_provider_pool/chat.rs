//! Chat completions, streaming and not.

use super::failover::BudgetOperation;
use super::failover::{TTFT_EWMA_ALPHA_STABLE, TTFT_EWMA_ALPHA_WARMUP, TTFT_WARMUP_SAMPLES};
use super::*;
use crate::common::encryption_headers;
use inference_providers::models::CompletionError;
use inference_providers::{ChatCompletionParams, StreamingResult, StreamingResultExt};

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

impl InferenceProviderPool {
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
}
