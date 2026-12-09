pub mod affinity;
pub mod cache_salt;
pub(crate) mod concurrency;
pub mod ports;
mod tool_results;

use crate::attestation::ports::AttestationServiceTrait;
use crate::attestation::STREAM_SIGNATURE_STORE_TIMEOUT;
use crate::inference_provider_pool::InferenceProviderPool;
use crate::models::ModelsRepository;
use crate::responses::models::ResponseId;
use crate::usage::{
    five_minute_cache_write_rate, CacheWriteBilling, RecordUsageServiceRequest, TextServiceTier,
    UsageServiceTrait,
};
use inference_providers::{ChatMessage, MessageRole, SSEEvent, StreamChunk, StreamingResult};
use moka::future::Cache;
use std::sync::Arc;
use uuid::Uuid;

// Create a new stream that intercepts messages, but passes the original ones through
use crate::metrics::{consts::*, MetricsServiceTrait};
use futures_util::{Future, Stream};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tracing::Instrument;

/// A raw provider terminal marker is only expected to contain `data: [DONE]`
/// plus its SSE line ending. Bound it before accepting it as a signed terminal
/// event so malformed padding cannot be retained or signed.
pub const MAX_PROVIDER_DONE_EVENT_BYTES: usize = 64;
const DEEPSEEK_V4_FLASH_MODEL: &str = "deepseek-ai/DeepSeek-V4-Flash";
const METRIC_ESTIMATED_STREAM_USAGE: &str = "cloud_api.usage.estimated_stream";

type FinalizeFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

enum StreamState {
    Streaming,
    AwaitingDoneSeparator { marker_len: usize },
    Finalizing(FinalizeFuture),
    Done,
}

fn sse_event_has_terminating_separator(event: &SSEEvent) -> bool {
    event.raw_bytes.ends_with(b"\n\n") || event.raw_bytes.ends_with(b"\r\n\r\n")
}

fn is_sse_event_separator(event: &SSEEvent) -> bool {
    event.chunk.is_none()
        && !event.raw_bytes.is_empty()
        && event
            .raw_bytes
            .iter()
            .all(|byte| matches!(*byte, b'\r' | b'\n'))
}

/// Hash inference ID to UUID deterministically using MD5 (v5)
/// Takes the full ID including prefix (e.g., "chatcmpl-abc123") and returns a stable UUID
pub fn hash_inference_id_to_uuid(full_id: &str) -> Uuid {
    Uuid::new_v5(&Uuid::NAMESPACE_DNS, full_id.as_bytes())
}

/// Get input bucket tag based on token count for metrics breakdown
/// Buckets: 0-1k, 1-4k, 4-16k, 16-32k, 32-64k, 64-128k, 128k+
/// Per-request prefix-cache hit rate as a percentage (cache-read / prompt
/// tokens). `None` when there are no prompt tokens (avoids div-by-zero and keeps
/// empty-prompt requests out of the distribution). `cached` is already clamped to
/// `[0, prompt]` by `TokenUsage::cached_tokens()`, so the result is in `[0, 100]`.
fn cache_hit_rate_percent(cached_tokens: i32, prompt_tokens: i32) -> Option<f64> {
    if prompt_tokens <= 0 {
        return None;
    }
    // Clamp to [0, prompt] so the result is provably within [0, 100], even if a
    // provider ever reports cached > prompt. `TokenUsage::cached_tokens()` already
    // clamps to this range, so this is belt-and-suspenders.
    let cached = cached_tokens.clamp(0, prompt_tokens);
    Some((cached as f64 / prompt_tokens as f64) * 100.0)
}

fn spawn_usage_write<F>(
    handle: &tokio::runtime::Handle,
    write: F,
    inference_id: Uuid,
    hard_cap: Duration,
) -> tokio::task::JoinHandle<()>
where
    F: Future<Output = Result<(), crate::usage::UsageError>> + Send + 'static,
{
    handle.spawn(crate::detached::track(async move {
        match tokio::time::timeout(hard_cap, write).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                tracing::error!(%inference_id, error_kind = "usage_write_failed", "Failed to record usage");
            }
            Err(_) => {
                crate::usage_sink::count_unpublished("write_timeout");
                tracing::error!(
                    %inference_id,
                    error_kind = "usage_write_timeout",
                    timeout_seconds = hard_cap.as_secs_f64(),
                    "Usage write exceeded hard cap"
                );
            }
        }
    }))
}

fn get_input_bucket(token_count: i32) -> &'static str {
    match token_count {
        0..=1000 => "0-1k",
        1001..=4000 => "1-4k",
        4001..=16000 => "4-16k",
        16001..=32000 => "16-32k",
        32001..=64000 => "32-64k",
        64001..=128000 => "64-128k",
        _ => "128k+",
    }
}

struct InterceptStream<S>
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    inner: S,
    attestation_service: Arc<dyn AttestationServiceTrait>,
    usage_service: Arc<dyn UsageServiceTrait + Send + Sync>,
    metrics_service: Arc<dyn MetricsServiceTrait>,
    // IDs for usage tracking (database) and tracing
    request_id: Uuid,
    budget_id: Option<Uuid>,
    organization_id: Uuid,
    workspace_id: Uuid,
    api_key_id: Uuid,
    model_id: Uuid,
    inference_type: crate::usage::ports::InferenceType,
    service_start_time: Instant,
    provider_start_time: Instant,
    first_token_received: bool,
    first_token_time: Option<Instant>,
    /// Time to first token in milliseconds (captured for DB storage)
    ttft_ms: Option<i32>,
    /// Token count for ITL calculation
    token_count: i32,
    /// Number of parsed stream chunks, including usage-only chunks.
    observed_chunk_count: u32,
    /// Last token time for ITL calculation
    last_token_time: Option<Instant>,
    /// Accumulated inter-token latency for average calculation
    total_itl_ms: f64,
    // Pre-allocated low-cardinality metric tags (for Datadog/OTLP)
    metric_tags: Vec<String>,
    /// Concurrency slot for this request, released when the stream is dropped.
    concurrent_slot: Option<concurrency::ConcurrencySlot>,
    /// Last received usage stats from streaming chunks
    last_usage_stats: Option<inference_providers::TokenUsage>,
    estimated_input_tokens: u32,
    streamed_output_bytes: usize,
    output_bytes_at_last_usage: usize,
    usage_estimate_incomplete_streams: bool,
    /// Last chat ID from streaming chunks (for attestation and inference_id)
    last_chat_id: Option<String>,
    /// Flag indicating the stream reached a terminal SSE marker or inner EOF.
    /// If false when Drop is called, the stream was interrupted — either the client
    /// disconnected mid-stream or the provider returned an error (check `last_error`).
    stream_completed: bool,
    /// Whether the upstream sent its own SSE `[DONE]` marker. When false,
    /// the API route may append one and the provider signature does not cover
    /// the complete public stream.
    saw_upstream_done_marker: bool,
    /// Whether this stream is a negotiated E2EE v4 stream (requires a validated
    /// `encrypted_end` frame before fetching a provider receipt).
    is_e2ee_v4: bool,
    /// Whether a validated E2EE v4 `encrypted_end` frame was observed.
    v4_saw_end: bool,
    /// Whether a validated E2EE v4 `encrypted_abort` frame was observed.
    v4_saw_abort: bool,
    /// Response ID when called from Responses API (for usage tracking FK)
    response_id: Option<ResponseId>,
    /// Id minted for this usage record when it goes to the queue sink; `None` keeps the
    /// database write and its id.
    minted_inference_id: Option<Uuid>,
    /// Canonical name of the model that served the request, for the usage message.
    model_name: String,
    /// Last finish_reason from provider (e.g., "stop", "length", "tool_calls")
    last_finish_reason: Option<inference_providers::FinishReason>,
    /// Last error from provider (for determining stop_reason)
    last_error: Option<inference_providers::CompletionError>,
    state: StreamState,
    /// Whether the model supports TEE attestation (false for external providers)
    attestation_supported: bool,
    /// Whether to fetch/store provider chat signatures before ending the stream.
    store_provider_chat_signature: bool,
    provider_attribution: crate::usage::ProviderAttribution,
    /// Five-minute prompt-cache write price for Anthropic-backed models.
    cache_write_cost_per_token: Option<i64>,
    /// Canonical tier explicitly forwarded for profiled text pricing.
    requested_service_tier: Option<TextServiceTier>,
    /// Last actual tier reported in a streaming chunk.
    provider_service_tier: Option<String>,
    /// Callback to report observed TTFT back to the provider pool for latency-aware
    /// routing. Called once with the backend TTFT (ms) from record_usage_and_metrics.
    latency_reporter: Option<super::inference_provider_pool::ProviderLatencyReporter>,
    /// The request's tenant ids, captured when the stream is built. The
    /// signature fetch runs while the response body is polled, after the
    /// request's own scope has ended.
    tracing_context: Option<inference_providers::tracing_context::TracingContext>,
    /// The caller's API key, captured with the ids above: the signature write at the end
    /// of the stream runs outside the request's scope and is made with this key.
    caller_credential: Option<String>,
}

impl<S> InterceptStream<S>
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    /// Finalize attestation handling before the route sends `[DONE]` to the client.
    /// This stores a provider signature when supported, otherwise releases the
    /// provider-routing pin. The API route handles Gateway signatures separately.
    fn create_signature_future(&self) -> FinalizeFuture {
        let organization_id = self.organization_id;
        let model_id = self.model_id;

        let chat_id = match &self.last_chat_id {
            Some(id) => id.clone(),
            None => {
                tracing::warn!(%organization_id, %model_id, "Cannot store signature: no chat_id received in stream");
                return Box::pin(async {});
            }
        };

        let attestation_service = self.attestation_service.clone();

        // The provider pool pins every streamed chat that has a chat id, even
        // when the authoritative model record says it is non-attested. There is
        // no provider signature to collect in that case, but the normal EOF
        // path still owns releasing the pin before the route signs public bytes.
        if !self.attestation_supported {
            return Box::pin(async move {
                attestation_service
                    .release_chat_signature_pin(&chat_id)
                    .await;
            });
        }

        if !self.store_provider_chat_signature {
            // A route which rewrites the public stream may create a Gateway
            // signature after it has the final public bytes. That signature
            // does not need the provider's dedicated TLS connection, so the
            // completion layer still owns releasing this provider-signature
            // routing pin before it reports normal stream completion.
            return Box::pin(async move {
                attestation_service
                    .release_chat_signature_pin(&chat_id)
                    .await;
            });
        }

        // A provider signature only verifies the exact upstream stream. Do
        // not publish one if the stream reported an error, emitted an E2EE v4
        // `encrypted_abort`, omitted the v4 `encrypted_end` terminal frame on a
        // negotiated v4 stream, or did not carry an upstream `[DONE]` marker.
        if self.last_error.is_some()
            || self.v4_saw_abort
            || !self.saw_upstream_done_marker
            || (self.is_e2ee_v4 && !self.v4_saw_end)
        {
            return Box::pin(async move {
                attestation_service
                    .release_chat_signature_pin(&chat_id)
                    .await;
            });
        }

        let owner = crate::attestation::SignatureOwner {
            organization_id,
            workspace_id: self.workspace_id,
        };
        let store = async move {
            match tokio::time::timeout(
                STREAM_SIGNATURE_STORE_TIMEOUT,
                attestation_service.store_stream_chat_signature_from_provider(owner, &chat_id),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    tracing::error!(%organization_id, %model_id, error_kind = e.kind(), "Failed to store chat signature");
                }
                Err(_elapsed) => {
                    tracing::error!(
                        %organization_id,
                        %model_id,
                        "Timeout storing chat signature after {}s",
                        STREAM_SIGNATURE_STORE_TIMEOUT.as_secs()
                    );
                    // The provider-store implementation normally unpins after
                    // it completes. A timeout cancels that future before its
                    // cleanup runs, so this finalization path must release the
                    // routing pin itself.
                    attestation_service
                        .release_chat_signature_pin(&chat_id)
                        .await;
                }
            }
        };
        // The write of the signature is made with the caller's own key.
        let store = crate::caller_credential::with_optional_caller_credential(
            self.caller_credential.clone(),
            store,
        );
        // Re-enter the request's ids so the fetch carries them upstream.
        match self.tracing_context {
            Some(context) => Box::pin(inference_providers::tracing_context::with_tracing_context(
                context, store,
            )),
            None => Box::pin(store),
        }
    }

    fn begin_finalizing(&mut self) {
        self.stream_completed = true;
        let signature_future = self.create_signature_future();
        self.state = StreamState::Finalizing(signature_future);
    }

    /// Record usage and metrics. Called from Drop to ensure it always runs.
    fn record_usage_and_metrics(&self) {
        let request_id = self.request_id;
        let organization_id = self.organization_id;
        let workspace_id = self.workspace_id;
        let api_key_id = self.api_key_id;
        let model_id = self.model_id;
        let inference_type = self.inference_type;

        // Create span with context BEFORE any early returns so all error logs have context
        let _span = tracing::error_span!(
            "stream_drop",
            %request_id,
            %organization_id,
            %workspace_id,
            %api_key_id,
            %model_id,
            %inference_type
        )
        .entered();

        let mark_unknown = || {
            crate::usage::budget::spawn_unknown_outcome(
                self.usage_service.clone(),
                organization_id,
                self.budget_id,
            );
        };

        let (
            input_tokens,
            output_tokens,
            cache_read_tokens,
            anthropic_cache_write_tokens,
            profiled_cache_write_tokens,
            estimated_usage,
        ) = match &self.last_usage_stats {
            Some(usage) => {
                // Only supplement a snapshot when more output arrived afterwards.
                // A final usage event remains authoritative even if the client
                // disconnects before the terminal marker is read.
                let estimate_output = self.usage_estimate_incomplete_streams
                    && self.last_error.is_none()
                    && self.streamed_output_bytes > self.output_bytes_at_last_usage;
                let output_tokens = if estimate_output {
                    usage.completion_tokens.max(
                        i32::try_from(estimate_tokens_from_bytes(self.streamed_output_bytes))
                            .unwrap_or(i32::MAX),
                    )
                } else {
                    usage.completion_tokens
                };
                (
                    usage.prompt_tokens,
                    output_tokens,
                    usage.cached_tokens(),
                    usage.cache_creation_tokens(),
                    usage.cache_write_tokens(),
                    output_tokens != usage.completion_tokens,
                )
            }
            None => {
                // Keep the existing provider-error policy. A stream with no
                // parsed response gives us no evidence of billable execution.
                if !self.usage_estimate_incomplete_streams
                    || self.last_error.is_some()
                    || (self.last_chat_id.is_none() && self.streamed_output_bytes == 0)
                {
                    mark_unknown();
                    return;
                }
                let input_tokens = i32::try_from(self.estimated_input_tokens).unwrap_or(i32::MAX);
                let output_tokens = if self.streamed_output_bytes == 0 {
                    0
                } else {
                    i32::try_from(estimate_tokens_from_bytes(self.streamed_output_bytes))
                        .unwrap_or(i32::MAX)
                };
                (input_tokens, output_tokens, 0, 0, 0, true)
            }
        };
        let chat_id = self.last_chat_id.clone();

        if input_tokens == 0 && output_tokens == 0 {
            mark_unknown();
            return;
        }

        // Check if we're in a Tokio runtime context
        // Drop can be called outside of an async context (e.g., during shutdown)
        let handle = match tokio::runtime::Handle::try_current() {
            Ok(h) => h,
            Err(_) => {
                tracing::error!("Cannot record usage: no Tokio runtime available");
                return;
            }
        };

        let minted_inference_id = self.minted_inference_id;
        let model_name = self.model_name.clone();
        let inference_id = minted_inference_id.unwrap_or_else(|| {
            chat_id
                .as_deref()
                .map(hash_inference_id_to_uuid)
                .unwrap_or_else(Uuid::new_v4)
        });
        let budget_id = self.budget_id;

        // Create span with full context for async task
        let span = tracing::info_span!(
            "record_usage",
            %request_id,
            %organization_id,
            %workspace_id,
            %api_key_id,
            %model_id,
            %inference_type,
            %inference_id
        );
        let last_finish_reason = self.last_finish_reason.clone();
        let last_error = self.last_error.clone();
        let response_id = self.response_id.clone();
        let usage_service = self.usage_service.clone();
        let mut outcome = crate::usage::budget::OutcomeGuard::new(
            usage_service.clone(),
            organization_id,
            budget_id,
        );
        let metrics_service = self.metrics_service.clone();
        let ttft_ms = self.ttft_ms;

        // Feed TTFT back to the provider pool for latency-aware routing.
        if let (Some(ttft), Some(reporter)) = (self.ttft_ms, &self.latency_reporter) {
            reporter(ttft);
        }

        let e2e_duration = self.service_start_time.elapsed();
        let first_token_time = self.first_token_time;
        let backend_ttft = first_token_time
            .map(|first_token| first_token.duration_since(self.provider_start_time));
        let e2e_ttft =
            first_token_time.map(|first_token| first_token.duration_since(self.service_start_time));
        let stream_completed = self.stream_completed;
        let v4_saw_end = self.v4_saw_end;
        let v4_saw_abort = self.v4_saw_abort;
        let provider_attribution = self.provider_attribution;
        let cache_write = self
            .cache_write_cost_per_token
            .filter(|_| anthropic_cache_write_tokens > 0)
            .map(|cost_per_token| CacheWriteBilling {
                tokens: anthropic_cache_write_tokens,
                cost_per_token,
            });
        let requested_service_tier = self.requested_service_tier;
        let provider_service_tier = self.provider_service_tier.clone();

        let avg_itl_ms = if estimated_usage {
            None
        } else if self.token_count > 0 {
            Some(self.total_itl_ms / self.token_count as f64)
        } else {
            None
        };

        let input_bucket = get_input_bucket(input_tokens);
        let mut metric_tags = self.metric_tags.clone();
        metric_tags.push(format!("{TAG_INPUT_BUCKET}:{input_bucket}"));

        // Keep metrics on the blocking thread and run the database write independently
        // so the two-second wait cannot cancel an in-flight billing transaction.
        let handle_clone = handle.clone();
        let write_handle = handle.clone();
        let write_span = span.clone();
        // Counted from now, before the blocking task is scheduled, so a drain that starts
        // in between still waits for this record.
        let in_flight = crate::detached::hold();
        handle.spawn_blocking(move || {
            let _in_flight = in_flight;
            // These streaming-only TTFT series require the final usage chunk so
            // the real input-token bucket is known. They intentionally exclude
            // streams that produced a first token but ended without billable
            // usage or a response ID (for example, interrupted/error streams),
            // so they are a billable-completion subset of the unbucketed TTFT
            // series rather than a directly comparable population. Emit them
            // before the billing timeout so a stalled usage write cannot also
            // discard already-observed latency telemetry.
            if !estimated_usage {
                let ttft_tags: Vec<&str> = metric_tags.iter().map(|s| s.as_str()).collect();
                if let Some(duration) = backend_ttft {
                    metrics_service.record_latency(
                        METRIC_LATENCY_STREAMING_TTFT_BY_INPUT,
                        duration,
                        &ttft_tags,
                    );
                }
                if let Some(duration) = e2e_ttft {
                    metrics_service.record_latency(
                        METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT,
                        duration,
                        &ttft_tags,
                    );
                }
            }

            handle_clone.block_on(
                async move {
                    let stop_reason = Some(if v4_saw_abort {
                        crate::usage::StopReason::ProviderError
                    } else if v4_saw_end && stream_completed && last_error.is_none() {
                        crate::usage::StopReason::Stop
                    } else if estimated_usage && stream_completed {
                        crate::usage::StopReason::Incomplete
                    } else {
                        crate::usage::StopReason::for_stream_outcome(
                            last_error.as_ref(),
                            stream_completed,
                            last_finish_reason.as_ref(),
                        )
                    });
                    let usage_request = RecordUsageServiceRequest {
                        budget_id,
                        input_tokens,
                        output_tokens,
                        cache_read_tokens,
                        cache_write,
                        profiled_cache_write_tokens,
                        requested_service_tier,
                        provider_service_tier,
                        ttft_ms,
                        avg_itl_ms,
                        inference_id: Some(inference_id),
                        provider_request_id: chat_id,
                        stop_reason,
                        response_id,
                        provider_attribution,
                        // The durable reservation, not a reused provider id, deduplicates settlement.
                        dedupe_on_conflict: false,
                        ..RecordUsageServiceRequest::base(
                            crate::usage::BillingIdentity {
                                organization_id,
                                workspace_id,
                                api_key_id,
                                model_id,
                            },
                            inference_type,
                        )
                    };
                    let usage_write = spawn_usage_write(
                        &write_handle,
                        async move {
                            crate::usage_sink::record(
                                usage_service.as_ref(),
                                usage_request,
                                minted_inference_id,
                                &model_name,
                            )
                            .await?;
                            outcome.disarm();
                            Ok(())
                        }
                        .instrument(write_span),
                        inference_id,
                        Duration::from_secs(30),
                    );
                    match tokio::time::timeout(Duration::from_secs(2), usage_write).await {
                        Ok(Ok(())) => {}
                        Ok(Err(_)) => {
                            tracing::error!(%inference_id, error_kind = "usage_task_failed", "Usage write task failed");
                        }
                        Err(_) => {
                            tracing::warn!(
                                %inference_id,
                                "Usage write still in progress after 2s, continuing in background"
                            );
                        }
                    }

                    // Record metrics
                    let tags: Vec<&str> = metric_tags.iter().map(|s| s.as_str()).collect();
                    if !estimated_usage {
                        metrics_service.record_latency(METRIC_LATENCY_TOTAL, e2e_duration, &tags);
                    }

                    if estimated_usage {
                        metrics_service.record_count(METRIC_ESTIMATED_STREAM_USAGE, 1, &tags);
                    }

                    if let Some(first_token_instant) = first_token_time.filter(|_| !estimated_usage)
                    {
                        let decoding_duration = first_token_instant.elapsed();
                        metrics_service.record_latency(
                            METRIC_LATENCY_DECODING_TIME,
                            decoding_duration,
                            &tags,
                        );

                        let decode_secs = decoding_duration.as_secs_f64();
                        if decode_secs > 0.0 {
                            let tps = output_tokens as f64 / decode_secs;
                            metrics_service.record_histogram(METRIC_TOKENS_PER_SECOND, tps, &tags);
                        }
                    }

                    metrics_service.record_count(METRIC_TOKENS_INPUT, input_tokens as i64, &tags);
                    metrics_service.record_count(METRIC_TOKENS_OUTPUT, output_tokens as i64, &tags);
                    // Prefix-cache-hit observability: cache-read token count
                    // (token-weighted hit rate = cached/input) + per-request
                    // hit-rate distribution.
                    metrics_service.record_count(
                        METRIC_TOKENS_CACHED,
                        cache_read_tokens as i64,
                        &tags,
                    );
                    if let Some(rate) = cache_hit_rate_percent(cache_read_tokens, input_tokens)
                        .filter(|_| !estimated_usage)
                    {
                        metrics_service.record_histogram(METRIC_CACHE_HIT_RATE, rate, &tags);
                    }
                }
                .instrument(span),
            )
        });
    }
}

impl<S> Stream for InterceptStream<S>
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    type Item = Result<SSEEvent, inference_providers::CompletionError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if matches!(&self.state, StreamState::Streaming) {
                match Pin::new(&mut self.inner).poll_next(cx) {
                    Poll::Ready(Some(Ok(event))) => {
                        if event.is_done_marker() {
                            if event.raw_bytes.len() > MAX_PROVIDER_DONE_EVENT_BYTES {
                                let error = inference_providers::CompletionError::CompletionError(
                                    "Malformed SSE stream: [DONE] marker is too large".into(),
                                );
                                self.last_error = Some(error.clone());
                                self.begin_finalizing();
                                return Poll::Ready(Some(Err(error)));
                            }
                            self.saw_upstream_done_marker = true;
                            if sse_event_has_terminating_separator(&event) {
                                self.begin_finalizing();
                            } else {
                                self.state = StreamState::AwaitingDoneSeparator {
                                    marker_len: event.raw_bytes.len(),
                                };
                            }
                            return Poll::Ready(Some(Ok(event)));
                        }

                        // Control events (blank lines, comments) carry no tokens: pass them
                        // through untouched so the route can forward their raw bytes, but keep
                        // them out of TTFT/ITL metrics and chat tracking.
                        if event.chunk.is_none() {
                            return Poll::Ready(Some(Ok(event)));
                        }
                        self.observed_chunk_count = self.observed_chunk_count.saturating_add(1);

                        let now = Instant::now();

                        if !self.first_token_received {
                            self.first_token_received = true;
                            self.first_token_time = Some(now);
                            let backend_ttft = now.duration_since(self.provider_start_time);
                            let e2e_ttft = now.duration_since(self.service_start_time);
                            self.ttft_ms = Some(e2e_ttft.as_millis() as i32);
                            self.last_token_time = Some(now);
                            let tags_str: Vec<&str> =
                                self.metric_tags.iter().map(|s| s.as_str()).collect();
                            self.metrics_service.record_latency(
                                METRIC_LATENCY_TTFT,
                                backend_ttft,
                                &tags_str,
                            );
                            self.metrics_service.record_latency(
                                METRIC_LATENCY_TTFT_TOTAL,
                                e2e_ttft,
                                &tags_str,
                            );
                        } else if let Some(last_time) = self.last_token_time {
                            // Calculate inter-token latency.
                            let itl = now.duration_since(last_time);
                            self.total_itl_ms += itl.as_secs_f64() * 1000.0;
                            self.token_count += 1;
                            self.last_token_time = Some(now);
                        }

                        if let Some(StreamChunk::Chat(ref chat_chunk)) = event.chunk {
                            match chat_chunk.v4_frame_kind {
                                Some(inference_providers::V4SseFrameKind::End) => {
                                    self.v4_saw_end = true;
                                }
                                Some(inference_providers::V4SseFrameKind::Abort) => {
                                    self.v4_saw_abort = true;
                                }
                                Some(inference_providers::V4SseFrameKind::Event) | None => {}
                            }
                            // Track chat_id for attestation (updated on each chunk).
                            if !chat_chunk.id.is_empty() {
                                self.last_chat_id = Some(chat_chunk.id.clone());
                            }

                            for choice in &chat_chunk.choices {
                                if let Some(delta) = &choice.delta {
                                    let tool_call_bytes = delta
                                        .tool_calls
                                        .as_ref()
                                        .into_iter()
                                        .flatten()
                                        .filter_map(|call| call.function.as_ref())
                                        .fold(0usize, |total, function| {
                                            total
                                                .saturating_add(
                                                    function.name.as_ref().map_or(0, String::len),
                                                )
                                                .saturating_add(
                                                    function
                                                        .arguments
                                                        .as_ref()
                                                        .map_or(0, String::len),
                                                )
                                        });
                                    self.streamed_output_bytes =
                                        self.streamed_output_bytes.saturating_add(
                                            delta.content.as_ref().map_or(0, String::len)
                                                + delta
                                                    .reasoning_content
                                                    .as_ref()
                                                    .or(delta.reasoning.as_ref())
                                                    .map_or(0, String::len)
                                                + tool_call_bytes,
                                        );
                                }
                            }

                            // Track usage stats (updated on each chunk that has usage).
                            if let Some(usage) = &chat_chunk.usage {
                                self.last_usage_stats = Some(usage.clone());
                                self.output_bytes_at_last_usage = self.streamed_output_bytes;
                            }

                            if let Some(service_tier) = &chat_chunk.service_tier {
                                self.provider_service_tier = Some(service_tier.clone());
                            }

                            // Track finish_reason from the final chunk (only set once at end).
                            if let Some(choice) = chat_chunk.choices.first() {
                                if let Some(ref reason) = choice.finish_reason {
                                    self.last_finish_reason = Some(reason.clone());
                                }
                            }
                        }
                        return Poll::Ready(Some(Ok(event)));
                    }
                    Poll::Ready(None) => self.begin_finalizing(),
                    Poll::Ready(Some(Err(err))) => {
                        // Capture error for stop_reason in usage recording (handled in Drop).
                        self.last_error = Some(err.clone());
                        return Poll::Ready(Some(Err(err)));
                    }
                    Poll::Pending => return Poll::Pending,
                }
                continue;
            }

            if let StreamState::AwaitingDoneSeparator { marker_len } = &self.state {
                let marker_len = *marker_len;
                match Pin::new(&mut self.inner).poll_next(cx) {
                    Poll::Ready(Some(Ok(event))) if is_sse_event_separator(&event) => {
                        let terminal_len = marker_len.checked_add(event.raw_bytes.len());
                        if terminal_len.is_none_or(|len| len > MAX_PROVIDER_DONE_EVENT_BYTES) {
                            let error = inference_providers::CompletionError::CompletionError(
                                "Malformed SSE stream: [DONE] marker is too large".into(),
                            );
                            self.last_error = Some(error.clone());
                            self.begin_finalizing();
                            return Poll::Ready(Some(Err(error)));
                        }
                        self.begin_finalizing();
                        return Poll::Ready(Some(Ok(event)));
                    }
                    Poll::Ready(None) => {
                        // Preserve the upstream's exact terminal bytes even if it omitted the
                        // optional blank separator after the marker.
                        self.begin_finalizing();
                    }
                    Poll::Ready(Some(Ok(_))) => {
                        let error = inference_providers::CompletionError::CompletionError(
                            "Malformed SSE stream: expected a blank line after [DONE]".into(),
                        );
                        self.last_error = Some(error.clone());
                        self.begin_finalizing();
                        return Poll::Ready(Some(Err(error)));
                    }
                    Poll::Ready(Some(Err(err))) => {
                        self.last_error = Some(err.clone());
                        self.begin_finalizing();
                        return Poll::Ready(Some(Err(err)));
                    }
                    Poll::Pending => return Poll::Pending,
                }
                continue;
            }

            if let StreamState::Finalizing(future) = &mut self.state {
                match future.as_mut().poll(cx) {
                    Poll::Ready(()) => {
                        self.state = StreamState::Done;
                        return Poll::Ready(None);
                    }
                    Poll::Pending => return Poll::Pending,
                }
            }

            return Poll::Ready(None);
        }
    }
}

impl<S> Drop for InterceptStream<S>
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    fn drop(&mut self) {
        // The request no longer occupies a concurrency slot once its stream is
        // gone. Dropping the slot here (rather than leaving it to the implicit
        // field drop after this body) keeps the release at exactly the point the
        // old counter decrement happened; the usage/metrics recording below does
        // not need it.
        std::mem::drop(self.concurrent_slot.take());

        // Every successful finalization path reaches `StreamState::Done` only
        // after it has stored a provider signature or explicitly released the
        // provider-signature routing pin. If the stream is dropped first (for
        // example because an HTTP client disconnects, an upstream error is
        // forwarded, or the finalization future is cancelled), release the
        // pin here. This is intentionally owned by the completion stream:
        // `/v1/responses` consumes this stream internally and only exposes a
        // different response id to its caller, so an HTTP-route guard cannot
        // reliably clean up the provider chat id.
        if !matches!(&self.state, StreamState::Done) {
            if let Some(chat_id) = self.last_chat_id.clone() {
                let attestation_service = self.attestation_service.clone();
                let spawn_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let handle = match tokio::runtime::Handle::try_current() {
                        Ok(handle) => handle,
                        Err(_) => {
                            tracing::error!(%chat_id, "Cannot release signature routing pin: no Tokio runtime available");
                            return;
                        }
                    };
                    std::mem::drop(handle.spawn(async move {
                        attestation_service
                            .release_chat_signature_pin(&chat_id)
                            .await;
                        tracing::debug!(%chat_id, "Released signature routing pin after interrupted stream");
                    }));
                }));
                if spawn_result.is_err() {
                    tracing::error!(
                        "Could not schedule signature routing-pin cleanup during shutdown"
                    );
                }
            }
        }

        // Always record usage in Drop (async, fire-and-forget)
        self.record_usage_and_metrics();
    }
}

/// RAII guard for concurrent request slots.
/// Automatically releases the slot when dropped, ensuring proper cleanup even if the request panics.
/// Use `disarm()` to take ownership of the slot without releasing it (e.g., to transfer it
/// to an `InterceptStream` that will release it on drop).
struct ConcurrentSlotGuard {
    slot: Option<concurrency::ConcurrencySlot>,
}

impl ConcurrentSlotGuard {
    fn new(slot: concurrency::ConcurrencySlot) -> Self {
        Self { slot: Some(slot) }
    }

    /// Disarm the guard and return the slot without releasing it.
    /// Used when transferring slot ownership to `InterceptStream`.
    fn disarm(&mut self) -> Option<concurrency::ConcurrencySlot> {
        self.slot.take()
    }
}

pub struct CompletionServiceImpl {
    pub inference_provider_pool: Arc<InferenceProviderPool>,
    pub attestation_service: Arc<dyn AttestationServiceTrait>,
    pub usage_service: Arc<dyn UsageServiceTrait + Send + Sync>,
    pub metrics_service: Arc<dyn MetricsServiceTrait>,
    pub models_repository: Arc<dyn ModelsRepository>,
    /// Live per-(organization, model) concurrency slots. Entries exist only while
    /// a request holds one, so a counter can never be reset out from under
    /// in-flight requests.
    concurrent_slots: Arc<concurrency::ConcurrencySlots>,
    concurrent_limit: u32,
    usage_estimate_incomplete_streams: bool,
    /// Cache for per-organization concurrent limits (5-minute TTL)
    org_concurrent_limits: Cache<Uuid, u32>,
    /// Cache of model resolution and of access decisions on unlisted models
    /// (30 s TTL), shared with `ModelsServiceImpl` so admin invalidation
    /// clears it.
    model_resolve_cache: crate::models::ModelResolveCache,
    /// Repository for fetching organization concurrent limits
    organization_limit_repository: Arc<dyn ports::OrganizationConcurrentLimitRepository>,
    /// HMAC secret for deriving per-request placement affinity keys (see
    /// `affinity::derive`). `None` when placement is off, in which case
    /// affinity derivation is skipped — but the legacy client-supplied
    /// `x_placement_affinity`/`x_placement_affinity_source` extra keys are
    /// still stripped unconditionally (a deny-list). Never logged.
    affinity_secret: Option<[u8; 32]>,
    /// Separate key for encrypted chat session affinity on the fallback path.
    legacy_session_affinity_secret: Option<[u8; 32]>,
    /// Per-organization access to long-context tiers. `None` until
    /// `with_long_context_access`: every organization may use them.
    long_context_access: Option<Arc<crate::long_context_access::LongContextAccess>>,
}

/// TTL for organization concurrent limit cache (5 minutes)
const ORG_LIMIT_CACHE_TTL_SECS: u64 = 300;

/// Compute a prefix hash from the first PREFIX_HASH_MESSAGES messages for cache-hit routing.
/// We only hash text content (not image URLs) since only text lands in the KV cache.
fn compute_prefix_hash(messages: &[inference_providers::ChatMessage]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for msg in messages
        .iter()
        .take(super::inference_provider_pool::PREFIX_HASH_MESSAGES)
    {
        // Hash role as its debug string since MessageRole doesn't implement Hash.
        format!("{:?}", msg.role).hash(&mut hasher);
        match &msg.content {
            Some(serde_json::Value::String(s)) => s.hash(&mut hasher),
            Some(serde_json::Value::Array(parts)) => {
                for part in parts {
                    if let Some("text") = part.get("type").and_then(|t| t.as_str()) {
                        if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                            text.hash(&mut hasher);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    hasher.finish()
}

fn estimate_tokens_from_bytes(bytes: usize) -> u32 {
    u32::try_from(bytes / 4).unwrap_or(u32::MAX).max(1)
}

fn estimate_text_input_tokens(params: &inference_providers::ChatCompletionParams) -> u32 {
    let chars: usize = params
        .messages
        .iter()
        .map(|message| {
            let content = match &message.content {
                Some(serde_json::Value::String(text)) => text.len(),
                Some(serde_json::Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(|text| text.as_str()))
                    .map(str::len)
                    .sum(),
                _ => 0,
            };
            content + message.reasoning_content.as_ref().map_or(0, String::len)
        })
        .sum();
    estimate_tokens_from_bytes(chars)
}

/// Input-token estimate for a usage row. Prior-turn reasoning is not counted
/// because some adapters drop it before the request is sent.
fn estimate_input_tokens(params: &inference_providers::ChatCompletionParams) -> u32 {
    let estimate = super::inference_provider_pool::estimate_input_with(params, false);
    u32::try_from(
        estimate
            .countable_tokens
            .saturating_add(estimate.uncounted_tokens),
    )
    .unwrap_or(u32::MAX)
}

impl CompletionServiceImpl {
    pub fn new(
        inference_provider_pool: Arc<InferenceProviderPool>,
        attestation_service: Arc<dyn AttestationServiceTrait>,
        usage_service: Arc<dyn UsageServiceTrait + Send + Sync>,
        metrics_service: Arc<dyn MetricsServiceTrait>,
        models_repository: Arc<dyn ModelsRepository>,
        organization_limit_repository: Arc<dyn ports::OrganizationConcurrentLimitRepository>,
    ) -> Self {
        // Live concurrency slots. No TTL and no capacity bound: an entry only
        // exists while a request holds it, and a periodic monitor reports slots
        // held long enough to look like a leak instead of resetting them.
        let concurrent_slots = concurrency::ConcurrencySlots::new();
        concurrency::spawn_slot_monitor(&concurrent_slots, metrics_service.clone());

        // Cache for per-organization concurrent limits with 5-minute TTL
        let org_concurrent_limits = Cache::builder()
            .time_to_live(Duration::from_secs(ORG_LIMIT_CACHE_TTL_SECS))
            .max_capacity(10_000)
            .build();

        Self {
            inference_provider_pool,
            attestation_service,
            usage_service,
            metrics_service,
            models_repository,
            concurrent_slots,
            concurrent_limit: DEFAULT_CONCURRENT_LIMIT,
            usage_estimate_incomplete_streams: true,
            org_concurrent_limits,
            // Private until `with_model_resolve_cache` shares the one owned by
            // `ModelsServiceImpl`; a private cache is NOT cleared by
            // `invalidate_models_cache`, so production wiring must call it.
            model_resolve_cache: crate::models::new_model_resolve_cache(),
            organization_limit_repository,
            affinity_secret: None,
            legacy_session_affinity_secret: None,
            long_context_access: None,
        }
    }

    /// Apply each organization's access to long-context tiers (see
    /// [`crate::long_context_access`]). Production wiring must call it.
    pub fn with_long_context_access(
        mut self,
        access: Arc<crate::long_context_access::LongContextAccess>,
    ) -> Self {
        self.long_context_access = Some(access);
        self
    }

    /// Whether `organization_id` may use the long-context tier of
    /// `model_name` (canonical), from its access policy alone (cached per
    /// organization). It does not depend on whether the model has a long tier
    /// right now: a tier that appears during the request is still covered,
    /// and the pool enforces the answer only where a tier boundary exists.
    async fn resolve_long_context_allowed(&self, organization_id: Uuid, model_name: &str) -> bool {
        // Without a platform decision where one is required the long tier stays closed.
        self.try_resolve_long_context_allowed(organization_id, model_name)
            .await
            .unwrap_or(false)
    }

    /// [`Self::resolve_long_context_allowed`], with an internal error when the platform
    /// decides every request and none is in scope.
    async fn try_resolve_long_context_allowed(
        &self,
        organization_id: Uuid,
        model_name: &str,
    ) -> Result<bool, ports::CompletionError> {
        // The platform's answer for this request, when it carries the policy.
        if let Some(policy) = crate::request_policy::current_request_policy() {
            return Ok(policy.long_context.allows(model_name));
        }
        if crate::request_policy::policy_missing("long_context") {
            return Err(ports::CompletionError::InternalError(
                "No platform decision for this request".to_string(),
            ));
        }
        Ok(match &self.long_context_access {
            Some(access) => access.is_allowed(organization_id, model_name).await,
            None => true,
        })
    }

    /// The routing flag for a chat request, or the typed error when the
    /// request needs more context than its organization may use. Checked
    /// before a concurrency slot is taken or any provider is called.
    async fn long_context_routing(
        &self,
        organization_id: Uuid,
        chat_params: &inference_providers::ChatCompletionParams,
    ) -> Result<bool, ports::CompletionError> {
        let allowed = self
            .try_resolve_long_context_allowed(organization_id, &chat_params.model)
            .await?;
        match self
            .inference_provider_pool
            .long_context_limit_exceeded(chat_params, allowed)
        {
            None => Ok(allowed),
            Some(limit) => {
                // Ids, the model name and numbers only.
                tracing::info!(
                    %organization_id,
                    model = %chat_params.model,
                    limit,
                    "Rejected a request above the organization's long-context limit"
                );
                let err = ports::CompletionError::ContextLengthExceeded { limit };
                self.record_error(&err, Some(&chat_params.model));
                Err(err)
            }
        }
    }

    /// [`ports::CompletionServiceTrait::check_long_context_limit`]: the size
    /// check of [`Self::long_context_routing`] for a request that is not
    /// dispatched yet. Builds the size-relevant parameters (messages, tools)
    /// only for an organization that may not use the model's long tier.
    async fn check_long_context_limit_impl(
        &self,
        request: &ports::CompletionRequest,
    ) -> Result<(), ports::CompletionError> {
        // An unknown model or a failed lookup fails here, with dispatch's
        // error, before the caller's other paid work.
        let model = self
            .resolve_request_model(
                &request.model,
                crate::models::ModelCaller::Organization(request.organization_id),
            )
            .await?;
        if self
            .try_resolve_long_context_allowed(request.organization_id, &model.model_name)
            .await?
        {
            return Ok(());
        }
        // As dispatch: tool definitions that typed parsing cannot read stay
        // in `extra`, are forwarded as is, and count toward the size.
        let mut extra = request.extra.clone();
        let (tools, _) = Self::extract_tools_from_extra(&mut extra);
        let params = inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: request.request_priority,
            model: model.model_name.clone(),
            messages: Self::prepare_chat_messages(&request.messages),
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: None,
            tools,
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
            extra,
        };
        self.long_context_routing(request.organization_id, &params)
            .await
            .map(|_| ())
    }

    /// Resolve the request's model for `caller`, recording and returning the
    /// request error for an unknown model or a failed lookup.
    async fn resolve_request_model(
        &self,
        requested: &str,
        caller: crate::models::ModelCaller,
    ) -> Result<crate::models::ModelWithPricing, ports::CompletionError> {
        match self.resolve_model_cached(requested, caller).await {
            Ok(Some(model)) => Ok(model),
            Ok(None) => {
                let err = ports::CompletionError::InvalidModel(format!(
                    "Model '{requested}' not found. It's not a valid model name or alias."
                ));
                // Do not record the invalid model name in metrics to avoid high cardinality
                self.record_error(&err, None);
                Err(err)
            }
            Err(e) => {
                let err =
                    ports::CompletionError::InternalError(format!("Failed to resolve model: {e}"));
                // Do not record the possibly invalid model name in metrics
                self.record_error(&err, None);
                Err(err)
            }
        }
    }

    /// Share the model-resolve cache owned by `ModelsServiceImpl` so its
    /// `invalidate_models_cache` also clears this service's cached models.
    pub fn with_model_resolve_cache(mut self, cache: crate::models::ModelResolveCache) -> Self {
        self.model_resolve_cache = cache;
        self
    }

    pub fn with_usage_estimate_incomplete_streams(mut self, enabled: bool) -> Self {
        self.usage_estimate_incomplete_streams = enabled;
        self
    }

    /// Resolve a model for `caller`. `None` covers both an unknown name and an
    /// unlisted model the caller may not use, so both get the same error.
    async fn resolve_model_cached(
        &self,
        identifier: &str,
        caller: crate::models::ModelCaller,
    ) -> Result<Option<crate::models::ModelWithPricing>, anyhow::Error> {
        crate::models::resolve_model_cached(
            &self.model_resolve_cache,
            self.models_repository.as_ref(),
            identifier,
            caller,
        )
        .await
    }

    /// Set the placement-affinity HMAC secret (HKDF from the Valkey
    /// password). Until this is called, affinity derivation is skipped and
    /// `params.extra` carries no affinity keys. Never logged.
    pub fn with_affinity_secret(mut self, secret: [u8; 32]) -> Self {
        self.affinity_secret = Some(secret);
        self
    }

    /// Enable fallback session affinity using a domain-separated key derived
    /// from shared gateway key material. Retain only the derived key.
    pub fn with_legacy_session_affinity(mut self, gateway_secret: &[u8]) -> Self {
        self.legacy_session_affinity_secret =
            Some(affinity::legacy_session_secret_from(gateway_secret));
        self
    }

    /// Extract tools and tool_choice from the extra HashMap if present and
    /// parseable as the typed `ToolDefinition` / `ToolChoice` shapes.
    ///
    /// Returns `(tools, tool_choice)` and only removes the corresponding
    /// key from `extra` when parsing succeeds. If parsing fails — for
    /// example because the client sent a non-standard tool type like
    /// NEAR's `{"type":"web_context_search"}`, which the upstream
    /// inference-proxy handles natively but doesn't fit the
    /// function-tool shape — the original value is left in `extra` so it
    /// flows through to the upstream request body verbatim via the
    /// `#[serde(flatten)]` on `ChatCompletionParams.extra`. This means
    /// cloud-api never silently drops tool definitions it doesn't
    /// recognise; the upstream gets to decide.
    fn extract_tools_from_extra(
        extra: &mut std::collections::HashMap<String, serde_json::Value>,
    ) -> (
        Option<Vec<inference_providers::ToolDefinition>>,
        Option<inference_providers::ToolChoice>,
    ) {
        let tools = match extra.get("tools").cloned() {
            Some(raw) => {
                match serde_json::from_value::<Vec<inference_providers::ToolDefinition>>(raw) {
                    Ok(parsed) => {
                        extra.remove("tools");
                        Some(parsed)
                    }
                    Err(_) => None,
                }
            }
            None => None,
        };

        let tool_choice = match extra.get("tool_choice").cloned() {
            Some(raw) => match serde_json::from_value::<inference_providers::ToolChoice>(raw) {
                Ok(parsed) => {
                    extra.remove("tool_choice");
                    Some(parsed)
                }
                Err(_) => None,
            },
            None => None,
        };

        // Honor `tool_choice: "none"` universally (nearai/cloud-api #619).
        //
        // OpenAI semantics: "none" forbids the model from calling any tool on
        // this turn. Some backends (notably vLLM-served Qwen / gpt-oss) ignore
        // `tool_choice` and emit tool_calls anyway. The robust, backend-agnostic
        // enforcement is to strip the tool definitions entirely so there is
        // nothing the model *can* call. We drop both the typed `tools` and any
        // `tools` left in `extra` (e.g. non-standard tool shapes that didn't
        // parse above). The `tool_choice: "none"` itself is harmless to forward.
        let tools = if matches!(
            tool_choice,
            Some(inference_providers::ToolChoice::String(ref s)) if s == "none"
        ) {
            extra.remove("tools");
            None
        } else {
            tools
        };

        (tools, tool_choice)
    }

    /// Extract typed OpenAI stream options from flattened request extras.
    /// The key always leaves `extra`, so `ChatCompletionParams.stream_options`
    /// is the only copy that serializes. A value that does not parse counts as
    /// unset.
    fn extract_stream_options_from_extra(
        extra: &mut std::collections::HashMap<String, serde_json::Value>,
    ) -> Option<inference_providers::StreamOptions> {
        extra
            .remove("stream_options")
            .and_then(|raw| serde_json::from_value(raw).ok())
    }

    fn is_json_object_response_format(
        extra: &std::collections::HashMap<String, serde_json::Value>,
    ) -> bool {
        extra
            .get("response_format")
            .and_then(|format| format.get("type"))
            .and_then(|kind| kind.as_str())
            == Some("json_object")
    }

    fn has_forced_function_tool_choice(
        tool_choice: &Option<inference_providers::ToolChoice>,
    ) -> bool {
        matches!(
            tool_choice,
            Some(inference_providers::ToolChoice::Function { .. })
        )
    }

    fn disable_chat_template_thinking(
        extra: &mut std::collections::HashMap<String, serde_json::Value>,
    ) -> bool {
        let Some(kwargs) = extra
            .get_mut("chat_template_kwargs")
            .and_then(|value| value.as_object_mut())
        else {
            return false;
        };

        let mut changed = false;
        for key in ["thinking", "enable_thinking"] {
            if kwargs.get(key).and_then(|value| value.as_bool()) == Some(true) {
                kwargs.insert(key.to_string(), serde_json::Value::Bool(false));
                changed = true;
            }
        }

        changed
    }

    /// Returns true if `tool_results::match_call_order` will reorder any
    /// parallel tool-result batch in `messages`.
    pub fn will_reorder_tool_results(messages: &[ports::CompletionMessage]) -> bool {
        tool_results::will_reorder_completion_messages(messages)
    }

    /// Returns true if `apply_deepseek_v4_flash_thinking_compat` will rewrite
    /// `chat_template_kwargs` on this request body.
    pub fn will_disable_deepseek_v4_flash_thinking(
        model_name: &str,
        extra: &std::collections::HashMap<String, serde_json::Value>,
    ) -> bool {
        if model_name != DEEPSEEK_V4_FLASH_MODEL {
            return false;
        }
        let has_json_object = Self::is_json_object_response_format(extra);
        let has_forced_tool_choice = extra
            .get("tool_choice")
            .cloned()
            .and_then(|raw| serde_json::from_value::<inference_providers::ToolChoice>(raw).ok())
            .is_some_and(|tc| matches!(tc, inference_providers::ToolChoice::Function { .. }));
        if !has_json_object && !has_forced_tool_choice {
            return false;
        }
        extra
            .get("chat_template_kwargs")
            .and_then(|value| value.as_object())
            .is_some_and(|kwargs| {
                ["thinking", "enable_thinking"]
                    .iter()
                    .any(|key| kwargs.get(*key).and_then(|value| value.as_bool()) == Some(true))
            })
    }

    fn apply_deepseek_v4_flash_thinking_compat(
        model_name: &str,
        params: &mut inference_providers::ChatCompletionParams,
    ) -> bool {
        if model_name != DEEPSEEK_V4_FLASH_MODEL {
            return false;
        }

        let has_json_object = Self::is_json_object_response_format(&params.extra);
        let has_forced_tool_choice = Self::has_forced_function_tool_choice(&params.tool_choice);
        if !has_json_object && !has_forced_tool_choice {
            return false;
        }

        if Self::disable_chat_template_thinking(&mut params.extra) {
            let reason = match (has_json_object, has_forced_tool_choice) {
                (true, true) => "json_object_and_forced_tool_choice",
                (true, false) => "json_object",
                (false, true) => "forced_tool_choice",
                (false, false) => unreachable!(),
            };
            tracing::warn!(
                model = model_name,
                reason,
                "Disabled DeepSeek-V4-Flash SGLang thinking for OpenAI-compatible response contract"
            );
            return true;
        }
        false
    }

    /// Get the concurrent request limit for an organization (cached)
    async fn get_org_concurrent_limit(
        &self,
        organization_id: Uuid,
    ) -> Result<u32, ports::CompletionError> {
        let default_limit = self.concurrent_limit;
        // The platform's answer for this request: no limit, or 0, is the default.
        if let Some(policy) = crate::request_policy::current_request_policy() {
            return Ok(match policy.concurrent_limit {
                Some(limit) if limit > 0 => limit,
                _ => default_limit,
            });
        }
        if crate::request_policy::policy_missing("concurrent_limit") {
            return Err(ports::CompletionError::InternalError(
                "No platform decision for this request".to_string(),
            ));
        }
        let repo = self.organization_limit_repository.clone();

        Ok(self
            .org_concurrent_limits
            .get_with(organization_id, async move {
                match repo.get_concurrent_limit(organization_id).await {
                    Ok(Some(limit)) if limit > 0 => limit,
                    Ok(_) => default_limit, // Use default if NULL or 0
                    Err(_) => {
                        tracing::warn!(
                            organization_id = %organization_id,
                            error_kind = "limit_lookup_failed",
                            "Failed to fetch org concurrent limit, using default"
                        );
                        default_limit
                    }
                }
            })
            .await)
    }

    /// Create low-cardinality metric tags for a request
    ///
    /// Reject E2EE requests for models that don't support attestation (external providers).
    fn reject_e2ee_if_unsupported(
        attestation_supported: bool,
        extra: &std::collections::HashMap<String, serde_json::Value>,
        model_name: &str,
    ) -> Result<(), ports::CompletionError> {
        if !attestation_supported {
            let has_e2ee = [
                crate::common::encryption_headers::MODEL_PUB_KEY,
                crate::common::encryption_headers::CLIENT_PUB_KEY,
                crate::common::encryption_headers::SIGNING_ALGO,
            ]
            .iter()
            .any(|key| extra.get(*key).and_then(|v| v.as_str()).is_some())
                || extra
                    .get(crate::common::encryption_headers::ENCRYPTION_VERSION)
                    .and_then(|v| v.as_str())
                    .is_some_and(|v| v.trim() == "4");
            if has_e2ee {
                return Err(ports::CompletionError::InvalidModel(format!(
                    "Model '{}' does not support encryption. \
                     External providers run outside of our Trusted Execution Environment.",
                    model_name
                )));
            }
        }
        Ok(())
    }

    /// Derive routing affinity in typed, never-serialized request state.
    /// Encrypted chat can use explicit session affinity without placement.
    fn apply_chat_affinity(
        chat_params: &mut inference_providers::ChatCompletionParams,
        organization_id: Uuid,
        session_hint: Option<&str>,
        affinity_secret: Option<[u8; 32]>,
        legacy_session_affinity_secret: Option<[u8; 32]>,
    ) {
        // The request body is flattened into `extra`, so a client can still
        // send the legacy `x_placement_affinity*` keys. Nothing reads them any
        // more; strip them unconditionally (every model, secret or not) so
        // they never reach an upstream.
        for key in
            inference_providers::attested::nearai::placement_headers::LEGACY_DENIED_EXTRA_KEYS
        {
            chat_params.extra.remove(key);
        }

        let mut organization_id_bytes = Uuid::encode_buffer();
        let organization_id = organization_id
            .hyphenated()
            .encode_lower(&mut organization_id_bytes);
        if let Some(secret) = legacy_session_affinity_secret
            .filter(|_| Self::extra_has_client_encryption(&chat_params.extra))
        {
            chat_params.placement.legacy_session_affinity =
                affinity::session_key(organization_id, &chat_params.model, session_hint, &secret);
        }

        let Some(secret) = affinity_secret else {
            return;
        };
        // Every model: placement covers any model whose hosts publish
        // frames, and the derivation is one HMAC. `chat_params.model` is
        // already the canonical name here.
        let is_e2ee = Self::extra_is_e2ee(&chat_params.extra);
        let Some((key, source)) = affinity::derive(
            organization_id,
            &chat_params.model,
            session_hint,
            &chat_params.extra,
            &chat_params.messages,
            is_e2ee,
            &secret,
        ) else {
            return;
        };
        chat_params.placement.affinity = Some(key);
        chat_params.placement.affinity_source = source;
    }

    /// Whether `extra` carries any client-facing E2EE marker: the model
    /// pub-key routing pin, or any of the four encryption headers. Mirrors
    /// the route's `e2ee_requested` (`crates/api/src/routes/completions/mod.rs`),
    /// which checks the same four encryption headers off
    /// the validated `EncryptionHeaders` struct before they're written into
    /// `extra`; this checks `extra` directly (plus `MODEL_PUB_KEY`, which
    /// `e2ee_requested` doesn't cover but `reject_e2ee_if_unsupported`
    /// above does) since that's what's available here. Any one of them
    /// present means the plaintext-derived prefix affinity source must not
    /// be used.
    fn extra_is_e2ee(extra: &std::collections::HashMap<String, serde_json::Value>) -> bool {
        use crate::common::encryption_headers as eh;
        [
            eh::MODEL_PUB_KEY,
            eh::SIGNING_ALGO,
            eh::CLIENT_PUB_KEY,
            eh::ENCRYPTION_VERSION,
            eh::ENCRYPT_ALL_FIELDS,
        ]
        .iter()
        .any(|key| extra.get(*key).and_then(|v| v.as_str()).is_some())
    }

    /// Whether `extra` carries a client encryption header. Mirrors the route's
    /// `e2ee_requested`: `MODEL_PUB_KEY` alone only pins routing and does not
    /// make the request or response encrypted.
    fn extra_has_client_encryption(
        extra: &std::collections::HashMap<String, serde_json::Value>,
    ) -> bool {
        use crate::common::encryption_headers as eh;
        [
            eh::SIGNING_ALGO,
            eh::CLIENT_PUB_KEY,
            eh::ENCRYPTION_VERSION,
            eh::ENCRYPT_ALL_FIELDS,
        ]
        .iter()
        .any(|key| extra.get(*key).and_then(|v| v.as_str()).is_some())
    }

    /// Whether a byte-based usage estimate may be recorded for this stream.
    /// Plaintext requests are always estimated. A client-encrypted request is
    /// estimated only when it is known to be served by a provider outside
    /// NEAR AI's own fleet, which receives plaintext whatever headers the
    /// client sent. If the serving provider is unknown, the payload may be
    /// ciphertext, so no estimate is recorded (fail closed).
    fn usage_estimate_allowed(
        client_encryption: bool,
        attribution: &crate::usage::ProviderAttribution,
    ) -> bool {
        !client_encryption
            || matches!(
                attribution.served_provider_type,
                Some(t) if t != crate::usage::ServedProviderType::Vllm
            )
    }

    /// Reject `n > 1` requests for models that don't support multiple completions
    /// (i.e. external passthrough providers: Anthropic, Gemini, OpenAI, moonshotai).
    ///
    /// Self-hosted vLLM/SGLang models have `attestation_supported = true` and honour
    /// `n` natively. External providers silently return a single choice, so we surface
    /// the unsupported parameter as a client error (HTTP 400 / invalid_request_error)
    /// instead of silently dropping it.
    fn reject_n_gt_1_if_unsupported(
        attestation_supported: bool,
        n: Option<i64>,
        model_name: &str,
    ) -> Result<(), ports::CompletionError> {
        if !attestation_supported && n.is_some_and(|v| v > 1) {
            return Err(ports::CompletionError::InvalidParams(format!(
                "n>1 is not supported for model '{}'. \
                 External providers do not support multiple completions per request. \
                 Use a self-hosted model or make N separate requests.",
                model_name
            )));
        }
        Ok(())
    }

    fn anthropic_cache_write_rate(
        model: &crate::models::ModelWithPricing,
    ) -> Result<Option<i64>, ports::CompletionError> {
        if !model.is_anthropic_backend() {
            return Ok(None);
        }

        five_minute_cache_write_rate(model.input_cost_per_token)
            .map(Some)
            .ok_or_else(|| {
                ports::CompletionError::InternalError(format!(
                    "Model '{}' has an invalid Anthropic cache-write price",
                    model.model_name
                ))
            })
    }

    /// These tags are used for OTLP/Datadog metrics and should only include
    /// low-cardinality values to minimize costs (~98% savings vs high-cardinality).
    /// High-cardinality data (org/workspace/key) is tracked via database analytics.
    fn create_metric_tags(model_name: &str) -> Vec<String> {
        let environment = get_environment();
        vec![
            format!("{}:{}", TAG_MODEL, model_name),
            format!("{}:{}", TAG_ENVIRONMENT, environment),
        ]
    }

    pub(crate) fn map_provider_error(
        model: &str,
        error: &inference_providers::CompletionError,
        operation: &str,
        organization_id: Uuid,
    ) -> ports::CompletionError {
        match error {
            inference_providers::CompletionError::Admission {
                status_code,
                message,
            } => ports::CompletionError::Admission {
                status_code: *status_code,
                message: message.clone(),
            },
            inference_providers::CompletionError::HttpError {
                status_code, message, is_external: false,
            } if matches!(status_code, 429 | 503)
                && message == inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE => {
                ports::CompletionError::ProviderError { status_code: *status_code, message: message.clone() }
            }
            inference_providers::CompletionError::HttpError {
                status_code,
                message,
                is_external,
            } => match (*status_code, *is_external) {
                // --- Client errors that should be passed through (both internal and external) ---
                // 400 Bad Request = invalid params (context too long, bad format, etc.)
                (400, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Client error during {}", operation);
                    ports::CompletionError::InvalidParams(message.clone())
                }
                // 413 Payload Too Large = client sent too much data
                (413, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Payload too large during {}", operation);
                    ports::CompletionError::InvalidParams(message.clone())
                }
                // 422 Unprocessable Entity = invalid request content
                (422, _) => {
                    tracing::warn!(
                        %organization_id,
                        model,
                        status_code,
                        "Unprocessable entity during {}",
                        operation
                    );
                    ports::CompletionError::InvalidParams(message.clone())
                }
                // 429 Too Many Requests = rate limited
                (429, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Rate limited during {}", operation);
                    ports::CompletionError::RateLimitExceeded(format!(
                        "Rate limit exceeded by upstream provider for model '{}'. Please retry with exponential backoff.",
                        model
                    ))
                }

                // --- Infrastructure errors that should be masked ---

                // 401/403 = auth errors from our infrastructure — never leak details
                (401 | 403, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Auth error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 500,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    }
                }
                // 404 from external provider = provider can't serve the model, not client's fault
                (404, true) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "External provider not found during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    }
                }
                // 404 from vLLM = model not found in our infrastructure
                (404, false) => {
                    tracing::warn!(%organization_id, model, status_code, "Not found during {}", operation);
                    ports::CompletionError::InvalidModel(message.clone())
                }
                // 408 Request Timeout = provider timed out
                (408, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Provider timeout during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 504,
                        message: "The request timed out. Please try again.".to_string(),
                    }
                }
                // 503 Service Unavailable = service overloaded
                (503, _) => {
                    tracing::warn!(
                        %organization_id,
                        model,
                        status_code,
                        "Service overloaded during {}",
                        operation
                    );
                    ports::CompletionError::ServiceOverloaded(
                        "The service is temporarily overloaded. Please retry with exponential backoff.".to_string(),
                    )
                }
                // 504 Gateway Timeout = TTFB timeout waiting for our vLLM infrastructure
                (504, false) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        "TTFB timeout waiting for inference backend during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 504,
                        message: "The request timed out waiting for the model to respond. Please try again.".to_string(),
                    }
                }
                // 5xx = provider error, use generic message
                (500..=599, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    }
                }
                // Any other external provider error = infrastructure problem, use generic message
                _ if *is_external => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "External provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    }
                }
                // Any other vLLM error = pass through status and message
                _ => {
                    tracing::warn!(%organization_id, model, status_code, "Provider error during {}", operation);
                    ports::CompletionError::ProviderError {
                        status_code: *status_code,
                        message: message.clone(),
                    }
                }
            },
            // The pool already determined (on the RAW upstream body, before URL
            // redaction) that the engine couldn't fetch/decode a client-supplied
            // image/video. Surface a 400 (non-retryable) — not a 502 — and use a
            // generic message: the carried body holds the user's URL and internal
            // paths, which must not be echoed to the client or logged here.
            inference_providers::CompletionError::ClientMediaError(_) => {
                tracing::warn!(
                    %organization_id,
                    model,
                    "Client media fetch/decode error during {}",
                    operation
                );
                ports::CompletionError::InvalidParams(
                    "One or more image or video inputs could not be fetched or decoded. \
                     Ensure each URL is reachable and resolves to a valid image or video."
                        .to_string(),
                )
            }
            inference_providers::CompletionError::NoPubKeyProvider(msg) => {
                tracing::warn!(
                    model,
                    error_message_len = msg.len(),
                    "E2EE pubkey routing failed during {} (stale attestation?)",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 421,
                    message: "The encryption key is no longer valid. Please refresh your attestation report and retry.".to_string(),
                }
            }
            inference_providers::CompletionError::E2eeReplay(msg) => {
                tracing::warn!(
                    %organization_id,
                    model,
                    "E2EE v4 replay nonce rejected during {}",
                    operation
                );
                ports::CompletionError::E2eeReplay(msg.clone())
            }
            inference_providers::CompletionError::CompletionError(msg) => {
                if msg.contains("not found in any configured provider") {
                    ports::CompletionError::InvalidModel(msg.clone())
                } else {
                    tracing::error!(
                        %organization_id,
                        model,
                        error_message_len = msg.len(),
                        "Provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    }
                }
            }
            inference_providers::CompletionError::InvalidResponse(msg) => {
                tracing::error!(
                    %organization_id,
                    model,
                    error_message_len = msg.len(),
                    "Invalid response during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: "The model is currently unavailable. Please try again later."
                        .to_string(),
                }
            }
            inference_providers::CompletionError::Unknown(msg) => {
                tracing::error!(
                    %organization_id,
                    model,
                    error_message_len = msg.len(),
                    "Unknown error during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: "The model is currently unavailable. Please try again later."
                        .to_string(),
                }
            }
            inference_providers::CompletionError::Timeout {
                operation: op,
                timeout_seconds,
            } => {
                tracing::error!(
                    %organization_id,
                    model,
                    timeout_seconds,
                    inference_op = op,
                    "Provider per-call timeout during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 504,
                    message:
                        "The request timed out waiting for the model to respond. Please try again."
                            .to_string(),
                }
            }
        }
    }

    /// Record an error metric with the appropriate error type tag
    fn record_error(&self, error: &ports::CompletionError, model_name: Option<&str>) {
        let error_type = match error {
            ports::CompletionError::InvalidModel(_) => ERROR_TYPE_INVALID_MODEL,
            ports::CompletionError::InvalidParams(_)
            | ports::CompletionError::E2eeReplay(_)
            | ports::CompletionError::ContextLengthExceeded { .. } => ERROR_TYPE_INVALID_PARAMS,
            ports::CompletionError::RateLimitExceeded(_) => ERROR_TYPE_RATE_LIMIT,
            ports::CompletionError::Admission { .. } => "admission",
            ports::CompletionError::ProviderError { .. } => ERROR_TYPE_INFERENCE_ERROR,
            ports::CompletionError::ServiceOverloaded(_)
            | ports::CompletionError::UpstreamOverloaded { .. } => ERROR_TYPE_SERVICE_OVERLOADED,
            ports::CompletionError::InternalError(_) => ERROR_TYPE_INTERNAL_ERROR,
        };

        let environment = get_environment();
        let mut tags = vec![
            format!("{}:{}", TAG_ERROR_TYPE, error_type),
            format!("{}:{}", TAG_ENVIRONMENT, environment),
        ];

        // Add model tag if available (for model-specific errors)
        if let Some(model) = model_name {
            tags.push(format!("{TAG_MODEL}:{model}"));
        }

        let tags_str: Vec<&str> = tags.iter().map(|s| s.as_str()).collect();
        self.metrics_service
            .record_count(METRIC_REQUEST_ERRORS, 1, &tags_str);
    }

    /// Convert completion messages to chat messages for inference providers
    fn prepare_chat_messages(messages: &[ports::CompletionMessage]) -> Vec<ChatMessage> {
        messages
            .iter()
            .map(|msg| {
                // Convert tool_calls from CompletionToolCall to inference_providers::models::ToolCall
                let tool_calls = msg.tool_calls.as_ref().map(|calls| {
                    calls
                        .iter()
                        .map(|tc| inference_providers::models::ToolCall {
                            id: Some(tc.id.clone()),
                            type_: Some("function".to_string()),
                            function: inference_providers::models::FunctionCall {
                                name: Some(tc.name.clone()),
                                arguments: Some(tc.arguments.clone()),
                            },
                            index: None,
                            thought_signature: tc.thought_signature.clone(),
                        })
                        .collect()
                });

                ChatMessage {
                    role: match msg.role.as_str() {
                        "system" | "developer" => MessageRole::System,
                        "assistant" => MessageRole::Assistant,
                        "tool" => MessageRole::Tool,
                        _ => MessageRole::User,
                    },
                    content: Some(msg.content.clone()),
                    name: None,
                    tool_call_id: msg.tool_call_id.clone(),
                    tool_calls,
                    reasoning_content: msg.reasoning_content.clone(),
                }
            })
            .collect()
    }

    fn normalize_profiled_service_tier(
        model: &crate::models::ModelWithPricing,
        params: &mut inference_providers::ChatCompletionParams,
    ) -> Result<Option<TextServiceTier>, ports::CompletionError> {
        let Some(profile) = &model.text_pricing else {
            // Processing tiers are an OpenAI catalog capability. Internal
            // Responses calls set an explicit Standard tier so profiled models
            // cannot inherit a provider project default, but legacy/self-hosted
            // models must keep their pre-tier request shape.
            params.service_tier = None;
            return Ok(None);
        };
        let requested = match params.service_tier {
            None
            | Some(inference_providers::ChatServiceTier::Auto)
            | Some(inference_providers::ChatServiceTier::Default) => TextServiceTier::Default,
            Some(inference_providers::ChatServiceTier::Flex) => TextServiceTier::Flex,
            Some(inference_providers::ChatServiceTier::Priority) => TextServiceTier::Priority,
        };
        if !profile.supports_tier(requested) {
            return Err(ports::CompletionError::InvalidParams(format!(
                "{} service tier is not available for model '{}'",
                requested.as_str(),
                model.model_name
            )));
        }
        params.service_tier = Some(match requested {
            TextServiceTier::Default => inference_providers::ChatServiceTier::Default,
            TextServiceTier::Flex => inference_providers::ChatServiceTier::Flex,
            TextServiceTier::Priority => inference_providers::ChatServiceTier::Priority,
        });
        Ok(Some(requested))
    }

    async fn try_acquire_concurrent_slot(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
    ) -> Result<concurrency::ConcurrencySlot, ports::CompletionError> {
        // Get the dynamic limit for this organization (cached with 5-min TTL)
        let limit = self.get_org_concurrent_limit(organization_id).await?;

        match self
            .concurrent_slots
            .try_acquire((organization_id, model_id), limit)
        {
            Ok(slot) => Ok(slot),
            Err(current) => {
                tracing::warn!(
                    organization_id = %organization_id,
                    model_id = %model_id,
                    model_name = %model_name,
                    current_count = current,
                    limit = limit,
                    "Organization concurrent request limit exceeded for model"
                );
                let msg = format!(
                    "Concurrent request limit exceeded for model {}. Organization limit: {} concurrent requests per model.",
                    model_name, limit
                );
                self.record_error(
                    &ports::CompletionError::RateLimitExceeded(msg.clone()),
                    Some(model_name),
                );
                Err(ports::CompletionError::RateLimitExceeded(msg))
            }
        }
    }

    // CLIPPY-ALLOW: InterceptStream construction needs the full tracing, billing, timing, and concurrency context at one ownership boundary.
    #[allow(clippy::too_many_arguments)]
    async fn handle_stream_with_context(
        &self,
        llm_stream: StreamingResult,
        request_id: Uuid,
        budget_id: Option<Uuid>,
        organization_id: Uuid,
        workspace_id: Uuid,
        api_key_id: Uuid,
        model_id: Uuid,
        model_name: String,
        inference_type: crate::usage::ports::InferenceType,
        service_start_time: Instant,
        provider_start_time: Instant,
        estimated_input_tokens: Option<u32>,
        concurrent_slot: Option<concurrency::ConcurrencySlot>,
        response_id: Option<ResponseId>,
        minted_inference_id: Option<Uuid>,
        attestation_supported: bool,
        store_provider_chat_signature: bool,
        provider_attribution: crate::usage::ProviderAttribution,
        cache_write_cost_per_token: Option<i64>,
        requested_service_tier: Option<TextServiceTier>,
        latency_reporter: Option<super::inference_provider_pool::ProviderLatencyReporter>,
        is_e2ee_v4: bool,
    ) -> StreamingResult {
        // Create low-cardinality metric tags (no org/workspace/key - those go to database)
        let metric_tags = Self::create_metric_tags(&model_name);

        let tags_str: Vec<&str> = metric_tags.iter().map(|s| s.as_str()).collect();
        self.metrics_service
            .record_count(METRIC_REQUEST_COUNT, 1, &tags_str);

        let queue_time = provider_start_time.duration_since(service_start_time);
        self.metrics_service
            .record_latency(METRIC_LATENCY_QUEUE_TIME, queue_time, &tags_str);

        let intercepted_stream = InterceptStream {
            inner: llm_stream,
            attestation_service: self.attestation_service.clone(),
            usage_service: self.usage_service.clone(),
            metrics_service: self.metrics_service.clone(),
            request_id,
            budget_id,
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
            inference_type,
            service_start_time,
            provider_start_time,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags,
            concurrent_slot,
            last_usage_stats: None,
            estimated_input_tokens: estimated_input_tokens.unwrap_or(0),
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            // No input estimate means no estimate of any kind for this stream.
            usage_estimate_incomplete_streams: self.usage_estimate_incomplete_streams
                && estimated_input_tokens.is_some(),
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id,
            minted_inference_id,
            model_name,
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported,
            store_provider_chat_signature,
            provider_attribution,
            cache_write_cost_per_token,
            requested_service_tier,
            provider_service_tier: None,
            latency_reporter,
            tracing_context: inference_providers::tracing_context::current_tracing_context(),
            caller_credential: crate::caller_credential::current_caller_credential(),
        };
        Box::pin(intercepted_stream)
    }
}

#[async_trait::async_trait]
impl ports::CompletionServiceTrait for CompletionServiceImpl {
    async fn acquire_concurrent_slot(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
    ) -> Result<ports::ConcurrentRequestGuard, ports::CompletionError> {
        self.try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await
            .map(ports::ConcurrentRequestGuard::new)
    }

    async fn long_context_allowed(&self, organization_id: Uuid, model_name: &str) -> bool {
        self.resolve_long_context_allowed(organization_id, model_name)
            .await
    }

    async fn try_long_context_allowed(
        &self,
        organization_id: Uuid,
        model_name: &str,
    ) -> Result<bool, ports::CompletionError> {
        self.try_resolve_long_context_allowed(organization_id, model_name)
            .await
    }

    async fn check_long_context_limit(
        &self,
        request: &ports::CompletionRequest,
    ) -> Result<(), ports::CompletionError> {
        self.check_long_context_limit_impl(request).await
    }

    async fn create_chat_completion_stream(
        &self,
        request: ports::CompletionRequest,
    ) -> Result<StreamingResult, ports::CompletionError> {
        let service_start_time = Instant::now();

        // Extract context for usage tracking
        let organization_id = request.organization_id;
        let workspace_id = request.workspace_id;
        let request_id = request.request_id;
        let api_key_id = match uuid::Uuid::parse_str(&request.api_key_id) {
            Ok(id) => id,
            Err(e) => {
                let err = ports::CompletionError::InvalidParams(format!("Invalid API key ID: {e}"));
                self.record_error(&err, None);
                return Err(err);
            }
        };
        let is_streaming = request.stream.unwrap_or(false);

        let chat_messages = Self::prepare_chat_messages(&request.messages);

        // Extract tools from extra if present (Responses API puts them there)
        let mut extra = request.extra.clone();
        let (tools, tool_choice) = Self::extract_tools_from_extra(&mut extra);
        let stream_options = Self::extract_stream_options_from_extra(&mut extra);

        let mut chat_params = inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: request.request_priority,
            model: request.model.clone(),
            messages: chat_messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            stop: request.stop,
            stream: Some(true),
            tools,
            max_completion_tokens: None,
            n: request.n,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: Some(request.user_id.to_string()),
            seed: None,
            tool_choice,
            parallel_tool_calls: None,
            // Drop metadata if store is not explicitly enabled (OpenAI requirement)
            metadata: if request.store == Some(true) {
                request.metadata.clone()
            } else {
                None
            },
            store: request.store,
            stream_options,
            service_tier: request.service_tier,
            modalities: None,
            original_request: request.original_request.clone(),
            upstream_cache_salt: None,
            raw_body: request.raw_body.clone(),
            extra,
        };
        chat_params.strip_client_priority();
        chat_params.strip_client_request_ids();
        // Routing-only context is set in process below (affinity) and by the
        // pool (size, class); never trust a value from anywhere else.
        chat_params.placement = Default::default();
        if let Err(e) = cache_salt::scope_to_organization(&mut chat_params, organization_id) {
            let err = ports::CompletionError::InvalidParams(e.message());
            self.record_error(&err, None);
            return Err(err);
        }

        // Resolve model name (could be an alias) and get model details in a single DB call
        // This also validates that the model exists, is active, and may be
        // used by the request's organization
        let model = self
            .resolve_request_model(
                &request.model,
                crate::models::ModelCaller::Organization(request.organization_id),
            )
            .await?;

        model
            .validate_endpoint(crate::models::InferenceEndpoint::ChatCompletions)
            .map_err(|message| ports::CompletionError::InvalidParams(message.into()))?;
        let canonical_name = &model.model_name;
        let cache_write_cost_per_token = Self::anthropic_cache_write_rate(&model)?;
        let initial_service_tier = chat_params.service_tier;
        let requested_service_tier =
            Self::normalize_profiled_service_tier(&model, &mut chat_params)?;
        if chat_params.service_tier != initial_service_tier {
            chat_params.raw_body = None;
        }
        if matches!(
            chat_params.tool_choice,
            Some(inference_providers::ToolChoice::String(ref s)) if s == "none"
        ) && request.extra.contains_key("tools")
        {
            chat_params.raw_body = None;
        }

        // Update params with canonical name if it's different
        if canonical_name != &request.model {
            tracing::debug!(
                requested_model = %request.model,
                canonical_model = %canonical_name,
                "Resolved alias to canonical model name"
            );
            chat_params.model = canonical_name.clone();
            chat_params.raw_body = None;
        }
        if Self::apply_deepseek_v4_flash_thinking_compat(canonical_name, &mut chat_params) {
            chat_params.raw_body = None;
        }
        if tool_results::match_call_order(&mut chat_params.messages) {
            chat_params.raw_body = None;
        }
        let long_context_allowed = self
            .long_context_routing(organization_id, &chat_params)
            .await?;

        let slot = self
            .try_acquire_concurrent_slot(organization_id, model.id, canonical_name)
            .await?;

        // RAII guard protects against panics during stream creation.
        // On success, disarm and transfer slot ownership to InterceptStream.
        let mut guard = ConcurrentSlotGuard::new(slot);

        Self::reject_e2ee_if_unsupported(
            model.attestation_supported,
            &chat_params.extra,
            canonical_name,
        )?;

        Self::reject_n_gt_1_if_unsupported(model.attestation_supported, request.n, canonical_name)?;

        Self::apply_chat_affinity(
            &mut chat_params,
            organization_id,
            request.session_hint.as_deref(),
            self.affinity_secret,
            self.legacy_session_affinity_secret,
        );

        let features =
            crate::usage::budget::UsageFeatures::measure_chat(&chat_params).with_model(&model);
        let budget = crate::usage::budget::BudgetExecution::new(
            self.usage_service.clone(),
            crate::usage::BillingIdentity {
                organization_id,
                workspace_id: request.workspace_id,
                api_key_id,
                model_id: model.id,
            },
            features,
        );

        let provider_start_time = Instant::now();

        // Compute routing hints from the request messages for adaptive load balancing.
        let estimated_input_tokens = estimate_input_tokens(&chat_params);
        let client_encryption = Self::extra_has_client_encryption(&chat_params.extra);
        let is_e2ee_v4 = chat_params
            .extra
            .get(crate::common::encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4");
        let routing_hints = super::inference_provider_pool::ChatRoutingHints {
            prefix_hash: Some(compute_prefix_hash(&chat_params.messages)),
            estimated_tokens: Some(estimate_text_input_tokens(&chat_params)),
            fallback_disabled: !request.fallback_enabled,
            request_priority: chat_params.request_priority,
            long_context_allowed,
        };

        // Get the LLM stream
        let attributed_stream = match budget
            .run(
                self.inference_provider_pool
                    .chat_completion_stream_with_attribution(
                        chat_params,
                        request.body_hash.clone(),
                        routing_hints,
                    ),
            )
            .await
        {
            Ok(pair) => pair,
            Err(e) => {
                // Guard will release the slot on drop
                let err = Self::map_provider_error(
                    &request.model,
                    &e,
                    "chat completion stream",
                    organization_id,
                );
                self.record_error(&err, Some(canonical_name));
                return Err(err);
            }
        };
        let llm_stream = attributed_stream.stream;
        let provider_attribution = attributed_stream.provider_attribution;
        let latency_reporter = attributed_stream.latency_reporter;
        let estimated_input_tokens =
            Self::usage_estimate_allowed(client_encryption, &provider_attribution)
                .then_some(estimated_input_tokens);

        // Transfer slot ownership to InterceptStream (which releases it on drop)
        let concurrent_slot = guard.disarm();

        let inference_type = if is_streaming {
            crate::usage::ports::InferenceType::ChatCompletionStream
        } else {
            crate::usage::ports::InferenceType::ChatCompletion
        };

        // Create the completion event stream with usage tracking
        // Use model UUID for usage tracking, model name for low-cardinality metrics
        let event_stream = self
            .handle_stream_with_context(
                llm_stream,
                request_id,
                budget
                    .id()
                    .await
                    .map_err(crate::usage::budget::service_error)?,
                organization_id,
                workspace_id,
                api_key_id,
                model.id,
                model.model_name.clone(),
                inference_type,
                service_start_time,
                provider_start_time,
                estimated_input_tokens,
                concurrent_slot,
                request.response_id.clone(),
                // A stored response keeps the database write.
                request
                    .inference_id
                    .filter(|_| request.response_id.is_none()),
                model.attestation_supported,
                !request.skip_provider_chat_signature,
                provider_attribution,
                cache_write_cost_per_token,
                requested_service_tier,
                Some(latency_reporter),
                is_e2ee_v4,
            )
            .await;

        Ok(event_stream)
    }

    async fn run_chat_completion(
        &self,
        mut request: ports::CompletionRequest,
        platform_model: Option<crate::models::PlatformModel>,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, ports::CompletionError> {
        // Who the model is resolved for. A platform model replaces the
        // request's model and is resolved as a trusted caller: the platform
        // chose it, so it must not depend on the grants of the organization
        // the work is done for. Its name comes from `PlatformModel`, never
        // from the request.
        let model_caller = match platform_model {
            Some(platform_model) => {
                request.model = platform_model.name().to_string();
                crate::models::ModelCaller::Trusted
            }
            None => crate::models::ModelCaller::Organization(request.organization_id),
        };
        let service_start_time = Instant::now();
        let chat_messages = Self::prepare_chat_messages(&request.messages);

        // Extract tools from extra if present (Responses API puts them there)
        let mut extra = request.extra.clone();
        let (tools, tool_choice) = Self::extract_tools_from_extra(&mut extra);
        let stream_options = Self::extract_stream_options_from_extra(&mut extra);

        let mut chat_params = inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: request.request_priority,
            model: request.model.clone(),
            messages: chat_messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            stop: request.stop,
            stream: Some(false),
            tools,
            max_completion_tokens: None,
            n: request.n,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: Some(request.user_id.to_string()),
            seed: None,
            tool_choice,
            parallel_tool_calls: None,
            // Drop metadata if store is not explicitly enabled (OpenAI requirement)
            metadata: if request.store == Some(true) {
                request.metadata.clone()
            } else {
                None
            },
            store: request.store,
            stream_options,
            service_tier: request.service_tier,
            modalities: None,
            original_request: request.original_request.clone(),
            upstream_cache_salt: None,
            raw_body: request.raw_body.clone(),
            extra,
        };
        chat_params.strip_client_priority();
        chat_params.strip_client_request_ids();
        // Routing-only context is set in process below (affinity) and by the
        // pool (size, class); never trust a value from anywhere else.
        chat_params.placement = Default::default();
        // Scoped to the organization the work is done for, also when a
        // platform model was chosen for it.
        if let Err(e) = cache_salt::scope_to_organization(&mut chat_params, request.organization_id)
        {
            let err = ports::CompletionError::InvalidParams(e.message());
            self.record_error(&err, None);
            return Err(err);
        }

        // Resolve model name (could be an alias) and get model details in a single DB call
        // This also validates that the model exists, is active, and may be
        // used by whoever chose it (see `model_caller` above)
        let model = self
            .resolve_request_model(&request.model, model_caller)
            .await?;

        model
            .validate_endpoint(crate::models::InferenceEndpoint::ChatCompletions)
            .map_err(|message| ports::CompletionError::InvalidParams(message.into()))?;
        let canonical_name = &model.model_name;
        let cache_write_cost_per_token = Self::anthropic_cache_write_rate(&model)?;
        let initial_service_tier = chat_params.service_tier;
        let requested_service_tier =
            Self::normalize_profiled_service_tier(&model, &mut chat_params)?;
        if chat_params.service_tier != initial_service_tier {
            chat_params.raw_body = None;
        }
        if matches!(
            chat_params.tool_choice,
            Some(inference_providers::ToolChoice::String(ref s)) if s == "none"
        ) && request.extra.contains_key("tools")
        {
            chat_params.raw_body = None;
        }

        let api_key_id = match uuid::Uuid::parse_str(&request.api_key_id) {
            Ok(id) => id,
            Err(e) => {
                let err = ports::CompletionError::InvalidParams(format!("Invalid API key ID: {e}"));
                self.record_error(&err, Some(canonical_name));
                return Err(err);
            }
        };

        // Update params with canonical name if it's different
        if canonical_name != &request.model {
            tracing::debug!(
                requested_model = %request.model,
                canonical_model = %canonical_name,
                "Resolved alias to canonical model name"
            );
            chat_params.model = canonical_name.clone();
            chat_params.raw_body = None;
        }
        if Self::apply_deepseek_v4_flash_thinking_compat(canonical_name, &mut chat_params) {
            chat_params.raw_body = None;
        }
        if tool_results::match_call_order(&mut chat_params.messages) {
            chat_params.raw_body = None;
        }

        let organization_id = request.organization_id;
        let long_context_allowed = self
            .long_context_routing(organization_id, &chat_params)
            .await?;
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model.id, canonical_name)
            .await?;

        // RAII guard ensures slot is released on drop (panic, error, or success)
        let _guard = ConcurrentSlotGuard::new(slot);

        Self::reject_e2ee_if_unsupported(
            model.attestation_supported,
            &chat_params.extra,
            canonical_name,
        )?;

        Self::reject_n_gt_1_if_unsupported(model.attestation_supported, request.n, canonical_name)?;

        Self::apply_chat_affinity(
            &mut chat_params,
            organization_id,
            request.session_hint.as_deref(),
            self.affinity_secret,
            self.legacy_session_affinity_secret,
        );

        let features =
            crate::usage::budget::UsageFeatures::measure_chat(&chat_params).with_model(&model);
        let budget = crate::usage::budget::BudgetExecution::new(
            self.usage_service.clone(),
            crate::usage::BillingIdentity {
                organization_id,
                workspace_id: request.workspace_id,
                api_key_id,
                model_id: model.id,
            },
            features,
        );

        let provider_start_time = Instant::now();
        // Read before `chat_params` moves into the call below.
        let request_priority = chat_params.request_priority;
        let result = budget
            .run(
                self.inference_provider_pool
                    .chat_completion_with_attribution_and_hints(
                        chat_params,
                        request.body_hash.clone(),
                        super::inference_provider_pool::ChatRoutingHints {
                            fallback_disabled: !request.fallback_enabled,
                            request_priority,
                            long_context_allowed,
                            ..Default::default()
                        },
                    ),
            )
            .await;

        let attributed_response = match result {
            Ok(response) => response,
            Err(e) => {
                let err = Self::map_provider_error(
                    &request.model,
                    &e,
                    "chat completion",
                    organization_id,
                );
                self.record_error(&err, Some(canonical_name));
                return Err(err);
            }
        };
        let mut outcome = crate::usage::budget::OutcomeGuard::new(
            self.usage_service.clone(),
            organization_id,
            budget
                .id()
                .await
                .map_err(crate::usage::budget::service_error)?,
        );
        let response_with_bytes = attributed_response.response;
        let provider_attribution = attributed_response.provider_attribution;

        let e2e_latency = service_start_time.elapsed();
        let backend_latency = provider_start_time.elapsed();
        let queue_time = provider_start_time.duration_since(service_start_time);

        // Record metrics with low-cardinality tags only
        let metrics_service = self.metrics_service.clone();
        let input_tokens = response_with_bytes.response.usage.prompt_tokens;
        let output_tokens = response_with_bytes.response.usage.completion_tokens;
        let cache_read_tokens = response_with_bytes.response.usage.cached_tokens();
        let anthropic_cache_write_tokens =
            response_with_bytes.response.usage.cache_creation_tokens();
        let profiled_cache_write_tokens = response_with_bytes.response.usage.cache_write_tokens();
        let provider_service_tier = response_with_bytes.response.service_tier.clone();
        let model_name = model.model_name.clone();

        tokio::spawn(async move {
            let mut tags = CompletionServiceImpl::create_metric_tags(&model_name);
            let input_bucket = get_input_bucket(input_tokens);
            tags.push(format!("{TAG_INPUT_BUCKET}:{input_bucket}"));
            let tags_str: Vec<&str> = tags.iter().map(|s| s.as_str()).collect();

            metrics_service.record_count(METRIC_REQUEST_COUNT, 1, &tags_str);
            metrics_service.record_latency(METRIC_LATENCY_QUEUE_TIME, queue_time, &tags_str);
            metrics_service.record_latency(METRIC_LATENCY_BACKEND, backend_latency, &tags_str);
            metrics_service.record_latency(METRIC_LATENCY_TOTAL, e2e_latency, &tags_str);

            if backend_latency.as_secs_f64() > 0.0 {
                let tps = output_tokens as f64 / backend_latency.as_secs_f64();
                metrics_service.record_histogram(METRIC_TOKENS_PER_SECOND, tps, &tags_str);
            }

            metrics_service.record_count(METRIC_TOKENS_INPUT, input_tokens as i64, &tags_str);
            metrics_service.record_count(METRIC_TOKENS_OUTPUT, output_tokens as i64, &tags_str);
            // Prefix-cache-hit observability (mirrors the streaming path).
            metrics_service.record_count(METRIC_TOKENS_CACHED, cache_read_tokens as i64, &tags_str);
            if let Some(rate) = cache_hit_rate_percent(cache_read_tokens, input_tokens) {
                metrics_service.record_histogram(METRIC_CACHE_HIT_RATE, rate, &tags_str);
            }
        });

        // Record usage with model UUID
        // Note: TTFT doesn't apply to non-streaming (you get all tokens at once)
        let usage_service = self.usage_service.clone();
        let workspace_id = request.workspace_id;
        let model_id = model.id;
        let input_tokens = response_with_bytes.response.usage.prompt_tokens;
        let output_tokens = response_with_bytes.response.usage.completion_tokens;
        let cache_read_tokens = response_with_bytes.response.usage.cached_tokens();
        // Hash the full chat ID to UUID for storage, falling back to a fresh
        // UUID if a provider returned an empty ID so billing records cannot collide.
        let provider_request_id = response_with_bytes.response.id.clone();
        // Minted at request start for the queue sink (never for a stored response); the
        // database write keeps the id derived from the provider's.
        let minted_inference_id = request
            .inference_id
            .filter(|_| request.response_id.is_none());
        let inference_id = minted_inference_id.unwrap_or_else(|| {
            if provider_request_id.trim().is_empty() {
                Uuid::new_v4()
            } else {
                hash_inference_id_to_uuid(&provider_request_id)
            }
        });
        let budget_id = budget
            .id()
            .await
            .map_err(crate::usage::budget::service_error)?;
        let response_id = request.response_id;

        // For validated E2EE v4 responses, choices are encrypted inside
        // `encrypted_response`, so a completed envelope maps to `Stop`.
        let is_v4_encrypted = response_with_bytes
            .response
            .extra
            .get("encrypted_response")
            .and_then(|v| v.as_str())
            .is_some_and(inference_providers::is_valid_non_empty_hex);
        let stop_reason = response_with_bytes
            .response
            .choices
            .first()
            .and_then(|c| c.finish_reason.as_ref())
            .map(|reason| crate::usage::StopReason::from_finish_reason(reason))
            .unwrap_or_else(|| {
                if is_v4_encrypted {
                    crate::usage::StopReason::Stop
                } else {
                    crate::usage::StopReason::Incomplete
                }
            });

        // Made before the signature wait and kept: a client that leaves during the wait
        // drops this future, and the kept record is then sent in the background, so the
        // usage of a finished inference is recorded once either way. After the wait the
        // record goes where it would have gone without it.
        let (recorded, deferral) = crate::usage_sink::defer_usage(crate::usage_sink::record(
            usage_service.as_ref(),
            RecordUsageServiceRequest {
                budget_id,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write: cache_write_cost_per_token
                    .filter(|_| anthropic_cache_write_tokens > 0)
                    .map(|cost_per_token| CacheWriteBilling {
                        tokens: anthropic_cache_write_tokens,
                        cost_per_token,
                    }),
                profiled_cache_write_tokens,
                requested_service_tier,
                provider_service_tier,
                // ttft_ms / avg_itl_ms stay None: N/A for non-streaming
                inference_id: Some(inference_id),
                provider_request_id: Some(provider_request_id),
                stop_reason: Some(stop_reason),
                response_id,
                provider_attribution,
                // Written once per served request: a provider id seen
                // before is not a retry.
                dedupe_on_conflict: false,
                ..RecordUsageServiceRequest::base(
                    crate::usage::BillingIdentity {
                        organization_id,
                        workspace_id,
                        api_key_id,
                        model_id,
                    },
                    crate::usage::ports::InferenceType::ChatCompletion,
                )
            },
            minted_inference_id,
            &model.model_name,
        ))
        .await;

        // Store a model-side signature only when the API route returns the
        // provider's exact bytes. Routes that rewrite the public response
        // store a Gateway signature after the final bytes are available.
        if model.attestation_supported && !request.skip_provider_chat_signature {
            let attestation_service = self.attestation_service.clone();
            let chat_id = response_with_bytes.response.id.clone();
            let model_name = model.model_name.clone();
            let owner = crate::attestation::SignatureOwner {
                organization_id,
                workspace_id: request.workspace_id,
            };
            // The usage record of this chat waits for the signature.
            let ticket = crate::usage_sink::expect_signature(organization_id, chat_id.as_str());
            // The signature is stored before the response is returned, so a client that
            // fetches it as soon as it has the response finds it. The task is awaited,
            // and runs to its end if the client leaves first. The fetch has the deadline
            // a stream's end has.
            let store = async move {
                let _ticket = ticket;
                match tokio::time::timeout(
                    STREAM_SIGNATURE_STORE_TIMEOUT,
                    attestation_service
                        .store_stream_chat_signature_from_provider(owner, chat_id.as_str()),
                )
                .await
                {
                    Ok(Ok(())) => {
                        tracing::debug!("Stored chat signature");
                    }
                    Ok(Err(e)) => {
                        tracing::error!(
                            %organization_id,
                            model = %model_name,
                            error_kind = e.kind(),
                            "Failed to store chat signature"
                        );
                    }
                    Err(_elapsed) => {
                        tracing::error!(
                            %organization_id,
                            model = %model_name,
                            error_kind = "signature_store_timeout",
                            "Failed to store chat signature"
                        );
                        // A timeout cancels the store before it releases the routing pin.
                        attestation_service
                            .release_chat_signature_pin(chat_id.as_str())
                            .await;
                    }
                }
            }
            .instrument(tracing::Span::current());
            let stored = inference_providers::tracing_context::spawn_with_tracing_context(
                crate::caller_credential::with_optional_caller_credential(
                    crate::caller_credential::current_caller_credential(),
                    store,
                ),
            );
            if stored.await.is_err() {
                tracing::error!(%organization_id, "Chat signature task failed");
            }
        }

        let recorded = match recorded {
            Ok(()) => deferral.release(usage_service.as_ref()).await,
            Err(e) => Err(e),
        };
        recorded.map_err(|e| {
            let err = ports::CompletionError::InternalError(format!("Failed to record usage: {e}"));
            self.record_error(&err, Some(&model.model_name));
            err
        })?;

        tracing::debug!(
            %organization_id,
            %api_key_id,
            input_tokens,
            output_tokens,
            "Usage published"
        );

        outcome.disarm();
        Ok(response_with_bytes)
    }

    async fn audio_transcription(
        &self,
        organization_id: uuid::Uuid,
        model_id: uuid::Uuid,
        model_name: &str,
        params: inference_providers::AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<inference_providers::AudioTranscriptionResponse, ports::CompletionError> {
        // Acquire concurrent request slot to enforce organization limits
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await?;

        // RAII guard ensures slot is released on drop (panic, error, or success)
        let _guard = ConcurrentSlotGuard::new(slot);

        // Call inference provider pool with timeout protection
        let timeout_duration = std::time::Duration::from_secs(120); // 2 minute timeout for audio
        let result = tokio::time::timeout(
            timeout_duration,
            self.inference_provider_pool
                .audio_transcription(params, request_hash),
        )
        .await;

        // Handle timeout and map provider errors
        match result {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(e)) => match e {
                inference_providers::AudioTranscriptionError::TranscriptionError(msg) => {
                    Err(ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: msg,
                    })
                }
                inference_providers::AudioTranscriptionError::Admission {
                    status_code,
                    message,
                } => Err(ports::CompletionError::Admission {
                    status_code,
                    message,
                }),
                inference_providers::AudioTranscriptionError::HttpError {
                    status_code,
                    message,
                } => {
                    let mapped_status = match status_code {
                        401 | 403 => 500,
                        429 => {
                            return Err(ports::CompletionError::RateLimitExceeded(
                                "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".to_string(),
                            ));
                        }
                        503 => {
                            return Err(ports::CompletionError::ServiceOverloaded(message));
                        }
                        500..=599 => 502,
                        other => other,
                    };
                    Err(ports::CompletionError::ProviderError {
                        status_code: mapped_status,
                        message,
                    })
                }
            },
            Err(_) => Err(ports::CompletionError::ProviderError {
                status_code: 504,
                message: "Audio transcription request timed out".to_string(),
            }),
        }
    }

    async fn try_rerank(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        params: inference_providers::RerankParams,
    ) -> Result<inference_providers::RerankResponse, ports::CompletionError> {
        // Acquire concurrent request slot to enforce organization limits
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await?;

        // Create RAII guard to ensure slot is released on drop (panic, error, or success)
        let _guard = ConcurrentSlotGuard::new(slot);

        // Call inference provider pool
        // The guard will automatically release the slot when this function returns or panics
        let result = self.inference_provider_pool.rerank(params).await;

        // Map provider errors to service errors with proper status codes
        result.map_err(|e| match e {
            inference_providers::RerankError::GenerationError(msg) => {
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: msg,
                }
            }
            inference_providers::RerankError::E2eeReplay(msg) => {
                ports::CompletionError::E2eeReplay(msg)
            }
            inference_providers::RerankError::HttpError {
                status_code,
                message,
            } => match status_code {
                401 | 403 => ports::CompletionError::ProviderError {
                    status_code: 500,
                    message: "The model is currently unavailable. Please try again later."
                        .to_string(),
                },
                429 => ports::CompletionError::RateLimitExceeded(
                    "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".to_string(),
                ),
                503 => ports::CompletionError::ServiceOverloaded(message),
                500..=599 => ports::CompletionError::ProviderError {
                    status_code: 502,
                    message,
                },
                other => ports::CompletionError::ProviderError {
                    status_code: other,
                    message,
                },
            },
        })
    }

    async fn try_embeddings(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ports::CompletionError> {
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await?;
        let _guard = ConcurrentSlotGuard::new(slot);

        self.inference_provider_pool
            .embeddings(model_name, body, extra)
            .await
            .map_err(|e| match e {
                inference_providers::EmbeddingError::RequestFailed(msg) => {
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: msg,
                    }
                }
                inference_providers::EmbeddingError::E2eeReplay(msg) => {
                    ports::CompletionError::E2eeReplay(msg)
                }
                inference_providers::EmbeddingError::HttpError {
                    status_code,
                    message,
                } => match status_code {
                    401 | 403 => ports::CompletionError::ProviderError {
                        status_code: 500,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    },
                    429 => ports::CompletionError::RateLimitExceeded(
                        "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".to_string(),
                    ),
                    503 => ports::CompletionError::ServiceOverloaded(message),
                    500..=599 => ports::CompletionError::ProviderError {
                        status_code: 502,
                        message,
                    },
                    other => ports::CompletionError::ProviderError {
                        status_code: other,
                        message,
                    },
                },
            })
    }

    async fn try_privacy_classify(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ports::CompletionError> {
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await?;
        let _guard = ConcurrentSlotGuard::new(slot);

        self.inference_provider_pool
            .privacy_classify(model_name, body, extra)
            .await
            .map_err(|e| match e {
                inference_providers::PrivacyClassifyError::RequestFailed(msg) => {
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: msg,
                    }
                }
                inference_providers::PrivacyClassifyError::Overloaded { retry_after_secs } => {
                    ports::CompletionError::UpstreamOverloaded { retry_after_secs }
                }
                inference_providers::PrivacyClassifyError::HttpError {
                    status_code,
                    message,
                } => match status_code {
                    401 | 403 => ports::CompletionError::ProviderError {
                        status_code: 500,
                        message: "The model is currently unavailable. Please try again later."
                            .to_string(),
                    },
                    429 => ports::CompletionError::RateLimitExceeded(
                        "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".to_string(),
                    ),
                    503 => ports::CompletionError::UpstreamOverloaded {
                        retry_after_secs: None,
                    },
                    // Kept distinct so callers can report a timeout.
                    504 => ports::CompletionError::ProviderError {
                        status_code: 504,
                        message,
                    },
                    500..=599 => ports::CompletionError::ProviderError {
                        status_code: 502,
                        message,
                    },
                    other => ports::CompletionError::ProviderError {
                        status_code: other,
                        message,
                    },
                },
            })
    }

    async fn try_score(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        request_hash: String,
        params: inference_providers::ScoreParams,
    ) -> Result<inference_providers::ScoreResponse, ports::CompletionError> {
        // Acquire concurrent request slot to enforce organization limits
        let slot = self
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await?;

        // Create RAII guard to ensure slot is released on drop (panic, error, or success)
        let _guard = ConcurrentSlotGuard::new(slot);

        // Call inference provider pool
        // The guard will automatically release the slot when this function returns or panics
        let result = self
            .inference_provider_pool
            .score(params, request_hash)
            .await;

        // Map provider errors to service errors with proper status codes
        result.map_err(|e| match e {
            inference_providers::ScoreError::GenerationError(msg) => {
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: msg,
                }
            }
            inference_providers::ScoreError::E2eeReplay(msg) => {
                ports::CompletionError::E2eeReplay(msg)
            }
            inference_providers::ScoreError::HttpError {
                status_code,
                message,
            } => match status_code {
                401 | 403 => ports::CompletionError::ProviderError {
                    status_code: 500,
                    message: "The model is currently unavailable. Please try again later."
                        .to_string(),
                },
                429 => ports::CompletionError::RateLimitExceeded(
                    "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".to_string(),
                ),
                503 => ports::CompletionError::ServiceOverloaded(message),
                500..=599 => ports::CompletionError::ProviderError {
                    status_code: 502,
                    message,
                },
                other => ports::CompletionError::ProviderError {
                    status_code: other,
                    message,
                },
            },
        })
    }

    async fn get_model(
        &self,
        model_name: &str,
        caller: crate::models::ModelCaller,
    ) -> Result<Option<crate::models::ModelWithPricing>, anyhow::Error> {
        self.resolve_model_cached(model_name, caller).await
    }

    fn get_inference_provider_pool(
        &self,
    ) -> std::sync::Arc<crate::inference_provider_pool::InferenceProviderPool> {
        self.inference_provider_pool.clone()
    }

    async fn invalidate_org_concurrent_limit(&self, org_id: Uuid) {
        self.org_concurrent_limits.invalidate(&org_id).await;
    }
}

pub use ports::*;

#[cfg(test)]
mod provider_attribution_tests;

#[cfg(test)]
mod long_context_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::test_utils::{MockAttestationService, MockUsageService};
    use bytes::Bytes;
    use futures::{stream, StreamExt};
    use inference_providers::models::{
        ChatChoice, ChatCompletionChunk, ChatDelta, FinishReason, TokenUsage,
    };
    use std::time::Duration;

    #[tokio::test]
    async fn background_usage_write_survives_wait_timeout() {
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        let write = async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ = finished_tx.send(());
            Ok(())
        };
        let task = spawn_usage_write(
            &tokio::runtime::Handle::current(),
            write,
            Uuid::new_v4(),
            Duration::from_secs(1),
        );

        assert!(tokio::time::timeout(Duration::from_millis(10), task)
            .await
            .is_err());
        assert!(
            tokio::time::timeout(Duration::from_millis(300), finished_rx)
                .await
                .expect("background write should finish")
                .is_ok()
        );
    }

    #[tokio::test]
    async fn background_usage_write_has_hard_cap() {
        let (held_tx, held_rx) = tokio::sync::oneshot::channel::<()>();
        let write = async move {
            let _held_tx = held_tx;
            std::future::pending::<()>().await;
            Ok(())
        };
        let task = spawn_usage_write(
            &tokio::runtime::Handle::current(),
            write,
            Uuid::new_v4(),
            Duration::from_millis(30),
        );

        assert!(tokio::time::timeout(Duration::from_millis(300), task)
            .await
            .expect("hard cap should finish the task")
            .is_ok());
        assert!(held_rx.await.is_err(), "hard cap should cancel the write");
    }

    fn terminal_test_stream(
        events: Vec<Result<SSEEvent, inference_providers::CompletionError>>,
    ) -> InterceptStream<
        impl Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
    > {
        let now = Instant::now();
        InterceptStream {
            inner: stream::iter(events),
            attestation_service: Arc::new(MockAttestationService),
            usage_service: Arc::new(MockUsageService),
            metrics_service: Arc::new(CapturingMetricsService::new()),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            model_id: Uuid::new_v4(),
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time: now,
            provider_start_time: now,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags: CompletionServiceImpl::create_metric_tags("test-model"),
            concurrent_slot: None,
            last_usage_stats: None,
            estimated_input_tokens: 7,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: false,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: None,
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        }
    }

    fn terminal_control_event(raw_bytes: &'static [u8]) -> SSEEvent {
        SSEEvent {
            raw_bytes: Bytes::from_static(raw_bytes),
            chunk: None,
            raw_passthrough: true,
        }
    }

    fn usage_test_chunk(
        content: Option<&str>,
        reasoning_content: Option<&str>,
        usage: Option<TokenUsage>,
        finish_reason: Option<FinishReason>,
    ) -> SSEEvent {
        SSEEvent {
            raw_bytes: Bytes::from_static(b"data: test\n\n"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-usage-test".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![ChatChoice {
                    index: 0,
                    delta: Some(ChatDelta {
                        content: content.map(str::to_string),
                        reasoning_content: reasoning_content.map(str::to_string),
                        ..Default::default()
                    }),
                    logprobs: None,
                    finish_reason,
                    stop_reason: None,
                    token_ids: None,
                }],
                usage,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        }
    }

    async fn recorded_usage(
        service: &crate::test_utils::CapturingUsageService,
    ) -> Vec<crate::usage::RecordUsageServiceRequest> {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let requests = service.get_requests();
                if !requests.is_empty() {
                    return requests;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("usage should be recorded")
    }

    #[tokio::test]
    async fn chat_stream_settlement_marks_unknown_only_after_the_write_hard_cap() {
        let service = Arc::new(crate::test_utils::CapturingUsageService::new());
        service
            .stall_recording
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
            Some("hello"),
            Some("chat"),
            Some(TokenUsage::new(4, 1)),
            None,
        ))]);
        stream.usage_service = service.clone();
        let budget_id = stream.budget_id.unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        assert_eq!(recorded_usage(&service).await[0].budget_id, Some(budget_id));

        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(3)).await;
        assert!(service.unknown_outcomes.lock().unwrap().is_empty());
        tokio::time::advance(Duration::from_secs(30)).await;
        tokio::time::resume();
        tokio::time::timeout(Duration::from_secs(2), async {
            while service.unknown_outcomes.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the write hard cap should mark the reservation unknown");
        assert_eq!(*service.unknown_outcomes.lock().unwrap(), [budget_id]);
    }

    #[tokio::test]
    async fn streamed_usage_without_provider_id_is_recorded_once() {
        use crate::test_utils::CapturingUsageService;

        for usage in [None, Some(TokenUsage::new(42, 11))] {
            let service = Arc::new(CapturingUsageService::new());
            let mut event = usage_test_chunk(Some("hello world"), None, usage.clone(), None);
            if let Some(StreamChunk::Chat(chunk)) = event.chunk.as_mut() {
                chunk.id.clear();
            }
            let mut stream = terminal_test_stream(vec![Ok(event)]);
            stream.usage_service = service.clone();
            assert!(stream.next().await.unwrap().is_ok());
            drop(stream);
            let requests = recorded_usage(&service).await;
            assert_eq!(requests.len(), 1);
            assert_eq!(
                requests[0].input_tokens,
                if usage.is_some() { 42 } else { 7 }
            );
            assert_eq!(
                requests[0].output_tokens,
                if usage.is_some() { 11 } else { 2 }
            );
            assert!(requests[0].provider_request_id.is_none());
            assert!(requests[0].inference_id.is_some());
            assert_eq!(
                requests[0].stop_reason,
                Some(crate::usage::StopReason::ClientDisconnect)
            );
        }
    }

    #[tokio::test]
    async fn a_dropped_stream_counts_as_in_flight_before_its_write_runs() {
        use crate::test_utils::CapturingUsageService;

        let service = Arc::new(CapturingUsageService::new());
        service
            .stall_recording
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
            Some("hello"),
            None,
            Some(TokenUsage::new(42, 11)),
            None,
        ))]);
        stream.usage_service = service;
        stream.budget_id = None;
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        // Counted synchronously by the drop itself, so a shutdown drain cannot miss it
        // while the blocking task has not started.
        assert!(crate::detached::live() >= 1);
    }

    #[tokio::test]
    async fn a_minted_stream_record_is_published_under_its_minted_id() {
        use crate::test_utils::CapturingUsageService;

        let installed = crate::usage_sink::test_support::install_sink(3);
        let minted = Uuid::new_v4();
        let service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
            Some("hello"),
            None,
            Some(TokenUsage::new(42, 11)),
            None,
        ))]);
        stream.usage_service = service.clone();
        stream.budget_id = None;
        stream.minted_inference_id = Some(minted);
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        let sent = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let sent = installed.sink.sent();
                if !sent.is_empty() {
                    return sent;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the record is published");
        assert_eq!(sent.len(), 1);
        let cloud_platform_events::ParsedMessage::UsageV2(message) =
            cloud_platform_events::parse_message(sent[0].as_bytes()).unwrap()
        else {
            panic!("version 2 message");
        };
        // The id minted at request start, not the one derived from the provider's.
        assert_eq!(message.usage.inference_id, minted.to_string());
        assert_eq!(
            message.usage.inference_type,
            cloud_platform_events::InferenceType::ChatCompletionStream
        );
        assert!(service.get_requests().is_empty(), "exactly one writer");
    }

    #[tokio::test]
    async fn a_stream_record_without_a_minted_id_keeps_the_derived_id_when_no_queue_is_installed() {
        use crate::test_utils::CapturingUsageService;

        let service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
            Some("hello"),
            None,
            Some(TokenUsage::new(42, 11)),
            None,
        ))]);
        stream.usage_service = service.clone();
        stream.budget_id = None;
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        let requests = recorded_usage(&service).await;
        assert_eq!(
            requests[0].inference_id,
            Some(hash_inference_id_to_uuid("chat-usage-test"))
        );
    }

    #[tokio::test]
    async fn partial_nonzero_usage_is_supplemented_after_more_output() {
        use crate::test_utils::CapturingUsageService;

        let service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                Some("abcd"),
                None,
                Some(TokenUsage::new_with_cache(42, 1, 30)),
                None,
            )),
            Ok(usage_test_chunk(Some("efghijklmnop"), None, None, None)),
        ]);
        stream.usage_service = service.clone();
        assert!(stream.next().await.unwrap().is_ok());
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        let requests = recorded_usage(&service).await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 42);
        assert_eq!(requests[0].output_tokens, 4);
        assert_eq!(requests[0].cache_read_tokens, 30);
        assert!(requests[0].avg_itl_ms.is_none());
    }

    #[tokio::test]
    async fn final_usage_survives_disconnect_before_done_without_estimation() {
        use crate::test_utils::CapturingUsageService;

        let service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(Some("abcdefghijklmnop"), None, None, None)),
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(42, 1)),
                Some(FinishReason::Stop),
            )),
            Ok(terminal_control_event(b"data: [DONE]\n\n")),
        ]);
        stream.usage_service = service.clone();
        assert!(stream.next().await.unwrap().is_ok());
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        let requests = recorded_usage(&service).await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].output_tokens, 1);
    }

    #[tokio::test]
    async fn incomplete_stream_records_estimated_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(Some("hello"), None, None, None)),
            Ok(usage_test_chunk(Some("world"), Some("abc"), None, None)),
        ]);
        stream.usage_service = usage_service.clone();
        stream.metrics_service = metrics_service.clone();
        let budget_id = stream.budget_id.expect("stream has a reservation");
        let organization_id = stream.organization_id;
        let workspace_id = stream.workspace_id;
        let api_key_id = stream.api_key_id;
        let model_id = stream.model_id;
        assert!(stream.next().await.is_some());
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].budget_id, Some(budget_id));
        assert!(usage_service.unknown_outcomes.lock().unwrap().is_empty());
        assert_eq!(requests[0].input_tokens, 7);
        assert_eq!(requests[0].output_tokens, 3);
        assert_eq!(requests[0].cache_read_tokens, 0);
        assert!(requests[0].cache_write.is_none());
        assert_eq!(requests[0].profiled_cache_write_tokens, 0);
        assert_eq!(requests[0].organization_id, organization_id);
        assert_eq!(requests[0].workspace_id, workspace_id);
        assert_eq!(requests[0].api_key_id, api_key_id);
        assert_eq!(requests[0].model_id, model_id);
        assert_eq!(
            requests[0].provider_request_id.as_deref(),
            Some("chat-usage-test")
        );
        assert_eq!(
            requests[0].inference_id,
            Some(hash_inference_id_to_uuid("chat-usage-test"))
        );
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::ClientDisconnect)
        );
        let metrics = metrics_service.get_metrics();
        let estimate_metrics: Vec<_> = metrics
            .iter()
            .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
            .collect();
        assert_eq!(estimate_metrics.len(), 1);
        let estimate_tags = &estimate_metrics[0].tags;
        assert!(estimate_tags.iter().any(|tag| tag == "model:test-model"));
        assert!(estimate_tags
            .iter()
            .any(|tag| tag.starts_with("environment:")));
        assert!(estimate_tags
            .iter()
            .any(|tag| tag.starts_with("input_bucket:")));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_TOKENS_PER_SECOND));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT));
        for (name, count) in [
            (METRIC_TOKENS_INPUT, 7),
            (METRIC_TOKENS_OUTPUT, 3),
            (METRIC_TOKENS_CACHED, 0),
        ] {
            assert!(metrics.iter().any(|metric| {
                metric.name == name && matches!(metric.value, MetricValue::Count(v) if v == count)
            }));
        }
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_CACHE_HIT_RATE));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_DECODING_TIME));
        assert!(requests[0].avg_itl_ms.is_none());
    }

    #[tokio::test]
    async fn stream_with_provider_usage_records_exact_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(Some("hello"), None, None, None)),
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(37, 11)),
                Some(FinishReason::Stop),
            )),
        ]);
        stream.usage_service = usage_service.clone();
        stream.metrics_service = metrics_service.clone();
        let _ = stream.by_ref().collect::<Vec<_>>().await;
        assert_eq!(stream.observed_chunk_count, 2);
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 37);
        assert_eq!(requests[0].output_tokens, 11);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::Stop)
        );
        assert!(metrics_service.get_metrics().iter().any(|metric| {
            metric.name == METRIC_TOKENS_INPUT && matches!(metric.value, MetricValue::Count(37))
        }));
        assert!(metrics_service.get_metrics().iter().any(|metric| {
            metric.name == METRIC_TOKENS_OUTPUT && matches!(metric.value, MetricValue::Count(11))
        }));
        assert!(!metrics_service
            .get_metrics()
            .iter()
            .any(|metric| metric.name == "cloud_api.usage.estimated_stream"));
        assert!(metrics_service
            .get_metrics()
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
    }

    #[tokio::test]
    async fn stream_usage_after_terminal_choice_records_exact_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                Some("done"),
                None,
                None,
                Some(FinishReason::Stop),
            )),
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(37, 11)),
                None,
            )),
        ]);
        stream.usage_service = usage_service.clone();
        let _ = stream.collect::<Vec<_>>().await;
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 37);
        assert_eq!(requests[0].output_tokens, 11);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::Stop)
        );
    }

    #[tokio::test]
    async fn incomplete_stream_multibyte_output_uses_utf8_bytes() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let content = "你好世界";
        let mut stream =
            terminal_test_stream(vec![Ok(usage_test_chunk(Some(content), None, None, None))]);
        stream.usage_service = usage_service.clone();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 7);
        assert_eq!(
            requests[0].output_tokens,
            estimate_tokens_from_bytes(content.len()) as i32
        );
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::ClientDisconnect)
        );
    }

    #[tokio::test]
    async fn stream_provider_error_after_content_records_no_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(Some("partial output"), None, None, None)),
            Err(inference_providers::CompletionError::CompletionError(
                "provider failed".to_string(),
            )),
        ]);
        stream.usage_service = usage_service.clone();
        assert!(stream.next().await.is_some());
        assert!(stream.next().await.unwrap().is_err());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        assert!(usage_service.get_requests().is_empty());
    }

    #[tokio::test]
    async fn incomplete_stream_estimate_kill_switch() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream =
            terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
        stream.usage_service = usage_service.clone();
        stream.usage_estimate_incomplete_streams = false;
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(usage_service.get_requests().is_empty());
    }

    #[tokio::test]
    async fn stream_provider_error_after_role_only_chunk_records_no_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(None, None, None, None)),
            Err(inference_providers::CompletionError::CompletionError(
                "provider failed".to_string(),
            )),
        ]);
        stream.usage_service = usage_service.clone();
        assert!(stream.next().await.is_some());
        assert!(stream.next().await.unwrap().is_err());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        assert!(usage_service.get_requests().is_empty());
    }

    #[tokio::test]
    async fn incomplete_stream_role_only_chunk_records_zero_output() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(None, None, None, None))]);
        stream.usage_service = usage_service.clone();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 7);
        assert_eq!(requests[0].output_tokens, 0);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::ClientDisconnect)
        );
    }

    #[tokio::test]
    async fn incomplete_stream_estimate_emits_token_volume_metrics() {
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream =
            terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
        stream.metrics_service = metrics_service.clone();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let metrics = metrics_service.get_metrics();
        assert!(metrics.iter().any(|metric| {
            metric.name == METRIC_TOKENS_INPUT && matches!(metric.value, MetricValue::Count(7))
        }));
        assert!(metrics.iter().any(|metric| {
            metric.name == METRIC_TOKENS_OUTPUT && matches!(metric.value, MetricValue::Count(1))
        }));
        assert!(metrics
            .iter()
            .any(|metric| metric.name == METRIC_TOKENS_CACHED));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_CACHE_HIT_RATE));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_TOKENS_PER_SECOND));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_DECODING_TIME));
        assert!(!metrics
            .iter()
            .any(|metric| metric.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT));
    }

    #[tokio::test]
    async fn completed_stream_with_partial_start_usage_records_incomplete() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(42, 0)),
                None,
            )),
            Ok(usage_test_chunk(Some("hello world"), None, None, None)),
        ]);
        stream.usage_service = usage_service.clone();
        stream.metrics_service = metrics_service.clone();
        let _ = stream.collect::<Vec<_>>().await;
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 42);
        assert_eq!(requests[0].output_tokens, 2);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::Incomplete)
        );
        assert_eq!(
            metrics_service
                .get_metrics()
                .iter()
                .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn incomplete_stream_completed_without_usage_records_incomplete() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream =
            terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
        stream.usage_service = usage_service.clone();
        let _ = stream.collect::<Vec<_>>().await;
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 7);
        assert_eq!(requests[0].output_tokens, 1);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::Incomplete)
        );
    }

    #[tokio::test]
    async fn stream_tool_call_only_chunk_counts_output() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut event = usage_test_chunk(None, None, None, None);
        if let Some(StreamChunk::Chat(chunk)) = &mut event.chunk {
            chunk.choices[0].delta.as_mut().unwrap().tool_calls =
                Some(vec![inference_providers::models::ToolCallDelta {
                    id: None,
                    type_: None,
                    index: Some(0),
                    function: Some(inference_providers::models::FunctionCallDelta {
                        name: Some("lookup".to_string()),
                        arguments: Some("{\"city\":\"Paris\"}".to_string()),
                    }),
                    thought_signature: None,
                }]);
        }
        let mut stream = terminal_test_stream(vec![Ok(event)]);
        stream.usage_service = usage_service.clone();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 7);
        assert_eq!(requests[0].output_tokens, 5);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::ClientDisconnect)
        );
    }

    #[test]
    fn estimate_text_input_tokens_ignores_tools() {
        let base: inference_providers::ChatCompletionParams =
            serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .unwrap();
        let mut with_tools = base.clone();
        with_tools.tools = Some(vec![inference_providers::models::ToolDefinition {
            type_: "function".to_string(),
            function: inference_providers::models::FunctionDefinition {
                strict: None,
                name: "lookup".to_string(),
                description: Some("Find a place".to_string()),
                parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            },
        }]);
        assert_eq!(estimate_text_input_tokens(&base), 1);
        assert_eq!(
            estimate_text_input_tokens(&with_tools),
            estimate_text_input_tokens(&base)
        );
        assert!(estimate_input_tokens(&with_tools) > estimate_input_tokens(&base));
    }

    #[test]
    fn client_encryption_markers_exclude_the_routing_pin() {
        for key in [
            crate::common::encryption_headers::SIGNING_ALGO,
            crate::common::encryption_headers::CLIENT_PUB_KEY,
            crate::common::encryption_headers::ENCRYPTION_VERSION,
            crate::common::encryption_headers::ENCRYPT_ALL_FIELDS,
        ] {
            let mut extra = std::collections::HashMap::new();
            extra.insert(key.to_string(), serde_json::json!("value"));
            assert!(
                CompletionServiceImpl::extra_has_client_encryption(&extra),
                "{key} alone must count as client encryption"
            );
        }

        let mut pin_only = std::collections::HashMap::new();
        pin_only.insert(
            crate::common::encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::json!("value"),
        );
        assert!(!CompletionServiceImpl::extra_has_client_encryption(
            &pin_only
        ));
        assert!(!CompletionServiceImpl::extra_has_client_encryption(
            &std::collections::HashMap::new()
        ));
    }

    #[test]
    fn usage_estimate_is_skipped_for_encrypted_requests_unless_served_outside_the_near_fleet() {
        use crate::usage::{ProviderAttribution, ServedProviderType};

        let served = |served_provider_type| ProviderAttribution {
            served_provider_type,
            ..Default::default()
        };
        assert!(!CompletionServiceImpl::usage_estimate_allowed(
            true,
            &served(Some(ServedProviderType::Vllm))
        ));
        assert!(
            !CompletionServiceImpl::usage_estimate_allowed(true, &served(None)),
            "encrypted request with unknown provider must not be estimated"
        );
        for served_type in [
            Some(ServedProviderType::Vllm),
            Some(ServedProviderType::External),
            Some(ServedProviderType::Chutes),
            Some(ServedProviderType::Tinfoil),
            None,
        ] {
            assert!(
                CompletionServiceImpl::usage_estimate_allowed(false, &served(served_type)),
                "plaintext requests are always estimated"
            );
        }
        for served_type in [
            Some(ServedProviderType::External),
            Some(ServedProviderType::Chutes),
            Some(ServedProviderType::Tinfoil),
        ] {
            assert!(
                CompletionServiceImpl::usage_estimate_allowed(true, &served(served_type)),
                "encryption headers must not switch estimates off on other providers"
            );
        }
    }

    #[test]
    fn estimate_input_tokens_ignores_prior_reasoning() {
        let base: inference_providers::ChatCompletionParams =
            serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"}
                ]
            }))
            .unwrap();
        let mut with_reasoning = base.clone();
        with_reasoning.messages[1].reasoning_content = Some("x".repeat(4_000));

        assert_eq!(
            estimate_input_tokens(&with_reasoning),
            estimate_input_tokens(&base)
        );
    }

    #[tokio::test]
    async fn stream_without_chat_chunks_records_no_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![]);
        stream.usage_service = usage_service.clone();
        let _ = stream.collect::<Vec<_>>().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(usage_service.get_requests().is_empty());
    }

    #[test]
    fn estimate_tokens_from_bytes_boundaries() {
        assert_eq!(estimate_tokens_from_bytes(0), 1);
        assert_eq!(estimate_tokens_from_bytes(4), 1);
        assert_eq!(estimate_tokens_from_bytes(9), 2);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            estimate_tokens_from_bytes((u32::MAX as usize + 1) * 4),
            u32::MAX
        );
    }

    #[tokio::test]
    async fn stream_with_partial_start_usage_estimates_output() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new_with_cache(42, 0, 30)),
                None,
            )),
            Ok(usage_test_chunk(Some("hello world"), None, None, None)),
        ]);
        stream.usage_service = usage_service.clone();
        stream.metrics_service = metrics_service.clone();
        assert!(stream.next().await.is_some());
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 42);
        assert_eq!(requests[0].output_tokens, 2);
        assert_eq!(requests[0].cache_read_tokens, 30);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::ClientDisconnect)
        );
        assert!(requests[0].avg_itl_ms.is_none());
        assert_eq!(
            metrics_service
                .get_metrics()
                .iter()
                .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn stream_with_partial_start_usage_and_final_usage_records_exact_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(42, 0)),
                None,
            )),
            Ok(usage_test_chunk(Some("hello world"), None, None, None)),
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(42, 11)),
                Some(FinishReason::Stop),
            )),
        ]);
        stream.usage_service = usage_service.clone();
        stream.metrics_service = metrics_service.clone();
        let _ = stream.by_ref().collect::<Vec<_>>().await;
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 42);
        assert_eq!(requests[0].output_tokens, 11);
        assert_eq!(
            requests[0].stop_reason,
            Some(crate::usage::StopReason::Stop)
        );
        assert!(!metrics_service
            .get_metrics()
            .iter()
            .any(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE));
    }

    #[tokio::test]
    async fn stream_with_partial_start_usage_kill_switch_keeps_provider_usage() {
        use crate::test_utils::CapturingUsageService;

        let usage_service = Arc::new(CapturingUsageService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(
                None,
                None,
                Some(TokenUsage::new(42, 0)),
                None,
            )),
            Ok(usage_test_chunk(Some("hello world"), None, None, None)),
        ]);
        stream.usage_service = usage_service.clone();
        stream.usage_estimate_incomplete_streams = false;
        assert!(stream.next().await.is_some());
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].input_tokens, 42);
        assert_eq!(requests[0].output_tokens, 0);
    }

    #[tokio::test]
    async fn interrupted_stream_bills_observed_usage_against_its_reservation() {
        use crate::test_utils::CapturingUsageService;
        use crate::usage::StopReason;

        for reason in [
            StopReason::Incomplete,
            StopReason::ProviderError,
            StopReason::ClientDisconnect,
        ] {
            let usage = Arc::new(CapturingUsageService::new());
            let chunk = serde_json::from_value(serde_json::json!({
                "id":"chat_partial", "object":"chat.completion.chunk", "created":0,
                "model":"test-model", "choices":[],
                "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,
                    "prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":3}}
            }))
            .unwrap();
            let mut events = vec![Ok(SSEEvent {
                raw_bytes: Bytes::new(),
                chunk: Some(StreamChunk::Chat(chunk)),
                raw_passthrough: false,
            })];
            if reason == StopReason::ProviderError {
                events.push(Err(inference_providers::CompletionError::CompletionError(
                    "upstream interrupted".into(),
                )));
            }
            let mut stream = terminal_test_stream(events);
            stream.usage_service = usage.clone();
            let budget_id = stream.budget_id;
            assert!(stream.next().await.unwrap().is_ok());
            if reason != StopReason::ClientDisconnect {
                while stream.next().await.is_some() {}
            }
            drop(stream);

            tokio::time::timeout(Duration::from_secs(2), async {
                while usage.get_requests().is_empty() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("observed usage must be billed even without a terminal event");
            let records = usage.get_requests();
            assert_eq!(records.len(), 1);
            let recorded = &records[0];
            assert_eq!(recorded.budget_id, budget_id);
            assert_eq!(recorded.input_tokens, 10);
            assert_eq!(recorded.output_tokens, 5);
            assert_eq!(recorded.cache_read_tokens, 2);
            assert_eq!(recorded.profiled_cache_write_tokens, 3);
            assert_eq!(recorded.stop_reason, Some(reason));
        }
    }

    #[tokio::test]
    async fn complete_done_marker_stops_polling_the_upstream() {
        let trailing_error = inference_providers::CompletionError::CompletionError(
            "must not be observed after [DONE]".to_string(),
        );
        let mut stream = terminal_test_stream(vec![
            Ok(terminal_control_event(b"data: [DONE]\n")),
            Ok(terminal_control_event(b"\n")),
            Err(trailing_error),
        ]);

        let events = stream.by_ref().collect::<Vec<_>>().await;
        let forwarded = events
            .into_iter()
            .map(|event| event.expect("terminal events should be forwarded"))
            .map(|event| event.raw_bytes.to_vec())
            .collect::<Vec<_>>();

        assert_eq!(forwarded, vec![b"data: [DONE]\n".to_vec(), b"\n".to_vec()]);
        assert!(stream.stream_completed);
        assert!(stream.last_error.is_none());
        assert!(matches!(&stream.state, StreamState::Done));
    }

    #[tokio::test]
    async fn incomplete_done_marker_releases_without_publishing_a_signature() {
        let expected_error = "upstream disconnected before the terminal separator";
        let mut stream = terminal_test_stream(vec![
            Ok(terminal_control_event(b"data: [DONE]\n")),
            Err(inference_providers::CompletionError::CompletionError(
                expected_error.to_string(),
            )),
        ]);

        let events = stream.by_ref().collect::<Vec<_>>().await;
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0]
                .as_ref()
                .expect("marker should be forwarded")
                .raw_bytes,
            Bytes::from_static(b"data: [DONE]\n")
        );
        assert!(matches!(
            &events[1],
            Err(inference_providers::CompletionError::CompletionError(message))
                if message == expected_error
        ));
        assert!(stream.stream_completed);
        assert!(stream.last_error.is_some());
        assert!(matches!(&stream.state, StreamState::Done));
    }

    #[tokio::test]
    async fn oversized_done_marker_is_rejected_before_signature_finalization() {
        let padding = " ".repeat(MAX_PROVIDER_DONE_EVENT_BYTES);
        let mut stream = terminal_test_stream(vec![Ok(SSEEvent {
            raw_bytes: Bytes::from(format!("data: [DONE]{padding}\n")),
            chunk: None,
            raw_passthrough: true,
        })]);

        let events = stream.by_ref().collect::<Vec<_>>().await;

        assert!(matches!(
            &events[..],
            [Err(inference_providers::CompletionError::CompletionError(message))]
                if message == "Malformed SSE stream: [DONE] marker is too large"
        ));
        assert!(!stream.saw_upstream_done_marker);
        assert!(stream.last_error.is_some());
        assert!(matches!(&stream.state, StreamState::Done));
    }

    #[tokio::test]
    async fn oversized_done_marker_with_separate_separator_is_rejected() {
        let marker_prefix = b"data: [DONE]\n";
        let padding = " ".repeat(MAX_PROVIDER_DONE_EVENT_BYTES - marker_prefix.len());
        let marker = Bytes::from(format!("data: [DONE]{padding}\n"));
        assert_eq!(marker.len(), MAX_PROVIDER_DONE_EVENT_BYTES);

        let mut stream = terminal_test_stream(vec![
            Ok(SSEEvent {
                raw_bytes: marker,
                chunk: None,
                raw_passthrough: true,
            }),
            Ok(terminal_control_event(b"\n")),
        ]);

        let events = stream.by_ref().collect::<Vec<_>>().await;

        assert!(matches!(
            &events[..],
            [Ok(_), Err(inference_providers::CompletionError::CompletionError(message))]
                if message == "Malformed SSE stream: [DONE] marker is too large"
        ));
        assert!(stream.saw_upstream_done_marker);
        assert!(stream.last_error.is_some());
        assert!(matches!(&stream.state, StreamState::Done));
    }

    #[tokio::test]
    async fn test_intercept_stream_metrics() {
        let metrics_service = Arc::new(CapturingMetricsService::new());
        let attestation_service = Arc::new(MockAttestationService);
        let usage_service = Arc::new(MockUsageService);

        let organization_id = Uuid::new_v4();
        let workspace_id = Uuid::new_v4();
        let api_key_id = Uuid::new_v4();
        let model_id = Uuid::new_v4();

        // Create a stream with a content chunk and a usage chunk
        let content_chunk = SSEEvent {
            raw_bytes: Bytes::from("data: ..."),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![],
                usage: None,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        };

        let usage_chunk = SSEEvent {
            raw_bytes: Bytes::from("data: ..."),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![ChatChoice {
                    index: 0,
                    delta: None,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                    stop_reason: None,
                    token_ids: None,
                }],
                usage: Some(TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 20,
                    total_tokens: 30,
                    prompt_tokens_details: Some(serde_json::json!({
                        "cached_tokens": 3,
                        "cache_write_tokens": 4,
                    })),
                    ..Default::default()
                }),
                service_tier: Some("priority".to_string()),
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        };

        let stream = stream::iter(vec![Ok(content_chunk), Ok(usage_chunk)]);

        let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

        let now = Instant::now();
        let mut intercept_stream = InterceptStream {
            inner: stream,
            attestation_service,
            usage_service,
            metrics_service: metrics_service.clone(),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time: now,
            provider_start_time: now,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags,
            concurrent_slot: None,
            last_usage_stats: None,
            estimated_input_tokens: 1,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: true,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: None,
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        };

        // Consume both provider chunks, then verify the usage dimensions captured
        // by the streaming interceptor before it finalizes and records billing.
        assert!(intercept_stream.next().await.is_some());
        assert!(intercept_stream.next().await.is_some());
        assert_eq!(
            intercept_stream.provider_service_tier.as_deref(),
            Some("priority")
        );
        let captured_usage = intercept_stream
            .last_usage_stats
            .as_ref()
            .expect("stream usage should be captured");
        assert_eq!(captured_usage.cached_tokens(), 3);
        assert_eq!(captured_usage.cache_write_tokens(), 4);
        assert!(intercept_stream.next().await.is_none());
        drop(intercept_stream);

        // Wait for async usage recording in Drop to complete
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Verify metrics
        let metrics = metrics_service.get_metrics();

        // Should have:
        // 1. latency.time_to_first_token (Backend TTFT from first chunk)
        // 2. latency.time_to_first_token_total (E2E TTFT from first chunk)
        // 3. latency.total (from Drop handler)
        // 4. tokens_per_second (from Drop handler)
        assert!(
            metrics.len() >= 4,
            "Expected at least 4 metrics, got {}",
            metrics.len()
        );

        let ttft = metrics
            .iter()
            .find(|m| m.name == METRIC_LATENCY_TTFT)
            .expect("TTFT metric missing");
        assert!(matches!(ttft.value, MetricValue::Latency(_)));
        assert!(ttft
            .tags
            .contains(&format!("{}:{}", TAG_MODEL, "test-model")));

        let bucketed_ttft = metrics
            .iter()
            .find(|m| m.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT)
            .expect("bucketed streaming TTFT metric missing");
        assert!(matches!(bucketed_ttft.value, MetricValue::Latency(_)));
        assert!(bucketed_ttft
            .tags
            .contains(&format!("{}:{}", TAG_INPUT_BUCKET, "0-1k")));

        let bucketed_e2e_ttft = metrics
            .iter()
            .find(|m| m.name == METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT)
            .expect("bucketed streaming E2E TTFT metric missing");
        assert!(matches!(bucketed_e2e_ttft.value, MetricValue::Latency(_)));
        assert!(bucketed_e2e_ttft
            .tags
            .contains(&format!("{}:{}", TAG_INPUT_BUCKET, "0-1k")));

        let total_latency = metrics
            .iter()
            .find(|m| m.name == METRIC_LATENCY_TOTAL)
            .expect("Total latency metric missing");
        assert!(matches!(total_latency.value, MetricValue::Latency(_)));

        let tps = metrics
            .iter()
            .find(|m| m.name == METRIC_TOKENS_PER_SECOND)
            .expect("TPS metric missing");
        if let MetricValue::Histogram(val) = tps.value {
            assert!(val > 0.0);
        } else {
            panic!("TPS should be a histogram");
        }
    }

    #[test]
    fn cache_hit_rate_percent_computes_and_guards_zero_prompt() {
        // No prompt tokens -> excluded from the distribution (no div-by-zero).
        assert_eq!(cache_hit_rate_percent(0, 0), None);
        assert_eq!(cache_hit_rate_percent(5, 0), None);
        // cached/prompt as a percentage.
        assert_eq!(cache_hit_rate_percent(0, 100), Some(0.0));
        assert_eq!(cache_hit_rate_percent(50, 100), Some(50.0));
        assert_eq!(cache_hit_rate_percent(100, 100), Some(100.0));
        // Defensive: a negative cached count clamps to 0 (cached_tokens() never
        // returns negative, but the helper must not emit a negative rate).
        assert_eq!(cache_hit_rate_percent(-5, 100), Some(0.0));
        // Defensive: cached > prompt clamps to prompt -> capped at 100%.
        assert_eq!(cache_hit_rate_percent(150, 100), Some(100.0));
    }

    #[tokio::test]
    async fn test_intercept_stream_emits_cache_hit_metrics() {
        use crate::test_utils::CapturingUsageService;

        let metrics_service = Arc::new(CapturingMetricsService::new());
        let usage_service = Arc::new(CapturingUsageService::new());
        let now = Instant::now();
        // prompt=10, of which 7 were prefix-cache hits -> 70% hit rate.
        let usage_chunk = SSEEvent {
            raw_bytes: Bytes::from("data: ..."),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![ChatChoice {
                    index: 0,
                    delta: None,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                    stop_reason: None,
                    token_ids: None,
                }],
                usage: Some(TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 20,
                    total_tokens: 30,
                    prompt_tokens_details: Some(serde_json::json!({
                        "cached_tokens": 7,
                        "cache_creation_tokens": 2,
                    })),
                    ..Default::default()
                }),
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        };
        let stream = stream::iter(vec![Ok(usage_chunk)]);
        let intercept_stream = InterceptStream {
            inner: stream,
            attestation_service: Arc::new(MockAttestationService),
            usage_service: usage_service.clone(),
            metrics_service: metrics_service.clone(),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            model_id: Uuid::new_v4(),
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time: now,
            provider_start_time: now,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags: CompletionServiceImpl::create_metric_tags("test-model"),
            concurrent_slot: None,
            last_usage_stats: None,
            estimated_input_tokens: 1,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: true,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: Some(125),
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        };
        let _ = intercept_stream.collect::<Vec<_>>().await;
        // Wait for the fire-and-forget usage/metrics task spawned in Drop to finish.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let metrics = metrics_service.get_metrics();

        let cached = metrics
            .iter()
            .find(|m| m.name == METRIC_TOKENS_CACHED)
            .expect("tokens.cached metric missing");
        assert!(matches!(cached.value, MetricValue::Count(7)));

        let rate = metrics
            .iter()
            .find(|m| m.name == METRIC_CACHE_HIT_RATE)
            .expect("cache.hit_rate metric missing");
        match rate.value {
            MetricValue::Histogram(v) => assert!((v - 70.0).abs() < 1e-9, "hit rate = {v}"),
            _ => panic!("cache.hit_rate should be a histogram"),
        }
        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);
        let cache_write = requests[0]
            .cache_write
            .expect("cache write should be billed");
        assert_eq!(cache_write.tokens, 2);
        assert_eq!(cache_write.cost_per_token, 125);
    }

    #[tokio::test]
    async fn test_intercept_stream_captures_ttft_and_itl() {
        use crate::test_utils::CapturingUsageService;

        let metrics_service = Arc::new(CapturingMetricsService::new());
        let attestation_service = Arc::new(MockAttestationService);
        let usage_service = Arc::new(CapturingUsageService::new());

        let organization_id = Uuid::new_v4();
        let workspace_id = Uuid::new_v4();
        let api_key_id = Uuid::new_v4();
        let model_id = Uuid::new_v4();

        // Create multiple content chunks to test ITL calculation
        let chunk1 = SSEEvent {
            raw_bytes: Bytes::from("data: chunk1"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![],
                usage: None,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        };

        let chunk2 = SSEEvent {
            raw_bytes: Bytes::from("data: chunk2"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![],
                usage: None,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        };

        let usage_chunk = SSEEvent {
            raw_bytes: Bytes::from("data: usage"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![ChatChoice {
                    index: 0,
                    delta: None,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                    stop_reason: None,
                    token_ids: None,
                }],
                usage: Some(TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 20,
                    total_tokens: 30,
                    prompt_tokens_details: None,
                    ..Default::default()
                }),
                service_tier: None,
                prompt_token_ids: None,
                modality: None,
                v4_frame_kind: None,
                system_fingerprint: None,
                extra: Default::default(),
            })),
        };

        // Simulate a stream with delays between chunks
        let stream = stream::iter(vec![Ok(chunk1), Ok(chunk2), Ok(usage_chunk)]);

        let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

        // Use a start time from "before" to simulate real TTFT
        let service_start_time = Instant::now() - Duration::from_millis(50);
        let provider_start_time = Instant::now() - Duration::from_millis(25);

        let intercept_stream = InterceptStream {
            inner: stream,
            attestation_service,
            usage_service: usage_service.clone(),
            metrics_service: metrics_service.clone(),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time,
            provider_start_time,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags,
            concurrent_slot: None,
            last_usage_stats: None,
            estimated_input_tokens: 1,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: true,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: None,
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        };

        // Consume the stream
        let _ = intercept_stream.collect::<Vec<_>>().await;

        // Wait for async usage recording in Drop to complete
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Verify usage was recorded with latency metrics
        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1, "Expected exactly one usage request");

        let req = &requests[0];
        assert_eq!(req.input_tokens, 10);
        assert_eq!(req.output_tokens, 20);

        // TTFT should be captured (>= 50ms since we set start_time 50ms in the past)
        assert!(
            req.ttft_ms.is_some(),
            "TTFT should be captured for streaming"
        );
        assert!(
            req.ttft_ms.unwrap() >= 50,
            "TTFT should be at least 50ms, got {:?}",
            req.ttft_ms
        );

        // ITL should be captured (we had 2 chunks after first token)
        assert!(
            req.avg_itl_ms.is_some(),
            "avg_itl_ms should be captured for streaming with multiple chunks"
        );
    }

    #[tokio::test]
    async fn test_create_metric_tags_includes_model_and_environment() {
        let tags = CompletionServiceImpl::create_metric_tags("gpt-4");

        assert_eq!(tags.len(), 2);
        assert!(tags.iter().any(|t| t.starts_with("model:")));
        assert!(tags.iter().any(|t| t.starts_with("environment:")));
        assert!(tags.iter().any(|t| t == "model:gpt-4"));
    }

    #[tokio::test]
    async fn test_intercept_stream_single_chunk_no_itl() {
        use crate::test_utils::CapturingUsageService;

        let metrics_service = Arc::new(CapturingMetricsService::new());
        let attestation_service = Arc::new(MockAttestationService);
        let usage_service = Arc::new(CapturingUsageService::new());

        let organization_id = Uuid::new_v4();
        let workspace_id = Uuid::new_v4();
        let api_key_id = Uuid::new_v4();
        let model_id = Uuid::new_v4();

        // Single chunk with usage (no inter-token latency to measure)
        let usage_chunk = SSEEvent {
            raw_bytes: Bytes::from("data: usage"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![ChatChoice {
                    index: 0,
                    delta: None,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                    stop_reason: None,
                    token_ids: None,
                }],
                usage: Some(TokenUsage {
                    prompt_tokens: 5,
                    completion_tokens: 1,
                    total_tokens: 6,
                    prompt_tokens_details: None,
                    ..Default::default()
                }),
                service_tier: None,
                prompt_token_ids: None,
                modality: None,
                v4_frame_kind: None,
                system_fingerprint: None,
                extra: Default::default(),
            })),
        };

        let stream = stream::iter(vec![Ok(usage_chunk)]);
        let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

        let now = Instant::now();
        let intercept_stream = InterceptStream {
            inner: stream,
            attestation_service,
            usage_service: usage_service.clone(),
            metrics_service: metrics_service.clone(),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time: now,
            provider_start_time: now,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags,
            concurrent_slot: None,
            last_usage_stats: None,
            estimated_input_tokens: 1,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: true,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: None,
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        };

        let _ = intercept_stream.collect::<Vec<_>>().await;
        tokio::time::sleep(Duration::from_millis(100)).await;

        let requests = usage_service.get_requests();
        assert_eq!(requests.len(), 1);

        let req = &requests[0];
        // TTFT should still be captured
        assert!(req.ttft_ms.is_some(), "TTFT should be captured");
        // ITL should be None since there's only one chunk (no inter-token gaps)
        assert!(
            req.avg_itl_ms.is_none(),
            "avg_itl_ms should be None for single chunk, got {:?}",
            req.avg_itl_ms
        );
    }

    /// Mirrors the cache shape used by `CompletionServiceImpl::org_concurrent_limits`
    /// and `get_org_concurrent_limit`: `moka::future::Cache<Uuid, u32>` populated
    /// via `get_with` (load-on-miss with the closure return becoming the cached
    /// value). Asserts that `Cache::invalidate(&key)` forces the next `get_with`
    /// call to re-run its loader — which is exactly the contract
    /// `invalidate_org_concurrent_limit` relies on for admin PATCHes to take
    /// effect immediately instead of waiting for the 5-minute TTL.
    #[tokio::test]
    async fn test_org_concurrent_limit_cache_invalidates() {
        let cache: Cache<Uuid, u32> = Cache::builder()
            .time_to_live(Duration::from_secs(ORG_LIMIT_CACHE_TTL_SECS))
            .max_capacity(10_000)
            .build();

        let org_id = Uuid::new_v4();

        // First load: repo returns 64 (default).
        let v = cache.get_with(org_id, async { 64u32 }).await;
        assert_eq!(v, 64);

        // Second call with a different loader return — should still hit the
        // cached 64 because the entry is alive.
        let v = cache.get_with(org_id, async { 2u32 }).await;
        assert_eq!(
            v, 64,
            "stale cached value should survive without invalidate"
        );

        // Simulate admin PATCH writing a new limit to the DB and the service
        // invalidating the cache. After this, the next get_with must re-load.
        cache.invalidate(&org_id).await;

        let v = cache.get_with(org_id, async { 2u32 }).await;
        assert_eq!(
            v, 2,
            "after invalidate, next get_with should run the loader and pick up the new value"
        );
    }

    /// Build an `InterceptStream` over `inner` holding `slot`, mirroring the
    /// production construction in `handle_stream_with_context`.
    fn intercept_stream_with_slot<S>(
        inner: S,
        slot: Option<concurrency::ConcurrencySlot>,
    ) -> InterceptStream<S>
    where
        S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
    {
        let now = Instant::now();
        InterceptStream {
            inner,
            attestation_service: Arc::new(MockAttestationService),
            usage_service: Arc::new(MockUsageService),
            metrics_service: Arc::new(CapturingMetricsService::new()),
            request_id: Uuid::new_v4(),
            budget_id: Some(Uuid::new_v4()),
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            model_id: Uuid::new_v4(),
            inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
            service_start_time: now,
            provider_start_time: now,
            first_token_received: false,
            first_token_time: None,
            ttft_ms: None,
            token_count: 0,
            observed_chunk_count: 0,
            last_token_time: None,
            total_itl_ms: 0.0,
            metric_tags: vec![],
            concurrent_slot: slot,
            last_usage_stats: None,
            estimated_input_tokens: 1,
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            usage_estimate_incomplete_streams: true,
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4: false,
            v4_saw_end: false,
            v4_saw_abort: false,
            response_id: None,
            minted_inference_id: None,
            model_name: "test-model".to_string(),
            last_finish_reason: None,
            last_error: None,
            state: StreamState::Streaming,
            attestation_supported: true,
            store_provider_chat_signature: true,
            provider_attribution: crate::usage::ProviderAttribution::default(),
            cache_write_cost_per_token: None,
            requested_service_tier: None,
            provider_service_tier: None,
            latency_reporter: None,
            tracing_context: None,
            caller_credential: None,
        }
    }

    fn content_chunk_event(raw: &'static str) -> SSEEvent {
        SSEEvent {
            raw_bytes: Bytes::from_static(raw.as_bytes()),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: "chat-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1234567890,
                model: "test-model".to_string(),
                choices: vec![],
                usage: None,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: None,
                extra: Default::default(),
            })),
        }
    }

    #[tokio::test]
    async fn test_intercept_stream_releases_slot_on_drop() {
        let registry = concurrency::ConcurrencySlots::new();
        let key = (Uuid::new_v4(), Uuid::new_v4());
        let slot = registry
            .try_acquire(key, 3)
            .expect("slot should be admitted");
        assert_eq!(registry.in_use_for(key), 1);

        {
            let stream =
                stream::iter::<Vec<Result<SSEEvent, inference_providers::CompletionError>>>(vec![]);
            let _intercept_stream = intercept_stream_with_slot(stream, Some(slot));
            // InterceptStream goes out of scope here and Drop is called
        }

        assert_eq!(
            registry.in_use_for(key),
            0,
            "slot should be released after the stream is dropped"
        );
        assert_eq!(registry.tracked_keys(), 0, "idle key should be reclaimed");
    }

    /// A client that disconnects mid-stream drops the `InterceptStream` before
    /// it terminates; the slot must not stay held.
    #[tokio::test]
    async fn dropping_intercept_stream_midway_releases_slot() {
        let registry = concurrency::ConcurrencySlots::new();
        let key = (Uuid::new_v4(), Uuid::new_v4());
        let slot = registry
            .try_acquire(key, 3)
            .expect("slot should be admitted");

        let events: Vec<Result<SSEEvent, inference_providers::CompletionError>> = vec![
            Ok(content_chunk_event("data: chunk1")),
            Ok(content_chunk_event("data: chunk2")),
            Ok(content_chunk_event("data: chunk3")),
        ];
        let mut intercept_stream = intercept_stream_with_slot(stream::iter(events), Some(slot));

        let first = intercept_stream.next().await;
        assert!(first.is_some(), "first chunk should be forwarded");
        assert_eq!(
            registry.in_use_for(key),
            1,
            "slot stays held while the stream is alive"
        );

        drop(intercept_stream);
        assert_eq!(
            registry.in_use_for(key),
            0,
            "dropping a partially consumed stream must release the slot"
        );
    }

    /// Service-level counterpart of the registry test: the limit must hold even
    /// when requests outlive the 600 s TTL the old moka cache used, which is what
    /// let an organization exceed its cap.
    #[tokio::test(start_paused = true)]
    async fn service_limit_holds_for_requests_held_past_600s_and_900s() {
        let model_name = "z-ai/glm-5.1";
        let limit = 3;
        let (service, _usage) =
            super::provider_attribution_tests::completion_service_with_concurrent_limit(
                model_name, false, false, limit,
            )
            .await;
        let model_id = service
            .models_repository
            .resolve_and_get_model(model_name)
            .await
            .expect("model lookup should succeed")
            .expect("model should exist")
            .id;
        let organization_id = Uuid::new_v4();
        let key = (organization_id, model_id);

        let mut slots = Vec::new();
        for _ in 0..limit {
            slots.push(
                service
                    .try_acquire_concurrent_slot(organization_id, model_id, model_name)
                    .await
                    .expect("requests under the limit should be admitted"),
            );
        }
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        tokio::time::advance(Duration::from_secs(601)).await;
        let rejected = service
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await;
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "the cap must hold past the old 600 s TTL, got {rejected:?}"
        );
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        tokio::time::advance(Duration::from_secs(400)).await;
        let rejected = service
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await;
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "the cap must still hold past 900 s, got {rejected:?}"
        );

        // Releasing one slot admits exactly one more request.
        slots.pop();
        let admitted = service
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await;
        assert!(admitted.is_ok(), "a released slot should admit one request");
        let rejected = service
            .try_acquire_concurrent_slot(organization_id, model_id, model_name)
            .await;
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "no second request may slip through, got {rejected:?}"
        );
    }

    /// A provider failure before the first chunk returns `Err` from
    /// `create_chat_completion_stream`; the guard must release the slot.
    #[tokio::test]
    async fn provider_error_before_first_chunk_releases_slot() {
        let model_name = "z-ai/glm-5.1";
        let (service, _usage) =
            super::provider_attribution_tests::completion_service_with_mock_providers(
                model_name, true, true,
            )
            .await;

        let request = super::provider_attribution_tests::completion_request(model_name);
        let result = service.create_chat_completion_stream(request).await;

        assert!(
            result.is_err(),
            "both providers fail, so the call must fail"
        );
        assert_eq!(
            service.concurrent_slots.in_use(),
            0,
            "a failed stream creation must not leak a slot"
        );
        assert_eq!(service.concurrent_slots.tracked_keys(), 0);
    }

    /// The success path hands the slot to the stream: it stays held while the
    /// stream is alive and is released when the stream is dropped.
    #[tokio::test]
    async fn successful_stream_holds_slot_until_dropped() {
        let model_name = "z-ai/glm-5.1";
        let (service, _usage) =
            super::provider_attribution_tests::completion_service_with_mock_providers(
                model_name, false, false,
            )
            .await;

        let request = super::provider_attribution_tests::completion_request(model_name);
        let stream = service
            .create_chat_completion_stream(request)
            .await
            .expect("mock provider should serve the stream");

        assert_eq!(
            service.concurrent_slots.in_use(),
            1,
            "the live stream must hold the slot"
        );

        drop(stream);
        assert_eq!(
            service.concurrent_slots.in_use(),
            0,
            "dropping the stream must release the slot"
        );
        assert_eq!(service.concurrent_slots.tracked_keys(), 0);
    }

    #[tokio::test]
    async fn panic_in_guarded_scope_releases_slot() {
        let registry = concurrency::ConcurrencySlots::new();
        let key = (Uuid::new_v4(), Uuid::new_v4());
        let slot = registry
            .try_acquire(key, 3)
            .expect("slot should be admitted");

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ConcurrentSlotGuard::new(slot);
            panic!("boom");
        }));

        assert!(result.is_err(), "the closure should have panicked");
        assert_eq!(
            registry.in_use_for(key),
            0,
            "a panic inside the guarded scope must release the slot"
        );
        assert_eq!(registry.tracked_keys(), 0);
    }

    #[tokio::test]
    async fn panic_in_spawned_task_releases_slot() {
        let registry = concurrency::ConcurrencySlots::new();
        let key = (Uuid::new_v4(), Uuid::new_v4());
        let slot = registry
            .try_acquire(key, 3)
            .expect("slot should be admitted");

        let handle = tokio::spawn(async move {
            let _guard = ConcurrentSlotGuard::new(slot);
            panic!("boom");
        });
        let join_error = handle.await.expect_err("the task should have panicked");
        assert!(join_error.is_panic());

        assert_eq!(
            registry.in_use_for(key),
            0,
            "a panicking task must release its slot"
        );
        assert_eq!(registry.tracked_keys(), 0);
    }

    #[tokio::test]
    async fn cancelled_task_releases_slot() {
        let registry = concurrency::ConcurrencySlots::new();
        let key = (Uuid::new_v4(), Uuid::new_v4());
        let slot = registry
            .try_acquire(key, 3)
            .expect("slot should be admitted");

        let handle = tokio::spawn(async move {
            let _guard = ConcurrentSlotGuard::new(slot);
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;
        assert_eq!(registry.in_use_for(key), 1);

        handle.abort();
        let join_error = handle.await.expect_err("the task was aborted");
        assert!(join_error.is_cancelled());

        assert_eq!(
            registry.in_use_for(key),
            0,
            "a cancelled request must release its slot"
        );
        assert_eq!(registry.tracked_keys(), 0);
    }

    #[test]
    fn test_map_provider_error_logs_exclude_upstream_content() {
        use crate::test_utils::CapturedLogs;
        use inference_providers::CompletionError as ProviderError;

        let message = "PROVIDER_BODY_SENTINEL";
        let http_error = |status_code, is_external| ProviderError::HttpError {
            status_code,
            message: message.to_owned(),
            is_external,
        };
        for (error, diagnostic) in [
            (http_error(401, false), "Auth error"),
            (http_error(404, true), "External provider not found"),
            (http_error(408, false), "Provider timeout"),
            (http_error(418, true), "External provider error"),
            (
                ProviderError::NoPubKeyProvider(message.to_owned()),
                "E2EE pubkey routing failed",
            ),
            (
                ProviderError::CompletionError(message.to_owned()),
                "Provider error",
            ),
            (
                ProviderError::InvalidResponse(message.to_owned()),
                "Invalid response",
            ),
            (ProviderError::Unknown(message.to_owned()), "Unknown error"),
        ] {
            let logs = CapturedLogs::default();
            tracing::subscriber::with_default(logs.subscriber(), || {
                CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil())
            });

            let captured = logs.contents();
            assert!(captured.contains(diagnostic), "{captured}");
            assert!(captured.contains("test-model"), "{captured}");
            assert!(!captured.contains(message), "{captured}");
        }
    }

    // ============================================
    // vLLM error mapping tests (is_external: false)
    // ============================================

    #[test]
    fn ephemeral_replica_unavailable_survives_service_error_mapping() {
        for status_code in [429, 503] {
            let error = inference_providers::CompletionError::HttpError {
                status_code,
                message:
                    inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE
                        .into(),
                is_external: false,
            };
            let mapped = CompletionServiceImpl::map_provider_error(
                "test-model",
                &error,
                "test",
                Uuid::nil(),
            );
            assert!(
                matches!(mapped, ports::CompletionError::ProviderError {status_code: actual, message}
                if actual == status_code && message == "ephemeral_replica_unavailable")
            );
        }
    }

    #[test]
    fn test_map_provider_error_400_preserves_message() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 400,
            message: "max_tokens must be positive".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidParams(msg) => {
                assert!(
                    msg.contains("max_tokens must be positive"),
                    "Message should be preserved, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidParams, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_404_becomes_invalid_model() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 404,
            message: "Model 'deepseek-ai/DeepSeek-V3.1' not found".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidModel(msg) => {
                assert!(
                    msg.contains("DeepSeek-V3.1"),
                    "Message should be preserved, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidModel, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_429_becomes_rate_limited() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 429,
            message: "Too many requests".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        assert!(
            matches!(result, ports::CompletionError::RateLimitExceeded(_)),
            "Expected RateLimitExceeded, got {:?}",
            result
        );
    }

    #[test]
    fn test_map_provider_error_401_masks_auth_details() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 401,
            message: "Invalid API key for vLLM server at 10.0.0.1".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 500, "Auth errors should map to 500");
                assert!(
                    !message.contains("API key"),
                    "Should not expose auth details"
                );
                assert!(
                    !message.contains("10.0.0.1"),
                    "Should not expose internal IPs"
                );
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_503_becomes_service_overloaded() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 503,
            message: "Service temporarily overloaded".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ServiceOverloaded(msg) => {
                assert!(
                    msg.contains("overloaded"),
                    "Should indicate overloaded status, got: {}",
                    msg
                );
            }
            other => panic!("Expected ServiceOverloaded, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_500_becomes_502() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 500,
            message: "Internal server error from provider".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 502, "Provider 500 should map to 502");
                assert!(
                    !message.contains("Internal server error from provider"),
                    "Should not expose provider error details, got: {}",
                    message
                );
                assert!(
                    message.contains("unavailable"),
                    "Should use generic message, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_model_not_found_string() {
        let error = inference_providers::CompletionError::CompletionError(
            "Model 'test-model' not found in any configured provider".to_string(),
        );
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidModel(msg) => {
                assert!(
                    msg.contains("not found"),
                    "Message should be preserved, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidModel, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_connection_error_becomes_502() {
        let error = inference_providers::CompletionError::CompletionError(
            "error sending request for url: connection refused".to_string(),
        );
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 502, "Connection errors should map to 502");
                assert!(
                    !message.contains("connection refused"),
                    "Should not expose provider error details, got: {}",
                    message
                );
                assert!(
                    message.contains("unavailable"),
                    "Should use generic message, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    // ============================================
    // External provider error mapping tests (is_external: true)
    // ============================================

    #[test]
    fn test_map_provider_error_external_400_becomes_invalid_params() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 131072 tokens".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidParams(msg) => {
                assert!(
                    msg.contains("context length"),
                    "Should preserve client-facing error message, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidParams, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_external_404_becomes_502() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 404,
            message: "Model not found on external provider".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(
                    status_code, 502,
                    "External 404 should map to 502, not InvalidModel"
                );
                assert!(
                    !message.contains("external provider"),
                    "Should not expose provider details, got: {}",
                    message
                );
                assert!(
                    message.contains("unavailable"),
                    "Should use generic message, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    #[test]
    fn local_admission_status_and_message_survive_chat_mapping() {
        for status_code in [400, 402, 403, 429, 503] {
            let error = inference_providers::CompletionError::Admission {
                status_code,
                message: "local admission".into(),
            };
            let mapped =
                CompletionServiceImpl::map_provider_error("model", &error, "chat", Uuid::nil());
            assert!(
                matches!(mapped, ports::CompletionError::Admission {status_code: actual, message} if actual == status_code && message == "local admission")
            );
        }
    }

    #[test]
    fn test_map_provider_error_external_429_still_rate_limited() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 429,
            message: "Rate limit exceeded".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        assert!(
            matches!(result, ports::CompletionError::RateLimitExceeded(_)),
            "External 429 should still be RateLimitExceeded, got {:?}",
            result
        );
    }

    #[test]
    fn test_map_provider_error_external_500_becomes_502() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 500,
            message: "External provider internal error".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError { status_code, .. } => {
                assert_eq!(status_code, 502, "External 500 should map to 502");
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_client_media_becomes_invalid_params() {
        // The pool classifies media fetch/decode failures on the RAW upstream
        // body and carries the verdict as ClientMediaError, so the status
        // mapping is a simple variant match — independent of the (sanitized)
        // message content. Must be a non-retryable 400 with a GENERIC message
        // that never echoes the carried body (URL / internal paths). Using a
        // URL-bearing body here proves the status no longer depends on markers
        // that URL-redaction would strip.
        let error = inference_providers::CompletionError::ClientMediaError(
            "HTTP error 500: 404, message='Not Found', url='https://x/y.jpg': \
             cannot identify image file <_io.BytesIO>"
                .to_string(),
        );
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidParams(out) => {
                assert!(
                    !out.contains("BytesIO") && !out.contains("http") && !out.contains("y.jpg"),
                    "must not echo carried provider body, got: {}",
                    out
                );
            }
            other => panic!(
                "ClientMediaError should map to InvalidParams, got {:?}",
                other
            ),
        }
    }

    #[test]
    fn test_map_provider_error_408_becomes_504() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 408,
            message: "Request timeout".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 504, "408 should map to 504 gateway timeout");
                assert!(
                    message.contains("timed out"),
                    "Should indicate timeout, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_413_becomes_invalid_params() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 413,
            message: "Request body too large".to_string(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidParams(msg) => {
                assert!(
                    msg.contains("too large"),
                    "Should preserve message, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidParams, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_422_becomes_invalid_params() {
        let error = inference_providers::CompletionError::HttpError {
            status_code: 422,
            message: "Invalid parameter: temperature must be between 0 and 2".to_string(),
            is_external: true,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::InvalidParams(msg) => {
                assert!(
                    msg.contains("temperature"),
                    "Should preserve message, got: {}",
                    msg
                );
            }
            other => panic!("Expected InvalidParams, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_no_pubkey_provider_returns_421() {
        let error = inference_providers::CompletionError::NoPubKeyProvider(
            "No provider found for model test-model with public key '59e5d3f7...'".to_string(),
        );
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 421, "Should return 421 for stale pubkey");
                assert!(
                    message.contains("encryption key"),
                    "Should mention encryption key, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError with 421, got {:?}", other),
        }
    }

    #[test]
    fn test_map_provider_error_timeout_becomes_504() {
        let error = inference_providers::CompletionError::Timeout {
            operation: "chat_completion".to_string(),
            timeout_seconds: 600,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        match result {
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(
                    status_code, 504,
                    "Per-call timeout should surface as Gateway Timeout"
                );
                assert!(
                    message.to_lowercase().contains("timed out"),
                    "User-facing message should mention timeout, got: {}",
                    message
                );
            }
            other => panic!("Expected ProviderError with 504, got {:?}", other),
        }
    }

    fn chat_params_for_compat_tests(model: &str) -> inference_providers::ChatCompletionParams {
        inference_providers::ChatCompletionParams {
            placement: Default::default(),
            request_priority: 0,
            model: model.to_string(),
            messages: vec![inference_providers::ChatMessage {
                reasoning_content: None,
                role: inference_providers::MessageRole::User,
                content: Some(serde_json::json!("hi")),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            n: None,
            stream: Some(false),
            stop: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: None,
            seed: None,
            tools: None,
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

    fn profiled_gpt56_model() -> crate::models::ModelWithPricing {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../config/openai_text_pricing.v1.json"
        ))
        .unwrap();
        let profile = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["modelId"] == "openai/gpt-5.6-sol")
            .unwrap()["textPricing"]
            .clone();
        crate::models::ModelWithPricing {
            upcoming_pricing: None,
            id: Uuid::new_v4(),
            model_name: "openai/gpt-5.6-sol".to_string(),
            model_display_name: "GPT-5.6 Sol".to_string(),
            model_description: String::new(),
            model_icon: None,
            input_cost_per_token: 5_000,
            output_cost_per_token: 30_000,
            cost_per_image: 0,
            cache_read_cost_per_token: Some(500),
            text_pricing: Some(crate::usage::TextPricingProfile::from_json(profile).unwrap()),
            context_length: 1_050_000,
            verifiable: false,
            aliases: vec!["openai/gpt-5.6".to_string()],
            owned_by: "openai".to_string(),
            provider_type: "external".to_string(),
            provider_config: None,
            attestation_supported: false,
            input_modalities: Some(vec!["text".to_string(), "image".to_string()]),
            output_modalities: Some(vec!["text".to_string()]),
            inference_url: None,
            hugging_face_id: None,
            quantization: None,
            max_output_length: Some(128_000),
            supported_sampling_parameters: vec![],
            supported_features: vec![],
            datacenters: None,
            is_ready: None,
            deprecation_date: None,
            successor_model_name: None,
            openrouter_slug: None,
            is_listed: true,
            created_at: jiff::Timestamp::now(),
        }
    }

    #[test]
    fn only_complete_unambiguous_tool_results_follow_call_order() {
        use serde_json::json;
        let assistant = |ids: &[&str]| {
            json!({"role":"assistant","tool_calls":ids.iter().map(|id|
            json!({"id":id,"type":"function","function":{"name":"read","arguments":"{}"}})
        ).collect::<Vec<_>>()})
        };
        let result = |id| json!({"role":"tool","tool_call_id":id,"content":id});
        let user = json!({"role":"user","content":"continue"});
        let history = json!([
            assistant(&["a", "b"]),
            result("b"),
            result("a"),
            assistant(&["a", "b"]),
            result("b"),
            result("b"),
            assistant(&["a", "b"]),
            result("b"),
            result("unknown"),
            assistant(&["a", "a"]),
            result("a"),
            result("b"),
            assistant(&["", "b"]),
            result("b"),
            result(""),
            assistant(&["a", "b"]),
            result("b"),
            user,
            result("a"),
            assistant(&["b", "a"]),
            result("a"),
            result("b")
        ]);
        let mut messages: Vec<ChatMessage> = serde_json::from_value(history.clone()).unwrap();
        let completion_messages: Vec<ports::CompletionMessage> = messages
            .iter()
            .map(|msg| ports::CompletionMessage {
                role: match msg.role {
                    inference_providers::MessageRole::System => "system",
                    inference_providers::MessageRole::User => "user",
                    inference_providers::MessageRole::Assistant => "assistant",
                    inference_providers::MessageRole::Tool => "tool",
                }
                .to_string(),
                content: msg.content.clone().unwrap_or(serde_json::Value::Null),
                tool_call_id: msg.tool_call_id.clone(),
                tool_calls: msg.tool_calls.as_ref().map(|calls| {
                    calls
                        .iter()
                        .map(|tc| ports::CompletionToolCall {
                            id: tc.id.clone().unwrap_or_default(),
                            name: tc.function.name.clone().unwrap_or_default(),
                            arguments: tc.function.arguments.clone().unwrap_or_default(),
                            thought_signature: tc.thought_signature.clone(),
                        })
                        .collect()
                }),
                reasoning_content: msg.reasoning_content.clone(),
            })
            .collect();
        assert!(CompletionServiceImpl::will_reorder_tool_results(
            &completion_messages
        ));
        assert!(tool_results::match_call_order(&mut messages));
        let mut expected = history.as_array().unwrap().clone();
        expected.swap(1, 2);
        let last = expected.len() - 1;
        expected.swap(last - 1, last);
        assert_eq!(serde_json::to_value(&messages).unwrap(), json!(expected));
        assert!(!tool_results::match_call_order(&mut messages));
        let ordered_completion_messages: Vec<ports::CompletionMessage> = messages
            .iter()
            .map(|msg| ports::CompletionMessage {
                role: match msg.role {
                    inference_providers::MessageRole::System => "system",
                    inference_providers::MessageRole::User => "user",
                    inference_providers::MessageRole::Assistant => "assistant",
                    inference_providers::MessageRole::Tool => "tool",
                }
                .to_string(),
                content: msg.content.clone().unwrap_or(serde_json::Value::Null),
                tool_call_id: msg.tool_call_id.clone(),
                tool_calls: msg.tool_calls.as_ref().map(|calls| {
                    calls
                        .iter()
                        .map(|tc| ports::CompletionToolCall {
                            id: tc.id.clone().unwrap_or_default(),
                            name: tc.function.name.clone().unwrap_or_default(),
                            arguments: tc.function.arguments.clone().unwrap_or_default(),
                            thought_signature: tc.thought_signature.clone(),
                        })
                        .collect()
                }),
                reasoning_content: msg.reasoning_content.clone(),
            })
            .collect();
        assert!(!CompletionServiceImpl::will_reorder_tool_results(
            &ordered_completion_messages
        ));
    }

    #[test]
    fn profiled_model_normalizes_omitted_and_auto_tier_to_explicit_default() {
        let model = profiled_gpt56_model();
        for input in [None, Some(inference_providers::ChatServiceTier::Auto)] {
            let mut params = chat_params_for_compat_tests("openai/gpt-5.6");
            params.service_tier = input;
            let tier = CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params)
                .unwrap();
            assert_eq!(tier, Some(TextServiceTier::Default));
            assert_eq!(
                params.service_tier,
                Some(inference_providers::ChatServiceTier::Default)
            );
        }
    }

    #[test]
    fn profiled_model_rejects_unadvertised_tier() {
        let mut model = profiled_gpt56_model();
        model.text_pricing.as_mut().unwrap().tiers.flex = None;
        let mut params = chat_params_for_compat_tests("openai/gpt-5.6");
        params.service_tier = Some(inference_providers::ChatServiceTier::Flex);
        assert!(matches!(
            CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params),
            Err(ports::CompletionError::InvalidParams(_))
        ));
    }

    #[test]
    fn unprofiled_model_strips_internal_default_tier() {
        let mut model = profiled_gpt56_model();
        model.text_pricing = None;
        let mut params = chat_params_for_compat_tests("legacy/self-hosted-model");
        params.service_tier = Some(inference_providers::ChatServiceTier::Default);

        let tier =
            CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params).unwrap();
        assert_eq!(tier, None);
        assert_eq!(params.service_tier, None);
    }

    fn thinking_kwargs(params: &inference_providers::ChatCompletionParams) -> &serde_json::Value {
        params
            .extra
            .get("chat_template_kwargs")
            .expect("chat_template_kwargs should be present")
    }

    #[test]
    fn deepseek_compat_disables_thinking_for_json_object() {
        let mut params = chat_params_for_compat_tests(DEEPSEEK_V4_FLASH_MODEL);
        params.extra.insert(
            "response_format".to_string(),
            serde_json::json!({"type": "json_object"}),
        );
        params.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking": true, "enable_thinking": true}),
        );

        CompletionServiceImpl::apply_deepseek_v4_flash_thinking_compat(
            DEEPSEEK_V4_FLASH_MODEL,
            &mut params,
        );

        let kwargs = thinking_kwargs(&params);
        assert_eq!(kwargs["thinking"], serde_json::json!(false));
        assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
    }

    #[test]
    fn deepseek_compat_disables_thinking_for_forced_tool_choice() {
        let mut params = chat_params_for_compat_tests(DEEPSEEK_V4_FLASH_MODEL);
        params.tool_choice = Some(inference_providers::ToolChoice::Function {
            type_: "function".to_string(),
            function: inference_providers::FunctionChoice {
                name: "calculate".to_string(),
            },
        });
        params.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking": true, "enable_thinking": true}),
        );

        CompletionServiceImpl::apply_deepseek_v4_flash_thinking_compat(
            DEEPSEEK_V4_FLASH_MODEL,
            &mut params,
        );

        let kwargs = thinking_kwargs(&params);
        assert_eq!(kwargs["thinking"], serde_json::json!(false));
        assert_eq!(kwargs["enable_thinking"], serde_json::json!(false));
    }

    #[test]
    fn deepseek_compat_leaves_plain_reasoning_request_unchanged() {
        let mut params = chat_params_for_compat_tests(DEEPSEEK_V4_FLASH_MODEL);
        params
            .extra
            .insert("reasoning_effort".to_string(), serde_json::json!("high"));
        params.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking": true, "enable_thinking": true}),
        );

        CompletionServiceImpl::apply_deepseek_v4_flash_thinking_compat(
            DEEPSEEK_V4_FLASH_MODEL,
            &mut params,
        );

        let kwargs = thinking_kwargs(&params);
        assert_eq!(kwargs["thinking"], serde_json::json!(true));
        assert_eq!(kwargs["enable_thinking"], serde_json::json!(true));
    }

    #[test]
    fn deepseek_compat_is_model_gated() {
        let mut params = chat_params_for_compat_tests("Qwen/Qwen3.6-35B-A3B-FP8");
        params.extra.insert(
            "response_format".to_string(),
            serde_json::json!({"type": "json_object"}),
        );
        params.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking": true, "enable_thinking": true}),
        );

        CompletionServiceImpl::apply_deepseek_v4_flash_thinking_compat(
            "Qwen/Qwen3.6-35B-A3B-FP8",
            &mut params,
        );

        let kwargs = thinking_kwargs(&params);
        assert_eq!(kwargs["thinking"], serde_json::json!(true));
        assert_eq!(kwargs["enable_thinking"], serde_json::json!(true));
    }

    // ── extract_tools_from_extra ───────────────────────────────────

    #[test]
    fn extract_tools_consumes_function_shaped_tools() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "add",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]),
        );
        extra.insert("tool_choice".to_string(), serde_json::json!("auto"));

        let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(tools.is_some(), "function tool should parse");
        assert_eq!(tools.unwrap().len(), 1);
        assert!(tool_choice.is_some(), "tool_choice 'auto' should parse");
        // Successfully-parsed keys are consumed from extra so they aren't
        // also serialized via the flatten — would otherwise produce
        // duplicate keys in the upstream JSON.
        assert!(!extra.contains_key("tools"));
        assert!(!extra.contains_key("tool_choice"));
    }

    #[test]
    fn extract_tools_passes_through_unknown_tool_types() {
        // NEAR's `web_context_search` is a namespaced tool type handled
        // natively by the inference-proxy inside the CVM. It has no
        // `function` field, so it doesn't fit our typed `ToolDefinition`.
        // The helper must NOT silently drop it — leaving it in `extra`
        // lets it flow through to the upstream request body verbatim
        // via the flattened serialization.
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{"type": "web_context_search"}]),
        );

        let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(
            tools.is_none(),
            "non-function-shaped tools shouldn't bind the typed field"
        );
        assert!(tool_choice.is_none());
        // The raw value MUST still be in extra so it survives serialization
        // through to the upstream request body.
        let preserved = extra.get("tools").expect("tools must remain in extra");
        assert_eq!(
            preserved,
            &serde_json::json!([{"type": "web_context_search"}])
        );
    }

    #[test]
    fn extract_tools_passes_through_mixed_unknown_in_array() {
        // If one of the tools in the array can't be parsed as a function
        // tool, we conservatively leave the whole array in `extra` rather
        // than silently dropping some entries — cloud-api isn't the right
        // layer to decide which tools the upstream can handle.
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([
                {
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "description": "add",
                        "parameters": {"type": "object", "properties": {}}
                    }
                },
                {"type": "web_context_search"}
            ]),
        );

        let (tools, _) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(tools.is_none());
        assert!(extra.contains_key("tools"));
    }

    #[test]
    fn extract_tools_strips_function_tools_when_choice_none() {
        // nearai/cloud-api #619: tool_choice="none" must remove the tools so a
        // backend that ignores tool_choice (vLLM) cannot emit a tool call.
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather.",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]),
        );
        extra.insert("tool_choice".to_string(), serde_json::json!("none"));

        let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(
            tools.is_none(),
            "tools must be stripped when choice is none"
        );
        assert!(
            matches!(tool_choice, Some(inference_providers::ToolChoice::String(ref s)) if s == "none"),
            "tool_choice=none should still be returned"
        );
        assert!(!extra.contains_key("tools"));
    }

    #[test]
    fn extract_tools_strips_unparsed_extra_tools_when_choice_none() {
        // Even tools that didn't parse into the typed field (and would normally
        // flow through via `extra`) must be removed when choice is "none".
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{"type": "web_context_search"}]),
        );
        extra.insert("tool_choice".to_string(), serde_json::json!("none"));

        let (tools, _) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(tools.is_none());
        assert!(
            !extra.contains_key("tools"),
            "tool_choice=none must also strip unparsed `tools` from extra"
        );
    }

    #[test]
    fn extract_tools_passes_through_unknown_tool_choice() {
        // Symmetric to tools: a non-standard tool_choice string survives
        // for upstream interpretation.
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "tool_choice".to_string(),
            serde_json::json!({"weird": "shape"}),
        );

        let (_, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

        assert!(tool_choice.is_none());
        assert!(extra.contains_key("tool_choice"));
    }

    #[test]
    fn extract_stream_options_consumes_typed_options() {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            "stream_options".to_string(),
            serde_json::json!({
                "include_usage": true,
                "continuous_usage_stats": false,
                "future_vendor_option": "preserved"
            }),
        );

        let stream_options = CompletionServiceImpl::extract_stream_options_from_extra(&mut extra)
            .expect("stream_options should parse");

        assert_eq!(stream_options.include_usage, Some(true));
        assert_eq!(stream_options.continuous_usage_stats, Some(false));
        assert_eq!(
            stream_options.extra.get("future_vendor_option"),
            Some(&serde_json::json!("preserved"))
        );
        assert!(
            !extra.contains_key("stream_options"),
            "typed stream_options should not also serialize through extra"
        );
    }

    #[test]
    fn extract_stream_options_drops_values_that_do_not_parse() {
        for value in [
            serde_json::Value::Null,
            serde_json::json!("not-an-object"),
            serde_json::json!([]),
            serde_json::json!(true),
            serde_json::json!(0),
        ] {
            let mut extra = std::collections::HashMap::new();
            extra.insert("stream_options".to_string(), value);

            let stream_options =
                CompletionServiceImpl::extract_stream_options_from_extra(&mut extra);

            assert!(stream_options.is_none());
            assert!(!extra.contains_key("stream_options"));
        }
    }

    // ── reject_n_gt_1_if_unsupported ──────────────────────────────────────

    #[test]
    fn reject_n_gt_1_external_provider_n_is_2() {
        // External providers (attestation_supported = false) must reject n > 1.
        let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
            false,
            Some(2),
            "anthropic/claude-haiku-4-5",
        );
        assert!(result.is_err(), "n=2 on external provider must be rejected");
        match result.unwrap_err() {
            ports::CompletionError::InvalidParams(msg) => {
                assert!(
                    msg.contains("n>1"),
                    "Error message must mention n>1, got: {msg}"
                );
                assert!(
                    msg.contains("anthropic/claude-haiku-4-5"),
                    "Error message must include model name, got: {msg}"
                );
            }
            other => panic!("Expected InvalidParams, got {:?}", other),
        }
    }

    #[test]
    fn reject_n_gt_1_external_provider_n_is_1_allowed() {
        // n=1 is fine even for external providers.
        let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
            false,
            Some(1),
            "anthropic/claude-haiku-4-5",
        );
        assert!(result.is_ok(), "n=1 on external provider must be allowed");
    }

    #[test]
    fn reject_n_gt_1_external_provider_n_none_allowed() {
        // n not set is fine even for external providers.
        let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
            false,
            None,
            "anthropic/claude-haiku-4-5",
        );
        assert!(
            result.is_ok(),
            "n=None on external provider must be allowed"
        );
    }

    #[test]
    fn reject_n_gt_1_self_hosted_n_is_large_allowed() {
        // Self-hosted models (attestation_supported = true) support n > 1.
        let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
            true,
            Some(5),
            "openai/gpt-oss-120b",
        );
        assert!(
            result.is_ok(),
            "n=5 on self-hosted model must be allowed, self-hosted supports n>1"
        );
    }

    fn minimal_chat_params() -> inference_providers::ChatCompletionParams {
        serde_json::from_value(serde_json::json!({
            "model": "z-ai/glm-5.3-flash",
            "messages": [
                {"role": "system", "content": "you are helpful"},
                {"role": "user", "content": "hello"},
            ],
        }))
        .unwrap()
    }

    const APPLY_AFFINITY_SECRET: [u8; 32] = [9u8; 32];

    const LEGACY_KEYS: [&str; 2] =
        inference_providers::attested::nearai::placement_headers::LEGACY_DENIED_EXTRA_KEYS;

    fn insert_legacy_keys(params: &mut inference_providers::ChatCompletionParams) {
        for key in LEGACY_KEYS {
            params.extra.insert(
                key.to_string(),
                serde_json::json!("ffffffffffffffffffffffffffffffff"),
            );
        }
    }

    fn assert_no_legacy_keys(params: &inference_providers::ChatCompletionParams) {
        for key in LEGACY_KEYS {
            assert!(!params.extra.contains_key(key), "{key} must be stripped");
        }
    }

    #[test]
    fn client_legacy_affinity_extra_is_stripped() {
        for secret in [None, Some(APPLY_AFFINITY_SECRET)] {
            let mut params = minimal_chat_params();
            insert_legacy_keys(&mut params);

            CompletionServiceImpl::apply_chat_affinity(
                &mut params,
                Uuid::new_v4(),
                None,
                secret,
                None,
            );

            assert_no_legacy_keys(&params);
        }
    }

    #[test]
    fn affinity_travels_typed_not_in_extra() {
        let mut params = minimal_chat_params();
        insert_legacy_keys(&mut params);

        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            Uuid::new_v4(),
            None,
            Some(APPLY_AFFINITY_SECRET),
            None,
        );

        assert!(
            params.placement.affinity.is_some(),
            "a key must be derived from the message prefix"
        );
        assert_eq!(
            params.placement.affinity_source,
            placement::decision::AffinitySource::Prefix
        );
        assert_no_legacy_keys(&params);
        let body = serde_json::to_value(&params).unwrap();
        let body_text = body.to_string();
        assert!(body.get("placement").is_none());
        assert!(!body_text.contains("x_placement_affinity"));
    }

    #[test]
    fn apply_placement_affinity_none_secret_leaves_params_otherwise_unchanged() {
        let mut params = minimal_chat_params();
        params
            .extra
            .insert("some_other_field".to_string(), serde_json::json!("kept"));

        CompletionServiceImpl::apply_chat_affinity(&mut params, Uuid::new_v4(), None, None, None);

        assert_eq!(
            params.extra.get("some_other_field"),
            Some(&serde_json::json!("kept"))
        );
        assert!(params.placement.affinity.is_none());
        assert_eq!(
            params.placement.affinity_source,
            placement::decision::AffinitySource::None
        );
    }

    #[test]
    fn affinity_derived_for_any_model() {
        // There is no model allow-list: any model gets its key (placement
        // uses it wherever that model's hosts publish frames), and a
        // client-forged key is stripped as always.
        let mut params: inference_providers::ChatCompletionParams =
            serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "system", "content": "you are helpful"},
                    {"role": "user", "content": "hello"},
                ],
            }))
            .unwrap();
        insert_legacy_keys(&mut params);

        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            Uuid::new_v4(),
            None,
            Some(APPLY_AFFINITY_SECRET),
            None,
        );

        assert!(
            params.placement.affinity.is_some(),
            "any model gets a derived key"
        );
        assert_eq!(
            params.placement.affinity_source,
            placement::decision::AffinitySource::Prefix
        );
        assert_no_legacy_keys(&params);
    }

    #[test]
    fn apply_placement_affinity_e2ee_suppresses_prefix_affinity() {
        let mut params = minimal_chat_params();
        params.extra.insert(
            crate::common::encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::json!("some-model-pub-key"),
        );

        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            Uuid::new_v4(),
            None,
            Some(APPLY_AFFINITY_SECRET),
            None,
        );

        assert!(
            params.placement.affinity.is_none(),
            "no session/cache hint and E2EE active must yield no affinity at all"
        );
    }

    #[test]
    fn apply_placement_affinity_client_pub_key_alone_gives_no_prefix_affinity() {
        // client_pub_key is one of the four encryption headers e2ee_requested
        // (routes/completions/mod.rs) checks, distinct from model_pub_key. It must
        // independently suppress the prefix source here too.
        let mut params = minimal_chat_params();
        params.extra.insert(
            crate::common::encryption_headers::CLIENT_PUB_KEY.to_string(),
            serde_json::json!("some-client-pub-key"),
        );

        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            Uuid::new_v4(),
            None,
            Some(APPLY_AFFINITY_SECRET),
            None,
        );

        assert!(
            params.placement.affinity.is_none(),
            "client_pub_key alone must be treated as E2EE, suppressing the prefix source"
        );
    }

    #[test]
    fn encrypted_chat_derives_legacy_session_affinity_without_placement() {
        use crate::common::encryption_headers::{
            CLIENT_PUB_KEY, ENCRYPTION_VERSION, MODEL_PUB_KEY,
        };

        let organization_id = Uuid::from_u128(1);
        let legacy_secret = affinity::legacy_session_secret_from(b"test-key-material");
        let mut expected_route_key = None;
        for version in [None, Some("1"), Some("2"), Some("3"), Some("4")] {
            let mut params = minimal_chat_params();
            if let Some(version) = version {
                params
                    .extra
                    .insert(ENCRYPTION_VERSION.into(), version.into());
            } else {
                params
                    .extra
                    .insert(CLIENT_PUB_KEY.into(), "test-client-key".into());
            }

            CompletionServiceImpl::apply_chat_affinity(
                &mut params,
                organization_id,
                Some("test-session"),
                None,
                Some(legacy_secret),
            );

            assert!(params.placement.affinity.is_none());
            let route_key = params
                .placement
                .legacy_session_affinity
                .unwrap()
                .legacy_route_key();
            assert_eq!(route_key, *expected_route_key.get_or_insert(route_key));
        }

        let mut plaintext = minimal_chat_params();
        plaintext
            .extra
            .insert(MODEL_PUB_KEY.into(), "test-model-key".into());
        let mut encrypted_without_hint = minimal_chat_params();
        encrypted_without_hint
            .extra
            .insert(ENCRYPTION_VERSION.into(), "4".into());

        for (mut params, hint) in [
            (plaintext, Some("test-session")),
            (encrypted_without_hint, None),
        ] {
            CompletionServiceImpl::apply_chat_affinity(
                &mut params,
                organization_id,
                hint,
                None,
                Some(legacy_secret),
            );

            assert!(params.placement.legacy_session_affinity.is_none());
        }
    }

    #[test]
    fn extra_is_e2ee_checks_all_five_markers() {
        for key in [
            crate::common::encryption_headers::MODEL_PUB_KEY,
            crate::common::encryption_headers::SIGNING_ALGO,
            crate::common::encryption_headers::CLIENT_PUB_KEY,
            crate::common::encryption_headers::ENCRYPTION_VERSION,
            crate::common::encryption_headers::ENCRYPT_ALL_FIELDS,
        ] {
            let mut extra = std::collections::HashMap::new();
            extra.insert(key.to_string(), serde_json::json!("value"));
            assert!(
                CompletionServiceImpl::extra_is_e2ee(&extra),
                "{key} alone must be detected as E2EE"
            );
        }

        let empty = std::collections::HashMap::new();
        assert!(!CompletionServiceImpl::extra_is_e2ee(&empty));
    }

    /// End-to-end regression test through the real public entry point
    /// (`create_chat_completion_stream`, model resolution + mock provider
    /// round trip included) rather than the registry directly: the cap must
    /// still hold for streams kept open long past the old moka-cache 600s/900s
    /// windows, and releasing exactly one must admit exactly one more.
    ///
    /// What keeps the three admitted streams "open": `MockProvider::chat_completion_stream`
    /// builds its SSE events eagerly into a `futures::stream::iter`, which is a
    /// `Stream` like any other — it only produces `Poll::Ready(None)` (ends) once
    /// polled to exhaustion. `chat_completion_stream_with_attribution` peeks
    /// (`Peekable::peek`, not `.next()`) the very first event to check for a
    /// leading control/error marker, which does not remove it from the stream.
    /// This test never polls the returned streams at all, so they never make
    /// progress and never end — exactly like a real client's SSE connection
    /// that is simply never read to completion. The `ConcurrencySlot` each one
    /// owns (via the wrapping `InterceptStream`) therefore stays held for as
    /// long as the `StreamingResult` value itself is kept alive, and is only
    /// released by `Drop` when the test explicitly drops it.
    #[tokio::test(start_paused = true)]
    async fn streaming_cap_holds_past_600s_through_create_chat_completion_stream() {
        let model_name = "z-ai/glm-5.1";
        let limit = 3;
        let (service, _usage) =
            super::provider_attribution_tests::completion_service_with_concurrent_limit(
                model_name, false, false, limit,
            )
            .await;

        // Every request below must share one (organization, model) key, unlike
        // `provider_attribution_tests::completion_request`, which mints a fresh
        // random organization_id per call.
        let organization_id = Uuid::new_v4();
        let model_id = service
            .models_repository
            .resolve_and_get_model(model_name)
            .await
            .expect("model lookup should succeed")
            .expect("model should exist")
            .id;
        let key = (organization_id, model_id);

        let new_request = || {
            let mut request = super::provider_attribution_tests::completion_request(model_name);
            request.organization_id = organization_id;
            request
        };

        // Fill the cap with `limit` never-polled streams.
        let mut streams = Vec::new();
        for _ in 0..limit {
            streams.push(
                service
                    .create_chat_completion_stream(new_request())
                    .await
                    .expect("requests under the limit should be admitted"),
            );
        }
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        // Past the old 600s moka TTL: a 4th request must still be rejected.
        tokio::time::advance(Duration::from_secs(700)).await;
        let rejected = service
            .create_chat_completion_stream(new_request())
            .await
            .map(|_| ());
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "the cap must hold for streams kept open past the old 600s TTL, got {rejected:?}"
        );
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        // Past 900s total: still rejected, still no leaked or reset counter.
        tokio::time::advance(Duration::from_secs(300)).await;
        let rejected = service
            .create_chat_completion_stream(new_request())
            .await
            .map(|_| ());
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "the cap must hold past 900s total, got {rejected:?}"
        );
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        // Dropping one long-lived stream frees exactly one slot.
        drop(streams.pop().expect("`limit` streams were pushed above"));
        assert_eq!(
            service.concurrent_slots.in_use_for(key),
            (limit - 1) as usize
        );

        let admitted = service
            .create_chat_completion_stream(new_request())
            .await
            .expect("one released slot should admit exactly one request");
        assert_eq!(service.concurrent_slots.in_use_for(key), limit as usize);

        let rejected = service
            .create_chat_completion_stream(new_request())
            .await
            .map(|_| ());
        assert!(
            matches!(rejected, Err(ports::CompletionError::RateLimitExceeded(_))),
            "no second request may slip through the freed slot, got {rejected:?}"
        );

        // Drop everything: the registry must fully drain and reclaim the key.
        streams.push(admitted);
        drop(streams);
        assert_eq!(
            service.concurrent_slots.in_use(),
            0,
            "every slot must be released once all streams are dropped"
        );
        assert_eq!(service.concurrent_slots.tracked_keys(), 0);
    }

    struct SpyAttestationService {
        stored_stream_ids: std::sync::Mutex<Vec<String>>,
        released_pin_ids: std::sync::Mutex<Vec<String>>,
    }

    impl SpyAttestationService {
        fn new() -> Self {
            Self {
                stored_stream_ids: std::sync::Mutex::new(Vec::new()),
                released_pin_ids: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait::async_trait]
    impl crate::attestation::ports::AttestationServiceTrait for SpyAttestationService {
        async fn get_chat_signature(
            &self,
            _chat_id: &str,
            _signing_algo: Option<String>,
        ) -> Result<crate::attestation::SignatureLookupResult, crate::attestation::AttestationError>
        {
            Err(crate::attestation::AttestationError::InternalError(
                "unused".to_string(),
            ))
        }

        async fn store_chat_signature_from_provider(
            &self,
            _owner: crate::attestation::SignatureOwner,
            chat_id: &str,
        ) -> Result<(), crate::attestation::AttestationError> {
            self.stored_stream_ids
                .lock()
                .unwrap()
                .push(chat_id.to_string());
            Ok(())
        }

        async fn release_chat_signature_pin(&self, chat_id: &str) {
            self.released_pin_ids
                .lock()
                .unwrap()
                .push(chat_id.to_string());
        }

        async fn store_chat_signature(
            &self,
            _owner: crate::attestation::SignatureOwner,
            _chat_id: &str,
            _request_hash: String,
            _response_hash: String,
        ) -> Result<(), crate::attestation::AttestationError> {
            Ok(())
        }

        async fn store_response_signature(
            &self,
            _owner: crate::attestation::SignatureOwner,
            _response_id: &str,
            _request_hash: String,
            _response_hash: String,
        ) -> Result<(), crate::attestation::AttestationError> {
            Ok(())
        }

        async fn get_attestation_report(
            &self,
            _model: Option<String>,
            _signing_algo: Option<String>,
            _nonce: Option<String>,
            _signing_address: Option<String>,
            _include_tls_fingerprint: bool,
            _provider_filter: Option<inference_providers::ProviderFilter>,
            _caller: crate::models::ModelCaller,
        ) -> Result<
            crate::attestation::models::AttestationReport,
            crate::attestation::AttestationError,
        > {
            Err(crate::attestation::AttestationError::InternalError(
                "unused".to_string(),
            ))
        }

        async fn get_ita_attestation_token(
            &self,
            _query: crate::attestation::ita::ItaTokenQuery,
        ) -> Result<crate::attestation::ita::ItaTokenResponse, crate::attestation::AttestationError>
        {
            Err(crate::attestation::AttestationError::InternalError(
                "unused".to_string(),
            ))
        }
    }

    fn v4_sse_chunk(
        id: &str,
        kind: inference_providers::V4SseFrameKind,
        usage: Option<TokenUsage>,
    ) -> SSEEvent {
        let mut extra = std::collections::HashMap::new();
        let field = match kind {
            inference_providers::V4SseFrameKind::Event => "encrypted_event",
            inference_providers::V4SseFrameKind::End => "encrypted_end",
            inference_providers::V4SseFrameKind::Abort => "encrypted_abort",
        };
        extra.insert(field.to_string(), serde_json::json!("aabb"));
        SSEEvent {
            raw_bytes: Bytes::from_static(b"data: {}\n"),
            raw_passthrough: true,
            chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
                id: id.to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "test-model".to_string(),
                choices: vec![],
                usage,
                service_tier: None,
                prompt_token_ids: None,
                system_fingerprint: None,
                modality: None,
                v4_frame_kind: Some(kind),
                extra,
            })),
        }
    }

    #[tokio::test]
    async fn test_intercept_stream_v4_end_stores_signature_and_records_stop() {
        let usage_service = Arc::new(crate::test_utils::CapturingUsageService::new());
        let attestation = Arc::new(SpyAttestationService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(v4_sse_chunk(
                "chat-v4-ok",
                inference_providers::V4SseFrameKind::Event,
                None,
            )),
            Ok(v4_sse_chunk(
                "chat-v4-ok",
                inference_providers::V4SseFrameKind::End,
                Some(TokenUsage::new(5, 3)),
            )),
            Ok(terminal_control_event(b"data: [DONE]\n")),
            Ok(terminal_control_event(b"\n")),
        ]);
        stream.usage_service = usage_service.clone();
        stream.attestation_service = attestation.clone();
        stream.attestation_supported = true;
        stream.is_e2ee_v4 = true;

        let items: Vec<_> = stream.collect().await;
        assert!(items.iter().all(Result::is_ok));

        let recorded = recorded_usage(&usage_service).await;
        assert_eq!(
            recorded[0].stop_reason,
            Some(crate::usage::StopReason::Stop)
        );
        assert_eq!(
            attestation.stored_stream_ids.lock().unwrap().as_slice(),
            &["chat-v4-ok".to_string()]
        );
        assert!(attestation.released_pin_ids.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_intercept_stream_v4_abort_skips_signature_and_records_provider_error() {
        let usage_service = Arc::new(crate::test_utils::CapturingUsageService::new());
        let attestation = Arc::new(SpyAttestationService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(v4_sse_chunk(
                "chat-v4-abort",
                inference_providers::V4SseFrameKind::Event,
                None,
            )),
            Ok(v4_sse_chunk(
                "chat-v4-abort",
                inference_providers::V4SseFrameKind::Abort,
                Some(TokenUsage::new(5, 1)),
            )),
            Ok(terminal_control_event(b"data: [DONE]\n")),
            Ok(terminal_control_event(b"\n")),
        ]);
        stream.usage_service = usage_service.clone();
        stream.attestation_service = attestation.clone();
        stream.attestation_supported = true;
        stream.is_e2ee_v4 = true;

        let items: Vec<_> = stream.collect().await;
        assert!(items.iter().all(Result::is_ok));

        let recorded = recorded_usage(&usage_service).await;
        assert_eq!(
            recorded[0].stop_reason,
            Some(crate::usage::StopReason::ProviderError)
        );
        assert!(
            attestation.stored_stream_ids.lock().unwrap().is_empty(),
            "aborted v4 stream must not fetch/store provider signature"
        );
        assert_eq!(
            attestation.released_pin_ids.lock().unwrap().as_slice(),
            &["chat-v4-abort".to_string()],
            "aborted v4 stream must release signature routing pin"
        );
    }

    #[tokio::test]
    async fn test_intercept_stream_v4_done_without_encrypted_end_releases_pin_and_keeps_usage() {
        let usage_service = Arc::new(crate::test_utils::CapturingUsageService::new());
        let attestation = Arc::new(SpyAttestationService::new());
        let mut stream = terminal_test_stream(vec![
            Ok(v4_sse_chunk(
                "chat-v4-missing-end",
                inference_providers::V4SseFrameKind::Event,
                Some(TokenUsage::new(11, 4)),
            )),
            Ok(terminal_control_event(b"data: [DONE]\n")),
            Ok(terminal_control_event(b"\n")),
        ]);
        stream.usage_service = usage_service.clone();
        stream.attestation_service = attestation.clone();
        stream.attestation_supported = true;
        stream.is_e2ee_v4 = true;

        let items: Vec<_> = stream.collect().await;
        assert!(items.iter().all(Result::is_ok));

        let recorded = recorded_usage(&usage_service).await;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].input_tokens, 11);
        assert_eq!(recorded[0].output_tokens, 4);
        assert_eq!(
            recorded[0].stop_reason,
            Some(crate::usage::StopReason::Incomplete)
        );
        assert!(
            attestation.stored_stream_ids.lock().unwrap().is_empty(),
            "v4 stream ending with bare [DONE] without encrypted_end must not fetch receipt"
        );
        assert_eq!(
            attestation.released_pin_ids.lock().unwrap().as_slice(),
            &["chat-v4-missing-end".to_string()],
            "v4 stream ending without encrypted_end must release signature routing pin"
        );
    }
}

#[cfg(test)]
mod model_resolve_cache_tests;
