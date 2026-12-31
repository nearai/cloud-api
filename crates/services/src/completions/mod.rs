pub mod affinity;
pub mod cache_salt;
pub mod ports;
mod tool_results;

use crate::attestation::ports::AttestationServiceTrait;
use crate::attestation::STREAM_SIGNATURE_STORE_TIMEOUT;
use crate::inference_provider_pool::InferenceProviderPool;
use crate::models::ModelsRepository;
use crate::usage::{
    five_minute_cache_write_rate, CacheWriteBilling, RecordUsageServiceRequest, TextServiceTier,
};
use inference_providers::{ChatMessage, MessageRole, SSEEvent, StreamChunk, StreamingResult};
use std::sync::Arc;
use uuid::Uuid;

// Create a new stream that intercepts messages, but passes the original ones through
use crate::metrics::{
    consts::{
        get_environment, ERROR_TYPE_INFERENCE_ERROR, ERROR_TYPE_INTERNAL_ERROR,
        ERROR_TYPE_INVALID_MODEL, ERROR_TYPE_INVALID_PARAMS, ERROR_TYPE_RATE_LIMIT,
        ERROR_TYPE_SERVICE_OVERLOADED, METRIC_CACHE_HIT_RATE, METRIC_LATENCY_BACKEND,
        METRIC_LATENCY_DECODING_TIME, METRIC_LATENCY_QUEUE_TIME,
        METRIC_LATENCY_STREAMING_TTFT_BY_INPUT, METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT,
        METRIC_LATENCY_TOTAL, METRIC_LATENCY_TTFT, METRIC_LATENCY_TTFT_TOTAL, METRIC_REQUEST_COUNT,
        METRIC_REQUEST_ERRORS, METRIC_TOKENS_CACHED, METRIC_TOKENS_INPUT, METRIC_TOKENS_OUTPUT,
        METRIC_TOKENS_PER_SECOND, TAG_ENVIRONMENT, TAG_ERROR_TYPE, TAG_INPUT_BUCKET, TAG_MODEL,
    },
    MetricsServiceTrait,
};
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
    on_timeout: impl FnOnce() + Send + 'static,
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
                on_timeout();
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
    metrics_service: Arc<dyn MetricsServiceTrait>,
    // IDs for usage tracking (database) and tracing
    request_id: Uuid,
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
    /// The usage of the admitted request this stream bills.
    usage_ticket: crate::usage_sink::UsageTicket,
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
            gateway_profile: None,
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
        let store = crate::caller_credential::with_carried(
            self.caller_credential.clone(),
            Some(self.request_id),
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
            // A stream the client dropped before the provider reported anything, with no
            // upstream error, is a cancel: it is billed at the stream's own input estimate
            // (none when the stream withholds it) when the request ends.
            if self.last_usage_stats.is_none()
                && self.last_error.is_none()
                && !self.stream_completed
            {
                self.usage_ticket.mark_cancelled(
                    crate::usage_sink::CancelKind::MidStream,
                    &self.model_name,
                    u64::from(self.estimated_input_tokens),
                );
            }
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
                // A stream with no parsed response gives us no evidence of billable
                // execution. Once the provider has answered, what it charges is billed
                // whatever cut the stream short (a client that left, a provider error): the
                // input estimate always, and the byte estimate of the output unless it is
                // switched off. A stream that ended cleanly with no usage report is billed
                // only while estimates are on.
                let finished_clean = self.stream_completed && self.last_error.is_none();
                if (self.last_chat_id.is_none() && self.streamed_output_bytes == 0)
                    || (finished_clean && !self.usage_estimate_incomplete_streams)
                {
                    mark_unknown();
                    return;
                }
                // The stream's own estimate, and only that: a stream that withholds it
                // (client-encrypted bodies) bills no estimate.
                let input_tokens = i32::try_from(self.estimated_input_tokens).unwrap_or(i32::MAX);
                let output_tokens =
                    if self.streamed_output_bytes == 0 || !self.usage_estimate_incomplete_streams {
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

        let usage_ticket = self.usage_ticket.clone();
        let model_name = self.model_name.clone();
        // The id the usage is recorded under: the request's.
        let inference_id = usage_ticket.request_id();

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
                        provider_attribution,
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
                    let timeout_ticket = usage_ticket.clone();
                    let usage_write = spawn_usage_write(
                        &write_handle,
                        async move {
                            crate::usage_sink::record(
                                usage_request,
                                usage_ticket,
                                &model_name,
                            )
                            .await?;
                            Ok(())
                        }
                        .instrument(write_span),
                        inference_id,
                        Duration::from_secs(30),
                        move || timeout_ticket.count_unpublished("write_timeout"),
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
                            // Finalize and release the same ID that owns the routing pin.
                            if self.last_chat_id.is_none() && !chat_chunk.id.trim().is_empty() {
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

pub struct CompletionServiceImpl {
    pub inference_provider_pool: Arc<InferenceProviderPool>,
    pub attestation_service: Arc<dyn AttestationServiceTrait>,
    pub metrics_service: Arc<dyn MetricsServiceTrait>,
    pub models_repository: Arc<dyn ModelsRepository>,
    /// Cache of model resolution and of access decisions on unlisted models
    /// (30 s TTL), shared with `ModelsServiceImpl` so admin invalidation
    /// clears it.
    model_resolve_cache: crate::models::ModelResolveCache,
    /// Key for encrypted chat session affinity.
    legacy_session_affinity_secret: Option<[u8; 32]>,
}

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

fn is_ephemeral_replica_unavailable(status_code: u16, message: &str) -> bool {
    matches!(status_code, 429 | 503)
        && message
            == inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE
}

fn is_model_not_found(message: &str) -> bool {
    message.contains("not found in any configured provider")
}

/// Select the client-facing message for both completion responses and stream events.
pub fn public_provider_error_message(
    error: &inference_providers::CompletionError,
    model: Option<&str>,
) -> String {
    use inference_providers::CompletionError as ProviderError;

    const UNAVAILABLE: &str = "The model is currently unavailable. Please try again later.";
    const MODEL_TIMEOUT: &str =
        "The request timed out waiting for the model to respond. Please try again.";

    match error {
        ProviderError::Admission { message, .. } => message.clone(),
        ProviderError::HttpError {
            status_code,
            message,
            is_external,
        } => match (*status_code, *is_external) {
            (status, false) if is_ephemeral_replica_unavailable(status, message) => message.clone(),
            (400 | 413 | 422, _) => InferenceProviderPool::sanitize_error_message(message),
            (408, _) => "The request timed out. Please try again.".into(),
            (429, _) => match model {
                Some(model) => format!(
                    "Rate limit exceeded by upstream provider for model '{model}'. Please retry with exponential backoff."
                ),
                None => "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".into(),
            },
            (503, _) => "The service is temporarily overloaded. Please retry with exponential backoff.".into(),
            (504, false) => MODEL_TIMEOUT.into(),
            (401 | 403 | 407 | 500..=599, _) | (_, true) => UNAVAILABLE.into(),
            (400..=499, false) => InferenceProviderPool::sanitize_error_message(message),
            (_, false) => UNAVAILABLE.into(),
        },
        ProviderError::ClientMediaError(_) => {
            "One or more image or video inputs could not be fetched or decoded. \
             Ensure each URL is reachable and resolves to a valid image or video.".into()
        }
        ProviderError::NoPubKeyProvider(_) => {
            "The encryption key is no longer valid. Please refresh your attestation report and retry.".into()
        }
        ProviderError::E2eeReplay(message) => InferenceProviderPool::sanitize_error_message(message),
        ProviderError::CompletionError(message) if is_model_not_found(message) => {
            InferenceProviderPool::sanitize_error_message(message)
        }
        ProviderError::CompletionError(_)
        | ProviderError::InvalidResponse(_)
        | ProviderError::Unknown(_) => UNAVAILABLE.into(),
        ProviderError::Timeout { .. } => MODEL_TIMEOUT.into(),
    }
}

impl CompletionServiceImpl {
    pub fn new(
        inference_provider_pool: Arc<InferenceProviderPool>,
        attestation_service: Arc<dyn AttestationServiceTrait>,
        metrics_service: Arc<dyn MetricsServiceTrait>,
        models_repository: Arc<dyn ModelsRepository>,
    ) -> Self {
        Self {
            inference_provider_pool,
            attestation_service,
            metrics_service,
            models_repository,
            // Private until `with_model_resolve_cache` shares the one owned by
            // `ModelsServiceImpl`.
            model_resolve_cache: crate::models::new_model_resolve_cache(),
            legacy_session_affinity_secret: None,
        }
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

    /// Share the model-resolve cache owned by `ModelsServiceImpl`.
    pub fn with_model_resolve_cache(mut self, cache: crate::models::ModelResolveCache) -> Self {
        self.model_resolve_cache = cache;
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

    /// Enable encrypted-chat session affinity using a domain-separated key derived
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
                || Self::extra_is_e2ee_v4(extra);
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

    /// Derive routing affinity in typed, never-serialized request state:
    /// encrypted chat can use explicit session affinity.
    fn apply_chat_affinity(
        chat_params: &mut inference_providers::ChatCompletionParams,
        organization_id: Uuid,
        session_hint: Option<&str>,
        legacy_session_affinity_secret: Option<[u8; 32]>,
    ) {
        // The request body is flattened into `extra`, so a client can still
        // send the retired `x_placement_affinity*` keys. Nothing reads them;
        // strip them unconditionally (every model, secret or not) so they
        // never reach an upstream.
        for key in
            inference_providers::attested::nearai::placement_headers::LEGACY_DENIED_EXTRA_KEYS
        {
            chat_params.extra.remove(key);
        }

        if let Some(secret) = legacy_session_affinity_secret
            .filter(|_| Self::extra_has_client_encryption(&chat_params.extra))
        {
            let mut organization_id_bytes = Uuid::encode_buffer();
            let organization_id = organization_id
                .hyphenated()
                .encode_lower(&mut organization_id_bytes);
            chat_params.routing.legacy_session_affinity =
                affinity::session_key(organization_id, &chat_params.model, session_hint, &secret);
        }
    }

    /// Whether `extra` marks an E2EE v4 request (`x_encryption_version` == "4").
    fn extra_is_e2ee_v4(extra: &std::collections::HashMap<String, serde_json::Value>) -> bool {
        extra
            .get(crate::common::encryption_headers::ENCRYPTION_VERSION)
            .and_then(|v| v.as_str())
            .is_some_and(|v| v.trim() == "4")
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
        let public_message = public_provider_error_message(error, Some(model));
        match error {
            inference_providers::CompletionError::Admission { status_code, .. } => {
                ports::CompletionError::Admission {
                    status_code: *status_code,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::HttpError {
                status_code,
                message,
                is_external: false,
            } if is_ephemeral_replica_unavailable(*status_code, message) => {
                ports::CompletionError::ProviderError {
                    status_code: *status_code,
                    message: public_message,
                }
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
                    ports::CompletionError::InvalidParams(public_message)
                }
                // 413 Payload Too Large = client sent too much data
                (413, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Payload too large during {}", operation);
                    ports::CompletionError::InvalidParams(public_message)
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
                    ports::CompletionError::InvalidParams(public_message)
                }
                // 429 Too Many Requests = rate limited
                (429, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Rate limited during {}", operation);
                    ports::CompletionError::RateLimitExceeded(public_message)
                }

                // --- Infrastructure errors that should be masked ---

                // 401/403/407 = auth errors from our infrastructure — never leak details
                (401 | 403 | 407, _) => {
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
                        message: public_message,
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
                        message: public_message,
                    }
                }
                // 404 from vLLM = model not found in our infrastructure
                (404, false) => {
                    tracing::warn!(%organization_id, model, status_code, "Not found during {}", operation);
                    ports::CompletionError::InvalidModel(public_message)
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
                        message: public_message,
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
                    ports::CompletionError::ServiceOverloaded(public_message)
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
                        message: public_message,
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
                        message: public_message,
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
                        message: public_message,
                    }
                }
                // Preserve other internal provider status codes.
                _ => {
                    tracing::warn!(%organization_id, model, status_code, "Provider error during {}", operation);
                    ports::CompletionError::ProviderError {
                        status_code: *status_code,
                        message: public_message,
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
                ports::CompletionError::InvalidParams(public_message)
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
                    message: public_message,
                }
            }
            inference_providers::CompletionError::E2eeReplay(_) => {
                tracing::warn!(
                    %organization_id,
                    model,
                    "E2EE v4 replay nonce rejected during {}",
                    operation
                );
                ports::CompletionError::E2eeReplay(public_message)
            }
            inference_providers::CompletionError::CompletionError(msg) => {
                if is_model_not_found(msg) {
                    ports::CompletionError::InvalidModel(public_message)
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
                        message: public_message,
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
                    message: public_message,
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
                    message: public_message,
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
                    message: public_message,
                }
            }
        }
    }

    /// Record an error metric with the appropriate error type tag
    fn record_error(&self, error: &ports::CompletionError, model_name: Option<&str>) {
        let error_type = match error {
            ports::CompletionError::InvalidModel(_) => ERROR_TYPE_INVALID_MODEL,
            ports::CompletionError::InvalidParams(_) | ports::CompletionError::E2eeReplay(_) => {
                ERROR_TYPE_INVALID_PARAMS
            }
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

    /// The usage ticket of the admitted request, or the internal error that refuses the
    /// request before any provider is called.
    fn require_usage_ticket(
        request: &ports::CompletionRequest,
    ) -> Result<crate::usage_sink::UsageTicket, ports::CompletionError> {
        request.usage.clone().ok_or_else(|| {
            crate::usage_sink::log_missing_ticket(request.organization_id);
            ports::CompletionError::InternalError("Usage was not admitted".to_string())
        })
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

    #[expect(
        clippy::too_many_arguments,
        reason = "InterceptStream construction needs the full tracing, billing, and timing context at one ownership boundary"
    )]
    fn handle_stream_with_context(
        &self,
        llm_stream: StreamingResult,
        request_id: Uuid,
        organization_id: Uuid,
        workspace_id: Uuid,
        api_key_id: Uuid,
        model_id: Uuid,
        model_name: String,
        inference_type: crate::usage::ports::InferenceType,
        service_start_time: Instant,
        provider_start_time: Instant,
        estimated_input_tokens: Option<u32>,
        usage_ticket: crate::usage_sink::UsageTicket,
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
            metrics_service: self.metrics_service.clone(),
            request_id,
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
            last_usage_stats: None,
            estimated_input_tokens: estimated_input_tokens.unwrap_or(0),
            streamed_output_bytes: 0,
            output_bytes_at_last_usage: 0,
            // No input estimate means no estimate of any kind for this stream.
            usage_estimate_incomplete_streams: estimated_input_tokens.is_some(),
            last_chat_id: None,
            stream_completed: false,
            saw_upstream_done_marker: false,
            is_e2ee_v4,
            v4_saw_end: false,
            v4_saw_abort: false,
            usage_ticket,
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
    async fn create_chat_completion_stream(
        &self,
        request: ports::CompletionRequest,
    ) -> Result<StreamingResult, ports::CompletionError> {
        let service_start_time = Instant::now();
        let usage_ticket = Self::require_usage_ticket(&request)?;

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
            routing: Default::default(),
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
        chat_params.routing = Default::default();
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
            self.legacy_session_affinity_secret,
        );

        let provider_start_time = Instant::now();

        // Compute routing hints from the request messages for adaptive load balancing.
        let estimated_input_tokens = estimate_input_tokens(&chat_params);
        let client_encryption = Self::extra_has_client_encryption(&chat_params.extra);
        let is_e2ee_v4 = Self::extra_is_e2ee_v4(&chat_params.extra);
        let routing_hints = super::inference_provider_pool::ChatRoutingHints {
            prefix_hash: Some(compute_prefix_hash(&chat_params.messages)),
            estimated_tokens: Some(estimate_text_input_tokens(&chat_params)),
        };

        // Get the LLM stream
        let attributed_stream = match self
            .inference_provider_pool
            .chat_completion_stream_with_attribution(
                chat_params,
                request.body_hash.clone(),
                routing_hints,
            )
            .await
        {
            Ok(pair) => pair,
            Err(e) => {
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

        let inference_type = if is_streaming {
            crate::usage::ports::InferenceType::ChatCompletionStream
        } else {
            crate::usage::ports::InferenceType::ChatCompletion
        };

        // Create the completion event stream with usage tracking
        // Use model UUID for usage tracking, model name for low-cardinality metrics
        let event_stream = self.handle_stream_with_context(
            llm_stream,
            request_id,
            organization_id,
            workspace_id,
            api_key_id,
            model.id,
            model.model_name.clone(),
            inference_type,
            service_start_time,
            provider_start_time,
            estimated_input_tokens,
            usage_ticket,
            model.attestation_supported,
            !request.skip_provider_chat_signature,
            provider_attribution,
            cache_write_cost_per_token,
            requested_service_tier,
            Some(latency_reporter),
            is_e2ee_v4,
        );

        Ok(event_stream)
    }

    async fn create_chat_completion(
        &self,
        request: ports::CompletionRequest,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, ports::CompletionError> {
        let usage_ticket = Self::require_usage_ticket(&request)?;
        let model_caller = crate::models::ModelCaller::Organization(request.organization_id);
        let service_start_time = Instant::now();
        let chat_messages = Self::prepare_chat_messages(&request.messages);

        // Extract tools from extra if present (Responses API puts them there)
        let mut extra = request.extra.clone();
        let (tools, tool_choice) = Self::extract_tools_from_extra(&mut extra);
        let stream_options = Self::extract_stream_options_from_extra(&mut extra);

        let mut chat_params = inference_providers::ChatCompletionParams {
            routing: Default::default(),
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
        chat_params.routing = Default::default();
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
            self.legacy_session_affinity_secret,
        );

        let provider_start_time = Instant::now();
        let result = self
            .inference_provider_pool
            .chat_completion_with_attribution_and_hints(
                chat_params,
                request.body_hash.clone(),
                super::inference_provider_pool::ChatRoutingHints {
                    ..Default::default()
                },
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
        let workspace_id = request.workspace_id;
        let model_id = model.id;
        let input_tokens = response_with_bytes.response.usage.prompt_tokens;
        let output_tokens = response_with_bytes.response.usage.completion_tokens;
        let cache_read_tokens = response_with_bytes.response.usage.cached_tokens();
        let provider_request_id = response_with_bytes.response.id.clone();
        // Taken at request start, before the provider was called.
        let inference_id = usage_ticket.request_id();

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
            RecordUsageServiceRequest {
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
                provider_attribution,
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
            usage_ticket,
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
                gateway_profile: None,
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
                crate::caller_credential::with_carried(
                    crate::caller_credential::current_caller_credential(),
                    crate::request_id::current_request_id(),
                    store,
                ),
            );
            if stored.await.is_err() {
                tracing::error!(%organization_id, "Chat signature task failed");
            }
        }

        let recorded = match recorded {
            Ok(()) => deferral.release().await,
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

        Ok(response_with_bytes)
    }

    async fn audio_transcription(
        &self,
        params: inference_providers::AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<inference_providers::AudioTranscriptionResponse, ports::CompletionError> {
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
        params: inference_providers::RerankParams,
    ) -> Result<inference_providers::RerankResponse, ports::CompletionError> {
        // Call inference provider pool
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
            } if is_ephemeral_replica_unavailable(status_code, &message) => {
                ports::CompletionError::ProviderError { status_code, message }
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
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ports::CompletionError> {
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
                } if is_ephemeral_replica_unavailable(status_code, &message) => {
                    ports::CompletionError::ProviderError {
                        status_code,
                        message,
                    }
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
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ports::CompletionError> {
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
        request_hash: String,
        params: inference_providers::ScoreParams,
    ) -> Result<inference_providers::ScoreResponse, ports::CompletionError> {
        // Call inference provider pool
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
            } if is_ephemeral_replica_unavailable(status_code, &message) => {
                ports::CompletionError::ProviderError { status_code, message }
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
}

pub use ports::*;

#[cfg(test)]
mod provider_attribution_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod model_resolve_cache_tests;
