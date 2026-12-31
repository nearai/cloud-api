use super::*;
use crate::metrics::consts::{
    METRIC_LATENCY_DECODING_TIME, METRIC_LATENCY_STREAMING_TTFT_BY_INPUT,
    METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT, METRIC_LATENCY_TTFT, METRIC_LATENCY_TTFT_TOTAL,
};
use futures_util::{Future, Stream};
use inference_providers::{SSEEvent, StreamChunk};
use std::pin::Pin;
use std::task::{Context, Poll};

/// A raw provider terminal marker is only expected to contain `data: [DONE]`
/// plus its SSE line ending. Bound it before accepting it as a signed terminal
/// event so malformed padding cannot be retained or signed.
pub const MAX_PROVIDER_DONE_EVENT_BYTES: usize = 64;
pub(super) const METRIC_ESTIMATED_STREAM_USAGE: &str = "cloud_api.usage.estimated_stream";

type FinalizeFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

pub(super) enum StreamState {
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

pub(super) fn spawn_usage_write<F>(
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

pub(super) struct InterceptStream<S>
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    pub(super) inner: S,
    pub(super) attestation_service: Arc<dyn AttestationServiceTrait>,
    pub(super) metrics_service: Arc<dyn MetricsServiceTrait>,
    // IDs for usage tracking (database) and tracing
    pub(super) request_id: Uuid,
    pub(super) organization_id: Uuid,
    pub(super) workspace_id: Uuid,
    pub(super) api_key_id: Uuid,
    pub(super) model_id: Uuid,
    pub(super) inference_type: crate::usage::ports::InferenceType,
    pub(super) service_start_time: Instant,
    pub(super) provider_start_time: Instant,
    pub(super) first_token_received: bool,
    pub(super) first_token_time: Option<Instant>,
    /// Time to first token in milliseconds (captured for DB storage)
    pub(super) ttft_ms: Option<i32>,
    /// Token count for ITL calculation
    pub(super) token_count: i32,
    /// Number of parsed stream chunks, including usage-only chunks.
    pub(super) observed_chunk_count: u32,
    /// Last token time for ITL calculation
    pub(super) last_token_time: Option<Instant>,
    /// Accumulated inter-token latency for average calculation
    pub(super) total_itl_ms: f64,
    // Pre-allocated low-cardinality metric tags (for Datadog/OTLP)
    pub(super) metric_tags: Vec<String>,
    /// Last received usage stats from streaming chunks
    pub(super) last_usage_stats: Option<inference_providers::TokenUsage>,
    pub(super) estimated_input_tokens: u32,
    pub(super) streamed_output_bytes: usize,
    pub(super) output_bytes_at_last_usage: usize,
    pub(super) usage_estimate_incomplete_streams: bool,
    /// Last chat ID from streaming chunks (for attestation and inference_id)
    pub(super) last_chat_id: Option<String>,
    /// Flag indicating the stream reached a terminal SSE marker or inner EOF.
    /// If false when Drop is called, the stream was interrupted — either the client
    /// disconnected mid-stream or the provider returned an error (check `last_error`).
    pub(super) stream_completed: bool,
    /// Whether the upstream sent its own SSE `[DONE]` marker. When false,
    /// the API route may append one and the provider signature does not cover
    /// the complete public stream.
    pub(super) saw_upstream_done_marker: bool,
    /// Whether this stream is a negotiated E2EE v4 stream (requires a validated
    /// `encrypted_end` frame before fetching a provider receipt).
    pub(super) is_e2ee_v4: bool,
    /// Whether a validated E2EE v4 `encrypted_end` frame was observed.
    pub(super) v4_saw_end: bool,
    /// Whether a validated E2EE v4 `encrypted_abort` frame was observed.
    pub(super) v4_saw_abort: bool,
    /// The usage of the admitted request this stream bills.
    pub(super) usage_ticket: crate::usage_sink::UsageTicket,
    /// Canonical name of the model that served the request, for the usage message.
    pub(super) model_name: String,
    /// Last finish_reason from provider (e.g., "stop", "length", "tool_calls")
    pub(super) last_finish_reason: Option<inference_providers::FinishReason>,
    /// Last error from provider (for determining stop_reason)
    pub(super) last_error: Option<inference_providers::CompletionError>,
    pub(super) state: StreamState,
    /// Whether the model supports TEE attestation (false for external providers)
    pub(super) attestation_supported: bool,
    /// Whether to fetch/store provider chat signatures before ending the stream.
    pub(super) store_provider_chat_signature: bool,
    pub(super) provider_attribution: crate::usage::ProviderAttribution,
    /// Five-minute prompt-cache write price for Anthropic-backed models.
    pub(super) cache_write_cost_per_token: Option<i64>,
    /// Canonical tier explicitly forwarded for profiled text pricing.
    pub(super) requested_service_tier: Option<TextServiceTier>,
    /// Last actual tier reported in a streaming chunk.
    pub(super) provider_service_tier: Option<String>,
    /// Callback to report observed TTFT back to the provider pool for latency-aware
    /// routing. Called once with the backend TTFT (ms) from record_usage_and_metrics.
    pub(super) latency_reporter: Option<super::inference_provider_pool::ProviderLatencyReporter>,
    /// The request's tenant ids, captured when the stream is built. The
    /// signature fetch runs while the response body is polled, after the
    /// request's own scope has ended.
    pub(super) tracing_context: Option<inference_providers::tracing_context::TracingContext>,
    /// The caller's API key, captured with the ids above: the signature write at the end
    /// of the stream runs outside the request's scope and is made with this key.
    pub(super) caller_credential: Option<String>,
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
