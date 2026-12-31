//! Request dispatch over pinned backends, fallback index loops and TTFT probing.

use super::ephemeral;
use super::fleet::{self, Fleet};
use super::headers_errors::{
    classify_upstream_http_error, completion_error_kind, format_error_chain, headers_are_e2ee_v4,
    is_reqwest_pre_execution_connect_error, ChatRequestBody, NonChatEndpoint, PreparedChatPayload,
};
use crate::{
    sse_parser::new_sse_parser, ChatCompletionResponse, ChatCompletionResponseWithBytes,
    CompletionError, SSEEvent, StreamingResult, StreamingResultExt,
};
use reqwest::Client;
use std::sync::Arc;
use std::time::Duration;

/// Network/IO helpers (rotation-SNI fallback + request header prep), owned by
/// Fleet. Moved off Provider in step 4c.
impl Fleet {
    pub(super) fn track_ephemeral_receipt(
        &self,
        headers: &reqwest::header::HeaderMap,
        id: &str,
        index: Option<usize>,
    ) -> Result<(), CompletionError> {
        if !ephemeral::requested(headers) {
            return Ok(());
        }
        if id.trim().is_empty() {
            if ephemeral::pq_requested(headers) {
                return Ok(());
            }
            return Err(CompletionError::InvalidResponse(
                "Missing v4 receipt identifier".into(),
            ));
        }

        let algorithm = ephemeral::ReceiptAlgorithm::from_headers(headers)?;
        self.ephemeral_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.to_owned(), algorithm);
        if let Some(index) = index {
            self.signature_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.to_owned(), index as u64);
        }

        Ok(())
    }

    /// Dispatch a non-chat request (images, score, rerank, embeddings) with
    /// model-key pinning, stale TLS client eviction + single re-verify retry,
    /// and pre-execution 429/503 sibling failover.
    ///
    /// Returns `(response, served_backend_index)` where `served_backend_index`
    /// is `Some(index)` whenever the request ran on a pinned rotation backend
    /// (allowing callers like `image_generation` to record `signature_rotation`).
    pub(super) async fn send_non_chat_pinned(
        &self,
        endpoint: NonChatEndpoint,
        headers: &reqwest::header::HeaderMap,
        body: bytes::Bytes,
        pinned_pub_key: Option<&str>,
        routing_seed: &str,
        timeout: Duration,
    ) -> Result<(reqwest::Response, Option<usize>), CompletionError> {
        let path = endpoint.path();
        if ephemeral::requested(headers) {
            return self
                .send_ephemeral(path, headers.clone(), body, timeout)
                .await;
        }
        let is_v4 = headers_are_e2ee_v4(headers);
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key)?;
        }

        let send_once = |client: &reqwest::Client, url: &str| {
            client
                .post(url)
                .headers(headers.clone())
                .body(body.clone())
                .timeout(timeout)
                .send()
        };

        // Embedding receipts live on the serving backend. Use an index even
        // without a model key so a reconnect cannot move the signature GET.
        let needs_index =
            pinned_pub_key.is_some() || matches!(endpoint, NonChatEndpoint::Embeddings);
        if !needs_index || self.rotation_count() == 0 {
            let url = format!("{}{}", self.config.base_url, path);
            let response = send_once(&self.client, &url).await.map_err(|e| {
                if e.is_timeout() && !e.is_connect() {
                    CompletionError::Timeout {
                        operation: path.to_string(),
                        timeout_seconds: timeout.as_secs(),
                    }
                } else {
                    CompletionError::CompletionError(format_error_chain(&e))
                }
            })?;
            let status = response.status();
            if status.is_success() {
                return Ok((response, None));
            }
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        // Unkeyed embeddings used to make a single POST. Indexed routing
        // must not replay them after a potentially completed inference.
        let pre_execution_only = is_v4 || pinned_pub_key.is_none();
        let primary_lease = self
            .acquire_systemone_index(routing_seed, pinned_pub_key)
            .ok_or_else(|| CompletionError::HttpError {
                status_code: 503,
                message: "No rotation backend currently available".to_string(),
                is_external: false,
            })?;
        let primary_index = primary_lease.index();
        let route_key = primary_lease.route_key();
        let mut candidates = vec![primary_index];
        candidates.extend(self.fallback_indices_for_with_policy(
            primary_index,
            pinned_pub_key,
            is_v4,
        ));
        drop(primary_lease);

        let mut last_error: Option<CompletionError> = None;
        for index in candidates {
            let _lease = self.reserve_index(route_key, index);
            let url = self
                .rotation_url(index as u64, path)
                .unwrap_or_else(|| format!("{}{}", self.config.base_url, path));
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        path,
                        error_kind = completion_error_kind(&e),
                        "Non-chat pinned index client verification failed, trying next sibling"
                    );
                    last_error = Some(e);
                    continue;
                }
            };

            let send_res = match send_once(&verified.client, &url).await {
                Ok(resp) => Ok(resp),
                Err(e) if is_reqwest_pre_execution_connect_error(&e) => {
                    // Stale TLS SPKI fingerprint or dropped connection before
                    // sending: evict the cached per-index client, re-verify,
                    // and retry once on the same index.
                    let orig_err = CompletionError::CompletionError(format_error_chain(&e));
                    self.clear_index(index);
                    match self.get_or_verify_index_client(index).await {
                        Ok(fresh) => match send_once(&fresh.client, &url).await {
                            Ok(resp) => Ok(resp),
                            Err(e2) if is_reqwest_pre_execution_connect_error(&e2) => {
                                last_error =
                                    Some(CompletionError::CompletionError(format_error_chain(&e2)));
                                continue;
                            }
                            Err(e2) => {
                                return Err(if e2.is_timeout() && !e2.is_connect() {
                                    CompletionError::Timeout {
                                        operation: path.to_string(),
                                        timeout_seconds: timeout.as_secs(),
                                    }
                                } else {
                                    CompletionError::CompletionError(format_error_chain(&e2))
                                });
                            }
                        },
                        Err(verify_err) => {
                            tracing::debug!(
                                index,
                                path,
                                error_kind = completion_error_kind(&verify_err),
                                "Non-chat index re-verification failed after connect/TLS error"
                            );
                            last_error = Some(orig_err);
                            continue;
                        }
                    }
                }
                Err(e) => Err(if e.is_timeout() && !e.is_connect() {
                    CompletionError::Timeout {
                        operation: path.to_string(),
                        timeout_seconds: timeout.as_secs(),
                    }
                } else {
                    CompletionError::CompletionError(format_error_chain(&e))
                }),
            };

            let response = match send_res {
                Ok(r) => r,
                Err(err) => {
                    if pre_execution_only {
                        return Err(err);
                    }
                    last_error = Some(err);
                    continue;
                }
            };

            let status = response.status();
            if status.is_success() {
                return Ok((response, Some(index)));
            }

            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            let err = classify_upstream_http_error(status_code, &error_text);

            // If an internal retry hit `e2ee_replay` after an earlier retryable
            // error, return the earlier error instead of a misleading 400.
            if matches!(err, CompletionError::E2eeReplay(_)) {
                return Err(last_error.unwrap_or(err));
            }

            if Fleet::is_rotation_retryable_status_for(status_code, pre_execution_only) {
                last_error = Some(err);
                continue;
            }
            return Err(err);
        }

        Err(last_error.unwrap_or_else(|| CompletionError::HttpError {
            status_code: 503,
            message: "All matching backends unavailable".to_string(),
            is_external: false,
        }))
    }

    /// Send a streaming HTTP POST request with TTFB timeout protection.
    ///
    /// Uses `tokio::time::timeout` only around `.send()` so the timeout applies to TTFB only
    /// (connect + response headers), not to body consumption. reqwest's `.timeout()` on the
    /// `RequestBuilder` applies to the full request lifecycle including body streaming, which
    /// kills long-running SSE streams at 30s.
    ///
    /// `client_override` allows using a dedicated client for connection pinning.
    pub(super) async fn send_streaming_chat_request(
        &self,
        url: &str,
        headers: reqwest::header::HeaderMap,
        body: ChatRequestBody<'_>,
        client_override: Option<&Client>,
    ) -> Result<reqwest::Response, CompletionError> {
        let client = client_override.unwrap_or(&self.client);
        let ttfb_timeout_secs = self.config.control_timeout_seconds.max(0) as u64;
        let response = tokio::time::timeout(
            self.config.control_timeout(),
            body.apply(client.post(url).headers(headers)).send(),
        )
        .await
        .map_err(|_| CompletionError::Timeout {
            operation: "chat_completion_stream".to_string(),
            timeout_seconds: ttfb_timeout_secs,
        })?
        .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        Ok(response)
    }

    pub(super) async fn send_streaming_request<T: serde::Serialize + Send + Sync>(
        &self,
        url: &str,
        headers: reqwest::header::HeaderMap,
        params: &T,
        client_override: Option<&Client>,
    ) -> Result<reqwest::Response, CompletionError> {
        let client = client_override.unwrap_or(&self.client);
        let ttfb_timeout_secs = self.config.control_timeout_seconds.max(0) as u64;
        let response = tokio::time::timeout(
            self.config.control_timeout(),
            client.post(url).headers(headers).json(params).send(),
        )
        .await
        // TTFB stalls indicate the same backend is stuck — surface as
        // `Timeout` (non-retryable in the pool) for consistency with the
        // non-streaming path. Pre-`Timeout` this was an `HttpError 504` and
        // got retried up to 4× by the pool, burning 4 × control_timeout for
        // no gain. We still don't surface fingerprint mismatches as Timeout
        // — those land in the second `?` arm below.
        .map_err(|_| CompletionError::Timeout {
            operation: "chat_completion_stream".to_string(),
            timeout_seconds: ttfb_timeout_secs,
        })?
        .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        Ok(response)
    }

    /// Status codes that warrant a rotation-SNI retry. Mirrors the pool's
    /// `classify_retry_decision` ("retryable_http_5xx" + 429 + 408), but
    /// evaluated here so the rotation fallback fires *before* the canonical
    /// 5xx escapes to the pool's same-provider backoff loop (which would
    /// only re-hit the sticky bucket → same overloaded backend). 408 is
    /// included because the pool already treats it as "next-provider-
    /// worthy" — keeping the gates in sync avoids a taxonomy mismatch
    /// where the pool would retry on 408 but rotation wouldn't.
    pub(super) fn is_rotation_retryable_status(status_code: u16) -> bool {
        status_code == 408 || status_code == 429 || (500..=599).contains(&status_code)
    }

    /// E2EE v4 and unkeyed embeddings only retry guaranteed pre-execution
    /// backpressure. A signing failure can arrive after inference has run.
    pub(super) fn is_rotation_retryable_status_for(
        status_code: u16,
        pre_execution_only: bool,
    ) -> bool {
        if pre_execution_only {
            status_code == 429 || status_code == 503
        } else {
            Self::is_rotation_retryable_status(status_code)
        }
    }

    /// Walk the fallback indices (ordered fastest-EMA first) until one returns
    /// a 2xx (or every backend has been exhausted). Called by `chat_completion`
    /// after the sticky index's attempt returns 5xx/429. Each index uses its
    /// pooled, attestation-verified client (`get_or_verify_index_client`), so a
    /// served completion is always from a verified backend, and the served
    /// index is recorded in `signature_rotation` so the signature fetch reuses
    /// the same warm connection.
    ///
    /// `canonical_err` is the error that triggered the fallback; if all
    /// indices return retryable failures it surfaces as the final error to
    /// preserve the original `status_code` for `map_provider_error`.
    pub(super) async fn try_chat_completion_fallback_indices(
        &self,
        indices: &[usize],
        route_key: u64,
        payload: &PreparedChatPayload,
        timeout: Duration,
        canonical_err: CompletionError,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        // `last_error` tracks only HttpError-shaped failures so the pool's
        // `classify_retry_decision` sees a typed `retryable_http_5xx` (or
        // 429) at the end. Transport-level failures from the fallback loop
        // (Timeout, generic CompletionError) are logged but never overwrite
        // `last_error`: if every index produced only transport
        // errors, we fall back to `canonical_err` (always an HttpError 5xx/
        // 429 by call-site construction) instead of returning a misleading
        // `CompletionError(...)` that would classify as
        // `retryable_connection_keyword`.
        let is_v4 = payload.is_e2ee_v4();
        let mut last_error = canonical_err;
        for &index in indices {
            let url = match self.rotation_url(index as u64, "/v1/chat/completions") {
                Some(u) => u,
                None => continue,
            };
            let _route_lease = self.reserve_index(route_key, index);
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Fallback index client unavailable, trying next backend"
                    );
                    continue;
                }
            };
            let supports_verbatim = self
                .resolve_verbatim_for_attempt(
                    Some(index),
                    &verified,
                    !is_v4 && payload.raw_body.is_some(),
                )
                .await;
            let (attempt_headers, attempt_body) = payload.headers_and_body(supports_verbatim)?;
            let send_res = attempt_body
                .apply(verified.client.post(&url).headers(attempt_headers))
                .timeout(timeout)
                .send()
                .await;
            let response = match send_res {
                Ok(r) => {
                    self.observe_index_inference_response(index, &r);
                    r
                }
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = "transport",
                        is_timeout = e.is_timeout(),
                        is_connect = e.is_connect(),
                        "Fallback index chat_completion attempt errored"
                    );
                    // For E2EE v4, only try another sibling if this attempt
                    // failed before sending request bytes (connect/TLS).
                    if is_v4 && !is_reqwest_pre_execution_connect_error(&e) {
                        return Err(if e.is_timeout() && !e.is_connect() {
                            CompletionError::Timeout {
                                operation: "chat_completion".to_string(),
                                timeout_seconds: timeout.as_secs(),
                            }
                        } else {
                            CompletionError::CompletionError(format_error_chain(&e))
                        });
                    }
                    continue;
                }
            };
            if !response.status().is_success() {
                let status_code = response.status().as_u16();
                let error_text = response
                    .text()
                    .await
                    .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                let err = classify_upstream_http_error(status_code, &error_text);
                if matches!(err, CompletionError::E2eeReplay(_)) {
                    // Internal fallback hit replay cache: preserve the earlier
                    // retryable error instead of surfacing a client 400.
                    return Err(last_error);
                }
                if Fleet::is_rotation_retryable_status_for(status_code, is_v4) {
                    tracing::debug!(
                        index,
                        status_code,
                        "Fallback index chat_completion backend still retryable, trying next"
                    );
                    last_error = err;
                    continue;
                }
                // Non-retryable error (4xx, or ambiguous 5xx under v4): surface immediately.
                return Err(err);
            }

            let raw_bytes = response
                .bytes()
                .await
                .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?
                .to_vec();
            let chat_completion_response: ChatCompletionResponse = if is_v4 {
                crate::parse_v4_chat_completion_response(&raw_bytes)
                    .map_err(CompletionError::InvalidResponse)?
            } else {
                serde_json::from_slice(&raw_bytes).map_err(|e| {
                    CompletionError::CompletionError(format!("Failed to parse response: {e}"))
                })?
            };

            let chat_id = chat_completion_response.id.clone();
            self.signature_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(chat_id, index as u64);
            tracing::info!(
                index,
                "Fallback index chat_completion served by alternative backend"
            );
            return Ok(ChatCompletionResponseWithBytes {
                response: chat_completion_response,
                raw_bytes,
                serving: crate::ServingProvider::of(self),
            });
        }
        Err(last_error)
    }

    /// Streaming sibling of `try_chat_completion_fallback_indices`.
    ///
    /// A first-frame E2EE v4 `encrypted_abort` is returned directly to the
    /// caller without failing over, because execution may already have started
    /// on the backend that emitted the abort.
    pub(super) async fn try_stream_fallback_indices(
        &self,
        indices: &[usize],
        route_key: u64,
        payload: &PreparedChatPayload,
        request_hash: &str,
        canonical_err: CompletionError,
    ) -> Result<StreamingResult, CompletionError> {
        let is_v4 = payload.is_e2ee_v4();
        let mut last_error = canonical_err;
        for &index in indices {
            let url = match self.rotation_url(index as u64, "/v1/chat/completions") {
                Some(u) => u,
                None => continue,
            };
            let route_lease = self.reserve_index(route_key, index);
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Fallback index stream client unavailable, trying next backend"
                    );
                    continue;
                }
            };
            // Capture the send instant for the per-backend TTFT measurement.
            let started = std::time::Instant::now();
            let supports_verbatim = self
                .resolve_verbatim_for_attempt(
                    Some(index),
                    &verified,
                    !is_v4 && payload.raw_body.is_some(),
                )
                .await;
            let (attempt_headers, attempt_body) = payload.headers_and_body(supports_verbatim)?;
            let response = match self
                .send_streaming_chat_request(
                    &url,
                    attempt_headers,
                    attempt_body,
                    Some(&verified.client),
                )
                .await
            {
                Ok(r) => {
                    self.observe_index_inference_response(index, &r);
                    r
                }
                Err(e) => match &e {
                    CompletionError::E2eeReplay(_) => {
                        return Err(last_error);
                    }
                    CompletionError::HttpError { status_code, .. }
                        if !Fleet::is_rotation_retryable_status_for(*status_code, is_v4) =>
                    {
                        return Err(e);
                    }
                    CompletionError::HttpError { status_code, .. } => {
                        tracing::debug!(
                            index,
                            status = *status_code,
                            "Fallback index stream attempt returned retryable status, trying next backend"
                        );
                        last_error = e;
                        continue;
                    }
                    _ if is_v4 && !Fleet::is_v4_pre_execution_connect_error(&e) => {
                        return Err(e);
                    }
                    _ => {
                        tracing::debug!(
                            index,
                            error_kind = completion_error_kind(&e),
                            "Fallback index stream attempt failed transport, trying next backend"
                        );
                        continue;
                    }
                },
            };
            let stream: StreamingResult = if is_v4 {
                Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
            } else {
                Box::pin(new_sse_parser(response.bytes_stream(), true))
            };
            let (first_err_status, stream) =
                Self::peek_first_payload_status_for(stream, is_v4).await;
            if let Some(status_code) = first_err_status {
                tracing::debug!(
                    index,
                    status_code,
                    "Fallback index stream attempt: first chunk was an error, trying next backend"
                );
                last_error = CompletionError::HttpError {
                    status_code,
                    message: "Upstream stream emitted an error event".to_string(),
                    is_external: false,
                };
                drop(stream);
                continue;
            }
            self.pending_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_hash.to_string(), index as u64);
            tracing::info!(
                index,
                "Fallback index chat_completion_stream served by alternative backend"
            );
            let probed: StreamingResult = Box::pin(TtftProbe::new(
                stream,
                self.backend_stats.clone(),
                index,
                payload.params.routing.prompt_tokens,
                started,
                Some(route_lease),
            ));
            return Ok(probed);
        }
        Err(last_error)
    }

    pub(super) async fn peek_first_payload_status_for(
        stream: StreamingResult,
        is_e2ee_v4: bool,
    ) -> (Option<u16>, StreamingResult) {
        const MAX_LEADING_CONTROL_EVENTS: usize = 32;
        let mut peekable = StreamingResultExt::peekable(stream);
        let mut leading_control: Vec<Result<SSEEvent, CompletionError>> = Vec::new();
        while leading_control.len() < MAX_LEADING_CONTROL_EVENTS
            && matches!(peekable.peek().await, Some(Ok(event)) if event.chunk.is_none())
        {
            if let Some(ev) = tokio_stream::StreamExt::next(&mut peekable).await {
                leading_control.push(ev);
            }
        }

        let err_status = match peekable.peek().await {
            Some(Err(CompletionError::HttpError { status_code, .. }))
                if Fleet::is_rotation_retryable_status_for(*status_code, is_e2ee_v4) =>
            {
                Some(*status_code)
            }
            _ => None,
        };

        let stream: StreamingResult = if leading_control.is_empty() {
            Box::pin(peekable)
        } else {
            Box::pin(futures_util::StreamExt::chain(
                futures_util::stream::iter(leading_control),
                peekable,
            ))
        };
        (err_status, stream)
    }

    #[cfg(test)]
    pub(super) async fn peek_first_payload_status(
        stream: StreamingResult,
    ) -> (Option<u16>, StreamingResult) {
        Self::peek_first_payload_status_for(stream, false).await
    }
}

/// Stream adapter that measures time-to-first-content-token for a backend
/// index and folds it into the per-index TTFT EMA.
///
/// It holds only a clone of the `backend_stats` Arc (not `&Fleet`), so the
/// measurement happens lazily as the client consumes the stream — after the
/// originating Fleet method has returned. The probe records exactly once, on
/// the first SSE event that carries parsed content (`event.chunk.is_some()`),
/// then becomes a transparent pass-through. No request/response content is
/// touched or logged — only a latency number bound to an index.
pub(super) struct TtftProbe<S> {
    inner: S,
    stats: Arc<std::sync::Mutex<Vec<fleet::BackendStat>>>,
    index: usize,
    /// Whether the TTFT feeds the steering EMA (`fleet::learns_ttft`).
    learn_ttft: bool,
    /// Send instant; `None` once the first content TTFT has been recorded.
    start: Option<std::time::Instant>,
    /// Keeps this backend counted as live until the stream completes or the
    /// caller drops it. `None` is used only by focused unit tests.
    _route_lease: Option<fleet::RouteLease>,
}

impl<S> TtftProbe<S> {
    pub(super) fn new(
        inner: S,
        stats: Arc<std::sync::Mutex<Vec<fleet::BackendStat>>>,
        index: usize,
        prompt_tokens: Option<u64>,
        start: std::time::Instant,
        route_lease: Option<fleet::RouteLease>,
    ) -> Self {
        Self {
            inner,
            stats,
            index,
            learn_ttft: fleet::learns_ttft(prompt_tokens),
            start: Some(start),
            _route_lease: route_lease,
        }
    }
}

impl<S> futures_util::Stream for TtftProbe<S>
where
    S: futures_util::Stream<Item = Result<SSEEvent, CompletionError>> + Unpin,
{
    type Item = Result<SSEEvent, CompletionError>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let polled = std::pin::Pin::new(&mut self.inner).poll_next(cx);
        if let std::task::Poll::Ready(Some(Ok(ref event))) = polled {
            // Only a content-bearing chunk counts as the first token; leading
            // control events (keepalives, blank separators) don't.
            if event.chunk.is_some() {
                if let Some(start) = self.start.take() {
                    let ttft_ms = start.elapsed().as_millis() as f64;
                    if self.learn_ttft {
                        let index = self.index;
                        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(s) = stats.get_mut(index) {
                            fleet::update_ema(s, ttft_ms);
                        }
                    }
                }
            }
        } else if matches!(polled, std::task::Poll::Ready(None)) {
            self._route_lease.take();
        }
        polled
    }
}
