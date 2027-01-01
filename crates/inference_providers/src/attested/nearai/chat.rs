//! Chat completion dispatch, streaming and non-streaming.

use super::ephemeral;
use super::fleet::Fleet;
use super::headers_errors::{
    classify_upstream_http_error, format_error_chain, is_reqwest_pre_execution_connect_error,
    PreparedChatPayload,
};
use super::send::TtftProbe;
use super::upstream_headers;
use crate::{
    sse_parser::new_sse_parser, ChatCompletionParams, ChatCompletionResponse,
    ChatCompletionResponseWithBytes, CompletionError, StreamingResult,
};
use reqwest::header::HeaderValue;
use std::time::Duration;

impl Fleet {
    /// Performs a streaming chat completion request
    #[expect(
        clippy::too_many_lines,
        reason = "payload setup, backend selection and rejection failover for a stream"
    )]
    pub(super) async fn stream_chat(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        let mut streaming_params = params;
        let raw_body = streaming_params.raw_body.take();
        let cache_salt_header = streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // Ensure streaming and token usage are enabled on the legacy serialized
        // payload (used for un-upgraded backends or gateway-mutated bodies).
        // #666: self-hosted vLLM serves a verbatim copy of `ChatMessage.content`,
        // so drop Anthropic prompt-caching breakpoints before routing and
        // serialization.
        crate::strip_cache_control(&mut streaming_params.messages);
        streaming_params.set_stream_fields(Some(true));

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut streaming_params);
        streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: true,
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let started = std::time::Instant::now();
            let (response, index, lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout: self.config.control_timeout(),
                        streaming: true,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            self.pending_ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_hash.clone(), algorithm);
            if let Some(index) = index {
                self.pending_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(request_hash, index as u64);
            }
            let stream = crate::new_v4_sse_parser(response.bytes_stream(), true);
            return Ok(match index {
                Some(index) => Box::pin(TtftProbe::new(
                    stream,
                    self.backend_stats.clone(),
                    index,
                    payload.params.routing.prompt_tokens,
                    started,
                    lease,
                )),
                None => Box::pin(stream),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve a backend rotation index: deterministic prefix affinity keeps
        // initial requests cache-hot, established conversations stay on a
        // stable home, and TTFT steering excludes pathological backends.
        // `None` means rotation is unavailable (cold-start before discovery's
        // first count, or a non-rotation URL like `localhost`) - serve via the
        // canonical fallback path (no index, no per-backend measurement) so
        // those paths keep working unchanged.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = self
                    .send_streaming_chat_request(
                        &url,
                        attempt_headers,
                        attempt_body,
                        Some(&self.fallback_client),
                    )
                    .await?;
                self.observe_fallback_inference_response(&response);
                let sse_stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                return Ok(sse_stream);
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // The index client maintains a persistent H2 connection to a verified
        // backend (`<canonical>-i<index>.<base>`) via L4 passthrough -> prefix
        // cache hits. Index clients are lazily filled: on first use, inline
        // verification connects to the index's backend, verifies attestation,
        // and pins the client.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;
        let (primary_headers, primary_body) = payload.headers_and_body(primary_verbatim)?;
        // Capture the send instant for the per-backend TTFT measurement.
        let started = std::time::Instant::now();
        let primary_send = match self
            .send_streaming_chat_request(
                &url,
                primary_headers,
                primary_body,
                Some(&verified.client),
            )
            .await
        {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                Ok(r)
            }
            Err(orig_err)
                if if is_v4 {
                    Fleet::is_v4_pre_execution_connect_error(&orig_err)
                } else {
                    Fleet::is_connection_error(&orig_err)
                } =>
            {
                // Connection dropped or fingerprint mismatch on reconnect:
                // clear the index client and re-verify with a fresh attestation.
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (retry_headers, retry_body) = payload.headers_and_body(retry_verbatim)?;
                let retry_res = match self
                    .send_streaming_chat_request(
                        &url,
                        retry_headers,
                        retry_body,
                        Some(&fresh.client),
                    )
                    .await
                {
                    Err(CompletionError::E2eeReplay(_)) => Err(orig_err),
                    other => other,
                };
                if let Ok(ref r) = retry_res {
                    self.observe_index_inference_response(index, r);
                }
                retry_res
            }
            Err(e) => Err(e),
        };

        // Decision tree before exposing the stream:
        //   - HTTP-level retryable rejection (5xx/429, or 429/503 for v4): walk
        //     the other matching backend indices ordered by EMA.
        //   - HTTP 200 + first SSE chunk is a retryable error frame: walk
        //     matching siblings. A v4 first-frame `encrypted_abort` is returned
        //     directly to the caller because execution may already have started.
        //   - Otherwise: record the index, wrap the stream in a TTFT probe, and
        //     return it as the live stream.
        match primary_send {
            Ok(response) => {
                let stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                let (first_err_status, stream) =
                    Self::peek_first_payload_status_for(stream, is_v4).await;
                if let Some(status_code) = first_err_status {
                    drop(stream);
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        CompletionError::HttpError {
                            status_code,
                            message: "Upstream stream emitted an error event".to_string(),
                            is_external: false,
                        },
                    )
                    .await
                } else {
                    self.pending_rotation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(request_hash, index as u64);
                    let probed: StreamingResult = Box::pin(TtftProbe::new(
                        stream,
                        self.backend_stats.clone(),
                        index,
                        payload.params.routing.prompt_tokens,
                        started,
                        Some(route_lease),
                    ));
                    Ok(probed)
                }
            }
            Err(canonical_err) => match &canonical_err {
                CompletionError::HttpError { status_code, .. }
                    if Fleet::is_rotation_retryable_status_for(*status_code, is_v4) =>
                {
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        canonical_err,
                    )
                    .await
                }
                _ => Err(canonical_err),
            },
        }
    }

    /// Performs a chat completion request
    #[expect(
        clippy::too_many_lines,
        reason = "payload setup, reconnect and response checks for a non-streaming call"
    )]
    pub(super) async fn complete_chat(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        let mut non_streaming_params = params;
        let raw_body = non_streaming_params.raw_body.take();
        let cache_salt_header = non_streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // #666: drop Anthropic prompt-caching breakpoints before forwarding to
        // self-hosted vLLM (see the streaming path for the rationale).
        crate::strip_cache_control(&mut non_streaming_params.messages);

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut non_streaming_params);
        non_streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            non_streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut non_streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut non_streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: non_streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: false,
        };

        let timeout_secs = self.config.completion_timeout_seconds.max(0) as u64;
        let timeout = Duration::from_secs(timeout_secs);

        // Distinguish timeout from other transport errors so the pool can refuse
        // to retry timeouts (a re-send hits the same model with the same prompt).
        // Connect-level timeouts are excluded: those usually indicate transient
        // network blips and are worth retrying via the index-clear path below.
        let map_send_err = |e: reqwest::Error| -> CompletionError {
            if e.is_timeout() && !e.is_connect() {
                CompletionError::Timeout {
                    operation: "chat_completion".to_string(),
                    timeout_seconds: timeout_secs,
                }
            } else {
                CompletionError::CompletionError(format_error_chain(&e))
            }
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let (response, index, _lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout,
                        streaming: false,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
            let response = crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?;
            self.ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(response.id.clone(), algorithm);
            if let Some(index) = index {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(response.id.clone(), index as u64);
            }
            return Ok(ChatCompletionResponseWithBytes {
                response,
                raw_bytes,
                serving: crate::ServingProvider::of(self),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve the backend rotation index (deterministic first-turn prefix
        // affinity, stable conversation homes, and latency steering). `None`
        // -> canonical fallback path (cold-start / non-rotation URL): one shot
        // via the non-pinned fallback client, no index recorded.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = attempt_body
                    .apply(self.fallback_client.post(&url).headers(attempt_headers))
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(map_send_err)?;
                self.observe_fallback_inference_response(&response);
                if !response.status().is_success() {
                    let status_code = response.status().as_u16();
                    let error_text = response
                        .text()
                        .await
                        .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                    return Err(classify_upstream_http_error(status_code, &error_text));
                }
                let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
                let chat_completion_response: ChatCompletionResponse = if is_v4 {
                    crate::parse_v4_chat_completion_response(&raw_bytes)
                        .map_err(CompletionError::InvalidResponse)?
                } else {
                    serde_json::from_slice(&raw_bytes).map_err(|e| {
                        CompletionError::CompletionError(format!("Failed to parse response: {e}"))
                    })?
                };
                return Ok(ChatCompletionResponseWithBytes {
                    response: chat_completion_response,
                    raw_bytes,
                    serving: crate::ServingProvider::of(self),
                });
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // Route to the index's verified client, posting at the index's rotation
        // SNI so completion + signature land on the same backend.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;

        let send = |target: &crate::VerifiedBackendClient, supports_verbatim: bool| {
            let (hdrs, body) = payload.headers_and_body(supports_verbatim)?;
            Ok::<_, CompletionError>(
                body.apply(target.client.post(&url).headers(hdrs))
                    .timeout(timeout)
                    .send(),
            )
        };

        let mut reconnect_orig_err: Option<CompletionError> = None;
        let response = match send(&verified, primary_verbatim)?.await {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                r
            }
            // Connection dropped or fingerprint mismatch on reconnect: clear
            // the index client and re-verify with a fresh attestation. For
            // E2EE v4, restrict this retry strictly to pre-execution connect/TLS
            // failures and preserve `orig_err` if the retry collides with replay.
            Err(e)
                if if is_v4 {
                    is_reqwest_pre_execution_connect_error(&e)
                } else {
                    (!e.is_timeout() || e.is_connect())
                        && (e.is_connect()
                            || e.to_string()
                                .contains("does not match any attested fingerprint")
                            || e.to_string().contains("error sending request"))
                } =>
            {
                reconnect_orig_err = Some(map_send_err(e));
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let r = send(&fresh, retry_verbatim)?.await.map_err(map_send_err)?;
                self.observe_index_inference_response(index, &r);
                r
            }
            Err(e) => return Err(map_send_err(e)),
        };

        if !response.status().is_success() {
            let status = response.status();
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            let canonical_err = classify_upstream_http_error(status_code, &error_text);
            if matches!(canonical_err, CompletionError::E2eeReplay(_)) {
                if let Some(orig) = reconnect_orig_err {
                    return Err(orig);
                }
            }
            if Fleet::is_rotation_retryable_status_for(status_code, is_v4) {
                drop(route_lease);
                return self
                    .try_chat_completion_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        timeout,
                        canonical_err,
                    )
                    .await;
            }
            return Err(canonical_err);
        }

        // Get the raw bytes first for exact hash verification
        let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();

        // Parse the response from the raw bytes
        let chat_completion_response: ChatCompletionResponse = if is_v4 {
            crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(|e| {
                CompletionError::CompletionError(format!("Failed to parse response: {e}"))
            })?
        };

        // Store the effective backend index for signature fetching.
        // For non-streaming, we know the chat_id immediately.
        let chat_id = chat_completion_response.id.clone();
        self.signature_rotation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(chat_id, index as u64);

        Ok(ChatCompletionResponseWithBytes {
            response: chat_completion_response,
            raw_bytes,
            serving: crate::ServingProvider::of(self),
        })
    }
}
