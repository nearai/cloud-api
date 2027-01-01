//! Signature fetch from the backend that served a completion.

use super::fleet::Fleet;
use super::headers_errors::{
    completion_error_kind, format_error_chain, insert_tracing_context_headers,
};
use crate::InferenceProvider;
use crate::{ChatSignature, CompletionError};
use reqwest::Client;
use std::time::Duration;

/// Backoff schedule for retrying a signature fetch that returned 404 on every
/// reachable backend. The backend signs in a background task that finalizes
/// *after* the final stream chunk, then caches the signature; cloud-api fetches
/// in the hot path the instant the stream ends, so an initial 404 ("Chat id not
/// found or expired") is usually a race — the signature lands a few ms later —
/// not a permanent miss.
///
/// Index = number of attempts already completed (0 = wait before the 2nd
/// attempt). The array length bounds retries to `len + 1` total attempts, and
/// the sum (350ms) caps the extra hot-path latency well under the caller's 5s
/// FINALIZE_TIMEOUT. Non-404 statuses and transport errors are definitive and
/// never reach this path.
pub(super) const SIGNATURE_FETCH_BACKOFFS_MS: [u64; 2] = [100, 250];

/// Backoff to wait before the next signature-fetch retry, or `None` once
/// retries are exhausted. See [`SIGNATURE_FETCH_BACKOFFS_MS`].
pub(super) fn signature_fetch_backoff(completed_attempts: usize) -> Option<Duration> {
    SIGNATURE_FETCH_BACKOFFS_MS
        .get(completed_attempts)
        .map(|ms| Duration::from_millis(*ms))
}

/// Which connection a signature fetch uses.
pub(super) enum SignatureConnection {
    /// The pooled, verified client of the chat's pinned index.
    Pooled,
    /// A new verified client for the given backend index.
    New { index: u64, client: Client },
}

/// A failed signature request: a timeout is [`CompletionError::Timeout`], any
/// other transport failure is [`CompletionError::CompletionError`].
fn signature_transport_error(
    error: &reqwest::Error,
    operation: &str,
    timeout: Duration,
) -> CompletionError {
    if error.is_timeout() {
        return CompletionError::Timeout {
            operation: operation.to_string(),
            timeout_seconds: timeout.as_secs(),
        };
    }
    CompletionError::CompletionError(format!(
        "{operation} transport error: {}",
        format_error_chain(error)
    ))
}

impl Fleet {
    /// Fetch a chat signature from the backend that produced it. `Pooled`
    /// reuses the warm verified index client; `New` opens one new verified
    /// connection to the given index and leaves the pooled client alone.
    #[expect(
        clippy::too_many_lines,
        reason = "target selection and the retry loop for a signature not yet written"
    )]
    pub(super) async fn fetch_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
        connection: &SignatureConnection,
    ) -> Result<ChatSignature, CompletionError> {
        let signing_algo = signing_algo.unwrap_or_else(|| "ecdsa".to_string());
        let encoded_chat_id = urlencoding::encode(chat_id);
        let path_and_query = format!("/v1/signature/{encoded_chat_id}?signing_algo={signing_algo}");
        let canonical_url = format!("{}{}", self.config.base_url, path_and_query);
        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        insert_tracing_context_headers(&mut headers);
        let timeout = self.config.control_timeout();

        // Resolve the backend-index target once; it's stable across retries.
        // Every index-routed completion records `signature_rotation[chat_id] =
        // index`, so the signature lives on that *specific* backend. We reuse
        // the warm, pooled, attestation-verified index client — the same
        // connection that served the completion — to fetch it. Only chats with
        // no pin (the count==0 canonical path) fall back to the general LB
        // client.
        let rotation_index = match connection {
            SignatureConnection::Pooled => self.chat_signature_backend_index(chat_id),
            SignatureConnection::New { index, .. } => Some(*index),
        };
        let rotation_target = if let Some(index) = rotation_index {
            match self.rotation_url(index, "") {
                None if matches!(connection, SignatureConnection::New { .. }) => {
                    return Err(CompletionError::InvalidResponse(
                        "backend index has no rotation URL".to_string(),
                    ));
                }
                Some(base) => {
                    let url = format!("{}{}", base.trim_end_matches('/'), path_and_query);
                    // Reuse the pooled, verified index client (same warm
                    // connection as the completion). Lazy-create + verify it if
                    // it was cleared (e.g. a count change reset the slot).
                    let client = match connection {
                        SignatureConnection::Pooled => self
                            .get_or_verify_index_client(index as usize)
                            .await
                            .map(|verified| verified.client),
                        SignatureConnection::New { client, .. } => Ok(client.clone()),
                    };
                    match client {
                        Ok(client) => Some((index, url, client)),
                        Err(e) => {
                            tracing::debug!(
                                index,
                                error_kind = completion_error_kind(&e),
                                "Signature index client unavailable"
                            );
                            None
                        }
                    }
                }
                None => None,
            }
        } else {
            None
        };

        // No pin → walk the general-purpose LB client (count==0 canonical path).
        let clients_to_try: Vec<&Client> = vec![&self.client];

        // The backend signs in a background task that finalizes *after* the
        // final stream chunk, then caches the signature. cloud-api fetches in
        // the hot path the instant the stream ends, so a 404 on every reachable
        // backend is usually a signing race (the signature lands a few ms
        // later), not a permanent miss. Retry the whole fetch with a short,
        // bounded backoff. Only a 404 is retried: a non-404 status is
        // definitive, and a transport error is definitive on the pinned index
        // backend or once it reaches the general client.
        //
        // Latency bound: the backoffs add at most their sum (~350ms), but each
        // request also keeps its own `control_timeout`, so a slow (not fast-404)
        // backend can still take longer per attempt. The overall fetch is
        // ultimately bounded by the caller's hot-path FINALIZE_TIMEOUT, which
        // cancels the whole store if it runs long.
        let mut last_error: Option<CompletionError> = None;
        for attempt in 0..=SIGNATURE_FETCH_BACKOFFS_MS.len() {
            // For an index-pinned chat the signature was produced on that
            // *specific* backend, so its response is the ONLY authoritative one:
            // the general client can't have the signature, and probing it risks
            // a non-authoritative 5xx/transport error suppressing a retryable
            // index 404 (the signature would then be lost). So when an index pin
            // exists we talk only to it — a 404 is the signing-race signal
            // (retry), and any non-404 status or transport error (e.g. a TLS
            // SPKI/attestation mismatch) is definitive and fails fast. Without a
            // pin we walk the general client and treat an all-404 sweep as the
            // race signal.
            let retryable;
            if let Some((index, rotation_url, client)) = &rotation_target {
                let index = *index;
                match client
                    .get(rotation_url.as_str())
                    .headers(headers.clone())
                    .timeout(timeout)
                    .send()
                    .await
                {
                    Ok(response) if response.status().is_success() => {
                        return response
                            .json()
                            .await
                            .map_err(|e| CompletionError::InvalidResponse(format_error_chain(&e)));
                    }
                    Ok(response) => {
                        let status = response.status().as_u16();
                        let error_text = response
                            .text()
                            .await
                            .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                        last_error = Some(CompletionError::HttpError {
                            status_code: status,
                            message: format!("Rotation-SNI signature fetch failed: {error_text}"),
                            is_external: false,
                        });
                        // 404 == signing race on the authoritative backend.
                        retryable = status == 404;
                        tracing::debug!(
                            index,
                            status,
                            "Rotation-SNI signature fetch did not return 2xx"
                        );
                    }
                    Err(e) => {
                        last_error = Some(signature_transport_error(
                            &e,
                            "Rotation-SNI signature fetch",
                            timeout,
                        ));
                        retryable = false;
                        tracing::debug!(
                            index,
                            error_kind = "transport",
                            is_timeout = e.is_timeout(),
                            is_connect = e.is_connect(),
                            "Rotation-SNI signature fetch errored"
                        );
                    }
                }
            } else {
                // Bucket client, then general LB client.
                let client_count = clients_to_try.len();
                let mut all_clients_404 = false;
                for (idx, &client) in clients_to_try.iter().enumerate() {
                    let response = match client
                        .get(&canonical_url)
                        .headers(headers.clone())
                        .timeout(timeout)
                        .send()
                        .await
                    {
                        Ok(response) => response,
                        // A transport error on a non-final client (e.g. a stale
                        // bucket connection to a dead backend) shouldn't abort
                        // the whole fetch — fall through to the next client.
                        // Only the last client's transport error is fatal, and
                        // transport errors never arm the 404 retry.
                        Err(e) => {
                            let error = signature_transport_error(&e, "Signature fetch", timeout);
                            if idx + 1 < client_count {
                                tracing::debug!(
                                    error_kind = "transport",
                                    is_timeout = e.is_timeout(),
                                    is_connect = e.is_connect(),
                                    "Signature fetch transport error; trying next client"
                                );
                                last_error = Some(error);
                                continue;
                            }
                            return Err(error);
                        }
                    };

                    if response.status().is_success() {
                        let signature = response.json().await.map_err(|e| {
                            CompletionError::InvalidResponse(format_error_chain(&e))
                        })?;
                        return Ok(signature);
                    }

                    let status = response.status().as_u16();
                    let error_text = response
                        .text()
                        .await
                        .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                    last_error = Some(CompletionError::HttpError {
                        status_code: status,
                        message: format!("Signature fetch failed: {error_text}"),
                        is_external: false,
                    });

                    // 404 == signature not present on this backend; try the next
                    // client. Any other status is definitive.
                    if status == 404 {
                        all_clients_404 = true;
                    } else {
                        all_clients_404 = false;
                        break;
                    }
                }
                retryable = all_clients_404;
            }

            // A 404 (signing race) is the only retryable outcome. Back off and
            // re-fetch — unless retries are exhausted or the failure was
            // definitive.
            if retryable {
                if let Some(backoff) = signature_fetch_backoff(attempt) {
                    tracing::debug!(
                        attempt = attempt + 1,
                        "Signature not yet present on backend (404); retrying after backoff"
                    );
                    tokio::time::sleep(backoff).await;
                    continue;
                }
            }
            break;
        }

        Err(last_error.unwrap_or_else(|| {
            CompletionError::CompletionError("Signature fetch failed".to_string())
        }))
    }
}
