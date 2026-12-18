//! The bound an admit answer puts on the route candidate a request is sent to.
//!
//! Output caps are not applied by the gateway: the platform refuses, at admit, a request whose
//! explicit `max_tokens` exceeds the candidate's cap, so the caller's bytes (and the provider
//! signature over them) are kept. E2EE v4 is not bounded by output caps.

use inference_providers::CompletionError;
use std::{future::Future, time::Duration};

/// The error of a provider attempt that ran past its bound, `timeout_seconds` rounded up.
pub(super) fn completion_timeout(operation: &str, timeout_seconds: u64) -> CompletionError {
    CompletionError::Timeout {
        operation: operation.to_string(),
        timeout_seconds,
    }
}

/// The message of a bound that ended an attempt of a call whose error type carries text.
pub(super) fn timeout_message(timeout_seconds: u64) -> String {
    format!("provider attempt timed out after {timeout_seconds}s")
}

/// Runs one provider attempt, ending it with `on_timeout` (given the bound in seconds, rounded
/// up) when it takes longer than `timeout_ms`; the attempt's future is dropped then.
///
/// What the bound covers is what the attempt resolves to: a whole response for a call that
/// returns one, and for a stream the establishing of the stream up to its first chunk (the
/// pool peeks it inside the attempt), not the chunks after it.
pub(super) async fn bound_attempt<T, E>(
    timeout_ms: Option<u32>,
    on_timeout: impl FnOnce(u64) -> E,
    attempt: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    let Some(timeout_ms) = timeout_ms else {
        return attempt.await;
    };
    match tokio::time::timeout(Duration::from_millis(u64::from(timeout_ms)), attempt).await {
        Ok(result) => result,
        Err(_) => Err(on_timeout(u64::from(timeout_ms).div_ceil(1000))),
    }
}

/// Releases what a provider keeps per request for a stream it handed back (see
/// `pin_chat_connection`) when the attempt is dropped before the pool takes the stream over,
/// as the bound of [`bound_attempt`] or a client that leaves does while the first chunk is
/// awaited. [`Self::disarm`] it once the stream is on its way to the caller.
pub(super) struct UnclaimedStream {
    provider: std::sync::Arc<super::InferenceProviderTrait>,
    request_hash: String,
    armed: bool,
}

impl UnclaimedStream {
    pub(super) fn new(
        provider: std::sync::Arc<super::InferenceProviderTrait>,
        request_hash: String,
    ) -> Self {
        Self {
            provider,
            request_hash,
            armed: true,
        }
    }

    /// Keep pending replica routing until the first usable ID, without buffering
    /// events. Dropping or exhausting the stream before that releases the guard.
    pub(super) fn track(
        self,
        stream: inference_providers::StreamingResult,
        pool: super::InferenceProviderPool,
    ) -> inference_providers::StreamingResult {
        use futures::StreamExt;
        use inference_providers::StreamChunk;

        // A delayed ID can arrive after the handler's task-local scope has ended.
        let usage = crate::usage_sink::current_request_usage();
        Box::pin(futures::stream::unfold(
            (stream, Some((self, pool, usage))),
            |(mut stream, mut pending)| async move {
                let event = stream.next().await?;
                let id = match &event {
                    Ok(event) => match &event.chunk {
                        Some(StreamChunk::Chat(chunk)) if !chunk.id.trim().is_empty() => {
                            Some(&chunk.id)
                        }
                        _ => None,
                    },
                    Err(_) => {
                        pending = None;
                        None
                    }
                };

                if let Some(id) = id {
                    if let Some((guard, pool, usage)) = pending.take() {
                        let mapping =
                            pool.store_chat_id_mapping(id.clone(), guard.provider.clone());
                        crate::usage_sink::with_request_usage(usage, mapping).await;

                        guard.provider.pin_chat_connection(&guard.request_hash, id);
                        guard.disarm();
                    }
                }

                Some((event, (stream, pending)))
            },
        ))
    }

    pub(super) fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for UnclaimedStream {
    fn drop(&mut self) {
        if self.armed {
            self.provider.pin_chat_connection(&self.request_hash, "");
        }
    }
}

#[cfg(test)]
#[path = "route_limits_tests.rs"]
mod tests;
