//! The caps an admit answer puts on the route candidate a request is sent to.

use inference_providers::{ChatCompletionParams, CompletionError};
use serde_json::Value;
use std::{future::Future, time::Duration};

/// Lowers the cap in `value` to `cap` unless it is an integer at or below it. A float, a
/// string, or an integer past `i64` is not a cap an engine is known to read the same way.
fn lower_to(value: &mut Value, cap: i64) {
    if value.as_i64().is_none_or(|current| current > cap) {
        *value = Value::from(cap);
    }
}

/// Lowers the output cap the request carries to `cap`, or sets it when the request has none.
/// The routes put the client's cap in `max_tokens`; `max_completion_tokens` is capped too when
/// something set it, as a typed field or, on routes whose request type does not read it, in
/// `extra`, which is forwarded to the engine.
pub(super) fn cap_output_tokens(params: &mut ChatCompletionParams, cap: Option<u32>) {
    let Some(cap) = cap.map(i64::from) else {
        return;
    };
    match (params.max_completion_tokens, params.max_tokens) {
        (None, None) => params.max_tokens = Some(cap),
        (completion, legacy) => {
            params.max_completion_tokens = completion.map(|value| value.min(cap));
            params.max_tokens = legacy.map(|value| value.min(cap));
        }
    }
    if let Some(carried) = params.extra.get_mut("max_completion_tokens") {
        if !carried.is_null() {
            lower_to(carried, cap);
        }
    }
}

/// Lowers (or sets) the output cap `field` of a body forwarded as is (native Responses and
/// Anthropic Messages).
pub(super) fn cap_body_field(body: &mut Value, field: &str, cap: Option<u32>) {
    let (Some(cap), Some(object)) = (cap.map(i64::from), body.as_object_mut()) else {
        return;
    };
    let carried = object.entry(field).or_insert(Value::Null);
    lower_to(carried, cap);
}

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
