//! The caps an admit answer puts on the route candidate a request is sent to.

use inference_providers::{ChatCompletionParams, CompletionError};
use serde_json::Value;
use std::{collections::HashMap, future::Future, time::Duration};

/// Lowers the cap in `value` to `cap` unless it is an integer at or below it, and says whether
/// it changed. A float, a string, or an integer past `i64` is not a cap an engine is known to
/// read the same way.
fn lower_to(value: &mut Value, cap: i64) -> bool {
    if value.as_i64().is_none_or(|current| current > cap) {
        *value = Value::from(cap);
        true
    } else {
        false
    }
}

/// Whether a request is one the engine reads as E2EE v4: its body is encrypted to the model key,
/// so the gateway cannot change it.
pub(crate) fn is_e2ee_v4(extra: &HashMap<String, Value>) -> bool {
    extra
        .get(crate::common::encryption_headers::ENCRYPTION_VERSION)
        .and_then(Value::as_str)
        .is_some_and(|version| version.trim() == "4")
}

/// The output caps a request carries: `max_tokens` and `max_completion_tokens` as typed fields,
/// and `max_completion_tokens` in `extra` for routes whose request type does not read it (it
/// is forwarded to the engine as is).
struct OutputCaps {
    completion: Option<i64>,
    legacy: Option<i64>,
    carried: Option<Value>,
}

impl OutputCaps {
    /// Lowers the caps to `cap`, or sets `max_tokens` when the request has none, and says
    /// whether anything changed. A null `max_completion_tokens` in `extra` is dropped when a cap
    /// applies, so the body never has it next to the typed field.
    fn lower_to(&mut self, cap: i64) -> bool {
        let mut changed = match (self.completion, self.legacy) {
            (None, None) => {
                self.legacy = Some(cap);
                true
            }
            (completion, legacy) => {
                self.completion = completion.map(|value| value.min(cap));
                self.legacy = legacy.map(|value| value.min(cap));
                self.completion != completion || self.legacy != legacy
            }
        };
        match &mut self.carried {
            Some(carried) if carried.is_null() => {
                self.carried = None;
                changed = true;
            }
            Some(carried) => changed |= lower_to(carried, cap),
            None => {}
        }
        changed
    }
}

/// The caps of a route candidate as a number, `None` when it has none.
fn cap_of(cap: Option<u32>) -> Option<i64> {
    cap.map(i64::from)
}

/// Whether a route cap of `cap` would change a request carrying these output caps. Always
/// `false` for E2EE v4 (see [`cap_attempt_output`]).
pub(crate) fn output_cap_changes(
    cap: Option<u32>,
    max_completion_tokens: Option<i64>,
    max_tokens: Option<i64>,
    extra: &HashMap<String, Value>,
) -> bool {
    let Some(cap) = cap_of(cap) else {
        return false;
    };
    if is_e2ee_v4(extra) {
        return false;
    }
    OutputCaps {
        completion: max_completion_tokens,
        legacy: max_tokens,
        carried: extra.get("max_completion_tokens").cloned(),
    }
    .lower_to(cap)
}

/// Lowers the output cap the request carries to `cap`, or sets it when the request has none,
/// and says whether the request changed. The routes put the client's cap in `max_tokens`;
/// `max_completion_tokens` is capped too when something set it, as a typed field or, on routes
/// whose request type does not read it, in `extra`. The copy of the request a protocol
/// adapter rebuilds its body from (`original_request`) is capped the same way.
fn cap_output_tokens(params: &mut ChatCompletionParams, cap: Option<u32>) -> bool {
    let Some(cap) = cap_of(cap) else {
        return false;
    };
    let mut caps = OutputCaps {
        completion: params.max_completion_tokens,
        legacy: params.max_tokens,
        carried: params.extra.remove("max_completion_tokens"),
    };
    let changed = caps.lower_to(cap);
    params.max_completion_tokens = caps.completion;
    params.max_tokens = caps.legacy;
    if let Some(carried) = caps.carried {
        params
            .extra
            .insert("max_completion_tokens".to_string(), carried);
    }
    if let Some(original) = params
        .original_request
        .as_mut()
        .and_then(Value::as_object_mut)
    {
        let mut present = false;
        for field in ["max_completion_tokens", "max_tokens"] {
            if let Some(value) = original.get_mut(field).filter(|value| !value.is_null()) {
                present = true;
                lower_to(value, cap);
            }
        }
        if !present {
            original.insert("max_tokens".to_string(), Value::from(cap));
        }
    }
    changed
}

/// Applies the output cap of the route candidate an attempt goes to.
///
/// A request the cap changes is sent as the capped parameters, not as the caller's bytes
/// (`raw_body`); the request is then one the gateway changed, which the route signs itself
/// (see `AdmittedRoute::changes_output_cap`). A request that is not changed keeps its bytes.
///
/// E2EE v4 is exempt: its body is encrypted to the model key and cannot be changed here, so it
/// is forwarded as the caller sent it, whatever the cap (the route's timeout still applies).
pub(super) fn cap_attempt_output(params: &mut ChatCompletionParams, cap: Option<u32>) {
    if is_e2ee_v4(&params.extra) {
        return;
    }
    if cap_output_tokens(params, cap) {
        params.raw_body = None;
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
