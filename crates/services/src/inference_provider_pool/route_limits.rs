//! The caps an admit answer puts on the route candidate a request is sent to.

use inference_providers::{ChatCompletionParams, CompletionError};
use std::{future::Future, time::Duration};

/// Lowers the output cap the request carries to `cap`, or sets it when the request has none.
/// The routes put the client's cap in `max_tokens`; `max_completion_tokens` is capped too when
/// something set it.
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
}

/// Runs one provider attempt, ending it as a timeout when it takes longer than `timeout_ms`.
pub(super) async fn bound_attempt<T>(
    timeout_ms: Option<u32>,
    operation: &str,
    attempt: impl Future<Output = Result<T, CompletionError>>,
) -> Result<T, CompletionError> {
    let Some(timeout_ms) = timeout_ms else {
        return attempt.await;
    };
    match tokio::time::timeout(Duration::from_millis(u64::from(timeout_ms)), attempt).await {
        Ok(result) => result,
        Err(_) => Err(CompletionError::Timeout {
            operation: operation.to_string(),
            timeout_seconds: u64::from(timeout_ms).div_ceil(1000),
        }),
    }
}
