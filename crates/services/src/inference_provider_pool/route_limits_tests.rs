use super::super::InferenceProviderPool;
use super::*;
use crate::test_utils::with_test_budget;
use crate::usage_sink::test_support::{facts, install_sink};
use crate::usage_sink::{request_usage, with_request_usage};
use inference_providers::mock::MockProvider;
use inference_providers::responses_raw::ResponsesRawResponse;
use inference_providers::ProviderTier;
use serde_json::json;
use std::sync::Arc;

/// The bound ends an attempt of any call with that call's own timeout error.
#[tokio::test(start_paused = true)]
async fn a_bound_ends_an_attempt_with_the_error_of_its_call() {
    let ended = bound_attempt(
        Some(1_500),
        |seconds| format!("timed out after {seconds}s"),
        std::future::pending::<Result<(), String>>(),
    )
    .await;
    assert_eq!(ended, Err("timed out after 2s".to_string()));
    let unbound = bound_attempt(None, |_| String::new(), async { Ok::<_, String>(1) }).await;
    assert_eq!(unbound, Ok(1));
}

/// A native request of the admitted route: its candidate (the fourth, the mock being an
/// external provider) carries `limits`.
fn route_with(
    limits: cloud_platform_events::admit::RouteLimits,
) -> std::sync::Arc<crate::usage_sink::RequestUsage> {
    let mut admission = facts(4, 0, cloud_platform_events::registry::Tier::Headroom);
    admission.allowed.route[3].limits = limits;
    request_usage(admission).expect("a destination is installed")
}

fn empty_anthropic_response() -> inference_providers::AnthropicRawResponse {
    inference_providers::AnthropicRawResponse {
        status: reqwest::StatusCode::OK,
        headers: Default::default(),
        body: Box::pin(futures::stream::empty()),
    }
}

fn anthropic_request(max_tokens: i64) -> inference_providers::AnthropicRawRequest {
    inference_providers::AnthropicRawRequest {
        endpoint: inference_providers::AnthropicRawEndpoint::Messages,
        beta: false,
        body: json!({"max_tokens": max_tokens, "messages": []}),
        headers: Default::default(),
    }
}

/// A native Responses or Anthropic attempt that a provider holds ends at the candidate's
/// timeout with the call's own timeout error.
#[tokio::test]
async fn a_native_attempt_past_the_candidates_timeout_ends() {
    let installed = install_sink(1);
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::NonAttested)
            .with_responses_handler(|_| ResponsesRawResponse {
                status: reqwest::StatusCode::OK,
                headers: Default::default(),
                body: Box::pin(futures::stream::empty()),
            })
            .with_anthropic_raw_handler(|_| empty_anthropic_response()),
    );
    provider
        .set_operation_gate(Some(Arc::new(tokio::sync::Semaphore::new(0))))
        .await;
    let pool = InferenceProviderPool::new(None, Default::default());
    pool.register_provider("native/held".into(), provider).await;
    let usage = route_with(cloud_platform_events::admit::RouteLimits {
        max_tokens: None,
        timeout_ms: Some(50),
    });

    let responses = with_request_usage(
        Some(usage.clone()),
        with_test_budget(pool.responses_raw("native/held", json!({"store": false}), true)),
    )
    .await;
    assert!(
        matches!(
            responses,
            Err(CompletionError::Timeout {
                timeout_seconds: 1,
                ..
            })
        ),
        "{:?}",
        responses.err()
    );
    let anthropic = with_request_usage(
        Some(usage),
        with_test_budget(pool.anthropic_raw("native/held", anthropic_request(5))),
    )
    .await;
    assert!(
        matches!(anthropic, Err(inference_providers::AnthropicRawError::Transport(ref message))
            if *message == timeout_message(1)),
        "{:?}",
        anthropic.err()
    );
    drop(installed);
}
