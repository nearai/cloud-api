//! The caps of the route candidate a request is sent to (`RouteCandidate.limits`): the output
//! cap is the stricter of the candidate's and the request's, and a provider attempt that runs
//! past the candidate's `timeout_ms` ends as the provider's own timeout error does.

use crate::admit::route;
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, GrantFixture};
use crate::stack::Stack;
use cloud_platform_events::admit::RouteLimits;
use inference_providers::mock::ResponseTemplate;
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::future::IntoFuture;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

/// Mounts a key whose route candidates all carry `limits`.
async fn tenant_with_limits(stack: &Stack, label: &str, limits: RouteLimits) -> String {
    let api_key = key(label);
    let grant = GrantFixture::tenant();
    let mut admitted = grant.admitted();
    admitted.route = route(admitted.route.len() as u32)
        .into_iter()
        .map(|mut candidate| {
            candidate.limits = limits;
            candidate
        })
        .collect();
    stack.cp.grant_admitted(&api_key, &grant, admitted).await;
    api_key
}

fn body(stream: bool, requested: Option<i64>) -> Value {
    let mut body = json!({"model": MODEL, "stream": stream,
        "messages": [{"role": "user", "content": "synthetic test"}]});
    if let Some(requested) = requested {
        body["max_tokens"] = json!(requested);
    }
    body
}

/// The output cap the provider received for a request that asks `requested`, on a route whose
/// candidates allow `candidate_cap`; both the streamed and the whole-body path.
async fn sent_caps(
    stack: &Stack,
    label: &str,
    candidate_cap: Option<u32>,
    requested: Option<i64>,
) -> Vec<Option<i64>> {
    let api_key = tenant_with_limits(
        stack,
        label,
        RouteLimits {
            max_tokens: candidate_cap,
            timeout_ms: None,
        },
    )
    .await;
    let mut seen = Vec::new();
    for stream in [false, true] {
        let response = stack.chat(&api_key, body(stream, requested)).await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
        let params = stack.provider.last_chat_params().await.expect("a call");
        assert_eq!(params.max_completion_tokens, None);
        seen.push(params.max_tokens);
    }
    seen
}

#[tokio::test]
async fn a_candidate_cap_below_the_requests_lowers_it() {
    let stack = Stack::start().await;
    assert_eq!(
        sent_caps(&stack, "a", Some(10), Some(100)).await,
        [Some(10), Some(10)]
    );
}

#[tokio::test]
async fn a_request_with_no_cap_gets_the_candidates() {
    let stack = Stack::start().await;
    assert_eq!(
        sent_caps(&stack, "b", Some(10), None).await,
        [Some(10), Some(10)]
    );
}

#[tokio::test]
async fn a_request_cap_below_the_candidates_is_kept() {
    let stack = Stack::start().await;
    assert_eq!(
        sent_caps(&stack, "c", Some(10), Some(5)).await,
        [Some(5), Some(5)]
    );
}

#[tokio::test]
async fn a_candidate_with_no_cap_leaves_the_request_as_it_is() {
    let stack = Stack::start().await;
    assert_eq!(
        sent_caps(&stack, "d", None, Some(100)).await,
        [Some(100), Some(100)]
    );
    assert_eq!(sent_caps(&stack, "e", None, None).await, [None, None]);
}

#[tokio::test]
async fn an_attempt_past_the_candidates_timeout_ends_like_a_provider_timeout() {
    let stack = Stack::start().await;

    // What the provider's own timeout answers, and how many calls it takes.
    let (plain_key, _) = stack.tenant("provider-timeout").await;
    stack
        .provider
        .set_error_override(Some(CompletionError::Timeout {
            operation: "chat_completion".to_string(),
            timeout_seconds: 1,
        }))
        .await;
    let calls = stack.provider.chat_completion_call_count();
    let expected = stack.chat(&plain_key, body(false, None)).await;
    let expected_calls = stack.provider.chat_completion_call_count() - calls;
    assert_ne!(expected.status_code(), 200);
    stack.provider.set_error_override(None).await;

    // The provider holds every call and nothing releases it; the candidate's timeout ends it.
    let slow_key = tenant_with_limits(
        &stack,
        "slow",
        RouteLimits {
            max_tokens: None,
            timeout_ms: Some(100),
        },
    )
    .await;
    let gate = Arc::new(Semaphore::new(0));
    stack
        .provider
        .set_default_response(ResponseTemplate::new("never sent").with_completion_gate(gate))
        .await;
    let calls = stack.provider.chat_completion_call_count();
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        stack.chat(&slow_key, body(false, None)).into_future(),
    )
    .await
    .expect("the candidate's timeout ends the attempt");
    assert_eq!(response.status_code(), expected.status_code());
    assert_eq!(response.json::<Value>(), expected.json::<Value>());
    assert_eq!(
        stack.provider.chat_completion_call_count() - calls,
        expected_calls
    );
}
