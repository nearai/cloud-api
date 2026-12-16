//! `POST /v1/check_api_key`: the verdict of the platform, as the gateways in front of the
//! service read it.

use crate::cp::key;
use crate::stack::Stack;
use serde_json::{json, Value};

fn check(stack: &Stack, bearer: Option<&str>) -> axum_test::TestRequest {
    let request = stack.server.post("/v1/check_api_key");
    match bearer {
        Some(bearer) => request.add_header("Authorization", format!("Bearer {bearer}")),
        None => request,
    }
}

/// A valid key answers 200 with the identity the platform gave it, so a gateway does not have
/// to trust caller-supplied tenant headers.
#[tokio::test]
async fn a_valid_key_answers_with_the_organization_workspace_and_key_ids_of_the_platform() {
    let stack = Stack::start().await;
    let (api_key, grant) = stack.tenant("checked").await;

    let response = check(&stack, Some(&api_key)).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(body["valid"], true);
    assert_eq!(body["organization_id"], grant.organization_id.to_string());
    assert_eq!(body["workspace_id"], grant.workspace_id.to_string());
    assert_eq!(body["api_key_id"], grant.api_key_id.to_string());
}

#[tokio::test]
async fn an_unknown_key_a_missing_header_and_a_key_without_credit_get_their_refusals() {
    let stack = Stack::start().await;
    let unknown = key("unknown");
    stack.cp.reject_key(&unknown).await;
    let broke = key("broke");
    stack.cp.refuse_credit_on_key_check(&broke).await;

    assert_eq!(check(&stack, Some(&unknown)).await.status_code(), 401);
    assert_eq!(check(&stack, None).await.status_code(), 401);
    let response = check(&stack, Some(&broke)).await;
    assert_eq!(response.status_code(), 402, "{}", response.text());
    assert_eq!(response.json::<Value>()["error"]["type"], "no_credits");
}

/// A gateway validates the caller's key once per request, so key checks arrive at the
/// caller's full request rate. A burst above the per-key inference limit keeps answering 200,
/// the checks do not spend the key's inference allowance, and an exhausted inference
/// allowance does not block key checks either.
#[tokio::test]
async fn key_checks_are_not_counted_against_the_per_key_inference_limit() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("burst").await;
    let limit = api::middleware::rate_limit::DEFAULT_API_KEY_RATE_LIMIT;

    for attempt in 1..=limit + 1 {
        let response = check(&stack, Some(&api_key)).await;
        assert_eq!(
            response.status_code(),
            200,
            "key check {attempt} must not be rate limited (per-key limit {limit}/min)"
        );
    }

    // A body with a model but no messages is admitted, counted by the limiter and refused by
    // the handler with 400, so no provider call is needed to spend the bucket.
    let inference = || {
        stack.chat(
            &api_key,
            json!({"model": crate::common::E2E_QWEN_MODEL_NAME}),
        )
    };
    assert_eq!(
        inference().await.status_code(),
        400,
        "inference request 1 is admitted: the key checks did not spend the bucket"
    );
    let mut first_429 = None;
    for attempt in 2..=2 * limit {
        let response = inference().await;
        match response.status_code().as_u16() {
            400 => {}
            429 => {
                assert_eq!(
                    response.json::<Value>()["error"]["type"],
                    "rate_limit_exceeded"
                );
                first_429 = Some(attempt);
                break;
            }
            other => panic!(
                "inference request {attempt}: status {other}: {}",
                response.text()
            ),
        }
    }
    let first_429 = first_429.expect("the per-key limit is enforced on inference");
    assert!(
        first_429 > limit,
        "inference request {first_429} was limited before the limit {limit}: key checks spent it"
    );

    assert_eq!(check(&stack, Some(&api_key)).await.status_code(), 200);
}
