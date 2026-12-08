//! Key admission through cloud-platform: every verdict the platform can give and what
//! cloud-api does with it, with the inference provider never reached on a refusal.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, signed_completion_calls, GrantFixture};
use crate::stack::{Stack, StackOptions};
use serde_json::{json, Value};
use std::time::Duration;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

fn error_type(response: &axum_test::TestResponse) -> String {
    response.json::<Value>()["error"]["type"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

#[tokio::test]
async fn an_admitted_key_reaches_the_provider_with_the_platforms_identity() {
    let stack = Stack::start().await;
    let (api_key, grant) = stack.tenant("admitted").await;

    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // One admission call with the caller's own key, and the identity it returned is the
    // one usage is attributed to.
    assert_eq!(
        stack.cp.bearers("POST", "/v1/check_api_key").await,
        vec![api_key.clone()]
    );
    let usage = &stack.published(1).await[0]["usage"];
    assert_eq!(usage["organization_id"], grant.organization_id.to_string());
    assert_eq!(usage["workspace_id"], grant.workspace_id.to_string());
    assert_eq!(usage["api_key_id"], grant.api_key_id.to_string());
    stack
        .cp
        .assert_only_calls(0, &signed_completion_calls())
        .await;

    // Once the catalog is cached, a request costs the platform one admission call and the
    // write of its signatures.
    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&api_key, hello()).await.status_code(), 200);
    stack
        .cp
        .assert_calls_since(
            mark,
            &["POST /v1/check_api_key", "PUT /v1/internal/chat-signatures"],
        )
        .await;
}

#[tokio::test]
async fn a_revoked_or_unknown_key_is_401_and_no_provider_call_is_made() {
    let stack = Stack::start().await;
    let revoked = key("revoked");
    stack.cp.reject_key(&revoked).await;

    let response = stack.chat(&revoked, hello()).await;
    assert_eq!(response.status_code(), 401);
    assert_eq!(error_type(&response), "invalid_api_key");
    stack
        .cp
        .assert_calls_since(0, &["POST /v1/check_api_key"])
        .await;
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(
        stack.usage.sent().is_empty(),
        "a refused request records no usage"
    );
}

#[tokio::test]
async fn a_key_that_is_not_well_formed_never_reaches_the_platform() {
    let stack = Stack::start().await;
    let response = stack.chat("not-a-key", hello()).await;
    assert_eq!(response.status_code(), 401);
    assert!(stack
        .cp
        .requests()
        .await
        .iter()
        .all(|r| r.url.path() != "/v1/check_api_key"));

    let response = stack
        .server
        .post("/v1/chat/completions")
        .json(&hello())
        .await;
    assert_eq!(response.status_code(), 401, "no Authorization header");
}

#[tokio::test]
async fn insufficient_credit_is_the_platforms_402_before_any_provider_call() {
    let stack = Stack::start().await;
    let broke = key("broke");
    stack.cp.refuse_credit(&broke).await;

    let response = stack.chat(&broke, hello()).await;
    assert_eq!(response.status_code(), 402);
    assert_eq!(error_type(&response), "no_credits");
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(stack.usage.sent().is_empty());
}

#[tokio::test]
async fn a_platform_outage_is_503_never_401() {
    let stack = Stack::start().await;
    let down = key("down");
    stack.cp.fail_check(&down, 500).await;

    let response = stack.chat(&down, hello()).await;
    assert_eq!(response.status_code(), 503);
    assert_eq!(error_type(&response), "service_unavailable");
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn a_platform_that_answers_too_slowly_is_503_and_fails_closed() {
    let stack = Stack::start_with(StackOptions {
        authorize_timeout: Duration::from_millis(200),
        ..StackOptions::default()
    })
    .await;
    let slow = key("slow");
    stack
        .cp
        .grant_after(&slow, &GrantFixture::tenant(), Duration::from_secs(2))
        .await;

    let response = stack.chat(&slow, hello()).await;
    assert_eq!(response.status_code(), 503);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn an_answer_missing_a_grant_field_is_not_an_admission() {
    let stack = Stack::start().await;
    let odd = key("odd");
    // Every field of the grant must be present; a platform that drops one is broken.
    let mut grant = GrantFixture::tenant().json();
    grant.as_object_mut().unwrap().remove("allowed_models");
    stack
        .cp
        .mount(
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .and(wiremock::matchers::path("/v1/check_api_key"))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(grant)),
        )
        .await;

    let response = stack.chat(&odd, hello()).await;
    assert_eq!(response.status_code(), 503);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn the_organizations_model_allow_list_comes_from_the_grant() {
    let stack = Stack::start().await;
    let restricted = key("restricted");
    stack
        .cp
        .grant(
            &restricted,
            &GrantFixture::tenant().allowed_models(&["some/other-model"]),
        )
        .await;

    let response = stack.chat(&restricted, hello()).await;
    assert_eq!(response.status_code(), 400);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    let permitted = key("permitted");
    stack
        .cp
        .grant(&permitted, &GrantFixture::tenant().allowed_models(&[MODEL]))
        .await;
    assert_eq!(stack.chat(&permitted, hello()).await.status_code(), 200);
}

#[tokio::test]
async fn routes_that_are_not_metered_ask_for_the_identity_scope() {
    let stack = Stack::start().await;
    let broke = key("broke");
    // Out of credit on the full check, but still a valid key on the identity scope.
    stack
        .cp
        .identity_only(&broke, &GrantFixture::tenant())
        .await;
    stack.cp.refuse_credit(&broke).await;

    let response = stack
        .server
        .get("/v1/models")
        .add_header("Authorization", format!("Bearer {broke}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(stack.chat(&broke, hello()).await.status_code(), 402);
}

#[tokio::test]
async fn a_grant_for_an_inactive_key_workspace_or_organization_is_401() {
    let stack = Stack::start().await;
    type Deactivate = fn(&mut GrantFixture);
    let cases: [(&str, Deactivate, &str); 3] = [
        (
            "inactivekey",
            |g| g.api_key_active = false,
            "Invalid or expired API key",
        ),
        (
            "inactivews",
            |g| g.workspace_active = false,
            "Workspace not found for API key",
        ),
        (
            "inactiveorg",
            |g| g.organization_active = false,
            "Workspace not found for API key",
        ),
    ];
    for (label, deactivate, message) in cases {
        let api_key = key(label);
        let mut grant = GrantFixture::tenant();
        deactivate(&mut grant);
        stack.cp.grant(&api_key, &grant).await;

        let response = stack.chat(&api_key, hello()).await;
        assert_eq!(response.status_code(), 401, "{label}: {}", response.text());
        assert_eq!(error_type(&response), "invalid_api_key", "{label}");
        assert_eq!(
            response.json::<Value>()["error"]["message"],
            message,
            "{label}"
        );
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(stack.usage.sent().is_empty());
}
