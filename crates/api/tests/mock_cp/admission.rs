//! Key admission through cloud-platform (`POST /v1/admission/admit`): the verdicts tenants
//! meet and what cloud-api does with them, with the inference provider never reached on a
//! refusal. `admit_flow.rs` covers every contract status, the retries and the breaker.

use crate::admit::AdmitAnswer;
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, signature_fixture, signed_completion_calls, GrantFixture};
use crate::stack::Stack;
use cp_client::admit::ErrorCode;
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
async fn machine_issued_key_preserves_usage_attribution() {
    let stack = Stack::start().await;
    let api_key = key("machine");
    let mut grant = GrantFixture::tenant();
    grant.created_by_user_id = None;
    stack.cp.grant(&api_key, &grant).await;

    let response = stack.chat(&api_key, hello()).await;

    assert_eq!(response.status_code(), 200);
    let forwarded = stack.provider.last_chat_params().await.unwrap();
    assert!(forwarded.user.is_none());

    let record = &stack.published(1).await[0];
    assert_eq!(
        record["header"]["org_id"],
        grant.organization_id.to_string()
    );
    assert_eq!(
        record["payload"]["workspace_id"],
        grant.workspace_id.to_string()
    );
    assert_eq!(
        record["payload"]["api_key_id"],
        grant.api_key_id.to_string()
    );
}

#[tokio::test]
async fn an_admitted_key_reaches_the_provider_with_the_platforms_identity() {
    let stack = Stack::start().await;
    let (api_key, grant) = stack.tenant("admitted").await;

    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let forwarded = stack.provider.last_chat_params().await.unwrap();
    assert_eq!(
        forwarded.user,
        grant.created_by_user_id.map(|id| id.to_string())
    );

    // One admission call: cloud-api's service token on the call, the caller's own key in the
    // body, and the identity it returned is the one usage is attributed to.
    assert_eq!(
        stack.cp.bearers("POST", "/v1/admission/admit").await,
        vec![crate::cp::SERVICE_TOKEN.to_string()]
    );
    let admitted = stack.cp.admit_requests_since(0).await;
    assert_eq!(admitted.len(), 1);
    assert_eq!(admitted[0].key_credential, api_key);
    let record = &stack.published(1).await[0];
    assert_eq!(
        record["header"]["org_id"],
        grant.organization_id.to_string()
    );
    assert_eq!(
        record["payload"]["workspace_id"],
        grant.workspace_id.to_string()
    );
    assert_eq!(
        record["payload"]["api_key_id"],
        grant.api_key_id.to_string()
    );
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
            &[
                "POST /v1/admission/admit",
                "PUT /v1/internal/chat-signatures",
            ],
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
        .assert_calls_since(0, &["POST /v1/admission/admit"])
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
        .all(|r| r.url.path() != "/v1/check_api_key" && r.url.path() != "/v1/admission/admit"));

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
    let stack = Stack::start().await;
    let slow = key("slow");
    stack
        .cp
        .grant_after(&slow, &GrantFixture::tenant(), Duration::from_secs(2))
        .await;

    let started = std::time::Instant::now();
    let response = stack.chat(&slow, hello()).await;
    assert_eq!(response.status_code(), 503);
    // The bootstrap budget is 300 ms for all attempts together.
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn an_allow_that_does_not_decode_is_not_an_admission() {
    let stack = Stack::start().await;
    let odd = key("odd");
    // A 200 without the route is not a usable admission; it is not a fault either, so it is
    // not retried.
    let mut body = serde_json::to_value(GrantFixture::tenant().admitted()).unwrap();
    body.as_object_mut().unwrap().remove("route");
    stack
        .cp
        .mount(
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .and(wiremock::matchers::path("/v1/admission/admit"))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(body)),
        )
        .await;

    let response = stack.chat(&odd, hello()).await;
    assert_eq!(response.status_code(), 503);
    stack
        .cp
        .assert_calls_since(0, &["POST /v1/admission/admit"])
        .await;
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn a_model_the_key_may_not_use_is_refused_as_today_and_never_dispatched() {
    let stack = Stack::start().await;
    for (label, code) in [
        ("restricted", ErrorCode::ModelNotAllowed),
        ("unknown", ErrorCode::ModelNotFound),
    ] {
        let api_key = key(label);
        stack.cp.admit_for(&api_key, AdmitAnswer::Deny(code)).await;
        let response = stack.chat(&api_key, hello()).await;
        assert_eq!(response.status_code(), 400, "{label}");
        assert_eq!(
            response.json::<Value>()["error"]["param"],
            "model",
            "{label}"
        );
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    let (permitted, _) = stack.tenant("permitted").await;
    assert_eq!(stack.chat(&permitted, hello()).await.status_code(), 200);
}

#[tokio::test]
async fn routes_that_are_not_metered_ask_for_the_identity_scope() {
    let stack = Stack::start().await;
    let broke = key("broke");
    let mut grant = GrantFixture::tenant();
    grant.created_by_user_id = None;

    stack.cp.identity_only(&broke, &grant).await;
    stack.cp.refuse_credit(&broke).await;
    stack
        .cp
        .signature_for_caller(&broke, "chatcmpl-stored", signature_fixture("gateway"))
        .await;

    let response = stack
        .server
        .get("/v1/signature/chatcmpl-stored?signing_algo=ecdsa")
        .add_header("Authorization", format!("Bearer {broke}"))
        .await;
    let checks = stack.cp.calls("POST", "/v1/check_api_key").await;

    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].url.query(), Some("scope=identity"));
    assert_eq!(stack.chat(&broke, hello()).await.status_code(), 402);
}

#[tokio::test]
async fn an_inactive_key_workspace_or_organization_is_401() {
    let stack = Stack::start().await;
    let inactive = key("inactive");
    stack
        .cp
        .admit_for(&inactive, AdmitAnswer::Deny(ErrorCode::Inactive))
        .await;

    let response = stack.chat(&inactive, hello()).await;
    assert_eq!(response.status_code(), 401, "{}", response.text());
    assert_eq!(error_type(&response), "invalid_api_key");
    // The contract does not say which of the three is inactive: the key's message is used.
    assert_eq!(
        response.json::<Value>()["error"]["message"],
        "Invalid or expired API key"
    );
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(stack.usage.sent().is_empty());
}
