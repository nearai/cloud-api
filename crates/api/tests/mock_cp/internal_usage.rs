//! `POST /v1/internal/usage`: usage reported by a trusted gateway with the shared service
//! token. With the usage destination installed, cloud-api has no price for a report that was
//! not admitted and writes no usage rows, so after the service token, the body, its ids and
//! its discount are checked, the report is refused as the contract refuses it on a deployment
//! where the route is not configured (503 `endpoint_disabled`), and nothing is published.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::stack::{Stack, StackOptions};
use serde_json::{json, Value};
use uuid::Uuid;

const TOKEN: &str = "internal-usage-service-token";

async fn stack_with(ceiling: Option<f64>) -> Stack {
    Stack::start_with(StackOptions {
        internal_usage_token: Some(TOKEN.to_string()),
        internal_usage_max_discount: ceiling,
        ..StackOptions::default()
    })
    .await
}

async fn stack() -> Stack {
    stack_with(None).await
}

/// The identity the reporter bills, merged into a usage payload.
fn report(mut usage: Value) -> Value {
    usage["organization_id"] = json!(Uuid::new_v4().to_string());
    usage["workspace_id"] = json!(Uuid::new_v4().to_string());
    usage["api_key_id"] = json!(Uuid::new_v4().to_string());
    usage
}

fn send(stack: &Stack, body: &Value) -> axum_test::TestRequest {
    stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {TOKEN}"))
        .json(body)
}

fn chat_report(extra: Value) -> Value {
    let mut body = report(json!({
        "type": "chat_completion",
        "model": MODEL,
        "input_tokens": 100,
        "output_tokens": 50,
        "id": format!("report-{}", Uuid::new_v4()),
    }));
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

#[tokio::test]
async fn a_report_past_the_checks_is_refused_as_disabled_and_publishes_nothing() {
    let stack = stack().await;
    let no_id = {
        let mut body = chat_report(json!({}));
        body.as_object_mut().unwrap().remove("id");
        body
    };
    let cases = [
        (chat_report(json!({})), 503, "a valid report"),
        (
            chat_report(json!({"input_tokens": 0, "output_tokens": 0})),
            503,
            "zero tokens",
        ),
        (no_id, 400, "missing id"),
        (
            chat_report(json!({"organization_id": "not-a-uuid"})),
            400,
            "organization id",
        ),
    ];
    for (body, status, why) in cases {
        let response = send(&stack, &body).await;
        assert_eq!(response.status_code(), status, "{why}: {}", response.text());
        if status == 503 {
            assert_eq!(
                response.json::<Value>()["error"]["type"],
                "endpoint_disabled",
                "{why}"
            );
        }
    }
    assert!(stack.usage.sent().is_empty());
    assert!(stack.usage.spilled().is_empty());
}

#[tokio::test]
async fn a_discount_outside_what_a_reporter_may_carry_is_refused() {
    let stack = stack().await;
    for (discount, why) in [
        (json!(1.0), "100% off"),
        (json!(-0.1), "negative"),
        (json!(0.12345), "finer than a basis point"),
        (json!("0.2"), "a string"),
    ] {
        let response = send(&stack, &chat_report(json!({"discount_to_user": discount}))).await;
        assert_eq!(response.status_code(), 400, "{why}: {}", response.text());
    }
    assert!(stack.usage.sent().is_empty());
}

#[tokio::test]
async fn a_discount_above_the_operators_ceiling_is_refused() {
    let stack = stack_with(Some(0.1)).await;
    let above = send(&stack, &chat_report(json!({"discount_to_user": 0.2}))).await;
    assert_eq!(above.status_code(), 400, "{}", above.text());
    assert!(above.text().contains("exceeds the configured maximum"));

    assert!(stack.usage.sent().is_empty());
}

#[tokio::test]
async fn the_route_answers_only_to_the_service_token() {
    let stack = stack().await;
    let body = chat_report(json!({}));
    for (authorization, why) in [
        (None, "no header"),
        (Some("Bearer wrong-secret"), "wrong token"),
    ] {
        let mut request = stack.server.post("/v1/internal/usage").json(&body);
        if let Some(value) = authorization {
            request = request.add_header("Authorization", value);
        }
        assert_eq!(request.await.status_code(), 401, "{why}");
    }
    // An API key is not a service token.
    let (key, _) = stack.tenant("not-a-service").await;
    let response = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {key}"))
        .json(&body)
        .await;
    assert_eq!(response.status_code(), 401);
    assert!(stack.usage.sent().is_empty());
}

#[tokio::test]
async fn without_a_configured_token_the_route_is_disabled_before_anything_is_read() {
    let stack = Stack::start().await;
    let body = chat_report(json!({}));
    let with_token = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer any-token")
        .json(&body)
        .await;
    assert_eq!(with_token.status_code(), 503);
    assert_eq!(
        with_token.json::<Value>()["error"]["type"],
        "endpoint_disabled"
    );
    let no_header = stack.server.post("/v1/internal/usage").json(&body).await;
    assert_eq!(no_header.status_code(), 503);
    let bad_body = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer anything")
        .add_header("Content-Type", "application/json")
        .text("{not valid json")
        .await;
    assert_eq!(bad_body.status_code(), 503, "{}", bad_body.text());
}
