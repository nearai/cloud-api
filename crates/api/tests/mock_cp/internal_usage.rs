//! `POST /v1/internal/usage`: usage reported by a trusted gateway with the shared service
//! token. The platform prices and records it: after the token, cloud-api forwards the report
//! as it was received and relays the platform's answer; nothing is priced or published here.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::stack::{Stack, StackOptions};
use serde_json::{json, Value};
use uuid::Uuid;

const TOKEN: &str = "internal-usage-service-token";

async fn stack() -> Stack {
    Stack::start_with(StackOptions {
        internal_usage_token: Some(TOKEN.to_string()),
        ..StackOptions::default()
    })
    .await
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

/// The platform's next answer to `POST /v1/internal/usage`: `status` with `body`, once.
async fn platform_answers(stack: &Stack, status: u16, body: Value) {
    use wiremock::matchers::{method, path};
    stack
        .cp
        .mount(
            wiremock::Mock::given(method("POST"))
                .and(path("/v1/internal/usage"))
                .respond_with(wiremock::ResponseTemplate::new(status).set_body_json(body))
                .up_to_n_times(1),
        )
        .await;
}

/// P10: once the token is checked, the report is forwarded byte for byte with its
/// `Authorization` and `Content-Type`, and the platform's status and body come back unchanged.
#[tokio::test]
async fn a_report_is_forwarded_as_received_and_the_platforms_answer_relayed() {
    let stack = stack().await;
    let answer = json!({"type": "chat_completion", "id": "row-1", "total_cost": 123});
    // Slower than the shared write deadline (0.5 s here), within the forward's own (1.5 s).
    {
        use wiremock::matchers::{method, path};
        stack
            .cp
            .mount(
                wiremock::Mock::given(method("POST"))
                    .and(path("/v1/internal/usage"))
                    .respond_with(
                        wiremock::ResponseTemplate::new(200)
                            .set_body_json(answer.clone())
                            .set_delay(std::time::Duration::from_millis(900)),
                    )
                    .up_to_n_times(1),
            )
            .await;
    }
    // Not reformatted on the way: odd spacing and key order are kept.
    let raw = format!(
        "{{ \"type\":\"chat_completion\",  \"model\":\"{MODEL}\",\"input_tokens\":100,\"output_tokens\":50,\"id\":\"r-1\",\"organization_id\":\"{}\",\"workspace_id\":\"{}\",\"api_key_id\":\"{}\",\"discount_to_user\":0.25 }}",
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4()
    );
    let response = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {TOKEN}"))
        .add_header("Content-Type", "application/json; charset=utf-8")
        .bytes(raw.clone().into())
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.json::<Value>(), answer);
    let calls = stack.cp.calls("POST", "/v1/internal/usage").await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body, raw.as_bytes());
    assert_eq!(
        calls[0].headers.get("authorization").unwrap(),
        &format!("Bearer {TOKEN}")
    );
    assert_eq!(
        calls[0].headers.get("content-type").unwrap(),
        "application/json; charset=utf-8"
    );
    // Nothing is recorded or published here.
    assert!(stack.usage.sent().is_empty());

    // A refusal of the platform is relayed as it is.
    let stack_refusal = json!({"error": {"message": "bad", "type": "validation_error"}});
    platform_answers(&stack, 400, stack_refusal.clone()).await;
    let response = send(&stack, &chat_report(json!({}))).await;
    assert_eq!(response.status_code(), 400);
    assert_eq!(response.json::<Value>(), stack_refusal);
}

/// P10: a platform that cannot be reached is a 503 `usage_unavailable`.
#[tokio::test]
async fn an_unreachable_platform_is_503_usage_unavailable() {
    let stack = stack().await;
    use wiremock::matchers::{method, path};
    // Slower than the forward's own deadline (1.5 s in this tier): the platform is not
    // reached in time.
    stack
        .cp
        .mount(
            wiremock::Mock::given(method("POST"))
                .and(path("/v1/internal/usage"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200)
                        .set_delay(std::time::Duration::from_secs(5)),
                ),
        )
        .await;
    let response = send(&stack, &chat_report(json!({}))).await;
    assert_eq!(response.status_code(), 503, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "usage_unavailable"
    );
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

/// The token is checked before the body is read: a body past the limit is 401 for a stranger,
/// who costs no buffering, and 413 only for the holder of the token.
#[tokio::test]
async fn a_body_past_the_limit_is_read_only_for_the_token_holder() {
    let stack = stack().await;
    let big = chat_report(json!({"padding": "x".repeat(3 * 1024 * 1024)}));
    let stranger = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer wrong-secret")
        .json(&big)
        .await;
    assert_eq!(stranger.status_code(), 401);
    let holder = send(&stack, &big).await;
    assert_eq!(holder.status_code(), 413);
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
