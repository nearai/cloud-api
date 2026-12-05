//! The scheduler priority of a request is the one admission grants (`dispatch.request_priority`).
//! The routes forward it to the provider and ignore whatever the client sends.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, GrantFixture};
use crate::stack::Stack;
use serde_json::{json, Value};

const ENDPOINTS: [&str; 3] = ["chat/completions", "completions", "responses"];

fn request_body(endpoint: &str, stream: bool) -> Value {
    // Client-sent values must never reach the provider as the priority.
    let mut body = json!({"model": MODEL, "stream": stream,
        "priority": 999, "request_priority": 999, "max_tokens": 32});
    match endpoint {
        "chat/completions" => {
            body["messages"] = json!([{"role": "user", "content": "synthetic test"}])
        }
        "completions" => body["prompt"] = json!("synthetic test"),
        _ => {
            body["input"] = json!("synthetic test");
            body.as_object_mut().unwrap().remove("max_tokens");
        }
    }
    body
}

#[tokio::test]
async fn the_granted_priority_flows_through_chat_text_and_responses_and_client_values_are_ignored()
{
    let stack = Stack::start().await;
    for priority in [0, -2, 1000] {
        let api_key = key(&format!("priority{}", priority + 10));
        let mut grant = GrantFixture::tenant();
        grant.request_priority = priority;
        stack.cp.grant(&api_key, &grant).await;
        for endpoint in ENDPOINTS {
            for stream in [false, true] {
                let response = stack
                    .post(
                        &api_key,
                        &format!("/v1/{endpoint}"),
                        request_body(endpoint, stream),
                    )
                    .add_header("X-NearAI-Priority", "-1000")
                    .await;
                assert_eq!(
                    response.status_code(),
                    200,
                    "{endpoint}: {}",
                    response.text()
                );
                let params = stack.provider.last_chat_params().await.unwrap();
                assert_eq!(
                    params.request_priority, priority,
                    "{endpoint} stream={stream}"
                );
                assert!(!params.extra.contains_key("priority"));
                assert!(!params.extra.contains_key("request_priority"));
                if let Some(original) = &params.original_request {
                    assert!(original.get("priority").is_none());
                    assert!(original.get("request_priority").is_none());
                }
                if stream {
                    assert!(response.text().contains(if endpoint == "responses" {
                        "response.completed"
                    } else {
                        "[DONE]"
                    }));
                }
            }
        }
    }
}

#[tokio::test]
async fn concurrent_requests_of_different_priority_are_not_mixed_up() {
    let stack = Stack::start().await;
    let low_key = key("lowpriority");
    let mut low = GrantFixture::tenant();
    low.request_priority = -2;
    stack.cp.grant(&low_key, &low).await;
    let (other_key, _) = stack.tenant("defaultpriority").await;

    let before = stack.provider.chat_request_priority_log().await.len();
    let body = |marker: &str| {
        json!({"model": MODEL,
            "messages": [{"role": "user", "content": format!("synthetic concurrent test {marker}")}]})
    };
    let (first, second) = tokio::join!(
        stack.chat(&low_key, body("org-low")),
        stack.chat(&other_key, body("org-default"))
    );
    first.assert_status_ok();
    second.assert_status_ok();
    let seen = stack.provider.chat_request_priority_log().await[before..].to_vec();
    let priority_for = |marker: &str| {
        let matches: Vec<i32> = seen
            .iter()
            .filter(|(_, messages)| messages.contains(marker))
            .map(|(priority, _)| *priority)
            .collect();
        assert_eq!(matches.len(), 1, "one request for {marker}: {seen:?}");
        matches[0]
    };
    assert_eq!(priority_for("org-low"), -2);
    assert_eq!(priority_for("org-default"), 0);
}
