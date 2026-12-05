//! The scheduler priority a request reaches the provider with. The admit answer carries no
//! priority (the identity check's `request_priority` has no field in the admission contract),
//! so every admitted request is sent with the neutral default 0, whatever the organization's
//! identity answer says, and the routes ignore whatever the client sends.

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
async fn admitted_requests_carry_the_default_priority_and_client_values_are_ignored() {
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
                assert_eq!(params.request_priority, 0, "{endpoint} stream={stream}");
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
