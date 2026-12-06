//! The scheduler priority of a request is the one admission grants (`dispatch.request_priority`).
//! The routes forward it to the provider and ignore whatever the client sends.

use crate::common::E2E_PRIVACY_FILTER_MODEL_NAME as FILTER;
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, CatalogModelFixture, GrantFixture};
use crate::stack::{Stack, StackOptions};
use crate::usage_routes::{EMBEDDING, IMAGE, RERANKER};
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

/// A client's `priority`, `request_priority`, `rid` and `request_id` reach no engine on any
/// route that sends a body upstream: routes that forward the client's bytes strip them, and
/// routes that rebuild the body from typed fields never carry them. The fields the client
/// is allowed to set still arrive.
#[tokio::test]
async fn client_engine_control_fields_reach_no_route_upstream() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(RERANKER, 1_000, 0),
            CatalogModelFixture::listed(EMBEDDING, 1_000, 0),
            CatalogModelFixture::listed(IMAGE, 0, 0),
            CatalogModelFixture::listed(FILTER, 1_000_000, 0),
        ],
        ..StackOptions::default()
    })
    .await;
    let (api_key, _) = stack.tenant("engine-control").await;
    // (path, the provider operation that receives it, body, a field that must survive)
    let routes = [
        (
            "/v1/embeddings",
            "embeddings_raw",
            json!({"model": EMBEDDING, "input": "hi"}),
            "input",
        ),
        (
            "/v1/privacy/classify",
            "privacy_classify_raw",
            json!({"model": FILTER, "input": ["hi"], "threshold": 0.5}),
            "threshold",
        ),
        (
            "/v1/privacy/redact",
            "privacy_classify_raw",
            json!({"model": FILTER, "input": ["hi"], "threshold": 0.5}),
            "threshold",
        ),
        (
            "/v1/rerank",
            "rerank",
            json!({"model": RERANKER, "query": "capital of France?", "documents": ["Brasilia", "Paris"]}),
            "query",
        ),
        (
            "/v1/score",
            "score",
            json!({"model": RERANKER, "text_1": "Hello world", "text_2": "Hi there"}),
            "text_1",
        ),
        (
            "/v1/images/generations",
            "image_generation",
            json!({"model": IMAGE, "prompt": "p", "n": 1, "response_format": "b64_json"}),
            "prompt",
        ),
    ];
    for (path, operation, mut body, kept) in routes {
        body["priority"] = json!(999);
        body["request_priority"] = json!(999);
        body["rid"] = json!("client-rid");
        body["request_id"] = json!("client-request-id");
        let response = stack.post(&api_key, path, body).await;
        assert_eq!(response.status_code(), 200, "{path}: {}", response.text());
        let sent = stack.provider.last_request_body(operation).unwrap();
        for field in ["priority", "request_priority", "rid", "request_id"] {
            assert!(sent.get(field).is_none(), "{path} sent {field}");
        }
        assert!(sent.get(kept).is_some(), "{path} lost {kept}");
    }
}
