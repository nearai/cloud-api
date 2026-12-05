//! Usage event emission: what is published, and what happens when the queue refuses it.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::stack::Stack;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

#[tokio::test]
async fn each_request_publishes_one_versioned_event_and_nothing_goes_to_the_platform() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("events").await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    // Once the catalog is cached, a request costs the platform one admission call.
    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    stack
        .cp
        .assert_calls_since(mark, &["POST /v1/check_api_key"])
        .await;
    let events = stack.published(2).await;
    assert_eq!(events.len(), 2);
    for event in &events {
        assert_eq!(
            (event["v"].as_i64(), event["producer"].as_str()),
            (Some(2), Some("cloud-api"))
        );
        assert_eq!(event["usage"]["model"], MODEL);
    }
    assert_ne!(
        events[0]["usage"]["inference_id"],
        events[1]["usage"]["inference_id"]
    );
    // Usage never goes to the platform over HTTP: the signature write is not issued either,
    // because the signatures ride on the event.
    assert!(stack
        .cp
        .calls("PUT", "/v1/internal/chat-signatures")
        .await
        .is_empty());
}

#[tokio::test]
async fn a_queue_that_refuses_the_event_does_not_fail_the_client_request() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("refused").await;
    stack.usage.fail_next.store(1, Ordering::SeqCst);

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    for _ in 0..200 {
        if stack.usage.attempts.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(
        stack.usage.attempts.load(Ordering::SeqCst),
        1,
        "one attempt, then given up"
    );
    assert!(stack.usage.sent().is_empty());
    let counted = stack
        .metrics
        .get_metrics()
        .into_iter()
        .any(|m| m.name == services::usage_sink::METRIC_PUBLISH_EXHAUSTED);
    assert!(counted, "the lost event is counted");
}
