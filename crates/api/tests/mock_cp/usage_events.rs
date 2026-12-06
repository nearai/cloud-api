//! Usage event emission: what is published, and what happens when the queue refuses it.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::stack::Stack;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

#[tokio::test]
async fn each_request_publishes_one_versioned_event_and_only_its_signatures_go_to_the_platform() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("events").await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    // Once the catalog is cached, a request costs the platform one admission call and the
    // write of its signatures.
    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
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
    // Usage never goes to the platform over HTTP. The signatures were written before each
    // response ended, so they do not ride on the event.
    assert!(events.iter().all(|e| e["usage"]["signatures"].is_null()));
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
    // The signature was written before the response returned, whatever the queue did.
    let id = response.json::<Value>()["id"].as_str().unwrap().to_string();
    let read = stack
        .server
        .get(&format!("/v1/signature/{id}?signing_algo=ecdsa"))
        .add_header("Authorization", format!("Bearer {key}"))
        .await;
    assert_eq!(read.status_code(), 200, "{}", read.text());
}

/// The message names the tier of the provider that served the request, so the ledger can
/// tell attested capacity from a third party's.
#[tokio::test]
async fn the_event_names_the_tier_of_the_provider_that_served_the_request() {
    use crate::cp::CatalogModelFixture;
    use crate::stack::StackOptions;
    use inference_providers::{mock::MockProvider, ProviderTier};
    use std::sync::Arc;

    const ATTESTED: &str = "attribution/attested-model";
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, 1_000_000, 2_000_000),
            CatalogModelFixture::listed(ATTESTED, 1_000_000, 2_000_000),
        ],
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(
            ATTESTED.to_string(),
            Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near)),
        )
        .await;
    let (key, _) = stack.tenant("attribution").await;

    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    let mut attested = hello();
    attested["model"] = json!(ATTESTED);
    assert_eq!(stack.chat(&key, attested).await.status_code(), 200);

    let events = stack.published(2).await;
    let tiers: Vec<_> = events
        .iter()
        .map(|e| {
            (
                e["usage"]["model"].as_str().unwrap(),
                e["usage"]["served_provider_tier"].clone(),
            )
        })
        .collect();
    assert!(tiers.contains(&(MODEL, json!("non_attested"))), "{tiers:?}");
    assert!(tiers.contains(&(ATTESTED, json!("near"))), "{tiers:?}");
}
