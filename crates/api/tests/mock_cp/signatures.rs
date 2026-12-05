//! The signature flow: a completed chat is signed, the signatures leave in the usage event
//! (never to a local table), and a stored signature is read back from the platform with the
//! caller's own key.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, signature_fixture};
use crate::stack::Stack;
use serde_json::{json, Value};

#[tokio::test]
async fn a_completed_chat_publishes_its_signatures_in_the_usage_event() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("signer").await;
    let response = stack
        .chat(
            &api_key,
            json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}),
        )
        .await;
    assert_eq!(response.status_code(), 200);
    let chat_id = response.json::<Value>()["id"].as_str().unwrap().to_string();

    let usage = &stack.published(1).await[0]["usage"];
    let signatures = usage["signatures"]
        .as_array()
        .expect("signatures ride on the event");
    let algos: Vec<&str> = signatures
        .iter()
        .map(|s| s["signing_algo"].as_str().unwrap())
        .collect();
    assert!(
        algos.contains(&"ecdsa") && algos.contains(&"ed25519"),
        "{algos:?}"
    );
    for signature in signatures {
        assert_eq!(signature["chat_id"], chat_id);
        // Request hash and response hash, colon separated; never the content itself.
        let text = signature["text"].as_str().unwrap();
        assert_eq!(text.split(':').count(), 2);
    }
}

#[tokio::test]
async fn a_stored_signature_is_read_from_the_platform_with_the_callers_key() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("reader").await;
    stack
        .cp
        .signature_for("chatcmpl-stored", signature_fixture("gateway"))
        .await;

    let response = stack
        .server
        .get("/v1/signature/chatcmpl-stored?signing_algo=ecdsa")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(body["signature"], "0xabcdef");
    assert_eq!(body["signing_algo"], "ecdsa");

    let bearers = stack
        .cp
        .bearers("GET", "/v1/internal/chat-signatures/chatcmpl-stored")
        .await;
    assert_eq!(
        bearers,
        vec![api_key],
        "read with the caller's key, not the service key"
    );
}

#[tokio::test]
async fn a_signature_read_needs_a_valid_key() {
    let stack = Stack::start().await;
    let revoked = key("revoked");
    stack.cp.reject_key(&revoked).await;
    let response = stack
        .server
        .get("/v1/signature/chatcmpl-stored?signing_algo=ecdsa")
        .add_header("Authorization", format!("Bearer {revoked}"))
        .await;
    assert_eq!(response.status_code(), 401);
    assert!(stack
        .cp
        .calls("GET", "/v1/internal/chat-signatures/chatcmpl-stored")
        .await
        .is_empty());
}
