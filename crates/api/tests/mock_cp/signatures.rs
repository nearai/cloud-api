//! The signature flow: a completed chat is signed, the signatures leave in the usage event
//! (never to a local table), and a stored signature is read back from the platform with the
//! caller's own key. A missing signature is answered from the platform's disconnect flag, and a
//! platform failure is a server error, never "not found".

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, signature_fixture, signature_miss_fixture};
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

async fn read_signature(stack: &Stack, api_key: &str, chat_id: &str) -> axum_test::TestResponse {
    stack
        .server
        .get(&format!("/v1/signature/{chat_id}?signing_algo=ecdsa"))
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await
}

#[tokio::test]
async fn a_miss_after_a_client_disconnect_is_stream_disconnected() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("disconnected").await;
    stack
        .cp
        .signature_for("chatcmpl-gone", signature_miss_fixture(true))
        .await;

    let response = read_signature(&stack, &api_key, "chatcmpl-gone").await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(body["error_code"], "STREAM_DISCONNECTED");
}

#[tokio::test]
async fn a_miss_without_a_disconnect_is_not_found() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("absent").await;
    stack
        .cp
        .signature_for("chatcmpl-absent", signature_miss_fixture(false))
        .await;

    let response = read_signature(&stack, &api_key, "chatcmpl-absent").await;
    assert_eq!(response.status_code(), 404, "{}", response.text());
    assert!(response.json::<Value>().get("error_code").is_none());
}

#[tokio::test]
async fn a_platform_failure_is_a_server_error_not_a_miss() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("outage").await;
    stack.cp.signature_read_fails("chatcmpl-outage", 503).await;

    let response = read_signature(&stack, &api_key, "chatcmpl-outage").await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    assert!(response.json::<Value>().get("error_code").is_none());
}

#[tokio::test]
async fn a_disconnect_is_reported_to_the_key_the_platform_answers_it_for() {
    let stack = Stack::start().await;
    let (owner_key, _) = stack.tenant("stream-owner").await;
    let (other_key, _) = stack.tenant("stream-other").await;
    // The platform scopes the disconnect to the caller's own organization and workspace.
    stack
        .cp
        .signature_for_caller(&owner_key, "chatcmpl-scoped", signature_miss_fixture(true))
        .await;
    stack
        .cp
        .signature_for_caller(&other_key, "chatcmpl-scoped", signature_miss_fixture(false))
        .await;

    let owner = read_signature(&stack, &owner_key, "chatcmpl-scoped").await;
    assert_eq!(owner.status_code(), 200, "{}", owner.text());
    assert_eq!(owner.json::<Value>()["error_code"], "STREAM_DISCONNECTED");

    let other = read_signature(&stack, &other_key, "chatcmpl-scoped").await;
    assert_eq!(other.status_code(), 404, "{}", other.text());
    assert!(other.json::<Value>().get("error_code").is_none());
}
