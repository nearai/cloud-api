//! The signature flow: a completed chat is signed, the signatures are written to the platform
//! before the response ends (never to a local table; the usage event carries them only when
//! that write fails, see `signature_sync`), and a stored signature is read back from the platform with the
//! caller's own key. A missing signature is answered from the platform's disconnect flag, and a
//! platform failure is a server error, never "not found". A transient platform failure is retried
//! once inside the same request; a miss or a 4xx answer is asked exactly once.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, signature_fixture, signature_miss_fixture};
use crate::stack::Stack;
use serde_json::{json, Value};
use std::time::Duration;

const SIGNATURE_PATH: &str = "/v1/internal/chat-signatures/";

#[tokio::test]
async fn a_completed_chat_writes_its_signatures_to_the_platform_and_not_to_the_usage_event() {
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

    // One write, under the caller's key, with a signature per algorithm.
    let writes = stack.cp.calls("PUT", "/v1/internal/chat-signatures").await;
    assert_eq!(writes.len(), 1);
    let rows: Vec<Value> = serde_json::from_slice(&writes[0].body).unwrap();
    let algos: Vec<&str> = rows
        .iter()
        .map(|s| s["signing_algo"].as_str().unwrap())
        .collect();
    assert!(
        algos.contains(&"ecdsa") && algos.contains(&"ed25519"),
        "{algos:?}"
    );
    for row in &rows {
        assert_eq!(row["chat_id"], chat_id);
        // Request hash and response hash, colon separated; never the content itself.
        let text = row["text"].as_str().unwrap();
        assert_eq!(text.split(':').count(), 2);
    }
    assert_eq!(
        stack
            .cp
            .bearers("PUT", "/v1/internal/chat-signatures")
            .await,
        vec![api_key]
    );
    // They are stored, so the event does not repeat them.
    let usage = &stack.published(1).await[0]["usage"];
    assert!(usage["signatures"].is_null(), "{usage}");
}

#[tokio::test]
async fn a_stored_signature_is_read_from_the_platform_with_the_callers_key() {
    let stack = Stack::start().await;
    let (api_key, grant) = stack.tenant("reader").await;
    stack
        .cp
        .signature_for(
            "chatcmpl-stored",
            signature_fixture("gateway", grant.workspace_id),
        )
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
async fn a_signature_without_matching_workspace_ownership_is_not_found() {
    let stack = Stack::start().await;
    let (caller_key, _) = stack.tenant("reader").await;
    let (_, other) = stack.tenant("other").await;
    let owned = signature_fixture("gateway", other.workspace_id);
    let mut legacy = owned.clone();
    legacy.as_object_mut().unwrap().remove("workspace_id");

    for (id, row) in [("chatcmpl-other", owned), ("chatcmpl-legacy", legacy)] {
        stack.cp.signature_for(id, row).await;
        let response = read_signature(&stack, &caller_key, id).await;
        assert_eq!(response.status_code(), 404, "{}", response.text());
    }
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
async fn a_read_limited_miss_with_retry_after_is_the_retryable_not_found() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("limited").await;
    stack.cp.signature_read_limited("chatcmpl-limited").await;

    let response = read_signature(&stack, &api_key, "chatcmpl-limited").await;
    // The SDKs retry a 404: neither a 200 with an error body nor a server error.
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
    // Both attempts failed: the read was tried twice, each with the caller's own key.
    let bearers = stack
        .cp
        .bearers("GET", &format!("{SIGNATURE_PATH}chatcmpl-outage"))
        .await;
    assert_eq!(bearers, vec![api_key.clone(), api_key]);
}

#[tokio::test]
async fn a_transient_platform_failure_is_retried_once_and_the_signature_is_served() {
    let stack = Stack::start().await;
    let (api_key, grant) = stack.tenant("blip").await;
    stack
        .cp
        .signature_fails_once_then(
            "chatcmpl-blip",
            503,
            signature_fixture("gateway", grant.workspace_id),
        )
        .await;

    let mark = stack.cp.mark().await;
    let response = read_signature(&stack, &api_key, "chatcmpl-blip").await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.json::<Value>()["signature"], "0xabcdef");

    // The retry is one more signature GET in the same request, and nothing else.
    stack
        .cp
        .assert_calls_since(
            mark,
            &[
                "POST /v1/check_api_key",
                "GET /v1/internal/chat-signatures/chatcmpl-blip",
                "GET /v1/internal/chat-signatures/chatcmpl-blip",
            ],
        )
        .await;
    let bearers = stack
        .cp
        .bearers("GET", &format!("{SIGNATURE_PATH}chatcmpl-blip"))
        .await;
    assert_eq!(bearers, vec![api_key.clone(), api_key]);
}

#[tokio::test]
async fn a_timed_out_read_is_retried_and_the_second_answer_decides() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("slow").await;
    // The stack's read timeout is 500 ms: the first answer comes too late.
    let late = Duration::from_millis(2000);
    stack
        .cp
        .signature_hangs_once_then("chatcmpl-slow-miss", late, signature_miss_fixture(false))
        .await;
    stack
        .cp
        .signature_hangs_once_then("chatcmpl-slow-gone", late, signature_miss_fixture(true))
        .await;

    let miss = read_signature(&stack, &api_key, "chatcmpl-slow-miss").await;
    assert_eq!(miss.status_code(), 404, "{}", miss.text());
    let gone = read_signature(&stack, &api_key, "chatcmpl-slow-gone").await;
    assert_eq!(gone.status_code(), 200, "{}", gone.text());
    assert_eq!(gone.json::<Value>()["error_code"], "STREAM_DISCONNECTED");
    for chat_id in ["chatcmpl-slow-miss", "chatcmpl-slow-gone"] {
        let calls = stack
            .cp
            .calls("GET", &format!("{SIGNATURE_PATH}{chat_id}"))
            .await;
        assert_eq!(calls.len(), 2, "{chat_id}");
    }
}

#[tokio::test]
async fn a_miss_or_a_client_error_asks_the_platform_exactly_once() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("once").await;
    stack
        .cp
        .signature_for("chatcmpl-once-miss", signature_miss_fixture(false))
        .await;
    stack
        .cp
        .signature_for("chatcmpl-once-gone", signature_miss_fixture(true))
        .await;
    stack
        .cp
        .signature_read_fails("chatcmpl-once-404", 404)
        .await;
    stack
        .cp
        .signature_read_fails("chatcmpl-once-422", 422)
        .await;

    let expected = [
        ("chatcmpl-once-miss", 404),
        ("chatcmpl-once-gone", 200),
        ("chatcmpl-once-404", 500),
        ("chatcmpl-once-422", 500),
    ];
    for (chat_id, status) in expected {
        let response = read_signature(&stack, &api_key, chat_id).await;
        assert_eq!(response.status_code(), status, "{chat_id}");
        let calls = stack
            .cp
            .calls("GET", &format!("{SIGNATURE_PATH}{chat_id}"))
            .await;
        assert_eq!(calls.len(), 1, "{chat_id}");
    }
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
