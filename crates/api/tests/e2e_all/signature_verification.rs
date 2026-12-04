// Import common test utilities

use crate::common::*;

use api::models::BatchUpdateModelApiRequest;
use bytes::Bytes;
use inference_providers::{mock::MockProvider, InferenceProvider, StreamChunk};
use std::sync::Arc;

async fn setup_non_attested_signature_model(
    server: &axum_test::TestServer,
    pool: &services::inference_provider_pool::InferenceProviderPool,
) -> (String, Arc<MockProvider>) {
    // Isolate metadata from the attested fixtures: tests share a database and
    // may run concurrently. Keep provider signature support enabled so the
    // assertions also catch accidental provider-signature selection.
    let model_name = format!(
        "nearai/test-non-attested-signature-{}",
        uuid::Uuid::new_v4()
    );
    let mock = Arc::new(MockProvider::new_accept_all());
    let provider: Arc<dyn InferenceProvider + Send + Sync> = mock.clone();
    pool.register_provider(model_name.clone(), provider).await;
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        model_name.clone(),
        serde_json::from_value(serde_json::json!({
            "inputCostPerToken": { "amount": 1_000_000, "currency": "USD" },
            "outputCostPerToken": { "amount": 2_000_000, "currency": "USD" },
            "modelDisplayName": "Non-attested signature fixture",
            "modelDescription": "Isolated Gateway signature test model",
            "contextLength": 128000,
            "maxOutputLength": 1024,
            "verifiable": true,
            "isActive": true,
            "attestationSupported": false
        }))
        .expect("test model fixture should deserialize"),
    );
    let updated = seed_models(server, batch, get_session_id()).await;
    assert!(!updated[0].metadata.attestation_supported);
    (model_name, mock)
}

pub(crate) async fn assert_gateway_signatures(
    server: &axum_test::TestServer,
    api_key: &str,
    chat_id: &str,
    request_text: &str,
    response_text: &str,
) {
    let expected_text = format!(
        "{}:{}",
        compute_sha256(request_text),
        compute_sha256(response_text)
    );
    for algorithm in ["ecdsa", "ed25519"] {
        let response = server
            .get(format!("/v1/signature/{chat_id}?signing_algo={algorithm}").as_str())
            .add_header("Authorization", format!("Bearer {api_key}"))
            .await;
        assert_eq!(
            response.status_code(),
            200,
            "{algorithm} Gateway signature should already be available: {}",
            response.text()
        );
        let signature = response.json::<serde_json::Value>();
        assert_eq!(signature["signature_kind"], "gateway");
        assert_eq!(signature["signing_algo"], algorithm);
        assert_eq!(signature["text"], expected_text);
        let signature_hex = signature["signature"].as_str().expect("signature hex");
        let signing_address = signature["signing_address"]
            .as_str()
            .expect("signing address");
        let valid = match algorithm {
            "ecdsa" => verify_ecdsa_signature(&expected_text, signature_hex, signing_address),
            "ed25519" => verify_ed25519_signature(&expected_text, signature_hex, signing_address),
            _ => unreachable!(),
        };
        assert!(
            valid,
            "{algorithm} Gateway signature must verify cryptographically"
        );
    }
}

fn first_stream_chat_id(response_text: &str) -> String {
    response_text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| data.trim() != "[DONE]")
        .find_map(|data| match serde_json::from_str::<StreamChunk>(data) {
            Ok(StreamChunk::Chat(chunk)) => Some(chunk.id),
            Ok(StreamChunk::Text(chunk)) => Some(chunk.id),
            _ => None,
        })
        .expect("stream should include a chat completion id")
}

// ============================================
// Streaming Signature Verification Tests
// ============================================

#[tokio::test]
async fn test_raw_stream_without_upstream_done_uses_gateway_signature() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    // Keep all generated chunks but suppress the mock's terminal `[DONE]`.
    // This models a clean upstream EOF for which Cloud API must mint the
    // client-visible terminator itself.
    mock.set_default_response(
        inference_providers::mock::ResponseTemplate::new("one two")
            .with_disconnect_after(usize::MAX),
    )
    .await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": true,
        "stream_options": { "continuous_usage_stats": true },
        "nonce": 901
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(request_json.clone()))
        .expect("request should build");
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let mut received = Vec::new();
    let mut saw_done = false;
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("stream frame should not error");
        let Some(data) = frame.data_ref() else {
            continue;
        };
        received.extend_from_slice(data);
        if String::from_utf8_lossy(&received).contains("data: [DONE]") {
            saw_done = true;
            break;
        }
    }
    let response_text = String::from_utf8(received).expect("SSE body should be UTF-8");
    assert!(saw_done, "Cloud API should append [DONE]: {response_text}");
    assert!(response_text.ends_with("data: [DONE]\n\n"));
    let chat_id = first_stream_chat_id(&response_text);

    // The write must finish before the synthesized marker reaches the client.
    let signature_request = axum::http::Request::builder()
        .method("GET")
        .uri(format!("/v1/signature/{chat_id}?signing_algo=ecdsa"))
        .header("Authorization", format!("Bearer {api_key}"))
        .body(axum::body::Body::empty())
        .expect("signature request should build");
    let signature_response = router
        .clone()
        .oneshot(signature_request)
        .await
        .expect("router should serve signature request");
    let signature_status = signature_response.status();
    let signature_bytes = signature_response
        .into_body()
        .collect()
        .await
        .expect("signature body should collect")
        .to_bytes();
    assert_eq!(
        signature_status,
        axum::http::StatusCode::OK,
        "Gateway signature must be available with [DONE]: {}",
        String::from_utf8_lossy(&signature_bytes)
    );
    let signature: serde_json::Value =
        serde_json::from_slice(&signature_bytes).expect("signature response should be JSON");
    assert_eq!(signature["signature_kind"], "gateway");
    assert_eq!(
        signature["text"],
        format!(
            "{}:{}",
            compute_sha256(&request_json),
            compute_sha256(&response_text)
        )
    );
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);

    while let Some(frame) = body.frame().await {
        let frame = frame.expect("trailing frame should not error");
        if let Some(data) = frame.data_ref() {
            assert!(
                data.is_empty(),
                "no bytes may follow [DONE]: {:?}",
                String::from_utf8_lossy(data)
            );
        }
    }
}

#[tokio::test]
async fn test_e2ee_raw_stream_without_upstream_done_does_not_create_gateway_signature() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    mock.set_default_response(
        inference_providers::mock::ResponseTemplate::new("one two")
            .with_disconnect_after(usize::MAX),
    )
    .await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": true,
        "stream_options": { "continuous_usage_stats": true },
        "nonce": 903
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .header("X-Signing-Algo", "ecdsa")
        .header("X-Encryption-Version", "3")
        .header("X-Client-Pub-Key", "ab".repeat(64))
        .body(axum::body::Body::from(request_json))
        .expect("request should build");
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let response_bytes = response
        .into_body()
        .collect()
        .await
        .expect("stream body should collect")
        .to_bytes();
    let response_text =
        String::from_utf8(response_bytes.to_vec()).expect("SSE body should be UTF-8");
    assert!(response_text.ends_with("data: [DONE]\n\n"));
    let chat_id = first_stream_chat_id(&response_text);

    let signature_request = axum::http::Request::builder()
        .method("GET")
        .uri(format!("/v1/signature/{chat_id}?signing_algo=ecdsa"))
        .header("Authorization", format!("Bearer {api_key}"))
        .body(axum::body::Body::empty())
        .expect("signature request should build");
    let signature_response = router
        .oneshot(signature_request)
        .await
        .expect("router should serve signature request");
    assert_eq!(
        signature_response.status(),
        axum::http::StatusCode::NOT_FOUND,
        "E2EE streams without an upstream [DONE] must not switch to a gateway signature"
    );
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_raw_stream_with_upstream_done_retains_provider_signature() {
    let (server, _router, _pool, _mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": true,
        "stream_options": { "continuous_usage_stats": true },
        "nonce": 902
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(request_json.clone()))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let response_text = response.text();
    assert!(response_text.ends_with("data: [DONE]\n\n"));
    let chat_id = first_stream_chat_id(&response_text);
    let signature_response = server
        .get(format!("/v1/signature/{chat_id}?signing_algo=ecdsa").as_str())
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(
        signature_response.status_code(),
        200,
        "provider signature should be available: {}",
        signature_response.text()
    );
    let signature = signature_response.json::<serde_json::Value>();
    assert_eq!(signature["signature_kind"], "provider_tee");
    assert_eq!(
        signature["text"],
        format!(
            "{}:{}",
            compute_sha256(&request_json),
            compute_sha256(&response_text)
        )
    );
}

#[tokio::test]
async fn test_raw_provider_signature_is_available_when_done_is_emitted() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": true,
        "stream_options": { "continuous_usage_stats": true },
        "nonce": 904
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(request_json.clone()))
        .expect("request should build");
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let mut received = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("stream frame should not error");
        let Some(data) = frame.data_ref() else {
            continue;
        };
        received.extend_from_slice(data);
        if String::from_utf8_lossy(&received).contains("data: [DONE]") {
            break;
        }
    }
    let response_text = String::from_utf8(received).expect("SSE body should be UTF-8");
    assert!(response_text.ends_with("data: [DONE]\n\n"));
    let chat_id = first_stream_chat_id(&response_text);

    let signature_request = axum::http::Request::builder()
        .method("GET")
        .uri(format!("/v1/signature/{chat_id}?signing_algo=ecdsa"))
        .header("Authorization", format!("Bearer {api_key}"))
        .body(axum::body::Body::empty())
        .expect("signature request should build");
    let signature_response = router
        .clone()
        .oneshot(signature_request)
        .await
        .expect("router should serve signature request");
    let signature_status = signature_response.status();
    let signature_bytes = signature_response
        .into_body()
        .collect()
        .await
        .expect("signature body should collect")
        .to_bytes();
    assert_eq!(
        signature_status,
        axum::http::StatusCode::OK,
        "provider signature must be available with [DONE]: {}",
        String::from_utf8_lossy(&signature_bytes)
    );
    let signature: serde_json::Value =
        serde_json::from_slice(&signature_bytes).expect("signature response should be JSON");
    assert_eq!(signature["signature_kind"], "provider_tee");
    assert_eq!(
        signature["text"],
        format!(
            "{}:{}",
            compute_sha256(&request_json),
            compute_sha256(&response_text)
        )
    );
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_chutes_non_streaming_chat_gateway_signature_hashes_exact_json() {
    assert_chutes_chat_signature_routing(None).await;
}

#[tokio::test]
async fn test_near_to_chutes_non_streaming_chat_gateway_signature_hashes_exact_json() {
    assert_chutes_chat_signature_routing(Some(false)).await;
}

#[tokio::test]
async fn test_near_non_streaming_chat_retains_provider_signature_with_chutes_fallback() {
    assert_chutes_chat_signature_routing(Some(true)).await;
}

pub(crate) async fn setup_chutes_signature_model(
    server: &axum_test::TestServer,
    pool: &services::inference_provider_pool::InferenceProviderPool,
    near_succeeds: Option<bool>,
    routing_public_key: Option<&str>,
) -> (String, Arc<MockProvider>, Arc<MockProvider>) {
    use inference_providers::{CompletionError, ProviderSource, ProviderTier};

    let model_name = format!("nearai/test-chutes-signature-{}", uuid::Uuid::new_v4());
    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    if let Some(succeeds) = near_succeeds {
        if !succeeds {
            near.set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "NEAR unavailable".to_string(),
                is_external: true,
            }))
            .await;
        }
        pool.register_provider(model_name.clone(), near.clone())
            .await;
    }
    let mut chutes = MockProvider::new_accept_all()
        .with_tier(ProviderTier::Attested3p)
        .with_provider_source(ProviderSource::Chutes)
        .with_client_e2ee_support(false)
        .with_chat_signature_support(false);
    if let Some(public_key) = routing_public_key {
        chutes = chutes.with_per_request_pubkey_routing(public_key.to_string());
    }
    let chutes = Arc::new(chutes);
    pool.register_pinned_secondary_provider(model_name.clone(), chutes.clone(), None)
        .await;
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        model_name.clone(),
        serde_json::from_value(serde_json::json!({
            "inputCostPerToken": { "amount": 1_000_000, "currency": "USD" },
            "outputCostPerToken": { "amount": 2_000_000, "currency": "USD" },
            "modelDisplayName": "Chutes signature fixture",
            "modelDescription": "Isolated serving-provider signature test model",
            "contextLength": 128000,
            "maxOutputLength": 1024,
            "verifiable": true,
            "isActive": true,
            "attestationSupported": true,
            "providerType": if near_succeeds.is_some() { "vllm" } else { "chutes" }
        }))
        .expect("test model fixture should deserialize"),
    );
    let updated = seed_models(server, batch, get_session_id()).await;
    assert!(updated[0].metadata.attestation_supported);
    (model_name, near, chutes)
}

// None: Chutes-only model; Some(false): NEAR fails and falls back to Chutes;
// Some(true): NEAR succeeds even though a non-signing fallback is registered.
async fn assert_chutes_chat_signature_routing(near_succeeds: Option<bool>) {
    let (server, pool, _mock, _database) = setup_test_server_with_pool().await;
    let (model_name, near, chutes) =
        setup_chutes_signature_model(&server, &pool, near_succeeds, None).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    // Canonical name, no auto-redaction, and non-canonical JSON whitespace:
    // no rewrite condition should be needed to produce a Gateway receipt.
    let request_json = serde_json::to_string_pretty(&serde_json::json!({
        "model": model_name,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": false,
        "nonce": 1101
    }))
    .expect("request should serialize");
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(request_json.clone()))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let served_by_near = near_succeeds == Some(true);
    assert_eq!(
        response.header("x-serving-provider"),
        if served_by_near { "near" } else { "chutes" }
    );
    assert_eq!(
        near.last_chat_params().await.is_some(),
        near_succeeds.is_some()
    );
    assert_eq!(chutes.last_chat_params().await.is_some(), !served_by_near);
    let response_text = response.text();
    let completion: serde_json::Value =
        serde_json::from_str(&response_text).expect("completion should be JSON");
    let chat_id = completion["id"]
        .as_str()
        .expect("completion should have an id");

    if served_by_near {
        // Non-streaming provider signatures are collected asynchronously.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while near.unpinned_chat_ids().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("NEAR provider signatures should be stored");
        for algorithm in ["ecdsa", "ed25519"] {
            let signature_response = server
                .get(format!("/v1/signature/{chat_id}?signing_algo={algorithm}").as_str())
                .add_header("Authorization", format!("Bearer {api_key}"))
                .await;
            assert_eq!(
                signature_response.status_code(),
                200,
                "{}",
                signature_response.text()
            );
            let signature = signature_response.json::<serde_json::Value>();
            assert_eq!(signature["signature_kind"], "provider_tee");
            assert_eq!(
                signature["text"],
                format!(
                    "{}:{}",
                    compute_sha256(&request_json),
                    compute_sha256(&response_text)
                )
            );
        }
    } else {
        // Both algorithms must be available immediately and verify against the
        // exact public bytes, even when the configured primary supports signing.
        assert_gateway_signatures(&server, &api_key, chat_id, &request_json, &response_text).await;
        assert!(chutes.unpinned_chat_ids().contains(&chat_id.to_string()));
    }
}

#[tokio::test]
async fn test_chutes_routing_only_stream_gateway_signatures_hash_exact_sse() {
    assert_chutes_stream_signature_routing(false, 0).await;
}

#[tokio::test]
async fn test_near_to_chutes_stream_gateway_signatures_hash_exact_sse() {
    assert_chutes_stream_signature_routing(true, 0).await;
}

#[tokio::test]
async fn test_chutes_stream_with_unknown_provider_keeps_existing_signature_rules() {
    // Greater than the route's MAX_LEADING_CONTROL_EVENTS (32): the initial
    // bounded peek cannot discover either the chat ID or its serving provider.
    assert_chutes_stream_signature_routing(false, 40).await;
}

async fn assert_chutes_stream_signature_routing(near_fallback: bool, leading_controls: usize) {
    use base64::Engine;
    use http_body_util::BodyExt;
    use inference_providers::mock::ResponseTemplate;
    use tower::ServiceExt;

    let (server, router, pool, _mock, _database) = setup_test_server_with_pool_and_router().await;
    // A pinned Chutes key intentionally cannot fall back from a NEAR key.
    // Exercise key routing on Chutes-only models and actual-provider fallback
    // separately, without removing a caller's requested pin.
    let routing_key =
        (!near_fallback).then(|| base64::engine::general_purpose::STANDARD.encode([42u8; 1184]));
    let (model_name, near, chutes) = setup_chutes_signature_model(
        &server,
        &pool,
        near_fallback.then_some(false),
        routing_key.as_deref(),
    )
    .await;
    chutes
        .set_default_response(
            ResponseTemplate::new("hello 世界").with_leading_control_events(leading_controls),
        )
        .await;
    // Fund both stream variants and their separately admitted fallback attempts.
    let org = setup_org_with_credits(&server, 100_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let mut expected_unpinned_chat_ids = Vec::new();

    for (case, options, expect_usage) in [
        ("default", None, false),
        (
            "continuous_usage",
            Some(serde_json::json!({ "continuous_usage_stats": true })),
            true,
        ),
    ] {
        let mut request_body = serde_json::json!({
            "model": model_name,
            "messages": [{ "role": "user", "content": "Respond with two words." }],
            "stream": true,
            "nonce": 1109
        });
        if let Some(options) = options {
            request_body["stream_options"] = options;
        }
        // Non-canonical whitespace ensures the Gateway signs the caller's
        // request bytes, not a parsed-and-reserialized JSON representation.
        let request_json =
            serde_json::to_string_pretty(&request_body).expect("request should serialize");
        let mut request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("Authorization", format!("Bearer {api_key}"))
            .header("Content-Type", "application/json");
        if let Some(key) = &routing_key {
            request = request.header("X-Model-Pub-Key", key);
        }
        let response = router
            .clone()
            .oneshot(
                request
                    .body(axum::body::Body::from(request_json.clone()))
                    .expect("request should build"),
            )
            .await
            .expect("stream should start");
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{case}");
        if leading_controls == 0 {
            assert_eq!(
                response
                    .headers()
                    .get("x-serving-provider")
                    .expect("serving provider"),
                "chutes",
                "{case}"
            );
        } else {
            assert!(
                response.headers().get("inference-id").is_none(),
                "{case}: exercise the bounded-peek path without a known chat ID"
            );
        }

        let params = chutes
            .last_chat_params()
            .await
            .expect("Chutes should serve the request");
        assert_eq!(
            near.last_chat_params().await.is_some(),
            near_fallback,
            "{case}"
        );
        assert_eq!(
            params
                .extra
                .get("x_model_pub_key")
                .and_then(serde_json::Value::as_str),
            routing_key.as_deref(),
            "{case}: keep the routing pin"
        );
        assert!(!params.extra.contains_key("x_client_pub_key"), "{case}");
        assert!(!params.extra.contains_key("x_signing_algo"), "{case}");

        let mut body = response.into_body();
        let mut received = Vec::new();
        while let Some(frame) = body.frame().await {
            if let Some(data) = frame.expect("stream frame should not error").data_ref() {
                received.extend_from_slice(data);
                if String::from_utf8_lossy(&received).contains("data: [DONE]") {
                    break;
                }
            }
        }
        let response_text = String::from_utf8(received).expect("SSE should be UTF-8");
        assert!(
            response_text.ends_with("data: [DONE]\n\n"),
            "{case}: {response_text}"
        );
        assert_eq!(response_text.matches("data: [DONE]").count(), 1, "{case}");
        let expected_prefix: String = (0..leading_controls)
            .map(|index| format!(": mock control {index}\r\n\r\n"))
            .collect();
        assert!(
            response_text.starts_with(&expected_prefix),
            "{case}: all leading control bytes must survive in order"
        );
        let chat_id = first_stream_chat_id(&response_text);
        if leading_controls > 32 && expect_usage {
            // No provider mapping and no rewrite: do not invent a Gateway receipt.
            for algorithm in ["ecdsa", "ed25519"] {
                let signature = server
                    .get(format!("/v1/signature/{chat_id}?signing_algo={algorithm}").as_str())
                    .add_header("Authorization", format!("Bearer {api_key}"))
                    .await;
                assert_eq!(signature.status_code(), 404, "{}", signature.text());
            }
        } else {
            // Usage rewriting still requires a Gateway signature. Passthrough
            // does too when the actual provider is known not to sign responses.
            assert_gateway_signatures(&server, &api_key, &chat_id, &request_json, &response_text)
                .await;
        }
        // If the bounded peek found no ID, the pool already released the
        // unnamed pending connection. The route must not unpin it again.
        expected_unpinned_chat_ids.push(if leading_controls == 0 {
            chat_id
        } else {
            String::new()
        });
        assert_eq!(
            chutes.unpinned_chat_ids(),
            expected_unpinned_chat_ids,
            "{case}"
        );

        let saw_usage = response_text.lines().any(|line| {
            line.strip_prefix("data: ")
                .and_then(|data| serde_json::from_str::<StreamChunk>(data).ok())
                .is_some_and(
                    |chunk| matches!(chunk, StreamChunk::Chat(chunk) if chunk.usage.is_some()),
                )
        });
        assert_eq!(saw_usage, expect_usage, "{case}: {response_text}");
        while let Some(frame) = body.frame().await {
            if let Some(data) = frame.expect("trailing frame should not error").data_ref() {
                assert!(data.is_empty(), "{case}: no bytes may follow [DONE]");
            }
        }
    }
}

#[tokio::test]
async fn test_non_attested_chat_gateway_signature_hashes_exact_json() {
    let (server, _router, pool, _mock, _database) = setup_test_server_with_pool_and_router().await;
    let (model_name, mock) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    // Whitespace is intentional: the signature must cover the submitted bytes,
    // including the nonce, rather than a reserialized provider request.
    let request_json = serde_json::to_string_pretty(&serde_json::json!({
        "model": model_name,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "nonce": 907
    }))
    .expect("request should serialize");
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(request_json.clone()))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let response_text = response.text();
    let completion: serde_json::Value =
        serde_json::from_str(&response_text).expect("completion should be JSON");
    let chat_id = completion["id"]
        .as_str()
        .expect("completion should have an id");
    assert_gateway_signatures(&server, &api_key, chat_id, &request_json, &response_text).await;
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id.to_string()]);
}

#[tokio::test]
async fn test_signature_is_verifiable_from_another_workspace() {
    let (server, _router, pool, _mock, _database) = setup_test_server_with_pool_and_router().await;
    let (model_name, _mock) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let other_org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let other_api_key = get_api_key_for_org(&server, other_org.id).await;

    let request_json = serde_json::to_string(&serde_json::json!({
        "model": model_name,
        "messages": [{ "role": "user", "content": "Respond with two words." }]
    }))
    .expect("request should serialize");
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(request_json.clone()))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let response_text = response.text();
    let completion: serde_json::Value =
        serde_json::from_str(&response_text).expect("completion should be JSON");
    let chat_id = completion["id"]
        .as_str()
        .expect("completion should have an id");

    // The creating key reads it.
    assert_gateway_signatures(&server, &api_key, chat_id, &request_json, &response_text).await;

    // A valid key of another organization reads the same signatures, so a
    // third party can verify the response.
    assert_gateway_signatures(
        &server,
        &other_api_key,
        chat_id,
        &request_json,
        &response_text,
    )
    .await;
}

#[tokio::test]
async fn test_non_attested_gateway_signatures_ignore_empty_upstream_ids() {
    use inference_providers::{ExternalProvider, ExternalProviderConfig, ProviderConfig};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let (server, pool, _mock, database) = setup_test_server_with_pool().await;
    let (model_name, _) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let upstream = MockServer::start().await;
    pool.register_provider(
        model_name.clone(),
        Arc::new(ExternalProvider::new(ExternalProviderConfig {
            model_name: model_name.clone(),
            provider_config: ProviderConfig::OpenAiCompatible {
                base_url: upstream.uri(),
                organization_id: None,
                model_name: None,
                extra_request_body: None,
                enforced_request_body: None,
            },
            api_key: "synthetic-test-key".to_string(),
            timeout_seconds: 5,
        })),
    )
    .await;

    for (case, stream, options) in [
        ("nonstream", false, None),
        ("default", true, None),
        (
            "include_usage",
            true,
            Some(serde_json::json!({ "include_usage": true })),
        ),
        (
            "continuous_usage",
            true,
            Some(serde_json::json!({ "continuous_usage_stats": true })),
        ),
    ] {
        // An empty first ID must neither create a signature under "" nor
        // prevent a later valid ID from becoming the signature lookup key.
        for later_valid_id in [false, true] {
            if !stream && later_valid_id {
                continue;
            }
            let chat_id = if later_valid_id {
                format!("chatcmpl-{}", uuid::Uuid::new_v4())
            } else {
                String::new()
            };
            let upstream_response = if stream {
                let first = serde_json::json!({
                    "id": "", "object": "chat.completion.chunk", "created": 0,
                    "model": model_name,
                    "choices": [{ "index": 0, "delta": { "content": "hello" },
                        "finish_reason": null }]
                });
                let last = serde_json::json!({
                    "id": chat_id, "object": "chat.completion.chunk", "created": 0,
                    "model": model_name,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                });
                // Extra whitespace survives only the raw passthrough path.
                ResponseTemplate::new(200).set_body_raw(
                    format!("data:  {first}\n\ndata: {last}\n\ndata: [DONE]\n\n"),
                    "text/event-stream",
                )
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "", "object": "chat.completion", "created": 0,
                    "model": model_name,
                    "choices": [{ "index": 0,
                        "message": { "role": "assistant", "content": "hello" },
                        "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                }))
            };
            upstream.reset().await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(upstream_response)
                .expect(1)
                .mount(&upstream)
                .await;

            let mut request_body = serde_json::json!({
                "model": model_name,
                "messages": [{ "role": "user", "content": "Say hello." }],
                "stream": stream,
                "nonce": if later_valid_id { 910 } else { 909 }
            });
            if let Some(options) = &options {
                request_body["stream_options"] = options.clone();
            }
            let request_json = request_body.to_string();
            let response = server
                .post("/v1/chat/completions")
                .add_header("Authorization", format!("Bearer {api_key}"))
                .content_type("application/json")
                .bytes(Bytes::from(request_json.clone()))
                .await;
            assert_eq!(response.status_code(), 200, "{case}: {}", response.text());
            let response_text = response.text();
            if stream {
                assert!(response_text.ends_with("data: [DONE]\n\n"), "{case}");
                assert_eq!(first_stream_chat_id(&response_text), "", "{case}");
                assert_eq!(
                    response_text.contains("data:  {"),
                    case == "continuous_usage",
                    "{case}: exercise raw passthrough or typed reserialization"
                );
            } else {
                assert_eq!(response.json::<serde_json::Value>()["id"], "");
            }

            let signature_text = format!(
                "{}:{}",
                compute_sha256(&request_json),
                compute_sha256(&response_text)
            );
            let client = database
                .pool()
                .get()
                .await
                .expect("database should connect");
            let stored = client
                .query(
                    "SELECT chat_id FROM chat_signatures WHERE text = $1",
                    &[&signature_text],
                )
                .await
                .expect("signature lookup should succeed");
            if later_valid_id {
                assert_eq!(stored.len(), 2, "{case}: store both algorithms");
                for row in stored {
                    assert_eq!(row.get::<_, String>(0), chat_id, "{case}");
                }
                assert_gateway_signatures(
                    &server,
                    &api_key,
                    &chat_id,
                    &request_json,
                    &response_text,
                )
                .await;
            } else {
                assert!(stored.is_empty(), "{case}: empty IDs must not be stored");
            }
            upstream.verify().await;
        }
    }
}

#[tokio::test]
async fn test_non_attested_e2ee_chat_is_rejected_before_inference() {
    let (server, pool, _mock, _database) = setup_test_server_with_pool().await;
    let (model_name, mock) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    for stream in [false, true] {
        let response = server
            .post("/v1/chat/completions")
            .add_header("Authorization", format!("Bearer {api_key}"))
            .add_header("X-Model-Pub-Key", "ab".repeat(32))
            .json(&serde_json::json!({
                "model": model_name,
                "messages": [{ "role": "user", "content": "encrypted-placeholder" }],
                "stream": stream
            }))
            .await;
        assert_eq!(response.status_code(), 400, "{}", response.text());
        assert!(response.text().contains("does not support encryption"));
        assert!(mock.last_chat_params().await.is_none());
    }
}

#[tokio::test]
async fn test_non_attested_stream_gateway_signatures_are_ready_at_done() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, pool, _mock, _database) = setup_test_server_with_pool_and_router().await;
    let (model_name, mock) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let mut completed_chat_ids = Vec::new();

    for (case, options, expect_usage) in [
        ("default", None, false),
        (
            "include_usage",
            Some(serde_json::json!({ "include_usage": true })),
            true,
        ),
        (
            "exclude_usage",
            Some(serde_json::json!({ "include_usage": false })),
            false,
        ),
        (
            "continuous_usage",
            Some(serde_json::json!({ "continuous_usage_stats": true })),
            true,
        ),
    ] {
        let mut request_body = serde_json::json!({
            "model": model_name,
            "messages": [{ "role": "user", "content": "Respond with two words." }],
            "stream": true,
            "nonce": 908
        });
        if let Some(options) = options {
            request_body["stream_options"] = options;
        }
        let request_json =
            serde_json::to_string_pretty(&request_body).expect("request should serialize");
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("Authorization", format!("Bearer {api_key}"))
            .header("Content-Type", "application/json")
            .body(axum::body::Body::from(request_json.clone()))
            .expect("request should build");
        let response = router
            .clone()
            .oneshot(request)
            .await
            .expect("stream should start");
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{case}");

        let mut body = response.into_body();
        let mut received = Vec::new();
        while let Some(frame) = body.frame().await {
            let frame = frame.expect("stream frame should not error");
            if let Some(data) = frame.data_ref() {
                received.extend_from_slice(data);
                if String::from_utf8_lossy(&received).contains("data: [DONE]") {
                    break;
                }
            }
        }
        let response_text = String::from_utf8(received).expect("SSE should be UTF-8");
        assert!(
            response_text.ends_with("data: [DONE]\n\n"),
            "{case}: {response_text}"
        );
        assert_eq!(response_text.matches("data: [DONE]").count(), 1, "{case}");
        let chat_id = first_stream_chat_id(&response_text);

        // Do not poll the body again until both signatures have been retrieved:
        // storage and provider-pin cleanup must precede the public terminator.
        assert_gateway_signatures(&server, &api_key, &chat_id, &request_json, &response_text).await;
        completed_chat_ids.push(chat_id);
        assert_eq!(mock.unpinned_chat_ids(), completed_chat_ids, "{case}");

        let mut chunks = response_text.lines().filter_map(|line| {
            line.strip_prefix("data: ")
                .and_then(|data| serde_json::from_str::<StreamChunk>(data).ok())
        });
        let saw_usage =
            chunks.any(|chunk| matches!(chunk, StreamChunk::Chat(chunk) if chunk.usage.is_some()));
        assert_eq!(saw_usage, expect_usage, "{case}: {response_text}");
        while let Some(frame) = body.frame().await {
            if let Some(data) = frame.expect("trailing frame should not error").data_ref() {
                assert!(data.is_empty(), "{case}: no bytes may follow [DONE]");
            }
        }
    }
}

#[tokio::test]
async fn test_non_attested_failed_streams_release_pins_without_signatures() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, pool, _mock, database) = setup_test_server_with_pool_and_router().await;
    let (model_name, mock) = setup_non_attested_signature_model(&server, &pool).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let mut completed_chat_ids = Vec::new();

    for case in ["provider_error", "client_disconnect"] {
        let template = inference_providers::mock::ResponseTemplate::new("partial output");
        mock.set_default_response(if case == "provider_error" {
            template.with_stream_error_after(
                1,
                inference_providers::CompletionError::HttpError {
                    status_code: 503,
                    message: "upstream stream failed".to_string(),
                    is_external: false,
                },
            )
        } else {
            template
        })
        .await;
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("Authorization", format!("Bearer {api_key}"))
            .header("Content-Type", "application/json")
            .body(axum::body::Body::from(
                serde_json::json!({
                    "model": model_name,
                    "messages": [{ "role": "user", "content": "Respond with two words." }],
                    "stream": true,
                    "stream_options": { "continuous_usage_stats": true }
                })
                .to_string(),
            ))
            .expect("request should build");
        let response = router
            .clone()
            .oneshot(request)
            .await
            .expect("stream should start");
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{case}");
        let mut body = response.into_body();
        let frame = body
            .frame()
            .await
            .expect("first frame")
            .expect("first frame should not error");
        let first_bytes = frame.data_ref().expect("first frame should contain data");
        let chat_id = first_stream_chat_id(&String::from_utf8_lossy(first_bytes));
        if case == "provider_error" {
            let remaining = body
                .collect()
                .await
                .expect("error SSE should collect")
                .to_bytes();
            assert!(String::from_utf8_lossy(&remaining).contains("error"));
        } else {
            drop(body);
        }

        completed_chat_ids.push(chat_id.clone());
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while mock.unpinned_chat_ids() != completed_chat_ids {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("failed stream should release its signature routing pin");
        let client = database
            .pool()
            .get()
            .await
            .expect("database should connect");
        let row = client
            .query_one(
                "SELECT COUNT(*) FROM chat_signatures WHERE chat_id = $1",
                &[&chat_id],
            )
            .await
            .expect("signature count query should succeed");
        assert_eq!(
            row.get::<_, i64>(0),
            0,
            "{case}: partial streams must not be signed"
        );
    }
}

#[tokio::test]
async fn test_dropping_stream_releases_signature_routing_pin() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({
                "model": E2E_QWEN_MODEL_NAME,
                "messages": [{ "role": "user", "content": "Respond with two words." }],
                "stream": true,
                "stream_options": { "continuous_usage_stats": true },
                "nonce": 905
            })
            .to_string(),
        ))
        .expect("request should build");
    let response = router
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let frame = body
        .frame()
        .await
        .expect("stream should yield a first frame")
        .expect("first frame should not error");
    let first_bytes = frame.data_ref().expect("first frame should contain data");
    let first_response = String::from_utf8(first_bytes.to_vec()).expect("SSE should be UTF-8");
    let chat_id = first_stream_chat_id(&first_response);

    drop(body);
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            if mock.unpinned_chat_ids() == vec![chat_id.clone()] {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelling a chat stream should release its signature routing pin");
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_dropping_legacy_stream_releases_signature_routing_pin() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({
                "model": E2E_QWEN_MODEL_NAME,
                "prompt": "Respond with two words.",
                "stream": true,
                "nonce": 906
            })
            .to_string(),
        ))
        .expect("request should build");
    let response = router
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let frame = body
        .frame()
        .await
        .expect("stream should yield a first frame")
        .expect("first frame should not error");
    let first_bytes = frame.data_ref().expect("first frame should contain data");
    let first_response = String::from_utf8(first_bytes.to_vec()).expect("SSE should be UTF-8");
    let chat_id = first_stream_chat_id(&first_response);

    drop(body);
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            if mock.unpinned_chat_ids() == vec![chat_id.clone()] {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelling a legacy stream should release its signature routing pin");
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_raw_stream_error_does_not_store_a_signature() {
    let (server, _pool, mock, database) = setup_test_server_with_pool().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    mock.set_default_response(
        inference_providers::mock::ResponseTemplate::new("partial output").with_stream_error_after(
            1,
            inference_providers::CompletionError::HttpError {
                status_code: 503,
                message: "upstream stream failed".to_string(),
                is_external: false,
            },
        ),
    )
    .await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "messages": [{ "role": "user", "content": "Respond with two words." }],
        "stream": true,
        "stream_options": { "continuous_usage_stats": true },
        "nonce": 903
    });
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&request_body)
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let response_text = response.text();
    assert!(response_text.contains("error"));
    let chat_id = first_stream_chat_id(&response_text);
    let client = database
        .pool()
        .get()
        .await
        .expect("database should connect");
    let row = client
        .query_one(
            "SELECT COUNT(*) FROM chat_signatures WHERE chat_id = $1",
            &[&chat_id],
        )
        .await
        .expect("signature count query should succeed");
    let signature_count: i64 = row.get(0);
    assert_eq!(
        signature_count, 0,
        "error streams must not store a signature"
    );
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_legacy_completion_gateway_signature_hashes_public_json() {
    let server = setup_test_server().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "prompt": "Respond with only two words.",
        "max_tokens": 16
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let response = server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(request_json.clone()))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let response_text = response.text();
    let completion: serde_json::Value =
        serde_json::from_str(&response_text).expect("legacy response should be JSON");
    let chat_id = completion["id"]
        .as_str()
        .expect("legacy response should include an id");

    let signature_response = server
        .get(format!("/v1/signature/{chat_id}?signing_algo=ecdsa").as_str())
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(
        signature_response.status_code(),
        200,
        "gateway signature should be available: {}",
        signature_response.text()
    );
    let signature = signature_response.json::<serde_json::Value>();
    assert_eq!(signature["signature_kind"], "gateway");
    assert_eq!(
        signature["text"],
        format!(
            "{}:{}",
            compute_sha256(&request_json),
            compute_sha256(&response_text)
        )
    );
}

#[tokio::test]
async fn test_legacy_stream_gateway_signature_is_ready_at_done() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router) = setup_test_server_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request_body = serde_json::json!({
        "model": E2E_QWEN_MODEL_NAME,
        "prompt": "Respond with only two words.",
        "max_tokens": 16,
        "stream": true
    });
    let request_json = serde_json::to_string(&request_body).expect("request should serialize");
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(request_json.clone()))
        .expect("request should build");
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let mut received = Vec::new();
    let mut saw_done = false;
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("stream frame should not error");
        let Some(data) = frame.data_ref() else {
            continue;
        };
        received.extend_from_slice(data);
        if String::from_utf8_lossy(&received).contains("data: [DONE]") {
            saw_done = true;
            break;
        }
    }
    let response_text = String::from_utf8(received).expect("SSE body should be UTF-8");
    assert!(
        saw_done,
        "legacy stream should end with [DONE]: {response_text}"
    );

    let chat_id = response_text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| data.trim() != "[DONE]")
        .find_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
        .and_then(|chunk| chunk["id"].as_str().map(ToOwned::to_owned))
        .expect("legacy stream should include an id");

    let signature_request = axum::http::Request::builder()
        .method("GET")
        .uri(format!("/v1/signature/{chat_id}?signing_algo=ecdsa"))
        .header("Authorization", format!("Bearer {api_key}"))
        .body(axum::body::Body::empty())
        .expect("signature request should build");
    let signature_response = router
        .clone()
        .oneshot(signature_request)
        .await
        .expect("router should serve signature request");
    let signature_status = signature_response.status();
    let signature_bytes = signature_response
        .into_body()
        .collect()
        .await
        .expect("signature body should collect")
        .to_bytes();
    assert_eq!(
        signature_status,
        axum::http::StatusCode::OK,
        "gateway signature must be available the instant [DONE] is decoded: {}",
        String::from_utf8_lossy(&signature_bytes)
    );
    let signature: serde_json::Value =
        serde_json::from_slice(&signature_bytes).expect("signature response should be JSON");
    assert_eq!(signature["signature_kind"], "gateway");
    assert_eq!(
        signature["text"],
        format!(
            "{}:{}",
            compute_sha256(&request_json),
            compute_sha256(&response_text)
        )
    );

    while let Some(frame) = body.frame().await {
        let frame = frame.expect("trailing frame should not error");
        if let Some(data) = frame.data_ref() {
            assert!(
                data.is_empty(),
                "no bytes may follow [DONE]: {:?}",
                String::from_utf8_lossy(data)
            );
        }
    }
}

#[tokio::test]
async fn test_dropping_alias_stream_releases_signature_routing_pin() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    let model_name = format!("test-signature-routing-pin/Model-{}", uuid::Uuid::new_v4());
    let alias = format!("test-signature-alias-{}", uuid::Uuid::new_v4());
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        model_name.clone(),
        serde_json::from_value(serde_json::json!({
            "inputCostPerToken": { "amount": 1_000_000, "currency": "USD" },
            "outputCostPerToken": { "amount": 2_000_000, "currency": "USD" },
            "modelDisplayName": "Signature routing pin fixture",
            "modelDescription": "Isolated alias-stream cancellation test model",
            "contextLength": 128000,
            "maxOutputLength": 1024,
            "verifiable": true,
            "isActive": true,
            "attestationSupported": true,
            "aliases": [alias.clone()]
        }))
        .expect("alias model should deserialize"),
    );
    seed_models(&server, batch, get_session_id()).await;
    let provider: Arc<dyn InferenceProvider + Send + Sync> = mock.clone();
    pool.register_provider(model_name, provider).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({
                "model": alias,
                "messages": [{ "role": "user", "content": "Respond with two words." }],
                "stream": true,
                "stream_options": { "continuous_usage_stats": true },
                "nonce": 905
            })
            .to_string(),
        ))
        .expect("request should build");
    let response = router
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(response.status(), axum::http::StatusCode::OK);

    let mut body = response.into_body();
    let frame = body
        .frame()
        .await
        .expect("stream should yield a first frame")
        .expect("first frame should not error");
    let first_bytes = frame.data_ref().expect("first frame should contain data");
    let first_response = String::from_utf8(first_bytes.to_vec()).expect("SSE should be UTF-8");
    let chat_id = first_stream_chat_id(&first_response);

    drop(body);
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            if mock.unpinned_chat_ids() == vec![chat_id.clone()] {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelling an alias stream should release its signature routing pin");
    assert_eq!(mock.unpinned_chat_ids(), vec![chat_id]);
}

#[tokio::test]
async fn test_streaming_chat_completion_signature_verification() {
    let server = setup_test_server().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10000000000i64).await; // $10.00 USD
    println!("Created organization: {}", org.id);

    let api_key = get_api_key_for_org(&server, org.id).await;

    // Use a simple, consistent model for testing
    let model_name = "Qwen/Qwen3-30B-A3B-Instruct-2507";

    // Step 1 & 2: Construct request body with streaming enabled
    let request_body = serde_json::json!({
        "messages": [
            {
                "role": "user",
                "content": "Respond with only two words."
            }
        ],
        "stream": true,
        "model": model_name,
        "nonce": 42
    });

    println!("\n=== Request Body ===");
    println!("{}", serde_json::to_string_pretty(&request_body).unwrap());

    // Step 3: Compute expected request hash
    let request_json = serde_json::to_string(&request_body).expect("Failed to serialize request");
    let expected_request_hash = compute_sha256(&request_json);
    println!("\n=== Expected Request Hash ===");
    println!("Request JSON: {request_json}");
    println!("Expected hash: {expected_request_hash}");

    // Step 4: Make streaming request and capture raw response
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&request_body)
        .await;

    println!("\n=== Response Status ===");
    println!("Status: {}", response.status_code());
    assert_eq!(
        response.status_code(),
        200,
        "Streaming request should succeed"
    );

    // Capture the complete raw response text (SSE format)
    let response_text = response.text();
    println!("=== Raw Streaming Response ===");
    println!("{response_text}");

    // Step 5: Parse streaming response to extract chat_id and verify structure
    let mut chat_id: Option<String> = None;
    let mut content = String::new();

    println!("=== Parsing SSE Stream ===");
    for line in response_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data.trim() == "[DONE]" {
                println!("Stream completed with [DONE]");
                break;
            }

            if let Ok(StreamChunk::Chat(chat_chunk)) = serde_json::from_str::<StreamChunk>(data) {
                // Extract chat_id from first chunk
                if chat_id.is_none() {
                    chat_id = Some(chat_chunk.id.clone());
                    println!("Extracted chat_id: {}", chat_chunk.id);
                }

                // Accumulate content
                if let Some(choice) = chat_chunk.choices.first() {
                    if let Some(delta) = &choice.delta {
                        if let Some(delta_content) = &delta.content {
                            content.push_str(delta_content.as_str());
                        }
                    }
                }
            }
        }
    }

    let chat_id = chat_id.expect("Should have extracted chat_id from stream");
    println!("Accumulated content: '{content}'");
    assert!(!content.is_empty(), "Should have received some content");

    // Step 6: Compute expected response hash from the complete raw response
    let expected_response_hash = compute_sha256(&response_text);
    println!("\n=== Expected Response Hash ===");
    println!("Expected hash: {expected_response_hash}");

    // Wait for signature to be stored asynchronously
    println!("\n=== Waiting for Signature Storage ===");
    tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;

    // Step 7: Query signature API
    println!("\n=== Querying Signature API ===");
    let signature_response = server
        .get(format!("/v1/signature/{chat_id}?model={model_name}&signing_algo=ecdsa").as_str())
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;

    println!("Signature API status: {}", signature_response.status_code());
    assert_eq!(
        signature_response.status_code(),
        200,
        "Signature API should return successfully"
    );

    let signature_json = signature_response.json::<serde_json::Value>();
    println!(
        "Signature response: {}",
        serde_json::to_string_pretty(&signature_json).unwrap()
    );

    // Step 8: Parse signature text field (format: "request_hash:response_hash")
    let signature_text = signature_json
        .get("text")
        .and_then(|v| v.as_str())
        .expect("Signature response should have 'text' field");

    println!("\n=== Parsing Signature Text ===");
    println!("Signature text: {signature_text}");

    let hash_parts: Vec<&str> = signature_text.split(':').collect();
    assert_eq!(
        hash_parts.len(),
        2,
        "Signature text should contain two hashes separated by ':'"
    );

    let actual_request_hash = hash_parts[0];
    let actual_response_hash = hash_parts[1];

    println!("Actual request hash:  {actual_request_hash}");
    println!("Actual response hash: {actual_response_hash}");

    // Step 9: Critical Assertions - These will FAIL with the current bug
    println!("\n=== Hash Verification ===");

    println!("\nRequest Hash Comparison:");
    println!("  Expected: {expected_request_hash}");
    println!("  Actual:   {actual_request_hash}");

    assert_eq!(
        expected_request_hash, actual_request_hash,
        "\n\n❌ REQUEST HASH MISMATCH!\n\
         Expected: {expected_request_hash}\n\
         Actual:   {actual_request_hash}\n\n\
         This means the signature API is not using the correct request body for hashing.\n\
         The signature cannot be verified correctly.\n"
    );

    println!("\nResponse Hash Comparison:");
    println!("  Expected: {expected_response_hash}");
    println!("  Actual:   {actual_response_hash}");

    assert_eq!(
        expected_response_hash, actual_response_hash,
        "\n\n❌ RESPONSE HASH MISMATCH!\n\
         Expected: {expected_response_hash}\n\
         Actual:   {actual_response_hash}\n\n\
         This means the signature API is not using the correct streaming response body for hashing.\n\
         The signature cannot be verified correctly.\n"
    );

    println!("\n✅ All hash verifications passed!");
    println!("The streaming chat completion signatures are correctly computed.");

    // Verify the signature itself is present
    let signature = signature_json
        .get("signature")
        .and_then(|v| v.as_str())
        .expect("Should have signature field");
    assert!(!signature.is_empty(), "Signature should not be empty");
    assert!(
        signature.starts_with("0x"),
        "Signature should be hex-encoded"
    );

    let signing_address = signature_json
        .get("signing_address")
        .and_then(|v| v.as_str())
        .expect("Should have signing_address field");
    assert!(
        !signing_address.is_empty(),
        "Signing address should not be empty"
    );

    let signing_algo = signature_json
        .get("signing_algo")
        .and_then(|v| v.as_str())
        .expect("Should have signing_algo field");
    assert_eq!(signing_algo, "ecdsa", "Should use ECDSA signing algorithm");

    println!("\n=== Test Summary ===");
    println!("✅ Streaming request succeeded");
    println!("✅ Chat completion ID extracted: {chat_id}");
    println!("✅ Content received: {} chars", content.len());
    println!("✅ Signature stored and retrieved");
    println!("✅ Request hash matches: {expected_request_hash}");
    println!("✅ Response hash matches: {expected_response_hash}");
    println!(
        "✅ Signature is present: {}...",
        &signature[..signature.len().min(20)]
    );
    println!("✅ Signing address: {signing_address}");
    println!("✅ Signing algorithm: {signing_algo}");
}

#[tokio::test]
async fn test_streaming_chat_include_usage_signature_hashes_client_bytes() {
    let server = setup_test_server().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10000000000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let model_name = "Qwen/Qwen3-30B-A3B-Instruct-2507";

    let request_body = serde_json::json!({
        "messages": [
            {
                "role": "user",
                "content": "Respond with only two words."
            }
        ],
        "stream": true,
        "stream_options": {
            "include_usage": true
        },
        "model": model_name,
        "nonce": 43
    });

    let request_json = serde_json::to_string(&request_body).expect("Failed to serialize request");
    let expected_request_hash = compute_sha256(&request_json);

    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&request_body)
        .await;
    assert_eq!(
        response.status_code(),
        200,
        "Streaming request should succeed: {}",
        response.text()
    );

    let response_text = response.text();
    let expected_response_hash = compute_sha256(&response_text);
    let mut chat_id = None::<String>;
    let mut saw_final_usage = false;
    let mut saw_done = false;

    for line in response_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            saw_done = true;
            break;
        }
        if let Ok(StreamChunk::Chat(chat_chunk)) = serde_json::from_str::<StreamChunk>(data) {
            if chat_id.is_none() {
                chat_id = Some(chat_chunk.id.clone());
            }
            if chat_chunk.choices.is_empty() && chat_chunk.usage.is_some() {
                saw_final_usage = true;
            }
        }
    }

    let chat_id = chat_id.expect("Should have extracted chat_id from stream");
    assert!(
        saw_final_usage,
        "include_usage=true stream should include a final usage chunk: {response_text}"
    );
    assert!(saw_done, "stream should end with [DONE]: {response_text}");

    tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;

    let signature_response = server
        .get(format!("/v1/signature/{chat_id}?model={model_name}&signing_algo=ecdsa").as_str())
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(
        signature_response.status_code(),
        200,
        "Signature API should return successfully: {}",
        signature_response.text()
    );

    let signature_json = signature_response.json::<serde_json::Value>();
    let signature_text = signature_json
        .get("text")
        .and_then(|v| v.as_str())
        .expect("Signature response should have 'text' field");
    let hash_parts: Vec<&str> = signature_text.split(':').collect();
    assert_eq!(
        hash_parts.len(),
        2,
        "Signature text should contain two hashes separated by ':'"
    );

    assert_eq!(hash_parts[0], expected_request_hash);
    assert_eq!(
        hash_parts[1], expected_response_hash,
        "stored response hash must match the exact include_usage SSE body returned to the client"
    );
}

#[tokio::test]
async fn test_streaming_chat_default_stream_signature_stored_before_done_emitted() {
    // Default streaming (no stream_options) on an attested model takes the
    // usage-strip gateway-signature path. The route must store the gateway
    // signature BEFORE emitting [DONE] (the marker is held back and appended
    // by the end-of-stream tail after the store), so a client that fetches
    // the signature the moment it sees [DONE] must never race the store.
    //
    // `axum_test` buffers the whole response body, which cannot discriminate
    // here: by the time the buffered body is handed back, the tail (and the
    // store) has already run regardless of ordering. Instead, drive the
    // router in-process and poll the SSE body frame-by-frame, issuing the
    // signature GET the instant the [DONE] line is decoded — before polling
    // any further frames. Without the [DONE] holdback the marker arrives in
    // an inline frame before the tail future (which stores the signature) has
    // run, and the GET deterministically misses.
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let (server, router, _pool, mock, _database) = setup_test_server_with_pool_and_router().await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10000000000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let model_name = "Qwen/Qwen3-30B-A3B-Instruct-2507";

    let request_body = serde_json::json!({
        "messages": [
            {
                "role": "user",
                "content": "Respond with only two words."
            }
        ],
        "stream": true,
        "model": model_name,
        "nonce": 44
    });
    let request_json = serde_json::to_string(&request_body).expect("Failed to serialize request");
    let expected_request_hash = compute_sha256(&request_json);

    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(request_json))
        .expect("request should build");
    let response = router
        .clone()
        .oneshot(request)
        .await
        .expect("router should serve the streaming request");
    assert_eq!(
        response.status(),
        axum::http::StatusCode::OK,
        "Streaming request should succeed"
    );

    // Poll the body frame-by-frame and stop the instant [DONE] is decoded.
    let mut body = response.into_body();
    let mut received: Vec<u8> = Vec::new();
    let mut saw_done = false;
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("stream frame should not error");
        let Some(data) = frame.data_ref() else {
            continue;
        };
        received.extend_from_slice(data);
        if String::from_utf8_lossy(&received).contains("data: [DONE]") {
            saw_done = true;
            break; // deliberately do NOT poll further frames before the GET
        }
    }
    let response_text = String::from_utf8(received).expect("SSE body should be UTF-8");
    assert!(saw_done, "stream should end with [DONE]: {response_text}");
    let expected_response_hash = compute_sha256(&response_text);

    let mut chat_id = None::<String>;
    for line in response_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            break;
        }
        if let Ok(StreamChunk::Chat(chat_chunk)) = serde_json::from_str::<StreamChunk>(data) {
            if chat_id.is_none() {
                chat_id = Some(chat_chunk.id.clone());
            }
            assert!(
                chat_chunk.usage.is_none(),
                "default stream must not forward populated usage: {data}"
            );
        }
    }
    let chat_id = chat_id.expect("Should have extracted chat_id from stream");

    // The signature GET is issued NOW — after [DONE] was decoded but before
    // the body stream is polled again — so nothing that runs after the
    // [DONE]-bearing frame can have stored the signature yet.
    let signature_request = axum::http::Request::builder()
        .method("GET")
        .uri(format!(
            "/v1/signature/{chat_id}?model={model_name}&signing_algo=ecdsa"
        ))
        .header("Authorization", format!("Bearer {api_key}"))
        .body(axum::body::Body::empty())
        .expect("signature request should build");
    let signature_response = router
        .clone()
        .oneshot(signature_request)
        .await
        .expect("router should serve the signature request");
    let signature_status = signature_response.status();
    let signature_bytes = signature_response
        .into_body()
        .collect()
        .await
        .expect("signature body should collect")
        .to_bytes();
    assert_eq!(
        signature_status,
        axum::http::StatusCode::OK,
        "Signature must be retrievable the instant [DONE] is decoded: {}",
        String::from_utf8_lossy(&signature_bytes)
    );

    let signature_json: serde_json::Value =
        serde_json::from_slice(&signature_bytes).expect("signature response should be JSON");
    let signature_text = signature_json
        .get("text")
        .and_then(|v| v.as_str())
        .expect("Signature response should have 'text' field");
    let hash_parts: Vec<&str> = signature_text.split(':').collect();
    assert_eq!(
        hash_parts.len(),
        2,
        "Signature text should contain two hashes separated by ':'"
    );
    assert_eq!(hash_parts[0], expected_request_hash);
    assert_eq!(
        hash_parts[1], expected_response_hash,
        "stored response hash must match the exact stripped SSE body returned to the client"
    );
    assert_eq!(
        signature_json
            .get("signature_kind")
            .and_then(|v| v.as_str()),
        Some("gateway"),
        "stripped streams are gateway-signed and must say so"
    );

    // Nothing may follow the [DONE]-bearing frame.
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("trailing frame should not error");
        if let Some(data) = frame.data_ref() {
            assert!(
                data.is_empty(),
                "no bytes may follow [DONE]: {:?}",
                String::from_utf8_lossy(data)
            );
        }
    }
    assert_eq!(
        mock.unpinned_chat_ids(),
        vec![chat_id],
        "the completion layer must release the provider pin before gateway signing"
    );
}

#[tokio::test]
async fn test_gateway_mutated_chat_uses_gateway_signatures_and_normalizes_upstream_params() {
    let (server, _pool, mock, _db) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;

    // 1. Out-of-order parallel tool results (both non-streaming and streaming)
    //    must reorder upstream messages, clear raw_body, and issue Gateway receipts
    //    over the original client bytes.
    for stream in [false, true] {
        let mut request_body = serde_json::json!({
            "model": model,
            "stream": stream,
            "messages": [
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "call_2", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_2", "content": "second"},
                {"role": "tool", "tool_call_id": "call_1", "content": "first"}
            ]
        });
        if stream {
            request_body["stream_options"] = serde_json::json!({ "continuous_usage_stats": true });
        }
        let request_text = serde_json::to_string(&request_body).unwrap();
        let response = server
            .post("/v1/chat/completions")
            .add_header("Authorization", format!("Bearer {api_key}"))
            .content_type("application/json")
            .bytes(Bytes::from(request_text.clone()))
            .await;
        assert_eq!(response.status_code(), 200, "stream={stream}");
        let response_text = response.text();
        let chat_id = if stream {
            first_stream_chat_id(&response_text)
        } else {
            serde_json::from_str::<serde_json::Value>(&response_text).unwrap()["id"]
                .as_str()
                .unwrap()
                .to_string()
        };

        let params = mock.last_chat_params().await.expect("provider called");
        assert!(
            params.raw_body.is_none(),
            "reordered request clears raw_body"
        );
        let tool_ids: Vec<_> = params
            .messages
            .iter()
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();
        assert_eq!(tool_ids, vec!["call_1", "call_2"]);
        assert_gateway_signatures(&server, &api_key, &chat_id, &request_text, &response_text).await;
    }

    // 2. Prior-turn `reasoning` alias must normalize to `reasoning_content` and gateway-sign.
    let reasoning_body = serde_json::json!({
        "model": model,
        "stream": false,
        "messages": [
            {"role": "assistant", "content": "done", "reasoning": "prior thought"},
            {"role": "user", "content": "follow up"}
        ]
    });
    let reasoning_text = serde_json::to_string(&reasoning_body).unwrap();
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(reasoning_text.clone()))
        .await;
    assert_eq!(response.status_code(), 200);
    let response_text = response.text();
    let chat_id = serde_json::from_str::<serde_json::Value>(&response_text).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let params = mock.last_chat_params().await.expect("provider called");
    assert!(params.raw_body.is_none());
    assert_eq!(
        params.messages[0].reasoning_content.as_deref(),
        Some("prior thought")
    );
    assert_gateway_signatures(&server, &api_key, &chat_id, &reasoning_text, &response_text).await;

    // 3. `developer` role must normalize to `system` upstream and gateway-sign.
    let developer_body = serde_json::json!({
        "model": model,
        "stream": false,
        "messages": [
            {"role": "developer", "content": "system prompt"},
            {"role": "user", "content": "hi"}
        ]
    });
    let developer_text = serde_json::to_string(&developer_body).unwrap();
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .content_type("application/json")
        .bytes(Bytes::from(developer_text.clone()))
        .await;
    assert_eq!(response.status_code(), 200);
    let response_text = response.text();
    let chat_id = serde_json::from_str::<serde_json::Value>(&response_text).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let params = mock.last_chat_params().await.expect("provider called");
    assert!(params.raw_body.is_none());
    assert_eq!(
        params.messages[0].role,
        inference_providers::MessageRole::System
    );
    assert_gateway_signatures(&server, &api_key, &chat_id, &developer_text, &response_text).await;

    // 4. Legacy `/v1/completions` must strip reserved internal encryption marker keys from body JSON.
    let text_response = server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&serde_json::json!({
            "model": model,
            "prompt": "hello",
            "x_signing_algo": "ecdsa",
            "x_client_pub_key": "04".repeat(65),
            "x_model_pub_key": "04".repeat(65),
            "x_encryption_version": "1",
            "x_encrypt_all_fields": "true"
        }))
        .await;
    assert_eq!(text_response.status_code(), 200);
    let params = mock.last_chat_params().await.expect("provider called");
    for key in [
        "x_signing_algo",
        "x_client_pub_key",
        "x_model_pub_key",
        "x_encryption_version",
        "x_encrypt_all_fields",
    ] {
        assert!(
            !params.extra.contains_key(key),
            "/v1/completions must strip {key} before dispatching upstream"
        );
    }
}
