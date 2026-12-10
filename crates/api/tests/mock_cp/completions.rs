//! Inference through the mock cloud-platform: the happy paths and the error codes a client
//! sees, with the catalog served by the platform.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::CatalogModelFixture;
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::sync::Arc;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

#[tokio::test]
async fn chat_completion_returns_the_answer_and_one_usage_event() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("chat").await;

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL);
    assert!(body["usage"]["total_tokens"].as_i64().unwrap() > 0);

    crate::request_id::assert_request_id_headers(&response);
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["product"], "chat");
    assert_eq!(
        usage[0]["payload"]["request_id"],
        response.header("inference-id").to_str().unwrap()
    );
    assert_eq!(
        crate::records::qty(&usage[0], "input_tokens"),
        body["usage"]["prompt_tokens"].as_u64()
    );
    assert_eq!(
        crate::records::qty(&usage[0], "output_tokens"),
        body["usage"]["completion_tokens"].as_u64()
    );
}

#[tokio::test]
async fn a_streamed_completion_ends_with_done_and_records_usage_after_the_stream() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("stream").await;
    let mut body = hello();
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 200);
    let text = response.text();
    assert!(text.contains("data: [DONE]"), "{text}");
    assert!(text.contains("\"usage\""), "include_usage is honored");

    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["product"], "chat");
    assert_eq!(usage[0]["payload"]["admission"]["final"], true);
    assert!(crate::records::qty(&usage[0], "output_tokens").unwrap() > 0);
}

#[tokio::test]
async fn chat_rejects_retired_encryption_versions_before_inference() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("chat-e2ee").await;
    for version in [None, Some("1"), Some("2")] {
        let mut request = stack
            .chat(&key, hello())
            .add_header("X-Signing-Algo", "ed25519")
            .add_header("X-Client-Pub-Key", "ab".repeat(32));
        if let Some(version) = version {
            request = request.add_header("X-Encryption-Version", version);
        }
        let response = stack.admitted_once(request).await;
        assert_eq!(response.status_code(), 400, "version {version:?}");
        assert!(response
            .text()
            .contains("below minimum supported version 3"));
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn chat_accepts_v3_for_json_and_streaming_responses() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("chat-v3").await;
    for (algo, client_key, stream) in [
        ("ed25519", "ab".repeat(32), false),
        ("ecdsa", "cd".repeat(64), true),
    ] {
        let mut body = hello();
        body["stream"] = json!(stream);
        let request = stack
            .chat(&key, body)
            .add_header("X-Signing-Algo", algo)
            .add_header("X-Client-Pub-Key", client_key.as_str())
            .add_header("X-Encryption-Version", "3");
        let response = stack.admitted_once(request).await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
        let params = stack.provider.last_chat_params().await.unwrap();
        assert_eq!(params.extra["x_encryption_version"], "3");
        assert_eq!(params.extra["x_signing_algo"], algo);
        assert_eq!(params.extra["x_client_pub_key"], client_key);
        if stream {
            assert!(response.text().contains("data: [DONE]"));
        } else {
            assert!(response.json::<Value>()["choices"].is_array());
        }
    }
}

#[tokio::test]
async fn a_text_completion_is_metered_like_a_chat_completion() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("text").await;
    let response = stack
        .server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
        .json(&json!({"model": MODEL, "prompt": "Hello"}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["model_id"], MODEL);
    // Admitted as a text completion.
    assert_eq!(usage[0]["payload"]["product"], "completion");
}

#[tokio::test]
async fn a_model_the_catalog_does_not_list_is_400_on_the_model_param_and_costs_nothing() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("nomodel").await;
    let mut body = hello();
    body["model"] = json!("nobody/serves-this");

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(response.json::<Value>()["error"]["param"], "model");
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    // The admitted request ends with nothing billed: one `not_billed` final, no meters.
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["status"], "not_billed");
    assert_eq!(usage[0]["payload"]["meters"], json!([]));
    assert_eq!(
        usage[0]["payload"]["admission"]["billed_attempts"],
        json!([])
    );
}

#[tokio::test]
async fn an_alias_resolves_to_the_canonical_model_and_usage_names_the_canonical_one() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST)
                .alias("fast-qwen"),
        ],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("alias").await;
    let mut body = hello();
    body["model"] = json!("fast-qwen");

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(stack.published(1).await[0]["payload"]["model_id"], MODEL);
}

#[tokio::test]
async fn the_model_list_is_the_platforms_catalog() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed("zai-org/GLM-4.6", 5, 6),
            CatalogModelFixture::listed("hidden/model", 1, 1).unlisted(),
        ],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("list").await;
    let response = stack
        .server
        .get("/v1/models")
        .add_header("Authorization", format!("Bearer {key}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let ids: Vec<String> = response.json::<Value>()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(ids.contains(&MODEL.to_string()) && ids.contains(&"zai-org/GLM-4.6".to_string()));
    assert!(
        !ids.contains(&"hidden/model".to_string()),
        "unlisted models stay out of the list"
    );
}

#[tokio::test]
async fn provider_overload_is_429_and_records_no_usage() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("overload").await;
    stack
        .provider
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "busy".into(),
            is_external: false,
        }))
        .await;

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 429);
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "service_overloaded"
    );
    assert!(
        stack.usage.sent().is_empty(),
        "a failed request is not billed"
    );
}

#[tokio::test]
async fn a_malformed_body_is_400_after_admission_and_before_the_provider() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("badbody").await;
    let response = stack.chat(&key, json!({"model": MODEL})).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

#[tokio::test]
async fn an_unlisted_model_needs_the_platforms_grant_read_with_the_callers_key() {
    let hidden = "private/unlisted-model";
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(hidden, 1, 2).unlisted(),
        ],
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_providers(vec![(
            hidden.to_string(),
            stack.provider.clone() as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )])
        .await;
    let (granted, _) = stack.tenant("granted").await;
    let (denied, _) = stack.tenant("denied").await;
    let body = json!({"model": hidden, "messages": [{"role": "user", "content": "Hello"}]});

    stack.cp.model_access(&denied, false).await;
    let response = stack.chat(&denied, body.clone()).await;
    assert!(
        response.status_code().is_client_error(),
        "{}",
        response.text()
    );
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    stack.cp.model_access(&granted, true).await;
    let response = stack.chat(&granted, body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let asked = stack
        .cp
        .bearers("GET", "/v1/internal/catalog/model-access")
        .await;
    assert_eq!(
        asked,
        vec![denied, granted],
        "each grant is read with the caller's own key"
    );
}
