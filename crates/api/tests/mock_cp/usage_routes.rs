//! Every metered route publishes exactly one usage message per request, under an id of its
//! own. The routes that sign their output write the signatures to the platform before the
//! response ends, so their message does not carry them (`signature_sync` covers the fallback
//! to the message).

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{CatalogModelFixture, GrantFixture};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use serde_json::{json, Value};
use std::sync::Arc;

pub(crate) const RERANKER: &str = "Qwen/Qwen3-Reranker-0.6B";
pub(crate) const EMBEDDING: &str = "Qwen/Qwen3-Embedding-0.6B";
pub(crate) const IMAGE: &str = "Qwen/Qwen-Image-2512";
pub(crate) const AUDIO: &str = "test-audio-transcription/Whisper";

pub(crate) async fn stack() -> Stack {
    let stack = Stack::start_with(StackOptions {
        enable_anthropic_messages: true,
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(RERANKER, 1_000, 0),
            CatalogModelFixture::listed(EMBEDDING, 1_000, 0),
            CatalogModelFixture::listed(IMAGE, 0, 0),
            CatalogModelFixture::listed(AUDIO, 1_000, 0),
        ],
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(
            AUDIO.to_string(),
            stack.provider.clone() as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )
        .await;
    stack.provider.use_provider_tee_signatures();
    stack
}

/// Each case is one request; `kind` is the product it is admitted and billed as, `signs`
/// whether the route attaches signatures.
pub(crate) struct Case {
    pub name: &'static str,
    pub path: &'static str,
    pub body: Value,
    kind: &'static str,
    signs: bool,
}

pub(crate) fn cases() -> Vec<Case> {
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]});
    let mut chat_stream = chat.clone();
    chat_stream["stream"] = json!(true);
    chat_stream["stream_options"] = json!({"include_usage": true});
    vec![
        Case {
            name: "chat",
            path: "/v1/chat/completions",
            body: chat,
            kind: "chat",
            signs: true,
        },
        Case {
            name: "chat stream",
            path: "/v1/chat/completions",
            body: chat_stream,
            kind: "chat",
            signs: true,
        },
        Case {
            name: "text",
            path: "/v1/completions",
            body: json!({"model": MODEL, "prompt": "Hello"}),
            kind: "completion",
            signs: true,
        },
        Case {
            name: "text stream",
            path: "/v1/completions",
            body: json!({"model": MODEL, "prompt": "Hello", "stream": true}),
            kind: "completion",
            signs: true,
        },
        Case {
            name: "messages",
            path: "/v1/messages?beta=true",
            body: json!({"model": MODEL, "max_tokens": 50,
                "messages": [{"role": "user", "content": "Hello"}]}),
            kind: "chat",
            signs: true,
        },
        Case {
            name: "responses",
            path: "/v1/responses",
            body: json!({"model": MODEL, "input": "Hi", "stream": false, "max_output_tokens": 10}),
            kind: "chat",
            signs: true,
        },
        Case {
            name: "score",
            path: "/v1/score",
            body: json!({"model": RERANKER, "text_1": "Hello world", "text_2": "Hi there"}),
            kind: "embedding",
            signs: false,
        },
        Case {
            name: "rerank",
            path: "/v1/rerank",
            body: json!({"model": RERANKER, "query": "capital of France?",
                "documents": ["Brasilia", "Paris"]}),
            kind: "embedding",
            signs: false,
        },
        Case {
            name: "embeddings",
            path: "/v1/embeddings",
            body: json!({"model": EMBEDDING, "input": "Hello world"}),
            kind: "embedding",
            signs: true,
        },
        Case {
            name: "images",
            path: "/v1/images/generations",
            body: json!({"model": IMAGE, "prompt": "A sunset", "n": 1,
                "response_format": "b64_json"}),
            kind: "image",
            signs: true,
        },
    ]
}

/// The record is billed to the key's own organization, workspace and key.
pub(crate) fn assert_attributed(message: &Value, grant: &GrantFixture) {
    for (got, want) in [
        (&message["header"]["org_id"], grant.organization_id),
        (&message["payload"]["workspace_id"], grant.workspace_id),
        (&message["payload"]["api_key_id"], grant.api_key_id),
    ] {
        assert_eq!(got, &want.to_string(), "{message}");
    }
}

#[tokio::test]
async fn every_metered_route_publishes_one_record_under_its_request_id() {
    let stack = stack().await;
    let (key, grant) = stack.tenant("routes").await;

    let cases = cases();
    for (index, case) in cases.iter().enumerate() {
        let mark = stack.cp.mark().await;
        // One admission call per request on every metered route, and nothing else after it.
        let response = stack
            .admitted_once(
                stack
                    .post(&key, case.path, case.body.clone())
                    .add_header("x-api-key", &key)
                    .add_header("anthropic-version", "2023-06-01"),
            )
            .await;
        assert_eq!(
            response.status_code(),
            200,
            "{}: {}",
            case.name,
            response.text()
        );
        // A streamed body is read to its end before the record is written.
        let _ = response.text();
        crate::request_id::assert_request_id_headers(&response);

        let messages = stack.published(index + 1).await;
        assert_eq!(
            messages.len(),
            index + 1,
            "{}: one message per request",
            case.name
        );
        let message = &messages[index];
        assert_eq!(message["payload"]["product"], case.kind, "{}", case.name);
        assert_eq!(
            (
                message["header"]["type"].as_str(),
                message["header"]["schema_version"].as_i64()
            ),
            (Some("usage"), Some(3)),
            "{}",
            case.name
        );
        assert_attributed(message, &grant);
        assert_eq!(
            message["payload"]["request_id"],
            response.header("inference-id").to_str().unwrap(),
            "{}: the record is the request's",
            case.name
        );
        let writes = stack
            .cp
            .outbound_since(mark)
            .await
            .iter()
            .filter(|call| call.starts_with("PUT"))
            .count();
        assert_eq!(
            writes > 0,
            case.signs,
            "{}: a signing route writes its signatures",
            case.name
        );
        assert!(
            !message.to_string().contains("signing_algo"),
            "{}: a record carries no signature",
            case.name
        );
    }
    let all = stack.published_exactly(cases.len()).await;
    let mut ids: Vec<&Value> = all.iter().map(|m| &m["payload"]["request_id"]).collect();
    ids.sort_by_key(|v| v.to_string());
    ids.dedup();
    assert_eq!(ids.len(), cases.len(), "every request has its own id");
}

#[tokio::test]
async fn an_audio_transcription_publishes_one_message() {
    let stack = stack().await;
    let (key, grant) = stack.tenant("audio").await;
    let response = stack
        .admitted_once(
            stack
                .server
                .post("/v1/audio/transcriptions")
                .add_header("Authorization", format!("Bearer {key}"))
                .multipart(
                    axum_test::multipart::MultipartForm::new()
                        .add_part(
                            "file",
                            axum_test::multipart::Part::bytes(vec![0u8; 100 * 1024])
                                .file_name("test.mp3")
                                .mime_type("audio/mpeg"),
                        )
                        .add_text("model", AUDIO),
                ),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    crate::request_id::assert_request_id_headers(&response);
    let messages = stack.published_exactly(1).await;
    assert_eq!(messages[0]["payload"]["product"], "audio");
    assert_attributed(&messages[0], &grant);
    assert_eq!(
        messages[0]["payload"]["request_id"],
        response.header("inference-id").to_str().unwrap()
    );
}
