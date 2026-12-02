//! For an organization on the queue usage sink, the id a route exposes is the id of the
//! one message published for its usage record, and nothing is written to the database.

use crate::common::*;
use api::models::BatchUpdateModelApiRequest;
use serde_json::{json, Value};
use services::usage_sink::{
    install_from_config, AdmissionModes, MemorySink, OrgSelection, SinkMode, UsageSinkConfig,
};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

struct Off;
impl AdmissionModes for Off {
    fn mode(&self, _: Uuid) -> Option<services::usage::budget::policy::AdmissionMode> {
        Some(services::usage::budget::policy::AdmissionMode::Off)
    }
}

/// Puts `org_id` on the queue sink, with an in-memory queue.
fn install(database: &Arc<database::Database>, org_id: &str) -> Arc<MemorySink> {
    let sink = Arc::new(MemorySink::default());
    let org = Uuid::parse_str(org_id).unwrap();
    install_from_config(
        UsageSinkConfig {
            mode: SinkMode::Sqs,
            orgs: OrgSelection::Some([org].into_iter().collect()),
            max_attempts: 3,
            queue_url: Some("queue-location".into()),
            credentials_url: None,
            region: None,
        },
        sink.clone(),
        Arc::new(database::repositories::ModelRepository::new(
            database.pool().clone(),
        )) as Arc<dyn services::usage::ModelRepository>,
        Some(Arc::new(Off)),
        Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
    )
    .expect("sink installed");
    sink
}

/// The messages published so far, once at least `count` have arrived (a streamed record
/// is written after the response ends).
async fn published(sink: &MemorySink, count: usize) -> Vec<Value> {
    for _ in 0..100 {
        let sent = sink.sent();
        if sent.len() >= count {
            return sent
                .iter()
                .map(|body| serde_json::from_str(body).unwrap())
                .collect();
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!(
        "expected {count} published messages, got {}",
        sink.sent().len()
    );
}

fn header(response: &axum_test::TestResponse, name: &str) -> String {
    response
        .header(name)
        .to_str()
        .unwrap_or_else(|_| panic!("{name} header"))
        .to_string()
}

struct Tenant {
    key: String,
    sink: Arc<MemorySink>,
}

async fn tenant(server: &axum_test::TestServer, database: &Arc<database::Database>) -> Tenant {
    let org = setup_org_with_credits(server, 10_000_000_000i64).await;
    let key = get_api_key_for_org(server, org.id.clone()).await;
    let sink = install(database, &org.id);
    Tenant { key, sink }
}

fn assert_one_message(messages: &[Value], header_id: &str, kind: &str) {
    assert_eq!(messages.len(), 1, "one message per record");
    let usage = &messages[0]["usage"];
    assert_eq!(
        usage["inference_id"], header_id,
        "header id is the published id"
    );
    assert_eq!(usage["inference_type"], kind);
    assert_eq!(messages[0]["producer"], "cloud-api");
    assert_eq!(messages[0]["v"], 2);
}

#[tokio::test]
async fn chat_completion_header_is_the_published_id() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server, &database).await;
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {}", tenant.key))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&json!({"model": model, "messages": [{"role": "user", "content": "Hello"}]}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = header(&response, "inference-id");
    assert_one_message(&published(&tenant.sink, 1).await, &id, "chat_completion");
}

#[tokio::test]
async fn streamed_chat_completion_header_is_the_published_id() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server, &database).await;
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {}", tenant.key))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&json!({"model": model, "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "Hello"}]}))
        .await;
    assert_eq!(response.status_code(), 200);
    let _ = response.text();
    let id = header(&response, "inference-id");
    assert_one_message(
        &published(&tenant.sink, 1).await,
        &id,
        "chat_completion_stream",
    );
}

#[tokio::test]
async fn text_completion_header_is_the_published_id() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server, &database).await;
    for (stream, kind) in [(false, "chat_completion"), (true, "chat_completion_stream")] {
        let before = tenant.sink.sent().len();
        let response = server
            .post("/v1/completions")
            .add_header("Authorization", format!("Bearer {}", tenant.key))
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&json!({"model": model, "prompt": "Hello", "stream": stream}))
            .await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
        let _ = response.text();
        let id = header(&response, "inference-id");
        let messages = published(&tenant.sink, before + 1).await;
        assert_one_message(&messages[before..], &id, kind);
    }
}

#[tokio::test]
async fn messages_chat_compat_header_is_the_published_id() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool_and_config(|config| {
        config.external_providers.enable_anthropic_messages = true;
    })
    .await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server, &database).await;
    let response = server
        .post("/v1/messages?beta=true")
        .add_header("x-api-key", &tenant.key)
        .add_header("anthropic-version", "2023-06-01")
        .json(&json!({"model": model, "max_tokens": 50,
            "messages": [{"role": "user", "content": "Hello"}]}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = header(&response, "inference-id");
    assert_one_message(&published(&tenant.sink, 1).await, &id, "chat_completion");
}

#[tokio::test]
async fn typed_response_ids_are_the_published_ids() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server, &database).await;
    let response = server
        .post("/v1/responses")
        .add_header("Authorization", format!("Bearer {}", tenant.key))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&json!({"model": model, "input": "Hi", "stream": false, "max_output_tokens": 10}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = header(&response, "inference-id");
    // The confirmation used the publish result: no row exists in the database for it.
    assert_one_message(
        &published(&tenant.sink, 1).await,
        &id,
        "chat_completion_stream",
    );
}

#[tokio::test]
async fn score_rerank_embeddings_and_image_headers_are_the_published_ids() {
    let (server, _pool, _mock, database) = setup_test_server_with_pool().await;
    setup_qwen_reranker_model(&server).await;
    setup_rerank_model(&server).await;
    setup_qwen_image_model(&server).await;
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        "Qwen/Qwen3-Embedding-0.6B".to_string(),
        serde_json::from_value(json!({
            "inputCostPerToken": {"amount": 1000000, "currency": "USD"},
            "outputCostPerToken": {"amount": 0, "currency": "USD"},
            "costPerImage": {"amount": 0, "currency": "USD"},
            "modelDisplayName": "Qwen3 Embedding",
            "modelDescription": "Qwen3 text embedding model",
            "contextLength": 32768,
            "maxOutputLength": 1024,
            "verifiable": false,
            "isActive": true
        }))
        .unwrap(),
    );
    seed_models(&server, batch, get_session_id()).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let tenant = tenant(&server, &database).await;

    let cases = [
        (
            "/v1/score",
            json!({"model": "Qwen/Qwen3-Reranker-0.6B", "text_1": "Hello world", "text_2": "Hi there"}),
            "score",
        ),
        (
            "/v1/rerank",
            json!({"model": "Qwen/Qwen3-Reranker-0.6B", "query": "capital of France?",
                "documents": ["Brasilia", "Paris"]}),
            "rerank",
        ),
        (
            "/v1/embeddings",
            json!({"model": "Qwen/Qwen3-Embedding-0.6B", "input": "Hello world"}),
            "embedding",
        ),
        (
            "/v1/images/generations",
            json!({"model": "Qwen/Qwen-Image-2512", "prompt": "A sunset", "n": 1,
                "response_format": "b64_json"}),
            "image_generation",
        ),
    ];
    for (index, (path, body, kind)) in cases.into_iter().enumerate() {
        let response = server
            .post(path)
            .add_header("Authorization", format!("Bearer {}", tenant.key))
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&body)
            .await;
        assert_eq!(response.status_code(), 200, "{path}: {}", response.text());
        let id = header(&response, "inference-id");
        let messages = published(&tenant.sink, index + 1).await;
        assert_one_message(&messages[index..=index], &id, kind);
    }
}

#[tokio::test]
async fn audio_transcription_header_is_the_published_id() {
    let (server, pool, mock, database) = setup_test_server_with_pool().await;
    let model = format!("test-audio-transcription/Whisper-{}", Uuid::new_v4());
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        model.clone(),
        serde_json::from_value(json!({
            "inputCostPerToken": {"amount": 1000000, "currency": "USD"},
            "outputCostPerToken": {"amount": 0, "currency": "USD"},
            "costPerImage": {"amount": 0, "currency": "USD"},
            "modelDisplayName": "Test Model for Audio",
            "modelDescription": "Test model for audio transcription",
            "contextLength": 4096,
            "maxOutputLength": 1024,
            "verifiable": false,
            "isActive": true,
            "inputModalities": ["text"],
            "outputModalities": ["text"]
        }))
        .unwrap(),
    );
    seed_models(&server, batch, get_session_id()).await;
    let provider: Arc<dyn inference_providers::InferenceProvider + Send + Sync> = mock;
    pool.register_provider(model.clone(), provider).await;
    let tenant = tenant(&server, &database).await;
    let response = server
        .post("/v1/audio/transcriptions")
        .add_header("Authorization", format!("Bearer {}", tenant.key))
        .multipart(
            axum_test::multipart::MultipartForm::new()
                .add_part(
                    "file",
                    axum_test::multipart::Part::bytes(vec![0u8; 100 * 1024])
                        .file_name("test.mp3")
                        .mime_type("audio/mpeg"),
                )
                .add_text("model", model),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = header(&response, "inference-id");
    assert_one_message(
        &published(&tenant.sink, 1).await,
        &id,
        "audio_transcription",
    );
}
