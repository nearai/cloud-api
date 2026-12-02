//! With the usage queue installed, the id a route exposes is the id of the
//! one message published for its usage record, and nothing is written to the database.

use crate::common::*;
use api::models::BatchUpdateModelApiRequest;
use serde_json::{json, Value};
use services::usage_sink::{install_from_config, MemorySink, UsageSinkConfig};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

/// Installs an in-memory usage queue for the test process.
fn install() -> Arc<MemorySink> {
    let sink = Arc::new(MemorySink::default());
    install_from_config(
        UsageSinkConfig {
            max_attempts: 3,
            queue_url: "queue-location".into(),
            credentials_url: "http://127.0.0.1:9912".into(),
            region: "us-east-1".into(),
        },
        sink.clone(),
        Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
    );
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

async fn tenant(server: &axum_test::TestServer) -> Tenant {
    let org = setup_org_with_credits(server, 10_000_000_000i64).await;
    let key = get_api_key_for_org(server, org.id.clone()).await;
    let sink = install();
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
    let (server, _pool, _mock, _database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server).await;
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
    let (server, _pool, _mock, _database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server).await;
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
    let (server, _pool, _mock, _database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server).await;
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
    let (server, _pool, _mock, _database) = setup_test_server_with_pool_and_config(|config| {
        config.external_providers.enable_anthropic_messages = true;
    })
    .await;
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server).await;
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
    let (server, _pool, mock, database) = setup_test_server_with_pool().await;
    mock.use_provider_tee_signatures();
    let model = setup_qwen_model(&server).await;
    let tenant = tenant(&server).await;
    let response = server
        .post("/v1/responses")
        .add_header("Authorization", format!("Bearer {}", tenant.key))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&json!({"model": model, "input": "Hi", "stream": false, "max_output_tokens": 10}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = header(&response, "inference-id");
    // The confirmation used the publish result: no row exists in the database for it.
    let messages = published(&tenant.sink, 1).await;
    assert_one_message(&messages, &id, "chat_completion_stream");
    // The provider signatures of the round leave in its message, not in the database.
    let signatures = messages[0]["usage"]["signatures"]
        .as_array()
        .expect("the round carries its signatures");
    assert!(!signatures.is_empty());
    assert_eq!(stored_signatures(&database, signatures).await, 0);
}

#[tokio::test]
async fn score_rerank_embeddings_and_image_headers_are_the_published_ids() {
    let (server, _pool, _mock, _database) = setup_test_server_with_pool().await;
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
    let tenant = tenant(&server).await;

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
    let (server, pool, mock, _database) = setup_test_server_with_pool().await;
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
    let tenant = tenant(&server).await;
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

const INTERNAL_USAGE_TOKEN: &str = "test-internal-secret";

struct Reporter {
    server: axum_test::TestServer,
    database: Arc<database::Database>,
    sink: Arc<MemorySink>,
    identity: Value,
    org_id: Uuid,
}

async fn reporter() -> Reporter {
    let (server, database) = setup_test_server_with_config_and_database(|config| {
        config.internal_usage_token = Some(INTERNAL_USAGE_TOKEN.to_string());
    })
    .await;
    setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let workspace = list_workspaces(&server, org.id.clone())
        .await
        .first()
        .expect("a default workspace")
        .id
        .clone();
    let key = create_api_key_in_workspace(&server, workspace.clone(), "reporter".to_string()).await;
    let sink = install();
    Reporter {
        identity: json!({
            "organization_id": org.id,
            "workspace_id": workspace,
            "api_key_id": key.id,
        }),
        org_id: Uuid::parse_str(&org.id).unwrap(),
        server,
        database,
        sink,
    }
}

impl Reporter {
    fn body(&self, usage: Value) -> Value {
        let mut body = usage;
        for (key, value) in self.identity.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    }

    async fn post(&self, body: &Value) -> axum_test::TestResponse {
        self.server
            .post("/v1/internal/usage")
            .add_header("Authorization", format!("Bearer {INTERNAL_USAGE_TOKEN}"))
            .json(body)
            .await
    }

    async fn rows(&self) -> i64 {
        self.database
            .pool()
            .get()
            .await
            .unwrap()
            .query_one(
                "SELECT count(*) FROM organization_usage_log WHERE organization_id = $1",
                &[&self.org_id],
            )
            .await
            .unwrap()
            .get(0)
    }
}

#[tokio::test]
async fn reported_usage_is_published_unchanged_and_never_stored() {
    let reporter = reporter().await;
    let mut body = reporter.body(json!({
        "type": "chat_completion",
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_tokens": 20,
        "id": "report-0001",
        "served_provider_tier": "near",
        "served_provider_type": "vllm",
        "discount_to_user": 0.1
    }));
    // The reporter's own ceiling allows it; the message carries it as sent.
    body["admission_id"] = Value::Null;
    let response = reporter.post(&body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // The answer has the fields it always had, priced as before (with the discount).
    let answer: Value = response.json();
    assert_eq!(answer["type"], "chat_completion");
    assert_eq!(answer["model"], "Qwen/Qwen3-30B-A3B-Instruct-2507");
    assert_eq!(answer["input_tokens"], 100);
    assert_eq!(answer["output_tokens"], 50);
    assert_eq!(answer["total_tokens"], 150);
    assert_eq!(answer["cache_read_tokens"], 20);
    for field in [
        "id",
        "input_cost",
        "output_cost",
        "total_cost",
        "total_cost_display",
        "created_at",
    ] {
        assert!(!answer[field].is_null(), "{field} is present");
    }

    // One version 1 message with the body as sent, and nothing in the database.
    let messages = published(&reporter.sink, 1).await;
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["v"], 1);
    assert_eq!(messages[0]["type"], "usage");
    assert_eq!(messages[0]["producer"], "cloud-api");
    let usage = &messages[0]["usage"];
    for (key, value) in body.as_object().unwrap() {
        if !value.is_null() {
            assert_eq!(&usage[key], value, "{key}");
        }
    }
    assert_eq!(reporter.rows().await, 0, "no usage row is written");
}

#[tokio::test]
async fn a_report_that_cannot_be_published_gets_a_server_error() {
    let reporter = reporter().await;
    reporter
        .sink
        .fail_next
        .store(100, std::sync::atomic::Ordering::SeqCst);
    let response = reporter
        .post(&reporter.body(json!({
            "type": "embedding",
            "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "input_tokens": 10,
            "id": "report-0002"
        })))
        .await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    let answer: Value = response.json();
    assert_eq!(answer["error"]["type"], "internal_server_error");
    assert!(reporter.sink.sent().is_empty());
    assert_eq!(reporter.rows().await, 0);
}

#[tokio::test]
async fn invalid_reports_keep_their_client_errors_and_publish_nothing() {
    let reporter = reporter().await;
    for (usage, status) in [
        (
            json!({"type": "chat_completion", "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
                "input_tokens": 0, "output_tokens": 0, "id": "report-0003"}),
            400,
        ),
        (
            json!({"type": "chat_completion", "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
                "input_tokens": 5, "output_tokens": 1, "id": ""}),
            400,
        ),
        (
            json!({"type": "chat_completion", "model": "no-such-model",
                "input_tokens": 5, "output_tokens": 1, "id": "report-0004"}),
            404,
        ),
    ] {
        let response = reporter.post(&reporter.body(usage)).await;
        assert_eq!(response.status_code(), status, "{}", response.text());
    }
    let mut over_ceiling = reporter.body(json!({"type": "chat_completion",
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "input_tokens": 5, "output_tokens": 1,
        "id": "report-0005", "discount_to_user": 0.99}));
    over_ceiling["discount_to_user"] = json!(0.99);
    assert_eq!(reporter.post(&over_ceiling).await.status_code(), 400);
    assert!(reporter.sink.sent().is_empty());
    assert_eq!(reporter.rows().await, 0);
}

#[tokio::test]
async fn a_report_naming_an_admission_is_published_without_it() {
    let reporter = reporter().await;
    let mut body = reporter.body(json!({
        "type": "embedding",
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "input_tokens": 10,
        "id": "report-0006"
    }));
    body["admission_id"] = json!(Uuid::new_v4().to_string());
    let response = reporter.post(&body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let messages = published(&reporter.sink, 1).await;
    assert_eq!(messages.len(), 1);
    let usage = messages[0]["usage"].as_object().unwrap();
    assert!(!usage.contains_key("admission_id"));
    assert_eq!(usage["id"], "report-0006");
    assert_eq!(usage["input_tokens"], 10);
    assert_eq!(reporter.rows().await, 0, "no usage row is written");
}

/// How many signatures the database holds for the chat ids a message carries signatures of.
async fn stored_signatures(database: &database::Database, signatures: &[Value]) -> i64 {
    let ids: Vec<String> = signatures
        .iter()
        .map(|s| s["chat_id"].as_str().unwrap().to_string())
        .collect();
    database
        .pool()
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT count(*) FROM chat_signatures WHERE chat_id = ANY($1)",
            &[&ids],
        )
        .await
        .unwrap()
        .get(0)
}

/// Each route sends one message that carries its signatures, and writes none of them to
/// the database.
#[tokio::test]
async fn every_signing_route_sends_its_signatures_in_its_one_message() {
    let (server, _pool, mock, database) = setup_test_server_with_pool_and_config(|config| {
        config.external_providers.enable_anthropic_messages = true;
    })
    .await;
    mock.use_provider_tee_signatures();
    let model = setup_qwen_model(&server).await;
    setup_qwen_image_model(&server).await;
    let tenant = tenant(&server).await;

    let chat = json!({"model": model, "messages": [{"role": "user", "content": "Hello"}]});
    let chat_stream = json!({"model": model, "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "Hello"}]});
    let text = json!({"model": model, "prompt": "Hello"});
    let text_stream = json!({"model": model, "prompt": "Hello", "stream": true});
    let image = json!({"model": "Qwen/Qwen-Image-2512", "prompt": "A sunset", "n": 1,
        "response_format": "b64_json"});
    let messages = json!({"model": model, "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello"}]});
    let cases = [
        ("chat", "/v1/chat/completions", chat),
        ("chat stream", "/v1/chat/completions", chat_stream),
        ("text", "/v1/completions", text),
        ("text stream", "/v1/completions", text_stream),
        ("images", "/v1/images/generations", image),
        ("messages", "/v1/messages?beta=true", messages),
    ];
    for (index, (name, path, body)) in cases.into_iter().enumerate() {
        let response = server
            .post(path)
            .add_header("Authorization", format!("Bearer {}", tenant.key))
            .add_header("x-api-key", &tenant.key)
            .add_header("anthropic-version", "2023-06-01")
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&body)
            .await;
        assert_eq!(response.status_code(), 200, "{name}: {}", response.text());
        let _ = response.text();
        let sent = published(&tenant.sink, index + 1).await;
        assert_eq!(sent.len(), index + 1, "{name}: one message per request");
        let signatures = sent[index]["usage"]["signatures"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: the message carries its signatures"));
        assert!(!signatures.is_empty(), "{name}");
        assert_eq!(
            stored_signatures(&database, signatures).await,
            0,
            "{name}: no signature is written to the database"
        );
    }
}
