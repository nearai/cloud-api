//! One server-minted request id per customer request. It is minted at the outermost layer,
//! ignores whatever the client sends as `x-request-id`, is the id of the `x-request-id` and
//! `Inference-Id` response headers on every response, and is the id every inner call carries:
//! the cloud-platform calls and the call to the inference backend.
//!
//! The ZDR canary (`zdr_canary.rs`) puts a client `x-request-id` marker on its requests and
//! searches the logs and every outbound call for it.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, CatalogModelFixture};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::mock::MockProvider;
use inference_providers::SystemOneResponseWithBytes;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;
use uuid::Uuid;

const RERANKER: &str = "Qwen/Qwen3-Reranker-0.6B";
const EMBEDDING: &str = "Qwen/Qwen3-Embedding-0.6B";
const IMAGE: &str = "Qwen/Qwen-Image-2512";
const AUDIO: &str = "request-id/Whisper";
const PRIVACY: &str = "openai/privacy-filter";
const DECISIONS: &str = "typesafe/request-id";

/// The id of a response: a UUIDv7 that is both `x-request-id` and `Inference-Id`.
pub fn assert_request_id_headers(response: &axum_test::TestResponse) -> Uuid {
    let read = |name: &str| {
        response
            .maybe_header(name)
            .unwrap_or_else(|| panic!("a response carries {name}"))
            .to_str()
            .unwrap()
            .to_string()
    };
    let id = read("x-request-id");
    assert_eq!(
        id,
        read("inference-id"),
        "Inference-Id aliases x-request-id"
    );
    let parsed = Uuid::parse_str(&id).expect("x-request-id is a UUID");
    assert_eq!(parsed.get_version_num(), 7, "the minted id is a v7 UUID");
    assert_eq!(parsed.to_string(), id, "lower-case hyphenated");
    parsed
}

async fn stack() -> Stack {
    let stack = Stack::start_with(StackOptions {
        enable_anthropic_messages: true,
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(RERANKER, 1_000, 0),
            CatalogModelFixture::listed(EMBEDDING, 1_000, 0),
            CatalogModelFixture::listed(IMAGE, 0, 0),
            CatalogModelFixture::listed(AUDIO, 1_000, 0),
            CatalogModelFixture::listed(PRIVACY, 1_000_000, 0),
            CatalogModelFixture::listed(DECISIONS, 3, 2).output_modalities(&["decisions"]),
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
    // System One has a backend of its own, and no ids are sent to it.
    let decisions = Arc::new(MockProvider::new_accept_all().with_systemone_handler(
        |request, _| {
            let raw = serde_json::to_vec(&json!({
                "id": format!("decision-{}", Uuid::new_v4()),
                "model": "jev-1.13.0",
                "answers": {"billing": {"type": "noul", "noul": 0.95}},
                "usage": {"input_tokens": 10, "output_tokens": 3}
            }))
            .expect("fixture serializes");
            SystemOneResponseWithBytes::parse(raw, &request)
        },
    ));
    stack
        .pool
        .register_provider(
            DECISIONS.to_string(),
            decisions as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )
        .await;
    stack
}

/// What a request is expected to reach once the platform admitted it.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    /// The inference backend is called (the mock records the id it is given).
    Backend,
    /// The platform and a backend that records no ids are called.
    Unchecked,
    /// Only the platform is called.
    PlatformOnly,
    /// Nothing outbound: a static answer.
    Nothing,
}

struct Case {
    name: &'static str,
    method: &'static str,
    path: &'static str,
    body: Option<Value>,
    status: u16,
    reach: Reach,
}

fn cases() -> Vec<Case> {
    let post = |name, path, body: Value, reach| Case {
        name,
        method: "POST",
        path,
        body: Some(body),
        status: 200,
        reach,
    };
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]});
    let mut stream = chat.clone();
    stream["stream"] = json!(true);
    let messages = json!({"model": MODEL, "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello"}]});
    let mut messages_stream = messages.clone();
    messages_stream["stream"] = json!(true);
    vec![
        post("chat", "/v1/chat/completions", chat, Reach::Backend),
        post(
            "chat stream",
            "/v1/chat/completions",
            stream,
            Reach::Backend,
        ),
        post(
            "text",
            "/v1/completions",
            json!({"model": MODEL, "prompt": "Hello"}),
            Reach::Backend,
        ),
        post(
            "responses",
            "/v1/responses",
            json!({"model": MODEL, "input": "Hi", "stream": false, "max_output_tokens": 10}),
            Reach::Backend,
        ),
        post(
            "text stream",
            "/v1/completions",
            json!({"model": MODEL, "prompt": "Hello", "stream": true}),
            Reach::Backend,
        ),
        post(
            "responses stream",
            "/v1/responses",
            json!({"model": MODEL, "input": "Hi", "stream": true, "max_output_tokens": 10}),
            Reach::Backend,
        ),
        post(
            "messages",
            "/v1/messages?beta=true",
            messages,
            Reach::Backend,
        ),
        post(
            "messages stream",
            "/v1/messages?beta=true",
            messages_stream,
            Reach::Backend,
        ),
        post(
            "score",
            "/v1/score",
            json!({"model": RERANKER, "text_1": "Hello world", "text_2": "Hi there"}),
            Reach::Backend,
        ),
        post(
            "privacy classify",
            "/v1/privacy/classify",
            json!({"model": PRIVACY, "input": "My SSN is 123-45-6789", "threshold": 0.5}),
            Reach::Unchecked,
        ),
        post(
            "privacy redact",
            "/v1/privacy/redact",
            json!({"model": PRIVACY, "input": "Email alice@example.com please"}),
            Reach::Unchecked,
        ),
        post(
            "system one",
            "/v1/systemone",
            json!({"model": DECISIONS, "state": {"message": "Please refund this charge"},
                "questions": {"billing": {"type": "noul", "instructions": "Is this about billing?"}}}),
            Reach::Unchecked,
        ),
        post(
            "rerank",
            "/v1/rerank",
            json!({"model": RERANKER, "query": "capital of France?",
                "documents": ["Brasilia", "Paris"]}),
            Reach::Backend,
        ),
        post(
            "embeddings",
            "/v1/embeddings",
            json!({"model": EMBEDDING, "input": "Hello world"}),
            Reach::Backend,
        ),
        post(
            "images",
            "/v1/images/generations",
            json!({"model": IMAGE, "prompt": "A sunset", "n": 1, "response_format": "b64_json"}),
            Reach::Backend,
        ),
        Case {
            name: "models",
            method: "GET",
            path: "/v1/models",
            body: None,
            status: 200,
            reach: Reach::PlatformOnly,
        },
        Case {
            name: "validation error",
            method: "POST",
            path: "/v1/chat/completions",
            body: Some(json!({"model": MODEL, "messages": []})),
            status: 400,
            reach: Reach::PlatformOnly,
        },
        Case {
            name: "removed read route (410)",
            method: "GET",
            path: "/v1/organizations",
            body: None,
            status: 410,
            reach: Reach::Nothing,
        },
        Case {
            name: "removed write route (410)",
            method: "POST",
            path: "/v1/workspaces/w/api-keys",
            body: Some(json!({})),
            status: 410,
            reach: Reach::Nothing,
        },
        Case {
            name: "unknown route (404)",
            method: "GET",
            path: "/v1/not-a-route",
            body: None,
            status: 404,
            reach: Reach::Nothing,
        },
    ]
}

#[tokio::test]
async fn every_route_family_answers_with_the_minted_id_and_ignores_the_clients() {
    let stack = stack().await;
    let (api_key, _) = stack.tenant("requestid").await;
    let mut seen_ids = HashSet::new();

    for case in cases() {
        // A well formed UUID, so a client id that were honoured would be accepted.
        let client_id = Uuid::new_v4().to_string();
        let calls_before = stack.provider.tracing_calls().len();
        let mark = stack.cp.mark().await;
        let mut request = stack
            .server
            .method(case.method.parse().unwrap(), case.path)
            .add_header("Authorization", format!("Bearer {api_key}"))
            .add_header("x-api-key", &api_key)
            .add_header("anthropic-version", "2023-06-01")
            .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
            .add_header("x-request-id", &client_id)
            .add_header("Inference-Id", &client_id);
        if let Some(body) = &case.body {
            request = request.json(body);
        }
        let response = request.await;
        assert_eq!(response.status_code(), case.status, "{}", case.name);
        let id = assert_request_id_headers(&response);
        // A streamed body is read to its end, so every call of the request has been made.
        let _ = response.text();

        let label = case.name;
        assert_ne!(
            id.to_string(),
            client_id,
            "{label}: the client id is ignored"
        );
        assert!(seen_ids.insert(id), "{label}: one id per request");

        // Every cloud-platform call made for this request carries its id, and only its id.
        let platform_calls: Vec<_> = stack.cp.requests().await.into_iter().skip(mark).collect();
        assert_eq!(
            platform_calls.is_empty(),
            case.reach == Reach::Nothing,
            "{label}"
        );
        for call in &platform_calls {
            let sent = call
                .headers
                .get("x-request-id")
                .and_then(|v| v.to_str().ok());
            assert_eq!(
                sent,
                Some(id.to_string().as_str()),
                "{label}: {} {} carries the request id",
                call.method,
                call.url.path()
            );
        }

        // The inference backend is given the same id, never the client's.
        let backend_calls = &stack.provider.tracing_calls()[calls_before..];
        match case.reach {
            Reach::Backend => {
                assert!(!backend_calls.is_empty(), "{label}: the backend was called");
                // The mock stands in for the backend of every model in this test.
                for call in backend_calls {
                    let context = call.context.expect("the backend call has a context");
                    assert_eq!(context.request_id, id, "{label}: {}", call.operation);
                }
            }
            Reach::Unchecked => {}
            _ => assert!(backend_calls.is_empty(), "{label}: no backend call"),
        }
    }
}

#[tokio::test]
async fn audio_and_a_refused_key_carry_the_minted_id() {
    let stack = stack().await;
    let (api_key, _) = stack.tenant("requestidaudio").await;
    let client_id = Uuid::new_v4().to_string();

    let mark = stack.cp.mark().await;
    let response = stack
        .server
        .post("/v1/audio/transcriptions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .add_header("x-request-id", &client_id)
        .multipart(
            axum_test::multipart::MultipartForm::new()
                .add_part(
                    "file",
                    axum_test::multipart::Part::bytes(vec![0u8; 100 * 1024])
                        .file_name("test.mp3")
                        .mime_type("audio/mpeg"),
                )
                .add_text("model", AUDIO),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = assert_request_id_headers(&response);
    assert_ne!(id.to_string(), client_id);
    let sent: Vec<_> = stack.cp.requests().await.into_iter().skip(mark).collect();
    assert!(!sent.is_empty());
    for call in &sent {
        assert_eq!(
            call.headers.get("x-request-id").unwrap().to_str().unwrap(),
            id.to_string()
        );
    }
    let context = stack
        .provider
        .tracing_calls()
        .last()
        .and_then(|call| call.context)
        .expect("the backend was called with a context");
    assert_eq!(context.request_id, id);

    // The platform's refusal is an error response with the ids too.
    let refused = key("requestidrefused");
    stack.cp.reject_key(&refused).await;
    let mark = stack.cp.mark().await;
    let response = stack
        .chat(
            &refused,
            json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}),
        )
        .add_header("x-request-id", &client_id)
        .await;
    assert_eq!(response.status_code(), 401);
    let id = assert_request_id_headers(&response);
    assert_ne!(id.to_string(), client_id);
    let sent: Vec<_> = stack.cp.requests().await.into_iter().skip(mark).collect();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0]
            .headers
            .get("x-request-id")
            .unwrap()
            .to_str()
            .unwrap(),
        id.to_string()
    );
}

#[tokio::test]
async fn browser_clients_can_read_both_id_headers() {
    let stack = stack().await;
    let (api_key, _) = stack.tenant("requestidcors").await;
    let origin = "https://browser-client.example";
    let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]});

    let success = stack
        .chat(&api_key, body)
        .add_header("Origin", origin)
        .await;
    assert_eq!(success.status_code(), 200);
    let error = stack
        .server
        .get("/v1/not-a-route")
        .add_header("Origin", origin)
        .await;
    assert_eq!(error.status_code(), 404);
    for (label, response) in [("success", success), ("error", error)] {
        assert_request_id_headers(&response);
        let exposed = response.header("access-control-expose-headers");
        let exposed = exposed.to_str().unwrap();
        let readable = |name: &str| {
            exposed == "*"
                || exposed
                    .split(',')
                    .any(|exposed| exposed.trim().eq_ignore_ascii_case(name))
        };
        assert!(readable("x-request-id"), "{label}: {exposed}");
        assert!(readable("inference-id"), "{label}: {exposed}");
    }
}
