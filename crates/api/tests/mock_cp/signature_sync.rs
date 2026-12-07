//! Signatures are written to the platform before the response ends.
//!
//! With a usage queue, each signed route first writes its signatures with
//! `PUT /v1/internal/chat-signatures`, under the caller's own key and a short deadline, so a
//! client that fetches the signature as soon as the response is complete finds it (the mock
//! platform answers the read from what the writes stored). A write that fails or runs out of
//! time falls back to the usage message; one that succeeds leaves the message without it and
//! the record does not count it missing.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{signed_completion_calls, CatalogModelFixture};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use cp_client::CpClientConfig;
use inference_providers::mock::MockProvider;
use inference_providers::SystemOneResponseWithBytes;
use serde_json::{json, Value};
use services::usage_sink::METRIC_SIGNATURE_MISSING;
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

const IMAGE: &str = "Qwen/Qwen-Image-2512";
const PRIVACY: &str = "openai/privacy-filter";
const DECISIONS: &str = "typesafe/signature-sync";
const WRITE_OUTCOME: &str = "cloud_api.usage_sink.signature_write_outcome";
const WRITE_SECONDS: &str = "cloud_api.usage_sink.signature_write_seconds";

async fn stack_with(client: CpClientConfig) -> Stack {
    let stack = Stack::start_with(StackOptions {
        client,
        enable_anthropic_messages: true,
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(IMAGE, 0, 0),
            CatalogModelFixture::listed(PRIVACY, 1_000_000, 0),
            CatalogModelFixture::listed(DECISIONS, 3, 2).output_modalities(&["decisions"]),
        ],
        ..StackOptions::default()
    })
    .await;
    stack.provider.use_provider_tee_signatures();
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

fn chat() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

/// One signed route: what to send, and how many writes it makes (the typed Responses
/// adapter signs its chat id and its response id).
struct Route {
    name: &'static str,
    path: &'static str,
    body: Value,
    writes: usize,
}

fn routes() -> Vec<Route> {
    let mut chat_stream = chat();
    chat_stream["stream"] = json!(true);
    let message = json!({"model": MODEL, "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hello"}]});
    let mut message_stream = message.clone();
    message_stream["stream"] = json!(true);
    vec![
        Route {
            name: "chat",
            path: "/v1/chat/completions",
            body: chat(),
            writes: 1,
        },
        Route {
            name: "chat stream",
            path: "/v1/chat/completions",
            body: chat_stream,
            writes: 1,
        },
        Route {
            name: "text",
            path: "/v1/completions",
            body: json!({"model": MODEL, "prompt": "Hello"}),
            writes: 1,
        },
        Route {
            name: "text stream",
            path: "/v1/completions",
            body: json!({"model": MODEL, "prompt": "Hello", "stream": true}),
            writes: 1,
        },
        Route {
            name: "messages",
            path: "/v1/messages?beta=true",
            body: message,
            writes: 1,
        },
        Route {
            name: "messages stream",
            path: "/v1/messages?beta=true",
            body: message_stream,
            writes: 1,
        },
        Route {
            name: "responses",
            path: "/v1/responses",
            body: json!({"model": MODEL, "input": "Hi", "stream": false, "max_output_tokens": 10}),
            writes: 2,
        },
        Route {
            name: "responses stream",
            path: "/v1/responses",
            body: json!({"model": MODEL, "input": "Hi", "stream": true, "max_output_tokens": 10}),
            writes: 2,
        },
        Route {
            name: "images",
            path: "/v1/images/generations",
            body: json!({"model": IMAGE, "prompt": "A sunset", "n": 1,
                "response_format": "b64_json"}),
            writes: 1,
        },
        Route {
            name: "systemone",
            path: "/v1/systemone",
            body: json!({"model": DECISIONS, "state": {"message": "Please refund this charge"},
                "questions": {"billing": {"type": "noul", "instructions": "Is this about billing?"}}}),
            writes: 1,
        },
    ]
}

/// The id a client reads the signature under: the body's `id`, or the first id of a stream
/// (a chunk, a Responses event or a Messages start event).
fn first_id(body: &str) -> String {
    let find = |value: &Value| {
        [
            &value["id"],
            &value["response"]["id"],
            &value["message"]["id"],
        ]
        .into_iter()
        .find_map(|id| id.as_str().map(str::to_string))
    };
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        return find(&value).unwrap_or_else(|| panic!("no id in {body}"));
    }
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find_map(|value| find(&value))
        .unwrap_or_else(|| panic!("no id in the stream"))
}

async fn read_signature(stack: &Stack, api_key: &str, id: &str, algo: &str) -> Value {
    let response = stack
        .server
        .get(&format!("/v1/signature/{id}?signing_algo={algo}"))
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(response.status_code(), 200, "{id}: {}", response.text());
    response.json()
}

fn metric_tags(stack: &Stack, name: &str) -> Vec<Vec<String>> {
    stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == name)
        .map(|m| m.tags)
        .collect()
}

fn count(stack: &Stack, name: &str, tags: &[&str]) -> usize {
    metric_tags(stack, name)
        .iter()
        .filter(|held| tags.iter().all(|tag| held.iter().any(|t| t == tag)))
        .count()
}

async fn post(stack: &Stack, key: &str, route: &Route) -> axum_test::TestResponse {
    stack
        .post(key, route.path, route.body.clone())
        .add_header("x-api-key", key)
        .add_header("anthropic-version", "2023-06-01")
        .await
}

fn signature_rows(message: &Value) -> Vec<Value> {
    message["usage"]["signatures"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

#[tokio::test]
async fn every_signed_route_has_its_signature_at_the_platform_when_the_response_ends() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("sync").await;
    let routes = routes();

    for route in &routes {
        let mark = stack.cp.mark().await;
        let response = stack
            .admitted_once(
                stack
                    .post(&key, route.path, route.body.clone())
                    .add_header("x-api-key", &key)
                    .add_header("anthropic-version", "2023-06-01"),
            )
            .await;
        assert_eq!(
            response.status_code(),
            200,
            "{}: {}",
            route.name,
            response.text()
        );
        let id = response
            .maybe_header("x-generation-id")
            .and_then(|h| h.to_str().ok().map(str::to_string))
            .unwrap_or_else(|| first_id(&response.text()));

        // The response is complete: the signature is already readable, by the real route.
        for algo in ["ecdsa", "ed25519"] {
            let signature = read_signature(&stack, &key, &id, algo).await;
            assert_eq!(signature["signing_algo"], algo, "{}", route.name);
        }
        // The writes went out under the caller's own key, one per signed id.
        let writes: Vec<String> = stack
            .cp
            .outbound_since(mark)
            .await
            .into_iter()
            .filter(|call| call.starts_with("PUT"))
            .collect();
        assert_eq!(writes.len(), route.writes, "{}: {writes:?}", route.name);
    }
    let bearers = stack
        .cp
        .bearers("PUT", "/v1/internal/chat-signatures")
        .await;
    assert!(
        bearers.iter().all(|bearer| bearer == &key),
        "every write carries the caller's key, never the service key or none"
    );

    // The usage messages do not repeat what the platform stores, and none counts a signature
    // missing; every write was a success on the first try.
    let messages = stack.published_exactly(routes.len()).await;
    assert!(
        messages.iter().all(|m| signature_rows(m).is_empty()),
        "a written signature does not ride the message"
    );
    assert_eq!(count(&stack, METRIC_SIGNATURE_MISSING, &[]), 0);
    let outcomes = metric_tags(&stack, WRITE_OUTCOME);
    let writes: usize = routes.iter().map(|r| r.writes).sum();
    assert_eq!(outcomes.len(), writes);
    assert!(
        outcomes.iter().all(|tags| tags == &["outcome:ok"]),
        "a missing caller key or a fallback would show here: {outcomes:?}"
    );
    // The only label of the duration is the outcome.
    assert!(metric_tags(&stack, WRITE_SECONDS)
        .iter()
        .all(|tags| tags == &["outcome:ok"]));
}

#[tokio::test]
async fn a_signed_completion_makes_one_key_check_and_one_write_and_nothing_else() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("calls").await;
    assert_eq!(stack.chat(&key, chat()).await.status_code(), 200);
    // The catalog is cached now.
    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&key, chat()).await.status_code(), 200);
    stack
        .cp
        .assert_calls_since(
            mark,
            &["POST /v1/check_api_key", "PUT /v1/internal/chat-signatures"],
        )
        .await;
    stack
        .cp
        .assert_only_calls(0, &signed_completion_calls())
        .await;
}

#[tokio::test]
async fn a_write_slower_than_its_deadline_rides_the_usage_message_and_the_request_does_not_wait() {
    let deadline = Duration::from_millis(150);
    let stack = stack_with(CpClientConfig {
        signature_write_timeout: deadline,
        // Far longer than the deadline: only the signature deadline can end the wait early.
        write_timeout: Duration::from_secs(2),
        ..CpClientConfig::default()
    })
    .await;
    let (key, grant) = stack.tenant("slow").await;
    // The write lands, but long after the deadline.
    stack.cp.signature_writes_slow(Duration::from_secs(3)).await;

    let started = Instant::now();
    let response = stack.chat(&key, chat()).await;
    let elapsed = started.elapsed();
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(
        elapsed >= deadline && elapsed < Duration::from_millis(1000),
        "the request waited for the deadline, not for the write: {elapsed:?}"
    );
    let id = first_id(&response.text());

    let message = stack.published(1).await[0].clone();
    let rows = signature_rows(&message);
    assert_eq!(rows.len(), 2, "the signatures ride the usage message");
    assert!(rows.iter().all(|row| row["chat_id"] == id));
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:fallback_queue", "kind:timeout"]
        ),
        1
    );
    assert_eq!(count(&stack, METRIC_SIGNATURE_MISSING, &[]), 0);

    // The write that landed late and the copy in the message are the same rows: the platform
    // keeps one per chat id and algorithm and the consumer's store of the message is a repeat.
    let store = stack.cp.stored_signatures();
    assert_eq!(store.len(), 2, "the late write was stored");
    store.put_rows(grant.workspace_id, &rows);
    assert_eq!(store.len(), 2, "the queued copy adds nothing");
    read_signature(&stack, &key, &id, "ecdsa").await;
}

#[tokio::test]
async fn with_the_platform_down_the_breaker_opens_and_later_requests_add_no_write_latency() {
    let deadline = Duration::from_millis(400);
    let stack = stack_with(CpClientConfig {
        signature_write_timeout: deadline,
        write_timeout: Duration::from_secs(2),
        breaker_failures: 2,
        breaker_open: Duration::from_secs(60),
        ..CpClientConfig::default()
    })
    .await;
    let (key, _) = stack.tenant("down").await;
    stack.cp.signature_writes_slow(Duration::from_secs(3)).await;

    // Two writes time out and open the breaker; each request waited for its deadline.
    for _ in 0..2 {
        let started = Instant::now();
        assert_eq!(stack.chat(&key, chat()).await.status_code(), 200);
        let elapsed = started.elapsed();
        assert!(
            elapsed >= deadline && elapsed < deadline + Duration::from_millis(900),
            "a timed out write is waited for up to the deadline, not longer: {elapsed:?}"
        );
    }
    // Now the breaker answers at once: no network call, no wait.
    for _ in 0..2 {
        let started = Instant::now();
        assert_eq!(stack.chat(&key, chat()).await.status_code(), 200);
        assert!(
            started.elapsed() < Duration::from_millis(300),
            "an open breaker adds no write latency: {:?}",
            started.elapsed()
        );
    }
    assert_eq!(
        stack
            .cp
            .calls("PUT", "/v1/internal/chat-signatures")
            .await
            .len(),
        2,
        "the open breaker makes no call"
    );
    // Every request still carries its signatures in its usage message.
    let messages = stack.published_exactly(4).await;
    assert!(messages.iter().all(|m| signature_rows(m).len() == 2));
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:fallback_queue", "kind:timeout"]
        ),
        2
    );
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:fallback_queue", "kind:breaker_open"]
        ),
        2
    );
    assert_eq!(count(&stack, METRIC_SIGNATURE_MISSING, &[]), 0);
}

#[tokio::test]
async fn a_failing_platform_write_falls_back_to_the_message_and_the_consumer_stores_it() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, grant) = stack.tenant("failing").await;
    stack.cp.signature_writes_fail(503).await;

    let response = stack.chat(&key, chat()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let id = first_id(&response.text());
    let message = stack.published(1).await[0].clone();
    let rows = signature_rows(&message);
    assert_eq!(rows.len(), 2);
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:fallback_queue", "kind:server_error"]
        ),
        1
    );
    // Until the consumer stores the message there is nothing to read; then there is.
    let store = stack.cp.stored_signatures();
    assert_eq!(store.len(), 0);
    store.put_rows(grant.workspace_id, &rows);
    read_signature(&stack, &key, &id, "ed25519").await;
}

#[tokio::test]
async fn a_response_signature_that_cannot_be_written_is_counted_failed_and_the_request_succeeds() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("lost").await;
    stack.cp.signature_writes_fail(503).await;
    let route = routes()
        .into_iter()
        .find(|route| route.name == "responses")
        .unwrap();

    let response = post(&stack, &key, &route).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    // The response signature has no usage message to fall back to: it is lost and counted.
    assert_eq!(count(&stack, WRITE_OUTCOME, &["outcome:failed"]), 1);
    // The chat signature of the same request rides its message.
    assert_eq!(count(&stack, WRITE_OUTCOME, &["outcome:fallback_queue"]), 1);
    let message = stack.published(1).await[0].clone();
    assert_eq!(signature_rows(&message).len(), 2);
}

#[tokio::test]
async fn a_privacy_receipt_is_written_with_the_callers_key_before_the_response() {
    use inference_providers::mock::PrivacyClassifyOverride;

    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("privacy").await;
    // The mock filter sends no id by default, and a receipt needs the upstream's.
    stack
        .provider
        .set_privacy_classify_override(Some(PrivacyClassifyOverride::Body(json!({
            "id": "privacy-sync-1",
            "model": PRIVACY,
            "data": [{"index": 0, "spans": [], "usage": {"input_tokens": 10}}]
        }))))
        .await;
    let response = stack
        .admitted_once(stack.post(
            &key,
            "/v1/privacy/classify",
            json!({"model": PRIVACY, "input": "My SSN is 123-45-6789", "threshold": 0.5}),
        ))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    read_signature(&stack, &key, "privacy-sync-1", "ecdsa").await;
    assert_eq!(
        stack
            .cp
            .bearers("PUT", "/v1/internal/chat-signatures")
            .await,
        vec![key]
    );
    let message = stack.published_exactly(1).await[0].clone();
    assert!(signature_rows(&message).is_empty());
    assert_eq!(count(&stack, WRITE_OUTCOME, &["outcome:ok"]), 1);
}

#[tokio::test]
async fn a_client_that_leaves_during_the_signature_write_still_has_its_usage_recorded_once() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("leaves").await;
    // The write outlasts the client: the request is dropped while the signature is stored.
    stack.cp.signature_writes_slow(Duration::from_secs(3)).await;

    let left = tokio::time::timeout(Duration::from_millis(100), stack.chat(&key, chat())).await;
    assert!(left.is_err(), "the client left before the response");

    let messages = stack.published_exactly(1).await;
    assert_eq!(messages.len(), 1);
}

#[tokio::test]
async fn an_image_client_that_leaves_during_the_signature_write_still_has_its_usage_recorded_once()
{
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("images-leave").await;
    stack.cp.signature_writes_slow(Duration::from_secs(3)).await;

    let request = stack.post(
        &key,
        "/v1/images/generations",
        json!({"model": IMAGE, "prompt": "A sunset", "n": 1, "response_format": "b64_json"}),
    );
    let left = tokio::time::timeout(Duration::from_millis(100), request).await;
    assert!(left.is_err(), "the client left before the response");

    let messages = stack.published_exactly(1).await;
    assert_eq!(messages.len(), 1);
}

#[tokio::test]
async fn an_image_edit_client_that_leaves_during_the_signature_write_still_has_its_usage_recorded_once(
) {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("edit-leave").await;
    stack.cp.signature_writes_slow(Duration::from_secs(3)).await;

    let request = stack
        .server
        .post("/v1/images/edits")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", crate::common::MOCK_USER_AGENT)
        .multipart(
            axum_test::multipart::MultipartForm::new()
                .add_part(
                    "image",
                    axum_test::multipart::Part::bytes(vec![
                        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D,
                        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
                        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00,
                        0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
                        0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
                        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
                    ])
                    .file_name("image.png")
                    .mime_type("image/png"),
                )
                .add_text("model", IMAGE)
                .add_text("prompt", "Make the sky clear"),
        );
    let left = tokio::time::timeout(Duration::from_millis(100), request).await;
    assert!(left.is_err(), "the client left before the response");

    let messages = stack.published_exactly(1).await;
    assert_eq!(messages.len(), 1);
}
