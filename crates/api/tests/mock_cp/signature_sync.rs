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
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

const IMAGE: &str = "Qwen/Qwen-Image-2512";
const EMBEDDING: &str = "Qwen/Qwen3-Embedding-0.6B";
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
            CatalogModelFixture::listed(EMBEDDING, 1_000, 0),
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
            name: "embeddings",
            path: "/v1/embeddings",
            body: json!({"model": EMBEDDING, "input": "Hello"}),
            writes: 1,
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

/// A version 3 usage record has no field for a signature: it never carries one.
fn assert_no_signature(record: &Value) {
    let text = record.to_string();
    assert!(
        !text.contains("signing_algo") && !text.contains("\"signatures\""),
        "a usage record carries no signature: {record}"
    );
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
    messages.iter().for_each(assert_no_signature);
    assert_writes_name_their_usage_event(&stack, &messages).await;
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

/// Every signature write of a metered response names the `request_id` and `attempt` of the
/// usage event that bills it, both or neither. The only writes with neither are the two
/// Responses adapters' response signatures, stored under an id of their own.
async fn assert_writes_name_their_usage_event(stack: &Stack, events: &[Value]) {
    let writes = stack.cp.calls("PUT", "/v1/internal/chat-signatures").await;
    let mut unnamed = 0;
    let mut named = std::collections::HashSet::new();
    for write in &writes {
        let rows: Vec<Value> = serde_json::from_slice(&write.body).unwrap();
        let ids: Vec<(Option<&str>, Option<u64>)> = rows
            .iter()
            .map(|row| (row["request_id"].as_str(), row["attempt"].as_u64()))
            .collect();
        match ids[0] {
            (None, None) => {
                assert!(ids.iter().all(|id| id == &(None, None)), "{rows:?}");
                unnamed += 1;
            }
            (Some(request_id), Some(attempt)) => {
                assert!(ids
                    .iter()
                    .all(|id| id == &(Some(request_id), Some(attempt))));
                let event = events
                    .iter()
                    .find(|event| event["payload"]["request_id"] == request_id)
                    .unwrap_or_else(|| panic!("no usage event for {request_id}"));
                assert_eq!(event["payload"]["attempt"], attempt, "{event}");
                named.insert(request_id.to_string());
            }
            other => panic!("request_id and attempt travel together: {other:?}"),
        }
    }
    assert_eq!(unnamed, 2, "the Responses response signatures");
    assert_eq!(named.len(), events.len(), "one named write per usage event");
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
            &[
                "POST /v1/admission/admit",
                "PUT /v1/internal/chat-signatures",
            ],
        )
        .await;
    stack
        .cp
        .assert_only_calls(0, &signed_completion_calls())
        .await;
}

/// A write slower than its deadline is counted failed and the request does not wait for it.
/// A usage record has no place for the signature, so until the signatures topic takes over
/// the fallback, only the late write itself stores it.
#[tokio::test]
async fn a_write_slower_than_its_deadline_is_counted_and_the_request_does_not_wait() {
    let deadline = Duration::from_millis(150);
    let stack = stack_with(CpClientConfig {
        signature_write_timeout: deadline,
        // Far longer than the deadline: only the signature deadline can end the wait early.
        write_timeout: Duration::from_secs(2),
        ..CpClientConfig::default()
    })
    .await;
    let (key, _) = stack.tenant("slow").await;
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

    assert_no_signature(&stack.published(1).await[0]);
    assert_eq!(
        count(&stack, WRITE_OUTCOME, &["outcome:failed", "kind:timeout"]),
        1
    );
    // The write that landed late is what stores it.
    let store = stack.cp.stored_signatures();
    for _ in 0..200 {
        if store.len() == 2 {
            break;
        }
        // sleep: poll interval of a bounded wait.
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(store.len(), 2, "the late write was stored");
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

    // The first request's write and its one retry both time out and open the breaker; the
    // request waited for each deadline.
    let started = Instant::now();
    assert_eq!(stack.chat(&key, chat()).await.status_code(), 200);
    let elapsed = started.elapsed();
    assert!(
        elapsed >= deadline * 2 && elapsed < deadline * 2 + Duration::from_millis(900),
        "a timed out write is waited for up to the deadline, twice: {elapsed:?}"
    );
    // Now the breaker answers at once: no network call, no retry, no wait.
    for _ in 0..3 {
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
    // Every request is still billed; no record carries a signature.
    let messages = stack.published_exactly(4).await;
    messages.iter().for_each(assert_no_signature);
    assert_eq!(
        count(&stack, WRITE_OUTCOME, &["outcome:failed", "kind:timeout"]),
        1
    );
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:failed", "kind:breaker_open"]
        ),
        3
    );
}

/// A write the platform refuses is counted failed (and dropped, `kind:no_carry`); the request
/// succeeds and is billed. Until the signatures topic carries the fallback, nothing else
/// stores that signature.
#[tokio::test]
async fn a_failing_platform_write_is_counted_and_the_request_is_still_served_and_billed() {
    let stack = stack_with(CpClientConfig::default()).await;
    let (key, _) = stack.tenant("failing").await;
    stack.cp.signature_writes_fail(503).await;

    let response = stack.chat(&key, chat()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_no_signature(&stack.published_exactly(1).await[0]);
    assert_eq!(
        count(
            &stack,
            WRITE_OUTCOME,
            &["outcome:failed", "kind:server_error"]
        ),
        1
    );
    assert_eq!(
        count(
            &stack,
            "cloud_api.usage_sink.signature_dropped",
            &["kind:no_carry"]
        ),
        1
    );
    assert_eq!(stack.cp.stored_signatures().len(), 0);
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
    // The response signature and the chat signature of the same request are both lost and
    // counted; the request is billed.
    let failed = metric_tags(&stack, WRITE_OUTCOME)
        .into_iter()
        .filter(|tags| tags.first().map(String::as_str) == Some("outcome:failed"))
        .count();
    assert_eq!(failed, 2);
    assert_no_signature(&stack.published_exactly(1).await[0]);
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
    assert_no_signature(&stack.published_exactly(1).await[0]);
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

#[tokio::test]
async fn gateway_profile_selects_one_attested_signer() {
    use sha2::{Digest, Sha256, Sha512};

    let stack = Stack::start().await;
    let (key, _) = stack.tenant("gateway").await;
    let nonce = "42".repeat(32);
    let missing_nonce = stack
        .server
        .get("/v1/attestation/report?signing_algo=ml-dsa-65")
        .await;
    assert_eq!(missing_nonce.status_code(), 400);

    for algo in ["ml-dsa-65", "ml-dsa-87"] {
        let report = stack
            .server
            .get(&format!(
                "/v1/attestation/report?signing_algo={algo}&nonce={nonce}"
            ))
            .await;
        assert_eq!(report.status_code(), 200);
        let gateway = &report.json::<Value>()["gateway_attestation"];
        let public = hex::decode(gateway["signing_public_key"].as_str().unwrap()).unwrap();
        assert_eq!(gateway["signing_algo"], algo);
        assert_eq!(
            gateway["signing_address"],
            hex::encode(Sha512::digest(&public))
        );

        let binding = Sha512::new_with_prefix(b"nearai-gateway-key-v1\0")
            .chain_update(algo)
            .chain_update([0])
            .chain_update(&public)
            .chain_update([0])
            .chain_update([0x42; 32])
            .finalize();
        assert_eq!(gateway["report_data"], hex::encode(binding));

        for stream in [false, true] {
            let mut body = chat();
            body["stream"] = json!(stream);
            let response = stack
                .chat(&key, body.clone())
                .add_header("x-signing-algo", algo)
                .await;
            assert_eq!(response.status_code(), 200);
            let id = first_id(&response.text());

            for other in ["ecdsa", "ed25519", "ml-dsa-65", "ml-dsa-87"] {
                if other != algo {
                    assert!(stack.cp.stored_signatures().get(&id, other).is_none());
                }
            }

            let receipt = read_signature(&stack, &key, &id, algo).await;
            assert_eq!(receipt["signature_kind"], "gateway");
            assert_eq!(receipt["signing_address"], gateway["signing_address"]);
            assert_eq!(
                receipt["text"],
                json!([
                    "nearai-gateway-receipt-v1",
                    algo,
                    gateway["signing_address"],
                    id,
                    hex::encode(Sha256::digest(serde_json::to_vec(&body).unwrap())),
                    hex::encode(Sha256::digest(response.as_bytes())),
                ])
                .to_string()
            );
        }
    }

    let conflict = stack
        .chat(&key, chat())
        .add_header("x-signing-algo", "ml-dsa-65")
        .add_header("x-encryption-version", "4")
        .await;
    assert_eq!(conflict.status_code(), 400);

    let invalid = stack
        .chat(&key, chat())
        .add_header("x-signing-algo", "invalid")
        .await;
    assert_eq!(invalid.status_code(), 400);
}

async fn pq_chat(stack: &Stack, key: &str, algo: &str, encrypted: bool) -> axum_test::TestResponse {
    if !encrypted {
        return stack
            .chat(key, chat())
            .add_header("x-signing-algo", algo.to_owned())
            .await;
    }

    let prefix = if algo == "ml-dsa-65" { "03" } else { "04" };
    let body = json!({
        "model": MODEL,
        "encrypted_request": "ab".repeat(32),
    });
    stack
        .chat(key, body)
        .add_header("x-signing-algo", algo.to_owned())
        .add_header("x-encryption-version", "4")
        .add_header("x-key-mode", "ephemeral")
        .add_header("x-model-pub-key", format!("{prefix}{}", "ab".repeat(64)))
        .await
}

#[tokio::test]
async fn plaintext_pq_receipts_cover_the_public_bytes_on_every_supported_route() {
    use sha2::{Digest, Sha256};

    let stack = crate::usage_routes::stack().await;
    let (key, _) = stack.tenant("plaintext").await;
    let mut count = 0;

    for algo in ["ml-dsa-65", "ml-dsa-87"] {
        let mut cases = routes();
        cases.retain(|route| route.name != "systemone");
        for case in crate::usage_routes::cases() {
            if matches!(case.name, "score" | "rerank") {
                cases.push(Route {
                    name: case.name,
                    path: case.path,
                    body: case.body,
                    writes: 1,
                });
            }
        }

        for case in cases {
            let use_inference_id =
                matches!(case.name, "score" | "rerank" | "embeddings" | "images");
            let request = serde_json::to_vec(&case.body).unwrap();
            let response = stack
                .post(&key, case.path, case.body)
                .add_header("x-api-key", &key)
                .add_header("anthropic-version", "2023-06-01")
                .add_header("x-signing-algo", algo)
                .await;

            assert_eq!(
                response.status_code(),
                200,
                "{}: {}",
                case.name,
                response.text()
            );
            assert!(response.maybe_header("x-receipt-status").is_none());
            let id = if use_inference_id {
                response
                    .header("inference-id")
                    .to_str()
                    .unwrap()
                    .to_string()
            } else {
                first_id(&response.text())
            };
            let receipt = read_signature(&stack, &key, &id, algo).await;
            count += 1;

            if use_inference_id {
                let events = stack.published_exactly(count).await;
                let usage = &events.last().unwrap()["payload"];
                let stored = stack
                    .cp
                    .stored_signatures()
                    .get(&id, algo)
                    .expect("the Gateway receipt was stored under Inference-Id");

                assert!(usage["request_id"].is_string());
                assert!(usage["attempt"].is_u64());
                assert_eq!(stored["request_id"], usage["request_id"], "{}", case.name);
                assert_eq!(stored["attempt"], usage["attempt"], "{}", case.name);
            }

            assert_eq!(receipt["signature_kind"], "gateway", "{}", case.name);
            assert_eq!(receipt["signing_algo"], algo);
            assert_eq!(
                receipt["text"],
                json!([
                    "nearai-gateway-receipt-v1",
                    algo,
                    receipt["signing_address"],
                    id,
                    hex::encode(Sha256::digest(&request)),
                    hex::encode(Sha256::digest(response.as_bytes())),
                ])
                .to_string(),
                "{}",
                case.name
            );
        }
    }
}

#[tokio::test]
async fn plaintext_pq_receipt_failure_preserves_the_result_and_billing() {
    let stack = crate::usage_routes::stack().await;
    let (key, _) = stack.tenant("unavailable").await;
    stack.cp.signature_writes_fail(503).await;

    for case in crate::usage_routes::cases() {
        if !matches!(case.name, "score" | "rerank" | "embeddings" | "images") {
            continue;
        }
        let response = stack
            .post(&key, case.path, case.body)
            .add_header("x-signing-algo", "ml-dsa-87")
            .await;

        assert_eq!(response.status_code(), 200, "{}", case.name);
        assert_eq!(response.header("x-receipt-status"), "unavailable");
    }

    stack.published_exactly(4).await;
}

#[tokio::test]
async fn incomplete_pq_encryption_never_selects_a_gateway_receipt() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("incomplete").await;
    let bundle = format!("03{}", "ab".repeat(64));

    for (name, value) in [
        ("x-model-pub-key", bundle.as_str()),
        ("x-key-mode", "ephemeral"),
        ("x-client-pub-key", "ab"),
        ("x-encrypt-all-fields", "true"),
        ("x-signing-algo", "ml-dsa-87"),
    ] {
        let response = stack
            .chat(&key, chat())
            .add_header("x-signing-algo", "ml-dsa-65")
            .add_header(name, value.to_owned())
            .await;

        assert_eq!(response.status_code(), 400, "{name}");
    }

    let mut mixed = chat();
    mixed["encrypted_request"] = json!("ab");
    let response = stack
        .chat(&key, mixed)
        .add_header("x-signing-algo", "ml-dsa-65")
        .await;
    assert_eq!(response.status_code(), 400);

    assert!(stack.cp.admit_requests_since(0).await.is_empty());
}

#[tokio::test]
async fn unsupported_gateway_signing_is_refused_before_admission() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("unsupported").await;

    for algorithm in ["ml-dsa-65", "ml-dsa-87"] {
        for path in [
            "/v1/images/edits",
            "/v1/audio/transcriptions",
            "/v1/systemone",
        ] {
            let response = stack
                .post(&key, path, chat())
                .add_header("x-signing-algo", algorithm)
                .await;

            assert_eq!(response.status_code(), 400, "{path}");
        }
    }

    assert!(stack.cp.admit_requests_since(0).await.is_empty());
}

#[tokio::test]
async fn pq_receipts_require_a_compatible_contract_before_inference() {
    use crate::admit::AdmitAnswer;
    use crate::cp::{key, GrantFixture};

    let stack = Stack::start().await;

    for version in [None, Some(9)] {
        let credential = key(&format!("contract-{version:?}"));
        let grant = GrantFixture::tenant();
        stack
            .cp
            .grant_answered(
                &credential,
                &grant,
                AdmitAnswer::AllowWithVersion(Box::new(grant.admitted()), version),
            )
            .await;

        for encrypted in [false, true] {
            let response = pq_chat(&stack, &credential, "ml-dsa-65", encrypted).await;

            assert_eq!(response.status_code(), 503);
            assert!(response.text().contains("receipt_unavailable"));
        }

        let classical = stack.chat(&credential, chat()).await;

        assert_eq!(classical.status_code(), 200);
    }
}

async fn assert_pq_denied(stack: &Stack, credential: &str) {
    for encrypted in [false, true] {
        for profile in ["ml-dsa-65", "ml-dsa-87"] {
            let response = pq_chat(stack, credential, profile, encrypted).await;

            assert_eq!(response.status_code(), 503);
            assert!(response.text().contains("receipt_unavailable"));
        }
    }

    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert_eq!(stack.chat(credential, chat()).await.status_code(), 200);
}

#[tokio::test]
async fn pq_disabled_leaves_classical_inference_available() {
    let stack = Stack::start_with(StackOptions {
        pq_access: config::PqAccess::default(),
        ..Default::default()
    })
    .await;
    let (credential, _) = stack.tenant("disabled").await;

    assert_pq_denied(&stack, &credential).await;

    for algorithm in ["ml-dsa-65", "ml-dsa-87"] {
        let id = format!("existing-{algorithm}");
        let mut receipt = crate::cp::signature_fixture("gateway")["signature"].clone();
        receipt["chat_id"] = json!(id);
        receipt["signing_algo"] = json!(algorithm);
        stack.cp.stored_signatures().put_rows(&[receipt]);

        let stored = read_signature(&stack, &credential, &id, algorithm).await;

        assert_eq!(stored["signing_algo"], algorithm);
        assert_eq!(stored["signature_kind"], "gateway");
    }
}

#[tokio::test]
async fn pq_access_uses_the_authenticated_organization() {
    let grant = crate::cp::GrantFixture::tenant();
    let stack = Stack::start_with(StackOptions {
        pq_access: config::PqAccess {
            enabled: true,
            organizations: Some([grant.organization_id].into()),
        },
        ..Default::default()
    })
    .await;
    let (other, _) = stack.tenant("other").await;
    let credential = crate::cp::key("listed");
    stack.cp.grant(&credential, &grant).await;

    assert_pq_denied(&stack, &other).await;
    let response = stack
        .chat(&credential, chat())
        .add_header("x-signing-algo", "ml-dsa-87")
        .await;

    assert_eq!(response.status_code(), 200);
    read_signature(
        &stack,
        &credential,
        &first_id(&response.text()),
        "ml-dsa-87",
    )
    .await;
}

#[tokio::test]
async fn embeddings_without_id_or_with_e2ee_v4_id_and_zero_usage_pin_release() {
    const UNSIGNED: &str = "Qwen/Qwen3-Embedding-Unsigned";
    const BLANK: &str = "Qwen/Qwen3-Embedding-Blank";
    const NON_STRING: &str = "Qwen/Qwen3-Embedding-NonString";
    const V4: &str = "Qwen/Qwen3-Embedding-V4";
    const ZERO: &str = "Qwen/Qwen3-Embedding-Zero";
    const MOCK_SIGNING_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(UNSIGNED, 1_000, 0),
            CatalogModelFixture::listed(BLANK, 1_000, 0),
            CatalogModelFixture::listed(NON_STRING, 1_000, 0),
            CatalogModelFixture::listed(V4, 1_000, 0),
            CatalogModelFixture::listed(ZERO, 1_000, 0),
        ],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("emb-cases").await;

    let register = |model: &str, provider: Arc<MockProvider>| {
        let pool = stack.pool.clone();
        let model = model.to_string();
        async move {
            provider.use_provider_tee_signatures();
            pool.register_provider(
                model,
                provider as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
            )
            .await;
        }
    };

    let unsigned = Arc::new(MockProvider::new_accept_all().with_embeddings_raw_handler(|_| {
        json!({"object": "list", "data": [], "model": UNSIGNED, "usage": {"prompt_tokens": 3, "total_tokens": 3}})
    }));
    let blank = Arc::new(MockProvider::new_accept_all().with_embeddings_raw_handler(|_| {
        json!({"id": "   ", "object": "list", "data": [], "model": BLANK, "usage": {"prompt_tokens": 3, "total_tokens": 3}})
    }));
    let non_string = Arc::new(MockProvider::new_accept_all().with_embeddings_raw_handler(|_| {
        json!({"id": 42, "object": "list", "data": [], "model": NON_STRING, "usage": {"prompt_tokens": 3, "total_tokens": 3}})
    }));
    let v4 = Arc::new(MockProvider::new_accept_all().with_embeddings_raw_handler(|_| {
        json!({"id": "emb-v4-1", "object": "list", "model": V4, "encrypted_response": "deadbeef", "usage": {"prompt_tokens": 4, "total_tokens": 4}})
    }));
    let zero = Arc::new(MockProvider::new_accept_all().with_embeddings_raw_handler(|_| {
        json!({"id": "emb-zero-1", "object": "list", "data": [], "model": ZERO, "usage": {"prompt_tokens": 0, "total_tokens": 0}})
    }));
    register(UNSIGNED, unsigned).await;
    register(BLANK, blank).await;
    register(NON_STRING, non_string).await;
    register(V4, v4).await;
    register(ZERO, zero.clone()).await;

    for model in [UNSIGNED, BLANK, NON_STRING] {
        let mark = stack.cp.mark().await;
        let response = stack
            .admitted_once(stack.post(
                &key,
                "/v1/embeddings",
                json!({"model": model, "input": "hi"}),
            ))
            .await;
        assert_eq!(response.status_code(), 200, "{model}: {}", response.text());
        let writes: Vec<String> = stack
            .cp
            .outbound_since(mark)
            .await
            .into_iter()
            .filter(|call| call.starts_with("PUT"))
            .collect();
        assert!(
            writes.is_empty(),
            "{model}: expected no signature writes, got {writes:?}"
        );
    }

    let mark = stack.cp.mark().await;
    let v4_resp = stack
        .admitted_once(
            stack
                .post(
                    &key,
                    "/v1/embeddings",
                    json!({"model": V4, "encrypted_request": "ab".repeat(32)}),
                )
                .add_header("x-encryption-version", "4")
                .add_header("x-signing-algo", "ecdsa")
                .add_header("x-client-pub-key", "04".repeat(65))
                .add_header("x-model-pub-key", MOCK_SIGNING_KEY),
        )
        .await;
    assert_eq!(v4_resp.status_code(), 200, "v4: {}", v4_resp.text());
    let v4_body: Value = v4_resp.json();
    let v4_id = v4_body["id"].as_str().expect("v4 embedding response id");
    assert!(stack.pool.get_provider_by_chat_id(v4_id).await.is_none());
    let sig = read_signature(&stack, &key, v4_id, "ed25519").await;
    assert_eq!(sig["signing_algo"], "ed25519");
    let v4_writes: Vec<String> = stack
        .cp
        .outbound_since(mark)
        .await
        .into_iter()
        .filter(|call| call.starts_with("PUT"))
        .collect();
    assert_eq!(v4_writes.len(), 1, "v4: {v4_writes:?}");

    let mark = stack.cp.mark().await;
    let zero_resp = stack
        .admitted_once(stack.post(
            &key,
            "/v1/embeddings",
            json!({"model": ZERO, "input": "hi"}),
        ))
        .await;
    assert_eq!(zero_resp.status_code(), 502, "zero: {}", zero_resp.text());
    assert_eq!(zero.unpinned_chat_ids(), vec!["emb-zero-1".to_string()]);
    assert!(stack
        .pool
        .get_provider_by_chat_id("emb-zero-1")
        .await
        .is_none());
    let zero_writes: Vec<String> = stack
        .cp
        .outbound_since(mark)
        .await
        .into_iter()
        .filter(|call| call.starts_with("PUT"))
        .collect();
    assert!(
        zero_writes.is_empty(),
        "zero: expected no signature writes, got {zero_writes:?}"
    );
}

#[tokio::test]
async fn plaintext_ml_dsa_embeddings_only_write_the_gateway_receipt() {
    use wiremock::{
        matchers::{method, path},
        Mock, ResponseTemplate,
    };
    let stack = stack_with(CpClientConfig {
        breaker_failures: 2,
        ..CpClientConfig::default()
    })
    .await;
    let (key, _) = stack.tenant("embedding-gateway").await;
    // A provider write and retry would open the shared breaker before the gateway write.
    stack
        .cp
        .mount(
            Mock::given(method("PUT"))
                .and(path("/v1/internal/chat-signatures"))
                .and(|request: &wiremock::Request| {
                    String::from_utf8_lossy(&request.body).contains("ed25519")
                })
                .respond_with(ResponseTemplate::new(503))
                .with_priority(1),
        )
        .await;
    let response = stack
        .admitted_once(
            stack
                .post(
                    &key,
                    "/v1/embeddings",
                    json!({"model": EMBEDDING, "input": "Hello"}),
                )
                .add_header("x-signing-algo", "ml-dsa-65"),
        )
        .await;
    assert_eq!(response.status_code(), 200);
    assert!(response.maybe_header("x-receipt-status").is_none());
    let id = first_id(&response.text());
    assert_eq!(stack.provider.unpinned_chat_ids(), vec![id.clone()]);
    assert!(stack.pool.get_provider_by_chat_id(&id).await.is_none());
    assert!(!stack
        .provider
        .tracing_calls()
        .iter()
        .any(|call| call.operation == "get_signature"));
    let inference_id = response.header("inference-id");
    let receipt = read_signature(&stack, &key, inference_id.to_str().unwrap(), "ml-dsa-65").await;
    assert_eq!(receipt["signature_kind"], "gateway");
    stack.published_exactly(1).await;
    assert_eq!(
        stack
            .cp
            .calls("PUT", "/v1/internal/chat-signatures")
            .await
            .len(),
        1
    );
}

#[tokio::test]
async fn embeddings_release_providers_and_remember_unsupported_signatures() {
    let stack = crate::usage_routes::stack().await;
    let (key, _) = stack.tenant("embedding-lifetime").await;
    for supports in [true, false] {
        let provider =
            Arc::new(MockProvider::new_accept_all().with_chat_signature_support(supports));
        provider.use_provider_tee_signatures();
        stack
            .pool
            .register_provider(EMBEDDING.to_owned(), provider.clone())
            .await;
        let response = stack
            .post_once(
                &key,
                "/v1/embeddings",
                json!({"model": EMBEDDING, "input": "Hello"}),
            )
            .await;
        assert_eq!(response.status_code(), 200);
        let id = first_id(&response.text());
        assert_eq!(provider.unpinned_chat_ids(), vec![id.clone()]);
        assert!(stack.pool.get_provider_by_chat_id(&id).await.is_none());
        let signature = read_signature(&stack, &key, &id, "ed25519").await;
        if supports {
            assert_eq!(signature["signing_algo"], "ed25519");
        } else {
            assert_eq!(signature["error_code"], "SIGNATURE_UNSUPPORTED");
        }
    }
}

#[tokio::test]
async fn embeddings_only_fetch_signatures_for_storable_receipt_ids() {
    let stack = crate::usage_routes::stack().await;
    let (key, _) = stack.tenant("embedding-receipt-ids").await;
    let cases = [
        ("!".to_owned(), true),
        ("x".repeat(255), true),
        ("x".repeat(256), false),
        ("emb one".to_owned(), false),
        ("emb\tone".to_owned(), false),
        ("emb-é".to_owned(), false),
    ];
    for (id, valid) in &cases {
        let body = json!({"id": id, "object": "list", "data": [], "usage": {"total_tokens": 3}});
        let bytes = serde_json::to_vec(&body).unwrap();
        let provider = Arc::new(
            MockProvider::new_accept_all().with_embeddings_raw_handler(move |_| body.clone()),
        );
        provider.use_provider_tee_signatures();
        stack
            .pool
            .register_provider(EMBEDDING.to_owned(), provider.clone())
            .await;
        let mark = stack.cp.mark().await;
        let response = stack
            .post_once(
                &key,
                "/v1/embeddings",
                json!({"model": EMBEDDING, "input": "Hello"}),
            )
            .await;
        assert_eq!(response.status_code(), 200);
        assert_eq!(response.as_bytes().as_ref(), bytes.as_slice());
        let fetches = provider
            .tracing_calls()
            .iter()
            .filter(|call| call.operation == "get_signature")
            .count();
        let writes = stack
            .cp
            .outbound_since(mark)
            .await
            .iter()
            .filter(|call| call.starts_with("PUT"))
            .count();
        assert_eq!(fetches, if *valid { 2 } else { 0 }, "id={id:?}");
        assert_eq!(writes, usize::from(*valid), "id={id:?}");
        assert_eq!(provider.unpinned_chat_ids().len(), usize::from(*valid));
        assert!(stack.pool.get_provider_by_chat_id(id).await.is_none());
    }
    for record in stack.published_exactly(cases.len()).await {
        assert_eq!(crate::records::qty(&record, "input_tokens"), Some(3));
    }
}
