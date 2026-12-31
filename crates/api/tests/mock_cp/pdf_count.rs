//! A `/v1/messages` request with a PDF is admitted against the model's whole context first;
//! when that is refused for credit alone and every document is base64, the request is counted
//! upstream and admitted once more, under the same request id, with the count.

use crate::admit::AdmitAnswer;
use crate::cp::{CatalogModelFixture, GrantFixture};
use crate::stack::{Stack, StackOptions};
use cp_client::admit::ErrorCode;
use futures::StreamExt;
use inference_providers::mock::MockProvider;
use inference_providers::{AnthropicRawEndpoint, AnthropicRawResponse};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

const MODEL: &str = "anthropic/pdf-count";
const CONTEXT: u64 = 200_000;
const COUNT: u64 = 12_345;
const CREDIT_REFUSAL: &str = "remaining credit balance";

/// What the mock provider saw, and how its count endpoint answers.
struct Upstream {
    counts: Mutex<Vec<Value>>,
    messages: Mutex<usize>,
    count_status: u16,
    /// Holds count answers back until it has permits, when set.
    gate: Option<Arc<tokio::sync::Semaphore>>,
}

impl Upstream {
    fn counts(&self) -> Vec<Value> {
        self.counts.lock().unwrap().clone()
    }
}

fn answer(status: u16, body: Value) -> AnthropicRawResponse {
    let bytes = bytes::Bytes::from(body.to_string());
    AnthropicRawResponse {
        status: axum::http::StatusCode::from_u16(status).unwrap(),
        headers: Default::default(),
        body: Box::pin(futures::stream::iter([Ok(bytes)])),
    }
}

async fn stack(count_status: u16) -> (Stack, Arc<Upstream>) {
    gated_stack(count_status, None).await
}

async fn gated_stack(
    count_status: u16,
    gate: Option<Arc<tokio::sync::Semaphore>>,
) -> (Stack, Arc<Upstream>) {
    let mut model = CatalogModelFixture::listed(MODEL, 1_000, 1_000).anthropic_backend();
    model.context_length = CONTEXT as i32;
    let stack = Stack::start_with(StackOptions {
        models: vec![model],
        enable_anthropic_messages: true,
        ..StackOptions::default()
    })
    .await;
    let upstream = Arc::new(Upstream {
        counts: Mutex::new(Vec::new()),
        messages: Mutex::new(0),
        count_status,
        gate,
    });
    let seen = upstream.clone();
    let provider = Arc::new(MockProvider::new_accept_all().with_anthropic_raw_handler(
        move |request| match request.endpoint {
            AnthropicRawEndpoint::CountTokens => {
                seen.counts.lock().unwrap().push(request.body);
                if seen.count_status == 200 {
                    let mut counted = answer(200, json!({"input_tokens": COUNT}));
                    if let Some(gate) = seen.gate.clone() {
                        let body = counted.body;
                        counted.body = Box::pin(
                            futures::stream::once(async move {
                                gate.acquire().await.unwrap().forget();
                                body
                            })
                            .flatten(),
                        );
                    }
                    counted
                } else {
                    answer(seen.count_status, json!({"error": {"message": "secret"}}))
                }
            }
            AnthropicRawEndpoint::Messages => {
                *seen.messages.lock().unwrap() += 1;
                answer(
                    200,
                    json!({"id": "msg_1", "type": "message", "role": "assistant",
                        "model": MODEL, "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "ok"}],
                        "usage": {"input_tokens": 1, "output_tokens": 1}}),
                )
            }
        },
    ));
    stack
        .pool
        .register_provider(
            MODEL.to_string(),
            provider as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )
        .await;
    (stack, upstream)
}

/// What the request's `temperature`, a field the count endpoint does not take, adds to a count.
fn temperature_tokens() -> u64 {
    services::inference_provider_pool::body_requirement(&json!({"temperature": 0.2}))
}

fn source(kind: &str) -> Value {
    match kind {
        "base64" => json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}),
        "url" => json!({"type": "url", "url": "https://example.test/a.pdf"}),
        _ => json!({"type": "text", "media_type": "text/plain", "data": "hello"}),
    }
}

fn request(documents: &[&str]) -> Value {
    let mut content: Vec<Value> = documents
        .iter()
        .map(|kind| json!({"type": "document", "source": source(kind)}))
        .collect();
    content.push(json!({"type": "text", "text": "summarize"}));
    json!({"model": MODEL, "max_tokens": 1024, "stream": false, "temperature": 0.2,
        "messages": [{"role": "user", "content": content}]})
}

struct Sent {
    status: u16,
    text: String,
    admits: Vec<(uuid::Uuid, Option<u64>)>,
}

/// Sends `body` with the platform answering admit calls with `answers` in order.
async fn send(stack: &Stack, answers: Vec<fn(&GrantFixture) -> AdmitAnswer>, body: Value) -> Sent {
    static SENDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let key = crate::cp::key(&format!("pdf{n}"));
    let grant = GrantFixture::tenant();
    let answers = answers.into_iter().map(|answer| answer(&grant)).collect();
    stack.cp.grant_sequence(&key, &grant, answers).await;
    let mark = stack.cp.mark().await;
    let response = stack
        .post(&key, "/v1/messages", body)
        .add_header("x-api-key", &key)
        .add_header("anthropic-version", "2023-06-01")
        .await;
    let admits = stack
        .cp
        .admit_requests_since(mark)
        .await
        .into_iter()
        .map(|admit| (admit.request_id.0, admit.input_tokens_est))
        .collect();
    Sent {
        status: response.status_code().as_u16(),
        text: response.text(),
        admits,
    }
}

fn allow(grant: &GrantFixture) -> AdmitAnswer {
    AdmitAnswer::Allow(Box::new(grant.admitted()))
}

fn short_of_credit(_: &GrantFixture) -> AdmitAnswer {
    AdmitAnswer::Deny(ErrorCode::InsufficientBudget)
}

fn no_credit(_: &GrantFixture) -> AdmitAnswer {
    AdmitAnswer::Deny(ErrorCode::BudgetExhausted)
}

fn no_model(_: &GrantFixture) -> AdmitAnswer {
    AdmitAnswer::Deny(ErrorCode::ModelNotAllowed)
}

#[tokio::test]
async fn a_pdf_that_is_admitted_the_first_time_is_not_counted() {
    let (stack, upstream) = stack(200).await;
    let sent = send(&stack, vec![allow], request(&["base64"])).await;
    assert_eq!(sent.status, 200, "{}", sent.text);
    assert_eq!(sent.admits.len(), 1);
    // The first call reserves the model's whole context.
    assert_eq!(sent.admits[0].1, Some(CONTEXT));
    assert!(upstream.counts().is_empty());
}

#[tokio::test]
async fn a_credit_refusal_is_counted_and_admitted_again_with_the_count() {
    let (stack, upstream) = stack(200).await;
    let sent = send(
        &stack,
        vec![short_of_credit, allow],
        request(&["base64", "base64"]),
    )
    .await;
    assert_eq!(sent.status, 200, "{}", sent.text);
    assert_eq!(sent.admits.len(), 2);
    assert_eq!(sent.admits[0].1, Some(CONTEXT));
    assert_eq!(sent.admits[1].1, Some(COUNT + temperature_tokens()));
    assert_eq!(sent.admits[0].0, sent.admits[1].0, "one request id");
    let counts = upstream.counts();
    assert_eq!(counts.len(), 1);
    // The count request carries what the endpoint accepts and nothing it rejects.
    let fields: Vec<&str> = counts[0]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert!(
        fields.contains(&"messages") && fields.contains(&"model"),
        "{fields:?}"
    );
    for rejected in ["max_tokens", "stream", "temperature"] {
        assert!(!fields.contains(&rejected), "{rejected} was sent");
    }
    assert_eq!(*upstream.messages.lock().unwrap(), 1);
}

#[tokio::test]
async fn a_count_that_is_still_too_high_gives_the_credit_refusal() {
    let (stack, upstream) = stack(200).await;
    let sent = send(
        &stack,
        vec![short_of_credit, short_of_credit],
        request(&["base64"]),
    )
    .await;
    assert_eq!(sent.status, 402, "{}", sent.text);
    assert!(sent.text.contains(CREDIT_REFUSAL), "{}", sent.text);
    assert_eq!(sent.admits.len(), 2);
    assert_eq!(sent.admits[1].1, Some(COUNT + temperature_tokens()));
    assert_eq!(upstream.counts().len(), 1);
    assert_eq!(*upstream.messages.lock().unwrap(), 0);
}

#[tokio::test]
async fn a_count_that_fails_gives_the_original_refusal() {
    let (stack, upstream) = stack(500).await;
    let sent = send(&stack, vec![short_of_credit, allow], request(&["base64"])).await;
    assert_eq!(sent.status, 402, "{}", sent.text);
    assert!(sent.text.contains(CREDIT_REFUSAL), "{}", sent.text);
    assert!(!sent.text.contains("secret"), "no upstream text");
    assert_eq!(sent.admits.len(), 1, "no second admit");
    assert_eq!(upstream.counts().len(), 1);
}

#[tokio::test]
async fn a_url_document_is_never_counted() {
    let (stack, upstream) = stack(200).await;
    for documents in [&["url"][..], &["base64", "url"][..]] {
        let sent = send(&stack, vec![short_of_credit, allow], request(documents)).await;
        assert_eq!(sent.status, 402, "{}", sent.text);
        assert!(
            sent.text.contains("base64"),
            "the refusal says what can be counted"
        );
        assert_eq!(sent.admits.len(), 1);
    }
    assert!(upstream.counts().is_empty());
}

#[tokio::test]
async fn another_refusal_reason_is_never_counted() {
    let (stack, upstream) = stack(200).await;
    for refusal in [no_credit, no_model] {
        let sent = send(&stack, vec![refusal, allow], request(&["base64"])).await;
        assert_ne!(sent.status, 200, "{}", sent.text);
        assert_eq!(sent.admits.len(), 1);
    }
    assert!(upstream.counts().is_empty());
}

#[tokio::test]
async fn a_request_without_a_remote_document_is_admitted_once_at_its_own_estimate() {
    let (stack, upstream) = stack(200).await;
    for documents in [&[][..], &["text"][..]] {
        let sent = send(&stack, vec![short_of_credit, allow], request(documents)).await;
        assert_eq!(sent.status, 402, "{}", sent.text);
        assert_eq!(sent.admits.len(), 1);
        let estimate = sent.admits[0].1.expect("an estimate");
        assert!(
            estimate < 1_000,
            "the body's own estimate, not the context: {estimate}"
        );
    }
    assert!(upstream.counts().is_empty());
}

#[tokio::test]
async fn a_field_left_out_of_the_count_is_added_to_it() {
    let (stack, upstream) = stack(200).await;
    let mut body = request(&["base64"]);
    let output_config =
        json!({"format": {"type": "json_schema", "schema": {"description": "x".repeat(30_000)}}});
    body["output_config"] = output_config.clone();
    let left_out = services::inference_provider_pool::body_requirement(
        &json!({"output_config": output_config}),
    );
    assert!(left_out > 5_000, "{left_out}");
    let sent = send(&stack, vec![short_of_credit, allow], body).await;
    assert_eq!(sent.status, 200, "{}", sent.text);
    assert_eq!(sent.admits.len(), 2);
    assert_eq!(
        sent.admits[1].1,
        Some(COUNT + temperature_tokens() + left_out)
    );
    // The field is not sent to the count endpoint.
    let counts = upstream.counts();
    assert_eq!(counts.len(), 1);
    assert!(counts[0].get("output_config").is_none());
}

#[tokio::test]
async fn a_spent_count_bucket_gives_the_original_refusal_without_a_count() {
    let (stack, upstream) = stack(200).await;
    let key = crate::cp::key("pdfbucket");
    let grant = GrantFixture::tenant();
    stack
        .cp
        .grant_sequence(&key, &grant, vec![short_of_credit(&grant)])
        .await;
    let post = || async {
        stack
            .post(&key, "/v1/messages", request(&["base64"]))
            .add_header("x-api-key", &key)
            .add_header("anthropic-version", "2023-06-01")
            .await
    };
    // The bucket holds 100 counts; each of these takes one.
    for _ in 0..100 {
        let response = post().await;
        assert_eq!(response.status_code().as_u16(), 402, "{}", response.text());
    }
    assert_eq!(upstream.counts().len(), 100);
    let mark = stack.cp.mark().await;
    let response = post().await;
    assert_eq!(response.status_code().as_u16(), 402, "{}", response.text());
    assert!(
        response.text().contains(CREDIT_REFUSAL),
        "{}",
        response.text()
    );
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 1);
    assert_eq!(upstream.counts().len(), 100, "no further count");
}

#[tokio::test]
async fn a_count_over_the_bound_in_flight_is_a_503_to_retry_at_once() {
    const BOUND: usize = 8;
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let (stack, upstream) = gated_stack(200, Some(gate.clone())).await;
    let held = futures::future::join_all((0..BOUND).map(|_| {
        send(
            &stack,
            vec![short_of_credit, short_of_credit],
            request(&["base64"]),
        )
    }));
    let over = async {
        while upstream.counts().len() < BOUND {
            // sleep: poll interval of a timeout-bounded wait.
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let key = crate::cp::key("pdfover");
        let grant = GrantFixture::tenant();
        let answers = vec![short_of_credit(&grant), allow(&grant)];
        stack.cp.grant_sequence(&key, &grant, answers).await;
        let response = stack
            .post(&key, "/v1/messages", request(&["base64"]))
            .add_header("x-api-key", &key)
            .add_header("anthropic-version", "2023-06-01")
            .await;
        assert_eq!(response.status_code().as_u16(), 503, "{}", response.text());
        assert_eq!(response.header("retry-after"), "2");
        assert!(!response.text().contains("redit"), "not a credit refusal");
        assert_eq!(upstream.counts().len(), BOUND, "no further count");
        gate.add_permits(BOUND + 1);
    };
    let (held, ()) = futures::join!(held, over);
    assert!(held.iter().all(|sent| sent.status == 402));
    // The bound is free again.
    let sent = send(&stack, vec![short_of_credit, allow], request(&["base64"])).await;
    assert_eq!(sent.status, 200, "{}", sent.text);
}
