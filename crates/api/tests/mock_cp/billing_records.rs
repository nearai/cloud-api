//! The usage message each non-chat route publishes: the unit it bills, the id it carries and
//! what the route does when the queue refuses the message.
//!
//! The per-route differences pinned here are deliberate:
//! - `inference_id` is minted for the message, a random v4, never derived from the provider's
//!   id. The provider's id travels in `id` for the routes that have one (images, System One)
//!   and is absent for audio, rerank, embeddings, score and the privacy routes.
//! - Audio, rerank and embeddings fail closed on a refused message. Image generation and
//!   edit, score, privacy classify and redact and System One retry once before returning a
//!   billable response; the auto-redact classify charge is best effort.
//! - A completed provider response that reports no billable unit is a 502 without a billing
//!   id and nothing is published.

use crate::common::{E2E_QWEN_MODEL_NAME as MODEL, MOCK_USER_AGENT};
use crate::cp::CatalogModelFixture;
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::mock::MockProvider;
use inference_providers::SystemOneResponseWithBytes;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use uuid::Uuid;

const RERANKER: &str = "Qwen/Qwen3-Reranker-0.6B";
const EMBEDDING: &str = "Qwen/Qwen3-Embedding-0.6B";
const IMAGE: &str = "Qwen/Qwen-Image-2512";
const PRIVACY: &str = "openai/privacy-filter";
const AUDIO: &str = "billing-records/Whisper";
const DECISIONS: &str = "typesafe/billing-records";

fn provider_as_trait(
    provider: &Arc<MockProvider>,
) -> Arc<dyn inference_providers::InferenceProvider + Send + Sync> {
    provider.clone()
}

async fn stack_with(extra: Vec<CatalogModelFixture>) -> Stack {
    let mut models = vec![
        CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
        CatalogModelFixture::listed(RERANKER, 1_000_000, 0),
        CatalogModelFixture::listed(EMBEDDING, 1_000_000, 0),
        CatalogModelFixture::listed(IMAGE, 0, 0),
        CatalogModelFixture::listed(PRIVACY, 1_000_000, 0),
        CatalogModelFixture::listed(AUDIO, 1_000_000, 0),
    ];
    models.extend(extra);
    let stack = Stack::start_with(StackOptions {
        models,
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(AUDIO.to_string(), provider_as_trait(&stack.provider))
        .await;
    stack
}

async fn stack() -> Stack {
    stack_with(vec![]).await
}

fn png() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    ImageGeneration,
    ImageEdit,
    Audio,
    Rerank,
    Embeddings,
    Score,
    PrivacyClassify,
    PrivacyRedact,
}

use Route::*;

const RETRIES_ONCE: [Route; 5] = [
    ImageGeneration,
    ImageEdit,
    Score,
    PrivacyClassify,
    PrivacyRedact,
];
const FAILS_CLOSED: [Route; 3] = [Audio, Rerank, Embeddings];

impl Route {
    async fn send(self, stack: &Stack, key: &str) -> axum_test::TestResponse {
        self.send_audio_bytes(stack, key, 100 * 1024).await
    }

    async fn send_audio_bytes(
        self,
        stack: &Stack,
        key: &str,
        audio_bytes: usize,
    ) -> axum_test::TestResponse {
        let json_post = |path: &str, body: Value| stack.post(key, path, body);
        let request = match self {
            ImageGeneration => json_post(
                "/v1/images/generations",
                json!({"model": IMAGE, "prompt": "A sunset over mountains", "n": 1,
                        "response_format": "b64_json"}),
            ),
            ImageEdit => stack
                .server
                .post("/v1/images/edits")
                .add_header("Authorization", format!("Bearer {key}"))
                .add_header("User-Agent", MOCK_USER_AGENT)
                .multipart(
                    axum_test::multipart::MultipartForm::new()
                        .add_part(
                            "image",
                            axum_test::multipart::Part::bytes(png())
                                .file_name("image.png")
                                .mime_type("image/png"),
                        )
                        .add_text("model", IMAGE)
                        .add_text("prompt", "Make the sky clear"),
                ),
            Audio => stack
                .server
                .post("/v1/audio/transcriptions")
                .add_header("Authorization", format!("Bearer {key}"))
                .add_header("User-Agent", MOCK_USER_AGENT)
                .multipart(
                    axum_test::multipart::MultipartForm::new()
                        .add_part(
                            "file",
                            axum_test::multipart::Part::bytes(vec![0u8; audio_bytes])
                                .file_name("test.mp3")
                                .mime_type("audio/mpeg"),
                        )
                        .add_text("model", AUDIO),
                ),
            Rerank => json_post(
                "/v1/rerank",
                json!({"model": RERANKER, "query": "capital of France?",
                        "documents": ["Brasilia is in Brazil.", "Paris is in France."]}),
            ),
            Embeddings => json_post(
                "/v1/embeddings",
                json!({"model": EMBEDDING, "input": "Hello world"}),
            ),
            Score => json_post(
                "/v1/score",
                json!({"model": RERANKER, "text_1": "capital of France?",
                        "text_2": "Paris is in France."}),
            ),
            PrivacyClassify => json_post(
                "/v1/privacy/classify",
                json!({"model": PRIVACY, "input": "My SSN is 123-45-6789",
                        "threshold": 0.5}),
            ),
            PrivacyRedact => json_post(
                "/v1/privacy/redact",
                json!({"model": PRIVACY, "input": "Email alice@example.com please"}),
            ),
        };
        // Every route costs the platform one admission call and nothing after it.
        stack.admitted_once(request).await
    }
}

/// The published message must carry the id the response advertises.
fn assert_billing_header(response: &axum_test::TestResponse, event: &Value) {
    assert_eq!(
        response.header("Inference-Id").to_str().unwrap(),
        event["usage"]["inference_id"].as_str().unwrap()
    );
    let exposed = response.header("Access-Control-Expose-Headers");
    let exposed = exposed.to_str().expect("a valid CORS exposure header");
    assert!(
        exposed == "*"
            || exposed
                .split(',')
                .any(|name| name.trim().eq_ignore_ascii_case("Inference-Id")),
        "Inference-Id must be readable by browser clients"
    );
}

fn inference_id(event: &Value) -> Uuid {
    event["usage"]["inference_id"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap()
}

/// The id is minted for the message: a v4, not derived from the provider's id.
fn assert_minted(event: &Value) {
    assert_eq!(
        inference_id(event).get_version_num(),
        4,
        "inference_id is a random v4: {event}"
    );
}

fn assert_random_v4(event: &Value) {
    assert_minted(event);
    assert!(event["usage"].get("id").is_none(), "{event}");
}

#[tokio::test]
async fn each_route_publishes_the_unit_it_bills_with_a_minted_id() {
    let stack = stack().await;
    let (key, _) = stack.tenant("billing").await;
    let usage = |event: &Value, field: &str| event["usage"][field].clone();

    let response = ImageGeneration.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(1).await[0].clone();
    assert_eq!(usage(&event, "inference_type"), "image_generation");
    assert_eq!(usage(&event, "image_count"), 1);
    assert!(event["usage"].get("input_tokens").is_none());
    assert!(usage(&event, "id")
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert_minted(&event);
    assert_billing_header(&response, &event);

    let response = ImageEdit.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(2).await[1].clone();
    assert_eq!(usage(&event, "inference_type"), "image_edit");
    assert_eq!(usage(&event, "image_count"), 1);
    assert!(usage(&event, "id")
        .as_str()
        .is_some_and(|id| !id.is_empty()));
    assert_minted(&event);
    assert_billing_header(&response, &event);

    // The mock provider reports the duration as the file size in KB times 0.1 s: 100 KB is 10 s.
    let response = Audio.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(3).await[2].clone();
    assert_eq!(usage(&event, "inference_type"), "audio_transcription");
    assert_eq!(usage(&event, "duration_seconds"), 10, "{event}");
    assert_random_v4(&event);
    assert_billing_header(&response, &event);

    // The mock provider reports a fixed 50 tokens for rerank and 10 for embeddings.
    let response = Rerank.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(4).await[3].clone();
    assert_eq!(usage(&event, "inference_type"), "rerank");
    assert_eq!(usage(&event, "input_tokens"), 50);
    assert_random_v4(&event);
    assert_billing_header(&response, &event);

    let response = Embeddings.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(5).await[4].clone();
    assert_eq!(usage(&event, "inference_type"), "embedding");
    assert_eq!(usage(&event, "input_tokens"), 10);
    assert_random_v4(&event);
    assert_billing_header(&response, &event);

    // Score bills the tokens the response reports.
    let response = Score.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    let reported = body["usage"]["prompt_tokens"].as_i64().unwrap();
    assert!(
        reported > 1,
        "the fixture must tell measured usage from one flat unit"
    );
    let event = stack.published(6).await[5].clone();
    assert_eq!(usage(&event, "inference_type"), "score");
    assert_eq!(usage(&event, "input_tokens"), reported);
    assert_random_v4(&event);
    assert_billing_header(&response, &event);

    // Classify bills the sum of the entries' tokens; redact is billed as a classify.
    let response = PrivacyClassify.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let expected: i64 = response.json::<Value>()["data"]
        .as_array()
        .expect("data entries")
        .iter()
        .filter_map(|d| d["usage"]["input_tokens"].as_i64())
        .filter(|t| *t >= 0)
        .sum();
    let event = stack.published(7).await[6].clone();
    assert_eq!(usage(&event, "inference_type"), "privacy_classify");
    assert!(expected > 0);
    assert_eq!(usage(&event, "input_tokens"), expected);
    assert_random_v4(&event);

    let response = PrivacyRedact.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(8).await[7].clone();
    assert_eq!(usage(&event, "inference_type"), "privacy_classify");
    assert!(usage(&event, "input_tokens").as_i64().unwrap() > 0);
    assert_random_v4(&event);
    stack.published_exactly(8).await;
}

/// One refused message: the routes that retry answer 200 with the one message published by
/// the second attempt; the routes that fail closed answer 500 and publish nothing.
#[tokio::test]
async fn a_refused_message_is_retried_once_or_fails_the_route_closed() {
    let stack = stack().await;
    let (key, _) = stack.tenant("refused").await;

    let mut published = 0;
    let mut attempts = stack.usage.attempts.load(Ordering::SeqCst);
    for route in RETRIES_ONCE {
        stack.usage.fail_next.store(1, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            200,
            "{route:?}: {}",
            response.text()
        );
        published += 1;
        let events = stack.published(published).await;
        assert_billing_header(&response, &events[published - 1]);
        let now = stack.usage.attempts.load(Ordering::SeqCst);
        assert_eq!(now - attempts, 2, "{route:?}: one refusal, one retry");
        attempts = now;
    }
    for route in FAILS_CLOSED {
        stack.usage.fail_next.store(1, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            500,
            "{route:?}: {}",
            response.text()
        );
        assert!(
            response.maybe_header("Inference-Id").is_none(),
            "{route:?} must not advertise an unrecorded id"
        );
        let now = stack.usage.attempts.load(Ordering::SeqCst);
        assert_eq!(now - attempts, 1, "{route:?}: no retry");
        attempts = now;
    }
    stack.published_exactly(published).await;
}

/// Two refused messages: the routes that retry once give up with a 500 and no billing id.
#[tokio::test]
async fn a_message_refused_twice_leaves_no_billing_id_on_the_response() {
    let stack = stack().await;
    let (key, _) = stack.tenant("refusedtwice").await;
    let mut attempts = 0;
    for route in RETRIES_ONCE {
        stack.usage.fail_next.store(2, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            500,
            "{route:?}: {}",
            response.text()
        );
        assert!(
            response.maybe_header("Inference-Id").is_none(),
            "{route:?} must not advertise an unrecorded id"
        );
        let now = stack.usage.attempts.load(Ordering::SeqCst);
        assert_eq!(now - attempts, 2, "{route:?} retries once");
        attempts = now;
    }
    assert!(stack.usage.sent().is_empty());
}

/// A completed provider response that reports no billable unit is not a success.
#[tokio::test]
async fn a_response_without_billable_units_is_a_502_with_no_billing_id() {
    let silent = Arc::new(MockProvider::new_accept_all());
    silent.set_report_zero_usage(true).await;
    let stack = stack().await;
    let (key, _) = stack.tenant("zero").await;
    // Embeddings and rerank report zero usage from this provider; audio reports zero seconds
    // for a file under 1 KB.
    for model in [EMBEDDING, RERANKER] {
        stack
            .pool
            .register_provider(model.to_string(), provider_as_trait(&silent))
            .await;
    }

    for (route, response) in [
        (Embeddings, Embeddings.send(&stack, &key).await),
        (Rerank, Rerank.send(&stack, &key).await),
        (Audio, Audio.send_audio_bytes(&stack, &key, 512).await),
    ] {
        assert_eq!(response.status_code(), 502, "{route:?}");
        let body: Value = response.json();
        assert_eq!(body["error"]["type"], "server_error", "{route:?}");
        // The message ties the 502 to the zero-unit rule, not to a provider error.
        assert_eq!(
            body["error"]["message"], "Provider did not return billable usage",
            "{route:?}"
        );
        assert!(
            response.maybe_header("Inference-Id").is_none(),
            "{route:?}: a response without billable usage must not advertise a billing id"
        );
    }
    assert!(stack.usage.sent().is_empty());
}

/// With auto-redact on, the classify charge is a message of its own next to the chat's. A
/// streamed chat bills the classify charge before the stream ends: a refused classify
/// message neither fails the chat nor is retried.
#[tokio::test]
async fn the_auto_redact_classify_charge_is_published_and_is_best_effort() {
    let stack = stack().await;
    let (key, _) = stack.tenant("autoredact").await;
    let chat = |stream: bool| {
        stack
            .chat(
                &key,
                json!({"model": MODEL, "stream": stream, "messages": [{"role": "user",
                    "content": "Please reach out to alice@example.com"}]}),
            )
            .add_header("x-auto-redact", "on")
    };

    let response = chat(false).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let events = stack.published_exactly(2).await;
    let classify: Vec<&Value> = events
        .iter()
        .filter(|e| e["usage"]["inference_type"] == "privacy_classify")
        .collect();
    assert_eq!(classify.len(), 1, "one classify charge: {events:?}");
    assert_eq!(classify[0]["usage"]["model"], PRIVACY);
    assert!(classify[0]["usage"]["input_tokens"].as_i64().unwrap() > 0);
    assert_random_v4(classify[0]);
    assert!(events
        .iter()
        .any(|e| e["usage"]["inference_type"] == "chat_completion"));

    // The classify charge is published by a task detached from the response, so it and the
    // stream's own message reach the queue in either order. Refuse the classify message by its
    // type, not by position, so the same message is refused on every run.
    let offered_before = stack.offered(2).await.len();
    *stack.usage.fail_matching.lock().unwrap() = Some("privacy_classify".to_string());
    let response = chat(true).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(response.text().contains("[DONE]"));
    // Both messages of the streamed request have been offered once the count has grown by two;
    // the refused one is not offered again.
    let offered = stack.offered(offered_before + 2).await;
    let new_offers = &offered[offered_before..];
    let classify_offers = new_offers
        .iter()
        .filter(|e| e["usage"]["inference_type"] == "privacy_classify")
        .count();
    assert_eq!(
        classify_offers, 1,
        "the refused classify charge was offered once"
    );
    let events = stack.published_exactly(3).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| e["usage"]["inference_type"] == "privacy_classify")
            .count(),
        1,
        "the refused classify charge was not published, nor retried"
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| e["usage"]["inference_type"] == "chat_completion_stream")
            .count(),
        1,
        "the stream's own message was published"
    );
    assert_eq!(
        stack.usage.offered.lock().unwrap().len() - offered_before,
        2,
        "one refused classify message and the stream's own message, no retry"
    );
}

async fn decisions_stack() -> Stack {
    let stack = stack_with(vec![
        CatalogModelFixture::listed(DECISIONS, 3, 2).output_modalities(&["decisions"])
    ])
    .await;
    let provider = Arc::new(
        MockProvider::new_accept_all().with_systemone_handler(|request, _| {
            let raw = serde_json::to_vec(&json!({
                "id": format!("decision-{}", Uuid::new_v4()),
                "model": "jev-1.13.0",
                "answers": {"billing": {"type": "noul", "noul": 0.95}},
                "usage": {"input_tokens": 10, "output_tokens": 3}
            }))
            .expect("fixture serializes");
            SystemOneResponseWithBytes::parse(raw, &request)
        }),
    );
    stack
        .pool
        .register_provider(DECISIONS.to_string(), provider_as_trait(&provider))
        .await;
    stack
}

fn systemone(stack: &Stack, key: &str) -> axum_test::TestRequest {
    stack.post(
        key,
        "/v1/systemone",
        json!({"model": DECISIONS, "state": {"message": "Please refund this charge"},
            "questions": {"billing": {"type": "noul", "instructions": "Is this about billing?"}}}),
    )
}

#[tokio::test]
async fn system_one_publishes_its_tokens_with_the_decision_id_and_retries_once() {
    let stack = decisions_stack().await;
    let (key, _) = stack.tenant("decisions").await;

    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let decision_id = response
        .header("x-generation-id")
        .to_str()
        .expect("generation id header")
        .to_string();
    let event = stack.published(1).await[0].clone();
    assert_eq!(event["usage"]["inference_type"], "decisions");
    assert_eq!(event["usage"]["input_tokens"], 10);
    assert_eq!(event["usage"]["output_tokens"], 3);
    assert_eq!(event["usage"]["id"], decision_id);
    assert_minted(&event);
    assert_billing_header(&response, &event);

    // One refused message is retried; two leave the response without a billing id.
    let attempts = stack.usage.attempts.load(Ordering::SeqCst);
    stack.usage.fail_next.store(1, Ordering::SeqCst);
    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(stack.usage.attempts.load(Ordering::SeqCst) - attempts, 2);
    stack.published(2).await;

    let attempts = stack.usage.attempts.load(Ordering::SeqCst);
    stack.usage.fail_next.store(2, Ordering::SeqCst);
    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    assert!(response.maybe_header("Inference-Id").is_none());
    assert_eq!(stack.usage.attempts.load(Ordering::SeqCst) - attempts, 2);
    stack.published_exactly(2).await;
}
