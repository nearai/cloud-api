//! The usage record each non-chat route publishes: the unit it bills, the id it carries and
//! what the route does when the record cannot be published.
//!
//! What is pinned here is deliberate:
//! - Every record is keyed by the request: its `request_id` is the response's `Inference-Id`,
//!   at the admitted attempt. No provider id travels in a record.
//! - A route that records before it answers waits a bounded time for the record, tries once
//!   more when it is refused, and fails the request when it is refused again.
//! - A completed provider response that reports no billable unit is a 502, and the request
//!   ends with one `not_billed` final.
//! - The auto-redact classify pass has no record of its own: a record is priced from the
//!   request's admission, which priced the chat's model.

use crate::common::{E2E_QWEN_MODEL_NAME as MODEL, MOCK_USER_AGENT};
use crate::cp::CatalogModelFixture;
use crate::records::qty;
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use crate::usage_routes::assert_attributed;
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
const ANTHROPIC: &str = "anthropic/billing-records";

/// A provider of [`ANTHROPIC`] that answers a native, non-streamed message.
async fn register_anthropic(stack: &Stack) {
    let provider = MockProvider::new_accept_all().with_anthropic_raw_handler(|_| {
        let body = json!({"id": "msg_billing", "type": "message", "role": "assistant",
            "model": ANTHROPIC, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 4, "output_tokens": 2}});
        inference_providers::AnthropicRawResponse {
            status: axum::http::StatusCode::OK,
            headers: Default::default(),
            body: Box::pin(futures::stream::iter([Ok(bytes::Bytes::from(
                body.to_string(),
            ))])),
        }
    });
    stack
        .pool
        .register_provider(
            ANTHROPIC.to_string(),
            provider_as_trait(&Arc::new(provider)),
        )
        .await;
}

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
        CatalogModelFixture::listed(ANTHROPIC, 1_000_000, 0).anthropic_backend(),
    ];
    models.extend(extra);
    let stack = Stack::start_with(StackOptions {
        models,
        enable_anthropic_messages: true,
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(AUDIO.to_string(), provider_as_trait(&stack.provider))
        .await;
    register_anthropic(&stack).await;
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
    AnthropicMessages,
}

use Route::*;

/// Every route that records its usage before it answers.
const RECORDS_FIRST: [Route; 9] = [
    ImageGeneration,
    ImageEdit,
    Score,
    PrivacyClassify,
    PrivacyRedact,
    Audio,
    Rerank,
    Embeddings,
    AnthropicMessages,
];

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
            AnthropicMessages => json_post(
                "/v1/messages",
                json!({"model": ANTHROPIC, "max_tokens": 64,
                        "messages": [{"role": "user", "content": "hi"}]}),
            )
            .add_header("anthropic-version", "2023-06-01"),
        };
        // Every route costs the platform one admission call and nothing after it.
        stack.admitted_once(request).await
    }
}

/// The record is the request's: keyed by the response's `Inference-Id`, at the admitted
/// attempt, as its one final.
fn assert_keyed_by(event: &Value, response: &axum_test::TestResponse) {
    crate::request_id::assert_request_id_headers(response);
    assert_eq!(
        event["payload"]["request_id"],
        response.header("inference-id").to_str().unwrap(),
        "{event}"
    );
    assert_eq!(event["payload"]["attempt"], 0);
    assert_eq!(event["payload"]["admission"]["final"], true);
    assert_eq!(event["payload"]["admission"]["billed_attempts"], json!([0]));
}

fn product(event: &Value) -> &str {
    event["payload"]["product"].as_str().unwrap()
}

#[tokio::test]
async fn each_route_publishes_the_unit_it_bills_under_its_request_id() {
    let stack = stack().await;
    let (key, grant) = stack.tenant("billing").await;

    let response = ImageGeneration.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let image = response.json::<Value>()["data"][0]["b64_json"].clone();
    assert!(image.as_str().is_some_and(|data| !data.is_empty()));
    let event = stack.published(1).await[0].clone();
    assert_eq!(product(&event), "image");
    assert_eq!(qty(&event, "images"), Some(1));
    assert_eq!(qty(&event, "input_tokens"), None);
    assert_keyed_by(&event, &response);

    let response = ImageEdit.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(2).await[1].clone();
    assert_eq!(product(&event), "image");
    assert_eq!(qty(&event, "images"), Some(1));
    assert_keyed_by(&event, &response);

    // The mock provider reports the duration as the file size in KB times 0.1 s: 100 KB is 10 s.
    let response = Audio.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(3).await[2].clone();
    assert_eq!(product(&event), "audio");
    assert_eq!(qty(&event, "audio_seconds"), Some(10), "{event}");
    assert_keyed_by(&event, &response);

    // The mock provider reports a fixed 50 tokens for rerank and 10 for embeddings.
    let response = Rerank.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(4).await[3].clone();
    assert_eq!(product(&event), "embedding");
    assert_eq!(qty(&event, "input_tokens"), Some(50));
    assert_eq!(qty(&event, "output_tokens"), None);
    assert_keyed_by(&event, &response);

    let response = Embeddings.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(5).await[4].clone();
    assert_eq!(product(&event), "embedding");
    assert_eq!(qty(&event, "input_tokens"), Some(10));
    assert_keyed_by(&event, &response);

    // Score bills the tokens the response reports.
    let response = Score.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    let reported = body["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        reported > 1,
        "the fixture must tell measured usage from one flat unit"
    );
    let event = stack.published(6).await[5].clone();
    assert_eq!(product(&event), "embedding");
    assert_eq!(qty(&event, "input_tokens"), Some(reported));
    assert_keyed_by(&event, &response);

    // Classify bills the sum of the entries' tokens; redact is billed as a classify. Both are
    // admitted as chat.
    let response = PrivacyClassify.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let expected: u64 = response.json::<Value>()["data"]
        .as_array()
        .expect("data entries")
        .iter()
        .filter_map(|d| d["usage"]["input_tokens"].as_u64())
        .sum();
    let event = stack.published(7).await[6].clone();
    assert_eq!(product(&event), "chat");
    assert!(expected > 0);
    assert_eq!(qty(&event, "input_tokens"), Some(expected));
    assert_keyed_by(&event, &response);

    let response = PrivacyRedact.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(8).await[7].clone();
    assert!(qty(&event, "input_tokens").unwrap() > 0);
    assert_keyed_by(&event, &response);
    for event in stack.published_exactly(8).await {
        assert_attributed(&event, &grant);
    }
}

/// A route whose usage carries no provider type (embeddings here) is priced at the route
/// candidate of the type the provider pool sent it to, not at candidate 0.
#[tokio::test]
async fn usage_without_a_provider_type_is_priced_at_the_candidate_of_the_type_that_served_it() {
    let stack = stack().await;
    let api_key = crate::cp::key("served-type");
    let grant = crate::cp::GrantFixture::tenant();
    let mut admitted = grant.admitted();
    let mut first = crate::admit::candidate(0);
    first.provider_type = cp_client::admit::ServedProviderType::Vllm;
    admitted.route = vec![first, crate::admit::candidate(1)];
    stack.cp.grant_admitted(&api_key, &grant, admitted).await;

    // The mock provider is an `external` one: candidate 1.
    let response = Embeddings.send(&stack, &api_key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let event = stack.published(1).await[0].clone();
    assert_eq!(
        event["payload"]["provider_id"], "fixture-provider-1",
        "{event}"
    );
}

/// An image or audio line the admit answer has no price for is still published with its
/// quantity: it is counted by meter, priced by the platform's ledger, and the record reports
/// at least the admitted estimate as its cost. Once the admit answer lists the price, the same request carries it in
/// the gross and the cost.
#[tokio::test]
async fn an_image_and_an_audio_line_are_published_whether_or_not_admit_priced_them() {
    use cp_client::admit::Meter;
    let stack = stack().await;

    let unpriced_key = crate::cp::key("unpricedmeters");
    let grant = crate::cp::GrantFixture::tenant();
    let mut admitted = grant.admitted();
    for list in &mut admitted.admission.prices {
        list.retain(|price| !matches!(price.meter, Meter::Images | Meter::AudioSeconds));
    }
    stack
        .cp
        .grant_admitted(&unpriced_key, &grant, admitted)
        .await;
    assert_eq!(
        ImageGeneration
            .send(&stack, &unpriced_key)
            .await
            .status_code(),
        200
    );
    assert_eq!(Audio.send(&stack, &unpriced_key).await.status_code(), 200);
    let records = stack.published(2).await;
    assert_eq!(qty(&records[0], "images"), Some(1), "{}", records[0]);
    assert_eq!(
        qty(&records[1], "audio_seconds"),
        Some(10),
        "{}",
        records[1]
    );
    // The unpriced line cannot make the request cheaper than what was reserved for it: the
    // release books the record's cost, so it is at least the admitted estimate.
    for record in &records {
        let est_micro = record["payload"]["admission"]["est_micro"]
            .as_u64()
            .unwrap();
        assert!(est_micro > 0, "{record}");
        assert_eq!(
            record["payload"]["admission"]["cost_micro"], est_micro,
            "{record}"
        );
        assert_eq!(
            record["payload"]["gross_nano"],
            est_micro * 1000,
            "{record}"
        );
    }
    let mut counted: Vec<Vec<String>> = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == services::usage_sink::METRIC_UNPRICED_METER)
        .map(|m| m.tags)
        .collect();
    counted.sort();
    let model = |name: &str| format!("model:{name}");
    assert_eq!(
        counted,
        vec![
            vec!["meter:audio_seconds".to_string(), model(AUDIO)],
            vec!["meter:images".to_string(), model(IMAGE)],
        ]
    );

    // The same requests once the admit answer lists both prices.
    let (priced_key, _) = stack.tenant("pricedmeters").await;
    assert_eq!(
        ImageGeneration
            .send(&stack, &priced_key)
            .await
            .status_code(),
        200
    );
    assert_eq!(Audio.send(&stack, &priced_key).await.status_code(), 200);
    let records = stack.published(4).await;
    for (record, meter) in records[2..].iter().zip(["images", "audio_seconds"]) {
        let (gross, cost) = crate::records::fixture_cost(record);
        assert!(gross > 0 && cost > 0, "{record}");
        assert_eq!(record["payload"]["gross_nano"], gross, "{record}");
        assert_eq!(
            record["payload"]["admission"]["cost_micro"], cost,
            "{record}"
        );
        assert!(qty(record, meter).is_some(), "{record}");
    }
    let still_counted = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == services::usage_sink::METRIC_UNPRICED_METER)
        .count();
    assert_eq!(still_counted, 2, "a priced line is not counted");
}

/// One refused record, with the spill queue down too: every route answers 200 with the one
/// record published by the second attempt.
#[tokio::test]
async fn a_refused_record_is_retried_once() {
    let stack = stack().await;
    let (key, _) = stack.tenant("refused").await;
    stack.usage.spill_down.store(true, Ordering::SeqCst);

    let mut attempts = stack.usage_offers();
    for (sent, route) in RECORDS_FIRST.into_iter().enumerate() {
        stack.usage.fail_next_usage.store(1, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            200,
            "{route:?}: {}",
            response.text()
        );
        stack.published(sent + 1).await;
        crate::request_id::assert_request_id_headers(&response);
        let now = stack.usage_offers();
        assert_eq!(now - attempts, 2, "{route:?}: one refusal, one retry");
        attempts = now;
    }
    stack.published_exactly(RECORDS_FIRST.len()).await;
}

/// A refused record goes to the spill queue: the route answers 200 at once, with no retry.
#[tokio::test]
async fn a_refused_record_is_spilled_and_the_route_succeeds() {
    let stack = stack().await;
    let (key, _) = stack.tenant("spill").await;
    for route in RECORDS_FIRST {
        let before = stack.usage_offers();
        let spilled = stack.usage.spilled().len();
        stack.usage.fail_next_usage.store(1, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            200,
            "{route:?}: {}",
            response.text()
        );
        assert_eq!(
            stack.usage_offers() - before,
            1,
            "{route:?}: no second send"
        );
        let spill = stack.usage.spilled();
        assert_eq!(spill.len(), spilled + 1, "{route:?}");
        let record = crate::records::checked(&spill[spilled]);
        assert_eq!(
            record["payload"]["request_id"],
            response.header("inference-id").to_str().unwrap()
        );
    }
}

/// Two refused records: the route gives up with a 500 and nothing is billed.
#[tokio::test]
async fn a_record_refused_twice_fails_the_route() {
    let stack = stack().await;
    let (key, _) = stack.tenant("refusedtwice").await;
    stack.usage.spill_down.store(true, Ordering::SeqCst);
    let mut attempts = 0;
    for route in RECORDS_FIRST {
        stack.usage.fail_next_usage.store(2, Ordering::SeqCst);
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            500,
            "{route:?}: {}",
            response.text()
        );
        crate::request_id::assert_request_id_headers(&response);
        if route == AnthropicMessages {
            assert_eq!(
                response.json::<Value>(),
                json!({"type": "error",
                    "error": {"type": "api_error", "message": "Failed to record usage"}})
            );
        }
        let now = stack.usage_offers();
        assert_eq!(now - attempts, 2, "{route:?} retries once");
        attempts = now;
    }
    stack.published_exactly(0).await;
}

/// A completed provider response that reports no billable unit is not a success, and the
/// request ends with nothing billed.
#[tokio::test]
async fn a_response_without_billable_units_is_a_502() {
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

    let mut ids = Vec::new();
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
        crate::request_id::assert_request_id_headers(&response);
        ids.push(
            response
                .header("inference-id")
                .to_str()
                .unwrap()
                .to_string(),
        );
    }
    let records = stack.published_exactly(3).await;
    for record in &records {
        assert_eq!(record["payload"]["status"], "not_billed", "{record}");
        assert_eq!(record["payload"]["meters"], json!([]));
        assert_eq!(record["payload"]["admission"]["cost_micro"], 0);
        assert!(ids.contains(
            &record["payload"]["request_id"]
                .as_str()
                .unwrap()
                .to_string()
        ));
    }
}

/// A failed image edit answers by the provider's status: a client error keeps it, with the
/// provider's own message scrubbed; a rate limit or server error is retried; a credential
/// or server error is a generic 500. An edit that succeeds on a later try is billed once.
#[tokio::test]
async fn a_failed_image_edit_answers_by_the_providers_status() {
    use inference_providers::ImageEditError;

    let stack = stack().await;
    let (key, _) = stack.tenant("editerrors").await;
    stack
        .pool
        .set_retry_initial_delay(std::time::Duration::from_millis(1));
    let error = |status_code| ImageEditError::HttpError {
        status_code,
        message: json!({"error": {"message": "size not found, see http://10.0.0.1:8000/x"}})
            .to_string(),
    };
    let tries = || {
        stack
            .provider
            .tracing_calls()
            .iter()
            .filter(|call| call.operation == "image_edit")
            .count()
    };
    let upstream =
        format!("Provider failed for model '{IMAGE}': size not found, see [URL_REDACTED]");
    let missing = format!("Provider failed for model '{IMAGE}': model not found");
    let failed = "Image edit failed";

    for (sent, status, error_type, message, expected_tries) in [
        (400, 400, "invalid_request_error", upstream.as_str(), 1),
        (413, 413, "invalid_request_error", upstream.as_str(), 1),
        (422, 422, "invalid_request_error", upstream.as_str(), 1),
        (404, 404, "not_found_error", missing.as_str(), 1),
        (429, 429, "rate_limit_error", upstream.as_str(), 4),
        (503, 500, "server_error", failed, 4),
        (401, 500, "server_error", failed, 1),
    ] {
        stack
            .provider
            .set_image_edit_errors(vec![error(sent); 8])
            .await;
        let before = tries();
        let response = ImageEdit.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            status,
            "{sent}: {}",
            response.text()
        );
        let body: Value = response.json();
        assert_eq!(body["error"]["type"], error_type, "{sent}");
        assert_eq!(body["error"]["message"], message, "{sent}");
        assert_eq!(tries() - before, expected_tries, "{sent}");
    }

    for sent in [429, 503] {
        stack
            .provider
            .set_image_edit_errors(vec![error(sent)])
            .await;
        let before = tries();
        let response = ImageEdit.send(&stack, &key).await;
        assert_eq!(response.status_code(), 200, "{sent}: {}", response.text());
        assert_eq!(tries() - before, 2, "{sent}");
    }

    // With a second provider, a missing model or refused credentials move on to it; a request
    // the provider calls wrong does not.
    let second = Arc::new(MockProvider::new_accept_all());
    stack
        .pool
        .register_providers(vec![
            (IMAGE.to_string(), provider_as_trait(&stack.provider)),
            (IMAGE.to_string(), provider_as_trait(&second)),
        ])
        .await;
    for (sent, expected_tries) in [(404, 2), (401, 2), (400, 1)] {
        for provider in [&stack.provider, &second] {
            provider.set_image_edit_errors(vec![error(sent); 8]).await;
        }
        let all_tries = || {
            tries()
                + second
                    .tracing_calls()
                    .iter()
                    .filter(|call| call.operation == "image_edit")
                    .count()
        };
        let before = all_tries();
        ImageEdit.send(&stack, &key).await;
        assert_eq!(all_tries() - before, expected_tries, "{sent}");
    }

    // Ten failed requests and two served ones, each with one final.
    let records = stack.published_exactly(12).await;
    let billed: Vec<_> = records
        .iter()
        .filter(|record| record["payload"]["status"] == "ok")
        .collect();
    assert_eq!(billed.len(), 2);
    for record in billed {
        assert_eq!(qty(record, "images"), Some(1), "{record}");
    }
}

/// The companion key of a request's auto-redact classify pass (spec v1.5.4 producer
/// pricing): `UUIDv5(NS_COMPANION, lower(request_id) ":auto_redact_classify")`.
fn classify_companion_id(request_id: &str) -> String {
    let ns = Uuid::parse_str("3f7c1e86-5a2d-4b90-9c3e-6d1a8b4f2e07").unwrap();
    Uuid::new_v5(&ns, format!("{request_id}:auto_redact_classify").as_bytes()).to_string()
}

/// P7: with auto-redact on, a chat publishes its own record and the classify pass's companion
/// record, keyed by the rule, unadmitted, at the classify model, with no producer price.
#[tokio::test]
async fn an_auto_redact_chat_publishes_its_record_and_a_classify_companion() {
    let stack = stack().await;
    let (key, _) = stack.tenant("autoredact").await;
    for stream in [false, true] {
        let before = stack.published(0).await.len();
        let began = std::time::Instant::now();
        let response = stack
            .chat(
                &key,
                json!({"model": MODEL, "stream": stream, "messages": [{"role": "user",
                    "content": "Please reach out to alice@example.com"}]}),
            )
            .add_header("x-auto-redact", "on")
            .await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
        let _ = response.text();
        let request_id = response
            .header("inference-id")
            .to_str()
            .unwrap()
            .to_string();
        let records = stack.published(before + 2).await;
        let parent = records
            .iter()
            .find(|r| r["payload"]["request_id"] == request_id.as_str())
            .expect("the chat's own record");
        assert_eq!(parent["payload"]["model_id"], MODEL);
        assert_eq!(parent["payload"]["admission"]["path"], "admitted");
        // The request's wall time: present, and no longer than the test has run.
        let duration = parent["payload"]["duration_ms"]
            .as_u64()
            .expect("duration_ms");
        assert!(duration <= began.elapsed().as_millis() as u64, "{duration}");
        let companion = records
            .iter()
            .find(|r| r["payload"]["request_id"] == classify_companion_id(&request_id).as_str())
            .expect("the classify companion");
        let payload = &companion["payload"];
        assert_eq!(payload["attempt"], 0);
        assert_eq!(payload["model_id"], PRIVACY);
        assert_eq!(payload["product"], "chat");
        assert_eq!(payload["status"], "ok");
        assert!(qty(companion, "input_tokens").unwrap() > 0);
        assert_eq!(payload["gross_nano"], 0);
        assert_eq!(
            payload["admission"],
            json!({"path": "unadmitted", "tier": parent["payload"]["admission"]["tier"],
                "final": true, "billed_attempts": [0], "est_micro": 0, "cost_micro": 0,
                "scopes": [], "holder": null, "reserved_attempt": null})
        );
    }
    stack.published_exactly(4).await;
    // The old "skipped and counted" outcome is gone.
    assert!(!stack.metrics.get_metrics().into_iter().any(|m| m
        .tags
        .contains(&"result:auto_redact_classify_unpriced".to_string())));
}

/// P8: the completion fails after the classify pass: the companion is still published, and
/// the request ends with its own `not_billed` final.
#[tokio::test]
async fn a_failed_completion_still_publishes_its_classify_companion() {
    let stack = stack().await;
    let (key, _) = stack.tenant("autoredactfail").await;
    stack
        .pool
        .set_retry_initial_delay(std::time::Duration::from_millis(1));
    stack
        .provider
        .set_stream_error_override(Some(inference_providers::CompletionError::HttpError {
            status_code: 500,
            message: "upstream failed".to_string(),
            is_external: false,
        }))
        .await;
    let response = stack
        .chat(
            &key,
            json!({"model": MODEL, "stream": true, "messages": [{"role": "user",
                "content": "Please reach out to alice@example.com"}]}),
        )
        .add_header("x-auto-redact", "on")
        .await;
    assert_ne!(response.status_code(), 200, "{}", response.text());
    let request_id = response
        .header("inference-id")
        .to_str()
        .unwrap()
        .to_string();
    let records = stack.published_exactly(2).await;
    assert!(records.iter().any(|r| r["payload"]["request_id"]
        == classify_companion_id(&request_id).as_str()
        && r["payload"]["status"] == "ok"));
    assert!(records
        .iter()
        .any(|r| r["payload"]["request_id"] == request_id.as_str()
            && r["payload"]["status"] == "not_billed"));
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
async fn system_one_publishes_its_tokens_under_its_request_id_and_retries_once() {
    let stack = decisions_stack().await;
    let (key, grant) = stack.tenant("decisions").await;
    stack.usage.spill_down.store(true, Ordering::SeqCst);

    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let decision_id = response
        .header("x-generation-id")
        .to_str()
        .expect("generation id header")
        .to_string();
    let event = stack.published(1).await[0].clone();
    assert_eq!(product(&event), "chat");
    assert_eq!(qty(&event, "input_tokens"), Some(10));
    assert_eq!(qty(&event, "output_tokens"), Some(3));
    assert!(!event.to_string().contains(&decision_id));
    assert_keyed_by(&event, &response);
    assert_attributed(&event, &grant);

    // One refused record is retried; two fail the route.
    let attempts = stack.usage_offers();
    stack.usage.fail_next_usage.store(1, Ordering::SeqCst);
    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(stack.usage_offers() - attempts, 2);
    stack.published(2).await;

    let attempts = stack.usage_offers();
    stack.usage.fail_next_usage.store(2, Ordering::SeqCst);
    let response = systemone(&stack, &key).await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    crate::request_id::assert_request_id_headers(&response);
    assert_eq!(stack.usage_offers() - attempts, 2);
    stack.published_exactly(2).await;
}

/// A route that records before its response stops waiting at its own limit while the
/// record is still being published: the response is delivered, and the publish ends on its
/// own with the request's one final.
#[tokio::test]
async fn a_pre_response_route_delivers_when_its_publish_outlasts_its_limit() {
    // The route's 5 s limit, shortened: the test outlasts it without waiting for it.
    assert_eq!(
        api::routes::api::USAGE_RECORDING_LIMIT,
        std::time::Duration::from_secs(5)
    );
    let stack = Stack::start_with(StackOptions {
        models: [IMAGE, RERANKER, EMBEDDING, AUDIO]
            .map(|model| CatalogModelFixture::listed(model, 0, 0))
            .into_iter()
            .chain([CatalogModelFixture::listed(ANTHROPIC, 0, 0).anthropic_backend()])
            .collect(),
        enable_anthropic_messages: true,
        usage_recording_limit: std::time::Duration::from_millis(300),
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(AUDIO.to_string(), provider_as_trait(&stack.provider))
        .await;
    register_anthropic(&stack).await;
    let (key, _) = stack.tenant("slowtopic").await;
    // Longer than that limit, shorter than one topic call's own bound.
    stack.usage.delay_ms.store(1_200, Ordering::SeqCst);
    let routes = [
        ImageGeneration,
        Rerank,
        Embeddings,
        Audio,
        AnthropicMessages,
    ];
    let mut ids = Vec::new();
    for route in routes {
        let response = route.send(&stack, &key).await;
        assert_eq!(
            response.status_code(),
            200,
            "{route:?}: {}",
            response.text()
        );
        let id = response
            .header("inference-id")
            .to_str()
            .unwrap()
            .to_string();
        assert!(
            stack
                .usage
                .sent()
                .iter()
                .all(
                    |record| crate::records::checked(record)["payload"]["request_id"]
                        != id.as_str()
                ),
            "{route:?} did not wait for its record to be published"
        );
        ids.push(id);
    }
    let records = stack.published_exactly(routes.len()).await;
    for (record, id) in records.iter().zip(&ids) {
        assert_eq!(record["payload"]["request_id"], id.as_str());
        assert_eq!(record["payload"]["status"], "ok");
    }
}

/// The limit is for the whole wait, not for each try: a record refused late leaves the second
/// try only the time that is left, and the response does not wait for it beyond that.
#[tokio::test]
async fn a_retry_does_not_extend_the_wait_of_a_pre_response_route() {
    let stack = Stack::start_with(StackOptions {
        models: vec![CatalogModelFixture::listed(RERANKER, 1_000_000, 0)],
        usage_recording_limit: std::time::Duration::from_millis(1_000),
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("lateretry").await;
    stack.usage.spill_down.store(true, Ordering::SeqCst);
    stack.usage.fail_next_usage.store(1, Ordering::SeqCst);
    // Refused at 0.7 s, published by the second try at 1.4 s.
    stack.usage.delay_ms.store(700, Ordering::SeqCst);
    let response = Rerank.send(&stack, &key).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(
        stack.usage.sent().is_empty(),
        "the response waited for the second try"
    );
    stack.published_exactly(1).await;
}
