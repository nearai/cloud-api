//! `POST /v1/internal/usage` with the usage queue installed: a report is priced from the
//! catalog, published as sent and answered with its costs; nothing is written to the
//! database. These tests stay on the database because the pricing resolves the model by id
//! through the local models repository, which the platform catalog does not serve. The
//! token gating and the validation that runs before the model lookup are covered in the
//! mock cloud-platform tier (`crates/api/tests/mock_cp/internal_usage.rs`).

use crate::common::*;
use serde_json::{json, Value};
use services::usage_sink::{install_from_config, MemorySink, UsageSinkConfig};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use uuid::Uuid;

const TOKEN: &str = "test-internal-secret";

/// Installs an in-memory usage queue for the test process.
fn install() -> Arc<MemorySink> {
    let sink = Arc::new(MemorySink::default());
    install_from_config(
        UsageSinkConfig {
            max_attempts: 1,
            queue_url: "queue-location".into(),
            credentials_url: "http://127.0.0.1:9912".into(),
            region: "us-east-1".into(),
        },
        sink.clone(),
        Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
    );
    sink
}

struct Reporter {
    server: axum_test::TestServer,
    sink: Arc<MemorySink>,
}

async fn reporter() -> Reporter {
    reporter_with(|_| {}).await
}

async fn reporter_with(configure: impl FnOnce(&mut config::ApiConfig)) -> Reporter {
    let server = setup_test_server_with_config(|config| {
        config.internal_usage_token = Some(TOKEN.to_string());
        configure(config);
    })
    .await;
    Reporter {
        server,
        sink: install(),
    }
}

/// A report with a fresh billing identity: the route trusts the identity it is given.
fn report(mut usage: Value) -> Value {
    usage["organization_id"] = json!(Uuid::new_v4().to_string());
    usage["workspace_id"] = json!(Uuid::new_v4().to_string());
    usage["api_key_id"] = json!(Uuid::new_v4().to_string());
    if usage.get("id").is_none() {
        usage["id"] = json!(format!("report-{}", Uuid::new_v4()));
    }
    usage
}

fn chat_report(model: &str, extra: Value) -> Value {
    let mut body = report(json!({
        "type": "chat_completion",
        "model": model,
        "input_tokens": 100,
        "output_tokens": 50,
    }));
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

impl Reporter {
    async fn send(&self, body: &Value) -> axum_test::TestResponse {
        self.server
            .post("/v1/internal/usage")
            .add_header("Authorization", format!("Bearer {TOKEN}"))
            .json(body)
            .await
    }

    /// The messages published, once at least `count` have arrived.
    fn published(&self, count: usize) -> Vec<Value> {
        let sent = self.sink.sent();
        assert_eq!(sent.len(), count, "messages published");
        sent.iter()
            .map(|body| serde_json::from_str(body).unwrap())
            .collect()
    }
}

#[tokio::test]
async fn a_report_is_priced_from_the_catalog_and_published_exactly_as_sent() {
    let reporter = reporter().await;
    let model = setup_qwen_model(&reporter.server).await;
    let mut body = chat_report(
        &model,
        json!({"cache_read_tokens": 20, "served_provider_tier": "near",
            "served_provider_type": "vllm", "discount_to_user": 0.1}),
    );
    // The reporter's own ceiling allows it; the message carries it as sent.
    body["admission_id"] = Value::Null;
    let response = reporter.send(&body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // No cache price in the catalog: cached tokens cost the input rate. 10% off.
    let answer: Value = response.json();
    assert_eq!(answer["type"], "chat_completion");
    assert_eq!(answer["model"], model);
    assert_eq!(answer["total_tokens"], 150);
    assert_eq!(answer["cache_read_tokens"], 20);
    assert_eq!(answer["input_cost"], 90_000_000i64);
    assert_eq!(answer["output_cost"], 90_000_000i64);
    assert_eq!(answer["total_cost"], 180_000_000i64);
    assert!(answer["created_at"].is_string());

    let messages = reporter.published(1);
    assert_eq!(messages[0]["v"], 1);
    assert_eq!(messages[0]["type"], "usage");
    assert_eq!(messages[0]["producer"], "cloud-api");
    for (key, value) in body.as_object().unwrap() {
        if !value.is_null() {
            assert_eq!(&messages[0]["usage"][key], value, "{key}");
        }
    }
}

#[tokio::test]
async fn cached_prompt_tokens_are_billed_at_the_catalogs_cache_price() {
    let reporter = reporter().await;
    let model = setup_qwen_model_with_cache_pricing(&reporter.server).await;
    let response = reporter
        .send(&chat_report(&model, json!({"cache_read_tokens": 40})))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let answer: Value = response.json();
    // 60 uncached * 1_000_000 + 40 cached * 500_000.
    assert_eq!(answer["input_cost"], 80_000_000i64);
    assert_eq!(answer["output_cost"], 100_000_000i64);
    assert_eq!(answer["total_cost"], 180_000_000i64);
}

#[tokio::test]
async fn an_image_report_is_priced_per_image() {
    let reporter = reporter().await;
    let model = setup_qwen_image_model(&reporter.server).await;
    let response = reporter
        .send(&report(
            json!({"type": "image_generation", "model": model, "image_count": 3}),
        ))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let answer: Value = response.json();
    assert_eq!(answer["type"], "image_generation");
    assert_eq!(answer["image_count"], 3);
    // Three images at 40_000_000 nano-dollars.
    assert_eq!(answer["total_cost"], 120_000_000i64);
    assert!(answer.get("input_tokens").is_none());
    assert!(answer.get("output_tokens").is_none());
}

#[tokio::test]
async fn input_billed_kinds_cost_the_input_rate_only_and_audio_is_billed_per_second() {
    let reporter = reporter().await;
    let model = setup_qwen_model(&reporter.server).await;
    for kind in ["embedding", "rerank", "score", "privacy_classify"] {
        let response = reporter
            .send(&report(
                json!({"type": kind, "model": model, "input_tokens": 100}),
            ))
            .await;
        assert_eq!(response.status_code(), 200, "{kind}: {}", response.text());
        let answer: Value = response.json();
        assert_eq!(answer["input_tokens"], 100, "{kind}");
        assert_eq!(answer["output_tokens"], 0, "{kind}");
        assert_eq!(answer["input_cost"], 100_000_000i64, "{kind}");
        assert_eq!(answer["output_cost"], 0, "{kind}");
        assert_eq!(answer["total_cost"], 100_000_000i64, "{kind}");
    }

    let response = reporter
        .send(&report(
            json!({"type": "audio_transcription", "model": model,
            "duration_seconds": 12}),
        ))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let answer: Value = response.json();
    assert_eq!(answer["input_tokens"], 12);
    assert_eq!(answer["total_cost"], 12_000_000i64);
    assert_eq!(
        reporter.published(5)[4]["usage"]["type"],
        "audio_transcription"
    );
}

#[tokio::test]
async fn a_discount_is_taken_off_every_priced_component_and_zero_means_list_price() {
    let reporter = reporter().await;
    let model = setup_qwen_model(&reporter.server).await;
    let response = reporter
        .send(&chat_report(&model, json!({"discount_to_user": 0.2})))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let answer: Value = response.json();
    // List 100 * 1_000_000 and 50 * 2_000_000, 20% off.
    assert_eq!(answer["input_cost"], 80_000_000i64);
    assert_eq!(answer["output_cost"], 80_000_000i64);
    assert_eq!(answer["total_cost"], 160_000_000i64);

    let response = reporter
        .send(&chat_report(&model, json!({"discount_to_user": 0})))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.json::<Value>()["total_cost"], 200_000_000i64);
}

#[tokio::test]
async fn a_discount_at_the_operators_ceiling_is_accepted() {
    let reporter = reporter_with(|config| config.internal_usage_max_discount = 0.1).await;
    let model = setup_qwen_model(&reporter.server).await;
    let at = reporter
        .send(&chat_report(&model, json!({"discount_to_user": 0.1})))
        .await;
    assert_eq!(at.status_code(), 200, "{}", at.text());
    assert_eq!(at.json::<Value>()["total_cost"], 180_000_000i64);
    let above = reporter
        .send(&chat_report(&model, json!({"discount_to_user": 0.2})))
        .await;
    assert_eq!(above.status_code(), 400, "{}", above.text());
    reporter.published(1);
}

#[tokio::test]
async fn a_report_for_an_unknown_model_is_404_and_publishes_nothing() {
    let reporter = reporter().await;
    let response = reporter
        .send(&chat_report("nonexistent/model", json!({})))
        .await;
    assert_eq!(response.status_code(), 404, "{}", response.text());
    reporter.published(0);
}

#[tokio::test]
async fn a_report_that_cannot_be_published_gets_a_server_error() {
    let reporter = reporter().await;
    let model = setup_qwen_model(&reporter.server).await;
    reporter.sink.fail_next.store(100, Ordering::SeqCst);
    let response = reporter.send(&chat_report(&model, json!({}))).await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "internal_server_error"
    );
    reporter.published(0);
}

#[tokio::test]
async fn a_report_naming_an_admission_is_published_without_it() {
    let reporter = reporter().await;
    let model = setup_qwen_model(&reporter.server).await;
    let body = chat_report(&model, json!({"admission_id": Uuid::new_v4().to_string()}));
    let response = reporter.send(&body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let messages = reporter.published(1);
    let usage = messages[0]["usage"].as_object().unwrap();
    assert!(!usage.contains_key("admission_id"));
    assert_eq!(usage["id"], body["id"]);
}

#[tokio::test]
async fn a_model_the_catalog_does_not_list_is_still_priced() {
    let reporter = reporter().await;
    let mut batch = api::models::BatchUpdateModelApiRequest::new();
    let model = format!("unlisted-billing-{}", Uuid::new_v4());
    batch.insert(
        model.clone(),
        serde_json::from_value(json!({
            "inputCostPerToken": { "amount": 100, "currency": "USD" },
            "outputCostPerToken": { "amount": 500, "currency": "USD" },
            "modelDisplayName": "Unlisted Test Model",
            "modelDescription": "A model used by the internal usage e2e tests",
            "contextLength": 131072,
            "maxOutputLength": 32768,
            "verifiable": false,
            "attestationSupported": false,
            "isActive": true,
            "isListed": false
        }))
        .unwrap(),
    );
    seed_models(&reporter.server, batch, get_session_id()).await;

    let response = reporter
        .send(&report(json!({"type": "chat_completion", "model": model,
            "input_tokens": 1000, "output_tokens": 200})))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let answer: Value = response.json();
    assert_eq!(answer["input_cost"], 100_000i64);
    assert_eq!(answer["output_cost"], 100_000i64);
    assert_eq!(answer["total_cost"], 200_000i64);
}
