//! `POST /v1/internal/usage`: usage reported by a trusted gateway with the shared service
//! token. Each accepted report is published as one usage record built from the report alone
//! (no platform or database read); the sender retries on 5xx and drops on 4xx.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::CatalogModelFixture;
use crate::stack::{Stack, StackOptions};
use serde_json::{json, Value};
use uuid::Uuid;

const TOKEN: &str = "internal-usage-service-token";

async fn stack() -> Stack {
    Stack::start_with(StackOptions {
        internal_usage_token: Some(TOKEN.to_string()),
        ..StackOptions::default()
    })
    .await
}

fn send(stack: &Stack, body: &Value) -> axum_test::TestRequest {
    stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {TOKEN}"))
        .json(body)
}

/// A chat report of the given identity, with `extra` keys merged in.
fn chat_report(org: Uuid, id: &str, extra: Value) -> Value {
    let mut body = json!({
        "type": "chat_completion",
        "model": MODEL,
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_tokens": 10,
        "id": id,
        "organization_id": org.to_string(),
        "workspace_id": Uuid::new_v4().to_string(),
        "api_key_id": Uuid::new_v4().to_string(),
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// The id a report is booked under: `UUIDv5(external-usage namespace, usage id)`.
fn request_id_of(id: &str) -> String {
    Uuid::new_v5(
        &Uuid::from_u128(0x1966acaf_9f95_5dab_b8f0_03a51c091314),
        id.as_bytes(),
    )
    .to_string()
}

/// An accepted report with a discount is exactly one unadmitted `CloudApi` record carrying the
/// discount in basis points, and the same report sent again has the same identity.
#[tokio::test]
async fn an_accepted_report_is_one_unadmitted_record_with_its_discount() {
    let stack = stack().await;
    let org = Uuid::new_v4();
    let body = chat_report(org, "report-a", json!({"discount_to_user": 0.2}));
    let response = send(&stack, &body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["request_id"],
        request_id_of("report-a")
    );
    let records = stack.published_exactly(1).await;
    let record = &records[0];
    let header = &record["header"];
    let payload = &record["payload"];
    assert_eq!(header["producer"]["service"], "cloud_api");
    assert_eq!(header["org_id"], org.to_string());
    assert_eq!(payload["request_id"], request_id_of("report-a"));
    assert_eq!(payload["attempt"], 0);
    assert_eq!(payload["dp"], "dp1");
    assert_eq!(payload["api_key_id"], body["api_key_id"]);
    assert_eq!(payload["workspace_id"], body["workspace_id"]);
    assert_eq!(payload["product"], "chat");
    assert_eq!(payload["model_id"], MODEL);
    assert_eq!(payload["provider_discount_bp"], 2000);
    assert_eq!(payload["status"], "ok");
    assert_eq!(payload["outcome"], "completed");
    assert_eq!(payload["billing_basis"], "actual");
    assert_eq!(payload["parts"], 1);
    assert_eq!(payload["catalog_version"], 0);
    assert_eq!(payload["gross_nano"], 0);
    assert_eq!(crate::records::qty(record, "input_tokens"), Some(90));
    assert_eq!(crate::records::qty(record, "output_tokens"), Some(50));
    assert_eq!(crate::records::qty(record, "cached_input_tokens"), Some(10));
    let admission = &payload["admission"];
    assert_eq!(admission["path"], "unadmitted");
    assert_eq!(admission["tier"], "headroom");
    assert_eq!(admission["final"], true);
    assert_eq!(admission["billed_attempts"], json!([0]));
    assert_eq!(admission["est_micro"], 0);
    assert_eq!(admission["scopes"], json!([]));
    // The platform was never asked for anything about the report.
    assert!(stack
        .cp
        .calls("POST", "/v1/internal/usage")
        .await
        .is_empty());
    assert!(stack.cp.admit_requests_since(0).await.is_empty());
}

/// With no discount (or a zero one) the record carries none; a retried report has the same
/// `(org_id, request_id, attempt)`, which the ledger books once.
#[tokio::test]
async fn a_report_without_a_discount_carries_none_and_a_retry_keeps_its_identity() {
    let stack = stack().await;
    let org = Uuid::new_v4();
    let body = chat_report(org, "report-b", json!({"discount_to_user": 0.0}));
    for _ in 0..2 {
        let response = send(&stack, &body).await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
    }
    let records = stack.published_exactly(2).await;
    for record in &records {
        assert_eq!(record["payload"]["provider_discount_bp"], Value::Null);
        assert_eq!(record["payload"]["request_id"], request_id_of("report-b"));
        assert_eq!(record["payload"]["attempt"], 0);
        assert_eq!(record["header"]["org_id"], org.to_string());
    }
}

/// A malformed report is a 4xx the sender drops, and nothing is published for it.
/// A report naming a model the catalog does not have is a 404 and publishes nothing.
#[tokio::test]
async fn a_report_for_an_unknown_model_is_a_404_and_publishes_nothing() {
    let stack = stack().await;
    let mut body = chat_report(Uuid::new_v4(), "report-unknown", json!({}));
    body["model"] = json!("nobody/unknown-model");
    let response = send(&stack, &body).await;
    assert_eq!(response.status_code(), 404, "{}", response.text());
    assert_eq!(response.json::<Value>()["error"]["type"], "model_not_found");
    assert!(stack.usage.sent().is_empty());
}

/// A report that names a model by an alias is published under the canonical model name.
#[tokio::test]
async fn a_report_naming_an_alias_is_published_under_the_canonical_name() {
    let stack = Stack::start_with(StackOptions {
        internal_usage_token: Some(TOKEN.to_string()),
        models: vec![
            CatalogModelFixture::listed("alias-org/canonical-model", 1_000, 1_000)
                .alias("canonical-alias"),
        ],
        ..StackOptions::default()
    })
    .await;
    let mut body = chat_report(Uuid::new_v4(), "report-alias", json!({}));
    body["model"] = json!("canonical-alias");
    let response = send(&stack, &body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let records = stack.published_exactly(1).await;
    assert_eq!(
        records[0]["payload"]["model_id"],
        "alias-org/canonical-model"
    );
}

#[tokio::test]
async fn a_malformed_report_is_a_400_and_publishes_nothing() {
    let stack = stack().await;
    let org = Uuid::new_v4();
    let bad = [
        ("not json", None),
        ("unknown type", Some(json!({"type": "teleport"}))),
        (
            "organization not a uuid",
            Some(json!({"organization_id": "org"})),
        ),
        ("empty id", Some(json!({"id": " "}))),
        (
            "no tokens",
            Some(json!({"input_tokens": 0, "output_tokens": 0})),
        ),
        ("negative discount", Some(json!({"discount_to_user": -0.1}))),
        (
            "whole-price discount",
            Some(json!({"discount_to_user": 1.0})),
        ),
        ("above one", Some(json!({"discount_to_user": 1.5}))),
        (
            "not a basis point",
            Some(json!({"discount_to_user": 0.00005})),
        ),
        ("empty model", Some(json!({"model": ""}))),
    ];
    for (why, extra) in bad {
        let request = match extra {
            None => stack
                .server
                .post("/v1/internal/usage")
                .add_header("Authorization", format!("Bearer {TOKEN}"))
                .add_header("Content-Type", "application/json")
                .text("{not valid json"),
            Some(extra) => send(&stack, &chat_report(org, "report-c", extra)),
        };
        let response = request.await;
        assert_eq!(response.status_code(), 400, "{why}: {}", response.text());
    }
    assert_eq!(stack.usage_offers(), 0, "nothing was offered to a topic");
}

/// The discount rules are the usage service's: zero is no discount, a multiple of 0.0001 up to
/// the configured ceiling (`INTERNAL_USAGE_MAX_DISCOUNT`, default 0.5) is that many basis
/// points, and anything else is a 400 with nothing published.
#[tokio::test]
async fn a_discount_is_accepted_or_refused_by_the_usage_services_rules() {
    let stack = stack().await;
    let org = Uuid::new_v4();
    let cases: [(f64, Option<u16>); 7] = [
        (0.0, None),
        (0.25, Some(2500)),
        (0.5, Some(5000)),
        (0.5001, None),
        (0.9, None),
        (1.0, None),
        (0.00005, None),
    ];
    let mut published = 0;
    for (n, (fraction, bp)) in cases.into_iter().enumerate() {
        let id = format!("discount-{n}");
        let body = chat_report(org, &id, json!({"discount_to_user": fraction}));
        let response = send(&stack, &body).await;
        match (fraction, bp) {
            (0.0, _) | (_, Some(_)) => {
                assert_eq!(
                    response.status_code(),
                    200,
                    "{fraction}: {}",
                    response.text()
                );
                published += 1;
                let records = stack.published_exactly(published).await;
                let payload = &records[published - 1]["payload"];
                assert_eq!(payload["request_id"], request_id_of(&id));
                match bp {
                    Some(bp) => assert_eq!(payload["provider_discount_bp"], bp),
                    None => assert_eq!(payload["provider_discount_bp"], Value::Null),
                }
            }
            _ => {
                assert_eq!(
                    response.status_code(),
                    400,
                    "{fraction}: {}",
                    response.text()
                );
                assert_eq!(
                    stack.usage_offers(),
                    published,
                    "{fraction} published nothing"
                );
            }
        }
    }
}

/// A report that cannot be published is a 5xx, so the sender retries it; once the topic works
/// again the same report is published under the same identity.
#[tokio::test]
async fn a_report_that_cannot_be_published_is_a_503_and_can_be_sent_again() {
    use std::sync::atomic::Ordering;
    let stack = stack().await;
    let body = chat_report(Uuid::new_v4(), "report-d", json!({}));
    stack.usage.down.store(true, Ordering::SeqCst);
    stack.usage.spill_down.store(true, Ordering::SeqCst);
    let response = send(&stack, &body).await;
    assert_eq!(response.status_code(), 503, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "usage_unavailable"
    );
    assert!(stack.usage.sent().is_empty());
    stack.usage.down.store(false, Ordering::SeqCst);
    stack.usage.spill_down.store(false, Ordering::SeqCst);
    let response = send(&stack, &body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let records = stack.published_exactly(1).await;
    assert_eq!(
        records[0]["payload"]["request_id"],
        request_id_of("report-d")
    );
}

#[tokio::test]
async fn the_route_answers_only_to_the_service_token() {
    let stack = stack().await;
    let body = chat_report(Uuid::new_v4(), "report-e", json!({}));
    for (authorization, why) in [
        (None, "no header"),
        (Some("Bearer wrong-secret"), "wrong token"),
    ] {
        let mut request = stack.server.post("/v1/internal/usage").json(&body);
        if let Some(value) = authorization {
            request = request.add_header("Authorization", value);
        }
        assert_eq!(request.await.status_code(), 401, "{why}");
    }
    // An API key is not a service token.
    let (key, _) = stack.tenant("not-a-service").await;
    let response = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {key}"))
        .json(&body)
        .await;
    assert_eq!(response.status_code(), 401);
    assert_eq!(stack.usage_offers(), 0);
}

/// The token is checked before the body is read: a body past the limit is 401 for a stranger,
/// who costs no buffering, and 413 only for the holder of the token.
#[tokio::test]
async fn a_body_past_the_limit_is_read_only_for_the_token_holder() {
    let stack = stack().await;
    let big = chat_report(
        Uuid::new_v4(),
        "report-f",
        json!({"padding": "x".repeat(3 * 1024 * 1024)}),
    );
    let stranger = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer wrong-secret")
        .json(&big)
        .await;
    assert_eq!(stranger.status_code(), 401);
    let holder = send(&stack, &big).await;
    assert_eq!(holder.status_code(), 413);
    assert_eq!(stack.usage_offers(), 0);
}

#[tokio::test]
async fn without_a_configured_token_the_route_is_disabled_before_anything_is_read() {
    let stack = Stack::start().await;
    let body = chat_report(Uuid::new_v4(), "report-g", json!({}));
    let with_token = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer any-token")
        .json(&body)
        .await;
    assert_eq!(with_token.status_code(), 503);
    assert_eq!(
        with_token.json::<Value>()["error"]["type"],
        "endpoint_disabled"
    );
    let no_header = stack.server.post("/v1/internal/usage").json(&body).await;
    assert_eq!(no_header.status_code(), 503);
    let bad_body = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", "Bearer anything")
        .add_header("Content-Type", "application/json")
        .text("{not valid json")
        .await;
    assert_eq!(bad_body.status_code(), 503, "{}", bad_body.text());
}
