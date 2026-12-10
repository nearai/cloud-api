//! Error mapping and usage settlement for `/v1/privacy/classify` and `/v1/privacy/redact`,
//! driven through scripted upstream outcomes (`MockProvider::set_privacy_classify_override`).
//! Each case pins the client-visible status and error, or the `input_tokens` of the one usage
//! record published, for one upstream shape.

use crate::common::E2E_PRIVACY_FILTER_MODEL_NAME as FILTER;
use crate::cp::CatalogModelFixture;
use crate::stack::{Stack, StackOptions};
use inference_providers::mock::{MockProvider, PrivacyClassifyOverride};
use inference_providers::PrivacyClassifyError;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const CLASSIFY: &str = "/v1/privacy/classify";
const REDACT: &str = "/v1/privacy/redact";

async fn stack() -> (Stack, String) {
    let stack = Stack::start_with(StackOptions {
        models: vec![CatalogModelFixture::listed(FILTER, 1_000_000, 0)],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("privacy").await;
    (stack, key)
}

async fn post(stack: &Stack, key: &str, path: &str, input: Value) -> axum_test::TestResponse {
    stack
        .post_once(key, path, json!({"model": FILTER, "input": input}))
        .await
}

#[tokio::test]
async fn privacy_classify_preserves_passthrough_versions() {
    let (stack, key) = stack().await;
    for (version, expected) in [
        (None, 200),
        (Some("1"), 200),
        (Some("2"), 200),
        (Some("3"), 200),
        (Some("4"), 400),
    ] {
        let mut request = stack
            .post(&key, CLASSIFY, json!({"model": FILTER, "input": "example"}))
            .add_header("X-Signing-Algo", "ed25519")
            .add_header("X-Client-Pub-Key", "ab".repeat(32))
            .add_header("X-Model-Pub-Key", "cd".repeat(32));
        if let Some(version) = version {
            request = request.add_header("X-Encryption-Version", version);
        }
        let response = stack.admitted_once(request).await;
        assert_eq!(
            response.status_code().as_u16(),
            expected,
            "version {version:?}"
        );
    }
}

fn error_parts(response: &axum_test::TestResponse) -> (u16, String, String) {
    let body: Value = response.json();
    (
        response.status_code().as_u16(),
        body["error"]["type"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
    )
}

fn retry_after(response: &axum_test::TestResponse) -> Option<String> {
    response
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

/// Client-visible `(status, error.type, error.message)` for each upstream HTTP status. A 4xx
/// caused by the client's payload must not look like an outage and invite retries.
fn expected_for_upstream(status: u16, generic: &str, timeout: &str) -> (u16, String, String) {
    let detector = format!("PII detector returned HTTP {status}");
    match status {
        400 | 422 => (status, "invalid_request_error".into(), detector),
        404 => (404, "not_found_error".into(), detector),
        429 => (
            429,
            "rate_limit_error".into(),
            "Rate limit exceeded by upstream provider. Please retry with exponential backoff."
                .into(),
        ),
        503 => (
            429,
            "service_overloaded".into(),
            "All inference backends are overloaded. Please retry with exponential backoff.".into(),
        ),
        504 => (504, "gateway_timeout".into(), timeout.into()),
        _ => (500, "server_error".into(), generic.into()),
    }
}

#[tokio::test]
async fn an_upstream_http_error_maps_to_the_clients_status_and_is_not_billed() {
    let (stack, key) = stack().await;
    for (path, generic, timeout) in [
        (
            CLASSIFY,
            "Privacy classify request failed. Please try again later.",
            "Privacy classify request timed out. Please retry.",
        ),
        (
            REDACT,
            "Privacy redact request failed. Please try again later.",
            "Privacy redact request timed out. Please retry.",
        ),
    ] {
        for status in [400u16, 401, 403, 404, 422, 429, 500, 502, 503, 504] {
            stack
                .provider
                .set_privacy_classify_override(Some(PrivacyClassifyOverride::HttpError {
                    status_code: status,
                    message: "upstream body".to_string(),
                }))
                .await;
            let response = post(&stack, &key, path, json!("hi")).await;
            assert_eq!(
                error_parts(&response),
                expected_for_upstream(status, generic, timeout),
                "{path} upstream {status}"
            );
        }
    }
    // Each admitted request ended with nothing billed: one `not_billed` final each.
    crate::records::assert_not_billed(&stack.published_exactly(20).await);
}

/// An overloaded filter (503) is a 429 with a `Retry-After`: the filter's own value when it
/// sent one, else the default. A 504 is a timeout without a retry hint.
#[tokio::test]
async fn an_overloaded_filter_is_429_with_a_retry_hint_and_a_timeout_is_504_without_one() {
    let (stack, key) = stack().await;
    for path in [CLASSIFY, REDACT] {
        for (upstream, expected) in [(Some(5u64), "5"), (None, "2")] {
            stack
                .provider
                .set_privacy_classify_override(Some(PrivacyClassifyOverride::Overloaded {
                    retry_after_secs: upstream,
                }))
                .await;
            let response = post(&stack, &key, path, json!("hi")).await;
            assert_eq!(response.status_code(), 429, "{path} {upstream:?}");
            assert_eq!(
                error_parts(&response).1,
                "service_overloaded",
                "{path} {upstream:?}"
            );
            assert_eq!(
                retry_after(&response).as_deref(),
                Some(expected),
                "{path} {upstream:?}"
            );
        }
    }
    stack
        .provider
        .set_privacy_classify_override(Some(PrivacyClassifyOverride::HttpError {
            status_code: 504,
            message: "upstream body".to_string(),
        }))
        .await;
    for path in [CLASSIFY, REDACT] {
        let response = post(&stack, &key, path, json!("hi")).await;
        assert_eq!(response.status_code(), 504, "{path}");
        assert_eq!(retry_after(&response), None, "{path}");
    }
    crate::records::assert_not_billed(&stack.published_exactly(6).await);
}

/// A connection failure is a generic 500, and the single registered filter receives each
/// overloaded request exactly once.
#[tokio::test]
async fn an_unreachable_or_overloaded_single_filter_is_called_once() {
    let (stack, key) = stack().await;
    for (overloaded, status) in [(false, 500u16), (true, 429)] {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        stack
            .pool
            .register_provider(
                FILTER.to_string(),
                Arc::new(
                    MockProvider::new_accept_all().with_privacy_classify_handler(move |_body| {
                        counter.fetch_add(1, Ordering::SeqCst);
                        Err(if overloaded {
                            PrivacyClassifyError::Overloaded {
                                retry_after_secs: Some(3),
                            }
                        } else {
                            PrivacyClassifyError::RequestFailed("connection refused".into())
                        })
                    }),
                ),
            )
            .await;
        let response = post(&stack, &key, CLASSIFY, json!("hi")).await;
        assert_eq!(response.status_code(), status, "overloaded={overloaded}");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "overloaded={overloaded}");
    }
}

/// What the one usage message bills for each shape of the filter's usage block. Classify and
/// redact bill the same: same-index entries are splits of one input and are summed, an entry
/// that is not a number is skipped on its own, and an oversized or unreasonable total is
/// capped. An entry for an index the request did not have is billed by classify (it bills
/// what the filter reported) and ignored by redact (it reports usage per input).
#[tokio::test]
async fn the_billed_tokens_follow_the_filters_usage_entries() {
    let (stack, key) = stack().await;
    let entry = |index: u64, tokens: Value| json!({"index": index, "spans": [], "usage": {"input_tokens": tokens}});
    // (case, entries, input, tokens billed by classify, tokens billed by redact)
    let cases: Vec<(&str, Vec<Value>, Value, i64, i64)> = vec![
        (
            "same-index entries are summed",
            vec![entry(0, json!(5)), entry(0, json!(7))],
            json!("hi"),
            12,
            12,
        ),
        (
            "a non-numeric entry is skipped alone",
            vec![entry(0, json!(5)), entry(1, json!("n/a"))],
            json!(["a", "b"]),
            5,
            5,
        ),
        (
            "an entry above i32 is capped",
            vec![entry(0, json!(5)), entry(1, json!(3_000_000_000i64))],
            json!(["a", "b"]),
            1_000_000,
            1_000_000,
        ),
        (
            "an entry above i64 is capped",
            vec![entry(0, json!(5)), entry(1, json!(u64::MAX))],
            json!(["a", "b"]),
            1_000_000,
            1_000_000,
        ),
        (
            "an unreasonable total is capped",
            vec![entry(0, json!(900_000)), entry(1, json!(900_000))],
            json!(["a", "b"]),
            1_000_000,
            1_000_000,
        ),
        (
            "an out of range index is ignored",
            vec![entry(0, json!(4)), entry(5, json!(100))],
            json!("hi"),
            104,
            4,
        ),
    ];
    let mut published = 0;
    for path in [CLASSIFY, REDACT] {
        for (why, data, input, by_classify, by_redact) in &cases {
            let billed = if path == CLASSIFY {
                by_classify
            } else {
                by_redact
            };
            stack
                .provider
                .set_privacy_classify_override(Some(PrivacyClassifyOverride::Body(
                    json!({"model": FILTER, "data": data}),
                )))
                .await;
            let response = post(&stack, &key, path, input.clone()).await;
            assert_eq!(
                response.status_code(),
                200,
                "{path} {why}: {}",
                response.text()
            );
            published += 1;
            let events = stack.published(published).await;
            assert_eq!(
                crate::records::qty(&events[published - 1], "input_tokens"),
                u64::try_from(*billed).ok(),
                "{path}: {why}"
            );
            assert_eq!(
                events[published - 1]["payload"]["request_id"],
                response.header("inference-id").to_str().unwrap()
            );
            if path == REDACT && *why == "same-index entries are summed" {
                assert_eq!(
                    response.json::<Value>()["data"][0]["usage"]["input_tokens"],
                    12
                );
            }
            if path == REDACT && *why == "a non-numeric entry is skipped alone" {
                let body: Value = response.json();
                assert_eq!(body["data"][0]["usage"], json!({"input_tokens": 5}));
                assert_eq!(body["data"][1]["usage"], json!({}));
            }
        }
    }
    stack.published_exactly(published).await;
}
