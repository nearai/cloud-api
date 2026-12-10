//! The admission client end to end: one `POST /v1/admission/admit` per metered request, before
//! dispatch. Every contract denial is one call, never retried, mapped to the response cloud-api
//! gave for the same case, and nothing reaches the provider; a fault is retried on the next
//! attempt with the same request, within the budget the runtime configuration sets; the
//! breaker opens on faults only.

use std::time::{Duration, Instant};

use crate::admit::AdmitAnswer;
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, runtime_config, CatalogModelFixture, GrantFixture, MockCp, ADMISSION_CALL};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use cp_client::admit::{AdmitAllowed, Decision, ErrorCode, Product};
use inference_providers::mock::MockProvider;
use inference_providers::{CompletionError, ProviderSource, ProviderTier};
use serde_json::{json, Value};
use std::sync::Arc;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32})
}

fn error_type(response: &axum_test::TestResponse) -> String {
    response.json::<Value>()["error"]["type"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

/// The request id the service minted for `response`.
fn request_id(response: &axum_test::TestResponse) -> String {
    response
        .header("x-request-id")
        .to_str()
        .unwrap()
        .to_string()
}

/// Every denial of the contract (its events fixture): one admit call and nothing else, never
/// retried, the status and error type the local checks gave for the same case, the platform's
/// retry hint where today's response had one, and no provider call or usage. The exact texts
/// are pinned per code in `authorize_tests.rs`.
#[tokio::test]
async fn each_denial_is_one_admit_call_mapped_to_todays_refusal_and_never_dispatched() {
    let stack = Stack::start().await;
    let expected = |code: ErrorCode| -> (u16, &'static str) {
        match code.http_status() {
            401 => (401, "invalid_api_key"),
            402 => (
                402,
                match code {
                    ErrorCode::LimitZero => "no_limit_configured",
                    ErrorCode::ApiKeyLimitExceeded => "api_key_limit_exceeded",
                    ErrorCode::InsufficientBudget => "insufficient_credits",
                    _ => "no_credits",
                },
            ),
            403 | 404 | 400 => (400, "invalid_request_error"),
            409 => (500, "internal_server_error"),
            429 => (429, "rate_limit_exceeded"),
            _ => (503, "service_unavailable"),
        }
    };
    for (index, code) in ErrorCode::ALL.into_iter().enumerate() {
        if code.is_fault() {
            continue;
        }
        let api_key = key(&format!("denied{index}"));
        stack.cp.admit_for(&api_key, AdmitAnswer::Deny(code)).await;
        let mark = stack.cp.mark().await;
        let response = stack.chat(&api_key, hello()).await;
        stack.cp.assert_calls_since(mark, &[ADMISSION_CALL]).await;
        let (status, kind) = expected(code);
        assert_eq!(
            response.status_code(),
            status,
            "{code:?}: {}",
            response.text()
        );
        assert_eq!(error_type(&response), kind, "{code:?}");
        let hinted = matches!(code.http_status(), 429 | 503);
        let retry = crate::admit::denied(code, cp_client::admit::Id(uuid::Uuid::nil()))
            .retry_after_ms
            .filter(|_| hinted)
            .map(|ms| ms.div_ceil(1000).max(1).to_string());
        assert_eq!(
            response
                .maybe_header("retry-after")
                .map(|v| v.to_str().unwrap().to_string()),
            retry,
            "{code:?}"
        );
        if code == ErrorCode::ApiKeyLimitExceeded {
            // Today's refusal for a key at its limit: type and text (no code field).
            assert_eq!(
                response.json::<Value>()["error"],
                serde_json::json!({
                    "message": "API key spend limit exceeded.",
                    "type": "api_key_limit_exceeded",
                    "param": null,
                    "code": null
                })
            );
        }
        if code == ErrorCode::ContextLengthExceeded {
            let body = response.json::<Value>();
            assert_eq!(body["error"]["code"], "context_length_exceeded");
            assert!(body["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("This request needs more context than this model allows"));
        }
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(stack.usage.sent().is_empty());
}

/// A fault (a 5xx without a code, the coded `admission_unavailable`, an answer slower than the
/// attempt's deadline) is retried with the same request id and attempt, and the allow of the
/// next attempt is used.
#[tokio::test]
async fn a_fault_is_retried_with_the_same_request_and_the_next_allow_is_used() {
    let stack = Stack::start().await;
    let faults = [
        AdmitAnswer::ServerError(500),
        AdmitAnswer::Deny(ErrorCode::AdmissionUnavailable),
        AdmitAnswer::Timeout(Duration::from_secs(2)),
    ];
    for (index, fault) in faults.into_iter().enumerate() {
        let api_key = key(&format!("fault{index}"));
        let grant = GrantFixture::tenant();
        stack
            .cp
            .admit_sequence_for(
                &api_key,
                vec![fault, AdmitAnswer::Allow(Box::new(grant.admitted()))],
            )
            .await;
        let mark = stack.cp.mark().await;
        let response = stack.chat(&api_key, hello()).await;
        assert_eq!(response.status_code(), 200, "{index}: {}", response.text());
        let admits = stack.cp.admit_requests_since(mark).await;
        assert_eq!(admits.len(), 2, "{index}");
        assert_eq!(admits[0], admits[1], "{index}: one request, sent twice");
        assert_eq!(admits[0].attempt, 0);
        assert_eq!(admits[0].request_id.0.to_string(), request_id(&response));
    }
}

/// When every attempt faults the caller gets 503 within the budget, after the configured
/// number of attempts (bootstrap: 3 attempts, 300 ms together).
#[tokio::test]
async fn when_every_attempt_faults_the_caller_gets_503_within_the_budget() {
    let stack = Stack::start().await;
    let api_key = key("alwaysdown");
    stack
        .cp
        .admit_for(&api_key, AdmitAnswer::ServerError(503))
        .await;
    let mark = stack.cp.mark().await;
    let started = Instant::now();
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 503);
    assert_eq!(error_type(&response), "service_unavailable");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "{:?}",
        started.elapsed()
    );
    // Three attempts on the caller's path, then at most one repeat call (a single attempt
    // outside the breaker) for the lost answer.
    stack.settled().await;
    let calls = stack.cp.admit_requests_since(mark).await.len();
    assert_eq!(calls, 3 + 1, "three attempts and one repeat");
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// The lost-answer metric: its `result` tags so far.
fn lost_answer_results(stack: &Stack) -> Vec<String> {
    stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == "cloud_api.admit.lost_answer")
        .flat_map(|m| m.tags)
        .collect()
}

/// An admit call every attempt of which timed out may still have made the platform take a
/// reservation. The request is refused (503) as before, and the repeat call (same request id,
/// answered with the grant) ends the request with a `not_billed` final, which frees the hold.
#[tokio::test]
async fn an_admit_whose_answer_is_lost_is_repeated_once_and_its_hold_released() {
    let stack = Stack::start().await;
    let api_key = key("lostanswer");
    let grant = GrantFixture::tenant();
    let slow = || AdmitAnswer::Timeout(Duration::from_secs(2));
    stack
        .cp
        .admit_sequence_for(
            &api_key,
            vec![
                slow(),
                slow(),
                slow(),
                AdmitAnswer::Allow(Box::new(grant.admitted())),
            ],
        )
        .await;
    let mark = stack.cp.mark().await;
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 503);
    let id = request_id(&response);

    let records = stack.published_exactly(1).await;
    crate::records::assert_not_billed(&records);
    assert_eq!(records[0]["payload"]["request_id"], id.as_str());
    let admits = stack.cp.admit_requests_since(mark).await;
    assert_eq!(admits.len(), 4, "three attempts and one repeat");
    assert!(admits.iter().all(|admit| admit == &admits[0]));
    assert_eq!(admits[0].request_id.0.to_string(), id);
    assert_eq!(lost_answer_results(&stack), ["result:released"]);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// The repeat call has its own deadline: a duplicate answer that arrives after the attempt
/// timeout (and the whole admission budget) is still used to end the request, while the caller
/// has been refused within the budget.
#[tokio::test]
async fn a_slow_answer_to_the_repeat_call_still_releases_the_hold() {
    let stack = Stack::start().await;
    let api_key = key("slowrepeat");
    let grant = GrantFixture::tenant();
    let slow = || AdmitAnswer::Timeout(Duration::from_secs(2));
    stack
        .cp
        .admit_sequence_for(
            &api_key,
            vec![
                slow(),
                slow(),
                slow(),
                AdmitAnswer::AllowAfter(Duration::from_millis(500), Box::new(grant.admitted())),
            ],
        )
        .await;
    let mark = stack.cp.mark().await;
    let started = Instant::now();
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 503);
    assert!(
        started.elapsed() < Duration::from_millis(450),
        "{:?}",
        started.elapsed()
    );
    let id = request_id(&response);

    let records = stack.published_exactly(1).await;
    crate::records::assert_not_billed(&records);
    assert_eq!(records[0]["payload"]["request_id"], id.as_str());
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 4);
    assert_eq!(lost_answer_results(&stack), ["result:released"]);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// How many times the usage sink counted a record it could not build.
fn record_invalid_count(stack: &Stack) -> usize {
    stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == "cloud_api.usage_sink.record_invalid")
        .count()
}

/// The repeat's own answer can be a 200 with an empty route: the grant has no candidate to
/// build a final from, so nothing is published or raised, and the loss is counted as
/// `unreleasable` (the platform's age-based release is the backstop).
#[tokio::test]
async fn a_repeat_answered_with_an_empty_route_is_counted_unreleasable_and_publishes_nothing() {
    let stack = Stack::start().await;
    let api_key = key("lostunusable");
    let grant = GrantFixture::tenant();
    let slow = || AdmitAnswer::Timeout(Duration::from_secs(2));
    let mut unusable = grant.admitted();
    unusable.route.clear();
    stack
        .cp
        .admit_sequence_for(
            &api_key,
            vec![
                slow(),
                slow(),
                slow(),
                AdmitAnswer::Allow(Box::new(unusable)),
            ],
        )
        .await;
    let mark = stack.cp.mark().await;
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 503);
    stack.published_exactly(0).await;
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 4);
    assert_eq!(lost_answer_results(&stack), ["result:unreleasable"]);
    assert_eq!(record_invalid_count(&stack), 0);
}

/// The first call's 200 can carry an empty route too: same outcome as for the repeat.
#[tokio::test]
async fn a_first_answer_with_an_empty_route_is_counted_unreleasable_and_publishes_nothing() {
    let stack = Stack::start().await;
    let api_key = key("emptyroute");
    let mut unusable = GrantFixture::tenant().admitted();
    unusable.route.clear();
    stack
        .cp
        .admit_for(&api_key, AdmitAnswer::Allow(Box::new(unusable)))
        .await;
    let mark = stack.cp.mark().await;
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 503);
    stack.published_exactly(0).await;
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 1);
    assert_eq!(lost_answer_results(&stack), ["result:unreleasable"]);
    assert_eq!(record_invalid_count(&stack), 0);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// A caller that leaves during the admit call does not cancel it: the answer that arrives is
/// released with a `not_billed` final.
#[tokio::test]
async fn a_caller_that_leaves_during_the_admit_call_has_its_hold_released() {
    let stack = Stack::start().await;
    let api_key = key("leftduringadmit");
    let grant = GrantFixture::tenant();
    stack
        .cp
        .admit_for(
            &api_key,
            AdmitAnswer::AllowAfter(Duration::from_millis(80), Box::new(grant.admitted())),
        )
        .await;
    let mark = stack.cp.mark().await;
    let left = tokio::time::timeout(Duration::from_millis(20), stack.chat(&api_key, hello())).await;
    assert!(left.is_err(), "the caller left before the answer");

    let records = stack.published_exactly(1).await;
    crate::records::assert_not_billed(&records);
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 1);
    assert_eq!(lost_answer_results(&stack), ["result:caller_left"]);
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// When the platform holds nothing for the repeat (it denies), the request is still refused
/// as before, nothing is published and no error is raised.
#[tokio::test]
async fn a_lost_admit_answer_with_no_hold_ends_quietly() {
    let stack = Stack::start().await;
    let api_key = key("nohold");
    stack
        .cp
        .admit_sequence_for(
            &api_key,
            vec![
                AdmitAnswer::ServerError(500),
                AdmitAnswer::ServerError(500),
                AdmitAnswer::ServerError(500),
                AdmitAnswer::Deny(ErrorCode::Debt),
            ],
        )
        .await;
    assert_eq!(stack.chat(&api_key, hello()).await.status_code(), 503);
    stack.settled().await;
    assert_eq!(lost_answer_results(&stack), ["result:no_hold"]);
    assert_eq!(stack.usage_offers(), 0);
}

/// Denials never open the breaker; faults do, and an open breaker refuses without a call.
#[tokio::test]
async fn the_breaker_counts_faults_only() {
    let stack = Stack::start().await;
    let limited = key("limited");
    stack
        .cp
        .admit_for(&limited, AdmitAnswer::Deny(ErrorCode::RateLimited))
        .await;
    // More denials than the breaker's threshold (5 consecutive failures).
    for _ in 0..8 {
        assert_eq!(stack.chat(&limited, hello()).await.status_code(), 429);
    }
    let (admitted, _) = stack.tenant("admitted").await;
    assert_eq!(stack.chat(&admitted, hello()).await.status_code(), 200);

    let down = key("down");
    stack
        .cp
        .admit_for(&down, AdmitAnswer::ServerError(500))
        .await;
    // Three faulted attempts each: the second request opens the breaker.
    for _ in 0..2 {
        assert_eq!(stack.chat(&down, hello()).await.status_code(), 503);
    }
    let mark = stack.cp.mark().await;
    let response = stack.chat(&admitted, hello()).await;
    assert_eq!(response.status_code(), 503, "the breaker is open");
    assert!(stack.cp.admit_requests_since(mark).await.is_empty());
}

#[tokio::test]
async fn a_degraded_allow_is_served() {
    let stack = Stack::start().await;
    let api_key = key("degraded");
    let grant = GrantFixture::tenant();
    let body = AdmitAllowed {
        decision: Decision::DegradedAllow,
        ..grant.admitted()
    };
    stack
        .cp
        .admit_for(&api_key, AdmitAnswer::Allow(Box::new(body)))
        .await;
    let response = stack.chat(&api_key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let record = &stack.published(1).await[0];
    assert_eq!(
        record["header"]["org_id"],
        grant.organization_id.to_string()
    );
    assert_eq!(record["payload"]["admission"]["path"], "admitted");
    // The telemetry record says the admission was degraded.
    let telemetry = stack.telemetry(1).await;
    assert_eq!(telemetry[0]["payload"]["admit_status"], "degraded");
    let degraded: Vec<_> = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == "cloud_api.admit.degraded_allow")
        .collect();
    assert_eq!(degraded.len(), 1, "a degraded allow is counted");
    assert!(degraded[0].tags.is_empty(), "with no ids or labels");
}

/// A request whose body names no single model cannot be admitted, so it is refused with the
/// route's 400 before admission: no platform call, no handler, no provider call. The key is
/// not checked, so a bad key with such a body gets the 400 too.
#[tokio::test]
async fn a_body_without_a_model_is_refused_before_admission() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("nomodel").await;
    let unknown = key("unknownnomodel");
    stack.cp.reject_key(&unknown).await;
    for caller in [&api_key, &unknown] {
        for body in [
            json!({"messages": [{"role": "user", "content": "Hello"}]}),
            json!({"model": 7}),
        ] {
            let mark = stack.cp.mark().await;
            let response = stack.chat(caller, body).await;
            assert_eq!(response.status_code(), 400, "{}", response.text());
            assert_eq!(error_type(&response), "invalid_request_error");
            stack.cp.assert_calls_since(mark, &[]).await;
        }
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(stack
        .metrics
        .get_metrics()
        .iter()
        .any(|m| m.name == "cloud_api.admit.unadmitted"
            && m.tags.iter().any(|t| t == "reason:malformed_body")));
}

/// The upload handlers keep the last `model` field of a form. A form with two is refused
/// before admission, so the model admission prices and checks is always the model served.
#[tokio::test]
async fn a_form_with_two_model_fields_is_refused_before_admission() {
    let stack = crate::usage_routes::stack().await;
    let (api_key, _) = stack.tenant("twomodels").await;
    let form = |first: &str, second: &str| {
        axum_test::multipart::MultipartForm::new()
            .add_text("model", first)
            .add_part(
                "file",
                axum_test::multipart::Part::bytes(vec![0u8; 1024])
                    .file_name("test.mp3")
                    .mime_type("audio/mpeg"),
            )
            .add_part(
                "image",
                axum_test::multipart::Part::bytes(vec![0u8; 1024])
                    .file_name("a.png")
                    .mime_type("image/png"),
            )
            .add_text("prompt", "edit")
            .add_text("model", second)
    };
    for path in ["/v1/audio/transcriptions", "/v1/images/edits"] {
        let mark = stack.cp.mark().await;
        let response = stack
            .server
            .post(path)
            .add_header("Authorization", format!("Bearer {api_key}"))
            .multipart(form(crate::usage_routes::AUDIO, crate::usage_routes::IMAGE))
            .await;
        assert_eq!(response.status_code(), 400, "{path}: {}", response.text());
        assert_eq!(error_type(&response), "invalid_request_error", "{path}");
        assert!(
            stack.cp.admit_requests_since(mark).await.is_empty(),
            "{path}"
        );
        stack.cp.assert_calls_since(mark, &[]).await;
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    assert!(
        stack.usage.sent().is_empty(),
        "nothing served, nothing billed"
    );
}

/// A request the contract would refuse (a body past 4 KiB) is refused here, with no call.
#[tokio::test]
async fn a_request_past_the_contract_limit_is_400_without_a_call() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("huge").await;
    let mut body = hello();
    body["model"] = json!("m".repeat(5_000));
    let mark = stack.cp.mark().await;
    let response = stack.chat(&api_key, body).await;
    assert_eq!(response.status_code(), 400);
    assert_eq!(error_type(&response), "invalid_request_error");
    stack.cp.assert_calls_since(mark, &[]).await;
}

/// A route with a small body limit enforces it before the key is looked at: a body past the
/// privacy routes' 256 KiB is refused with 413 and no platform call, whoever sends it, instead
/// of being buffered and parsed up to the shared 25 MiB first.
#[tokio::test]
async fn a_privacy_body_past_its_limit_is_413_before_any_call() {
    let stack = Stack::start().await;
    let stranger = key("nobody");
    let body = json!({"model": MODEL, "input": ["x".repeat(300 * 1024)]});
    for path in ["/v1/privacy/classify", "/v1/privacy/redact"] {
        let mark = stack.cp.mark().await;
        let response = stack.post(&stranger, path, body.clone()).await;
        assert_eq!(response.status_code(), 413, "{path}");
        assert_eq!(error_type(&response), "invalid_request_error");
        stack.cp.assert_calls_since(mark, &[]).await;
    }
}

/// The attempt count comes from the runtime configuration and changes without a restart.
#[tokio::test]
async fn the_attempt_budget_follows_the_runtime_config_without_a_restart() {
    let with_attempts = |version: u64, attempts: u32| {
        let mut doc = runtime_config(version, json!({}), 1);
        doc["client"]["admit_attempts"] = json!(attempts);
        doc["client"]["admit_attempt_timeout_ms"] = json!(100);
        doc["client"]["admit_total_budget_ms"] = json!(1000);
        doc
    };
    let cp = MockCp::start().await;
    let options = StackOptions {
        models: vec![CatalogModelFixture::listed(
            MODEL,
            QWEN_INPUT_COST,
            QWEN_OUTPUT_COST,
        )],
        ..StackOptions::default()
    };
    cp.catalog(&options.models).await;
    cp.accept_signature_writes().await;
    cp.runtime_config.serve(with_attempts(1, 1));
    let stack = Stack::build(cp, options).await;
    let down = key("budget");
    stack
        .cp
        .admit_for(&down, AdmitAnswer::ServerError(500))
        .await;

    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&down, hello()).await.status_code(), 503);
    // The caller's one attempt, and the one repeat call a lost answer gets.
    stack.settled().await;
    assert_eq!(stack.cp.admit_requests_since(mark).await.len(), 1 + 1);

    // Wait for the poll to apply the new document (no request in between: faults count
    // against the breaker), then one request makes the new number of attempts.
    stack.cp.runtime_config.serve(with_attempts(2, 4));
    let applied = || {
        stack
            .metrics
            .get_metrics()
            .iter()
            .filter(|m| m.name == "cloud_api.runtime_config.refresh")
            .filter(|m| m.tags.iter().any(|t| t == "outcome:changed"))
            .count()
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while applied() < 2 {
        assert!(Instant::now() < deadline, "the new document never applied");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mark = stack.cp.mark().await;
    assert_eq!(stack.chat(&down, hello()).await.status_code(), 503);
    stack.settled().await;
    // Four attempts on the caller's path, plus at most one repeat call, which is outside the
    // breaker (the faults of the first request and these open it: five in a row).
    let calls = stack.cp.admit_requests_since(mark).await.len();
    let repeat = calls - 4;
    assert!(calls >= 4 && repeat <= 1, "{calls} calls");
}

/// Every metered route makes its one admit call with the route's product, the model as
/// written, the body's length and the requested cap, the caller's key in the body and
/// cloud-api's service token on the call.
#[tokio::test]
async fn every_metered_route_admits_with_its_product_model_and_counts() {
    let stack = crate::usage_routes::stack().await;
    let (api_key, _) = stack.tenant("products").await;
    let product = |name: &str| match name {
        "text" | "text stream" => Product::Completion,
        "score" | "rerank" | "embeddings" => Product::Embedding,
        "images" => Product::Image,
        _ => Product::Chat,
    };
    for case in crate::usage_routes::cases() {
        let mark = stack.cp.mark().await;
        let response = stack
            .post(&api_key, case.path, case.body.clone())
            .add_header("x-api-key", &api_key)
            .add_header("anthropic-version", "2023-06-01")
            .await;
        assert_eq!(
            response.status_code(),
            200,
            "{}: {}",
            case.name,
            response.text()
        );
        let _ = response.text();
        let admits = stack.cp.admit_requests_since(mark).await;
        assert_eq!(admits.len(), 1, "{}", case.name);
        let admit = &admits[0];
        assert_eq!(admit.product, product(case.name), "{}", case.name);
        assert_eq!(
            admit.model,
            case.body["model"].as_str().unwrap(),
            "{}",
            case.name
        );
        assert_eq!(
            admit.input_bytes,
            serde_json::to_vec(&case.body).unwrap().len() as u64,
            "{}",
            case.name
        );
        let cap = ["max_tokens", "max_output_tokens"]
            .iter()
            .find_map(|field| case.body[*field].as_u64())
            .map(|n| n as u32);
        assert_eq!(admit.max_tokens, cap, "{}", case.name);
        // The estimate counts the body's text fields, never the model or the cap.
        let mut sized = case.body.clone();
        for field in ["model", "max_tokens", "max_output_tokens", "stream", "n"] {
            sized.as_object_mut().unwrap().remove(field);
        }
        assert_eq!(
            admit.input_tokens_est,
            Some(services::inference_provider_pool::body_requirement(&sized)),
            "{}",
            case.name
        );
        assert_eq!(admit.key_credential, api_key, "{}", case.name);
        assert_eq!(admit.attempt, 0);
        assert_eq!(admit.request_id.0.to_string(), request_id(&response));
        assert_eq!(admit.holder_hint, None);
    }
    assert!(stack
        .cp
        .bearers("POST", "/v1/admission/admit")
        .await
        .iter()
        .all(|b| b == crate::cp::SERVICE_TOKEN));
}

/// The cap admission reserves is the most the engine can be asked for: what the route's handler
/// forwards to the provider (its typed cap, or a cap field the body carries on in `extra`),
/// times the choices. Bodies that set a field the handler does not read, or that set two, give
/// the same number on both sides.
#[tokio::test]
async fn the_admitted_cap_is_what_the_handler_forwards() {
    let stack = crate::usage_routes::stack().await;
    let (api_key, _) = stack.tenant("caps").await;
    let message = json!([{"role": "user", "content": "synthetic test"}]);
    let cases = [
        (
            "chat/completions",
            json!({"messages": message, "max_tokens": 9, "max_completion_tokens": 5}),
        ),
        (
            "chat/completions",
            json!({"messages": message, "max_output_tokens": 1000, "max_tokens": 4}),
        ),
        (
            "chat/completions",
            json!({"messages": message, "max_tokens": 40, "n": 3}),
        ),
        (
            "completions",
            json!({"prompt": "synthetic test", "max_completion_tokens": 1, "max_tokens": 100}),
        ),
        (
            "completions",
            json!({"prompt": "synthetic test", "max_tokens": 1, "max_completion_tokens": 100}),
        ),
        (
            "responses",
            json!({"input": "synthetic test", "max_tokens": 1, "max_output_tokens": 100}),
        ),
    ];
    for (path, mut body) in cases {
        body["model"] = json!(MODEL);
        let mark = stack.cp.mark().await;
        let response = stack
            .post(&api_key, &format!("/v1/{path}"), body.clone())
            .await;
        assert_eq!(response.status_code(), 200, "{path}: {}", response.text());
        let admits = stack.cp.admit_requests_since(mark).await;
        assert_eq!(admits.len(), 1, "{path}");
        let params = stack.provider.last_chat_params().await.unwrap();
        // The chat route sends the caller's bytes on, so both of its caps reach the engine
        // whichever one the parsed params carry.
        let body_caps = if path == "chat/completions" {
            ["max_tokens", "max_completion_tokens"].map(|key| body[key].as_i64())
        } else {
            [None, None]
        };
        let forwarded = [
            body_caps[0],
            body_caps[1],
            params.max_tokens,
            params.max_completion_tokens,
            params
                .extra
                .get("max_completion_tokens")
                .and_then(Value::as_i64),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0)
            * params.n.unwrap_or(1);
        assert_eq!(
            admits[0].max_tokens.map(i64::from),
            Some(forwarded),
            "{path} {body}"
        );
    }
}

/// A `max_completion_tokens` the text route carries on to the engine must be a whole number of
/// at least 1, or the request is refused before it is served; null is dropped, not forwarded.
#[tokio::test]
async fn a_text_completion_refuses_an_unusable_max_completion_tokens() {
    let stack = crate::usage_routes::stack().await;
    let (api_key, _) = stack.tenant("textcap").await;
    for bad in [json!(0), json!(false), json!("100000"), json!(1.5)] {
        let body = json!({
            "model": MODEL, "prompt": "synthetic test",
            "max_tokens": 8, "max_completion_tokens": bad,
        });
        let response = stack.post(&api_key, "/v1/completions", body).await;
        assert_eq!(response.status_code(), 400, "{bad}: {}", response.text());
        assert_eq!(
            response.json::<Value>()["error"]["param"],
            "max_completion_tokens",
            "{bad}"
        );
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    let ok = json!({
        "model": MODEL, "prompt": "synthetic test",
        "max_tokens": 8, "max_completion_tokens": 100,
    });
    let response = stack.post(&api_key, "/v1/completions", ok).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let params = stack.provider.last_chat_params().await.unwrap();
    assert_eq!(params.extra.get("max_completion_tokens"), Some(&json!(100)));

    let null = json!({
        "model": MODEL, "prompt": "synthetic test",
        "max_tokens": 8, "max_completion_tokens": null,
    });
    let response = stack.post(&api_key, "/v1/completions", null).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let params = stack.provider.last_chat_params().await.unwrap();
    assert!(!params.extra.contains_key("max_completion_tokens"));
}

/// The audio upload is admitted with the model of its multipart form, and a file above the
/// extractor's own 2 MiB default (within the route's 25 MiB) is admitted and served as well.
#[tokio::test]
async fn an_audio_upload_is_admitted_with_the_model_of_its_form() {
    let stack = crate::usage_routes::stack().await;
    let (api_key, _) = stack.tenant("audioform").await;
    for (round, size) in [1024usize, 3 * 1024 * 1024].into_iter().enumerate() {
        let response = stack
            .server
            .post("/v1/audio/transcriptions")
            .add_header("Authorization", format!("Bearer {api_key}"))
            .multipart(
                axum_test::multipart::MultipartForm::new()
                    .add_part(
                        "file",
                        axum_test::multipart::Part::bytes(vec![0u8; size])
                            .file_name("test.mp3")
                            .mime_type("audio/mpeg"),
                    )
                    .add_text("model", crate::usage_routes::AUDIO),
            )
            .await;
        assert_eq!(response.status_code(), 200, "{size}: {}", response.text());
        let admits = stack.cp.admit_requests_since(0).await;
        assert_eq!(admits.len(), round + 1);
        assert_eq!(admits[round].product, Product::Audio);
        assert_eq!(admits[round].model, crate::usage_routes::AUDIO);
        assert_eq!(admits[round].max_tokens, None);
    }
}

/// One id names the request everywhere: the admit call carries it, the usage record is keyed by
/// it, and the response returns it as `Inference-Id`. An id the client sends is ignored.
#[tokio::test]
async fn the_admit_call_the_record_and_the_response_share_one_minted_request_id() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("one-id").await;
    let client_id = uuid::Uuid::new_v4().to_string();
    let mark = stack.cp.mark().await;
    let response = stack
        .chat(&api_key, hello())
        .add_header("x-request-id", &client_id)
        .add_header("Inference-Id", &client_id)
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let inference_id = response
        .header("inference-id")
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(inference_id, request_id(&response));
    assert_ne!(inference_id, client_id, "the client id is ignored");

    let admits = stack.cp.admit_requests_since(mark).await;
    assert_eq!(admits.len(), 1);
    assert_eq!(admits[0].request_id.0.to_string(), inference_id);

    let records = stack.published_exactly(1).await;
    assert_eq!(records[0]["payload"]["request_id"], inference_id.as_str());
}

/// The fallback permission is the admit answer's `dispatch.fallback_enabled`, whatever the
/// route's length: with it, the model's registered fallback provider serves when the primary
/// is unavailable; without it, that provider is never invoked and the request fails.
#[tokio::test]
async fn the_fallback_flag_of_the_admit_answer_decides_whether_a_fallback_may_serve() {
    let model = format!("nearai/fallback-flag-{}", uuid::Uuid::new_v4());
    let cp = MockCp::start().await;
    cp.catalog(&[CatalogModelFixture::listed(
        &model,
        QWEN_INPUT_COST,
        QWEN_OUTPUT_COST,
    )])
    .await;
    cp.accept_signature_writes().await;
    let stack = Stack::build(
        cp,
        StackOptions {
            models: vec![CatalogModelFixture::listed(
                &model,
                QWEN_INPUT_COST,
                QWEN_OUTPUT_COST,
            )],
            ..StackOptions::default()
        },
    )
    .await;

    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "unavailable".to_string(),
        is_external: true,
    }))
    .await;
    stack
        .pool
        .register_provider(model.clone(), near.clone())
        .await;
    let fallback = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes)
            .with_client_e2ee_support(false)
            .with_chat_signature_support(false),
    );
    stack
        .pool
        .register_pinned_secondary_provider(model.clone(), fallback.clone(), Some(1_000_000))
        .await;

    // The route length does not carry the permission: one candidate with the flag set, two
    // without it.
    for (name, candidates, flag) in [("allowed", 1, true), ("refused", 2, false)] {
        let api_key = key(name);
        let grant = GrantFixture::tenant();
        let mut admitted = grant.admitted();
        admitted.route = crate::admit::route(candidates);
        for candidate in &mut admitted.route {
            candidate.provider_type = cp_client::admit::ServedProviderType::Vllm;
        }
        admitted.admission.prices = admitted
            .route
            .iter()
            .map(|_| admitted.admission.prices[0].clone())
            .collect();
        admitted.dispatch.fallback_enabled = flag;
        stack.cp.grant_admitted(&api_key, &grant, admitted).await;
        let response = stack
            .chat(
                &api_key,
                json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 16,
                }),
            )
            .await;
        if flag {
            assert_eq!(response.status_code(), 200, "{}", response.text());
            assert_eq!(response.header("x-serving-provider"), "chutes");
            assert_eq!(fallback.chat_completion_call_count(), 1);
        } else {
            assert_ne!(response.status_code(), 200, "{}", response.text());
            assert_eq!(
                fallback.chat_completion_call_count(),
                1,
                "the fallback is not invoked without the flag"
            );
        }
    }
}

/// The long-context permission is the admit answer's `long_context_allowed`: a base-fleet
/// context-length 400 falls through to the long-context sibling only when it is true or absent.
/// When it is false the long tier is not a candidate, so the 400 is the final answer and the
/// long provider is never called.
#[tokio::test]
async fn the_long_context_flag_of_the_admit_answer_decides_whether_the_long_tier_may_serve() {
    let model = format!("nearai/long-context-flag-{}", uuid::Uuid::new_v4());
    let cp = MockCp::start().await;
    let models = vec![CatalogModelFixture::listed(
        &model,
        QWEN_INPUT_COST,
        QWEN_OUTPUT_COST,
    )];
    cp.catalog(&models).await;
    cp.accept_signature_writes().await;
    let stack = Stack::build(
        cp,
        StackOptions {
            models,
            ..StackOptions::default()
        },
    )
    .await;

    // The model's configured tiers: a 262k base fleet and a 1M long-context fleet.
    stack.pool.record_long_context_boundaries(&[
        (model.clone(), "https://base.example".into(), Some(262_144)),
        (
            model.clone(),
            "https://long.example".into(),
            Some(1_000_000),
        ),
    ]);
    let near = || {
        Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        )
    };
    let base = near();
    base.set_error_override(Some(CompletionError::HttpError {
        status_code: 400,
        message: "This model's maximum context length is 262144 tokens".to_string(),
        is_external: false,
    }))
    .await;
    let long = near();
    for (provider, window) in [(&base, 262_144), (&long, 1_000_000)] {
        stack
            .pool
            .register_pinned_provider(
                model.clone(),
                provider.clone(),
                Some(window),
                services::inference_provider_pool::ProviderPoolRole::Primary,
            )
            .await;
    }

    let admitted = || {
        let grant = GrantFixture::tenant();
        let mut admitted = grant.admitted();
        for candidate in &mut admitted.route {
            candidate.provider_type = cp_client::admit::ServedProviderType::Vllm;
        }
        (grant, admitted)
    };
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16,
    });

    // Absent: the field is not sent, so the long tier is a candidate and serves.
    let api_key = key("absent");
    let (grant, allowed) = admitted();
    stack.cp.grant_admitted(&api_key, &grant, allowed).await;
    let response = stack.chat(&api_key, body.clone()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(base.chat_completion_call_count(), 1);
    assert_eq!(long.chat_completion_call_count(), 1);

    // False: the long tier is dropped, the base 400 is final and the long provider is not
    // called.
    let api_key = key("restricted");
    let (grant, allowed) = admitted();
    stack
        .cp
        .grant_answered(
            &api_key,
            &grant,
            AdmitAnswer::AllowWithLongContext(Box::new(allowed), false),
        )
        .await;
    let response = stack.chat(&api_key, body).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(base.chat_completion_call_count(), 2);
    assert_eq!(
        long.chat_completion_call_count(),
        1,
        "the long tier was not called for the restricted request"
    );
}

/// The ECDSA signing key every mock provider reports in its attestation.
const MOCK_SIGNING_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// An E2EE v4 envelope is never refused or kept off the long tier on context length, whatever
/// the admit answer says: the gateway cannot see the plaintext size (accepted gap). The same
/// restriction still keeps a plain request off the long tier.
#[tokio::test]
async fn an_e2ee_v4_request_may_use_the_long_tier_when_the_admit_answer_restricts_it() {
    let model = format!("nearai/long-context-v4-{}", uuid::Uuid::new_v4());
    let cp = MockCp::start().await;
    let models = vec![CatalogModelFixture::listed(
        &model,
        QWEN_INPUT_COST,
        QWEN_OUTPUT_COST,
    )];
    cp.catalog(&models).await;
    cp.accept_signature_writes().await;
    let stack = Stack::build(
        cp,
        StackOptions {
            models,
            ..StackOptions::default()
        },
    )
    .await;
    stack.pool.record_long_context_boundaries(&[
        (model.clone(), "https://base.example".into(), Some(262_144)),
        (
            model.clone(),
            "https://long.example".into(),
            Some(1_000_000),
        ),
    ]);
    let near = || {
        Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_provider_source(ProviderSource::Vllm),
        )
    };
    let base = near();
    base.set_error_override(Some(CompletionError::HttpError {
        status_code: 400,
        message: "This model's maximum context length is 262144 tokens".to_string(),
        is_external: false,
    }))
    .await;
    let long = near();
    // Both replicas answer to the mock's signing key, so a pinned v4 request can reach either.
    stack
        .pool
        .register_provider(model.clone(), base.clone())
        .await;
    stack
        .pool
        .register_provider(model.clone(), long.clone())
        .await;
    for (provider, window) in [(&base, 262_144), (&long, 1_000_000)] {
        stack
            .pool
            .register_pinned_provider(
                model.clone(),
                provider.clone(),
                Some(window),
                services::inference_provider_pool::ProviderPoolRole::Primary,
            )
            .await;
    }
    let restricted = |label: &str| {
        let api_key = key(label);
        let grant = GrantFixture::tenant();
        let mut admitted = grant.admitted();
        for candidate in &mut admitted.route {
            candidate.provider_type = cp_client::admit::ServedProviderType::Vllm;
        }
        (api_key, grant, admitted)
    };

    // Plain request, restricted: refused on the base tier, long tier never called.
    let (api_key, grant, admitted) = restricted("plain");
    stack
        .cp
        .grant_answered(
            &api_key,
            &grant,
            AdmitAnswer::AllowWithLongContext(Box::new(admitted), false),
        )
        .await;
    let response = stack
        .chat(
            &api_key,
            json!({"model": model, "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 16}),
        )
        .await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(long.chat_completion_call_count(), 0);

    // E2EE v4 envelope, same restriction: the base tier's context-length 400 falls through to
    // the long tier, which serves.
    let (api_key, grant, admitted) = restricted("v4");
    stack
        .cp
        .grant_answered(
            &api_key,
            &grant,
            AdmitAnswer::AllowWithLongContext(Box::new(admitted), false),
        )
        .await;
    let mark = stack.cp.mark().await;
    let response = stack
        .chat(
            &api_key,
            json!({"model": model, "stream": true, "encrypted_request": "ab".repeat(4_000_000)}),
        )
        .add_header("x-encryption-version", "4")
        .add_header("x-signing-algo", "ecdsa")
        .add_header("x-client-pub-key", "04".repeat(65))
        .add_header("x-model-pub-key", MOCK_SIGNING_KEY)
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(long.chat_completion_call_count(), 1);
    // The gateway cannot see the size of the encrypted request: admission gets no estimate.
    let admits = stack.cp.admit_requests_since(mark).await;
    assert_eq!(admits.len(), 1);
    assert_eq!(admits[0].input_tokens_est, None);
}

/// `/v1/messages` admits a bare model name under the name its handler serves: `anthropic/`
/// first, when the catalog has it.
#[tokio::test]
async fn a_bare_messages_model_is_admitted_as_the_anthropic_model() {
    let stack = Stack::start_with(StackOptions {
        enable_anthropic_messages: true,
        models: vec![CatalogModelFixture::listed(
            "anthropic/claude-bare-test",
            1_000,
            1_000,
        )],
        ..StackOptions::default()
    })
    .await;
    let (api_key, _) = stack.tenant("bare").await;
    let mark = stack.cp.mark().await;
    let _ = stack
        .post(
            &api_key,
            "/v1/messages",
            json!({"model": "claude-bare-test", "max_tokens": 8,
                "messages": [{"role": "user", "content": "Hello"}]}),
        )
        .add_header("x-api-key", &api_key)
        .add_header("anthropic-version", "2023-06-01")
        .await;
    let admits = stack.cp.admit_requests_since(mark).await;
    assert_eq!(admits.len(), 1);
    assert_eq!(admits[0].model, "anthropic/claude-bare-test");
}
