use super::super::InferenceProviderPool;
use super::*;
use crate::test_utils::with_test_budget;
use crate::usage_sink::test_support::{facts, install_sink};
use crate::usage_sink::{request_usage, with_request_usage};
use inference_providers::mock::MockProvider;
use inference_providers::responses_raw::ResponsesRawResponse;
use inference_providers::ProviderTier;
use serde_json::json;
use std::sync::{Arc, Mutex};

fn capped(body: Value, cap: Option<u32>) -> Value {
    let mut body = body;
    cap_body_field(&mut body, "max_output_tokens", cap);
    body
}

#[test]
fn a_body_field_is_lowered_set_or_left() {
    for (body, expected) in [
        (json!({}), json!({"max_output_tokens": 10})),
        (
            json!({"max_output_tokens": null}),
            json!({"max_output_tokens": 10}),
        ),
        (
            json!({"max_output_tokens": 100}),
            json!({"max_output_tokens": 10}),
        ),
        (
            json!({"max_output_tokens": 1.5}),
            json!({"max_output_tokens": 10}),
        ),
        (
            json!({"max_output_tokens": "5"}),
            json!({"max_output_tokens": 10}),
        ),
        (
            json!({"max_output_tokens": u64::MAX}),
            json!({"max_output_tokens": 10}),
        ),
        (
            json!({"max_output_tokens": 5}),
            json!({"max_output_tokens": 5}),
        ),
    ] {
        assert_eq!(capped(body.clone(), Some(10)), expected, "{body}");
        assert_eq!(capped(body.clone(), None), body, "no cap leaves {body}");
    }
}

/// The caps of the route candidate reach a native Responses dispatch: the output cap in the
/// forwarded body, and the bound on the attempt (the mock holds nothing, so the bound is
/// exercised by [`a_bound_ends_an_attempt_with_the_error_of_its_call`]).
#[tokio::test]
async fn the_native_responses_body_carries_the_candidates_output_cap() {
    let installed = install_sink(1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::NonAttested)
            .with_responses_handler(move |body| {
                recorder.lock().unwrap().push(body);
                ResponsesRawResponse {
                    status: reqwest::StatusCode::OK,
                    headers: Default::default(),
                    body: Box::pin(futures::stream::empty()),
                }
            }),
    );
    let pool = InferenceProviderPool::new(None, Default::default());
    pool.register_provider("native/capped".into(), provider)
        .await;

    // The mock is an external provider: its candidate is the fourth of the route.
    let mut admission = facts(4, 0, cloud_platform_events::registry::Tier::Headroom);
    admission.allowed.route[3].limits.max_tokens = Some(10);
    let usage = request_usage(admission).expect("a destination is installed");
    for requested in [json!(100_000), json!(null), json!(3)] {
        let mut body = json!({"store": false});
        body["max_output_tokens"] = requested;
        with_request_usage(
            Some(usage.clone()),
            with_test_budget(pool.responses_raw("native/capped", body, true)),
        )
        .await
        .unwrap();
    }
    drop(installed);

    let sent: Vec<Value> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|body| body["max_output_tokens"].clone())
        .collect();
    assert_eq!(sent, [json!(10), json!(10), json!(3)]);
}

/// The bound ends an attempt of any call with that call's own timeout error.
#[tokio::test(start_paused = true)]
async fn a_bound_ends_an_attempt_with_the_error_of_its_call() {
    let ended = bound_attempt(
        Some(1_500),
        |seconds| format!("timed out after {seconds}s"),
        std::future::pending::<Result<(), String>>(),
    )
    .await;
    assert_eq!(ended, Err("timed out after 2s".to_string()));
    let unbound = bound_attempt(None, |_| String::new(), async { Ok::<_, String>(1) }).await;
    assert_eq!(unbound, Ok(1));
}

fn chat_params(request: Value) -> ChatCompletionParams {
    let mut base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    base.as_object_mut()
        .unwrap()
        .extend(request.as_object().unwrap().clone());
    let mut params: ChatCompletionParams = serde_json::from_value(base.clone()).unwrap();
    params.original_request = Some(base);
    params.raw_body = Some(bytes::Bytes::from_static(b"the caller's bytes"));
    params
}

/// A cap that changes the request sends the capped parameters instead of the caller's bytes;
/// one that changes nothing leaves them.
#[test]
fn a_cap_that_changes_the_request_drops_the_callers_bytes() {
    for (request, changes) in [
        (json!({"max_tokens": 64_000}), true),
        (json!({"max_completion_tokens": 64_000}), true),
        (json!({}), true),
        (json!({"max_tokens": 5}), false),
        (json!({"max_tokens": 1000}), false),
    ] {
        for cap in [Some(1000), None] {
            let mut params = chat_params(request.clone());
            cap_attempt_output(&mut params, cap);
            let expected = changes && cap.is_some();
            assert_eq!(params.raw_body.is_none(), expected, "{request} cap {cap:?}");
        }
        let params = chat_params(request.clone());
        assert_eq!(
            output_cap_changes(
                Some(1000),
                params.max_completion_tokens,
                params.max_tokens,
                &params.extra
            ),
            changes,
            "{request}"
        );
    }
    let mut params = chat_params(json!({"max_tokens": 64_000}));
    cap_attempt_output(&mut params, Some(1000));
    assert_eq!(params.max_tokens, Some(1000));
}

/// E2EE v4 is exempt from the output cap: its body is encrypted to the model key, so it is
/// forwarded as the caller sent it.
#[test]
fn an_e2ee_v4_request_is_forwarded_unchanged() {
    let mut params = chat_params(json!({"max_tokens": 64_000, "x_encryption_version": "4"}));
    let before = serde_json::to_value(&params).unwrap();
    cap_attempt_output(&mut params, Some(1000));
    assert_eq!(serde_json::to_value(&params).unwrap(), before);
    assert_eq!(
        params.original_request.as_ref().unwrap()["max_tokens"],
        64_000
    );
    assert!(params.raw_body.is_some());
    assert!(!output_cap_changes(
        Some(1000),
        None,
        Some(64_000),
        &params.extra
    ));
}

/// The copy of the request a protocol adapter rebuilds its body from is capped too.
#[test]
fn the_original_request_copy_is_capped() {
    for (request, expected) in [
        (json!({"max_tokens": 64_000}), json!({"max_tokens": 1000})),
        (
            json!({"max_completion_tokens": 64_000, "max_tokens": 5}),
            json!({"max_completion_tokens": 1000, "max_tokens": 5}),
        ),
        (json!({"max_tokens": null}), json!({"max_tokens": 1000})),
        (json!({}), json!({"max_tokens": 1000})),
        (json!({"max_tokens": 5}), json!({"max_tokens": 5})),
    ] {
        let mut params = chat_params(request.clone());
        cap_attempt_output(&mut params, Some(1000));
        let original = params.original_request.unwrap();
        for field in ["max_tokens", "max_completion_tokens"] {
            assert_eq!(
                original.get(field),
                expected.get(field),
                "{request} {field}"
            );
        }
    }
}

/// A null `max_completion_tokens` carried in `extra` is not sent next to the typed cap.
#[test]
fn a_null_cap_field_in_extra_is_dropped_when_a_cap_applies() {
    // The text completions route has no typed field, so the client's null lands in `extra`.
    let mut params = chat_params(json!({}));
    params
        .extra
        .insert("max_completion_tokens".to_string(), Value::Null);
    cap_attempt_output(&mut params, Some(10));
    assert_eq!(params.max_tokens, Some(10));
    assert!(!params.extra.contains_key("max_completion_tokens"));
    assert!(params.raw_body.is_none());
    let wire = serde_json::to_string(&params).unwrap();
    assert!(!wire.contains("max_completion_tokens"), "{wire}");

    // With no route cap the field stays as the caller sent it.
    let mut params = chat_params(json!({}));
    params
        .extra
        .insert("max_completion_tokens".to_string(), Value::Null);
    cap_attempt_output(&mut params, None);
    assert!(params.extra.contains_key("max_completion_tokens"));
    assert!(params.raw_body.is_some());
}

/// A native request of the admitted route: its candidate (the fourth, the mock being an
/// external provider) carries `limits`.
fn route_with(
    limits: cloud_platform_events::admit::RouteLimits,
) -> std::sync::Arc<crate::usage_sink::RequestUsage> {
    let mut admission = facts(4, 0, cloud_platform_events::registry::Tier::Headroom);
    admission.allowed.route[3].limits = limits;
    request_usage(admission).expect("a destination is installed")
}

fn empty_anthropic_response() -> inference_providers::AnthropicRawResponse {
    inference_providers::AnthropicRawResponse {
        status: reqwest::StatusCode::OK,
        headers: Default::default(),
        body: Box::pin(futures::stream::empty()),
    }
}

fn anthropic_request(max_tokens: i64) -> inference_providers::AnthropicRawRequest {
    inference_providers::AnthropicRawRequest {
        endpoint: inference_providers::AnthropicRawEndpoint::Messages,
        beta: false,
        body: json!({"max_tokens": max_tokens, "messages": []}),
        headers: Default::default(),
    }
}

/// The caps of the route candidate reach a native Anthropic dispatch: the output cap in the
/// forwarded body, and the bound on the attempt.
#[tokio::test]
async fn the_native_anthropic_body_carries_the_candidates_output_cap() {
    let installed = install_sink(1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::NonAttested)
            .with_anthropic_raw_handler(move |request| {
                recorder
                    .lock()
                    .unwrap()
                    .push(request.body["max_tokens"].clone());
                empty_anthropic_response()
            }),
    );
    let pool = InferenceProviderPool::new(None, Default::default());
    pool.register_provider("native/anthropic".into(), provider)
        .await;
    let usage = route_with(cloud_platform_events::admit::RouteLimits {
        max_tokens: Some(1000),
        timeout_ms: None,
    });
    for requested in [64_000, 5] {
        with_request_usage(
            Some(usage.clone()),
            with_test_budget(pool.anthropic_raw("native/anthropic", anthropic_request(requested))),
        )
        .await
        .unwrap();
    }
    drop(installed);
    assert_eq!(*seen.lock().unwrap(), [json!(1000), json!(5)]);
}

/// A native Responses or Anthropic attempt that a provider holds ends at the candidate's
/// timeout with the call's own timeout error.
#[tokio::test]
async fn a_native_attempt_past_the_candidates_timeout_ends() {
    let installed = install_sink(1);
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::NonAttested)
            .with_responses_handler(|_| ResponsesRawResponse {
                status: reqwest::StatusCode::OK,
                headers: Default::default(),
                body: Box::pin(futures::stream::empty()),
            })
            .with_anthropic_raw_handler(|_| empty_anthropic_response()),
    );
    provider
        .set_operation_gate(Some(Arc::new(tokio::sync::Semaphore::new(0))))
        .await;
    let pool = InferenceProviderPool::new(None, Default::default());
    pool.register_provider("native/held".into(), provider).await;
    let usage = route_with(cloud_platform_events::admit::RouteLimits {
        max_tokens: None,
        timeout_ms: Some(50),
    });

    let responses = with_request_usage(
        Some(usage.clone()),
        with_test_budget(pool.responses_raw("native/held", json!({"store": false}), true)),
    )
    .await;
    assert!(
        matches!(
            responses,
            Err(CompletionError::Timeout {
                timeout_seconds: 1,
                ..
            })
        ),
        "{:?}",
        responses.err()
    );
    let anthropic = with_request_usage(
        Some(usage),
        with_test_budget(pool.anthropic_raw("native/held", anthropic_request(5))),
    )
    .await;
    assert!(
        matches!(anthropic, Err(inference_providers::AnthropicRawError::Transport(ref message))
            if *message == timeout_message(1)),
        "{:?}",
        anthropic.err()
    );
    drop(installed);
}

/// The route decides from its candidates whether a cap changes a request, which is signed by
/// the gateway when it does.
#[test]
fn a_route_says_whether_its_caps_change_a_request() {
    let _installed = install_sink(1);
    let limits = |max_tokens| cloud_platform_events::admit::RouteLimits {
        max_tokens,
        timeout_ms: None,
    };
    let none = std::collections::HashMap::new();
    let capped = route_with(limits(Some(1000))).admitted_route();
    assert!(capped.changes_output_cap(None, Some(64_000), &none));
    assert!(capped.changes_output_cap(None, None, &none));
    assert!(!capped.changes_output_cap(None, Some(5), &none));
    let uncapped = route_with(limits(None)).admitted_route();
    assert!(!uncapped.changes_output_cap(None, Some(64_000), &none));
    let zero = route_with(limits(Some(0))).admitted_route();
    assert!(!zero.changes_output_cap(None, None, &none));
}
