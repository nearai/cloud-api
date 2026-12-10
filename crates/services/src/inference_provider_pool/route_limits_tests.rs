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
