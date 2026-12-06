//! A request whose client goes away is billed for what its provider charges: the usage the
//! provider reports when it is known, the input-token estimate its admission carried when it
//! is not. One final per request, which is also what releases the reservation.
//!
//! The client goes away by dropping the request future while the provider holds the request
//! (a completion gate), which is what the server does when a connection closes. The gate is
//! then released, so the provider answers a client that is no longer there.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::records::qty;
use crate::stack::{Stack, StackOptions};
use inference_providers::mock::ResponseTemplate;
use inference_providers::CompletionError;
use serde_json::{json, Value};
use services::usage_sink::METRIC_CANCELLED_BILLED;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

fn body(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Tell me a long story about a lighthouse"}],
        "stream": stream,
    })
}

/// The input estimate admission carries for [`body`]: the same count the long-context check
/// makes of the messages.
fn estimate() -> u64 {
    services::inference_provider_pool::body_requirement(
        &json!({"messages": body(false)["messages"]}),
    )
}

fn provider_error() -> CompletionError {
    CompletionError::HttpError {
        status_code: 400,
        message: "the provider refused".to_string(),
        is_external: false,
    }
}

/// A stack whose provider holds every call until the returned gate is released.
async fn held(
    template: impl FnOnce(ResponseTemplate) -> ResponseTemplate,
) -> (Stack, Arc<Semaphore>) {
    let stack = Stack::start().await;
    let gate = Arc::new(Semaphore::new(0));
    stack
        .provider
        .set_default_response(template(
            ResponseTemplate::new("a long story about a lighthouse")
                .with_completion_gate(gate.clone()),
        ))
        .await;
    (stack, gate)
}

/// Sends `request`, drops it once the provider holds the call (the client went away), then
/// lets the provider answer.
async fn client_leaves(stack: &Stack, gate: &Semaphore, request: axum_test::TestRequest) {
    let calls = stack.provider.chat_completion_call_count();
    let mut request = Box::pin(std::future::IntoFuture::into_future(request));
    let held = async {
        for _ in 0..500 {
            if stack.provider.chat_completion_call_count() > calls {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the provider never took the call");
    };
    tokio::select! {
        _ = &mut request => panic!("the provider holds the call: the request cannot have answered"),
        _ = held => {}
    }
    drop(request);
    gate.add_permits(1);
}

/// The `cancelled_billed` counts so far, once there are `count`: `(kind, basis)` pairs.
async fn cancelled_counts(stack: &Stack, count: usize) -> Vec<(String, String)> {
    for _ in 0..200 {
        let counts: Vec<(String, String)> = stack
            .metrics
            .get_metrics()
            .into_iter()
            .filter(|m| m.name == METRIC_CANCELLED_BILLED)
            .map(|m| {
                let tag = |name: &str| {
                    m.tags
                        .iter()
                        .find_map(|t| t.strip_prefix(name))
                        .unwrap_or_default()
                        .to_string()
                };
                (tag("kind:"), tag("basis:"))
            })
            .collect();
        if counts.len() >= count {
            return counts;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("expected {count} cancelled_billed counts");
}

/// The one final of a cancelled request: the request's own record, ended, billing every
/// attempt it names, so the reservation is released through it.
fn assert_one_final(record: &Value) {
    let admission = &record["payload"]["admission"];
    assert_eq!(admission["final"], true, "{record}");
    assert_eq!(admission["billed_attempts"], json!([0]), "{record}");
    assert!(admission["est_micro"].as_u64().unwrap() > 0, "{record}");
}

/// A cancelled request whose provider reports no usage is billed the input estimate and no
/// output, as a client abort priced on the input only.
fn assert_estimate_billed(record: &Value) {
    // A cancel is never free: the final carries a non-zero input and a non-zero price.
    assert!(estimate() > 0);
    let payload = &record["payload"];
    assert_eq!(payload["status"], "client_cancelled", "{record}");
    assert_eq!(payload["outcome"], "aborted_client", "{record}");
    assert_eq!(payload["billing_basis"], "input_only", "{record}");
    assert_eq!(payload["stop_reason"], "client_disconnect", "{record}");
    assert_eq!(qty(record, "input_tokens"), Some(estimate()), "{record}");
    assert_eq!(qty(record, "output_tokens"), None, "{record}");
    assert!(payload["gross_nano"].as_i64().unwrap() > 0, "{record}");
    assert_one_final(record);
}

/// Before any response: the provider is still working when the client leaves, and then
/// reports its usage. The request ran on, so that usage is the final, and it is billed once:
/// the cancel never adds the estimate on top (the cancel/complete race).
#[tokio::test]
async fn a_non_streaming_cancel_is_billed_the_usage_the_provider_reports() {
    let (stack, gate) = held(|template| template).await;
    let (key, _) = stack.tenant("cancel-complete").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(false))).await;

    let records = stack.published_exactly(1).await;
    let record = &records[0];
    assert_eq!(record["payload"]["status"], "ok", "{record}");
    assert_eq!(record["payload"]["billing_basis"], "actual", "{record}");
    assert!(qty(record, "input_tokens").unwrap() > 0);
    assert!(qty(record, "output_tokens").unwrap() > 0);
    assert_one_final(record);
    assert_eq!(
        cancelled_counts(&stack, 1).await,
        vec![("non_streaming".to_string(), "provider".to_string())]
    );
    assert_eq!(stack.provider.chat_completion_call_count(), 1);
}

/// The provider fails without reporting usage after the client left: the estimate is billed.
#[tokio::test]
async fn a_non_streaming_cancel_the_provider_fails_is_billed_the_estimate() {
    let (stack, gate) = held(|template| template.with_error_after_gate(provider_error())).await;
    let (key, _) = stack.tenant("cancel-fails").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(false))).await;

    let records = stack.published_exactly(1).await;
    assert_estimate_billed(&records[0]);
    assert_eq!(
        cancelled_counts(&stack, 1).await,
        vec![("non_streaming".to_string(), "estimate".to_string())]
    );
}

/// A streamed request cancelled before its first byte, which its provider then fails: the
/// estimate is billed, counted as a pre-first-byte cancel.
#[tokio::test]
async fn a_pre_first_byte_cancel_is_billed_the_estimate() {
    let (stack, gate) = held(|template| template.with_error_after_gate(provider_error())).await;
    let (key, _) = stack.tenant("cancel-early").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(true))).await;

    let records = stack.published_exactly(1).await;
    assert_estimate_billed(&records[0]);
    assert_eq!(
        cancelled_counts(&stack, 1).await,
        vec![("pre_first_byte".to_string(), "estimate".to_string())]
    );
}

/// A streamed request cancelled before its first byte that its provider then serves: the
/// response has nobody to go to and is dropped. What the provider produced is billed, once.
#[tokio::test]
async fn a_pre_first_byte_cancel_the_provider_serves_is_billed_once() {
    let (stack, gate) = held(|template| template).await;
    let (key, _) = stack.tenant("cancel-served").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(true))).await;

    let records = stack.published_exactly(1).await;
    let record = &records[0];
    assert_eq!(record["payload"]["status"], "client_cancelled", "{record}");
    assert!(qty(record, "input_tokens").unwrap() > 0, "{record}");
    assert_one_final(record);
    let counts = cancelled_counts(&stack, 1).await;
    assert_eq!(counts.len(), 1);
    assert_eq!(counts[0].0, "pre_first_byte");
}

/// Opens a stream over a real connection, reads its first chunk and closes the connection
/// while the provider holds the rest: the client left in the middle of the stream.
async fn leave_mid_stream(stack: &Stack, key: &str) {
    let hold = Arc::new(Semaphore::new(0));
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new("a long story about a lighthouse")
                .with_stream_pause_after(2, hold),
        )
        .await;
    let base = stack.listen().await;
    let mut response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(key)
        .header("User-Agent", crate::stack::MOCK_USER_AGENT)
        .json(&body(true))
        .send()
        .await
        .expect("the stream starts");
    assert_eq!(response.status(), 200);
    let first = response
        .chunk()
        .await
        .expect("a chunk")
        .expect("a first chunk");
    assert!(!first.is_empty());
    drop(response);
}

/// The client closes its connection in the middle of a stream: what was measured is billed as a
/// client abort, in one final.
#[tokio::test]
async fn a_mid_stream_disconnect_is_billed_once() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("cancel-mid").await;
    leave_mid_stream(&stack, &key).await;

    let records = stack.published_exactly(1).await;
    let record = &records[0];
    assert_eq!(record["payload"]["status"], "client_cancelled", "{record}");
    assert_eq!(record["payload"]["outcome"], "aborted_client", "{record}");
    assert!(qty(record, "input_tokens").unwrap() > 0);
    assert_one_final(record);
    assert_eq!(
        cancelled_counts(&stack, 1).await,
        vec![("mid_stream".to_string(), "provider".to_string())]
    );
}

/// Switching the output estimate off does not make a disconnect free: the input the provider
/// took is still billed, so a loop of cancels cannot draw provider work for nothing.
#[tokio::test]
async fn a_mid_stream_disconnect_with_output_estimates_off_still_bills_the_input() {
    let stack = Stack::start_with(StackOptions {
        estimate_incomplete_streams: Some(false),
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("cancel-mid-off").await;
    leave_mid_stream(&stack, &key).await;

    let records = stack.published_exactly(1).await;
    let record = &records[0];
    assert_eq!(record["payload"]["status"], "client_cancelled", "{record}");
    assert!(qty(record, "input_tokens").unwrap() > 0, "{record}");
    assert!(record["payload"]["gross_nano"].as_i64().unwrap() > 0);
    assert_one_final(record);
    assert_eq!(
        cancelled_counts(&stack, 1).await,
        vec![("mid_stream".to_string(), "provider".to_string())]
    );
}
