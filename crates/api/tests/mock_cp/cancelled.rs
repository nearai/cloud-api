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

fn assert_no_cancel_counted(stack: &Stack) {
    assert!(stack
        .metrics
        .get_metrics()
        .into_iter()
        .all(|m| m.name != METRIC_CANCELLED_BILLED));
}

/// The one final of a cancelled request: the request's own record, ended, billing every
/// attempt it names, so the reservation is released through it.
fn assert_one_final(record: &Value) {
    let admission = &record["payload"]["admission"];
    assert_eq!(admission["final"], true, "{record}");
    assert_eq!(admission["billed_attempts"], json!([0]), "{record}");
    assert!(admission["est_micro"].as_u64().unwrap() > 0, "{record}");
}

/// The client leaves while the platform is still answering the catalog read that precedes the
/// provider request. The catalog answers late, but validly: a request that was not stopped
/// would go on to the provider once it does. Returns the records published, after the wait
/// that proves nothing went on.
async fn leave_during_catalog_read(
    stack: &Stack,
    model: crate::cp::CatalogModelFixture,
    request: axum_test::TestRequest,
) -> Vec<Value> {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, ResponseTemplate};
    stack
        .cp
        .mount(
            Mock::given(method("GET"))
                .and(path("/v1/internal/catalog/model-lookup"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(model.json())
                        .set_delay(Duration::from_millis(300)),
                )
                .with_priority(1),
        )
        .await;
    let mut request = Box::pin(std::future::IntoFuture::into_future(request));
    let waiting = async {
        for _ in 0..500 {
            if !stack
                .cp
                .calls("GET", "/v1/internal/catalog/model-lookup")
                .await
                .is_empty()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the request never asked for the model");
    };
    tokio::select! {
        _ = &mut request => panic!("the catalog is held: the request cannot have answered"),
        _ = waiting => {}
    }
    drop(request);

    let records = stack.published_exactly(1).await;
    // The catalog has answered by now (the wait is longer than its delay): a request that
    // was not stopped would have reached the provider.
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(stack.published_exactly(1).await, records);
    crate::records::assert_not_billed(&records);
    assert_no_cancel_counted(stack);
    records
}

/// Nothing was sent to the provider, so the request stops and nothing is billed.
#[tokio::test]
async fn a_cancel_before_dispatch_is_not_billed_and_never_reaches_the_provider() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("cancel-predispatch").await;
    let model = crate::cp::CatalogModelFixture::listed(
        MODEL,
        crate::stack::QWEN_INPUT_COST,
        crate::stack::QWEN_OUTPUT_COST,
    );
    leave_during_catalog_read(&stack, model, stack.chat(&key, body(false))).await;
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
}

/// The same stop for an image request: four images are not generated for a client that left
/// before anything was sent to the provider, and nothing is billed.
#[tokio::test]
async fn an_image_cancel_before_dispatch_is_not_billed_and_never_reaches_the_provider() {
    const IMAGE: &str = "Qwen/Qwen-Image-2512";
    let model = crate::cp::CatalogModelFixture::listed(IMAGE, 0, 0);
    let stack = Stack::start_with(StackOptions {
        models: vec![model.clone()],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("cancel-predispatch-image").await;
    let request = stack.post(
        &key,
        "/v1/images/generations",
        json!({"model": IMAGE, "prompt": "A sunset over mountains", "n": 4,
               "response_format": "b64_json"}),
    );
    leave_during_catalog_read(&stack, model, request).await;
    assert!(
        stack
            .provider
            .tracing_calls()
            .iter()
            .all(|call| call.operation != "image_generation"),
        "the provider generated images for a client that had left"
    );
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

/// The provider fails without a byte after the client left: it charged nothing, so nothing is
/// billed, exactly as for the same failure with the client still there.
#[tokio::test]
async fn a_non_streaming_cancel_the_provider_fails_is_not_billed() {
    let (stack, gate) = held(|template| template.with_error_after_gate(provider_error())).await;
    let (key, _) = stack.tenant("cancel-fails").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(false))).await;

    let records = stack.published_exactly(1).await;
    crate::records::assert_not_billed(&records);
    assert_no_cancel_counted(&stack);
}

/// A streamed request cancelled before its first byte, which its provider then fails before
/// any byte: not billed.
#[tokio::test]
async fn a_pre_first_byte_cancel_the_provider_fails_is_not_billed() {
    let (stack, gate) = held(|template| template.with_error_after_gate(provider_error())).await;
    let (key, _) = stack.tenant("cancel-early").await;
    client_leaves(&stack, &gate, stack.chat(&key, body(true))).await;

    let records = stack.published_exactly(1).await;
    crate::records::assert_not_billed(&records);
    assert_no_cancel_counted(&stack);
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
    assert!(
        record["payload"]["gross_nano"].as_i64().unwrap() > 0,
        "{record}"
    );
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
