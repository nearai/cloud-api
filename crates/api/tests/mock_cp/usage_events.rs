//! Usage records: what an admitted request publishes, keyed by its request id, and what
//! happens when the topic refuses a record.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::records::{fixture_cost, qty};
use crate::stack::Stack;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

/// The `Inference-Id` a response carries is the `request_id` of the usage record it bills, and
/// each request is its own record.
#[tokio::test]
async fn each_request_publishes_one_final_record_under_its_inference_id() {
    let stack = Stack::start().await;
    let (key, grant) = stack.tenant("events").await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    // Once the catalog is cached, a request costs the platform one admission call and the
    // write of its signatures; usage never goes to the platform over HTTP.
    let mark = stack.cp.mark().await;
    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200);
    stack
        .cp
        .assert_calls_since(
            mark,
            &[
                "POST /v1/admission/admit",
                "PUT /v1/internal/chat-signatures",
            ],
        )
        .await;
    let inference_id = response
        .header("inference-id")
        .to_str()
        .unwrap()
        .to_string();
    let records = stack.published_exactly(2).await;
    let record = records
        .iter()
        .find(|r| r["payload"]["request_id"] == inference_id.as_str())
        .expect("the record of the second request carries its Inference-Id");
    assert_ne!(
        records[0]["payload"]["request_id"],
        records[1]["payload"]["request_id"]
    );
    let header = &record["header"];
    assert_eq!(header["type"], "usage");
    assert_eq!(header["schema_version"], 3);
    assert_eq!(header["org_id"], grant.organization_id.to_string());
    assert_eq!(header["producer"]["service"], "cloud_api");
    let payload = &record["payload"];
    assert_eq!(payload["attempt"], 0);
    assert_eq!(payload["api_key_id"], grant.api_key_id.to_string());
    assert_eq!(payload["model_id"], MODEL);
    assert_eq!(payload["product"], "chat");
    assert_eq!(payload["status"], "ok");
    assert_eq!(payload["catalog_version"], 12);
    assert_eq!(payload["provider_id"], "fixture-provider-0");
    let admission = &payload["admission"];
    assert_eq!(admission["path"], "admitted");
    assert_eq!(admission["final"], true);
    assert_eq!(admission["billed_attempts"], json!([0]));
    assert_eq!(admission["est_micro"], 2_000);
    assert_eq!(admission["reserved_attempt"], Value::Null);
    // Copied verbatim from the admit answer.
    assert_eq!(
        admission["scopes"],
        serde_json::to_value(&grant.admitted().admission.scopes).unwrap()
    );
    assert!(qty(record, "input_tokens").unwrap() > 0);
    // The cost is the events crate's, at the price list of the candidate the record names.
    let (gross, cost) = fixture_cost(record);
    assert_eq!(payload["gross_nano"], gross);
    assert_eq!(admission["cost_micro"], cost);
    // A record carries no signature: those were written to the platform before the end.
    assert!(!records
        .iter()
        .any(|r| r.to_string().contains("signing_algo")));
}

#[tokio::test]
async fn a_record_the_topic_refuses_goes_to_the_spill_queue_and_the_request_succeeds() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("spilled").await;
    stack.usage.fail_next_usage.store(1, Ordering::SeqCst);

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let offered = stack.offered(1).await;
    for _ in 0..200 {
        if !stack.usage.spilled().is_empty() {
            break;
        }
        // sleep: poll interval of a bounded wait.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let spilled = stack.usage.spilled();
    assert_eq!(
        spilled.len(),
        1,
        "one attempt on the topic, then the spill queue"
    );
    // The spill queue gets the record's bytes unchanged.
    assert_eq!(
        crate::records::checked(&spilled[0]),
        offered[0],
        "the spilled record is the one the topic refused"
    );
    assert!(stack
        .usage
        .sent_to(services::usage_sink::Destination::Usage)
        .is_empty());
}

#[tokio::test]
async fn a_record_neither_the_topic_nor_the_spill_queue_takes_is_counted_and_the_request_goes_on() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("refused").await;
    stack.usage.down.store(true, Ordering::SeqCst);
    stack.usage.spill_down.store(true, Ordering::SeqCst);

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let mut counted = false;
    for _ in 0..200 {
        counted = stack.metrics.get_metrics().into_iter().any(|m| {
            m.name == services::usage_sink::METRIC_PUBLISH_EXHAUSTED
                && m.tags.contains(&"destination:usage".to_string())
        });
        if counted {
            break;
        }
        // sleep: poll interval of a bounded wait.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(counted, "the lost record is counted");
    // The signature was written before the response returned, whatever the topic did.
    let id = response.json::<Value>()["id"].as_str().unwrap().to_string();
    let read = stack
        .server
        .get(&format!("/v1/signature/{id}?signing_algo=ecdsa"))
        .add_header("Authorization", format!("Bearer {key}"))
        .await;
    assert_eq!(read.status_code(), 200, "{}", read.text());
}

/// The topic follows the admission tier: a `near` request goes to the priority topic.
#[tokio::test]
async fn a_near_request_publishes_to_the_priority_topic() {
    use crate::admit::AdmitAnswer;
    use cp_client::admit::Tier;
    use services::usage_sink::Destination;

    let stack = Stack::start().await;
    // A key the platform admits at the `near` tier only.
    let key = crate::cp::key("near");
    let grant = crate::cp::GrantFixture::tenant();
    let mut near = grant.admitted();
    near.tier = Tier::Near;
    stack
        .cp
        .admit_for(&key, AdmitAnswer::Allow(Box::new(near)))
        .await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    let records = stack.published_exactly(1).await;
    assert_eq!(records[0]["payload"]["admission"]["tier"], "near");
    assert_eq!(stack.usage.sent_to(Destination::UsagePriority).len(), 1);
    assert!(stack.usage.sent_to(Destination::Usage).is_empty());
}

/// The record names the route candidate it was priced at, never the pool's own provider
/// tier (the version 3 record has no field for it).
#[tokio::test]
async fn the_record_names_the_provider_of_the_candidate_it_is_priced_at() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("attribution").await;
    assert_eq!(stack.chat(&key, hello()).await.status_code(), 200);
    let records = stack.published_exactly(1).await;
    assert_eq!(records[0]["payload"]["provider_id"], "fixture-provider-0");
    assert!(!records[0].to_string().contains("served_provider"));
}

/// A Responses call is answered only once its usage round is confirmed by the publish
/// result: the response carries the `Inference-Id` of a record that reached the topic. Its
/// output is the new answer only, never the history the caller sent.
#[tokio::test]
async fn a_confirmed_responses_round_returns_its_answer_and_the_id_of_its_record() {
    let stack = Stack::start().await;
    let (key, _grant) = stack.tenant("responses-confirm").await;
    let response = stack
        .post(
            &key,
            "/v1/responses",
            json!({"model": MODEL, "stream": false, "max_output_tokens": 10, "input": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "earlier answer"},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "42"},
                {"role": "user", "content": "And now?"},
            ]}),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    let output = body["output"].as_array().unwrap();
    assert_eq!(output.len(), 1, "{body}");
    assert_eq!(output[0]["type"], "message");
    assert!(!body["output"].to_string().contains("earlier answer"));
    let inference_id = response
        .header("inference-id")
        .to_str()
        .unwrap()
        .to_string();
    let records = stack.published_exactly(1).await;
    assert_eq!(records[0]["payload"]["request_id"], inference_id.as_str());
}
