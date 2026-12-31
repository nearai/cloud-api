//! The fixtures of this tier against the contract's own types.
//!
//! Every body the mock platform serves is read here by the type production reads it with: the
//! events crate for admission answers and usage records, the DTOs of `cp_client` for the key
//! check, the catalog, signatures and the runtime configuration. What cloud-api publishes is
//! checked in the other direction, as the platform's consumers receive it (the topic's queue
//! delivery envelope, and the bare record on the spill queue).
//!
//! Where a decoder is strict (the v3 records) an unknown field fails. Where the DTOs are
//! tolerant on purpose, a fixture field they ignore is a field nothing tests: the key check is
//! proven field by field, the others are compared with what the adapter returns.
//!
//! The admission fixtures are checked in `admit.rs` (every contract fixture decodes and
//! round-trips through the events types), and every record the tier publishes is checked with
//! `records::checked` (JSON Schema and the strict decoder) as it is read.

use std::sync::Arc;

use cloud_platform_events::manifest::{self, DecodeError, Record};
use cloud_platform_events::v3::MAX_RECORD_BYTES;
use cp_client::catalog::CatalogModels;
use cp_client::runtime_config::RuntimeConfigDoc;
use cp_client::signature::ChatSignatureReads;
use cp_client::{with_caller_credential, CpClient, CpClientConfig, Grant};
use serde_json::{json, Value};
use services::attestation::models::{ChatSignature, SignatureOwner};
use services::attestation::ports::AttestationRepository;
use services::models::ports::ModelsRepository;
use uuid::Uuid;

use crate::admit::{allowed_for, route, AdmitAnswer};
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{
    key, signature_fixture, signature_miss_fixture, CatalogModelFixture, GrantFixture, MockCp,
    RUNTIME_CONFIG_CALL, SERVICE_TOKEN,
};
use crate::stack::Stack;

/// The largest integer a JSON number carries exactly (2^53 - 1), the bound the events manifest
/// puts on a version.
const MAX_SAFE: i64 = (1 << 53) - 1;

/// The queue service's message size limit, in bytes.
const QUEUE_MESSAGE_LIMIT: usize = 262_144;

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

fn client(cp: &MockCp) -> Arc<CpClient> {
    Arc::new(
        CpClient::new(
            &cp.uri(),
            Some(SERVICE_TOKEN.to_string()),
            &CpClientConfig::default(),
            None,
        )
        .expect("a client for the mock platform"),
    )
}

/// The body of `GET {path}` (or `POST` when `post`) as the mock platform serves it.
async fn served(cp: &MockCp, post: bool, path: &str, bearer: &str) -> reqwest::Response {
    let http = reqwest::Client::new();
    let url = format!("{}{path}", cp.uri());
    let request = if post { http.post(url) } else { http.get(url) };
    request
        .bearer_auth(bearer)
        .send()
        .await
        .expect("the mock answers")
}

/// The key check answers with exactly the fields `cp_client::Grant` reads. Its decoder holds
/// every field of the answer, so removing any one from the fixture must break the decode: a
/// field the fixture serves and the type ignores would be untested.
#[tokio::test]
async fn the_key_check_fixture_has_every_field_the_grant_reads_and_none_it_ignores() {
    let cp = MockCp::start().await;
    let api_key = key("contract");
    let grant = GrantFixture::tenant()
        .allowed_models(&["a-model"])
        .concurrent_limit(3);
    cp.grant(&api_key, &grant).await;
    let body: Value = served(&cp, true, "/v1/check_api_key", &api_key)
        .await
        .json()
        .await
        .unwrap();
    let decoded: Grant = serde_json::from_value(body.clone()).expect("the Grant decodes it");
    assert_eq!(decoded.organization_id, grant.organization_id.to_string());
    assert_eq!(decoded.allowed_models, Some(vec!["a-model".to_string()]));
    // The verdict travels in the status; the platform's `valid` flag is on the wire and is not
    // read. Any other field the type does not read is a fixture field nothing tests.
    let unread: Vec<&str> = body
        .as_object()
        .unwrap()
        .keys()
        .filter(|field| {
            let mut without = body.clone();
            without.as_object_mut().unwrap().remove(*field);
            serde_json::from_value::<Grant>(without).is_ok()
        })
        .map(String::as_str)
        .collect();
    assert_eq!(
        unread,
        ["valid"],
        "fixture fields the production type ignores"
    );
}

/// The catalog and model-access fixtures, read by the catalog adapter.
#[tokio::test]
async fn the_catalog_fixtures_are_read_by_the_production_adapter() {
    let cp = MockCp::start().await;
    let model = CatalogModelFixture::listed("contract/model", 1_500_000, 3_000_000)
        .alias("contract-alias")
        .output_modalities(&["text"]);
    cp.catalog(std::slice::from_ref(&model)).await;
    let caller = key("catalog");
    cp.model_access(&caller, true).await;
    let adapter = CatalogModels::new(
        client(&cp),
        std::time::Duration::from_secs(30),
        std::time::Duration::from_secs(60),
        None,
    );

    let listed = adapter
        .get_all_active_models()
        .await
        .expect("the list decodes");
    let expected = |read: &services::models::ModelWithPricing| {
        assert_eq!(read.id, model.id);
        assert_eq!(read.model_name, model.model_name);
        assert_eq!(read.input_cost_per_token, model.input_cost_per_token);
        assert_eq!(read.output_cost_per_token, model.output_cost_per_token);
        assert_eq!(read.aliases, model.aliases);
        assert_eq!(read.context_length, model.context_length);
        assert_eq!(read.output_modalities, model.output_modalities);
        assert_eq!(read.is_listed, model.is_listed);
        assert_eq!(read.provider_type, model.provider_type);
    };
    assert_eq!(listed.len(), 1);
    expected(&listed[0]);
    let by_alias = adapter
        .resolve_and_get_model("contract-alias")
        .await
        .expect("the lookup decodes")
        .expect("the alias resolves");
    expected(&by_alias);
    assert!(adapter.get_model_by_name("nobody").await.unwrap().is_none());
    let org = Uuid::new_v4();
    let has_access = with_caller_credential(caller, async {
        adapter.organization_has_model_access(org, model.id).await
    })
    .await
    .expect("the access answer decodes");
    assert!(has_access);
}

/// The signature fixtures: a stored row read back, a miss, a disconnect, and the write body
/// the production adapter sends being what the mock stores.
#[tokio::test]
async fn the_signature_fixtures_are_read_by_the_production_adapter() {
    let cp = MockCp::start().await;
    cp.accept_signature_writes().await;
    let caller = key("signature");
    let reads = ChatSignatureReads::new(client(&cp));
    let owner = SignatureOwner {
        gateway_profile: None,
        organization_id: Uuid::new_v4(),
        workspace_id: Uuid::new_v4(),
    };
    let signature = ChatSignature {
        text: "request-hash:response-hash".into(),
        signature: "0xabcdef".into(),
        signing_address: "0x0000000000000000000000000000000000000001".into(),
        signing_algo: "ecdsa".into(),
        signature_kind: Some(services::attestation::models::SignatureKind::Gateway),
    };
    // What the adapter writes is a body the mock reads as signature rows, and what it stored
    // is read back through the answer shape the platform serves.
    let read_back = with_caller_credential(caller.clone(), async {
        reads
            .add_chat_signatures(owner, "chat-contract", vec![signature.clone()])
            .await
            .expect("the write is accepted");
        reads.get_chat_signature("chat-contract", "ecdsa").await
    })
    .await
    .expect("a stored row decodes");
    assert_eq!(read_back.text, signature.text);
    assert_eq!(read_back.signing_address, signature.signing_address);
    assert_eq!(cp.stored_signatures().len(), 1);

    // The fixture of a hit, with each kind the platform writes.
    for (kind, expected) in [
        (
            "gateway",
            Some(services::attestation::models::SignatureKind::Gateway),
        ),
        (
            "provider_tee",
            Some(services::attestation::models::SignatureKind::ProviderTee),
        ),
    ] {
        let chat_id = format!("chat-{kind}");
        cp.signature_for(&chat_id, signature_fixture(kind)).await;
        let read =
            with_caller_credential(caller.clone(), reads.get_chat_signature(&chat_id, "ecdsa"))
                .await
                .expect("the hit fixture decodes");
        assert_eq!(read.signature_kind, expected);
    }
    // Misses: an unknown id, and the caller's own stream that ended with a disconnect.
    cp.signature_for("chat-miss", signature_miss_fixture(false))
        .await;
    cp.signature_for("chat-gone", signature_miss_fixture(true))
        .await;
    let miss = with_caller_credential(
        caller.clone(),
        reads.get_chat_signature("chat-miss", "ecdsa"),
    )
    .await
    .unwrap_err();
    let gone = with_caller_credential(caller, reads.get_chat_signature("chat-gone", "ecdsa"))
        .await
        .unwrap_err();
    assert!(matches!(
        miss,
        services::attestation::models::AttestationError::SignatureNotFound(_)
    ));
    assert!(matches!(
        gone,
        services::attestation::models::AttestationError::StreamDisconnected
    ));
}

/// The runtime-configuration fixture as the platform's route serves it: the production type
/// decodes the body, and the answer has the strong entity
/// tag and `no-store` the service requires.
#[tokio::test]
async fn the_runtime_configuration_fixture_is_the_served_document() {
    let cp = MockCp::start().await;
    let answer = served(&cp, false, "/v1/internal/runtime-config", SERVICE_TOKEN).await;
    assert_eq!(answer.status(), 200);
    let etag = answer.headers()["etag"].to_str().unwrap().to_string();
    assert!(
        etag.starts_with('"') && !etag.starts_with("W/"),
        "a strong tag: {etag}"
    );
    assert_eq!(answer.headers()["cache-control"], "no-store");
    assert_eq!(
        RUNTIME_CONFIG_CALL, "GET /v1/internal/runtime-config",
        "the path the service polls is the route the platform serves"
    );
    let doc: RuntimeConfigDoc = answer.json().await.expect("the production type decodes it");
    assert_eq!(doc.version, 1);
    for setting in ["attested_3p", "tinfoil_trust", "attested_3p_pins"] {
        assert!(doc.settings[setting].is_object(), "{setting} has an entry");
    }
    assert_eq!(doc.client.config_poll_secs, Some(300));
}

/// A document the production type cannot decode is not servable by the mock (a refused one
/// goes through `serve_refused`), so a drifted fixture fails where it is written.
#[tokio::test]
async fn the_mock_does_not_serve_a_runtime_configuration_the_production_type_cannot_decode() {
    let cp = MockCp::start().await;
    let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cp.runtime_config.serve(json!({"version": 2}))
    }))
    .expect_err("the mock refuses to serve it");
    let message = refusal
        .downcast_ref::<String>()
        .expect("a formatted panic message");
    assert!(message.contains("cannot decode"), "{message}");
}

/// The SNS delivery of a published record to a queue, as the queue receives it with raw
/// message delivery off: a `Notification` whose `Message` is the record text, escaped. The
/// publisher sets no subject and no message attributes, so the envelope has none.
fn queue_delivery(topic: &str, message: &str) -> String {
    json!({
        "Type": "Notification",
        "MessageId": Uuid::new_v4().to_string(),
        "TopicArn": format!("arn:aws:sns:us-east-1:123456789012:{topic}"),
        "Message": message,
        "Timestamp": "2026-01-01T00:00:00.000Z",
        "SignatureVersion": "1",
        "Signature": "c2lnbmF0dXJl",
        "SigningCertURL": "https://sns.us-east-1.amazonaws.com/SimpleNotificationService.pem",
        "UnsubscribeURL": "https://sns.us-east-1.amazonaws.com/?Action=Unsubscribe",
    })
    .to_string()
}

/// What a consumer of the topic's queue does: read the envelope, then decode its `Message`
/// with the events crate's strict decoder.
fn from_queue_delivery(delivery: &str) -> Result<Record, String> {
    let envelope: Value = serde_json::from_str(delivery).map_err(|e| e.to_string())?;
    if envelope["Type"] != "Notification" {
        return Err("not a notification".into());
    }
    let message = envelope["Message"].as_str().ok_or("no message")?;
    manifest::decode(message.as_bytes()).map_err(|e| format!("{e:?}"))
}

/// cloud-api publishes the bare record. A queue subscribed to the topic receives it inside the
/// delivery envelope, which the consumer unwraps; a consumer that decodes the delivery as a
/// record refuses it (it is not one); the spill queue holds the bare record. The worst-case
/// delivery of a record at the size limit fits the queue's message limit.
#[tokio::test]
async fn a_published_record_survives_the_queue_delivery_envelope_and_the_spill_queue_keeps_it_bare()
{
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("delivery").await;
    assert_eq!(stack.chat_once(&api_key, hello()).await.status_code(), 200);
    stack.published_exactly(1).await;
    let sent = stack.usage.sent.lock().unwrap().clone();
    assert_eq!(sent.len(), 1, "one usage record");
    for (destination, bare) in &sent {
        let direct = manifest::decode(bare.as_bytes()).expect("the published record decodes");
        let delivery = queue_delivery(destination.label(), bare);
        assert!(delivery.len() < QUEUE_MESSAGE_LIMIT);
        assert_eq!(
            from_queue_delivery(&delivery).expect("the unwrapped message decodes"),
            direct
        );
        assert!(
            matches!(
                manifest::decode(delivery.as_bytes()),
                Err(DecodeError::Type | DecodeError::Manifest(_) | DecodeError::TooLarge)
            ),
            "a delivery is not a record: a consumer must unwrap it"
        );
    }
    // The envelope grows a record by its escapes: at most the double of a record that is all
    // quotes, plus a fixed overhead. The limit holds with room for the overhead.
    let overhead = queue_delivery("usage_priority", "").len();
    assert!(
        2 * MAX_RECORD_BYTES + overhead < QUEUE_MESSAGE_LIMIT,
        "a record at the size limit, fully escaped, no longer fits a queue message"
    );

    // The spill queue takes the record bytes unchanged.
    stack
        .usage
        .down
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(stack.chat_once(&api_key, hello()).await.status_code(), 200);
    let spilled = loop_until_spilled(&stack).await;
    for bare in &spilled {
        assert!(matches!(
            manifest::decode(bare.as_bytes()),
            Ok(Record::Usage(_))
        ));
    }
}

/// The spilled bodies, once the refused publish has reached the spill queue (bounded).
async fn loop_until_spilled(stack: &Stack) -> Vec<String> {
    for _ in 0..200 {
        let spilled = stack.usage.spilled();
        if !spilled.is_empty() {
            return spilled;
        }
        // sleep: poll interval of a bounded wait.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("the refused record did not reach the spill queue");
}

/// A version past 2^53 - 1 cannot be written as a record: the events manifest refuses it, so
/// cloud-api builds no record for a request admitted at such a catalog version (not even the
/// `not_billed` replacement of its final), counts every failure, and the request itself is
/// still served. The largest value the manifest allows publishes. The producer rule is the
/// platform's to keep: it must serve a `catalog_version` in range.
#[tokio::test]
async fn a_catalog_version_past_the_json_safe_range_builds_no_record_and_the_request_is_served() {
    let stack = Stack::start().await;

    let at_the_bound = key("bound");
    let mut allowed = allowed_for(Uuid::new_v4(), Uuid::new_v4(), route(1));
    allowed.catalog_version = MAX_SAFE;
    stack
        .cp
        .admit_for(&at_the_bound, AdmitAnswer::Allow(Box::new(allowed.clone())))
        .await;
    assert_eq!(
        stack.chat_once(&at_the_bound, hello()).await.status_code(),
        200
    );
    let records = stack.published_exactly(1).await;
    assert_eq!(records[0]["payload"]["catalog_version"], MAX_SAFE);

    let past = key("past");
    allowed.catalog_version = MAX_SAFE + 1;
    stack
        .cp
        .admit_for(&past, AdmitAnswer::Allow(Box::new(allowed)))
        .await;
    assert_eq!(stack.chat_once(&past, hello()).await.status_code(), 200);
    stack.settled().await;
    assert_eq!(
        stack.published_exactly(1).await.len(),
        1,
        "no record was built for the version past the bound"
    );
    let failures: Vec<_> = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == services::usage_sink::METRIC_RECORD_INVALID)
        .map(|m| m.tags)
        .collect();
    assert!(
        failures
            .iter()
            .any(|tags| tags.contains(&"kind:manifest".to_string())
                && tags.contains(&"record:usage_final".to_string())),
        "the failure is counted to page: {failures:?}"
    );
}
