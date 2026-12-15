//! The publisher: settings, retries with the same bytes, the spill queue, the recorder's
//! plans, and the AWS clients against a local endpoint.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use cloud_platform_events::registry::{Tier, UsageStatus};
use uuid::Uuid;

use super::test_support::{facts, install_sink, test_config, usage_of, ORG};
use super::*;
use crate::metrics::capturing::CapturingMetricsService;
use crate::usage::{BillingIdentity, InferenceType, RecordUsageServiceRequest};

fn lookup(pairs: Vec<(&'static str, String)>) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.clone())
    }
}

fn settings() -> Vec<(&'static str, String)> {
    vec![
        ("USAGE_EVENTS_USAGE_TOPIC_ARN", "usage-topic".into()),
        (
            "USAGE_EVENTS_USAGE_PRIORITY_TOPIC_ARN",
            "priority-topic".into(),
        ),
        ("USAGE_EVENTS_TELEMETRY_TOPIC_ARN", "telemetry-topic".into()),
        ("USAGE_EVENTS_SPILL_QUEUE_URL", "spill-location".into()),
        (
            "USAGE_EVENTS_CREDENTIALS_URL",
            "http://127.0.0.1:9912".into(),
        ),
        ("USAGE_EVENTS_REGION", "us-east-1".into()),
        ("USAGE_EVENTS_ENV", "staging".into()),
        ("USAGE_EVENTS_HOST_ID", "api-1.internal".into()),
        ("USAGE_EVENTS_INSTANCE_ID", "api-1".into()),
        (
            "USAGE_EVENTS_BUILD",
            "0123456789abcdef0123456789abcdef01234567".into(),
        ),
        ("USAGE_EVENTS_DP", "dp1".into()),
    ]
}

fn with(
    mut pairs: Vec<(&'static str, String)>,
    name: &'static str,
    value: &str,
) -> Vec<(&'static str, String)> {
    pairs.retain(|(key, _)| *key != name);
    pairs.push((name, value.to_string()));
    pairs
}

#[test]
fn every_setting_is_required_and_named_and_attempts_default_to_five() {
    let config = UsageSinkConfig::from_lookup(lookup(settings())).unwrap();
    assert_eq!(config.max_attempts, 5);
    assert_eq!(config.topics.usage_priority, "priority-topic");
    assert_eq!(config.spill_queue_url, "spill-location");
    let config =
        UsageSinkConfig::from_lookup(lookup(with(settings(), "USAGE_EVENTS_MAX_ATTEMPTS", "3")))
            .unwrap();
    assert_eq!(config.max_attempts, 3);
    // The default drain covers one record's whole budget at the attempts in force.
    assert_eq!(config.drain, Duration::from_secs(50));
    let config =
        UsageSinkConfig::from_lookup(lookup(with(settings(), "USAGE_EVENTS_MAX_ATTEMPTS", "20")))
            .unwrap();
    assert_eq!(config.drain, Duration::from_secs(135));
    let config = UsageSinkConfig::from_lookup(lookup(settings())).unwrap();
    assert_eq!(config.drain, Duration::from_secs(60));

    let error = UsageSinkConfig::from_lookup(|_| None).unwrap_err();
    assert_eq!(error, format!("usage events need {}", REQUIRED.join(", ")));
    let mut pairs = settings();
    pairs.retain(|(name, _)| *name != "USAGE_EVENTS_SPILL_QUEUE_URL");
    assert_eq!(
        UsageSinkConfig::from_lookup(lookup(pairs)).unwrap_err(),
        "usage events need USAGE_EVENTS_SPILL_QUEUE_URL"
    );
    let error = UsageSinkConfig::from_lookup(lookup(with(
        settings(),
        "USAGE_EVENTS_MAX_ATTEMPTS",
        "secret-looking",
    )))
    .unwrap_err();
    assert!(error.contains("USAGE_EVENTS_MAX_ATTEMPTS"), "{error}");
    assert!(!error.contains("secret-looking"), "{error}");
    let error = UsageSinkConfig::from_lookup(lookup(with(
        settings(),
        "USAGE_EVENTS_BUILD",
        "secret-looking",
    )))
    .unwrap_err();
    assert_eq!(error, "USAGE_EVENTS_BUILD is not a valid producer value");
    let error = UsageSinkConfig::from_lookup(lookup(with(
        settings(),
        "USAGE_EVENTS_DP",
        "Secret-Looking",
    )))
    .unwrap_err();
    assert_eq!(error, "USAGE_EVENTS_DP is not a valid dp");
}

#[test]
fn the_clients_need_a_protected_credentials_endpoint() {
    for ok in [
        "http://127.0.0.1:9912",
        "http://localhost:9912",
        "http://[::1]:9912",
        "https://credentials.example",
    ] {
        assert!(
            UsageSinkConfig::from_lookup(lookup(with(
                settings(),
                "USAGE_EVENTS_CREDENTIALS_URL",
                ok
            )))
            .is_ok(),
            "{ok}"
        );
    }
    for bad in [
        "http://credentials.example",
        "http://10.0.0.5:9912",
        "ftp://127.0.0.1",
        "https://user:secret-value@credentials.example",
        "not a url",
    ] {
        let error = UsageSinkConfig::from_lookup(lookup(with(
            settings(),
            "USAGE_EVENTS_CREDENTIALS_URL",
            bad,
        )))
        .unwrap_err();
        assert!(error.contains("USAGE_EVENTS_CREDENTIALS_URL"), "{error}");
        assert!(!error.contains("secret-value"), "{error}");
    }
}

fn usage_built(body: &str) -> Built {
    Built {
        destination: Destination::Usage,
        body: Arc::from(body),
        request_id: Uuid::nil(),
        attempt: Some(0),
        org_id: Uuid::nil(),
        usage: true,
        is_final: true,
        bills: true,
    }
}

fn counted(metrics: &CapturingMetricsService, name: &str, tags: &[&str]) -> usize {
    metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == name && m.tags.iter().map(String::as_str).eq(tags.iter().copied()))
        .count()
}

#[tokio::test]
async fn a_retry_sends_the_same_bytes_until_the_topic_takes_them() {
    let installed = install_sink(5);
    installed.sink.fail_next.store(2, Ordering::SeqCst);
    installed
        .router
        .publish(&usage_built("record-bytes"))
        .await
        .unwrap();
    let offered = installed.sink.offered.lock().unwrap().clone();
    assert_eq!(offered.len(), 3);
    assert!(offered.iter().all(|(_, body)| body == "record-bytes"));
    assert!(installed.sink.spilled().is_empty());
    assert_eq!(
        counted(
            &installed.metrics,
            METRIC_PUBLISHED,
            &["result:published", "destination:usage"]
        ),
        1
    );
}

#[tokio::test]
async fn a_usage_record_its_topic_keeps_refusing_goes_to_the_spill_queue_unchanged() {
    let installed = install_sink(3);
    installed.sink.down.store(true, Ordering::SeqCst);
    installed
        .router
        .publish(&usage_built("record-bytes"))
        .await
        .expect("the spill queue took it");
    assert_eq!(installed.sink.attempts.load(Ordering::SeqCst), 3);
    assert_eq!(installed.sink.spilled(), vec!["record-bytes".to_string()]);
    assert_eq!(
        counted(
            &installed.metrics,
            METRIC_PUBLISHED,
            &["result:spilled", "destination:usage"]
        ),
        1
    );
}

#[tokio::test]
async fn a_publish_fails_only_when_the_topic_and_the_spill_queue_both_refuse() {
    let installed = install_sink(2);
    installed.sink.down.store(true, Ordering::SeqCst);
    installed.sink.spill_down.store(true, Ordering::SeqCst);
    assert!(installed
        .router
        .publish(&usage_built("record-bytes"))
        .await
        .is_err());
    assert_eq!(
        counted(
            &installed.metrics,
            METRIC_PUBLISH_EXHAUSTED,
            &["result:exhausted", "destination:usage"]
        ),
        1
    );
}

#[tokio::test]
async fn telemetry_is_never_spilled_and_never_fails_its_request() {
    let installed = install_sink(2);
    installed.sink.down.store(true, Ordering::SeqCst);
    let telemetry = Built {
        destination: Destination::Telemetry,
        usage: false,
        is_final: false,
        bills: false,
        ..usage_built("telemetry-bytes")
    };
    assert!(installed.router.publish(&telemetry).await.is_err());
    assert!(installed.sink.spilled().is_empty());
    assert!(installed.router.publish_all(&[telemetry]).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn a_topic_that_never_answers_spills_within_the_producer_retry() {
    let installed = install_sink(20);
    // Every send outlives its own bound, so each attempt times out.
    installed.sink.delay_ms.store(60_000, Ordering::SeqCst);
    let started = tokio::time::Instant::now();
    installed
        .router
        .publish(&usage_built("record-bytes"))
        .await
        .unwrap();
    assert!(started.elapsed() <= PRODUCER_RETRY + 2 * sink::SEND_TIMEOUT);
    assert_eq!(installed.sink.spilled(), vec!["record-bytes".to_string()]);
}

fn chat_request(org: Uuid) -> RecordUsageServiceRequest {
    RecordUsageServiceRequest {
        input_tokens: 10,
        output_tokens: 4,
        ..RecordUsageServiceRequest::base(
            BillingIdentity {
                organization_id: org,
                workspace_id: Uuid::new_v4(),
                api_key_id: Uuid::new_v4(),
                model_id: Uuid::new_v4(),
            },
            InferenceType::ChatCompletionStream,
        )
    }
}

fn ticket_of(installed: &super::test_support::Installed) -> UsageTicket {
    UsageTicket(RequestUsage::new(
        installed.router.clone(),
        facts(1, 0, Tier::Headroom),
    ))
}

#[tokio::test]
async fn with_no_destination_a_record_fails() {
    // No other test may install a destination meanwhile.
    let _guard = super::test_support::no_destination();
    assert!(record(chat_request(ORG), None, "org/model").await.is_err());
}

#[tokio::test]
async fn a_record_is_published_as_its_requests_final() {
    let installed = install_sink(1);
    let ticket = ticket_of(&installed);
    let mut watch = installed.router.watch(ticket.request_id());
    record(chat_request(ORG), Some(ticket), "org/model")
        .await
        .unwrap();
    let sent = installed.sink.sent_to(Destination::Usage);
    assert_eq!(sent.len(), 1);
    let record = usage_of(&sent[0]);
    assert_eq!(record.payload.status, UsageStatus::Ok);
    assert_eq!(record.payload.model_id, "org/model");
    assert!(record.payload.admission.is_final);
    assert_eq!(watch.wait(std::time::Duration::from_secs(1)).await, Ok(()));
}

#[tokio::test]
async fn a_record_without_an_admitted_request_or_for_another_org_fails() {
    let installed = install_sink(1);
    assert!(record(chat_request(ORG), None, "org/model").await.is_err());
    let ticket = ticket_of(&installed);
    assert!(
        record(chat_request(Uuid::new_v4()), Some(ticket), "org/model")
            .await
            .is_err()
    );
    assert!(installed.sink.sent_to(Destination::Usage).is_empty());
}

#[tokio::test]
async fn a_plan_executed_twice_sends_identical_bytes() {
    let installed = install_sink(1);
    let planned = plan(chat_request(ORG), Some(ticket_of(&installed)), "org/model")
        .await
        .unwrap();
    installed.sink.fail_next_usage.store(1, Ordering::SeqCst);
    installed.sink.spill_down.store(true, Ordering::SeqCst);
    assert!(execute(&planned).await.is_err());
    assert!(execute(&planned).await.is_ok());
    let offered: Vec<_> = installed
        .sink
        .offered
        .lock()
        .unwrap()
        .iter()
        .filter(|(to, _)| *to == Destination::Usage)
        .cloned()
        .collect();
    assert_eq!(offered.len(), 2);
    assert_eq!(offered[0], offered[1], "same bytes, emitted_at included");
}

#[tokio::test]
async fn a_deferral_dropped_unsent_still_publishes_the_usage() {
    let installed = install_sink(1);
    let ticket = ticket_of(&installed);
    let (result, deferral) =
        defer_usage(async { record(chat_request(ORG), Some(ticket), "org/model").await }).await;
    result.unwrap();
    assert!(installed.sink.sent().is_empty(), "held by the deferral");
    drop(deferral);
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
}

/// The caller is dropped after the record was kept but before the deferred work returned: the
/// kept record is still published.
#[tokio::test]
async fn a_deferral_whose_caller_is_dropped_before_it_returns_still_publishes_the_usage() {
    let installed = install_sink(1);
    let ticket = ticket_of(&installed);
    {
        let caller = defer_usage(async {
            let recorded = record(chat_request(ORG), Some(ticket), "org/model").await;
            std::future::pending::<()>().await;
            recorded
        });
        let _ = tokio::time::timeout(std::time::Duration::from_millis(10), caller).await;
    }
    crate::detached::join().await;
    let sent = installed.sink.sent_to(Destination::Usage);
    assert_eq!(sent.len(), 1);
    assert_eq!(
        usage_of(&sent[0]).payload.status,
        UsageStatus::Ok,
        "billed, not closed unbilled"
    );
}

#[tokio::test]
async fn a_cap_that_ends_a_record_is_counted_with_the_exhausted_publishes() {
    let installed = install_sink(1);
    count_unpublished("write_timeout");
    assert_eq!(
        counted(
            &installed.metrics,
            METRIC_PUBLISH_EXHAUSTED,
            &["result:write_timeout"]
        ),
        1
    );
}

// ---- the AWS clients, against a local endpoint ----

async fn credentials_endpoint() -> wiremock::MockServer {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("PUT"))
        .and(path("/latest/api/token"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string("token")
                .insert_header("x-aws-ec2-metadata-token-ttl-seconds", "21600"),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/"))
        .respond_with(ResponseTemplate::new(200).set_body_string("producer-role"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/producer-role"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"{"Code":"Success","AccessKeyId":"AKIAENDPOINTKEY","SecretAccessKey":"endpoint-secret","Token":"endpoint-token","Expiration":"2099-01-01T00:00:00Z"}"#,
        ))
        .mount(&server)
        .await;
    server
}

/// The authorization headers and bodies of the POSTs `server` received.
async fn posts(server: &wiremock::MockServer) -> Vec<(String, String)> {
    server
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|request| request.method.as_str() == "POST")
        .map(|request| {
            let authorization = request
                .headers
                .get("authorization")
                .map(|value| value.to_str().unwrap_or_default().to_string())
                .unwrap_or_default();
            (authorization, String::from_utf8(request.body).unwrap())
        })
        .collect()
}

/// One `PublishBatch` call: signed with the endpoint's credentials (never the environment's)
/// for the destination's topic, each entry's result read from the answer.
#[tokio::test]
async fn the_topic_client_signs_with_the_endpoint_credentials_and_reads_each_entry() {
    use wiremock::matchers::method;
    use wiremock::{Mock, ResponseTemplate};

    let server = credentials_endpoint().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"<PublishBatchResponse xmlns="http://sns.amazonaws.com/doc/2010-03-31/"><PublishBatchResult><Successful><member><Id>0</Id><MessageId>m-0</MessageId></member><member><Id>2</Id><MessageId>m-2</MessageId></member></Successful><Failed><member><Id>1</Id><Code>InternalError</Code><SenderFault>false</SenderFault></member></Failed></PublishBatchResult><ResponseMetadata><RequestId>r</RequestId></ResponseMetadata></PublishBatchResponse>"#,
        ))
        .mount(&server)
        .await;
    // SAFETY: tests run one per process under nextest, and this test only reads the
    // variables through the SDK it builds below.
    unsafe {
        std::env::set_var("AWS_ACCESS_KEY_ID", "AKIAENVIRONMENTKEY");
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "environment-secret");
        std::env::set_var("AWS_REGION", "eu-west-1");
    }
    let config = SnsSink::client_config(&server.uri(), "us-east-1").unwrap();
    let sink = SnsSink::with_config(
        config.to_builder().endpoint_url(server.uri()).build(),
        test_config(1).topics,
    );
    let bodies: Vec<Arc<str>> = vec![Arc::from("a"), Arc::from("b"), Arc::from("c")];
    let results = sink.send_batch(Destination::UsagePriority, &bodies).await;
    assert_eq!(results, vec![Ok(()), Err(SinkError), Ok(())]);

    let posts = posts(&server).await;
    assert_eq!(posts.len(), 1);
    let (authorization, body) = &posts[0];
    assert!(
        authorization.contains("Credential=AKIAENDPOINTKEY/"),
        "{authorization}"
    );
    assert!(authorization.contains("/us-east-1/sns/"), "{authorization}");
    assert!(body.contains("Action=PublishBatch"), "{body}");
    assert!(body.contains("TopicArn=usage-priority-topic"), "{body}");
}

#[tokio::test]
async fn the_spill_client_sends_the_record_unchanged_and_reads_its_entry() {
    use wiremock::matchers::method;
    use wiremock::{Mock, ResponseTemplate};

    let server = credentials_endpoint().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"{"Successful":[{"Id":"0","MessageId":"m-0","MD5OfMessageBody":"0cc175b9c0f1b6a831c399e269772661"}],"Failed":[]}"#,
        ))
        .mount(&server)
        .await;
    let spill = SqsSpill::connect(
        &format!("{}/000000000000/spill", server.uri()),
        &server.uri(),
        "us-east-1",
    )
    .unwrap()
    .with_endpoint(&server.uri());
    assert_eq!(spill.spill("{\"record\":1}").await, Ok(()));
    let posts = posts(&server).await;
    assert_eq!(posts.len(), 1);
    let (authorization, body) = &posts[0];
    assert!(authorization.contains("/us-east-1/sqs/"), "{authorization}");
    assert!(body.contains(r#"{\"record\":1}"#), "{body}");
}

/// The test endpoint is a test-and-development setting: a release build ignores it, and a
/// build that accepts it takes only an http or https URL.
#[test]
fn the_test_endpoint_is_accepted_only_where_the_build_allows_it() {
    let pairs = with(
        settings(),
        "USAGE_EVENTS_TEST_ENDPOINT_URL",
        "http://127.0.0.1:4566",
    );
    let config = UsageSinkConfig::from_lookup_in(lookup(pairs.clone()), true).unwrap();
    assert_eq!(
        config.test_endpoint_url.as_deref(),
        Some("http://127.0.0.1:4566")
    );
    let config = UsageSinkConfig::from_lookup_in(lookup(pairs), false).unwrap();
    assert_eq!(config.test_endpoint_url, None);
    let config = UsageSinkConfig::from_lookup_in(lookup(settings()), true).unwrap();
    assert_eq!(config.test_endpoint_url, None);

    let error = UsageSinkConfig::from_lookup_in(
        lookup(with(
            settings(),
            "USAGE_EVENTS_TEST_ENDPOINT_URL",
            "secret-looking",
        )),
        true,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "USAGE_EVENTS_TEST_ENDPOINT_URL is not an http or https URL"
    );
}

/// With the test endpoint set, the clients built from the settings send both the topic call and
/// the spill call to it, still signed with the credentials endpoint's keys.
#[tokio::test]
async fn the_clients_built_from_settings_send_to_the_test_endpoint() {
    use wiremock::matchers::{body_string_contains, header, method};
    use wiremock::{Mock, ResponseTemplate};

    let server = credentials_endpoint().await;
    Mock::given(method("POST"))
        .and(body_string_contains("Action=PublishBatch"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"<PublishBatchResponse xmlns="http://sns.amazonaws.com/doc/2010-03-31/"><PublishBatchResult><Successful><member><Id>0</Id><MessageId>m-0</MessageId></member></Successful><Failed/></PublishBatchResult><ResponseMetadata><RequestId>r</RequestId></ResponseMetadata></PublishBatchResponse>"#,
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(header("x-amz-target", "AmazonSQS.SendMessageBatch"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"{"Successful":[{"Id":"0","MessageId":"m-0","MD5OfMessageBody":"0cc175b9c0f1b6a831c399e269772661"}],"Failed":[]}"#,
        ))
        .mount(&server)
        .await;
    let pairs = with(settings(), "USAGE_EVENTS_CREDENTIALS_URL", &server.uri());
    let pairs = with(pairs, "USAGE_EVENTS_TEST_ENDPOINT_URL", &server.uri());
    let config = UsageSinkConfig::from_lookup_in(lookup(pairs), true).unwrap();
    let (sink, spill) = config.connect_clients().unwrap();

    let bodies: Vec<Arc<str>> = vec![Arc::from("a")];
    assert_eq!(
        sink.send_batch(Destination::Usage, &bodies).await,
        vec![Ok(())]
    );
    assert_eq!(spill.spill("{\"record\":1}").await, Ok(()));
    let posts = posts(&server).await;
    assert_eq!(posts.len(), 2, "{posts:?}");
    assert!(posts[0].1.contains("Action=PublishBatch"), "{}", posts[0].1);
    assert!(posts[1].1.contains(r#"{\"record\":1}"#), "{}", posts[1].1);
}

// ---- chat signatures: written, never carried ----

use crate::attestation::ports::AttestationRepository;
use crate::attestation::{AttestationError, ChatSignature, SignatureOwner};

/// The platform's signature API: stores what it is given, or refuses every write with
/// the error kind of `down`.
#[derive(Default)]
struct HeldSignatures(
    std::sync::Mutex<Vec<(String, ChatSignature)>>,
    Option<&'static str>,
);

impl HeldSignatures {
    fn down(kind: &'static str) -> Self {
        Self(Default::default(), Some(kind))
    }
}

#[async_trait::async_trait]
impl AttestationRepository for HeldSignatures {
    async fn add_chat_signature(
        &self,
        _: SignatureOwner,
        chat_id: &str,
        signature: ChatSignature,
    ) -> Result<(), AttestationError> {
        if let Some(kind) = self.1 {
            return Err(AttestationError::InternalError(kind.to_string()));
        }
        self.0
            .lock()
            .unwrap()
            .push((chat_id.to_string(), signature));
        Ok(())
    }
    async fn get_chat_signature(
        &self,
        _: &str,
        _: &str,
    ) -> Result<ChatSignature, AttestationError> {
        Err(AttestationError::InternalError("none".into()))
    }
}

fn provider_signature() -> ChatSignature {
    ChatSignature {
        text: format!("Qwen/Qwen3-30B:{}:{}", "a".repeat(64), "b".repeat(64)),
        signature: format!("0x{}", "c".repeat(130)),
        signing_address: format!("0x{}", "d".repeat(40)),
        signing_algo: "ecdsa".to_string(),
        signature_kind: Some(crate::attestation::SignatureKind::ProviderTee),
    }
}

fn owner() -> SignatureOwner {
    SignatureOwner {
        gateway_profile: None,
        organization_id: ORG,
        workspace_id: Uuid::new_v4(),
    }
}

#[tokio::test]
async fn a_signature_is_normalised_before_the_platform_write() {
    type Edit = fn(&mut ChatSignature);
    let upper: Edit = |s| s.signing_algo = "ECDSA".to_string();
    let unknown: Edit = |s| s.signing_algo = "rsa".to_string();
    let control: Edit = |s| s.signature = "0xab\ncd".to_string();
    let other_address: Edit = |s| s.signing_address = "e".repeat(64);
    let plain: Edit = |_| {};
    // (case, signatures as (algo, edit), algorithms the platform is sent, in order)
    type Case<'a> = (&'a str, Vec<(&'a str, Edit)>, Vec<&'a str>);
    let cases: Vec<Case> = vec![
        (
            "a mixed-case algorithm is lowercased",
            vec![("ecdsa", upper)],
            vec!["ecdsa"],
        ),
        (
            "an unknown algorithm is not sent",
            vec![("ecdsa", unknown)],
            vec![],
        ),
        (
            "a control character is not sent",
            vec![("ed25519", control)],
            vec![],
        ),
        (
            "the first of a repeated algorithm is kept",
            vec![("ecdsa", plain), ("ECDSA", other_address)],
            vec!["ecdsa"],
        ),
        (
            "the valid ones are sent beside an invalid one",
            vec![("ed25519", plain), ("ecdsa", control)],
            vec!["ed25519"],
        ),
    ];
    for (name, signatures, expected) in cases {
        let _installed = install_sink(5);
        let inner = Arc::new(HeldSignatures::default());
        let repository = SignatureQueueRepository::new(inner.clone());
        let signatures = signatures
            .into_iter()
            .map(|(algo, edit)| {
                let mut signature = provider_signature();
                signature.signing_algo = algo.to_string();
                edit(&mut signature);
                signature
            })
            .collect();
        repository
            .add_chat_signatures(owner(), "chat-n", signatures)
            .await
            .unwrap();
        let stored: Vec<String> = inner
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|(_, signature)| signature.signing_algo.clone())
            .collect();
        assert_eq!(stored, expected, "{name}");
    }
}

fn pq_signature(algo: &str, bytes: usize) -> ChatSignature {
    let address = "a".repeat(128);
    let text = serde_json::to_string(&(
        "nearai-e2ee-receipt-v1",
        algo,
        &address,
        "b".repeat(128),
        "c".repeat(32),
        "/v1/chat/completions",
        "model-α",
        true,
        "success",
        "d".repeat(128),
        "e".repeat(128),
    ))
    .unwrap();

    ChatSignature {
        text,
        signing_algo: algo.into(),
        signing_address: address,
        signature: "ab".repeat(bytes),
        signature_kind: Some(crate::attestation::SignatureKind::ProviderTee),
    }
}

#[tokio::test]
async fn pq_signatures_preserve_the_signed_bytes_and_reject_invalid_rows() {
    for (algo, bytes) in [("ml-dsa-65", 3309), ("ml-dsa-87", 4627)] {
        let installed = install_sink(5);
        let inner = Arc::new(HeldSignatures::default());
        let repository = SignatureQueueRepository::new(inner.clone());
        let valid = pq_signature(algo, bytes);
        let mut wrong_signer = valid.clone();
        wrong_signer.signing_address = "f".repeat(128);
        let mut wrong_algo = valid.clone();
        wrong_algo.text = wrong_algo.text.replace(algo, "other");
        let mut wrong_kind = valid.clone();
        wrong_kind.signature_kind = Some(crate::attestation::SignatureKind::Gateway);
        let mut bad_digest = valid.clone();
        bad_digest.text = bad_digest.text.replace(&"d".repeat(128), "bad");

        let batch = vec![
            pq_signature(algo, bytes - 1),
            pq_signature(algo, bytes + 1),
            wrong_signer,
            wrong_algo,
            wrong_kind,
            bad_digest,
            valid.clone(),
            valid.clone(),
        ];
        repository
            .add_chat_signatures(owner(), "chat-pq", batch)
            .await
            .unwrap();

        let stored = inner.0.lock().unwrap();
        assert_eq!(stored.len(), 1);
        let (_, receipt) = &stored[0];
        assert_eq!(receipt.signing_algo, algo);
        assert_eq!(receipt.signing_address, valid.signing_address);
        assert_eq!(receipt.text, valid.text);
        assert_eq!(receipt.signature, valid.signature);
        assert_eq!(receipt.signature_kind, valid.signature_kind);
        assert_eq!(write_outcomes(&installed).len(), 1);
    }
}

fn write_outcomes(installed: &super::test_support::Installed) -> Vec<Vec<String>> {
    installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == signatures::METRIC_SIGNATURE_WRITE_OUTCOME)
        .map(|m| m.tags)
        .collect()
}

/// Fails the first `failures` writes with `kind`, then stores; counts the attempts.
struct Flaky {
    kind: &'static str,
    failures: usize,
    attempts: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl AttestationRepository for Flaky {
    async fn add_chat_signature(
        &self,
        _: SignatureOwner,
        _: &str,
        _: ChatSignature,
    ) -> Result<(), AttestationError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
        if attempt < self.failures {
            return Err(AttestationError::InternalError(self.kind.to_string()));
        }
        Ok(())
    }
    async fn get_chat_signature(
        &self,
        _: &str,
        _: &str,
    ) -> Result<ChatSignature, AttestationError> {
        Err(AttestationError::InternalError("none".into()))
    }
}

#[tokio::test]
async fn a_pq_signature_failure_is_reported_after_bounded_retries() {
    for (bytes, failures, attempts, ok) in
        [(3308, 0, 0, false), (3309, 1, 2, true), (3309, 2, 2, false)]
    {
        let _installed = install_sink(1);
        let inner = Arc::new(Flaky {
            kind: "timeout",
            failures,
            attempts: Default::default(),
        });
        let repository = SignatureQueueRepository::new(inner.clone());

        let result = repository
            .add_chat_signature(owner(), "chat-pq", pq_signature("ml-dsa-65", bytes))
            .await;

        assert_eq!(result.is_ok(), ok);
        assert_eq!(inner.attempts.load(Ordering::SeqCst), attempts);
    }
}

/// A failed write is tried once more, except when another attempt cannot help.
#[tokio::test]
async fn a_failed_signature_write_is_retried_once_unless_it_cannot_help() {
    for (kind, failures, attempts, outcome) in [
        ("status", 1, 2, "outcome:ok"),
        ("timeout", 5, 2, "outcome:failed"),
        ("breaker_open", 5, 1, "outcome:failed"),
        ("refused", 5, 1, "outcome:failed"),
        ("no_credential", 5, 1, "outcome:failed"),
    ] {
        let installed = install_sink(1);
        let inner = Arc::new(Flaky {
            kind,
            failures,
            attempts: Default::default(),
        });
        SignatureQueueRepository::new(inner.clone())
            .add_chat_signatures(owner(), "chat-r", vec![provider_signature()])
            .await
            .unwrap();
        assert_eq!(inner.attempts.load(Ordering::SeqCst), attempts, "{kind}");
        assert_eq!(write_outcomes(&installed)[0][0], outcome, "{kind}");
    }
}

#[tokio::test]
async fn a_signature_is_written_and_no_usage_record_carries_one() {
    let installed = install_sink(1);
    let inner = Arc::new(HeldSignatures::default());
    let repository = SignatureQueueRepository::new(inner.clone());
    repository
        .add_chat_signatures(owner(), "chat-p", vec![provider_signature()])
        .await
        .unwrap();
    assert_eq!(inner.0.lock().unwrap().len(), 1);
    assert_eq!(write_outcomes(&installed), vec![vec!["outcome:ok"]]);
    let mut request = chat_request(ORG);
    request.provider_request_id = Some("chat-p".into());
    record(request, Some(ticket_of(&installed)), "org/model")
        .await
        .unwrap();
    let sent = installed.sink.sent_to(Destination::Usage);
    assert!(!sent[0].contains("signature"));
    assert!(!sent[0].contains("chat-p"));
}

#[tokio::test]
async fn a_failed_write_is_counted_failed_by_kind_and_the_request_goes_on() {
    for (reported, kind) in [
        ("timeout", "timeout"),
        ("breaker_open", "breaker_open"),
        ("no_caller_credential", "no_credential"),
        ("refused", "refused"),
        ("status", "server_error"),
    ] {
        let installed = install_sink(1);
        let repository = SignatureQueueRepository::new(Arc::new(HeldSignatures::down(reported)));
        repository
            .add_chat_signatures(owner(), "chat-f", vec![provider_signature()])
            .await
            .expect("a failed write never fails the request");
        assert_eq!(
            write_outcomes(&installed),
            vec![vec!["outcome:failed".to_string(), format!("kind:{kind}")]],
            "{reported}"
        );
        assert_eq!(
            counted(
                &installed.metrics,
                signatures::METRIC_SIGNATURE_DROPPED,
                &["kind:no_carry"]
            ),
            1
        );
    }
}

#[tokio::test]
async fn a_direct_write_is_counted_and_its_failure_is_returned() {
    let installed = install_sink(1);
    let down = SignatureQueueRepository::new(Arc::new(HeldSignatures::down("breaker_open")));
    let failed = store_signatures_directly(down.add_chat_signatures(
        owner(),
        "resp_y",
        vec![provider_signature()],
    ))
    .await;
    assert!(failed.is_err());
    assert_eq!(
        write_outcomes(&installed),
        vec![vec!["outcome:failed", "kind:breaker_open"]]
    );
}

#[tokio::test]
async fn a_deferred_record_leaves_in_the_background_while_its_route_is_still_signing() {
    let installed = install_sink(1);
    let ticket = expect_signature(ORG, "chat-s").expect("a destination is installed");
    let mut request = chat_request(ORG);
    request.provider_request_id = Some("chat-s".into());
    let usage_ticket = ticket_of(&installed);
    let (result, deferral) =
        defer_usage(async { record(request, Some(usage_ticket), "org/model").await }).await;
    result.unwrap();
    installed.sink.delay_ms.store(200, Ordering::SeqCst);
    let started = std::time::Instant::now();
    deferral.send_unless_signing().await.unwrap();
    assert!(started.elapsed() < std::time::Duration::from_millis(150));
    drop(ticket);
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
}

#[test]
fn a_failed_write_is_labelled_from_a_fixed_set() {
    use signatures::failure_kind_of;
    let internal = |kind: &str| AttestationError::InternalError(kind.to_string());
    assert_eq!(failure_kind_of(&internal("refused")), "refused");
    assert_eq!(failure_kind_of(&AttestationError::OwnerConflict), "refused");
    assert_eq!(failure_kind_of(&internal("status")), "server_error");
    assert_eq!(
        failure_kind_of(&internal("a value with an id in it")),
        "server_error"
    );
}

/// A route limit fires while the topic is still being retried (as a stream's 30 s usage cap
/// does): the waiter stops, the publish goes on to the spill queue, and the request has
/// exactly one final.
#[tokio::test(start_paused = true)]
async fn a_route_limit_stops_the_wait_not_the_publish() {
    let installed = install_sink(5);
    // Every topic send outlives its bound, so the topic phase takes the whole retry budget.
    installed.sink.delay_ms.store(60_000, Ordering::SeqCst);
    let waited = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        record(chat_request(ORG), Some(ticket_of(&installed)), "org/model"),
    )
    .await;
    assert!(waited.is_err(), "the route stopped waiting");
    crate::detached::join().await;
    let spilled = installed.sink.spilled();
    let finals: Vec<_> = spilled
        .iter()
        .map(|body| usage_of(body))
        .filter(|record| record.payload.admission.is_final)
        .collect();
    assert_eq!(finals.len(), 1, "one final, spilled");
    assert_eq!(finals[0].payload.status, UsageStatus::Ok);
}

/// The handler is dropped (the client went away) after its usage closed the request: the
/// final is still published.
#[tokio::test]
async fn a_dropped_handler_still_publishes_its_final() {
    let installed = install_sink(1);
    installed.sink.delay_ms.store(100, Ordering::SeqCst);
    {
        let handler = record(chat_request(ORG), Some(ticket_of(&installed)), "org/model");
        // Polled until the record is taken and its publish started, then dropped.
        let _ = tokio::time::timeout(std::time::Duration::from_millis(10), handler).await;
    }
    crate::detached::join().await;
    let sent = installed.sink.sent_to(Destination::Usage);
    assert_eq!(sent.len(), 1);
    assert!(usage_of(&sent[0]).payload.admission.is_final);
}

/// A route that records before its response waits 5 s for a plan it executes once: with the
/// topic hung (11 s per send) and the spill queue refusing once, the publish still gets its
/// whole budget on its own task, and the request ends with exactly one final, spilled.
#[tokio::test(start_paused = true)]
async fn a_pre_response_wait_never_shortens_the_publish_budget() {
    let installed = install_sink(5);
    installed.sink.delay_ms.store(11_000, Ordering::SeqCst);
    installed.sink.spill_fail_next.store(1, Ordering::SeqCst);
    let planned = plan(chat_request(ORG), Some(ticket_of(&installed)), "org/model")
        .await
        .unwrap();
    let waited = tokio::time::timeout(std::time::Duration::from_secs(5), execute(&planned)).await;
    assert!(waited.is_err(), "the route stopped waiting at its limit");
    crate::detached::join().await;
    let finals: Vec<_> = installed
        .sink
        .spilled()
        .iter()
        .map(|body| usage_of(body))
        .filter(|record| record.payload.admission.is_final)
        .collect();
    assert_eq!(finals.len(), 1, "one final, spilled after one refusal");
    assert!(installed.sink.sent_to(Destination::Usage).is_empty());
}

#[tokio::test]
async fn the_publishes_in_flight_are_recorded_without_labels() {
    let installed = install_sink(1);
    installed
        .router
        .publish_all(&[usage_built("record-bytes")])
        .await
        .unwrap();
    let recorded: Vec<_> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_PUBLISHES_IN_FLIGHT)
        .collect();
    assert_eq!(recorded.len(), 2, "as the publish starts and as it ends");
    assert!(recorded.iter().all(|m| m.tags.is_empty()));
}

#[tokio::test]
async fn a_caller_dropped_during_the_release_publish_still_has_its_record_published_once() {
    let installed = install_sink(5);
    let ticket = ticket_of(&installed);
    let (result, deferral) =
        defer_usage(async { record(chat_request(ORG), Some(ticket), "org/model").await }).await;
    result.unwrap();
    // The publish is still in flight when the caller leaves.
    installed.sink.delay_ms.store(200, Ordering::SeqCst);
    let left = tokio::time::timeout(std::time::Duration::from_millis(50), deferral.release()).await;
    assert!(left.is_err(), "the caller left during the publish");
    crate::detached::join().await;
    assert_eq!(
        installed.sink.sent_to(Destination::Usage).len(),
        1,
        "published once"
    );
}

#[tokio::test]
async fn a_nested_deferral_released_into_an_outer_one_is_sent_once() {
    let installed = install_sink(5);
    let ticket = ticket_of(&installed);
    let ((), outer) = defer_usage(async {
        let (result, inner) =
            defer_usage(async { record(chat_request(ORG), Some(ticket), "org/model").await }).await;
        result.unwrap();
        assert!(
            installed.sink.sent().is_empty(),
            "kept by the inner deferral"
        );
        inner.release().await.unwrap();
        assert!(
            installed.sink.sent().is_empty(),
            "kept by the outer deferral"
        );
    })
    .await;
    outer.send_unless_signing().await.unwrap();
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
}

#[tokio::test]
async fn a_task_that_panics_before_release_with_a_ticket_held_publishes_once() {
    let installed = install_sink(5);
    let ticket = ticket_of(&installed);
    let signing = expect_signature(ORG, "chat-panic").expect("a queue is installed");
    let task = tokio::spawn(async move {
        let _signing = signing;
        let (result, _deferral) =
            defer_usage(async { record(chat_request(ORG), Some(ticket), "org/model").await }).await;
        result.unwrap();
        panic!("the route failed before releasing the record");
    });
    assert!(task.await.is_err());
    crate::detached::join().await;
    assert_eq!(installed.sink.sent_to(Destination::Usage).len(), 1);
}
