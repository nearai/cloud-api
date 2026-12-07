use std::sync::Arc;

use uuid::Uuid;

use super::test_support::install_sink;
use super::*;
use crate::metrics::capturing::CapturingMetricsService;

fn lookup(pairs: Vec<(&'static str, String)>) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.clone())
    }
}

fn queue_settings() -> Vec<(&'static str, String)> {
    vec![
        ("USAGE_SQS_QUEUE_URL", "queue-location".into()),
        ("USAGE_SQS_CREDENTIALS_URL", "http://127.0.0.1:9912".into()),
        ("USAGE_SQS_REGION", "us-east-1".into()),
    ]
}

#[test]
fn the_queue_settings_are_required_and_attempts_default_to_five() {
    let config = UsageSinkConfig::from_lookup(lookup(queue_settings())).unwrap();
    assert_eq!(config.max_attempts, 5);
    assert_eq!(config.region, "us-east-1");
    let mut pairs = queue_settings();
    pairs.push(("USAGE_SQS_MAX_ATTEMPTS", "3".into()));
    assert_eq!(
        UsageSinkConfig::from_lookup(lookup(pairs))
            .unwrap()
            .max_attempts,
        3
    );

    // Every missing setting is named, and nothing else.
    assert_eq!(
        UsageSinkConfig::from_lookup(|_| None).unwrap_err(),
        "usage queue needs USAGE_SQS_QUEUE_URL, USAGE_SQS_CREDENTIALS_URL, USAGE_SQS_REGION"
    );
    let mut pairs = queue_settings();
    pairs.retain(|(name, _)| *name != "USAGE_SQS_REGION");
    assert_eq!(
        UsageSinkConfig::from_lookup(lookup(pairs)).unwrap_err(),
        "usage queue needs USAGE_SQS_REGION"
    );
    let mut pairs = queue_settings();
    pairs.push(("USAGE_SQS_MAX_ATTEMPTS", "secret-looking".into()));
    let error = UsageSinkConfig::from_lookup(lookup(pairs)).unwrap_err();
    assert!(error.contains("USAGE_SQS_MAX_ATTEMPTS"), "{error}");
    assert!(!error.contains("secret-looking"), "{error}");
}

/// The canonical model name the tests' records are published under.
const MODEL: &str = "canonical-model";

async fn record(
    usage: &dyn crate::usage::UsageServiceTrait,
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
) -> Result<(), crate::usage::UsageError> {
    super::record(usage, request, minted, MODEL).await
}

async fn record_with_attempts(
    usage: &dyn crate::usage::UsageServiceTrait,
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    cap: Option<u32>,
) -> Result<(), crate::usage::UsageError> {
    super::record_with_attempts(usage, request, minted, MODEL, cap).await
}

async fn plan(
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
) -> Result<Plan, crate::usage::UsageError> {
    super::plan(request, minted, MODEL).await
}

#[test]
fn nothing_is_minted_until_a_queue_is_installed() {
    let _guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    uninstall();
    assert!(mint().is_none());
    assert!(installed().is_none());
    install_from_config(
        super::test_support::test_config(1),
        Arc::new(MemorySink::default()),
        Arc::new(CapturingMetricsService::new()),
    );
    assert!(mint().is_some());
    uninstall();
}

// ---- messages and recording ----

use crate::usage::{
    CacheWriteBilling, InferenceType, ProviderAttribution, RecordUsageServiceRequest,
    ServedProviderTier, ServedProviderType, StopReason, TextServiceTier,
};
use cloud_platform_events as ev;
use jiff::Timestamp;
use std::sync::atomic::Ordering;

fn base(kind: InferenceType) -> RecordUsageServiceRequest {
    RecordUsageServiceRequest {
        budget_id: None,
        ..RecordUsageServiceRequest::base(
            crate::usage::BillingIdentity {
                organization_id: Uuid::new_v4(),
                workspace_id: Uuid::new_v4(),
                api_key_id: Uuid::new_v4(),
                model_id: Uuid::new_v4(),
            },
            kind,
        )
    }
}

fn parsed(body: &str) -> ev::UsageEnvelopeV2 {
    match ev::parse_message(body.as_bytes()).expect("the message parses") {
        ev::ParsedMessage::UsageV2(envelope) => envelope,
        other => panic!("not a version 2 message: {other:?}"),
    }
}

#[test]
fn a_chat_message_carries_every_pricing_input() {
    let mut request = base(InferenceType::ChatCompletionStream);
    request.input_tokens = 120;
    request.output_tokens = 30;
    request.cache_read_tokens = 40;
    request.cache_write = Some(CacheWriteBilling {
        tokens: 10,
        cost_per_token: 7,
    });
    request.profiled_cache_write_tokens = 5;
    request.requested_service_tier = Some(TextServiceTier::Flex);
    request.provider_service_tier = Some("fast".to_string());
    request.stop_reason = Some(StopReason::Other("provider text".to_string()));
    request.ttft_ms = Some(12);
    request.avg_itl_ms = Some(1.5);
    request.provider_request_id = Some("upstream-id".to_string());
    request.provider_attribution = ProviderAttribution {
        served_provider_tier: Some(ServedProviderTier::Attested3p),
        served_provider_type: Some(ServedProviderType::Chutes),
        served_via_fallback: true,
    };
    let id = Uuid::new_v4();
    let at = Timestamp::now();
    let body = build_envelope(&request, "canonical-model", id, at, Vec::new()).unwrap();
    // Nothing but the envelope's own time is carried, and no provider text.
    assert!(!body.contains("provider text") && !body.contains("created_at"));
    let message = parsed(&body);
    assert_eq!(message.producer, ev::Producer::CloudApi);
    assert_eq!(message.emitted_at, at);
    let usage = message.usage;
    assert_eq!(usage.inference_id, id.to_string());
    assert_eq!(usage.model_id, request.model_id.to_string());
    assert_eq!(usage.organization_id, request.organization_id.to_string());
    assert_eq!(usage.workspace_id, request.workspace_id.to_string());
    assert_eq!(usage.api_key_id, request.api_key_id.to_string());
    assert_eq!(
        usage.inference_type,
        ev::InferenceType::ChatCompletionStream
    );
    assert_eq!(usage.discount_to_user, None);
    let ev::RecordUsageApiRequestV2::ChatCompletion {
        model,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write,
        profiled_cache_write_tokens,
        requested_service_tier,
        provider_service_tier,
        stop_reason,
        ttft_ms,
        avg_itl_ms,
        id: upstream,
        provider_attribution,
    } = usage.usage
    else {
        panic!("chat payload");
    };
    assert_eq!(model, "canonical-model");
    assert_eq!(
        (input_tokens, output_tokens, cache_read_tokens),
        (Some(120), Some(30), Some(40))
    );
    assert_eq!(
        cache_write,
        Some(ev::CacheWrite {
            tokens: 10,
            cost_per_token_nano: 7
        })
    );
    assert_eq!(profiled_cache_write_tokens, Some(5));
    assert_eq!(requested_service_tier, Some(ev::RequestedServiceTier::Flex));
    assert_eq!(
        provider_service_tier,
        Some(ev::ProviderServiceTier::Priority)
    );
    assert_eq!(stop_reason, Some(ev::StopReason::Other));
    assert_eq!((ttft_ms, avg_itl_ms), (Some(12), Some(1.5)));
    assert_eq!(upstream.as_deref(), Some("upstream-id"));
    assert_eq!(
        provider_attribution.served_provider_tier,
        Some(ev::ServedProviderTier::Attested3p)
    );
    assert_eq!(
        provider_attribution.served_provider_type,
        Some(ev::ServedProviderType::Chutes)
    );
    assert!(provider_attribution.served_via_fallback);
}

#[test]
fn zero_token_chat_and_missing_ids_are_still_messages() {
    let request = base(InferenceType::ChatCompletion);
    let body = build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now(), Vec::new()).unwrap();
    let ev::RecordUsageApiRequestV2::ChatCompletion {
        input_tokens,
        output_tokens,
        id,
        cache_write,
        provider_service_tier,
        ..
    } = parsed(&body).usage.usage
    else {
        panic!("chat payload");
    };
    assert_eq!((input_tokens, output_tokens), (Some(0), Some(0)));
    assert_eq!((id, cache_write, provider_service_tier), (None, None, None));
}

#[test]
fn provider_tiers_are_reduced_the_way_pricing_reads_them() {
    for (reported, expected) in [
        ("default", ev::ProviderServiceTier::Default),
        ("flex", ev::ProviderServiceTier::Flex),
        ("priority", ev::ProviderServiceTier::Priority),
        ("fast", ev::ProviderServiceTier::Priority),
        ("scale", ev::ProviderServiceTier::Unknown),
        ("", ev::ProviderServiceTier::Unknown),
    ] {
        let mut request = base(InferenceType::ChatCompletion);
        request.provider_service_tier = Some(reported.to_string());
        let body =
            build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now(), Vec::new()).unwrap();
        assert!(!body.contains("scale"));
        let ev::RecordUsageApiRequestV2::ChatCompletion {
            provider_service_tier,
            ..
        } = parsed(&body).usage.usage
        else {
            panic!("chat payload");
        };
        assert_eq!(provider_service_tier, Some(expected), "{reported:?}");
    }
}

#[test]
fn every_other_kind_maps_to_its_payload_and_decisions_has_none() {
    let long_id = "é".repeat(300);
    let cases: Vec<(InferenceType, ev::InferenceType)> = vec![
        (
            InferenceType::ImageGeneration,
            ev::InferenceType::ImageGeneration,
        ),
        (InferenceType::ImageEdit, ev::InferenceType::ImageEdit),
        (
            InferenceType::AudioTranscription,
            ev::InferenceType::AudioTranscription,
        ),
        (InferenceType::Rerank, ev::InferenceType::Rerank),
        (InferenceType::Score, ev::InferenceType::Score),
        (InferenceType::Embedding, ev::InferenceType::Embedding),
        (
            InferenceType::PrivacyClassify,
            ev::InferenceType::PrivacyClassify,
        ),
    ];
    for (kind, wire) in cases {
        let mut request = base(kind);
        request.input_tokens = 77;
        request.image_count = Some(3);
        request.provider_request_id = Some(long_id.clone());
        let body =
            build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now(), Vec::new()).unwrap();
        // `parse_message` also rejects a type that does not fit its payload.
        let usage = parsed(&body).usage;
        assert_eq!(usage.inference_type, wire);
        match usage.usage {
            ev::RecordUsageApiRequestV2::ImageGeneration {
                image_count, id, ..
            } => {
                assert_eq!(image_count, 3);
                assert_eq!(id.unwrap().chars().count(), 255);
            }
            ev::RecordUsageApiRequestV2::AudioTranscription {
                duration_seconds, ..
            } => assert_eq!(duration_seconds, 77),
            ev::RecordUsageApiRequestV2::Decisions {
                input_tokens,
                output_tokens,
                ..
            } => assert_eq!((input_tokens, output_tokens), (77, 0)),
            ev::RecordUsageApiRequestV2::Embedding { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::Rerank { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::Score { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::PrivacyClassify { input_tokens, .. } => {
                assert_eq!(input_tokens, 77)
            }
            other => panic!("unexpected payload {other:?}"),
        }
    }
}

fn counted(metrics: &CapturingMetricsService, name: &str) -> usize {
    metrics
        .get_metrics()
        .iter()
        .filter(|m| m.name == name)
        .count()
}

#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the lock only serializes tests that install the process-wide sink"
)]
async fn with_no_queue_installed_a_record_is_written_through_the_usage_service() {
    let _guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    uninstall();
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, base(InferenceType::Embedding), None)
        .await
        .unwrap();
    assert_eq!(usage.get_requests().len(), 1);
}

#[tokio::test]
async fn a_minted_record_is_published_once_and_not_written() {
    let installed = install_sink(5);
    let usage = crate::test_utils::CapturingUsageService::new();
    let minted = mint().expect("a queue is installed");
    let mut request = base(InferenceType::Embedding);
    request.input_tokens = 9;
    request.inference_id = Some(Uuid::new_v4()); // a derived id is replaced by the minted one
    record(&usage, request, Some(minted)).await.unwrap();
    assert!(usage.get_requests().is_empty(), "exactly one writer");
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(parsed(&sent[0]).usage.inference_id, minted.to_string());
    assert_eq!(counted(&installed.metrics, METRIC_PUBLISHED), 1);
}

#[tokio::test]
async fn unsupported_record_state_fails_instead_of_writing_anywhere() {
    let installed = install_sink(5);
    let minted = Uuid::new_v4();
    let mut stored = base(InferenceType::ChatCompletion);
    stored.response_id = Some(Uuid::new_v4().into());
    let mut held = base(InferenceType::ChatCompletion);
    held.budget_id = Some(Uuid::new_v4());
    let mut discounted = base(InferenceType::ChatCompletion);
    discounted.discount = crate::usage::UsageDiscount::from_fraction(0.2).unwrap();
    for request in [stored, held, discounted] {
        let usage = crate::test_utils::CapturingUsageService::new();
        let result = record(&usage, request, Some(minted)).await;
        assert!(matches!(
            result,
            Err(crate::usage::UsageError::InternalError(_))
        ));
        assert!(usage.get_requests().is_empty());
    }
    assert!(installed.sink.offered.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_record_without_a_minted_id_fails_when_a_queue_is_installed() {
    let installed = install_sink(5);
    let usage = crate::test_utils::CapturingUsageService::new();
    let result = record(&usage, base(InferenceType::Embedding), None).await;
    assert!(matches!(
        result,
        Err(crate::usage::UsageError::InternalError(_))
    ));
    // Nothing was written anywhere.
    assert!(usage.get_requests().is_empty());
    assert!(installed.sink.offered.lock().unwrap().is_empty());
}

#[tokio::test]
async fn decisions_records_are_published_like_every_other_kind() {
    let installed = install_sink(5);
    let usage = crate::test_utils::CapturingUsageService::new();
    let minted = Uuid::new_v4();
    record(&usage, base(InferenceType::Decisions), Some(minted))
        .await
        .unwrap();
    assert!(usage.get_requests().is_empty());
    let sent = installed.sink.sent();
    assert_eq!(
        parsed(&sent[0]).usage.inference_type,
        ev::InferenceType::Decisions
    );
}

#[tokio::test]
async fn retries_send_the_same_message_and_count_attempts() {
    let installed = install_sink(5);
    installed.sink.fail_next.store(2, Ordering::SeqCst);
    let usage = crate::test_utils::CapturingUsageService::new();
    let minted = Uuid::new_v4();
    record(&usage, base(InferenceType::Rerank), Some(minted))
        .await
        .unwrap();
    let offered = installed.sink.offered.lock().unwrap().clone();
    assert_eq!(offered.len(), 3);
    assert!(offered.iter().all(|body| body == &offered[0]));
    assert_eq!(parsed(&offered[0]).usage.inference_id, minted.to_string());
    assert_eq!(installed.sink.sent().len(), 1);
}

#[tokio::test]
async fn an_exhausted_publish_fails_like_a_failed_write_and_writes_nothing() {
    let installed = install_sink(3);
    installed.sink.fail_next.store(100, Ordering::SeqCst);
    let usage = crate::test_utils::CapturingUsageService::new();
    let result = record(&usage, base(InferenceType::Score), Some(Uuid::new_v4())).await;
    assert!(matches!(
        result,
        Err(crate::usage::UsageError::InternalError(_))
    ));
    assert_eq!(installed.sink.attempts.load(Ordering::SeqCst), 3);
    assert!(usage.get_requests().is_empty());
    assert_eq!(counted(&installed.metrics, METRIC_PUBLISH_EXHAUSTED), 1);
}

#[tokio::test]
async fn routes_that_retry_cap_the_publish_attempts() {
    let installed = install_sink(5);
    installed.sink.fail_next.store(100, Ordering::SeqCst);
    let usage = crate::test_utils::CapturingUsageService::new();
    let result = record_with_attempts(
        &usage,
        base(InferenceType::Score),
        Some(Uuid::new_v4()),
        Some(1),
    )
    .await;
    assert!(result.is_err());
    assert_eq!(installed.sink.attempts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_drain_waits_for_a_publish_in_flight() {
    let installed = install_sink(5);
    installed.sink.delay_ms.store(300, Ordering::SeqCst);
    let usage = Arc::new(crate::test_utils::CapturingUsageService::new());
    let task = {
        let usage = usage.clone();
        tokio::spawn(async move {
            record(
                usage.as_ref(),
                base(InferenceType::Embedding),
                Some(Uuid::new_v4()),
            )
            .await
        })
    };
    // Let the publish start, then drain.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(crate::detached::live() >= 1);
    assert!(installed.sink.sent().is_empty());
    crate::detached::join().await;
    assert_eq!(installed.sink.sent().len(), 1);
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_watch_sees_the_publish_result_of_its_record() {
    let installed = install_sink(2);
    let router = installed_router();
    let ok = Uuid::new_v4();
    let mut watch = router.watch(ok);
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, base(InferenceType::Embedding), Some(ok))
        .await
        .unwrap();
    assert_eq!(watch.wait(std::time::Duration::from_secs(1)).await, Ok(()));

    installed.sink.fail_next.store(10, Ordering::SeqCst);
    let failed = Uuid::new_v4();
    let mut watch = router.watch(failed);
    assert!(record(&usage, base(InferenceType::Embedding), Some(failed))
        .await
        .is_err());
    assert_eq!(
        watch.wait(std::time::Duration::from_secs(1)).await,
        Err(WatchError::Failed)
    );
    let mut never = router.watch(Uuid::new_v4());
    assert_eq!(
        never.wait(std::time::Duration::from_millis(20)).await,
        Err(WatchError::TimedOut)
    );
}

fn installed_router() -> Arc<UsageSinkRouter> {
    installed().expect("installed")
}

#[test]
fn the_exposed_id_is_the_minted_one_when_there_is_one() {
    let minted = Uuid::new_v4();
    let derived = Uuid::new_v4();
    assert_eq!(exposed_id(Some(minted), Some(derived)), Some(minted));
    assert_eq!(exposed_id(Some(minted), None), Some(minted));
    assert_eq!(exposed_id(None, Some(derived)), Some(derived));
    assert_eq!(exposed_id(None, None), None);
}

#[tokio::test]
async fn a_second_attempt_sends_the_identical_message() {
    let installed = install_sink(5);
    installed.sink.fail_next.store(1, Ordering::SeqCst);
    let usage = crate::test_utils::CapturingUsageService::new();
    let planned = plan(base(InferenceType::Score), Some(Uuid::new_v4()))
        .await
        .unwrap();
    // Two route-level attempts of one publish each, with time passing between them.
    assert!(execute(&usage, &planned, Some(1)).await.is_err());
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    assert!(execute(&usage, &planned, Some(1)).await.is_ok());
    let offered = installed.sink.offered.lock().unwrap().clone();
    assert_eq!(offered.len(), 2);
    assert_eq!(offered[0], offered[1], "same bytes, emitted_at included");
}

#[test]
fn the_queue_needs_its_own_credentials_endpoint_and_region() {
    let sqs = |extra: Vec<(&'static str, String)>| {
        let mut pairs = vec![("USAGE_SQS_QUEUE_URL", "queue-location".to_string())];
        pairs.extend(extra);
        UsageSinkConfig::from_lookup(lookup(pairs))
    };
    // Every missing setting is named, and nothing else.
    let error = sqs(vec![]).unwrap_err();
    assert_eq!(
        error,
        "usage queue needs USAGE_SQS_CREDENTIALS_URL, USAGE_SQS_REGION"
    );
    let error = sqs(vec![("USAGE_SQS_REGION", "us-east-1".into())]).unwrap_err();
    assert_eq!(error, "usage queue needs USAGE_SQS_CREDENTIALS_URL");
    // Only https, or http to a loopback address, without embedded credentials.
    for ok in [
        "http://127.0.0.1:9912",
        "http://localhost:9912",
        "http://[::1]:9912",
        "https://credentials.example",
    ] {
        assert!(
            sqs(vec![
                ("USAGE_SQS_CREDENTIALS_URL", ok.into()),
                ("USAGE_SQS_REGION", "us-east-1".into())
            ])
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
        let error = sqs(vec![
            ("USAGE_SQS_CREDENTIALS_URL", bad.into()),
            ("USAGE_SQS_REGION", "us-east-1".into()),
        ])
        .unwrap_err();
        assert!(error.contains("USAGE_SQS_CREDENTIALS_URL"), "{error}");
        assert!(!error.contains("secret-value"), "{error}");
    }
}

/// The queue client takes its credentials from the configured endpoint only, even when
/// the process has static AWS keys in its environment.
#[tokio::test]
async fn the_queue_client_uses_the_credentials_endpoint_not_the_environment_keys() {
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
        .respond_with(ResponseTemplate::new(200).set_body_string("queue-role"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/latest/meta-data/iam/security-credentials/queue-role"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            r#"{"Code":"Success","AccessKeyId":"AKIAENDPOINTKEY","SecretAccessKey":"endpoint-secret","Token":"endpoint-token","Expiration":"2099-01-01T00:00:00Z"}"#,
        ))
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string("{}"))
        .mount(&server)
        .await;

    // SAFETY: tests run one per process under nextest, and this test only reads the
    // variable through the SDK it builds below.
    unsafe {
        std::env::set_var("AWS_ACCESS_KEY_ID", "AKIAENVIRONMENTKEY");
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "environment-secret");
        std::env::set_var("AWS_REGION", "eu-west-1");
    }
    // Send one call through the real client, pointed at the same mock for the queue.
    let config = SqsSink::client_config(&server.uri(), "us-east-1").unwrap();
    assert_eq!(config.region().map(|r| r.as_ref()), Some("us-east-1"));
    let client =
        aws_sdk_sqs::Client::from_conf(config.to_builder().endpoint_url(server.uri()).build());
    let _ = client
        .send_message()
        .queue_url(format!("{}/000000000000/usage", server.uri()))
        .message_body("{}")
        .send()
        .await;
    let signed: Vec<String> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|request| request.method.as_str() == "POST")
        .filter_map(|request| {
            request
                .headers
                .get("authorization")
                .map(|value| value.to_str().unwrap_or_default().to_string())
        })
        .collect();
    assert!(!signed.is_empty(), "the queue call was signed");
    for authorization in signed {
        assert!(
            authorization.contains("Credential=AKIAENDPOINTKEY/"),
            "{authorization}"
        );
        assert!(authorization.contains("/us-east-1/sqs/"), "{authorization}");
        assert!(!authorization.contains("AKIAENVIRONMENTKEY"));
    }
}

// ---- chat signatures ----

use crate::attestation::ports::AttestationRepository;
use crate::attestation::{AttestationError, ChatSignature, SignatureOwner};

/// The platform's signature API: stores what it is given, or refuses every write with
/// the error kind of `down` (the kinds the platform client reports).
#[derive(Default)]
struct HeldSignatures(
    std::sync::Mutex<Vec<(String, ChatSignature)>>,
    Option<&'static str>,
    std::sync::atomic::AtomicUsize,
);

impl HeldSignatures {
    fn down(kind: &'static str) -> Self {
        Self(Default::default(), Some(kind), Default::default())
    }

    fn attempts(&self) -> usize {
        self.2.load(std::sync::atomic::Ordering::SeqCst)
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
        self.2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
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
        _: SignatureOwner,
        _: &str,
        _: &str,
    ) -> Result<ChatSignature, AttestationError> {
        Err(AttestationError::InternalError("none".into()))
    }
}

fn hash(c: char) -> String {
    c.to_string().repeat(64)
}

fn provider_signature(algo: &str) -> ChatSignature {
    ChatSignature {
        text: format!("Qwen/Qwen3-30B:{}:{}", hash('a'), hash('b')),
        signature: format!("0x{}", "c".repeat(130)),
        signing_address: format!("0x{}", "d".repeat(40)),
        signing_algo: algo.to_string(),
        signature_kind: Some(crate::attestation::SignatureKind::ProviderTee),
    }
}

fn owner(org: Uuid) -> SignatureOwner {
    SignatureOwner {
        organization_id: org,
        workspace_id: Uuid::new_v4(),
    }
}

fn chat_request(org: Uuid, chat_id: &str) -> RecordUsageServiceRequest {
    let mut request = base(InferenceType::ChatCompletionStream);
    request.organization_id = org;
    request.input_tokens = 5;
    request.provider_request_id = Some(chat_id.to_string());
    request
}

#[tokio::test]
async fn a_queued_signature_rides_in_the_message_of_its_record() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::down("timeout"));
    let repository = SignatureQueueRepository::new(inner.clone());
    let org = Uuid::new_v4();
    repository
        .add_chat_signatures(
            owner(org),
            "chat-1",
            vec![provider_signature("ecdsa"), provider_signature("ed25519")],
        )
        .await
        .unwrap();
    assert!(inner.0.lock().unwrap().is_empty(), "nothing is stored yet");

    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-1"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1);
    let message = parsed(&sent[0]);
    // The consumer's own check accepts the whole message.
    assert!(message.usage.signatures_are_well_formed());
    let signatures = message.usage.signatures.expect("signatures ride along");
    assert_eq!(signatures.len(), 2);
    assert!(signatures.iter().all(|s| s.chat_id == "chat-1"));

    // A signature that arrives after its record was planned cannot join it: it is dropped
    // and counted, never written to the database.
    repository
        .add_chat_signatures(owner(org), "chat-1", vec![provider_signature("ecdsa")])
        .await
        .unwrap();
    assert!(inner.0.lock().unwrap().is_empty(), "no database write");
    assert_eq!(installed.sink.sent().len(), 1);
    let late = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| {
            m.name == signatures::METRIC_SIGNATURE_DROPPED
                && m.tags.contains(&"kind:late".to_string())
        })
        .count();
    assert_eq!(late, 1);
}

#[tokio::test]
async fn a_record_waits_for_a_signature_its_route_is_producing() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::down("timeout"));
    let repository = Arc::new(SignatureQueueRepository::new(inner.clone()));
    let org = Uuid::new_v4();
    let ticket = expect_signature(org, "chat-w").expect("a queue is installed");
    let producer = {
        let repository = repository.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            repository
                .add_chat_signatures(owner(org), "chat-w", vec![provider_signature("ecdsa")])
                .await
                .unwrap();
            drop(ticket);
        })
    };
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-w"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    producer.await.unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1, "one message");
    assert_eq!(parsed(&sent[0]).usage.signatures.unwrap().len(), 1);
    assert!(inner.0.lock().unwrap().is_empty(), "no database write");
}

#[tokio::test]
async fn a_signature_that_never_comes_does_not_hold_the_usage() {
    let installed = install_sink(5);
    let org = Uuid::new_v4();
    // The work holding the ticket ends without a signature.
    drop(expect_signature(org, "chat-n").expect("a queue is installed"));
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-n"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1, "the usage is published without it");
    assert!(parsed(&sent[0]).usage.signatures.is_none());
    let missing = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_SIGNATURE_MISSING)
        .count();
    assert_eq!(missing, 1);
}

#[tokio::test]
async fn a_deferred_record_leaves_once_its_signature_exists() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::down("timeout"));
    let repository = SignatureQueueRepository::new(inner.clone());
    let org = Uuid::new_v4();
    let usage = crate::test_utils::CapturingUsageService::new();
    let (result, deferral) = defer_usage(async {
        record(&usage, chat_request(org, "chat-d"), Some(Uuid::new_v4())).await
    })
    .await;
    result.unwrap();
    assert!(installed.sink.sent().is_empty(), "held for the signature");
    // The route's own signature, after the service returned.
    repository
        .add_chat_signatures(owner(org), "chat-d", vec![provider_signature("ed25519")])
        .await
        .unwrap();
    deferral.send().await.unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1, "one message");
    assert_eq!(parsed(&sent[0]).usage.signatures.unwrap().len(), 1);
    assert!(inner.0.lock().unwrap().is_empty(), "no database write");
}

#[tokio::test]
async fn a_response_does_not_wait_for_a_signature_fetch_the_usage_follows_it() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::down("timeout"));
    let repository = SignatureQueueRepository::new(inner.clone());
    let org = Uuid::new_v4();
    let ticket = expect_signature(org, "chat-b").expect("a queue is installed");
    let usage = crate::test_utils::CapturingUsageService::new();
    let (result, deferral) = defer_usage(async {
        record(&usage, chat_request(org, "chat-b"), Some(Uuid::new_v4())).await
    })
    .await;
    result.unwrap();
    // The route is not held by the fetch, and nothing is published yet.
    deferral.send_unless_signing().await.unwrap();
    assert!(installed.sink.sent().is_empty());
    // The fetch ends: the one message follows, carrying the signature.
    repository
        .add_chat_signatures(owner(org), "chat-b", vec![provider_signature("ecdsa")])
        .await
        .unwrap();
    drop(ticket);
    for _ in 0..200 {
        if !installed.sink.sent().is_empty() {
            break;
        }
        tokio::task::yield_now().await;
    }
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(parsed(&sent[0]).usage.signatures.unwrap().len(), 1);
    assert!(inner.0.lock().unwrap().is_empty(), "no database write");
}

#[tokio::test]
async fn a_cap_that_ends_a_record_is_counted_with_the_exhausted_publishes() {
    let installed = install_sink(5);
    count_unpublished("plan_failed");
    count_unpublished("write_timeout");
    let counted = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_PUBLISH_EXHAUSTED)
        .count();
    assert_eq!(counted, 2);
}

#[tokio::test]
async fn a_deferral_dropped_unsent_still_publishes_the_usage() {
    let installed = install_sink(5);
    let org = Uuid::new_v4();
    let usage = crate::test_utils::CapturingUsageService::new();
    let (result, deferral) = defer_usage(async {
        record(&usage, chat_request(org, "chat-e"), Some(Uuid::new_v4())).await
    })
    .await;
    result.unwrap();
    drop(deferral);
    for _ in 0..100 {
        if !installed.sink.sent().is_empty() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(installed.sink.sent().len(), 1);
}

#[tokio::test]
async fn an_invalid_signature_is_dropped_and_counted_and_the_usage_still_publishes() {
    let installed = install_sink(5);
    let repository = SignatureQueueRepository::new(Arc::new(HeldSignatures::down("timeout")));
    let org = Uuid::new_v4();
    let mut bad_text = provider_signature("ecdsa");
    bad_text.text = "free text with a prompt in it".to_string();
    let mut bad_algo = provider_signature("ecdsa");
    bad_algo.signing_algo = "rsa".to_string();
    let mut duplicate = provider_signature("ed25519");
    duplicate.signing_address = "e".repeat(64);
    repository
        .add_chat_signatures(
            owner(org),
            "chat-2",
            vec![bad_text, bad_algo, provider_signature("ed25519"), duplicate],
        )
        .await
        .unwrap();
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-2"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1, "billing is never lost to a signature");
    let signatures = parsed(&sent[0]).usage.signatures.unwrap();
    assert_eq!(signatures.len(), 1);
    let tags: Vec<String> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == signatures::METRIC_SIGNATURE_DROPPED)
        .flat_map(|m| m.tags)
        .collect();
    assert!(tags.contains(&"kind:malformed".to_string()));
    assert!(tags.contains(&"kind:algorithm".to_string()));
    // No value is in a label.
    assert!(tags.iter().all(|tag| tag.starts_with("kind:")));
}

#[tokio::test]
async fn a_signature_is_normalised_like_a_queued_one_before_the_platform_write() {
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
                let mut signature = provider_signature(algo);
                edit(&mut signature);
                signature
            })
            .collect();
        repository
            .add_chat_signatures(owner(Uuid::new_v4()), "chat-n", signatures)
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

#[tokio::test]
async fn the_pre_send_check_follows_the_events_field_rules() {
    let installed = install_sink(5);
    let repository = SignatureQueueRepository::new(Arc::new(HeldSignatures::down("timeout")));
    let org = Uuid::new_v4();
    // Printable text with no spaces is accepted in the address and the signature.
    let mut printable = provider_signature("ecdsa");
    printable.signing_address = "addr_with-any.printable:chars".to_string();
    printable.signature = "not-hex/but+printable==".to_string();
    // A space, an empty field, or too many bytes is not.
    let mut spaced = provider_signature("ed25519");
    spaced.signing_address = "has a space".to_string();
    repository
        .add_chat_signatures(owner(org), "chat-r", vec![printable, spaced])
        .await
        .unwrap();
    let mut long = provider_signature("ecdsa");
    long.signature = "s".repeat(1025);
    repository
        .add_chat_signatures(
            owner(org),
            "chat with space",
            vec![provider_signature("ecdsa")],
        )
        .await
        .unwrap();
    repository
        .add_chat_signatures(owner(org), "chat-l", vec![long])
        .await
        .unwrap();
    let usage = crate::test_utils::CapturingUsageService::new();
    for chat in ["chat-r", "chat with space", "chat-l"] {
        record(&usage, chat_request(org, chat), Some(Uuid::new_v4()))
            .await
            .unwrap();
    }
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 3, "the usage is always sent");
    assert_eq!(parsed(&sent[0]).usage.signatures.unwrap().len(), 1);
    assert!(parsed(&sent[1]).usage.signatures.is_none());
    assert!(parsed(&sent[2]).usage.signatures.is_none());
    let dropped = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == signatures::METRIC_SIGNATURE_DROPPED)
        .count();
    assert_eq!(dropped, 3);
}

#[tokio::test]
async fn signatures_stored_directly_bypass_the_queue() {
    let _installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::default());
    let repository = SignatureQueueRepository::new(inner.clone());
    // For a response signature no usage record carries.
    store_signatures_directly(repository.add_chat_signatures(
        owner(Uuid::new_v4()),
        "resp_x",
        vec![provider_signature("ecdsa")],
    ))
    .await
    .unwrap();
    assert_eq!(inner.0.lock().unwrap().len(), 1);
}

#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the lock only serializes tests that install the process-wide sink"
)]
async fn with_no_queue_installed_signatures_are_stored_as_before() {
    let _guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    uninstall();
    let inner = Arc::new(HeldSignatures::default());
    SignatureQueueRepository::new(inner.clone())
        .add_chat_signatures(
            owner(Uuid::new_v4()),
            "chat-3",
            vec![provider_signature("ecdsa")],
        )
        .await
        .unwrap();
    assert_eq!(inner.0.lock().unwrap().len(), 1);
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

#[tokio::test]
async fn a_signature_is_written_before_the_usage_and_does_not_ride_in_it() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::default());
    let repository = SignatureQueueRepository::new(inner.clone());
    let org = Uuid::new_v4();
    // The route announced the signature, as a stream does.
    let ticket = expect_signature(org, "chat-p").expect("a queue is installed");
    repository
        .add_chat_signatures(
            owner(org),
            "chat-p",
            vec![provider_signature("ecdsa"), provider_signature("ed25519")],
        )
        .await
        .unwrap();
    drop(ticket);
    assert_eq!(inner.0.lock().unwrap().len(), 2, "stored by the platform");

    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-p"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    let sent = installed.sink.sent();
    assert_eq!(sent.len(), 1);
    assert!(
        parsed(&sent[0]).usage.signatures.is_none(),
        "the message does not repeat a stored signature"
    );
    let names: Vec<String> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .map(|m| m.name)
        .collect();
    assert!(
        !names.contains(&METRIC_SIGNATURE_MISSING.to_string()),
        "a written signature is not missing"
    );
    assert!(!names.contains(&signatures::METRIC_SIGNATURE_QUEUED.to_string()));
    assert_eq!(write_outcomes(&installed), vec![vec!["outcome:ok"]]);
    let timed: Vec<Vec<String>> = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == signatures::METRIC_SIGNATURE_WRITE_SECONDS)
        .map(|m| m.tags)
        .collect();
    assert_eq!(
        timed,
        vec![vec!["outcome:ok"]],
        "the outcome is the only label"
    );
}

#[tokio::test]
async fn a_failed_write_falls_back_to_the_usage_message_whatever_the_reason() {
    for (reported, kind) in [
        ("timeout", "timeout"),
        ("breaker_open", "breaker_open"),
        ("no_caller_credential", "no_credential"),
        ("refused", "refused"),
        ("status", "server_error"),
        ("transport", "server_error"),
    ] {
        let installed = install_sink(5);
        let inner = Arc::new(HeldSignatures::down(reported));
        let repository = SignatureQueueRepository::new(inner.clone());
        let org = Uuid::new_v4();
        let ticket = expect_signature(org, "chat-f").expect("a queue is installed");
        repository
            .add_chat_signatures(owner(org), "chat-f", vec![provider_signature("ecdsa")])
            .await
            .expect("a failed write never fails the request");
        drop(ticket);
        assert_eq!(inner.attempts(), 1, "the write is tried first, once");

        let usage = crate::test_utils::CapturingUsageService::new();
        record(&usage, chat_request(org, "chat-f"), Some(Uuid::new_v4()))
            .await
            .unwrap();
        let sent = installed.sink.sent();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            parsed(&sent[0])
                .usage
                .signatures
                .expect("it rides along")
                .len(),
            1,
            "{reported}"
        );
        assert_eq!(
            write_outcomes(&installed),
            vec![vec![
                "outcome:fallback_queue".to_string(),
                format!("kind:{kind}")
            ]],
            "{reported}"
        );
        let missing = installed
            .metrics
            .get_metrics()
            .into_iter()
            .filter(|m| m.name == METRIC_SIGNATURE_MISSING)
            .count();
        assert_eq!(missing, 0, "{reported}");
    }
}

#[tokio::test]
async fn a_signature_neither_written_nor_queued_is_counted_failed_and_the_request_goes_on() {
    let installed = install_sink(5);
    let inner = Arc::new(HeldSignatures::down("timeout"));
    let repository = SignatureQueueRepository::new(inner.clone());
    let org = Uuid::new_v4();
    // The record leaves first, so the signature cannot join it.
    let usage = crate::test_utils::CapturingUsageService::new();
    record(&usage, chat_request(org, "chat-x"), Some(Uuid::new_v4()))
        .await
        .unwrap();
    repository
        .add_chat_signatures(owner(org), "chat-x", vec![provider_signature("ecdsa")])
        .await
        .expect("the request is not failed");
    assert_eq!(
        write_outcomes(&installed),
        vec![vec!["outcome:failed", "kind:timeout"]]
    );
    assert_eq!(installed.sink.sent().len(), 1);
    assert!(parsed(&installed.sink.sent()[0]).usage.signatures.is_none());
}

#[tokio::test]
async fn a_direct_write_is_timed_and_counted_and_its_failure_is_returned() {
    let installed = install_sink(5);
    let down = SignatureQueueRepository::new(Arc::new(HeldSignatures::down("breaker_open")));
    let org = Uuid::new_v4();
    let failed = store_signatures_directly(down.add_chat_signatures(
        owner(org),
        "resp_y",
        vec![provider_signature("ecdsa")],
    ))
    .await;
    assert!(
        failed.is_err(),
        "nothing else carries it, so the caller sees it"
    );
    let up = SignatureQueueRepository::new(Arc::new(HeldSignatures::default()));
    store_signatures_directly(up.add_chat_signatures(
        owner(org),
        "resp_z",
        vec![provider_signature("ecdsa")],
    ))
    .await
    .unwrap();
    assert_eq!(
        write_outcomes(&installed),
        vec![
            vec!["outcome:failed", "kind:breaker_open"],
            vec!["outcome:ok"]
        ]
    );
    // Nothing waits for a usage message.
    let queued = installed
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == signatures::METRIC_SIGNATURE_QUEUED)
        .count();
    assert_eq!(queued, 0);
}

#[tokio::test]
async fn a_route_that_wrote_its_signature_still_does_not_wait_for_the_publish() {
    let installed = install_sink(1);
    let repository = SignatureQueueRepository::new(Arc::new(HeldSignatures::default()));
    let org = Uuid::new_v4();
    let ticket = expect_signature(org, "chat-s").expect("a queue is installed");
    let usage = crate::test_utils::CapturingUsageService::new();
    let (result, deferral) = defer_usage(async {
        record(&usage, chat_request(org, "chat-s"), Some(Uuid::new_v4())).await
    })
    .await;
    result.unwrap();
    // The signature is written and its ticket is gone before the route sends the record.
    repository
        .add_chat_signatures(owner(org), "chat-s", vec![provider_signature("ecdsa")])
        .await
        .unwrap();
    drop(ticket);
    installed
        .sink
        .fail_next
        .store(1, std::sync::atomic::Ordering::SeqCst);
    deferral
        .send_unless_signing()
        .await
        .expect("a refused publish is not the response's failure");
}

#[test]
fn a_failed_write_is_labelled_from_a_fixed_set() {
    use signatures::failure_kind_of;
    let internal = |kind: &str| AttestationError::InternalError(kind.to_string());
    assert_eq!(failure_kind_of(&internal("refused")), "refused");
    assert_eq!(failure_kind_of(&AttestationError::OwnerConflict), "refused");
    assert_eq!(failure_kind_of(&internal("status")), "server_error");
    assert_eq!(failure_kind_of(&internal("transport")), "server_error");
    // Whatever else a repository says never becomes a label of its own.
    assert_eq!(
        failure_kind_of(&internal("a value with an id in it")),
        "server_error"
    );
    assert_eq!(
        failure_kind_of(&AttestationError::RepositoryError("x".into())),
        "server_error"
    );
}

async fn wait_for_sent(installed: &test_support::Installed, count: usize) {
    for _ in 0..200 {
        if installed.sink.sent().len() >= count {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn a_caller_dropped_during_the_release_publish_still_has_its_record_published_once() {
    let installed = install_sink(5);
    let org = Uuid::new_v4();
    let usage = crate::test_utils::CapturingUsageService::new();
    let (result, deferral) = defer_usage(async {
        record(&usage, chat_request(org, "chat-rel"), Some(Uuid::new_v4())).await
    })
    .await;
    result.unwrap();
    // The release is still waiting for a signature when the caller leaves.
    let ticket = expect_signature(org, "chat-rel").expect("a queue is installed");
    let left = tokio::time::timeout(
        std::time::Duration::from_millis(50),
        deferral.release(&usage),
    )
    .await;
    assert!(left.is_err(), "the caller left during the publish");
    drop(ticket);
    wait_for_sent(&installed, 1).await;
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    assert_eq!(installed.sink.sent().len(), 1, "published once");
}

#[tokio::test]
async fn a_nested_deferral_released_into_an_outer_one_is_sent_once() {
    let installed = install_sink(5);
    let org = Uuid::new_v4();
    let usage = crate::test_utils::CapturingUsageService::new();
    let ((), outer) = defer_usage(async {
        let (result, inner) = defer_usage(async {
            record(&usage, chat_request(org, "chat-nest"), Some(Uuid::new_v4())).await
        })
        .await;
        result.unwrap();
        assert!(
            installed.sink.sent().is_empty(),
            "kept by the inner deferral"
        );
        inner.release(&usage).await.unwrap();
        assert!(
            installed.sink.sent().is_empty(),
            "kept by the outer deferral"
        );
    })
    .await;
    outer.send_unless_signing().await.unwrap();
    wait_for_sent(&installed, 1).await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(installed.sink.sent().len(), 1);
}

#[tokio::test]
async fn a_task_that_panics_before_release_with_a_ticket_held_publishes_once() {
    let installed = install_sink(5);
    let org = Uuid::new_v4();
    let usage = Arc::new(crate::test_utils::CapturingUsageService::new());
    let ticket = expect_signature(org, "chat-panic").expect("a queue is installed");
    let task = tokio::spawn(async move {
        let _ticket = ticket;
        let (result, _deferral) = defer_usage(async {
            record(
                usage.as_ref(),
                chat_request(org, "chat-panic"),
                Some(Uuid::new_v4()),
            )
            .await
        })
        .await;
        result.unwrap();
        panic!("the route failed before releasing the record");
    });
    assert!(task.await.is_err());
    wait_for_sent(&installed, 1).await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(installed.sink.sent().len(), 1);
}
