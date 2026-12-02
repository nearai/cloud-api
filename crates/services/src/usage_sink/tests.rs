use std::sync::Arc;

use uuid::Uuid;

use super::test_support::{install_sink, Modes};
use super::*;
use crate::metrics::capturing::CapturingMetricsService;
use crate::usage::budget::policy::AdmissionMode;

fn lookup(pairs: Vec<(&'static str, String)>) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.clone())
    }
}

#[test]
fn defaults_are_db_and_five_attempts() {
    let config = UsageSinkConfig::from_lookup(|_| None).unwrap();
    assert_eq!(config, UsageSinkConfig::default());
    assert_eq!(config.mode, SinkMode::Db);
    assert_eq!(config.orgs, OrgSelection::None);
    assert_eq!(config.max_attempts, 5);
}

#[test]
fn sqs_settings_parse_and_bad_values_name_the_setting_only() {
    let org = Uuid::new_v4();
    let config = UsageSinkConfig::from_lookup(lookup(vec![
        ("USAGE_SINK", "sqs".into()),
        ("USAGE_SINK_SQS_ORGS", format!("{org}, {}", Uuid::new_v4())),
        ("USAGE_SQS_MAX_ATTEMPTS", "3".into()),
        ("USAGE_SQS_QUEUE_URL", "queue-location".into()),
        ("USAGE_SQS_CREDENTIALS_URL", "http://127.0.0.1:9912".into()),
        ("USAGE_SQS_REGION", "us-east-1".into()),
    ]))
    .unwrap();
    assert_eq!(config.mode, SinkMode::Sqs);
    assert_eq!(config.region.as_deref(), Some("us-east-1"));
    assert_eq!(config.max_attempts, 3);
    assert!(config.orgs.contains(org));
    let all = UsageSinkConfig::from_lookup(lookup(vec![
        ("USAGE_SINK", "sqs".into()),
        ("USAGE_SINK_SQS_ORGS", "*".into()),
        ("USAGE_SQS_QUEUE_URL", "queue-location".into()),
        (
            "USAGE_SQS_CREDENTIALS_URL",
            "https://credentials.example".into(),
        ),
        ("USAGE_SQS_REGION", "us-east-1".into()),
    ]))
    .unwrap();
    assert!(all.orgs.contains(Uuid::new_v4()));

    for (pairs, setting) in [
        (
            vec![("USAGE_SINK", "secret-looking".to_string())],
            "USAGE_SINK",
        ),
        (
            vec![("USAGE_SINK_SQS_ORGS", "secret-looking".to_string())],
            "USAGE_SINK_SQS_ORGS",
        ),
        (
            vec![("USAGE_SQS_MAX_ATTEMPTS", "0".to_string())],
            "USAGE_SQS_MAX_ATTEMPTS",
        ),
        (
            vec![("USAGE_SINK", "sqs".to_string())],
            "USAGE_SQS_QUEUE_URL",
        ),
    ] {
        let error = UsageSinkConfig::from_lookup(lookup(pairs)).unwrap_err();
        assert!(error.contains(setting), "{error}");
        assert!(!error.contains("secret-looking"), "{error}");
    }
}

struct NoModels;
#[async_trait::async_trait]
impl crate::usage::ModelRepository for NoModels {
    async fn get_model_by_name(
        &self,
        _: &str,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        Ok(None)
    }
    async fn get_model_by_id(
        &self,
        _: Uuid,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        Ok(None)
    }
}

fn router(
    mode: SinkMode,
    orgs: OrgSelection,
    modes: Option<Option<AdmissionMode>>,
) -> UsageSinkRouter {
    UsageSinkRouter::new(
        UsageSinkConfig {
            mode,
            orgs,
            max_attempts: 5,
            queue_url: None,
            credentials_url: None,
            region: None,
        },
        Arc::new(MemorySink::default()),
        modes.map(|m| Arc::new(Modes(m)) as Arc<dyn AdmissionModes>),
        Arc::new(NoModels),
        Arc::new(CapturingMetricsService::new()),
    )
}

#[test]
fn only_selected_orgs_that_are_not_enforcing_use_the_queue() {
    let org = Uuid::new_v4();
    let selected = || OrgSelection::Some([org].into_iter().collect());
    // Off and audit organizations of the selection use it.
    for mode in [AdmissionMode::Off, AdmissionMode::Audit] {
        assert!(router(SinkMode::Sqs, selected(), Some(Some(mode))).uses_sqs(org));
    }
    // enforce, and a policy that cannot be read, never do.
    assert!(!router(
        SinkMode::Sqs,
        selected(),
        Some(Some(AdmissionMode::Enforce))
    )
    .uses_sqs(org));
    assert!(!router(SinkMode::Sqs, selected(), Some(None)).uses_sqs(org));
    // Unselected organizations and the db sink never do.
    assert!(
        !router(SinkMode::Sqs, selected(), Some(Some(AdmissionMode::Off))).uses_sqs(Uuid::new_v4())
    );
    assert!(!router(
        SinkMode::Db,
        OrgSelection::All,
        Some(Some(AdmissionMode::Off))
    )
    .uses_sqs(org));
    assert!(router(
        SinkMode::Sqs,
        OrgSelection::All,
        Some(Some(AdmissionMode::Off))
    )
    .uses_sqs(org));
}

#[test]
fn nothing_is_minted_or_installed_by_default() {
    let _guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    uninstall();
    assert!(mint_for(Uuid::new_v4()).is_none());
    assert!(install_from_config(
        UsageSinkConfig::default(),
        Arc::new(MemorySink::default()),
        Arc::new(NoModels),
        None,
        Arc::new(CapturingMetricsService::new()),
    )
    .is_none());
    assert!(installed().is_none());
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
    let body = build_envelope(&request, "canonical-model", id, at).unwrap();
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
    let body = build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now()).unwrap();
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
        let body = build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now()).unwrap();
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
        let body = build_envelope(&request, "m", Uuid::new_v4(), Timestamp::now()).unwrap();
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
            ev::RecordUsageApiRequestV2::Embedding { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::Rerank { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::Score { input_tokens, .. }
            | ev::RecordUsageApiRequestV2::PrivacyClassify { input_tokens, .. } => {
                assert_eq!(input_tokens, 77)
            }
            other => panic!("unexpected payload {other:?}"),
        }
    }
    assert_eq!(
        build_envelope(
            &base(InferenceType::Decisions),
            "m",
            Uuid::new_v4(),
            Timestamp::now()
        ),
        Err(BuildError::Unsupported)
    );
}

fn counted(metrics: &CapturingMetricsService, name: &str) -> usize {
    metrics
        .get_metrics()
        .iter()
        .filter(|m| m.name == name)
        .count()
}

#[tokio::test]
async fn the_default_sink_writes_to_the_database_and_never_publishes() {
    let installed = install_sink(5, Some(AdmissionMode::Off));
    let usage = crate::test_utils::CapturingUsageService::new();
    let request = base(InferenceType::Embedding);
    record(&usage, request, None).await.unwrap();
    assert_eq!(usage.get_requests().len(), 1);
    assert!(installed.sink.offered.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_minted_record_is_published_once_and_not_written() {
    let installed = install_sink(5, Some(AdmissionMode::Off));
    let usage = crate::test_utils::CapturingUsageService::new();
    let minted = mint_for(Uuid::new_v4()).expect("selected organization");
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
async fn records_that_cannot_be_published_keep_the_database_write_under_the_same_id() {
    let installed = install_sink(5, Some(AdmissionMode::Off));
    let minted = Uuid::new_v4();
    let mut held = base(InferenceType::ChatCompletion);
    held.budget_id = Some(Uuid::new_v4());
    let mut stored = base(InferenceType::ChatCompletion);
    stored.response_id = Some(Uuid::new_v4().into());
    let decisions = base(InferenceType::Decisions);
    for request in [held, stored, decisions] {
        let usage = crate::test_utils::CapturingUsageService::new();
        record(&usage, request, Some(minted)).await.unwrap();
        let written = usage.get_requests();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].inference_id, Some(minted));
    }
    assert!(installed.sink.offered.lock().unwrap().is_empty());
}

#[tokio::test]
async fn retries_send_the_same_message_and_count_attempts() {
    let installed = install_sink(5, Some(AdmissionMode::Audit));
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
    let installed = install_sink(3, Some(AdmissionMode::Audit));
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
    let installed = install_sink(5, Some(AdmissionMode::Audit));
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
async fn enforcing_organizations_are_never_minted_an_id() {
    let _installed = install_sink(5, Some(AdmissionMode::Enforce));
    assert!(mint_for(Uuid::new_v4()).is_none());
    drop(_installed);
    let _installed = install_sink(5, Some(AdmissionMode::Off));
    assert!(mint_for(Uuid::new_v4()).is_some());
}

#[tokio::test]
async fn the_drain_waits_for_a_publish_in_flight() {
    let installed = install_sink(5, Some(AdmissionMode::Off));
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
    let installed = install_sink(2, Some(AdmissionMode::Audit));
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
    let installed = install_sink(5, Some(AdmissionMode::Off));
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

#[tokio::test]
async fn a_minted_record_written_to_the_database_still_tells_its_watcher() {
    let installed = install_sink(5, Some(AdmissionMode::Off));
    let router = installed_router();
    let minted = Uuid::new_v4();
    let mut watch = router.watch(minted);
    let usage = crate::test_utils::CapturingUsageService::new();
    // The policy turned to enforce between mint and write: the record holds a reservation.
    let mut request = base(InferenceType::ChatCompletionStream);
    request.budget_id = Some(Uuid::new_v4());
    record(&usage, request, Some(minted)).await.unwrap();
    assert_eq!(usage.get_requests().len(), 1);
    assert!(installed.sink.offered.lock().unwrap().is_empty());
    assert_eq!(watch.wait(std::time::Duration::from_secs(1)).await, Ok(()));
}

struct CountingModel(std::sync::atomic::AtomicUsize);
#[async_trait::async_trait]
impl crate::usage::ModelRepository for CountingModel {
    async fn get_model_by_name(
        &self,
        _: &str,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        Ok(None)
    }
    async fn get_model_by_id(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Some(crate::usage::ports::ModelPricing {
            id,
            model_name: "canonical-model".to_string(),
            input_cost_per_token: 1,
            output_cost_per_token: 1,
            cost_per_image: 0,
            cache_read_cost_per_token: None,
            text_pricing: None,
        }))
    }
}

#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the lock only serializes tests that install the process-wide sink"
)]
async fn the_model_is_read_once_not_on_every_record() {
    let _guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let models = Arc::new(CountingModel(Default::default()));
    let sink = Arc::new(MemorySink::default());
    install_from_config(
        UsageSinkConfig {
            mode: SinkMode::Sqs,
            orgs: OrgSelection::All,
            max_attempts: 1,
            queue_url: Some("queue-location".into()),
            credentials_url: None,
            region: None,
        },
        sink.clone(),
        models.clone(),
        Some(Arc::new(Modes(Some(AdmissionMode::Off))) as Arc<dyn AdmissionModes>),
        Arc::new(CapturingMetricsService::new()),
    );
    let usage = crate::test_utils::CapturingUsageService::new();
    let request = base(InferenceType::Embedding);
    for _ in 0..3 {
        record(&usage, request.clone(), Some(Uuid::new_v4()))
            .await
            .unwrap();
    }
    uninstall();
    assert_eq!(sink.sent().len(), 3);
    assert_eq!(models.0.load(Ordering::SeqCst), 1);
}

#[test]
fn the_queue_needs_its_own_credentials_endpoint_and_region() {
    let sqs = |extra: Vec<(&'static str, String)>| {
        let mut pairs = vec![
            ("USAGE_SINK", "sqs".to_string()),
            ("USAGE_SQS_QUEUE_URL", "queue-location".to_string()),
        ];
        pairs.extend(extra);
        UsageSinkConfig::from_lookup(lookup(pairs))
    };
    // Every missing setting is named, and nothing else.
    let error = sqs(vec![]).unwrap_err();
    assert_eq!(
        error,
        "USAGE_SINK=sqs needs USAGE_SQS_CREDENTIALS_URL, USAGE_SQS_REGION"
    );
    let error = sqs(vec![("USAGE_SQS_REGION", "us-east-1".into())]).unwrap_err();
    assert_eq!(error, "USAGE_SINK=sqs needs USAGE_SQS_CREDENTIALS_URL");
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
    // The setting is checked even when the sink is not on the queue.
    assert!(UsageSinkConfig::from_lookup(lookup(vec![(
        "USAGE_SQS_CREDENTIALS_URL",
        "http://credentials.example".into()
    )]))
    .is_err());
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
