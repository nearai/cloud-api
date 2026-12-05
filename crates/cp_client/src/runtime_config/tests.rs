use super::*;
use crate::client::tests::test_config;
use crate::client::BreakerState;
use arc_swap::ArcSwap;
use inference_providers::{DisabledSources, ProviderSource};
use serde_json::json;
use services::admin_settings::Attested3pKey;
use wiremock::matchers::{header, header_exists, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn doc(version: u64, disabled: &[&str]) -> serde_json::Value {
    json!({
        "version": version,
        "settings": {"attested_3p": {"disabled_sources": disabled}},
        "client": {"config_poll_secs": 1},
        "providers": [{"provider_id": "p1", "provider_type": "vllm"}],
    })
}

fn answer(body: &serde_json::Value, etag: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("etag", etag)
        .insert_header("cache-control", "no-store")
        .set_body_json(body)
}

struct Fixture {
    config: RuntimeConfig,
    client: Arc<CpClient>,
    disabled: Arc<ArcSwap<DisabledSources>>,
}

fn fixture(server: &MockServer) -> Fixture {
    let disabled = Arc::new(ArcSwap::from_pointee(DisabledSources::default()));
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(disabled.clone())
            .build(),
    );
    let client = Arc::new(
        CpClient::new(
            &server.uri(),
            Some("sk-service".to_string()),
            &test_config(),
            None,
        )
        .unwrap(),
    );
    let config = RuntimeConfig::new(
        client.clone(),
        settings,
        None,
        RuntimeConfigOptions::default(),
    );
    Fixture {
        config,
        client,
        disabled,
    }
}

async fn mount_once(server: &MockServer, template: ResponseTemplate) {
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .respond_with(template)
        .up_to_n_times(1)
        .mount(server)
        .await;
}

#[tokio::test]
async fn the_first_load_sends_the_service_credential_applies_settings_and_makes_it_ready() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .and(header("authorization", "Bearer sk-service"))
        .and(header_exists("x-request-id"))
        .respond_with(answer(&doc(7, &["tinfoil"]), "\"v7\""))
        .expect(1)
        .mount(&server)
        .await;
    let f = fixture(&server);
    assert!(!f.config.is_ready());
    assert_eq!(f.config.client_tunables(), ClientTunables::default());

    assert_eq!(f.config.refresh().await.unwrap(), Refresh::Changed);

    assert!(f.config.is_ready());
    let snapshot = f.config.snapshot().unwrap();
    assert_eq!(snapshot.version, 7);
    assert_eq!(snapshot.client.config_poll, Duration::from_secs(1));
    assert!(snapshot.provider("p1").is_some());
    assert!(f.disabled.load().contains(ProviderSource::Tinfoil));
}

#[tokio::test]
async fn a_held_copy_is_revalidated_and_a_304_keeps_it() {
    let server = MockServer::start().await;
    mount_once(&server, answer(&doc(1, &["chutes"]), "\"v1\"")).await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .and(header("if-none-match", "\"v1\""))
        .respond_with(ResponseTemplate::new(304).insert_header("etag", "\"v1\""))
        .expect(1)
        .mount(&server)
        .await;
    let f = fixture(&server);
    f.config.refresh().await.unwrap();
    let before = f.config.snapshot().unwrap();

    assert_eq!(f.config.refresh().await.unwrap(), Refresh::Unchanged);

    let after = f.config.snapshot().unwrap();
    assert!(Arc::ptr_eq(&before, &after), "the held copy is kept");
    assert!(f.disabled.load().contains(ProviderSource::Chutes));
}

#[tokio::test]
async fn an_error_or_a_refused_answer_keeps_the_last_good_copy() {
    let server = MockServer::start().await;
    mount_once(&server, answer(&doc(1, &["chutes"]), "\"v1\"")).await;
    let f = fixture(&server);
    f.config.refresh().await.unwrap();

    // Each of these answers must leave version 1 and its settings in force.
    let refused = [
        ResponseTemplate::new(500),
        ResponseTemplate::new(403),
        // no ETag
        ResponseTemplate::new(200).set_body_json(doc(2, &[])),
        // weak ETag
        answer(&doc(2, &[]), "W/\"v2\""),
        // not the document
        answer(&json!({"version": 2}), "\"v2\""),
        // a zero tunable
        answer(
            &json!({"version": 2, "settings": {"attested_3p": {}},
                "client": {"admit_attempts": 0}}),
            "\"v2\"",
        ),
        // duplicate provider ids
        answer(
            &json!({"version": 2, "settings": {"attested_3p": {}}, "providers": [
                {"provider_id": "a", "provider_type": "vllm"},
                {"provider_id": "a", "provider_type": "vllm"}]}),
            "\"v2\"",
        ),
    ];
    for template in refused {
        server.reset().await;
        mount_once(&server, template).await;
        assert!(f.config.refresh().await.is_err());
        assert_eq!(f.config.snapshot().unwrap().version, 1);
        assert!(f.disabled.load().contains(ProviderSource::Chutes));
    }
}

/// A fixture whose metrics are captured.
fn capturing_fixture(
    server: &MockServer,
) -> (
    Fixture,
    Arc<services::metrics::capturing::CapturingMetricsService>,
) {
    let f = fixture(server);
    let metrics = Arc::new(services::metrics::capturing::CapturingMetricsService::new());
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(f.disabled.clone())
            .build(),
    );
    let config = RuntimeConfig::new(
        f.client.clone(),
        settings,
        Some(metrics.clone()),
        RuntimeConfigOptions::default(),
    );
    (Fixture { config, ..f }, metrics)
}

fn count_of(
    metrics: &services::metrics::capturing::CapturingMetricsService,
    name: &str,
    tag: &str,
) -> usize {
    metrics
        .get_metrics()
        .iter()
        .filter(|m| m.name == name && m.tags.iter().any(|t| t == tag))
        .count()
}

#[tokio::test]
async fn a_section_without_a_registered_key_or_with_a_wrong_typed_one_keeps_the_last_good_copy() {
    let server = MockServer::start().await;
    mount_once(&server, answer(&doc(1, &["chutes"]), "\"v1\"")).await;
    let f = fixture(&server);
    f.config.refresh().await.unwrap();

    let refused = [
        json!({}),
        json!({"tinfoil_trust": {}}),
        json!({"attested_3p": null}),
        json!({"attested_3p": "chutes"}),
        json!({"attested_3p": ["chutes"]}),
        json!({"attested_3p": 1}),
        json!({"attested_3p": {"disabled_sources": null}}),
        json!({"attested_3p": {"disabled_sources": "chutes"}}),
        json!({"attested_3p": {"disabled_sources": [1]}}),
        json!({"attested_3p": {"disabled_sources": {"chutes": true}}}),
    ];
    for settings in refused {
        server.reset().await;
        mount_once(
            &server,
            answer(&json!({"version": 2, "settings": settings}), "\"v2\""),
        )
        .await;
        let err = f.config.refresh().await.unwrap_err();
        assert_eq!(err.kind(), "invalid", "{settings}");
        assert_eq!(f.config.snapshot().unwrap().version, 1, "{settings}");
        assert!(
            f.disabled.load().contains(ProviderSource::Chutes),
            "{settings}"
        );
    }
    // An entry with nothing disabled is a valid, explicit "none".
    server.reset().await;
    mount_once(&server, answer(&doc(2, &[]), "\"v2\"")).await;
    assert_eq!(f.config.refresh().await.unwrap(), Refresh::Changed);
    assert!(!f.disabled.load().contains(ProviderSource::Chutes));
}

#[tokio::test]
async fn an_older_version_is_refused_and_counted_and_an_equal_or_newer_one_is_applied() {
    let server = MockServer::start().await;
    mount_once(&server, answer(&doc(5, &["chutes"]), "\"v5\"")).await;
    let (f, metrics) = capturing_fixture(&server);
    f.config.refresh_recorded().await.unwrap();

    server.reset().await;
    mount_once(&server, answer(&doc(4, &[]), "\"v4\"")).await;
    let err = f.config.refresh_recorded().await.unwrap_err();
    assert_eq!(err.kind(), "version_rollback");
    assert_eq!(f.config.snapshot().unwrap().version, 5);
    assert!(f.disabled.load().contains(ProviderSource::Chutes));
    assert_eq!(
        count_of(
            &metrics,
            METRIC_RUNTIME_CONFIG_REFRESH,
            "kind:version_rollback"
        ),
        1
    );

    server.reset().await;
    mount_once(&server, answer(&doc(5, &["tinfoil"]), "\"v5b\"")).await;
    assert_eq!(f.config.refresh().await.unwrap(), Refresh::Changed);
    server.reset().await;
    mount_once(&server, answer(&doc(6, &[]), "\"v6\"")).await;
    assert_eq!(f.config.refresh().await.unwrap(), Refresh::Changed);
    assert_eq!(f.config.snapshot().unwrap().version, 6);
}

#[tokio::test]
async fn the_age_of_the_last_good_copy_is_recorded_at_every_poll_once_one_is_held() {
    let server = MockServer::start().await;
    let (f, metrics) = capturing_fixture(&server);
    mount_once(&server, ResponseTemplate::new(503)).await;
    let _ = f.config.refresh_recorded().await;
    let ages = |m: &services::metrics::capturing::CapturingMetricsService| {
        m.get_metrics()
            .into_iter()
            .filter(|m| m.name == METRIC_RUNTIME_CONFIG_AGE)
            .count()
    };
    assert_eq!(ages(&metrics), 0, "nothing is held, so there is no age");

    server.reset().await;
    mount_once(&server, answer(&doc(1, &[]), "\"v1\"")).await;
    f.config.refresh_recorded().await.unwrap();
    assert_eq!(ages(&metrics), 1);

    tokio::time::sleep(Duration::from_millis(60)).await;
    server.reset().await;
    mount_once(&server, ResponseTemplate::new(500)).await;
    assert!(f.config.refresh_recorded().await.is_err());
    let recorded: Vec<_> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_RUNTIME_CONFIG_AGE)
        .collect();
    assert_eq!(recorded.len(), 2, "a failed poll records the age too");
    assert!(recorded.iter().all(|m| m.tags.is_empty()), "no labels");
    let services::metrics::capturing::MetricValue::Histogram(age) = recorded[1].value else {
        panic!("the age is a plain value");
    };
    assert!(age >= 0.05, "the age grows while no poll succeeds: {age}");
}

#[test]
fn the_not_ready_retry_is_spread_by_at_most_a_fifth() {
    let base = Duration::from_secs(5);
    for _ in 0..50 {
        let wait = jittered(base);
        assert!(
            wait >= base.mul_f64(0.8) && wait <= base.mul_f64(1.2),
            "{wait:?}"
        );
    }
}

#[tokio::test]
async fn an_answer_larger_than_the_limit_is_refused() {
    let server = MockServer::start().await;
    mount_once(
        &server,
        ResponseTemplate::new(200)
            .insert_header("etag", "\"big\"")
            .set_body_bytes(vec![b' '; 4 * 1024 * 1024 + 1]),
    )
    .await;
    let f = fixture(&server);
    let error = f.config.refresh().await.unwrap_err();
    assert_eq!(error.kind(), "too_large");
    assert!(!f.config.is_ready());
}

#[tokio::test]
async fn only_faults_count_against_the_breaker() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    let f = fixture(&server);
    let threshold = test_config().breaker_failures;
    for _ in 0..threshold + 2 {
        assert_eq!(
            f.config.refresh().await.unwrap_err().kind(),
            "unexpected_status"
        );
    }
    assert_eq!(
        f.client.breaker_state(CallType::RuntimeConfig),
        BreakerState::Closed
    );

    server.reset().await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;
    for _ in 0..threshold {
        let _ = f.config.refresh().await;
    }
    assert_eq!(
        f.client.breaker_state(CallType::RuntimeConfig),
        BreakerState::Open
    );
    // The config route's breaker is its own.
    assert_eq!(
        f.client.breaker_state(CallType::Authorize),
        BreakerState::Closed
    );
}

#[tokio::test]
async fn start_returns_not_ready_when_the_attempts_run_out_and_the_poll_loads_it_later() {
    let server = MockServer::start().await;
    mount_once(&server, ResponseTemplate::new(503)).await;
    mount_once(&server, ResponseTemplate::new(503)).await;
    let f = fixture(&server);
    let options = RuntimeConfigOptions {
        initial_attempts: 2,
        initial_pause: Duration::from_millis(10),
        not_ready_retry: Duration::from_millis(50),
        ..RuntimeConfigOptions::default()
    };
    // The third answer is the document: the background poll fetches it.
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .respond_with(answer(&doc(3, &["tinfoil"]), "\"v3\""))
        .mount(&server)
        .await;
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(f.disabled.clone())
            .build(),
    );
    let config = RuntimeConfig::start(f.client.clone(), settings, None, options).await;
    assert!(!config.is_ready(), "both startup attempts failed");

    let mut changes = config.subscribe();
    tokio::time::timeout(Duration::from_secs(10), changes.wait_for(|s| s.is_some()))
        .await
        .expect("the poll loads it")
        .unwrap();
    assert!(config.is_ready());
    assert!(f.disabled.load().contains(ProviderSource::Tinfoil));
}

#[tokio::test]
async fn the_poll_follows_the_interval_of_the_answer_and_applies_a_change() {
    let server = MockServer::start().await;
    mount_once(&server, answer(&doc(1, &[]), "\"v1\"")).await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .and(header("if-none-match", "\"v1\""))
        .respond_with(answer(&doc(2, &["chutes"]), "\"v2\""))
        .mount(&server)
        .await;
    let f = fixture(&server);
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(f.disabled.clone())
            .build(),
    );
    let config = RuntimeConfig::start(
        f.client.clone(),
        settings,
        None,
        RuntimeConfigOptions::default(),
    )
    .await;
    assert_eq!(config.snapshot().unwrap().version, 1);
    assert!(!f.disabled.load().contains(ProviderSource::Chutes));

    // `config_poll_secs` is 1 in the answer: the change lands without a restart.
    let mut changes = config.subscribe();
    tokio::time::timeout(
        Duration::from_secs(10),
        changes.wait_for(|s| s.as_ref().is_some_and(|s| s.version == 2)),
    )
    .await
    .expect("the poll applies the change")
    .unwrap();
    assert!(f.disabled.load().contains(ProviderSource::Chutes));
}

#[tokio::test]
async fn dropping_every_handle_ends_the_poll() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(RUNTIME_CONFIG_PATH))
        .respond_with(answer(&doc(1, &[]), "\"v1\""))
        .mount(&server)
        .await;
    let f = fixture(&server);
    let settings = Arc::new(AdminSettingsService::builder().build());
    let config = RuntimeConfig::start(
        f.client.clone(),
        settings,
        None,
        RuntimeConfigOptions::default(),
    )
    .await;
    drop(config);
    drop(f);
    // The poll wakes after its 1 s interval, finds no handle and stops: no request
    // follows the first one.
    tokio::time::sleep(Duration::from_millis(1600)).await;
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}
