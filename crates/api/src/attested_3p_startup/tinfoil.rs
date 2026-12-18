//! Tinfoil attested provider: lazy session setup, per-row provider
//! construction and the metrics sampler. Which models are served comes from
//! catalog rows (see the parent module).

use config::ExternalProvidersConfig;
use inference_providers::attested::tinfoil::verifier_port::{PinSource, TinfoilVerifyError};
use inference_providers::attested::tinfoil::{self as tinfoil_provider, TinfoilRouterSession};
use inference_providers::ProviderSource;
use services::attestation::tinfoil_pins::TinfoilPins;
use services::attestation::tinfoil_trust::TinfoilTrustHandle;
use services::metrics::{consts, MetricsServiceTrait};
use std::collections::HashSet;
use std::sync::{Arc, RwLock};

/// `(canonical id, upstream slug)` pairs the metrics sampler reports on.
pub(super) type SharedModels = Arc<RwLock<Vec<(String, String)>>>;

/// Why Tinfoil cannot be set up at all (fail-closed: no Tinfoil row is served).
#[derive(Debug, PartialEq, Eq)]
enum TinfoilSkip {
    NoKey,
    /// The compiled pins failed to parse (reason is a config/parse error, not sensitive).
    PinsInvalid(String),
}

/// Decide whether Tinfoil can be set up. Pure so every skip branch is
/// unit-testable without a network.
fn tinfoil_preflight(
    cfg: &ExternalProvidersConfig,
    pins: Result<TinfoilPins, String>,
) -> Result<(String, TinfoilPins), TinfoilSkip> {
    let Some(key) = cfg.tinfoil_api_key.clone() else {
        return Err(TinfoilSkip::NoKey);
    };
    // Empty router pins are fine: a router can be admitted from its Sigstore
    // release attestation.
    match pins {
        Ok(p) => Ok((key, p)),
        Err(e) => Err(TinfoilSkip::PinsInvalid(e)),
    }
}

/// The shared router session and what is needed to build per-model providers.
pub(super) struct TinfoilRuntime {
    session: Arc<TinfoilRouterSession>,
    pcfg: tinfoil_provider::Config,
    pinned_slugs: HashSet<String>,
    models: SharedModels,
}

impl TinfoilRuntime {
    /// Provider for one catalog row. A slug with no row in the compiled model
    /// pins is built closed (`model_status` fails closed at runtime), so this
    /// only warns.
    pub(super) fn provider(
        &self,
        canonical: &str,
        upstream: &str,
        ctx: u32,
    ) -> tinfoil_provider::Provider {
        if !self.pinned_slugs.contains(upstream) {
            tracing::warn!(
                model = %canonical,
                "Tinfoil row has no entry in the compiled model pins; it serves 503 until the pins include it (add an admin pin via tinfoil_trust or wait for the compiled pins)"
            );
        }
        tinfoil_provider::Provider::new(
            self.session.clone(),
            &self.pcfg,
            upstream.to_string(),
            canonical.to_string(),
        )
        .with_declared_ctx(ctx)
    }

    /// Replace the model list the metrics sampler reports on.
    pub(super) fn set_models(&self, models: Vec<(String, String)>) {
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = models;
    }
}

/// Background first verification: never blocks startup. Providers answer 503
/// until this (or a later refresh) succeeds. Oversized requests fail closed
/// per request in the provider, against the router's published window.
fn spawn_initial_verification(session: Arc<TinfoilRouterSession>) {
    tokio::spawn(async move {
        match session.verify_now().await {
            Ok(()) => tracing::info!("Initial Tinfoil verification succeeded"),
            Err(e) => tracing::warn!(
                reason = e.reason(),
                "Initial Tinfoil verification failed; providers stay closed until a re-verify succeeds"
            ),
        }
    });
}

/// Production entry: compiled pins and the real session constructor.
pub(super) fn init_tinfoil(
    cfg: &ExternalProvidersConfig,
    trust: TinfoilTrustHandle,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Option<TinfoilRuntime> {
    init_tinfoil_with(
        cfg,
        services::attestation::tinfoil::vetted_tinfoil_pins(),
        trust,
        |pcfg, verifier| TinfoilRouterSession::new(pcfg, verifier),
        metrics,
    )
}

/// Set up the shared Tinfoil session, once, when the first Tinfoil row is
/// seen. Fail-closed at every step: no key, no usable pins or a session that
/// cannot be built means no Tinfoil provider. The first verification runs in
/// the background. Pins and the session constructor are injected so the
/// branches can be tested without the network.
pub(super) fn init_tinfoil_with(
    cfg: &ExternalProvidersConfig,
    pins: Result<TinfoilPins, String>,
    trust: TinfoilTrustHandle,
    build_session: impl FnOnce(
        tinfoil_provider::Config,
        Arc<services::attestation::tinfoil::TinfoilPolicyVerifier>,
    ) -> Result<Arc<TinfoilRouterSession>, String>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Option<TinfoilRuntime> {
    let (api_key, pins) = match tinfoil_preflight(cfg, pins) {
        Ok(ok) => ok,
        Err(TinfoilSkip::NoKey) => {
            tracing::warn!(
                "Tinfoil catalog rows exist but TINFOIL_API_KEY is missing; not serving them"
            );
            return None;
        }
        Err(TinfoilSkip::PinsInvalid(e)) => {
            tracing::warn!(error = %e, "Tinfoil pins invalid; not serving Tinfoil rows (fail-closed)");
            return None;
        }
    };
    if pins.router.is_empty() && !trust.load().value.router_sigstore {
        tracing::warn!(
            "Tinfoil compiled router pins are empty and tinfoil_trust.router_sigstore is off; Tinfoil stays closed until the switch is turned on or pins are compiled in"
        );
    }
    let pinned_slugs: HashSet<String> = pins.models.keys().cloned().collect();
    let verifier = Arc::new(services::attestation::tinfoil::TinfoilPolicyVerifier::new(
        pins, trust,
    ));
    let pcfg = tinfoil_provider::Config::new(api_key, cfg.timeout_seconds);
    let session = match build_session(pcfg.clone(), verifier) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to build Tinfoil router session; not serving Tinfoil rows");
            return None;
        }
    };
    session.spawn_refresh();
    spawn_initial_verification(session.clone());
    let models: SharedModels = Arc::new(RwLock::new(Vec::new()));
    drop(spawn_tinfoil_metrics(
        session.clone(),
        models.clone(),
        metrics,
    ));
    Some(TinfoilRuntime {
        session,
        pcfg,
        pinned_slugs,
        models,
    })
}

/// One metrics sample set from the session's current state. `last_auth` holds
/// the auth-failure count already reported so only the delta is emitted.
///
/// `inference_providers` cannot depend on the metrics crate, so the API layer
/// polls the session (same cadence as the router's 60 s proxy re-read) instead
/// of the provider pushing. `available` is a 0/1 histogram sample: the metrics
/// service has no gauge instrument.
fn emit_tinfoil_metrics(
    session: &TinfoilRouterSession,
    models: &[(String, String)],
    metrics: &dyn MetricsServiceTrait,
    last_auth: &mut u64,
) {
    let statuses: Vec<(String, Result<(), TinfoilVerifyError>)> = models
        .iter()
        .map(|(canonical, slug)| (canonical.clone(), session.model_status(slug).map(|_| ())))
        .collect();
    emit_tinfoil_samples(
        session.last_verify_error(),
        &statuses,
        session.upstream_auth_failures(),
        session.verified_router_source(),
        metrics,
        last_auth,
    );
    emit_time_to_trust(
        ProviderSource::Tinfoil.as_str(),
        session.take_time_to_trust(),
        metrics,
    );
}

/// One histogram sample per measurement that went from rejected to admitted.
fn emit_time_to_trust(
    provider: &str,
    samples: Vec<(tinfoil_provider::TrustKind, f64)>,
    metrics: &dyn MetricsServiceTrait,
) {
    for (kind, seconds) in samples {
        metrics.record_histogram(
            consts::METRIC_ATTESTED_3P_TIME_TO_TRUST,
            seconds,
            &[
                &format!("provider:{provider}"),
                &format!("kind:{}", kind.as_str()),
            ],
        );
    }
}

/// The pure half of [`emit_tinfoil_metrics`], so every state can be tested.
fn emit_tinfoil_samples(
    router_error: Option<TinfoilVerifyError>,
    statuses: &[(String, Result<(), TinfoilVerifyError>)],
    auth_total: u64,
    router_source: Option<PinSource>,
    metrics: &dyn MetricsServiceTrait,
    last_auth: &mut u64,
) {
    let count = |reason: &str| {
        let result = if reason == "none" { "ok" } else { "failed" };
        metrics.record_count(
            consts::METRIC_TINFOIL_VERIFICATION,
            1,
            &[&format!("result:{result}"), &format!("reason:{reason}")],
        );
    };
    // `model_status` reports `Fetch` for every slug while the router is not
    // verified, so that also covers "never verified yet" (no error recorded).
    let router_down = statuses
        .iter()
        .any(|(_, s)| matches!(s, Err(TinfoilVerifyError::Fetch)));
    match router_error {
        Some(e) => count(e.reason()),
        None if router_down => count(TinfoilVerifyError::Fetch.reason()),
        None => count("none"),
    }
    for (canonical, status) in statuses {
        // A closed model on a healthy router is a model-pin problem
        // (`unknown_model_measurement`) with its own reason; an unverified
        // router is already counted once above.
        if let Err(e) = status {
            if !router_down {
                count(e.reason());
            }
        }
        metrics.record_histogram(
            consts::METRIC_TINFOIL_AVAILABLE,
            if status.is_ok() { 1.0 } else { 0.0 },
            &[&format!("{}:{canonical}", consts::TAG_MODEL)],
        );
    }
    // Which trust path admitted the current router (a 0/1 sample per source,
    // like `available`); nothing while the router is unverified.
    if let Some(source) = router_source {
        metrics.record_histogram(
            consts::METRIC_TINFOIL_ROUTER_SOURCE,
            1.0,
            &[&format!("source:{}", source.as_str())],
        );
    }
    if auth_total > *last_auth {
        metrics.record_count(
            consts::METRIC_TINFOIL_UPSTREAM_AUTH_FAILURE,
            (auth_total - *last_auth) as i64,
            &[],
        );
        *last_auth = auth_total;
    }
}

fn spawn_tinfoil_metrics(
    session: Arc<TinfoilRouterSession>,
    models: SharedModels,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> tokio::task::JoinHandle<()> {
    let weak = Arc::downgrade(&session);
    drop(session);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(tinfoil_provider::PROXY_REREAD);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut last_auth = 0u64;
        loop {
            tick.tick().await;
            // Providers hold the only other strong references; stop once gone.
            let Some(session) = weak.upgrade() else { break };
            // The JoinHandle is dropped, so a panic here would silently end all
            // Tinfoil metrics. Log it (no payload) and keep polling.
            let emitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let models = models.read().unwrap_or_else(|e| e.into_inner()).clone();
                emit_tinfoil_metrics(&session, &models, metrics.as_ref(), &mut last_auth);
            }));
            if emitted.is_err() {
                tracing::error!("Tinfoil metrics poll panicked; continuing with the next poll");
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arc_swap::ArcSwap;
    use services::admin_settings::Versioned;
    use services::attestation::tinfoil_trust::TinfoilTrust;

    fn tinfoil_cfg(key: Option<&str>) -> ExternalProvidersConfig {
        ExternalProvidersConfig {
            tinfoil_api_key: key.map(String::from),
            ..Default::default()
        }
    }

    fn default_trust() -> TinfoilTrustHandle {
        Arc::new(ArcSwap::from_pointee(Versioned {
            version: 0,
            value: TinfoilTrust::default(),
        }))
    }

    fn pins_with_router() -> TinfoilPins {
        TinfoilPins {
            router: vec![services::attestation::tinfoil_pins::RouterPin {
                measurement: "00".repeat(48),
                repo: "tinfoilsh/confidential-model-router".to_string(),
                tag: "v0.0.0-test".to_string(),
            }],
            models: Default::default(),
        }
    }

    #[test]
    fn tinfoil_preflight_skips_fail_closed() {
        assert_eq!(
            tinfoil_preflight(&tinfoil_cfg(None), Ok(pins_with_router())).unwrap_err(),
            TinfoilSkip::NoKey
        );
        // Empty router pins pass: routers can be admitted via their Sigstore
        // release attestation. Only a parse failure refuses.
        assert!(tinfoil_preflight(&tinfoil_cfg(Some("k")), Ok(TinfoilPins::default())).is_ok());
        assert_eq!(
            tinfoil_preflight(&tinfoil_cfg(Some("k")), Err("bad".into())).unwrap_err(),
            TinfoilSkip::PinsInvalid("bad".to_string())
        );
    }

    #[test]
    fn unverified_tinfoil_session_reports_closed_and_fetch_error() {
        use services::metrics::capturing::{CapturingMetricsService, MetricValue};
        let verifier = Arc::new(services::attestation::tinfoil::TinfoilPolicyVerifier::new(
            TinfoilPins::default(),
            default_trust(),
        ));
        let session =
            TinfoilRouterSession::new(tinfoil_provider::Config::new("k".to_string(), 30), verifier)
                .unwrap();
        let metrics = CapturingMetricsService::new();
        let mut last_auth = 0u64;
        let models = vec![("m-tf".to_string(), "gpt-oss-120b".to_string())];
        emit_tinfoil_metrics(&session, &models, &metrics, &mut last_auth);
        let got = metrics.get_metrics();
        let avail = got
            .iter()
            .find(|m| m.name == consts::METRIC_TINFOIL_AVAILABLE)
            .expect("availability sample");
        assert!(matches!(avail.value, MetricValue::Histogram(v) if v == 0.0));
        assert_eq!(avail.tags, vec!["model:m-tf".to_string()]);
        let ver = got
            .iter()
            .find(|m| m.name == consts::METRIC_TINFOIL_VERIFICATION)
            .expect("verification sample");
        assert_eq!(
            ver.tags,
            vec![
                "result:failed".to_string(),
                "reason:fetch_error".to_string()
            ]
        );
        assert!(!got
            .iter()
            .any(|m| m.name == consts::METRIC_TINFOIL_UPSTREAM_AUTH_FAILURE));
    }

    fn counts(
        m: &services::metrics::capturing::CapturingMetricsService,
        name: &str,
    ) -> Vec<Vec<String>> {
        m.get_metrics()
            .into_iter()
            .filter(|r| r.name == name)
            .map(|r| r.tags)
            .collect()
    }

    #[test]
    fn verified_router_with_unpinned_model_counts_the_model_reason_once() {
        use services::metrics::capturing::CapturingMetricsService;
        let m = CapturingMetricsService::new();
        let mut last = 0u64;
        let statuses = vec![
            ("pinned".to_string(), Ok(())),
            (
                "unpinned".to_string(),
                Err(TinfoilVerifyError::UnknownModelMeasurement),
            ),
        ];
        emit_tinfoil_samples(None, &statuses, 0, None, &m, &mut last);
        let v = |r: &str, why: &str| vec![format!("result:{r}"), format!("reason:{why}")];
        assert_eq!(
            counts(&m, consts::METRIC_TINFOIL_VERIFICATION),
            vec![v("ok", "none"), v("failed", "unknown_model_measurement")],
            "router counted ok once; the model reason once; nothing doubled"
        );
        let avail: Vec<_> = m
            .get_metrics()
            .into_iter()
            .filter(|r| r.name == consts::METRIC_TINFOIL_AVAILABLE)
            .map(|r| (r.tags[0].clone(), format!("{:?}", r.value)))
            .collect();
        assert_eq!(avail.len(), 2);
        assert!(avail[0].0 == "model:pinned" && avail[0].1.contains("1.0"));
        assert!(avail[1].0 == "model:unpinned" && avail[1].1.contains("0.0"));
    }

    #[test]
    fn router_failure_is_counted_once_not_per_model() {
        use services::metrics::capturing::CapturingMetricsService;
        let m = CapturingMetricsService::new();
        let mut last = 0u64;
        let down = || Err(TinfoilVerifyError::Fetch);
        let statuses = vec![("a".to_string(), down()), ("b".to_string(), down())];
        emit_tinfoil_samples(
            Some(TinfoilVerifyError::UnknownRouterMeasurement),
            &statuses,
            0,
            None,
            &m,
            &mut last,
        );
        assert_eq!(
            counts(&m, consts::METRIC_TINFOIL_VERIFICATION),
            vec![vec![
                "result:failed".to_string(),
                "reason:unknown_router_measurement".to_string()
            ]]
        );
    }

    #[test]
    fn time_to_trust_is_a_histogram_tagged_by_provider_and_kind() {
        use services::metrics::capturing::{CapturingMetricsService, MetricValue};
        let m = CapturingMetricsService::new();
        emit_time_to_trust(
            "tinfoil",
            vec![
                (tinfoil_provider::TrustKind::Router, 90.0),
                (tinfoil_provider::TrustKind::Model, 12.5),
            ],
            &m,
        );
        emit_time_to_trust("tinfoil", vec![], &m);
        let got: Vec<_> = m
            .get_metrics()
            .into_iter()
            .filter(|r| r.name == consts::METRIC_ATTESTED_3P_TIME_TO_TRUST)
            .map(|r| match r.value {
                MetricValue::Histogram(v) => (v, r.tags),
                _ => (-1.0, r.tags),
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (
                    90.0,
                    vec!["provider:tinfoil".to_string(), "kind:router".to_string()]
                ),
                (
                    12.5,
                    vec!["provider:tinfoil".to_string(), "kind:model".to_string()]
                )
            ]
        );
    }

    #[test]
    fn router_source_is_emitted_per_source_and_omitted_when_unverified() {
        use services::metrics::capturing::CapturingMetricsService;
        let m = CapturingMetricsService::new();
        let mut last = 0u64;
        emit_tinfoil_samples(None, &[], 0, None, &m, &mut last);
        assert!(counts(&m, consts::METRIC_TINFOIL_ROUTER_SOURCE).is_empty());
        emit_tinfoil_samples(None, &[], 0, Some(PinSource::Compiled), &m, &mut last);
        emit_tinfoil_samples(None, &[], 0, Some(PinSource::SigstoreAtc), &m, &mut last);
        assert_eq!(
            counts(&m, consts::METRIC_TINFOIL_ROUTER_SOURCE),
            vec![
                vec!["source:compiled".to_string()],
                vec!["source:sigstore_atc".to_string()]
            ]
        );
    }

    #[test]
    fn second_poll_emits_only_the_auth_failure_increment() {
        use services::metrics::capturing::{CapturingMetricsService, MetricValue};
        let m = CapturingMetricsService::new();
        let mut last = 0u64;
        emit_tinfoil_samples(None, &[], 2, None, &m, &mut last);
        assert_eq!(last, 2);
        assert_eq!(
            counts(&m, consts::METRIC_TINFOIL_VERIFICATION),
            vec![vec!["result:ok".to_string(), "reason:none".to_string()]]
        );
        assert_eq!(
            m.get_metrics().len(),
            2,
            "one verification + one auth delta"
        );
        // Same total: nothing for auth failures. Higher total: only the delta.
        emit_tinfoil_samples(None, &[], 2, None, &m, &mut last);
        emit_tinfoil_samples(None, &[], 5, None, &m, &mut last);
        let all = m.get_metrics();
        let auth: Vec<_> = all
            .iter()
            .filter(|r| r.name == consts::METRIC_TINFOIL_UPSTREAM_AUTH_FAILURE)
            .map(|r| match r.value {
                MetricValue::Count(n) => n,
                _ => -1,
            })
            .collect();
        assert_eq!(auth, vec![2, 3]);
        // Three polls: three verification samples, two auth deltas, nothing else.
        assert_eq!(all.len(), 5);
    }

    fn unverified_session() -> Arc<TinfoilRouterSession> {
        let verifier = Arc::new(services::attestation::tinfoil::TinfoilPolicyVerifier::new(
            TinfoilPins::default(),
            default_trust(),
        ));
        TinfoilRouterSession::new(tinfoil_provider::Config::new("k".to_string(), 30), verifier)
            .unwrap()
    }

    /// Panics on the first `record_count`, then records normally.
    #[derive(Default)]
    struct PanicOnceMetrics {
        panicked: std::sync::atomic::AtomicBool,
        inner: services::metrics::capturing::CapturingMetricsService,
    }

    impl MetricsServiceTrait for PanicOnceMetrics {
        fn record_latency(&self, name: &str, d: std::time::Duration, tags: &[&str]) {
            self.inner.record_latency(name, d, tags)
        }
        fn record_count(&self, name: &str, value: i64, tags: &[&str]) {
            if !self
                .panicked
                .swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                panic!("injected metrics panic");
            }
            self.inner.record_count(name, value, tags)
        }
        fn record_histogram(&self, name: &str, value: f64, tags: &[&str]) {
            self.inner.record_histogram(name, value, tags)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn metrics_task_survives_a_panicking_poll() {
        let m = Arc::new(PanicOnceMetrics::default());
        let session = unverified_session();
        let handle = spawn_tinfoil_metrics(
            session.clone(),
            Arc::new(RwLock::new(vec![(
                "m-tf".to_string(),
                "gpt-oss-120b".to_string(),
            )])),
            m.clone(),
        );
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        // First poll panicked inside the sampler; the task must still be alive.
        assert!(!handle.is_finished());
        assert!(counts(&m.inner, consts::METRIC_TINFOIL_VERIFICATION).is_empty());
        tokio::time::advance(tinfoil_provider::PROXY_REREAD).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            counts(&m.inner, consts::METRIC_TINFOIL_VERIFICATION).len(),
            1
        );
        assert!(!handle.is_finished());
    }

    #[tokio::test(start_paused = true)]
    async fn metrics_task_emits_every_proxy_reread_and_exits_when_the_session_drops() {
        use services::metrics::capturing::CapturingMetricsService;
        let m = Arc::new(CapturingMetricsService::new());
        let session = unverified_session();
        let handle = spawn_tinfoil_metrics(
            session.clone(),
            Arc::new(RwLock::new(vec![(
                "m-tf".to_string(),
                "gpt-oss-120b".to_string(),
            )])),
            m.clone(),
        );
        let per_poll = |m: &CapturingMetricsService| {
            (
                counts(m, consts::METRIC_TINFOIL_VERIFICATION).len(),
                counts(m, consts::METRIC_TINFOIL_AVAILABLE).len(),
            )
        };
        // The first poll is immediate.
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert_eq!(per_poll(&m), (1, 1));
        // Nothing more until PROXY_REREAD elapses.
        tokio::time::advance(tinfoil_provider::PROXY_REREAD / 2).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert_eq!(per_poll(&m), (1, 1));
        tokio::time::advance(tinfoil_provider::PROXY_REREAD).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert_eq!(per_poll(&m), (2, 2));
        assert!(!handle.is_finished());

        // Last strong reference gone: the next tick ends the task, emitting nothing.
        drop(session);
        tokio::time::advance(tinfoil_provider::PROXY_REREAD).await;
        tokio::time::timeout(std::time::Duration::from_secs(1), handle)
            .await
            .expect("metrics task must exit once the session is dropped")
            .unwrap();
        assert_eq!(per_poll(&m), (2, 2));
    }
}
