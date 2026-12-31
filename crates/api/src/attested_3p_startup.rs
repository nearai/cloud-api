//! Attested third-party providers (Chutes, Tinfoil), built from catalog rows.
//!
//! The catalog row says who serves a model: every active row whose
//! `provider_type` is `chutes` or `tinfoil` gets a provider of that kind,
//! built from the row's `provider_config.upstream_model` (the model id the
//! third party knows) and its `context_length`. A Tinfoil row also names its
//! registry project in `provider_config.project`. The pool calls
//! [`Attested3pProviders::reconcile`] at startup and on every periodic
//! refresh, so rows added, changed or deactivated take effect without a
//! restart. API keys and the enable/streaming switches stay in the
//! environment.

mod tinfoil;

use config::ExternalProvidersConfig;
use inference_providers::attested::chutes::verifier_port::ChutesInstanceVerifier;
use inference_providers::ProviderSource;
use services::attestation::attested_pins::AttestedPinsHandle;
use services::attestation::tinfoil_trust::TinfoilTrustHandle;
use services::inference_provider_pool::{
    Attested3pReconciler, Attested3pRow, InferenceProviderPool,
};
use services::metrics::MetricsServiceTrait;
use std::collections::HashMap;
use std::sync::Arc;
use tinfoil::TinfoilRuntime;

/// What a catalog row asks the provider to serve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Served {
    pub source: ProviderSource,
    /// The model id the third party knows (`provider_config.upstream_model`).
    pub upstream: String,
    /// Declared context window (`context_length`).
    pub ctx: u32,
    /// Tinfoil only: the registry project the router's directory entry must
    /// name (`provider_config.project`). `None` serves the model closed.
    pub project: Option<String>,
}

/// Why a row is not served. Logged by model name only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Skip {
    UnknownType,
    NoUpstreamModel,
    BadContext,
    Disabled,
    BuildFailed,
}

impl Skip {
    fn message(self) -> &'static str {
        match self {
            Skip::UnknownType => "Catalog row has an unsupported third-party provider type; not served",
            Skip::NoUpstreamModel => "Third-party catalog row has no provider_config.upstream_model; not served",
            Skip::BadContext => "Third-party catalog row has a non-positive or out-of-range context_length; not served",
            Skip::Disabled => "Third-party catalog row exists but its provider is disabled or has no API key; not served",
            Skip::BuildFailed => "Failed to build the third-party provider for a catalog row; not served",
        }
    }
}

/// Pure planning step: what one row asks for, or why it cannot be served.
fn plan_row(row: &Attested3pRow) -> Result<Served, Skip> {
    let source = match row.provider_type.as_str() {
        "chutes" => ProviderSource::Chutes,
        "tinfoil" => ProviderSource::Tinfoil,
        _ => return Err(Skip::UnknownType),
    };
    let upstream = row
        .provider_config
        .as_ref()
        .and_then(|c| c.get("upstream_model"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or(Skip::NoUpstreamModel)?
        .to_string();
    let ctx = u32::try_from(row.context_length)
        .ok()
        .filter(|c| *c > 0)
        .ok_or(Skip::BadContext)?;
    let project = match source {
        ProviderSource::Tinfoil => row
            .provider_config
            .as_ref()
            .and_then(|c| c.get("project"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string),
        _ => None,
    };
    Ok(Served {
        source,
        upstream,
        ctx,
        project,
    })
}

/// One-time setup of a shared piece (verifier, router session).
enum Setup<T> {
    Untried,
    Ready(T),
    Failed,
}

#[derive(Default)]
struct State {
    /// Providers registered in the pool, by model name.
    live: HashMap<String, Served>,
    /// Rows already warned about, so a refresh does not repeat the warning.
    warned: HashMap<String, Skip>,
    chutes: Option<Setup<Arc<dyn ChutesInstanceVerifier>>>,
    tinfoil: Option<Setup<TinfoilRuntime>>,
}

impl State {
    /// The skipped rows not yet warned about with this reason; forgets rows
    /// that are no longer skipped.
    fn newly_warned(&mut self, skipped: &HashMap<String, Skip>) -> Vec<(String, Skip)> {
        self.warned.retain(|name, _| skipped.contains_key(name));
        skipped
            .iter()
            .filter(|(name, skip)| self.warned.insert((*name).clone(), **skip) != Some(**skip))
            .map(|(name, skip)| (name.clone(), *skip))
            .collect()
    }
}

/// Builds Chutes and Tinfoil providers from catalog rows and keeps the pool in
/// step with them.
pub(crate) struct Attested3pProviders {
    cfg: ExternalProvidersConfig,
    trust: TinfoilTrustHandle,
    pins: AttestedPinsHandle,
    metrics: Arc<dyn MetricsServiceTrait>,
    state: tokio::sync::Mutex<State>,
}

impl Attested3pProviders {
    pub(crate) fn new(
        cfg: ExternalProvidersConfig,
        trust: TinfoilTrustHandle,
        pins: AttestedPinsHandle,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            cfg,
            trust,
            pins,
            metrics,
            state: tokio::sync::Mutex::new(State::default()),
        }
    }

    /// Providers currently registered, by model name.
    #[cfg(test)]
    async fn served(&self) -> HashMap<String, Served> {
        self.state.lock().await.live.clone()
    }

    /// The Chutes verifier, built once. It reads the current served pins on each
    /// verification, so it needs no rebuild when they change.
    fn chutes_verifier(&self, state: &mut State) -> Option<Arc<dyn ChutesInstanceVerifier>> {
        if !self.cfg.enable_chutes || self.cfg.chutes_api_key.is_none() {
            return None;
        }
        let setup = state.chutes.get_or_insert(Setup::Untried);
        if matches!(setup, Setup::Untried) {
            *setup = Setup::Ready(Arc::new(
                services::attestation::chutes::ChutesBackendVerifier::new(
                    self.pins.clone(),
                    self.cfg.pccs_url.clone(),
                ),
            ));
        }
        match setup {
            Setup::Ready(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// Register one row's provider. `Err` means the row is not served.
    async fn build(
        &self,
        state: &mut State,
        pool: &InferenceProviderPool,
        name: &str,
        served: &Served,
    ) -> Result<(), Skip> {
        match served.source {
            ProviderSource::Chutes => {
                let (Some(verifier), Some(api_key)) =
                    (self.chutes_verifier(state), self.cfg.chutes_api_key.clone())
                else {
                    return Err(Skip::Disabled);
                };
                // The provider talks to Chutes with the chute slug; the model is
                // exposed and routed under the catalog row's name.
                let pcfg = inference_providers::attested::chutes::Config::new(
                    api_key,
                    served.upstream.clone(),
                    self.cfg.timeout_seconds,
                )
                .with_canonical_id(name.to_string())
                .with_streaming(self.cfg.chutes_enable_streaming);
                let provider = inference_providers::attested::chutes::Provider::new(pcfg, verifier)
                    .map_err(|_| Skip::BuildFailed)?;
                pool.register_pinned_provider(
                    name.to_string(),
                    Arc::new(provider),
                    Some(served.ctx),
                )
                .await;
            }
            ProviderSource::Tinfoil => {
                let setup = state.tinfoil.get_or_insert(Setup::Untried);
                if matches!(setup, Setup::Untried) {
                    *setup = match tinfoil::init_tinfoil(
                        &self.cfg,
                        self.trust.clone(),
                        self.metrics.clone(),
                    ) {
                        Some(rt) => Setup::Ready(rt),
                        None => Setup::Failed,
                    };
                }
                let Setup::Ready(rt) = setup else {
                    return Err(Skip::Disabled);
                };
                let provider = rt.provider(
                    name,
                    &served.upstream,
                    served.project.as_deref(),
                    served.ctx,
                );
                pool.register_pinned_provider(
                    name.to_string(),
                    Arc::new(provider),
                    Some(served.ctx),
                )
                .await;
            }
            _ => return Err(Skip::UnknownType),
        }
        tracing::info!(model = %name, source = served.source.as_str(), "Registered attested third-party provider");
        Ok(())
    }
}

impl Attested3pReconciler for Attested3pProviders {
    fn reconcile<'a>(
        &'a self,
        pool: &'a InferenceProviderPool,
        rows: Vec<Attested3pRow>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
        Box::pin(self.reconcile_rows(pool, rows))
    }
}

impl Attested3pProviders {
    async fn reconcile_rows(&self, pool: &InferenceProviderPool, rows: Vec<Attested3pRow>) {
        let mut state = self.state.lock().await;

        // What each row asks for; warn once per (model, reason) for the rest.
        let mut desired: HashMap<String, Served> = HashMap::new();
        let mut skipped: HashMap<String, Skip> = HashMap::new();
        for row in &rows {
            match plan_row(row) {
                Ok(served) => {
                    desired.insert(row.model_name.clone(), served);
                }
                Err(skip) => {
                    skipped.insert(row.model_name.clone(), skip);
                }
            }
        }

        // Drop providers whose row is gone, inactive, skipped or changed. In-flight
        // requests hold their own provider handle and finish.
        let stale: Vec<String> = state
            .live
            .iter()
            .filter(|(name, live)| desired.get(*name) != Some(live))
            .map(|(name, _)| name.clone())
            .collect();
        for name in stale {
            pool.unregister_provider(&name).await;
            state.live.remove(&name);
            tracing::info!(model = %name, "Removed attested third-party provider");
        }

        // Build providers for new or changed rows.
        for (name, served) in &desired {
            if state.live.contains_key(name) {
                continue;
            }
            // The row names who serves this model. Drop whatever else is
            // registered under the name (a plain NEAR/external provider from
            // before a retype) so exactly one provider serves it.
            pool.unregister_provider(name).await;
            match self.build(&mut state, pool, name, served).await {
                Ok(()) => {
                    state.live.insert(name.clone(), served.clone());
                    skipped.remove(name);
                }
                Err(skip) => {
                    skipped.insert(name.clone(), skip);
                }
            }
        }

        // One warning per (model, reason) until the state changes.
        for (name, skip) in state.newly_warned(&skipped) {
            tracing::warn!(model = %name, "{}", skip.message());
        }

        if let Some(Setup::Ready(rt)) = &state.tinfoil {
            rt.set_models(
                state
                    .live
                    .iter()
                    .filter(|(_, s)| s.source == ProviderSource::Tinfoil)
                    .map(|(name, s)| (name.clone(), s.upstream.clone(), s.project.clone()))
                    .collect(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use services::inference_provider_pool::InferenceProviderPool;

    fn row(name: &str, ty: &str, upstream: Option<&str>, ctx: i32) -> Attested3pRow {
        Attested3pRow {
            model_name: name.to_string(),
            provider_type: ty.to_string(),
            provider_config: upstream.map(|u| serde_json::json!({ "upstream_model": u })),
            context_length: ctx,
        }
    }

    fn providers() -> (Arc<InferenceProviderPool>, Attested3pProviders) {
        let cfg = ExternalProvidersConfig {
            enable_chutes: true,
            chutes_api_key: Some("cpk_test".to_string()),
            timeout_seconds: 5,
            ..Default::default()
        };
        let pool = Arc::new(InferenceProviderPool::new(None, cfg.clone()));
        let providers = Attested3pProviders::new(
            cfg,
            crate::new_tinfoil_trust_handle(),
            crate::new_attested_pins_handle(),
            Arc::new(services::metrics::MockMetricsService),
        );
        (pool, providers)
    }

    #[tokio::test]
    async fn a_row_with_an_upstream_model_is_served_with_its_declared_context() {
        let (pool, p) = providers();
        p.reconcile_rows(
            &pool,
            vec![row("m-ch", "chutes", Some("org/m-TEE"), 262_144)],
        )
        .await;
        assert!(pool.has_provider("m-ch").await);
        let served = p.served().await;
        assert_eq!(
            served["m-ch"],
            Served {
                source: ProviderSource::Chutes,
                upstream: "org/m-TEE".to_string(),
                ctx: 262_144,
                project: None,
            }
        );
    }

    #[tokio::test]
    async fn rows_without_a_usable_upstream_model_or_context_are_not_served() {
        let (pool, p) = providers();
        p.reconcile(
            &pool,
            vec![
                row("no-upstream", "chutes", None, 1000),
                row("blank-upstream", "chutes", Some("  "), 1000),
                row("zero-ctx", "chutes", Some("org/m"), 0),
                row("external-type", "external", Some("org/m"), 1000),
            ],
        )
        .await;
        assert!(p.served().await.is_empty());
        for name in ["no-upstream", "blank-upstream", "zero-ctx", "external-type"] {
            assert!(!pool.has_provider(name).await, "{name}");
        }
    }

    #[tokio::test]
    async fn a_row_that_disappears_or_changes_is_replaced_on_the_next_refresh() {
        let (pool, p) = providers();
        p.reconcile_rows(&pool, vec![row("m-ch", "chutes", Some("org/a"), 1000)])
            .await;
        // Changed upstream: replaced, still served.
        p.reconcile_rows(&pool, vec![row("m-ch", "chutes", Some("org/b"), 1000)])
            .await;
        assert!(pool.has_provider("m-ch").await);
        assert_eq!(p.served().await["m-ch"].upstream, "org/b");
        // Row deactivated (no longer returned): provider removed.
        p.reconcile_rows(&pool, vec![]).await;
        assert!(!pool.has_provider("m-ch").await);
        assert!(p.served().await.is_empty());
        assert!(!pool.is_pinned("m-ch"));
    }

    #[tokio::test]
    async fn a_chutes_row_is_not_served_while_chutes_is_disabled() {
        let cfg = ExternalProvidersConfig {
            enable_chutes: false,
            chutes_api_key: Some("cpk_test".to_string()),
            ..Default::default()
        };
        let pool = Arc::new(InferenceProviderPool::new(None, cfg.clone()));
        let p = Attested3pProviders::new(
            cfg,
            crate::new_tinfoil_trust_handle(),
            crate::new_attested_pins_handle(),
            Arc::new(services::metrics::MockMetricsService),
        );
        p.reconcile_rows(&pool, vec![row("m-ch", "chutes", Some("org/a"), 1000)])
            .await;
        assert!(!pool.has_provider("m-ch").await);
    }

    #[tokio::test]
    async fn retyping_a_live_name_to_a_third_party_leaves_exactly_one_provider() {
        use inference_providers::mock::MockProvider;
        let (pool, p) = providers();
        // The name is served by a plain (NEAR / external) provider.
        pool.register_provider("m-ch".to_string(), Arc::new(MockProvider::new_accept_all()))
            .await;
        assert_eq!(pool.provider_count("m-ch").await, 1);
        assert!(!pool.is_pinned("m-ch"));

        // Its row is retyped to chutes: only the third-party provider serves.
        p.reconcile_rows(&pool, vec![row("m-ch", "chutes", Some("org/a"), 1000)])
            .await;
        assert_eq!(pool.provider_count("m-ch").await, 1);
        assert!(pool.is_pinned("m-ch"));
        assert_eq!(p.served().await["m-ch"].source, ProviderSource::Chutes);

        // Retyped back (row no longer returned as a third-party row): the
        // third-party provider is gone and the pin cleared, so the regular
        // discovery path can register the name again.
        p.reconcile_rows(&pool, vec![]).await;
        assert_eq!(pool.provider_count("m-ch").await, 0);
        assert!(!pool.is_pinned("m-ch"));
    }

    #[tokio::test]
    async fn a_tinfoil_row_is_served_through_reconcile_only_with_a_key() {
        let rows = || vec![row("m-tin", "tinfoil", Some("org/m"), 8192)];
        // No key: not served.
        let (pool, p) = providers();
        p.reconcile_rows(&pool, rows()).await;
        assert!(!pool.has_provider("m-tin").await);
        assert!(p.served().await.is_empty());

        // With a key: served as Tinfoil with the row's declared context.
        let cfg = ExternalProvidersConfig {
            tinfoil_api_key: Some("tin_test".to_string()),
            timeout_seconds: 5,
            ..Default::default()
        };
        let pool = Arc::new(InferenceProviderPool::new(None, cfg.clone()));
        let p = Attested3pProviders::new(
            cfg,
            crate::new_tinfoil_trust_handle(),
            crate::new_attested_pins_handle(),
            Arc::new(services::metrics::MockMetricsService),
        );
        p.reconcile_rows(&pool, rows()).await;
        assert!(pool.has_provider("m-tin").await);
        let served = p.served().await;
        assert_eq!(served["m-tin"].source, ProviderSource::Tinfoil);
        assert_eq!(served["m-tin"].ctx, 8192);
        // Row gone: removed.
        p.reconcile_rows(&pool, vec![]).await;
        assert!(!pool.has_provider("m-tin").await);
    }

    fn tinfoil_row(project: Option<&str>) -> Attested3pRow {
        let mut r = row("m-tin", "tinfoil", Some("org/m"), 8192);
        if let Some(project) = project {
            r.provider_config.as_mut().unwrap()["project"] = serde_json::json!(project);
        }
        r
    }

    #[tokio::test]
    async fn a_project_in_the_config_is_read_and_a_change_applies_without_a_restart() {
        let cfg = ExternalProvidersConfig {
            tinfoil_api_key: Some("tin_test".to_string()),
            timeout_seconds: 5,
            ..Default::default()
        };
        let pool = Arc::new(InferenceProviderPool::new(None, cfg.clone()));
        let p = Attested3pProviders::new(
            cfg,
            crate::new_tinfoil_trust_handle(),
            crate::new_attested_pins_handle(),
            Arc::new(services::metrics::MockMetricsService),
        );
        let project = async |p: &Attested3pProviders| p.served().await["m-tin"].project.clone();

        // A row with no project is still registered, but closed at request time.
        p.reconcile_rows(&pool, vec![tinfoil_row(None)]).await;
        assert!(pool.has_provider("m-tin").await);
        assert_eq!(project(&p).await, None);
        // A blank project counts as none.
        p.reconcile_rows(&pool, vec![tinfoil_row(Some("  "))]).await;
        assert_eq!(project(&p).await, None);

        // Naming the project replaces the provider with one that carries it...
        p.reconcile_rows(&pool, vec![tinfoil_row(Some("org/a"))])
            .await;
        assert_eq!(project(&p).await.as_deref(), Some("org/a"));
        // ...and a change of project replaces it again; no restart in between.
        p.reconcile_rows(&pool, vec![tinfoil_row(Some("org/b"))])
            .await;
        assert_eq!(project(&p).await.as_deref(), Some("org/b"));
        assert_eq!(pool.provider_count("m-tin").await, 1);

        // `project` on a Chutes row is not read.
        let mut chutes = row("m-ch", "chutes", Some("org/c"), 1000);
        chutes.provider_config.as_mut().unwrap()["project"] = serde_json::json!("org/x");
        assert_eq!(plan_row(&chutes).unwrap().project, None);
    }

    #[tokio::test]
    async fn a_skipped_row_is_warned_about_once_until_its_reason_changes() {
        let mut state = State::default();
        let skipped = |s| HashMap::from([("m".to_string(), s)]);
        assert_eq!(
            state.newly_warned(&skipped(Skip::NoUpstreamModel)),
            vec![("m".to_string(), Skip::NoUpstreamModel)]
        );
        // Same reason on the next refresh: silent.
        assert!(state
            .newly_warned(&skipped(Skip::NoUpstreamModel))
            .is_empty());
        // A different reason warns again.
        assert_eq!(
            state.newly_warned(&skipped(Skip::BadContext)),
            vec![("m".to_string(), Skip::BadContext)]
        );
        // Once fixed and later broken again, it warns again.
        assert!(state.newly_warned(&HashMap::new()).is_empty());
        assert_eq!(state.newly_warned(&skipped(Skip::BadContext)).len(), 1);
    }

    struct FlakySource {
        rows: Vec<Attested3pRow>,
        fail: std::sync::atomic::AtomicBool,
    }

    #[async_trait::async_trait]
    impl services::inference_provider_pool::ExternalModelsSource for FlakySource {
        async fn fetch_external_models(&self) -> Result<Vec<(String, serde_json::Value)>, String> {
            Ok(vec![])
        }
        async fn fetch_inference_url_models(
            &self,
        ) -> Result<Vec<(String, String, Option<u32>)>, String> {
            Ok(vec![])
        }
        async fn fetch_attested_3p_models(&self) -> Result<Vec<Attested3pRow>, String> {
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                Err("catalog unavailable".to_string())
            } else {
                Ok(self.rows.clone())
            }
        }
    }

    #[tokio::test]
    async fn a_failed_catalog_read_keeps_the_live_providers() {
        let (pool, p) = providers();
        let p = Arc::new(p);
        pool.set_attested_3p_reconciler(p.clone());
        let source = FlakySource {
            rows: vec![row("m-ch", "chutes", Some("org/a"), 1000)],
            fail: false.into(),
        };
        pool.sync_attested_3p_providers(&source).await;
        assert!(pool.has_provider("m-ch").await);

        // The read fails: nothing is removed.
        source.fail.store(true, std::sync::atomic::Ordering::SeqCst);
        pool.sync_attested_3p_providers(&source).await;
        assert!(pool.has_provider("m-ch").await);
        assert_eq!(p.served().await.len(), 1);
    }

    // --- settings load before consumers register ---

    use crate::cloud_platform::CloudPlatform;
    use inference_providers::attested::tinfoil::verifier_port::{
        AtcBundle, PinSource, TinfoilVerifier, TinfoilVerifyError,
    };
    use services::attestation::tinfoil::TinfoilPolicyVerifier;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const EMPTY_PINS: &str = r#"{"chutes":{"families":[]}}"#;

    fn router_bundle() -> AtcBundle {
        serde_json::from_str(include_str!(
            "../../services/src/attestation/testdata/tinfoil/atc_bundle.json"
        ))
        .unwrap()
    }

    /// Serves `settings` as the runtime configuration's `settings` section, with an empty
    /// entry for every registered key it does not set (a document needs all of them).
    fn served(settings: serde_json::Value) -> ResponseTemplate {
        let mut section = serde_json::json!({
            "attested_3p": {},
            "tinfoil_trust": {},
            "attested_3p_pins": serde_json::from_str::<serde_json::Value>(EMPTY_PINS).unwrap(),
        });
        for (key, value) in settings.as_object().unwrap() {
            section[key] = value.clone();
        }
        ResponseTemplate::new(200)
            .insert_header("etag", "\"v1\"")
            .insert_header("cache-control", "no-store")
            .set_body_json(serde_json::json!({"version": 1, "settings": section}))
    }

    /// A cloud-platform client for `server`, with startup timing short enough for a test.
    fn platform(server: &MockServer, initial_attempts: u32) -> CloudPlatform {
        let client = cp_client::CpClient::new(
            &server.uri(),
            Some("sk-service".to_string()),
            &cp_client::CpClientConfig::default(),
            None,
        )
        .unwrap();
        CloudPlatform {
            client: Arc::new(client),
            catalog_ttl: Duration::from_secs(30),
            catalog_max_stale: Duration::from_secs(300),
            check_api_key_ttl: Duration::from_secs(60),
            runtime_config: cp_client::RuntimeConfigOptions {
                request_deadline: Duration::from_secs(2),
                initial_attempts,
                initial_pause: Duration::from_millis(10),
                not_ready_retry: Duration::from_millis(50),
                poll_interval_override: None,
            },
        }
    }

    async fn serve(server: &MockServer, template: ResponseTemplate) {
        Mock::given(method("GET"))
            .and(path(cp_client::runtime_config::RUNTIME_CONFIG_PATH))
            .respond_with(template)
            .mount(server)
            .await;
    }

    /// Runs the production startup helper against a cloud-platform serving `settings`, then
    /// verifies the recorded router through a verifier that shares
    /// the handle, as `init_tinfoil_with` wires it.
    async fn first_verify_with(
        settings: serde_json::Value,
    ) -> Result<PinSource, TinfoilVerifyError> {
        let server = MockServer::start().await;
        serve(&server, served(settings)).await;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let trust = crate::new_tinfoil_trust_handle();
        let pins = crate::new_attested_pins_handle();
        let platform = platform(&server, 1);
        let runtime = crate::runtime_settings::start(
            &pool,
            trust.clone(),
            pins.clone(),
            &platform,
            Arc::new(services::metrics::MockMetricsService),
        )
        .await;
        assert!(runtime.config.is_ready());
        let verifier = TinfoilPolicyVerifier::new(trust);
        verifier.verify_router(&router_bundle()).map(|r| r.source)
    }

    #[tokio::test]
    async fn served_router_sigstore_false_is_honoured_by_first_verify() {
        assert_eq!(
            first_verify_with(serde_json::json!({"tinfoil_trust": {"router_sigstore": false}}))
                .await
                .unwrap_err(),
            TinfoilVerifyError::UnknownRouterMeasurement
        );
    }

    #[tokio::test]
    async fn cloud_platform_down_at_startup_fails_closed_then_recovers() {
        let server = MockServer::start().await;
        serve(&server, ResponseTemplate::new(503)).await;
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let trust = crate::new_tinfoil_trust_handle();
        let pins = crate::new_attested_pins_handle();
        let platform = platform(&server, 1);
        let runtime = crate::runtime_settings::start(
            &pool,
            trust.clone(),
            pins.clone(),
            &platform,
            Arc::new(services::metrics::MockMetricsService),
        )
        .await;
        let config = runtime.config.clone();
        let verifier = TinfoilPolicyVerifier::new(trust.clone());
        // Cloud-platform down: no panic, not ready, and the Sigstore path stays off.
        assert!(!config.is_ready());
        assert_eq!(
            verifier.verify_router(&router_bundle()).unwrap_err(),
            TinfoilVerifyError::UnknownRouterMeasurement
        );
        assert_eq!(trust.load().version, 0);

        // It recovers; the background retry loads it.
        server.reset().await;
        serve(&server, served(serde_json::json!({}))).await;
        let mut loaded = config.subscribe();
        tokio::time::timeout(Duration::from_secs(10), loaded.wait_for(|s| s.is_some()))
            .await
            .expect("the retry loads the configuration")
            .unwrap();
        assert_eq!(trust.load().version, 1);
        assert!(trust.load().value.router_sigstore);
        assert_eq!(
            verifier.verify_router(&router_bundle()).unwrap().source,
            PinSource::SigstoreAtc
        );
    }

    /// Drives `init_tinfoil_with` after the settings loaded and returns the verifier it
    /// built (the session constructor refuses, so nothing is registered and nothing touches
    /// the network).
    async fn verifier_from_register(settings: serde_json::Value) -> Arc<TinfoilPolicyVerifier> {
        let server = MockServer::start().await;
        serve(&server, served(settings)).await;
        let pool = Arc::new(InferenceProviderPool::new(
            None,
            ExternalProvidersConfig::default(),
        ));
        let trust = crate::new_tinfoil_trust_handle();
        let pins = crate::new_attested_pins_handle();
        let platform = platform(&server, 1);
        let _runtime = crate::runtime_settings::start(
            &pool,
            trust.clone(),
            pins.clone(),
            &platform,
            Arc::new(services::metrics::MockMetricsService),
        )
        .await;
        let cfg = ExternalProvidersConfig {
            tinfoil_api_key: Some("k".to_string()),
            timeout_seconds: 5,
            ..Default::default()
        };
        let captured = std::sync::Mutex::new(None);
        let runtime = tinfoil::init_tinfoil_with(
            &cfg,
            trust,
            |_, verifier| {
                *captured.lock().unwrap() = Some(verifier);
                Err("no session in unit tests".to_string())
            },
            Arc::new(services::metrics::MockMetricsService),
        );
        assert!(runtime.is_none());
        let verifier = captured.lock().unwrap().take();
        verifier.expect("build_session was called")
    }

    #[tokio::test]
    async fn init_tinfoil_uses_preloaded_trust_handle() {
        let verifier = verifier_from_register(
            serde_json::json!({"tinfoil_trust": {"router_sigstore": false}}),
        )
        .await;
        assert_eq!(
            verifier.verify_router(&router_bundle()).unwrap_err(),
            TinfoilVerifyError::UnknownRouterMeasurement
        );

        let verifier = verifier_from_register(serde_json::json!({})).await;
        assert_eq!(
            verifier.verify_router(&router_bundle()).unwrap().source,
            PinSource::SigstoreAtc
        );
    }

    // --- served pins govern the live verifiers ---

    /// A runtime-configuration answer for `settings` (all keys given), under its own tag.
    fn doc_answer(n: u32, settings: serde_json::Value) -> ResponseTemplate {
        ResponseTemplate::new(200)
            .insert_header("etag", format!("\"d{n}\"").as_str())
            .insert_header("cache-control", "no-store")
            .set_body_json(serde_json::json!({"version": n, "settings": settings}))
    }

    fn pins_settings(pins: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "attested_3p": {},
            "tinfoil_trust": {"router_sigstore": false},
            "attested_3p_pins": pins,
        })
    }

    #[tokio::test]
    async fn served_chutes_pins_are_read_live_and_a_bad_or_missing_value_keeps_the_last_good_copy()
    {
        let server = MockServer::start().await;
        let served: serde_json::Value = serde_json::from_str(include_str!(
            "../../services/src/attestation/testdata/attested_pins/served.json"
        ))
        .unwrap();
        // A retired `tinfoil` member in the served value is ignored.
        let good =
            serde_json::json!({"chutes": served["chutes"].clone(), "tinfoil": {"router": []}});
        let revoked = serde_json::json!({"chutes": {"families": []}});
        serve(&server, doc_answer(1, pins_settings(revoked.clone()))).await;

        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let trust = crate::new_tinfoil_trust_handle();
        let pins = crate::new_attested_pins_handle();
        let platform = platform(&server, 1);
        let runtime = crate::runtime_settings::start(
            &pool,
            trust.clone(),
            pins.clone(),
            &platform,
            Arc::new(services::metrics::MockMetricsService),
        )
        .await;
        let admitted = || !pins.load().value.chutes_policy.is_empty();

        // Loaded, but every pin is revoked.
        assert!(!admitted());
        let revoked_version = pins.load().version;

        // A new pin is live at the next refresh, with no restart.
        let mut n = 1;
        let mut serve_doc = |settings: serde_json::Value| {
            n += 1;
            let template = doc_answer(n, settings);
            let server = &server;
            async move {
                server.reset().await;
                serve(server, template).await;
            }
        };
        serve_doc(pins_settings(good.clone())).await;
        runtime.config.refresh().await.unwrap();
        assert!(admitted());
        let good_version = pins.load().version;
        assert!(good_version > revoked_version);

        // A zero Chutes RTMR3, and a document without the key, are refused whole.
        let mut zero = good.clone();
        zero["chutes"]["families"][0]["rtmr3"] = serde_json::json!("0".repeat(96));
        serve_doc(pins_settings(zero)).await;
        assert_eq!(
            runtime.config.refresh().await.unwrap_err().kind(),
            "invalid"
        );
        let mut missing = pins_settings(good.clone());
        missing.as_object_mut().unwrap().remove("attested_3p_pins");
        serve_doc(missing).await;
        assert_eq!(
            runtime.config.refresh().await.unwrap_err().kind(),
            "invalid"
        );
        assert_eq!(pins.load().version, good_version);
        assert!(admitted());

        // The revocation reaches the same handle at the next refresh.
        serve_doc(pins_settings(revoked)).await;
        runtime.config.refresh().await.unwrap();
        assert!(!admitted());
    }

    #[tokio::test]
    async fn before_the_first_load_chutes_refuses() {
        let pins = crate::new_attested_pins_handle();
        assert_eq!(pins.load().version, 0);
        assert!(pins.load().value.chutes_policy.is_empty());
    }
}
