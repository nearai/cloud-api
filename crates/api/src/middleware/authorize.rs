//! Where the key and credit decision for an inference request comes from.
//!
//! `ADMISSION_AUTHORIZE` selects:
//! - `local` (default): the local checks decide and the platform API is never
//!   called. Nothing in this module is constructed.
//! - `shadow`: the local checks decide. For a sampled share of requests the
//!   platform API decision is fetched in a spawned task that nothing waits
//!   for, and only a counter comparing the two outcomes is recorded.
//! - `cp_with_local_fallback`: the platform API decides; when it cannot answer
//!   (error, timeout, open breaker) the local checks decide.
//! - `cp`: the platform API decides; when it cannot answer the request gets 503.
//!
//! The per-key request limiter and the organization admission policy are not
//! part of this decision and always stay local. A platform API answer is
//! turned into exactly the status and body the local checks give for the same
//! case.

use std::future::Future;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::Json;
use database::cp_client::{Authorization, Authorizer, CpError};
use services::metrics::MetricsServiceTrait;
use tokio::sync::Semaphore;

use crate::models::ErrorResponse;

/// The rejection shape the usage checks use.
pub type Rejection = (StatusCode, Json<ErrorResponse>);

pub const METRIC_AUTHORIZE_SHADOW: &str = "cloud_api.authorize.shadow";
pub const METRIC_AUTHORIZE_CP_ERRORS: &str = "cloud_api.authorize.cp_errors";

/// Shadow comparisons in flight at once; beyond it a sampled request is not
/// compared, so a slow the platform API never accumulates tasks.
const MAX_SHADOW_IN_FLIGHT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthorizeMode {
    Local,
    Shadow,
    CpWithLocalFallback,
    Cp,
}

impl AuthorizeMode {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "local" => Ok(Self::Local),
            "shadow" => Ok(Self::Shadow),
            "cp_with_local_fallback" => Ok(Self::CpWithLocalFallback),
            "cp" => Ok(Self::Cp),
            _ => Err(
                "ADMISSION_AUTHORIZE must be one of local, shadow, cp_with_local_fallback, cp"
                    .to_string(),
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizeConfig {
    pub mode: AuthorizeMode,
    pub timeout: Duration,
    /// Share of requests compared in `shadow`, 0 to 100.
    pub shadow_sample_pct: u8,
}

impl Default for AuthorizeConfig {
    fn default() -> Self {
        Self {
            mode: AuthorizeMode::Local,
            timeout: Duration::from_millis(1000),
            shadow_sample_pct: 1,
        }
    }
}

impl AuthorizeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Errors name the setting, never its value.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mut config = Self::default();
        if let Some(value) = get("ADMISSION_AUTHORIZE").filter(|v| !v.trim().is_empty()) {
            config.mode = AuthorizeMode::parse(value.trim())?;
        }
        if let Some(value) = get("ADMISSION_AUTHORIZE_TIMEOUT_MS").filter(|v| !v.trim().is_empty())
        {
            let ms: u64 = value
                .trim()
                .parse()
                .map_err(|_| "ADMISSION_AUTHORIZE_TIMEOUT_MS must be a whole number".to_string())?;
            if ms == 0 || ms > 60_000 {
                return Err("ADMISSION_AUTHORIZE_TIMEOUT_MS must be between 1 and 60000".into());
            }
            config.timeout = Duration::from_millis(ms);
        }
        if let Some(value) = get("ADMISSION_SHADOW_SAMPLE_PCT").filter(|v| !v.trim().is_empty()) {
            let pct: u8 = value
                .trim()
                .parse()
                .ok()
                .filter(|pct| *pct <= 100)
                .ok_or("ADMISSION_SHADOW_SAMPLE_PCT must be a whole number from 0 to 100")?;
            config.shadow_sample_pct = pct;
        }
        Ok(config)
    }
}

/// The decision source for requests when `ADMISSION_AUTHORIZE` is not `local`.
pub struct Admission {
    mode: AuthorizeMode,
    authorizer: Arc<Authorizer>,
    sample_pct: u8,
    metrics: Arc<dyn MetricsServiceTrait>,
    shadow_slots: Arc<Semaphore>,
}

impl Admission {
    /// `Ok(None)` for `local`: nothing is built and no call is ever made.
    pub fn build(
        config: &AuthorizeConfig,
        cloud_platform: Option<&crate::cloud_platform::CloudPlatform>,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Result<Option<Arc<Self>>, String> {
        if config.mode == AuthorizeMode::Local {
            return Ok(None);
        }
        let cloud_platform = cloud_platform.ok_or(
            "ADMISSION_AUTHORIZE needs CLOUD_PLATFORM_URL and CLOUD_PLATFORM_API_KEY_FILE",
        )?;
        Ok(Some(Arc::new(Self::new(
            config.mode,
            Arc::new(Authorizer::new(
                cloud_platform.client.clone(),
                config.timeout,
            )),
            config.shadow_sample_pct,
            metrics,
        ))))
    }

    pub fn new(
        mode: AuthorizeMode,
        authorizer: Arc<Authorizer>,
        sample_pct: u8,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            mode,
            authorizer,
            sample_pct,
            metrics,
            shadow_slots: Arc::new(Semaphore::new(MAX_SHADOW_IN_FLIGHT)),
        }
    }

    /// The decision for one request. `local` is the existing local check; it
    /// is awaited only in the modes that use it.
    pub async fn decide(
        &self,
        bearer: Option<&str>,
        local: impl Future<Output = Result<(), Rejection>>,
    ) -> Result<(), Rejection> {
        match self.mode {
            AuthorizeMode::Local => local.await,
            AuthorizeMode::Shadow => {
                let local = local.await;
                if let Some(bearer) = bearer {
                    self.compare_in_background(bearer, &local);
                }
                local
            }
            AuthorizeMode::CpWithLocalFallback => match self.ask(bearer).await {
                Ok(answer) => answer,
                Err(error) => {
                    self.count_cp_error(&error, "fallback");
                    local.await
                }
            },
            AuthorizeMode::Cp => match self.ask(bearer).await {
                Ok(answer) => answer,
                Err(error) => {
                    self.count_cp_error(&error, "refused");
                    Err(unavailable())
                }
            },
        }
    }

    async fn ask(&self, bearer: Option<&str>) -> Result<Result<(), Rejection>, CpError> {
        let bearer = bearer.ok_or(CpError::NoCallerCredential)?;
        let authorization = self.authorizer.authorize(bearer).await?;
        into_outcome(authorization)
    }

    fn count_cp_error(&self, error: &CpError, action: &str) {
        let kind = format!("kind:{}", error.kind());
        let action = format!("action:{action}");
        self.metrics
            .record_count(METRIC_AUTHORIZE_CP_ERRORS, 1, &[&kind, &action]);
        tracing::warn!(
            error_kind = error.kind(),
            action,
            "platform authorize unavailable"
        );
    }

    /// Never awaited by the request: the call and the comparison run in their
    /// own task, and a request that finds no free slot is simply not compared.
    fn compare_in_background(&self, bearer: &str, local: &Result<(), Rejection>) {
        if !sampled(self.sample_pct, unit_interval()) {
            return;
        }
        let Ok(permit) = self.shadow_slots.clone().try_acquire_owned() else {
            return;
        };
        let authorizer = self.authorizer.clone();
        let metrics = self.metrics.clone();
        let bearer = bearer.to_owned();
        let local_status = local.as_ref().err().map(|(status, _)| *status);
        let local_type = local
            .as_ref()
            .err()
            .map(|(_, Json(body))| body.error.r#type.clone());
        tokio::spawn(async move {
            let _permit = permit;
            let cp = authorizer.authorize(&bearer).await;
            record_comparison(&*metrics, local_status, local_type.as_deref(), cp);
        });
    }
}

fn record_comparison(
    metrics: &dyn MetricsServiceTrait,
    local_status: Option<StatusCode>,
    local_type: Option<&str>,
    cp: Result<Authorization, CpError>,
) {
    let local_label = local_status.unwrap_or(StatusCode::OK).as_u16();
    let (cp_label, kind) = match &cp {
        Err(error) => ("error".to_string(), error.kind()),
        Ok(answer) => {
            let status = answer.status();
            let agrees = status == local_status.unwrap_or(StatusCode::OK)
                && match answer {
                    Authorization::PaymentRequired(body) => {
                        error_type(body).as_deref() == local_type
                    }
                    _ => true,
                };
            (
                status.as_u16().to_string(),
                if agrees { "match" } else { "mismatch" },
            )
        }
    };
    metrics.record_count(
        METRIC_AUTHORIZE_SHADOW,
        1,
        &[
            &format!("local_status:{local_label}"),
            &format!("cp_status:{cp_label}"),
            &format!("kind:{kind}"),
        ],
    );
}

fn error_type(body: &[u8]) -> Option<String> {
    serde_json::from_slice::<ErrorResponse>(body)
        .ok()
        .map(|parsed| parsed.error.r#type)
}

/// The local path's answer for the case the platform API decided. A refusal
/// whose body cannot be read is an error, not a decision.
fn into_outcome(authorization: Authorization) -> Result<Result<(), Rejection>, CpError> {
    match authorization {
        Authorization::Allowed(_) => Ok(Ok(())),
        Authorization::PaymentRequired(body) => {
            let parsed: ErrorResponse =
                serde_json::from_slice(&body).map_err(|_| CpError::Decode)?;
            Ok(Err((StatusCode::PAYMENT_REQUIRED, Json(parsed))))
        }
        Authorization::Unauthorized => Ok(Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse::new(
                "Invalid or expired API key".to_string(),
                "invalid_api_key".to_string(),
            )),
        ))),
    }
}

fn unavailable() -> Rejection {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse::new(
            "Key verification is temporarily unavailable".to_string(),
            "service_unavailable".to_string(),
        )),
    )
}

fn sampled(pct: u8, unit: f64) -> bool {
    unit * 100.0 < f64::from(pct)
}

/// A random number in [0, 1). Sampling only has to be spread out, so the std
/// hasher's per-instance random seed is enough.
fn unit_interval() -> f64 {
    let bits = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    use services::metrics::capturing::CapturingMetricsService;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn lookup(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[test]
    fn defaults_are_local_one_second_one_percent() {
        let config = AuthorizeConfig::from_lookup(|_| None).unwrap();
        assert_eq!(config.mode, AuthorizeMode::Local);
        assert_eq!(config.timeout, Duration::from_millis(1000));
        assert_eq!(config.shadow_sample_pct, 1);
        assert_eq!(config, AuthorizeConfig::default());
    }

    #[test]
    fn every_mode_and_setting_parses_and_bad_values_name_the_setting() {
        for (text, mode) in [
            ("local", AuthorizeMode::Local),
            ("shadow", AuthorizeMode::Shadow),
            ("cp_with_local_fallback", AuthorizeMode::CpWithLocalFallback),
            ("cp", AuthorizeMode::Cp),
        ] {
            assert_eq!(AuthorizeMode::parse(text), Ok(mode));
        }
        let config = AuthorizeConfig::from_lookup(lookup(&[
            ("ADMISSION_AUTHORIZE", "shadow"),
            ("ADMISSION_AUTHORIZE_TIMEOUT_MS", "250"),
            ("ADMISSION_SHADOW_SAMPLE_PCT", "100"),
        ]))
        .unwrap();
        assert_eq!(config.mode, AuthorizeMode::Shadow);
        assert_eq!(config.timeout, Duration::from_millis(250));
        assert_eq!(config.shadow_sample_pct, 100);

        for (pairs, setting) in [
            (
                &[("ADMISSION_AUTHORIZE", "sk-secret-looking")][..],
                "ADMISSION_AUTHORIZE",
            ),
            (
                &[("ADMISSION_AUTHORIZE_TIMEOUT_MS", "0")][..],
                "ADMISSION_AUTHORIZE_TIMEOUT_MS",
            ),
            (
                &[("ADMISSION_SHADOW_SAMPLE_PCT", "101")][..],
                "ADMISSION_SHADOW_SAMPLE_PCT",
            ),
        ] {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            let error = AuthorizeConfig::from_lookup(|name| {
                pairs
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone())
            })
            .unwrap_err();
            assert!(error.contains(setting), "{error}");
            assert!(!error.contains("sk-secret"), "{error}");
        }
    }

    #[test]
    fn local_mode_builds_nothing_and_other_modes_need_the_client() {
        let metrics = Arc::new(CapturingMetricsService::new());
        assert!(
            Admission::build(&AuthorizeConfig::default(), None, metrics.clone())
                .unwrap()
                .is_none()
        );
        let shadow = AuthorizeConfig {
            mode: AuthorizeMode::Shadow,
            ..AuthorizeConfig::default()
        };
        assert!(Admission::build(&shadow, None, metrics).is_err());
    }

    #[test]
    fn sampling_follows_the_percentage() {
        assert!(!sampled(0, 0.0));
        assert!(sampled(100, 0.999_999));
        assert!(sampled(1, 0.009));
        assert!(!sampled(1, 0.011));
    }

    fn local_reject(status: StatusCode, message: &str, kind: &str) -> Rejection {
        (
            status,
            Json(ErrorResponse::new(message.to_string(), kind.to_string())),
        )
    }

    async fn body_of(rejection: Rejection) -> (StatusCode, Vec<u8>) {
        let response = rejection.into_response();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, bytes.to_vec())
    }

    fn setup(
        server: &MockServer,
        mode: AuthorizeMode,
        pct: u8,
        timeout: Duration,
    ) -> (Admission, Arc<CapturingMetricsService>) {
        let metrics = Arc::new(CapturingMetricsService::new());
        let client = Arc::new(
            database::cp_client::CpClient::new(
                &server.uri(),
                Some("sk-service".to_string()),
                &database::cp_client::CpClientConfig::default(),
                None,
            )
            .unwrap(),
        );
        (
            Admission::new(
                mode,
                Arc::new(Authorizer::new(client, timeout)),
                pct,
                metrics.clone(),
            ),
            metrics,
        )
    }

    const ALLOWED: &str =
        r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k"}"#;

    /// Every refusal the local checks produce, as (status, message, type).
    fn local_refusals() -> Vec<(StatusCode, &'static str, &'static str)> {
        vec![
            (
                StatusCode::PAYMENT_REQUIRED,
                "No credits available. Please purchase credits to use the API.",
                "no_credits",
            ),
            (
                StatusCode::PAYMENT_REQUIRED,
                "Credit limit exceeded. Spent: $2.00, Limit: $1.00. Please purchase more credits.",
                "insufficient_credits",
            ),
            (
                StatusCode::PAYMENT_REQUIRED,
                "API key spend limit exceeded. Spent: $2.00, Limit: $1.00",
                "api_key_limit_exceeded",
            ),
            (
                StatusCode::PAYMENT_REQUIRED,
                "No spending limit configured. Please contact support to set up credits.",
                "no_limit_configured",
            ),
        ]
    }

    async fn serve(server: &MockServer, template: ResponseTemplate) {
        Mock::given(any())
            .respond_with(template)
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn each_cp_outcome_gives_the_status_and_body_the_local_path_gives() {
        for mode in [AuthorizeMode::Cp, AuthorizeMode::CpWithLocalFallback] {
            for (status, message, kind) in local_refusals() {
                let server = MockServer::start().await;
                let local = local_reject(status, message, kind);
                let wire = serde_json::to_string(&local.1 .0).unwrap();
                serve(&server, ResponseTemplate::new(402).set_body_string(wire)).await;
                let (admission, _) = setup(&server, mode, 0, Duration::from_secs(1));
                let got = admission
                    .decide(Some("sk-a"), async { panic!("local must not run") })
                    .await
                    .unwrap_err();
                assert_eq!(body_of(got).await, body_of(local).await, "{kind}");
            }

            let server = MockServer::start().await;
            serve(&server, ResponseTemplate::new(200).set_body_string(ALLOWED)).await;
            let (admission, _) = setup(&server, mode, 0, Duration::from_secs(1));
            assert!(admission
                .decide(Some("sk-a"), async { panic!("local must not run") })
                .await
                .is_ok());

            let server = MockServer::start().await;
            serve(&server, ResponseTemplate::new(401)).await;
            let (admission, _) = setup(&server, mode, 0, Duration::from_secs(1));
            let got = admission
                .decide(Some("sk-a"), async { panic!("local must not run") })
                .await
                .unwrap_err();
            let local = local_reject(
                StatusCode::UNAUTHORIZED,
                "Invalid or expired API key",
                "invalid_api_key",
            );
            assert_eq!(body_of(got).await, body_of(local).await);
        }
    }

    #[tokio::test]
    async fn cp_mode_answers_503_when_cloud_platform_cannot() {
        for template in [
            ResponseTemplate::new(500),
            ResponseTemplate::new(200).set_body_string("not json"),
            ResponseTemplate::new(402).set_body_string("not json"),
            ResponseTemplate::new(429),
            ResponseTemplate::new(200).set_delay(Duration::from_secs(5)),
        ] {
            let server = MockServer::start().await;
            serve(&server, template).await;
            let (admission, metrics) =
                setup(&server, AuthorizeMode::Cp, 0, Duration::from_millis(100));
            let got = admission
                .decide(Some("sk-a"), async { panic!("local must not run") })
                .await
                .unwrap_err();
            assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(got.1 .0.error.r#type, "service_unavailable");
            assert!(metrics
                .get_metrics()
                .iter()
                .any(|m| m.name == METRIC_AUTHORIZE_CP_ERRORS));
        }
        // No caller credential in scope is the same refusal.
        let server = MockServer::start().await;
        let (admission, _) = setup(&server, AuthorizeMode::Cp, 0, Duration::from_secs(1));
        let got = admission.decide(None, async { Ok(()) }).await.unwrap_err();
        assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn fallback_mode_uses_the_local_answer_when_cloud_platform_cannot() {
        for template in [
            ResponseTemplate::new(503),
            ResponseTemplate::new(200).set_delay(Duration::from_secs(5)),
        ] {
            let server = MockServer::start().await;
            serve(&server, template).await;
            let (admission, _) = setup(
                &server,
                AuthorizeMode::CpWithLocalFallback,
                0,
                Duration::from_millis(100),
            );
            assert!(admission
                .decide(Some("sk-a"), async { Ok(()) })
                .await
                .is_ok());
            let got = admission
                .decide(Some("sk-a"), async {
                    Err(local_reject(
                        StatusCode::PAYMENT_REQUIRED,
                        "m",
                        "no_credits",
                    ))
                })
                .await
                .unwrap_err();
            assert_eq!(got.0, StatusCode::PAYMENT_REQUIRED);
        }
    }

    #[tokio::test]
    async fn shadow_mode_returns_the_local_answer_and_records_one_comparison() {
        let server = MockServer::start().await;
        serve(&server, ResponseTemplate::new(200).set_body_string(ALLOWED)).await;
        let (admission, metrics) =
            setup(&server, AuthorizeMode::Shadow, 100, Duration::from_secs(1));
        let local_calls = AtomicUsize::new(0);
        let got = admission
            .decide(Some("sk-a"), async {
                local_calls.fetch_add(1, Ordering::SeqCst);
                Err(local_reject(
                    StatusCode::PAYMENT_REQUIRED,
                    "m",
                    "no_credits",
                ))
            })
            .await
            .unwrap_err();
        assert_eq!(got.0, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(local_calls.load(Ordering::SeqCst), 1);
        let tags = wait_for_comparison(&metrics).await;
        assert_eq!(
            tags,
            vec![
                "local_status:402".to_string(),
                "cp_status:200".to_string(),
                "kind:mismatch".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn shadow_mode_never_waits_for_cloud_platform_and_labels_errors() {
        let server = MockServer::start().await;
        serve(
            &server,
            ResponseTemplate::new(200)
                .set_body_string(ALLOWED)
                .set_delay(Duration::from_millis(400)),
        )
        .await;
        let (admission, metrics) =
            setup(&server, AuthorizeMode::Shadow, 100, Duration::from_secs(2));
        let started = std::time::Instant::now();
        assert!(admission
            .decide(Some("sk-a"), async { Ok(()) })
            .await
            .is_ok());
        assert!(started.elapsed() < Duration::from_millis(200));
        let tags = wait_for_comparison(&metrics).await;
        assert_eq!(tags[1..], ["cp_status:200", "kind:match"]);

        // A failing the platform API leaves the answer untouched and is counted.
        let server = MockServer::start().await;
        serve(&server, ResponseTemplate::new(500)).await;
        let (admission, metrics) =
            setup(&server, AuthorizeMode::Shadow, 100, Duration::from_secs(1));
        assert!(admission
            .decide(Some("sk-a"), async { Ok(()) })
            .await
            .is_ok());
        let tags = wait_for_comparison(&metrics).await;
        assert_eq!(
            tags,
            vec![
                "local_status:200".to_string(),
                "cp_status:error".to_string(),
                "kind:status".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn shadow_mode_at_zero_percent_makes_no_call() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(ALLOWED))
            .expect(0)
            .mount(&server)
            .await;
        let (admission, metrics) = setup(&server, AuthorizeMode::Shadow, 0, Duration::from_secs(1));
        for _ in 0..20 {
            assert!(admission
                .decide(Some("sk-a"), async { Ok(()) })
                .await
                .is_ok());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(metrics.get_metrics().is_empty());
    }

    #[tokio::test]
    async fn local_mode_runs_only_the_local_check() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        let (admission, _) = setup(&server, AuthorizeMode::Local, 100, Duration::from_secs(1));
        assert!(admission
            .decide(Some("sk-a"), async { Ok(()) })
            .await
            .is_ok());
    }

    async fn wait_for_comparison(metrics: &CapturingMetricsService) -> Vec<String> {
        for _ in 0..100 {
            if let Some(found) = metrics
                .get_metrics()
                .iter()
                .find(|m| m.name == METRIC_AUTHORIZE_SHADOW)
            {
                return found.tags.clone();
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("no comparison recorded");
    }
}
