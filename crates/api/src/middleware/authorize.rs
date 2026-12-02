//! Where the key and credit decision for an inference request comes from: always the
//! platform API, called with the caller's own credential. When it cannot answer (error,
//! timeout, open breaker) the request gets 503.
//!
//! The per-key request limiter is not part of this decision and stays local. A platform
//! API answer is turned into the status and body the local checks gave for the same case.

use std::sync::Arc;
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use database::cp_client::{Authorization, Authorizer, CpError};
use services::metrics::MetricsServiceTrait;

use crate::models::ErrorResponse;

/// The rejection shape the usage checks use.
pub type Rejection = super::usage::UsageRejection;

pub const METRIC_AUTHORIZE_CP_ERRORS: &str = "cloud_api.authorize.cp_errors";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizeConfig {
    pub timeout: Duration,
}

impl Default for AuthorizeConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_millis(1000),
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
        Ok(config)
    }
}

/// The platform decision for requests.
pub struct Admission {
    authorizer: Arc<Authorizer>,
    metrics: Arc<dyn MetricsServiceTrait>,
}

impl Admission {
    /// `None` when no platform client is configured (the server binary refuses to start
    /// without one; only tests run that way).
    pub fn build(
        config: &AuthorizeConfig,
        cloud_platform: Option<&crate::cloud_platform::CloudPlatform>,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Option<Arc<Self>> {
        let cloud_platform = cloud_platform?;
        Some(Arc::new(Self::new(
            Arc::new(Authorizer::new(
                cloud_platform.client.clone(),
                config.timeout,
            )),
            metrics,
        )))
    }

    pub fn new(authorizer: Arc<Authorizer>, metrics: Arc<dyn MetricsServiceTrait>) -> Self {
        Self {
            authorizer,
            metrics,
        }
    }

    /// The decision for one request: the platform's answer, or 503 when it cannot answer.
    pub async fn decide(&self, bearer: Option<&str>) -> Result<(), Rejection> {
        match self.ask(bearer).await {
            Ok(answer) => answer,
            Err(error) => {
                self.count_cp_error(&error);
                Err(unavailable())
            }
        }
    }

    async fn ask(&self, bearer: Option<&str>) -> Result<Result<(), Rejection>, CpError> {
        let bearer = bearer.ok_or(CpError::NoCallerCredential)?;
        let authorization = self.authorizer.authorize(bearer).await?;
        into_outcome(authorization)
    }

    fn count_cp_error(&self, error: &CpError) {
        let kind = format!("kind:{}", error.kind());
        self.metrics
            .record_count(METRIC_AUTHORIZE_CP_ERRORS, 1, &[&kind]);
        tracing::warn!(error_kind = error.kind(), "platform authorize unavailable");
    }
}

/// The local path's answer for the case the platform API decided. A refusal
/// whose body cannot be read is an error, not a decision.
fn into_outcome(authorization: Authorization) -> Result<Result<(), Rejection>, CpError> {
    match authorization {
        Authorization::Allowed(_) => Ok(Ok(())),
        Authorization::PaymentRequired(body) => {
            let parsed: ErrorResponse =
                serde_json::from_slice(&body).map_err(|_| CpError::Decode)?;
            Ok(Err((
                StatusCode::PAYMENT_REQUIRED,
                HeaderMap::new(),
                Json(parsed),
            )))
        }
        Authorization::Unauthorized => Ok(Err((
            StatusCode::UNAUTHORIZED,
            HeaderMap::new(),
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
        HeaderMap::new(),
        Json(ErrorResponse::new(
            "Key verification is temporarily unavailable".to_string(),
            "service_unavailable".to_string(),
        )),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    use services::metrics::capturing::CapturingMetricsService;
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn the_timeout_defaults_to_one_second_and_bad_values_name_the_setting() {
        let config = AuthorizeConfig::from_lookup(|_| None).unwrap();
        assert_eq!(config.timeout, Duration::from_millis(1000));
        let config = AuthorizeConfig::from_lookup(|name| {
            (name == "ADMISSION_AUTHORIZE_TIMEOUT_MS").then(|| "250".to_string())
        })
        .unwrap();
        assert_eq!(config.timeout, Duration::from_millis(250));
        for bad in ["0", "60001", "secret-looking"] {
            let error = AuthorizeConfig::from_lookup(|name| {
                (name == "ADMISSION_AUTHORIZE_TIMEOUT_MS").then(|| bad.to_string())
            })
            .unwrap_err();
            assert!(error.contains("ADMISSION_AUTHORIZE_TIMEOUT_MS"), "{error}");
            assert!(!error.contains("secret-looking"), "{error}");
        }
    }

    #[test]
    fn without_a_platform_client_nothing_is_built() {
        let metrics = Arc::new(CapturingMetricsService::new());
        assert!(Admission::build(&AuthorizeConfig::default(), None, metrics).is_none());
    }

    fn local_reject(status: StatusCode, message: &str, kind: &str) -> Rejection {
        (
            status,
            HeaderMap::new(),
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

    fn setup(server: &MockServer, timeout: Duration) -> (Admission, Arc<CapturingMetricsService>) {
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
            Admission::new(Arc::new(Authorizer::new(client, timeout)), metrics.clone()),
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
        {
            for (status, message, kind) in local_refusals() {
                let server = MockServer::start().await;
                let local = local_reject(status, message, kind);
                let wire = serde_json::to_string(&local.2 .0).unwrap();
                serve(&server, ResponseTemplate::new(402).set_body_string(wire)).await;
                let (admission, _) = setup(&server, Duration::from_secs(1));
                let got = admission.decide(Some("sk-a")).await.unwrap_err();
                assert_eq!(body_of(got).await, body_of(local).await, "{kind}");
            }

            let server = MockServer::start().await;
            serve(&server, ResponseTemplate::new(200).set_body_string(ALLOWED)).await;
            let (admission, _) = setup(&server, Duration::from_secs(1));
            assert!(admission.decide(Some("sk-a")).await.is_ok());

            let server = MockServer::start().await;
            serve(&server, ResponseTemplate::new(401)).await;
            let (admission, _) = setup(&server, Duration::from_secs(1));
            let got = admission.decide(Some("sk-a")).await.unwrap_err();
            let local = local_reject(
                StatusCode::UNAUTHORIZED,
                "Invalid or expired API key",
                "invalid_api_key",
            );
            assert_eq!(body_of(got).await, body_of(local).await);
        }
    }

    #[tokio::test]
    async fn a_platform_that_cannot_answer_gives_503() {
        for template in [
            ResponseTemplate::new(500),
            ResponseTemplate::new(200).set_body_string("not json"),
            ResponseTemplate::new(402).set_body_string("not json"),
            ResponseTemplate::new(429),
            ResponseTemplate::new(200).set_delay(Duration::from_secs(5)),
        ] {
            let server = MockServer::start().await;
            serve(&server, template).await;
            let (admission, metrics) = setup(&server, Duration::from_millis(100));
            let got = admission.decide(Some("sk-a")).await.unwrap_err();
            assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(got.2 .0.error.r#type, "service_unavailable");
            assert!(metrics
                .get_metrics()
                .iter()
                .any(|m| m.name == METRIC_AUTHORIZE_CP_ERRORS));
        }
        // No caller credential in scope is the same refusal.
        let server = MockServer::start().await;
        let (admission, _) = setup(&server, Duration::from_secs(1));
        let got = admission.decide(None).await.unwrap_err();
        assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
    }
}
