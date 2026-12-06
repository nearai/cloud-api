//! Where the key and credit decision for an API-key request comes from: always the
//! platform API, called with the caller's own credential. Its answer is the key, its
//! workspace and organization, their status and settings, and the credit decision. When it
//! cannot answer (error, timeout, open breaker) the request gets 503.
//!
//! The per-key request limiter is not part of this decision and stays local. A platform
//! API answer is turned into the status and body the local checks gave for the same case.

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::Json;
use database::cp_client::{Authorization, Authorizer, CpError, Grant, Scope};
use services::metrics::MetricsServiceTrait;

use super::auth::AuthenticatedApiKey;
use crate::models::ErrorResponse;

/// The rejection shape of the key middleware.
pub type AuthRejection = (StatusCode, Json<ErrorResponse>);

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

    /// Authenticates one API key with the platform API: its grant, or the rejection the
    /// local checks gave for the same case (401 for a key that is not valid, 402 for a
    /// refused credit or spend check) and 503 when the platform cannot answer.
    pub async fn authenticate(&self, bearer: &str) -> Result<AuthenticatedApiKey, AuthRejection> {
        self.authenticate_scoped(bearer, Scope::Full).await
    }

    /// [`Self::authenticate`] for a route that is not metered: with [`Scope::Identity`] the
    /// platform answers the key and its fields and never refuses for credit or spend.
    pub async fn authenticate_scoped(
        &self,
        bearer: &str,
        scope: Scope,
    ) -> Result<AuthenticatedApiKey, AuthRejection> {
        let authorization = match self.authorizer.authorize_scoped(bearer, scope).await {
            Ok(authorization) => authorization,
            Err(error) => {
                self.count_cp_error(&error);
                return Err(unavailable());
            }
        };
        match authorization {
            Authorization::Allowed(grant) => match authenticated_from(grant) {
                Some(decided) => decided,
                None => {
                    // An answer whose ids are not UUIDs cannot be used.
                    self.count_cp_error(&CpError::Decode);
                    Err(unavailable())
                }
            },
            Authorization::PaymentRequired(body) => {
                match serde_json::from_slice::<ErrorResponse>(&body) {
                    Ok(parsed) => Err((StatusCode::PAYMENT_REQUIRED, Json(parsed))),
                    Err(_) => {
                        self.count_cp_error(&CpError::Decode);
                        Err(unavailable())
                    }
                }
            }
            Authorization::Unauthorized => Err((
                StatusCode::UNAUTHORIZED,
                Json(ErrorResponse::new(
                    "Invalid or expired API key".to_string(),
                    "invalid_api_key".to_string(),
                )),
            )),
        }
    }

    fn count_cp_error(&self, error: &CpError) {
        let kind = format!("kind:{}", error.kind());
        self.metrics
            .record_count(METRIC_AUTHORIZE_CP_ERRORS, 1, &[&kind]);
        tracing::warn!(error_kind = error.kind(), "platform authorize unavailable");
    }
}

/// The identities and settings of an allowed request. A rejection when the answer reports
/// the key, its workspace or its organization as not active (the status the local lookup
/// checked), and `None` when an id in the answer is not a UUID.
fn authenticated_from(grant: Grant) -> Option<Result<AuthenticatedApiKey, AuthRejection>> {
    use services::organization::{Organization, OrganizationId};
    use services::request_policy::{LongContextPolicy, RequestPolicy};
    use services::workspace::{ApiKey, ApiKeyId, Workspace, WorkspaceId};

    let organization_id = uuid::Uuid::parse_str(&grant.organization_id).ok()?;
    let workspace_id = uuid::Uuid::parse_str(&grant.workspace_id).ok()?;
    let api_key_id = uuid::Uuid::parse_str(&grant.api_key_id).ok()?;
    let creator = services::auth::UserId(uuid::Uuid::parse_str(&grant.created_by_user_id).ok()?);
    let rejected = |message: &str| {
        Some(Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse::new(
                message.to_string(),
                "invalid_api_key".to_string(),
            )),
        )))
    };
    if !grant.api_key_active {
        return rejected("Invalid or expired API key");
    }
    if !grant.workspace_active || !grant.organization_active {
        return rejected("Workspace not found for API key");
    }
    let epoch = jiff::Timestamp::UNIX_EPOCH;
    let mut settings = serde_json::Map::new();
    settings.insert(
        "fallback_enabled".into(),
        serde_json::json!(grant.fallback_enabled),
    );
    if let Some(models) = &grant.allowed_models {
        settings.insert("allowed_models".into(), serde_json::json!(models));
    }
    let policy = RequestPolicy {
        allowed_models: grant
            .allowed_models
            .as_ref()
            .map(|models| Arc::new(models.iter().cloned().collect())),
        concurrent_limit: grant.concurrent_limit,
        long_context: LongContextPolicy {
            disabled_models: grant.long_context_disabled_models.iter().cloned().collect(),
            disabled_all: grant.long_context_disabled_all,
            blocked_model_names: grant.blocked_model_names.iter().cloned().collect(),
        },
    };
    Some(Ok(AuthenticatedApiKey {
        api_key: ApiKey {
            id: ApiKeyId(api_key_id.to_string()),
            key: None,
            key_prefix: String::new(),
            name: String::new(),
            workspace_id: WorkspaceId(workspace_id),
            created_by_user_id: creator.clone(),
            created_at: epoch,
            expires_at: None,
            last_used_at: None,
            is_active: true,
            deleted_at: None,
            spend_limit: grant.spend_limit,
            usage: None,
        },
        workspace: Workspace {
            id: WorkspaceId(workspace_id),
            name: String::new(),
            description: None,
            organization_id: OrganizationId(organization_id),
            created_by_user_id: creator.clone(),
            created_at: epoch,
            updated_at: epoch,
            is_active: true,
            settings: None,
        },
        organization: Organization {
            request_priority: grant.request_priority,
            id: OrganizationId(organization_id),
            name: String::new(),
            description: None,
            owner_id: creator,
            settings: serde_json::Value::Object(settings),
            is_active: true,
            created_at: epoch,
            updated_at: epoch,
        },
        policy: Some(Arc::new(policy)),
    }))
}

fn unavailable() -> AuthRejection {
    (
        StatusCode::SERVICE_UNAVAILABLE,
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

    fn local_reject(status: StatusCode, message: &str, kind: &str) -> AuthRejection {
        (
            status,
            Json(ErrorResponse::new(message.to_string(), kind.to_string())),
        )
    }

    async fn body_of(rejection: AuthRejection) -> (StatusCode, Vec<u8>) {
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

    const ORG: &str = "11111111-1111-4111-8111-111111111111";
    const WORKSPACE: &str = "22222222-2222-4222-8222-222222222222";
    const KEY: &str = "33333333-3333-4333-8333-333333333333";
    fn full_answer(extra: serde_json::Value) -> String {
        let mut body = serde_json::json!({
            "valid": true,
            "organization_id": ORG, "workspace_id": WORKSPACE, "api_key_id": KEY,
            "spend_limit": null, "concurrent_limit": null, "allowed_models": null,
            "fallback_enabled": true, "request_priority": 0,
            "created_by_user_id": "44444444-4444-4444-8444-444444444444",
            "api_key_active": true, "workspace_active": true, "organization_active": true,
            "long_context_disabled_models": [], "long_context_disabled_all": false,
            "blocked_model_names": []
        });
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body.to_string()
    }

    fn allowed() -> String {
        full_answer(serde_json::json!({}))
    }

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
                let wire = serde_json::to_string(&local.1 .0).unwrap();
                serve(&server, ResponseTemplate::new(402).set_body_string(wire)).await;
                let (admission, _) = setup(&server, Duration::from_secs(1));
                let got = admission.authenticate("sk-a").await.unwrap_err();
                assert_eq!(body_of(got).await, body_of(local).await, "{kind}");
            }

            let server = MockServer::start().await;
            serve(
                &server,
                ResponseTemplate::new(200).set_body_string(allowed()),
            )
            .await;
            let (admission, _) = setup(&server, Duration::from_secs(1));
            let granted = admission.authenticate("sk-a").await.unwrap();
            assert_eq!(granted.organization.id.0.to_string(), ORG);
            assert_eq!(granted.workspace.id.0.to_string(), WORKSPACE);
            assert_eq!(granted.api_key.id.0, KEY);

            let server = MockServer::start().await;
            serve(&server, ResponseTemplate::new(401)).await;
            let (admission, _) = setup(&server, Duration::from_secs(1));
            let got = admission.authenticate("sk-a").await.unwrap_err();
            let local = local_reject(
                StatusCode::UNAUTHORIZED,
                "Invalid or expired API key",
                "invalid_api_key",
            );
            assert_eq!(body_of(got).await, body_of(local).await);
        }
    }

    #[tokio::test]
    async fn the_answer_becomes_the_request_identity_and_settings() {
        let server = MockServer::start().await;
        serve(
            &server,
            ResponseTemplate::new(200).set_body_string(full_answer(serde_json::json!({
                "spend_limit": 900, "concurrent_limit": 4, "allowed_models": ["m1"],
                "fallback_enabled": false, "request_priority": 3,
                "long_context_disabled_models": ["x"]
            }))),
        )
        .await;
        let (admission, _) = setup(&server, Duration::from_secs(1));
        let granted = admission.authenticate("sk-a").await.unwrap();
        assert_eq!(granted.api_key.spend_limit, Some(900));
        assert_eq!(
            granted.api_key.created_by_user_id.0.to_string(),
            "44444444-4444-4444-8444-444444444444"
        );
        assert!(!granted.organization.fallback_enabled());
        assert_eq!(granted.organization.request_priority, 3);
        assert_eq!(
            granted.organization.allowed_models(),
            Some(["m1".to_string()].into_iter().collect())
        );
        let policy = granted.policy.expect("a policy");
        assert_eq!(policy.concurrent_limit, Some(4));
        assert!(!policy.long_context.allows("x"));
        assert!(policy.long_context.allows("y"));
        assert!(policy.allowed_models.as_ref().unwrap().contains("m1"));
    }

    #[tokio::test]
    async fn an_answer_with_ids_that_are_not_uuids_is_unusable() {
        let server = MockServer::start().await;
        serve(
            &server,
            ResponseTemplate::new(200)
                .set_body_string(full_answer(serde_json::json!({"organization_id": "o"}))),
        )
        .await;
        let (admission, _) = setup(&server, Duration::from_secs(1));
        let got = admission.authenticate("sk-a").await.unwrap_err();
        assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn an_inactive_key_workspace_or_organization_is_the_401_the_local_lookup_gave() {
        for (field, message) in [
            ("api_key_active", "Invalid or expired API key"),
            ("workspace_active", "Workspace not found for API key"),
            ("organization_active", "Workspace not found for API key"),
        ] {
            let server = MockServer::start().await;
            serve(
                &server,
                ResponseTemplate::new(200)
                    .set_body_string(full_answer(serde_json::json!({ field: false }))),
            )
            .await;
            let (admission, _) = setup(&server, Duration::from_secs(1));
            let got = admission.authenticate("sk-a").await.unwrap_err();
            assert_eq!(got.0, StatusCode::UNAUTHORIZED, "{field}");
            assert_eq!(got.1 .0.error.message, message);
            assert_eq!(got.1 .0.error.r#type, "invalid_api_key");
        }
    }

    #[tokio::test]
    async fn an_answer_missing_a_field_gives_503() {
        let server = MockServer::start().await;
        serve(
            &server,
            ResponseTemplate::new(200).set_body_string(
                r#"{"valid":true,"organization_id":"11111111-1111-4111-8111-111111111111",
                "workspace_id":"22222222-2222-4222-8222-222222222222",
                "api_key_id":"33333333-3333-4333-8333-333333333333"}"#,
            ),
        )
        .await;
        let (admission, _) = setup(&server, Duration::from_secs(1));
        let got = admission.authenticate("sk-a").await.unwrap_err();
        assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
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
            let got = admission.authenticate("sk-a").await.unwrap_err();
            assert_eq!(got.0, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(got.1 .0.error.r#type, "service_unavailable");
            assert!(metrics
                .get_metrics()
                .iter()
                .any(|m| m.name == METRIC_AUTHORIZE_CP_ERRORS));
        }
    }
}
