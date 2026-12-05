//! Where the key decision for an API-key request comes from: always the platform API.
//!
//! - A metered request (inference) is decided by one admission call
//!   (`POST /v1/admission/admit`, [`Admission::admit`]): the key, the credit, spend, rate and
//!   concurrency checks, the model access and the route, in one answer. Its 200 body becomes
//!   the request's [`RequestAdmission`]; a denial becomes the response the local checks gave
//!   for the same case.
//! - A request on a route that is not metered asks for the key's identity only
//!   (`POST /v1/check_api_key?scope=identity`, [`Admission::identify`]), which never refuses
//!   for credit or spend.
//!
//! When the platform cannot answer (faults on every attempt, timeout, open breaker) the request
//! gets 503. The per-key request limiter is not part of this decision and stays local.

use std::sync::Arc;
use std::time::Duration;

use axum::http::{header::RETRY_AFTER, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use cp_client::admit::{AdmitAllowed, AdmitDenied, ErrorCode};
use cp_client::admit_client::retry_after_secs;
use cp_client::{
    AdmitCall, AdmitClient, AdmitError, AdmitOutcome, Authorization, Authorizer, CpError, Grant,
};
use services::metrics::MetricsServiceTrait;
use uuid::Uuid;

use super::admission_ctx::RequestAdmission;
use super::admit_input::AdmitInput;
use super::auth::AuthenticatedApiKey;
use crate::models::ErrorResponse;

/// A refusal of the key middleware: status, body and, for a refusal the platform gave a retry
/// hint, `Retry-After` in seconds.
#[derive(Debug, Clone)]
pub struct AuthRejection {
    pub status: StatusCode,
    pub body: ErrorResponse,
    pub retry_after_secs: Option<u64>,
}

impl AuthRejection {
    pub fn new(status: StatusCode, message: &str, error_type: &str) -> Self {
        Self::of(
            status,
            ErrorResponse::new(message.to_string(), error_type.to_string()),
        )
    }

    pub fn of(status: StatusCode, body: ErrorResponse) -> Self {
        Self {
            status,
            body,
            retry_after_secs: None,
        }
    }

    fn retry_after(mut self, secs: Option<u64>) -> Self {
        self.retry_after_secs = secs;
        self
    }
}

impl IntoResponse for AuthRejection {
    fn into_response(self) -> Response {
        let mut response = (self.status, Json(self.body)).into_response();
        if let Some(secs) = self.retry_after_secs {
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(secs));
        }
        response
    }
}

pub const METRIC_AUTHORIZE_CP_ERRORS: &str = "cloud_api.authorize.cp_errors";
/// One admission per metered request, by outcome (`allowed`, `denied`, `unavailable`,
/// `unusable`, `invalid_request`) and, for a denial, its contract code.
pub const METRIC_ADMIT_OUTCOME: &str = "cloud_api.admit.outcome";
/// A metered request refused before admission, by reason: its body names no single model
/// (`no_model`, `duplicate_model`, `malformed_body`, `malformed_form`) or the request lacks
/// what admission reads (`no_request_id`, `unmatched_path`, `no_body`). No ids.
pub const METRIC_ADMIT_UNADMITTED: &str = "cloud_api.admit.unadmitted";
/// An admission served as `degraded_allow` (the budget store was down). No labels.
pub const METRIC_ADMIT_DEGRADED_ALLOW: &str = "cloud_api.admit.degraded_allow";
/// Route candidates the admit answer named with a provider type this build does not know.
pub const METRIC_ADMIT_ROUTE_UNKNOWN_PROVIDER: &str = "cloud_api.admit.route_unknown_provider";

/// The deadline of the identity check (`check_api_key`). The admission call's timing comes
/// from the runtime configuration instead.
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

/// The platform's decisions for requests.
pub struct Admission {
    authorizer: Arc<Authorizer>,
    admit: AdmitClient,
    metrics: Arc<dyn MetricsServiceTrait>,
}

impl Admission {
    pub fn build(
        config: &AuthorizeConfig,
        cloud_platform: &crate::cloud_platform::CloudPlatform,
        runtime_config: &cp_client::RuntimeConfig,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Arc<Self> {
        let runtime_config = runtime_config.clone();
        Arc::new(Self::new(
            Arc::new(Authorizer::new(
                cloud_platform.client.clone(),
                config.timeout,
            )),
            AdmitClient::new(
                cloud_platform.client.clone(),
                Arc::new(move || runtime_config.client_tunables()),
                AdmitClient::new_incarnation(),
            ),
            metrics,
        ))
    }

    pub fn new(
        authorizer: Arc<Authorizer>,
        admit: AdmitClient,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            authorizer,
            admit,
            metrics,
        }
    }

    /// Admits one metered request: the key context and the admission, or the refusal the
    /// local checks gave for the same case, or 503 when the platform cannot answer.
    pub async fn admit(
        &self,
        bearer: &str,
        request_id: Uuid,
        input: &AdmitInput,
    ) -> Result<(AuthenticatedApiKey, Arc<RequestAdmission>), AuthRejection> {
        let call = AdmitCall {
            request_id,
            key_credential: bearer,
            product: input.family.product(),
            model: &input.model,
            input_bytes: input.input_bytes,
            max_tokens: input.max_tokens,
        };
        match self.admit.admit(&call).await {
            Ok(AdmitOutcome::Allowed(allowed)) => {
                self.count_admit("allowed", None);
                if allowed.decision == cp_client::admit::Decision::DegradedAllow {
                    self.metrics
                        .record_count(METRIC_ADMIT_DEGRADED_ALLOW, 1, &[]);
                }
                if allowed.route_unknown_provider > 0 {
                    self.metrics.record_count(
                        METRIC_ADMIT_ROUTE_UNKNOWN_PROVIDER,
                        i64::from(allowed.route_unknown_provider),
                        &[],
                    );
                }
                let authenticated = authenticated_from_admit(&allowed);
                Ok((
                    authenticated,
                    Arc::new(RequestAdmission::new(*allowed, 0, request_id)),
                ))
            }
            Ok(AdmitOutcome::Denied { denial, .. }) => {
                self.count_admit("denied", Some(denial.code));
                Err(refusal(&denial, input, request_id))
            }
            Err(error) => {
                let outcome = match &error {
                    AdmitError::InvalidRequest => "invalid_request",
                    AdmitError::Unavailable { .. } => "unavailable",
                    AdmitError::Unusable { .. } => "unusable",
                };
                self.count_admit(outcome, None);
                tracing::warn!(
                    outcome,
                    error_kind = error.kind(),
                    "Admission gave no decision"
                );
                Err(match error {
                    AdmitError::InvalidRequest => invalid_request(),
                    AdmitError::Unavailable { .. } | AdmitError::Unusable { .. } => unavailable(),
                })
            }
        }
    }

    /// The identity of a key on a route that is not metered, or 401, or 503 when the platform
    /// cannot answer.
    pub async fn identify(&self, bearer: &str) -> Result<AuthenticatedApiKey, AuthRejection> {
        let authorization = match self.authorizer.authorize(bearer).await {
            Ok(authorization) => authorization,
            Err(error) => {
                self.count_cp_error(&error);
                return Err(unavailable());
            }
        };
        match authorization {
            Authorization::Allowed(grant) => match authenticated_from(*grant) {
                Some(decided) => decided,
                None => {
                    // An answer whose ids are not UUIDs cannot be used.
                    self.count_cp_error(&CpError::Decode);
                    Err(unavailable())
                }
            },
            Authorization::Unauthorized => Err(invalid_key()),
        }
    }

    fn count_admit(&self, outcome: &str, code: Option<ErrorCode>) {
        let outcome_tag = format!("outcome:{outcome}");
        match code {
            Some(code) => {
                let code_tag = format!("code:{}", code_label(code));
                self.metrics
                    .record_count(METRIC_ADMIT_OUTCOME, 1, &[&outcome_tag, &code_tag]);
            }
            None => self
                .metrics
                .record_count(METRIC_ADMIT_OUTCOME, 1, &[&outcome_tag]),
        }
    }

    /// Counts a metered request refused before admission. `reason` is one of the fixed labels
    /// of [`METRIC_ADMIT_UNADMITTED`].
    pub fn count_unadmitted(&self, reason: &'static str) {
        let reason_tag = format!("reason:{reason}");
        self.metrics
            .record_count(METRIC_ADMIT_UNADMITTED, 1, &[&reason_tag]);
    }

    fn count_cp_error(&self, error: &CpError) {
        let kind = format!("kind:{}", error.kind());
        self.metrics
            .record_count(METRIC_AUTHORIZE_CP_ERRORS, 1, &[&kind]);
        tracing::warn!(error_kind = error.kind(), "platform authorize unavailable");
    }
}

/// The response a denial gives the caller: the one the local checks gave for the same case,
/// with the platform's retry hint where it gave one.
fn refusal(denial: &AdmitDenied, input: &AdmitInput, request_id: Uuid) -> AuthRejection {
    let retry = retry_after_secs(denial);
    match denial.code {
        ErrorCode::InvalidKey | ErrorCode::KeyRevoked | ErrorCode::Inactive => invalid_key(),
        ErrorCode::BudgetExhausted | ErrorCode::Debt => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "No credits available. Please purchase credits to use the API.",
            "no_credits",
        ),
        ErrorCode::InsufficientBudget => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "Credit limit exceeded. Please purchase more credits.",
            "insufficient_credits",
        ),
        ErrorCode::LimitZero => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "No spending limit configured. Please contact support to set up credits.",
            "no_limit_configured",
        ),
        ErrorCode::ModelNotAllowed | ErrorCode::ModelNotFound => {
            let (status, body) = input.family.model_refusal(&input.model);
            AuthRejection::of(status, body)
        }
        ErrorCode::RateLimited => AuthRejection::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            "rate_limit_exceeded",
        )
        .retry_after(retry),
        ErrorCode::ConcurrencyLimited => AuthRejection::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Concurrent request limit exceeded. Please retry later.",
            "rate_limit_exceeded",
        )
        .retry_after(retry),
        ErrorCode::InvalidRequest => invalid_request(),
        ErrorCode::RequestIdReused | ErrorCode::AttemptReused | ErrorCode::RequestIdConflict => {
            // A producer bug: this process reused an id. Own ids only; never dispatched.
            tracing::error!(
                request_id = %request_id,
                code = code_label(denial.code),
                "Admission refused a reused request id"
            );
            AuthRejection::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
                "internal_server_error",
            )
        }
        // No route now, the organization is being rebuilt, or (never returned as a decision)
        // unavailable: transient, retry later.
        ErrorCode::NoRoute | ErrorCode::AdmissionRebuilding | ErrorCode::AdmissionUnavailable => {
            unavailable().retry_after(retry)
        }
        // A code added to the contract after this build: refuse, never dispatch.
        _ => unavailable(),
    }
}

/// The contract's own name of a code: a closed set, safe as a label.
fn code_label(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::InvalidKey => "invalid_key",
        ErrorCode::KeyRevoked => "key_revoked",
        ErrorCode::Inactive => "inactive",
        ErrorCode::BudgetExhausted => "budget_exhausted",
        ErrorCode::Debt => "debt",
        ErrorCode::LimitZero => "limit_zero",
        ErrorCode::InsufficientBudget => "insufficient_budget",
        ErrorCode::RequestIdReused => "request_id_reused",
        ErrorCode::AttemptReused => "attempt_reused",
        ErrorCode::RequestIdConflict => "request_id_conflict",
        ErrorCode::RateLimited => "rate_limited",
        ErrorCode::ConcurrencyLimited => "concurrency_limited",
        ErrorCode::AdmissionRebuilding => "admission_rebuilding",
        ErrorCode::AdmissionUnavailable => "admission_unavailable",
        ErrorCode::InvalidRequest => "invalid_request",
        ErrorCode::ModelNotAllowed => "model_not_allowed",
        ErrorCode::ModelNotFound => "model_not_found",
        ErrorCode::NoRoute => "no_route",
        _ => "unknown",
    }
}

/// The key context of an admitted request, built from the admit answer alone.
///
/// The answer names the organization and the key; it carries no workspace, no creating user
/// and no scheduling priority, so those are left empty (nil ids, priority 0). Model access and
/// concurrency were decided by admission (`admitted`), so the local filter allows every model
/// and no local concurrency gate applies. The answer carries no long-context policy either:
/// the long-context tier stays closed (fail closed). A fallback to another provider is allowed
/// only when the route names more than one candidate.
fn authenticated_from_admit(allowed: &AdmitAllowed) -> AuthenticatedApiKey {
    use services::organization::{Organization, OrganizationId};
    use services::request_policy::{LongContextPolicy, RequestPolicy};
    use services::workspace::{ApiKey, ApiKeyId, Workspace, WorkspaceId};

    let organization_id = allowed.org_id.0;
    let unknown = Uuid::nil();
    let creator = services::auth::UserId(unknown);
    let epoch = jiff::Timestamp::UNIX_EPOCH;
    let mut settings = serde_json::Map::new();
    settings.insert(
        "fallback_enabled".into(),
        serde_json::json!(allowed.route.len() > 1),
    );
    let policy = RequestPolicy {
        allowed_models: None,
        concurrent_limit: None,
        long_context: LongContextPolicy {
            disabled_all: true,
            ..LongContextPolicy::default()
        },
        admitted: true,
    };
    AuthenticatedApiKey {
        api_key: ApiKey {
            id: ApiKeyId(allowed.api_key_id.0.to_string()),
            key: None,
            key_prefix: String::new(),
            name: String::new(),
            workspace_id: WorkspaceId(unknown),
            created_by_user_id: creator.clone(),
            created_at: epoch,
            expires_at: None,
            last_used_at: None,
            is_active: true,
            deleted_at: None,
            spend_limit: None,
            usage: None,
        },
        workspace: Workspace {
            id: WorkspaceId(unknown),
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
            request_priority: 0,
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
    }
}

/// The identities and settings of a key on a route that is not metered. A rejection when the
/// answer reports the key, its workspace or its organization as not active (the status the
/// local lookup checked), and `None` when an id in the answer is not a UUID.
fn authenticated_from(grant: Grant) -> Option<Result<AuthenticatedApiKey, AuthRejection>> {
    use services::organization::{Organization, OrganizationId};
    use services::request_policy::{LongContextPolicy, RequestPolicy};
    use services::workspace::{ApiKey, ApiKeyId, Workspace, WorkspaceId};

    let organization_id = uuid::Uuid::parse_str(&grant.organization_id).ok()?;
    let workspace_id = uuid::Uuid::parse_str(&grant.workspace_id).ok()?;
    let api_key_id = uuid::Uuid::parse_str(&grant.api_key_id).ok()?;
    let creator = services::auth::UserId(uuid::Uuid::parse_str(&grant.created_by_user_id).ok()?);
    if !grant.api_key_active {
        return Some(Err(invalid_key()));
    }
    if !grant.workspace_active || !grant.organization_active {
        return Some(Err(AuthRejection::new(
            StatusCode::UNAUTHORIZED,
            "Workspace not found for API key",
            "invalid_api_key",
        )));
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
        admitted: false,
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

pub(super) fn invalid_key() -> AuthRejection {
    AuthRejection::new(
        StatusCode::UNAUTHORIZED,
        "Invalid or expired API key",
        "invalid_api_key",
    )
}

fn invalid_request() -> AuthRejection {
    AuthRejection::new(
        StatusCode::BAD_REQUEST,
        "Invalid request",
        "invalid_request_error",
    )
}

fn unavailable() -> AuthRejection {
    AuthRejection::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "Key verification is temporarily unavailable",
        "service_unavailable",
    )
}

#[cfg(test)]
#[path = "authorize_tests.rs"]
mod tests;
