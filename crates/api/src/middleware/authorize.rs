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
//! Call budget: one admit call per metered request, plus at most one extra call when every
//! attempt faulted (a single attempt, made with the same request id so a reservation the
//! platform took is answered as a duplicate and then freed by the request's `not_billed`
//! final; it is outside the breaker). See [`AdmitTask::run`].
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
use super::admit_input::{AdmitInput, RouteFamily};
use super::auth::AuthenticatedApiKey;
use crate::models::ErrorResponse;

/// A refusal of the key middleware: status, body and, for a refusal the platform gave a retry
/// hint, `Retry-After` in seconds.
#[derive(Debug, Clone)]
pub struct AuthRejection {
    pub status: StatusCode,
    pub body: ErrorResponse,
    pub retry_after_secs: Option<u64>,
    /// Set when the platform refused only because the request could cost more than the
    /// remaining credit (`insufficient_budget`), the one refusal a smaller input estimate can
    /// turn into an admission.
    pub short_of_credit: bool,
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
            short_of_credit: false,
        }
    }

    /// This refusal with `note` added to its message.
    pub(super) fn with_note(mut self, note: &str) -> Self {
        self.body.error.message.push(' ');
        self.body.error.message.push_str(note);
        self
    }

    pub(super) fn retry_after(mut self, secs: Option<u64>) -> Self {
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
/// An admit answer the request could not use, and what was done about a reservation the
/// platform may hold for it, by `result`: `released` (a grant came back and its hold was
/// ended), `caller_left` (the caller left during the call; the grant was ended), `no_hold` (the
/// repeat call was denied, so nothing is held), `failed` (the repeat call gave no answer; the
/// platform's age-based release is the backstop), `unreleasable` (a grant came back whose
/// route or prices leave no final to build, so nothing was published and the platform's
/// age-based release is the backstop), `capped` (too many repeat calls were already in flight, so
/// none was made; the platform's age-based release is the backstop). No ids.
pub const METRIC_ADMIT_LOST_ANSWER: &str = "cloud_api.admit.lost_answer";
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

/// How many repeat calls for lost admit answers may be in flight at once in this process. A
/// repeat has its own, longer deadline, so a slow platform could otherwise pile up one call
/// per faulted request; a request over the cap makes no repeat.
const MAX_INFLIGHT_ADMIT_REPEATS: usize = 64;

/// The platform's decisions for requests.
pub struct Admission {
    authorizer: Arc<Authorizer>,
    admit: Arc<AdmitClient>,
    metrics: Arc<dyn MetricsServiceTrait>,
    repeat_permits: Arc<tokio::sync::Semaphore>,
}

impl Admission {
    pub fn build(
        config: &AuthorizeConfig,
        cloud_platform: &crate::cloud_platform::CloudPlatform,
        runtime_config: &cp_client::RuntimeConfig,
        instance_id: Option<&str>,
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
                AdmitClient::new_incarnation(instance_id),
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
            admit: Arc::new(admit),
            metrics,
            repeat_permits: Arc::new(tokio::sync::Semaphore::new(MAX_INFLIGHT_ADMIT_REPEATS)),
        }
    }

    /// The same, with room for `permits` repeat calls in flight instead of the default.
    #[cfg(test)]
    fn with_repeat_cap(mut self, permits: usize) -> Self {
        self.repeat_permits = Arc::new(tokio::sync::Semaphore::new(permits));
        self
    }

    /// Admits one metered request: the key context and the admission, or the refusal the
    /// local checks gave for the same case, or 503 when the platform cannot answer.
    ///
    /// The admit call runs on a detached, tracked task, so a caller that leaves during it does
    /// not cancel it half-way. When the answer is lost (see [`AdmitTask::run`]) the task frees
    /// any reservation the platform may have taken; the caller's response is unchanged.
    pub async fn admit(
        &self,
        bearer: &str,
        request_id: Uuid,
        input: &AdmitInput,
    ) -> Result<(AuthenticatedApiKey, Arc<RequestAdmission>), AuthRejection> {
        let (answer, answered) = tokio::sync::oneshot::channel();
        let task = AdmitTask {
            admit: self.admit.clone(),
            metrics: self.metrics.clone(),
            repeat_permits: self.repeat_permits.clone(),
            bearer: bearer.to_owned(),
            request_id,
            family: input.family,
            model: input.model.clone(),
            input_bytes: input.input_bytes,
            max_tokens: input.max_tokens,
            input_tokens_est: input.input_tokens_est,
            stream: input.stream,
        };
        // A task-local does not follow a spawn: the call carries the request's id as before.
        services::detached::spawn_tracked(cp_client::with_request_id(request_id, task.run(answer)));
        let result = answered.await.unwrap_or(Err(AdmitError::Unavailable {
            last_fault: "task_ended",
        }));
        match result {
            Ok(AdmitOutcome::Allowed {
                allowed,
                long_context_allowed,
                contract_version,
            }) => {
                self.count_admit("allowed", None);
                // A degraded allow holds no concurrency slot: the platform gives it only to
                // unmetered organizations while its budget store is down, under a
                // per-organization rate cap, so concurrency is not counted for it.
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
                let authenticated = authenticated_from_admit(&allowed, long_context_allowed);
                let mut admission =
                    request_admission(*allowed, request_id, input.family, input.stream);
                admission.contract_version = contract_version;
                Ok((authenticated, Arc::new(admission)))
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

/// The admission of a request admitted at attempt 0.
fn request_admission(
    allowed: AdmitAllowed,
    request_id: Uuid,
    family: RouteFamily,
    stream: bool,
) -> RequestAdmission {
    RequestAdmission::new(
        allowed,
        0,
        request_id,
        family.product(),
        stream,
        // The routes whose dispatch reports when the provider request goes out.
        matches!(
            family,
            RouteFamily::Chat
                | RouteFamily::Text
                | RouteFamily::ImageGeneration
                | RouteFamily::ImageEdit
                | RouteFamily::AudioTranscription
                | RouteFamily::SystemOne
        ),
    )
}

/// One admit call, owned so it can outlive the request that made it.
struct AdmitTask {
    admit: Arc<AdmitClient>,
    metrics: Arc<dyn MetricsServiceTrait>,
    repeat_permits: Arc<tokio::sync::Semaphore>,
    bearer: String,
    request_id: Uuid,
    family: RouteFamily,
    model: String,
    input_bytes: u64,
    max_tokens: Option<u32>,
    input_tokens_est: Option<u64>,
    stream: bool,
}

impl AdmitTask {
    async fn call(&self, again: bool) -> Result<AdmitOutcome, AdmitError> {
        let call = AdmitCall {
            request_id: self.request_id,
            key_credential: &self.bearer,
            product: self.family.product(),
            model: &self.model,
            input_bytes: self.input_bytes,
            max_tokens: self.max_tokens,
            input_tokens_est: self.input_tokens_est,
        };
        if again {
            self.admit.admit_again(&call).await
        } else {
            self.admit.admit(&call).await
        }
    }

    /// Ends a request admission and counts it as `result`: a 200 nobody will use is dropped as
    /// a request that billed nothing, and dropping it sends the `not_billed` final that frees
    /// the platform's hold. A grant whose final cannot be built is not dropped (there is
    /// nothing to send) and is counted as `unreleasable` instead.
    fn release(&self, allowed: AdmitAllowed, result: &str) {
        if !services::usage_sink::not_billed_final_is_buildable(&allowed) {
            self.count_lost("unreleasable");
            return;
        }
        drop(request_admission(
            allowed,
            self.request_id,
            self.family,
            self.stream,
        ));
        self.count_lost(result);
    }

    /// Makes the call and hands its answer to the request. When the answer cannot be used,
    /// the platform may still hold a reservation, so it is released here:
    /// - the request is gone (the caller left during the call): the 200 is released;
    /// - every attempt faulted: the call is made once more with the same ids (a held
    ///   reservation is answered as a duplicate with its grant), and that grant is released.
    ///   The repeat is one attempt with its own deadline, outside the breaker, and at most
    ///   [`MAX_INFLIGHT_ADMIT_REPEATS`] run at once (a request over the cap makes none).
    ///   If it fails too, it is counted and left to the platform's age-based release;
    /// - a 200 for this request with an unusable route: its grant is released.
    ///
    /// This is the one extra admit call a request can cause: one HTTP call, no loop.
    async fn run(self, answer: tokio::sync::oneshot::Sender<Result<AdmitOutcome, AdmitError>>) {
        let result = self.call(false).await;
        match result {
            Err(error @ AdmitError::Unavailable { last_fault }) => {
                let _ = answer.send(Err(error));
                // Only when the open breaker refused every attempt did no call go out.
                if last_fault != "breaker_open" {
                    self.repeat().await;
                }
            }
            Err(AdmitError::Unusable { kind, grant }) => {
                let _ = answer.send(Err(AdmitError::Unusable { kind, grant: None }));
                if let Some(grant) = grant {
                    self.release(*grant, "released");
                }
            }
            result => {
                if let Err(Ok(AdmitOutcome::Allowed { allowed, .. })) = answer.send(result) {
                    self.release(*allowed, "caller_left");
                }
            }
        }
    }

    async fn repeat(&self) {
        // Held until the repeat has ended. Never waited for: over the cap the repeat is skipped.
        let Ok(_permit) = self.repeat_permits.try_acquire() else {
            self.count_lost("capped");
            return;
        };
        match self.call(true).await {
            Ok(AdmitOutcome::Allowed { allowed, .. }) => self.release(*allowed, "released"),
            Ok(AdmitOutcome::Denied { .. }) => self.count_lost("no_hold"),
            Err(AdmitError::Unusable {
                grant: Some(grant), ..
            }) => self.release(*grant, "released"),
            Err(_) => self.count_lost("failed"),
        }
    }

    fn count_lost(&self, result: &str) {
        let result_tag = format!("result:{result}");
        self.metrics
            .record_count(METRIC_ADMIT_LOST_ANSWER, 1, &[&result_tag]);
    }
}

/// The response a denial gives the caller: the status and text cloud-api gave for the same
/// case before admission decided it, with the platform's retry hint where it gave one, except
/// `InsufficientBudget`, whose text explains that the request's worst-case cost exceeds the
/// remaining balance. The contract's own text ([`ErrorCode::message`]) is not shown.
fn refusal(denial: &AdmitDenied, input: &AdmitInput, request_id: Uuid) -> AuthRejection {
    let retry = retry_after_secs(denial);
    match denial.code {
        ErrorCode::InvalidKey | ErrorCode::KeyRevoked | ErrorCode::Inactive => invalid_key(),
        ErrorCode::BudgetExhausted | ErrorCode::Debt => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "No credits available. Please purchase credits to use the API.",
            "no_credits",
        ),
        ErrorCode::ApiKeyLimitExceeded => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "API key spend limit exceeded.",
            "api_key_limit_exceeded",
        ),
        ErrorCode::InsufficientBudget => {
            let mut refusal = AuthRejection::new(
                StatusCode::PAYMENT_REQUIRED,
                "This request could cost more than your remaining credit balance allows. Wait for in-flight requests and pending usage to settle, or add credits.",
                "insufficient_credits",
            );
            refusal.short_of_credit = true;
            refusal
        }
        ErrorCode::LimitZero => AuthRejection::new(
            StatusCode::PAYMENT_REQUIRED,
            "No spending limit configured. Please contact support to set up credits.",
            "no_limit_configured",
        ),
        ErrorCode::ModelNotAllowed | ErrorCode::ModelNotFound => {
            let (status, body) = input.family.model_refusal(&input.model);
            AuthRejection::of(status, body)
        }
        ErrorCode::ContextLengthExceeded => match denial.context_limit {
            // The long-context check's own refusal, word for word.
            Some(limit) => AuthRejection::of(
                StatusCode::BAD_REQUEST,
                ErrorResponse::from(
                    services::completions::CompletionError::ContextLengthExceeded { limit },
                ),
            ),
            None => AuthRejection::of(
                StatusCode::BAD_REQUEST,
                ErrorResponse::with_code(
                    ErrorCode::ContextLengthExceeded.message().to_string(),
                    "invalid_request_error".to_string(),
                    "context_length_exceeded".to_string(),
                ),
            ),
        },
        ErrorCode::RateLimited => AuthRejection::new(
            StatusCode::TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            "rate_limit_exceeded",
        )
        .retry_after(retry),
        ErrorCode::ConcurrencyLimited => AuthRejection::of(
            StatusCode::TOO_MANY_REQUESTS,
            ErrorResponse::new(
                format!(
                    "Concurrent request limit exceeded for model {}.",
                    input.model
                ),
                "rate_limit_exceeded".to_string(),
            ),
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
        ErrorCode::ApiKeyLimitExceeded => "api_key_limit_exceeded",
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
        ErrorCode::ContextLengthExceeded => "context_length_exceeded",
        _ => "unknown",
    }
}

/// The key context of an admitted request, built from the admit answer alone: the
/// organization, key, workspace and creating user from its identity, the scheduling priority
/// from its dispatch fields. Model access, concurrency and the long-context limit were
/// decided by admission, so the policy in scope allows every model. The long-context tier is
/// allowed unless the answer says it is not (`long_context_allowed`), which drops the tier for
/// this request. A fallback to another provider is allowed only when the answer's dispatch fields say
/// the organization allows it; the route's length is not consulted.
fn authenticated_from_admit(
    allowed: &AdmitAllowed,
    long_context_allowed: bool,
) -> AuthenticatedApiKey {
    use services::organization::{Organization, OrganizationId};
    use services::request_policy::RequestPolicy;
    use services::workspace::{ApiKey, ApiKeyId, Workspace, WorkspaceId};

    let organization_id = allowed.org_id.0;
    let workspace_id = allowed.identity.workspace_id.0;
    let creator = services::auth::UserId(allowed.identity.created_by_user_id.0);
    let epoch = jiff::Timestamp::UNIX_EPOCH;
    let mut settings = serde_json::Map::new();
    settings.insert(
        "fallback_enabled".into(),
        serde_json::json!(allowed.dispatch.fallback_enabled),
    );
    let mut policy = RequestPolicy::default();
    policy.long_context.disabled_all = !long_context_allowed;
    AuthenticatedApiKey {
        gateway_profile: None,
        api_key: ApiKey {
            id: ApiKeyId(allowed.api_key_id.0.to_string()),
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
            spend_limit: None,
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
            request_priority: allowed.dispatch.request_priority,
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
        long_context: LongContextPolicy {
            disabled_models: grant.long_context_disabled_models.iter().cloned().collect(),
            disabled_all: grant.long_context_disabled_all,
            blocked_model_names: grant.blocked_model_names.iter().cloned().collect(),
        },
    };
    Some(Ok(AuthenticatedApiKey {
        gateway_profile: None,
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

pub(super) fn unavailable() -> AuthRejection {
    AuthRejection::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "Key verification is temporarily unavailable",
        "service_unavailable",
    )
}

#[cfg(test)]
#[path = "authorize_tests.rs"]
mod tests;
