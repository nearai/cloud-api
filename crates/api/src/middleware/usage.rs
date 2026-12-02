use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::Response,
};
use services::usage::{UsageCheckResult, UsageServiceTrait};
use std::{future::Future, pin::Pin, sync::Arc};
use tracing::{debug, warn};

use super::auth::AuthenticatedApiKey;
use crate::models::{AnthropicErrorResponse, ErrorResponse};
use crate::routes::common::format_amount;

/// A rejected usage check: status, headers and body.
pub type UsageRejection = (StatusCode, HeaderMap, axum::Json<ErrorResponse>);

fn without_headers((status, body): (StatusCode, axum::Json<ErrorResponse>)) -> UsageRejection {
    (status, HeaderMap::new(), body)
}

pub trait StakingFarmPreflightSync: Send + Sync {
    fn sync_organization_if_stale(
        &self,
        organization_id: uuid::Uuid,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = anyhow::Result<
                        Option<services::staking_farm::OrganizationStakingFarmSource>,
                    >,
                > + Send
                + '_,
        >,
    >;
}

impl StakingFarmPreflightSync for services::staking_farm::StakingFarmService {
    fn sync_organization_if_stale(
        &self,
        organization_id: uuid::Uuid,
    ) -> Pin<
        Box<
            dyn Future<
                    Output = anyhow::Result<
                        Option<services::staking_farm::OrganizationStakingFarmSource>,
                    >,
                > + Send
                + '_,
        >,
    > {
        Box::pin(self.sync_organization_if_stale(organization_id))
    }
}

/// State for usage middleware
#[derive(Clone)]
pub struct UsageState {
    pub usage_service: Arc<dyn UsageServiceTrait + Send + Sync>,
    pub staking_farm_service: Arc<services::staking_farm::StakingFarmService>,
    /// Reads the API key's spend for the local spend-limit check.
    pub usage_repository: Arc<dyn services::usage::UsageRepository>,
    pub api_key_repository: Arc<database::repositories::ApiKeyRepository>,
    /// The platform decision. The server binary refuses to start without a platform
    /// client; unset (tests only), the local checks decide.
    pub admission: Option<Arc<super::authorize::Admission>>,
}

/// The key and credit decision for a request. With the platform API configured the key
/// middleware already asked it (one call answers the key and the credit check), so there
/// is nothing left to decide here; otherwise (tests) the local checks decide.
async fn decide_usage(
    state: &UsageState,
    api_key: &AuthenticatedApiKey,
) -> Result<(), UsageRejection> {
    match &state.admission {
        Some(_) => Ok(()),
        None => check_usage_for_api_key(state, api_key).await,
    }
}

/// The Anthropic error type of a refusal: a server error is `api_error`, anything else
/// (a 402 for credit or spend) `invalid_request_error`.
pub(super) fn anthropic_refusal_type(status: StatusCode) -> &'static str {
    if status.is_server_error() {
        "api_error"
    } else {
        "invalid_request_error"
    }
}

pub async fn check_usage_for_api_key(
    state: &UsageState,
    api_key: &AuthenticatedApiKey,
) -> Result<(), UsageRejection> {
    let organization_id = api_key.organization.id.0;
    let api_key_id = api_key.api_key.id.clone();

    debug!(
        "Checking usage limits for organization: {} and API key: {}",
        organization_id, api_key_id.0
    );

    // First, check API key spend limit if one is set
    if let Some(api_key_limit) = api_key.api_key.spend_limit {
        check_api_key_spend_limit(
            state.usage_repository.as_ref(),
            &api_key_id.0,
            api_key_limit,
        )
        .await?;
    }

    check_organization_usage_after_staking_preflight(
        state.staking_farm_service.as_ref(),
        state.usage_service.as_ref(),
        organization_id,
    )
    .await
    .map_err(without_headers)
}

/// Rejects with 402 when the key's spend has reached `limit`. A failed read is a 500.
async fn check_api_key_spend_limit(
    usage_repository: &dyn services::usage::UsageRepository,
    api_key_id: &str,
    api_key_limit: i64,
) -> Result<(), UsageRejection> {
    let api_key_uuid = uuid::Uuid::parse_str(api_key_id).map_err(|_| {
        tracing::error!("Failed to parse API key ID");
        without_headers((
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(ErrorResponse::new(
                "Internal error".to_string(),
                "internal_server_error".to_string(),
            )),
        ))
    })?;

    let spend = usage_repository
        .get_api_key_spend(api_key_uuid)
        .await
        .map_err(|_| {
            tracing::error!("Failed to get API key spend");
            without_headers((
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(ErrorResponse::new(
                    "Failed to check API key spend".to_string(),
                    "internal_server_error".to_string(),
                )),
            ))
        })?;
    judge_api_key_spend(spend, api_key_limit)
}

#[allow(
    clippy::result_large_err,
    reason = "Returns the complete HTTP rejection, like the other usage checks"
)]
fn judge_api_key_spend(spend: i64, api_key_limit: i64) -> Result<(), UsageRejection> {
    if spend >= api_key_limit {
        warn!(
            "API key exceeded spend limit. Spent: {}, Limit: {}",
            format_amount(spend),
            format_amount(api_key_limit)
        );
        return Err(without_headers((
            StatusCode::PAYMENT_REQUIRED,
            axum::Json(ErrorResponse::new(
                format!(
                    "API key spend limit exceeded. Spent: {}, Limit: {}",
                    format_amount(spend),
                    format_amount(api_key_limit)
                ),
                "api_key_limit_exceeded".to_string(),
            )),
        )));
    }
    debug!("API key within spend limit");
    Ok(())
}

async fn check_organization_usage_after_staking_preflight(
    staking_farm_service: &(dyn StakingFarmPreflightSync + Send + Sync),
    usage_service: &(dyn UsageServiceTrait + Send + Sync),
    organization_id: uuid::Uuid,
) -> Result<(), (StatusCode, axum::Json<ErrorResponse>)> {
    if let Err(error) = staking_farm_service
        .sync_organization_if_stale(organization_id)
        .await
    {
        warn!(
            organization_id = %organization_id,
            error = %error,
            "Staking farm preflight sync failed; continuing with last synced credits"
        );
    }

    // Check if organization can make request
    let check_result = usage_service
        .check_can_use(organization_id)
        .await
        .map_err(|_| {
            tracing::error!("Failed to check usage limits");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(ErrorResponse::new(
                    "Failed to check usage limits".to_string(),
                    "internal_server_error".to_string(),
                )),
            )
        })?;

    match check_result {
        UsageCheckResult::Allowed { remaining } => {
            debug!(
                "Organization {} has sufficient credits. Remaining: {}",
                organization_id,
                format_amount(remaining)
            );
            Ok(())
        }
        UsageCheckResult::LimitExceeded { spent, limit } => {
            warn!(
                "Organization exceeded credit limit. Spent: {}, Limit: {}",
                format_amount(spent),
                format_amount(limit)
            );
            Err((
                StatusCode::PAYMENT_REQUIRED,
                axum::Json(ErrorResponse::new(
                    format!(
                        "Credit limit exceeded. Spent: {}, Limit: {}. Please purchase more credits.",
                        format_amount(spent),
                        format_amount(limit)
                    ),
                    "insufficient_credits".to_string(),
                )),
            ))
        }
        UsageCheckResult::NoCredits => {
            warn!("Organization has no credits - denying request");
            Err((
                StatusCode::PAYMENT_REQUIRED,
                axum::Json(ErrorResponse::new(
                    "No credits available. Please purchase credits to use the API.".to_string(),
                    "no_credits".to_string(),
                )),
            ))
        }
        UsageCheckResult::NoLimitSet => {
            warn!("Organization has no spending limit configured - denying request");
            Err((
                StatusCode::PAYMENT_REQUIRED,
                axum::Json(ErrorResponse::new(
                    "No spending limit configured. Please contact support to set up credits."
                        .to_string(),
                    "no_limit_configured".to_string(),
                )),
            ))
        }
    }
}

/// Middleware to check if organization has sufficient credits before processing request
pub async fn usage_check_middleware(
    State(state): State<UsageState>,
    request: Request,
    next: Next,
) -> Result<Response, UsageRejection> {
    let api_key = request
        .extensions()
        .get::<AuthenticatedApiKey>()
        .ok_or_else(|| {
            without_headers((
                StatusCode::UNAUTHORIZED,
                axum::Json(ErrorResponse::new(
                    "API key authentication required".to_string(),
                    "unauthorized".to_string(),
                )),
            ))
        })?;

    decide_usage(&state, api_key).await?;
    Ok(next.run(request).await)
}

/// Spend-limit middleware for the native Anthropic routes, with the error
/// envelope Anthropic SDKs expect.
pub async fn anthropic_usage_check_middleware(
    State(state): State<UsageState>,
    request: Request,
    next: Next,
) -> Result<Response, (StatusCode, HeaderMap, axum::Json<AnthropicErrorResponse>)> {
    let api_key = request
        .extensions()
        .get::<AuthenticatedApiKey>()
        .ok_or_else(|| {
            (
                StatusCode::UNAUTHORIZED,
                HeaderMap::new(),
                axum::Json(AnthropicErrorResponse::new(
                    "authentication_error",
                    "API key authentication required",
                )),
            )
        })?;

    decide_usage(&state, api_key)
        .await
        .map_err(|(status, headers, axum::Json(error))| {
            (
                status,
                headers,
                axum::Json(AnthropicErrorResponse::new(
                    anthropic_refusal_type(status),
                    error.error.message,
                )),
            )
        })?;
    Ok(next.run(request).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header::RETRY_AFTER;
    use services::usage::{
        InferenceCost, InferenceUsageHistoryQuery, InferenceUsageReportRow,
        OrganizationBalanceInfo, OrganizationCreditLimit, OrganizationLimit, RecordUsageApiRequest,
        RecordUsageServiceRequest, UsageByModelEntry, UsageError, UsageLogEntry,
    };
    use std::sync::Mutex;
    use uuid::Uuid;

    #[derive(Default)]
    struct MockStakingFarmPreflight {
        calls: Mutex<Vec<Uuid>>,
        should_fail: bool,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl StakingFarmPreflightSync for MockStakingFarmPreflight {
        fn sync_organization_if_stale(
            &self,
            organization_id: Uuid,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = anyhow::Result<
                            Option<services::staking_farm::OrganizationStakingFarmSource>,
                        >,
                    > + Send
                    + '_,
            >,
        > {
            self.calls.lock().unwrap().push(organization_id);
            self.events.lock().unwrap().push("staking");
            let should_fail = self.should_fail;
            Box::pin(async move {
                if should_fail {
                    anyhow::bail!("staking sync failed");
                }
                Ok(None)
            })
        }
    }

    struct MockUsageService {
        result: UsageCheckResult,
        calls: Mutex<Vec<Uuid>>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    #[async_trait::async_trait]
    impl UsageServiceTrait for MockUsageService {
        async fn record_usage(
            &self,
            _request: RecordUsageServiceRequest,
        ) -> Result<UsageLogEntry, UsageError> {
            unimplemented!()
        }

        async fn record_usage_from_api(
            &self,
            _organization_id: Uuid,
            _workspace_id: Uuid,
            _api_key_id: Uuid,
            _request: RecordUsageApiRequest,
            _discount: Option<services::usage::UsageDiscount>,
            _admission_id: Option<Uuid>,
        ) -> Result<UsageLogEntry, UsageError> {
            unimplemented!()
        }

        async fn check_can_use(
            &self,
            organization_id: Uuid,
        ) -> Result<UsageCheckResult, UsageError> {
            self.calls.lock().unwrap().push(organization_id);
            self.events.lock().unwrap().push("usage");
            Ok(self.result.clone())
        }

        async fn get_balance(
            &self,
            _organization_id: Uuid,
        ) -> Result<Option<OrganizationBalanceInfo>, UsageError> {
            unimplemented!()
        }

        async fn get_usage_history(
            &self,
            _organization_id: Uuid,
            _limit: Option<i64>,
            _offset: Option<i64>,
        ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
            unimplemented!()
        }

        async fn get_limit(
            &self,
            _organization_id: Uuid,
        ) -> Result<Option<OrganizationLimit>, UsageError> {
            unimplemented!()
        }

        async fn get_credit_limits(
            &self,
            _organization_id: Uuid,
        ) -> Result<Vec<OrganizationCreditLimit>, UsageError> {
            unimplemented!()
        }

        async fn get_usage_history_by_api_key(
            &self,
            _api_key_id: Uuid,
            _credit_type: Option<&str>,
            _limit: Option<i64>,
            _offset: Option<i64>,
        ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
            unimplemented!()
        }

        async fn get_api_key_usage_history_with_permissions(
            &self,
            _workspace_id: Uuid,
            _api_key_id: Uuid,
            _user_id: Uuid,
            _credit_type: Option<&str>,
            _limit: Option<i64>,
            _offset: Option<i64>,
        ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
            unimplemented!()
        }

        async fn get_costs_by_inference_ids(
            &self,
            _organization_id: Uuid,
            _inference_ids: Vec<Uuid>,
        ) -> Result<Vec<InferenceCost>, UsageError> {
            unimplemented!()
        }

        async fn get_usage_by_model(
            &self,
            _organization_id: Uuid,
            _start_date: jiff::Timestamp,
            _end_date: Option<jiff::Timestamp>,
        ) -> Result<Vec<UsageByModelEntry>, UsageError> {
            unimplemented!()
        }

        async fn list_inference_usage_history(
            &self,
            _query: InferenceUsageHistoryQuery,
        ) -> Result<(Vec<InferenceUsageReportRow>, i64), UsageError> {
            Ok((vec![], 0))
        }
    }

    #[tokio::test]
    async fn staking_farm_preflight_runs_before_usage_check() {
        let organization_id = Uuid::new_v4();
        let events = Arc::new(Mutex::new(Vec::new()));
        let staking = MockStakingFarmPreflight {
            calls: Mutex::new(Vec::new()),
            should_fail: false,
            events: events.clone(),
        };
        let usage = MockUsageService {
            result: UsageCheckResult::Allowed {
                remaining: 1_000_000_000,
            },
            calls: Mutex::new(Vec::new()),
            events: events.clone(),
        };

        check_organization_usage_after_staking_preflight(&staking, &usage, organization_id)
            .await
            .unwrap();

        assert_eq!(staking.calls.lock().unwrap().as_slice(), &[organization_id]);
        assert_eq!(usage.calls.lock().unwrap().as_slice(), &[organization_id]);
        assert_eq!(events.lock().unwrap().as_slice(), &["staking", "usage"]);
    }

    #[tokio::test]
    async fn staking_farm_preflight_failure_still_checks_usage() {
        let organization_id = Uuid::new_v4();
        let events = Arc::new(Mutex::new(Vec::new()));
        let staking = MockStakingFarmPreflight {
            calls: Mutex::new(Vec::new()),
            should_fail: true,
            events: events.clone(),
        };
        let usage = MockUsageService {
            result: UsageCheckResult::Allowed {
                remaining: 1_000_000_000,
            },
            calls: Mutex::new(Vec::new()),
            events: events.clone(),
        };

        check_organization_usage_after_staking_preflight(&staking, &usage, organization_id)
            .await
            .unwrap();

        assert_eq!(staking.calls.lock().unwrap().as_slice(), &[organization_id]);
        assert_eq!(usage.calls.lock().unwrap().as_slice(), &[organization_id]);
        assert_eq!(events.lock().unwrap().as_slice(), &["staking", "usage"]);
    }

    /// A repository whose only answer is the spend of an API key, or a failed read.
    struct FixedSpend(Result<i64, ()>);

    #[async_trait::async_trait]
    impl services::usage::UsageRepository for FixedSpend {
        async fn record_usage(
            &self,
            _request: services::usage::RecordUsageDbRequest,
        ) -> anyhow::Result<UsageLogEntry> {
            anyhow::bail!("unused")
        }
        async fn get_balance(
            &self,
            _organization_id: Uuid,
        ) -> anyhow::Result<Option<OrganizationBalanceInfo>> {
            Ok(None)
        }
        async fn get_usage_history(
            &self,
            _organization_id: Uuid,
            _limit: Option<i64>,
            _offset: Option<i64>,
        ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)> {
            Ok((Vec::new(), 0))
        }
        async fn get_usage_history_by_api_key(
            &self,
            _api_key_id: Uuid,
            _credit_type: Option<&str>,
            _limit: Option<i64>,
            _offset: Option<i64>,
        ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)> {
            Ok((Vec::new(), 0))
        }
        async fn get_api_key_spend(&self, _api_key_id: Uuid) -> anyhow::Result<i64> {
            self.0.map_err(|_| anyhow::anyhow!("database down"))
        }
        async fn get_costs_by_inference_ids(
            &self,
            _organization_id: Uuid,
            _inference_ids: Vec<Uuid>,
        ) -> anyhow::Result<Vec<InferenceCost>> {
            Ok(Vec::new())
        }
        async fn get_usage_by_model(
            &self,
            _organization_id: Uuid,
            _start_date: jiff::Timestamp,
            _end_date: Option<jiff::Timestamp>,
        ) -> anyhow::Result<Vec<UsageByModelEntry>> {
            Ok(Vec::new())
        }
        async fn list_inference_usage_history(
            &self,
            _query: InferenceUsageHistoryQuery,
        ) -> anyhow::Result<(Vec<InferenceUsageReportRow>, i64)> {
            Ok((Vec::new(), 0))
        }
    }

    #[tokio::test]
    async fn spend_under_the_limit_passes_and_a_failed_read_is_a_500() {
        let id = Uuid::new_v4().to_string();
        check_api_key_spend_limit(&FixedSpend(Ok(4_999_999_999)), &id, 5_000_000_000)
            .await
            .unwrap();
        let (status, _, axum::Json(body)) =
            check_api_key_spend_limit(&FixedSpend(Err(())), &id, 5_000_000_000)
                .await
                .unwrap_err();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.error.message, "Failed to check API key spend");
        let (status, _, _) = check_api_key_spend_limit(&FixedSpend(Ok(0)), "not-a-uuid", 1)
            .await
            .unwrap_err();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// The 402 body is the one clients have always seen, for a spend at the limit and
    /// over it; a spend under the limit passes.
    #[test]
    fn spend_at_or_over_the_limit_is_402_with_the_same_body() {
        for spend in [5_000_000_000, 7_500_000_000] {
            let (status, headers, axum::Json(body)) =
                judge_api_key_spend(spend, 5_000_000_000).unwrap_err();
            assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
            assert!(headers.get(RETRY_AFTER).is_none());
            assert_eq!(body.error.r#type, "api_key_limit_exceeded");
            assert_eq!(
                body.error.message,
                format!(
                    "API key spend limit exceeded. Spent: {}, Limit: {}",
                    format_amount(spend),
                    format_amount(5_000_000_000)
                )
            );
        }
        judge_api_key_spend(4_999_999_999, 5_000_000_000).unwrap();
    }
}
