//! The usage service the inference paths use: it never places a monetary hold. Everything
//! else is the wrapped service unchanged, including the calls an external gateway makes to
//! hold and settle its own reservations.

use std::sync::Arc;

use jiff::Timestamp;
use uuid::Uuid;

use crate::usage::{
    BillingIdentity, InferenceCost, InferenceUsageHistoryQuery, InferenceUsageReportRow,
    OrganizationBalanceInfo, OrganizationCreditLimit, OrganizationLimit, RecordUsageApiRequest,
    RecordUsageServiceRequest, UsageByModelEntry, UsageCheckResult, UsageDiscount, UsageError,
    UsageLogEntry, UsageServiceTrait,
};

pub struct NoHoldUsageService {
    inner: Arc<dyn UsageServiceTrait + Send + Sync>,
}

impl NoHoldUsageService {
    pub fn new(inner: Arc<dyn UsageServiceTrait + Send + Sync>) -> Self {
        Self { inner }
    }
}

#[async_trait::async_trait]
impl UsageServiceTrait for NoHoldUsageService {
    /// Nothing is measured for a hold that is never placed.
    fn measure_admission(&self, _organization_id: Uuid) -> bool {
        false
    }

    async fn expire_budgets(&self) -> Result<u64, UsageError> {
        self.inner.expire_budgets().await
    }

    async fn admit_external(
        &self,
        identity: BillingIdentity,
        features: crate::usage::budget::UsageFeatures,
        report_id: Uuid,
        mode: crate::usage::budget::policy::AdmissionMode,
    ) -> Result<crate::usage::budget::BudgetAdmission, UsageError> {
        self.inner
            .admit_external(identity, features, report_id, mode)
            .await
    }

    async fn mark_budget_unknown(&self, organization_id: Uuid, id: Uuid) -> Result<(), UsageError> {
        self.inner.mark_budget_unknown(organization_id, id).await
    }

    async fn release_budget(&self, organization_id: Uuid, id: Uuid) -> Result<(), UsageError> {
        self.inner.release_budget(organization_id, id).await
    }

    /// An inference request is admitted without a hold.
    async fn admit(
        &self,
        _identity: BillingIdentity,
        _features: crate::usage::budget::UsageFeatures,
    ) -> Result<Option<Uuid>, UsageError> {
        Ok(None)
    }

    async fn record_usage(
        &self,
        request: RecordUsageServiceRequest,
    ) -> Result<UsageLogEntry, UsageError> {
        self.inner.record_usage(request).await
    }

    async fn record_usage_from_api(
        &self,
        organization_id: Uuid,
        workspace_id: Uuid,
        api_key_id: Uuid,
        request: RecordUsageApiRequest,
        discount: Option<UsageDiscount>,
        admission_id: Option<Uuid>,
    ) -> Result<UsageLogEntry, UsageError> {
        self.inner
            .record_usage_from_api(
                organization_id,
                workspace_id,
                api_key_id,
                request,
                discount,
                admission_id,
            )
            .await
    }

    async fn check_can_use(&self, organization_id: Uuid) -> Result<UsageCheckResult, UsageError> {
        self.inner.check_can_use(organization_id).await
    }

    async fn get_balance(
        &self,
        organization_id: Uuid,
    ) -> Result<Option<OrganizationBalanceInfo>, UsageError> {
        self.inner.get_balance(organization_id).await
    }

    async fn get_usage_history(
        &self,
        organization_id: Uuid,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
        self.inner
            .get_usage_history(organization_id, limit, offset)
            .await
    }

    async fn get_limit(
        &self,
        organization_id: Uuid,
    ) -> Result<Option<OrganizationLimit>, UsageError> {
        self.inner.get_limit(organization_id).await
    }

    async fn get_credit_limits(
        &self,
        organization_id: Uuid,
    ) -> Result<Vec<OrganizationCreditLimit>, UsageError> {
        self.inner.get_credit_limits(organization_id).await
    }

    async fn get_usage_history_by_api_key(
        &self,
        api_key_id: Uuid,
        credit_type: Option<&str>,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
        self.inner
            .get_usage_history_by_api_key(api_key_id, credit_type, limit, offset)
            .await
    }

    async fn get_api_key_usage_history_with_permissions(
        &self,
        workspace_id: Uuid,
        api_key_id: Uuid,
        user_id: Uuid,
        credit_type: Option<&str>,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError> {
        self.inner
            .get_api_key_usage_history_with_permissions(
                workspace_id,
                api_key_id,
                user_id,
                credit_type,
                limit,
                offset,
            )
            .await
    }

    async fn get_costs_by_inference_ids(
        &self,
        organization_id: Uuid,
        inference_ids: Vec<Uuid>,
    ) -> Result<Vec<InferenceCost>, UsageError> {
        self.inner
            .get_costs_by_inference_ids(organization_id, inference_ids)
            .await
    }

    async fn get_usage_by_model(
        &self,
        organization_id: Uuid,
        start_date: Timestamp,
        end_date: Option<Timestamp>,
    ) -> Result<Vec<UsageByModelEntry>, UsageError> {
        self.inner
            .get_usage_by_model(organization_id, start_date, end_date)
            .await
    }

    async fn list_inference_usage_history(
        &self,
        query: InferenceUsageHistoryQuery,
    ) -> Result<(Vec<InferenceUsageReportRow>, i64), UsageError> {
        self.inner.list_inference_usage_history(query).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::CapturingUsageService;

    fn features() -> crate::usage::budget::UsageFeatures {
        serde_json::from_value(serde_json::json!({
            "inference_type": "chat_completion", "text_bytes": 0, "token_ids": 0,
            "images": 0, "audio": 0, "video": 0, "unknown_media": 0, "batch_items": 0,
            "choices": 1, "executions": 1, "media_bytes": 0, "requested_images": 0,
            "questions": 0
        }))
        .expect("features")
    }

    #[tokio::test]
    async fn no_hold_is_placed_for_an_inference_request() {
        let inner = Arc::new(CapturingUsageService::new());
        let service = NoHoldUsageService::new(inner.clone());
        let identity = BillingIdentity {
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            model_id: Uuid::new_v4(),
        };
        assert!(!service.measure_admission(identity.organization_id));
        let admitted = service.admit(identity, features()).await.unwrap();
        assert_eq!(admitted, None);
        assert!(inner.admissions.lock().unwrap().is_empty());
    }
}
