//! The usage service the inference paths use: it never places a monetary hold. Everything
//! else is the wrapped service unchanged, including the calls an external gateway makes to
//! hold and settle its own reservations.

use std::sync::Arc;

use uuid::Uuid;

use crate::usage::{
    BillingIdentity, InferenceCost, RecordUsageApiRequest, RecordUsageServiceRequest,
    UsageCheckResult, UsageDiscount, UsageError, UsageLogEntry, UsageServiceTrait,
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

    async fn get_costs_by_inference_ids(
        &self,
        organization_id: Uuid,
        inference_ids: Vec<Uuid>,
    ) -> Result<Vec<InferenceCost>, UsageError> {
        self.inner
            .get_costs_by_inference_ids(organization_id, inference_ids)
            .await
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
