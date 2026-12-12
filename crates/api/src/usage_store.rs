//! The usage service's local store, for a process with no database.
//!
//! Usage is published to the usage queue (`services::usage_sink`), which startup
//! requires, and balances, limits and pricing are decided by cloud-platform. The
//! usage service's direct-write path is reached only when no usage destination
//! is installed, which the server never runs with; every call here fails.

use services::usage::{
    InferenceCost, ModelPricing, ModelRepository, OrganizationBalanceInfo, OrganizationLimit,
    OrganizationLimitsRepository, RecordUsageDbRequest, UsageLogEntry, UsageRepository,
};
use uuid::Uuid;

const NO_STORE: &str = "no local usage store: usage is published to the usage queue";

/// Answers every usage-store read and write with an error.
pub struct NoLocalUsageStore;

#[async_trait::async_trait]
impl UsageRepository for NoLocalUsageStore {
    async fn record_usage(&self, _request: RecordUsageDbRequest) -> anyhow::Result<UsageLogEntry> {
        anyhow::bail!(NO_STORE)
    }

    async fn get_balance(
        &self,
        _organization_id: Uuid,
    ) -> anyhow::Result<Option<OrganizationBalanceInfo>> {
        anyhow::bail!(NO_STORE)
    }

    async fn get_api_key_spend(&self, _api_key_id: Uuid) -> anyhow::Result<i64> {
        anyhow::bail!(NO_STORE)
    }

    async fn get_costs_by_inference_ids(
        &self,
        _organization_id: Uuid,
        _inference_ids: Vec<Uuid>,
    ) -> anyhow::Result<Vec<InferenceCost>> {
        anyhow::bail!(NO_STORE)
    }
}

#[async_trait::async_trait]
impl ModelRepository for NoLocalUsageStore {
    async fn get_model_by_name(&self, _model_name: &str) -> anyhow::Result<Option<ModelPricing>> {
        anyhow::bail!(NO_STORE)
    }

    async fn get_model_by_id(&self, _model_id: Uuid) -> anyhow::Result<Option<ModelPricing>> {
        anyhow::bail!(NO_STORE)
    }
}

#[async_trait::async_trait]
impl OrganizationLimitsRepository for NoLocalUsageStore {
    async fn get_current_limits(
        &self,
        _organization_id: Uuid,
    ) -> anyhow::Result<Option<OrganizationLimit>> {
        anyhow::bail!(NO_STORE)
    }
}
