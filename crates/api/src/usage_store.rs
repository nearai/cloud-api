//! The usage service's cost store, for a process with no database.
//!
//! Usage is published to the usage queue (`services::usage_sink`), which startup
//! requires, and balances, limits and pricing are decided by cloud-platform. There
//! is no local record of inference costs to read, so every lookup fails.

use services::usage::{InferenceCost, InferenceCostRepository};
use uuid::Uuid;

const NO_STORE: &str = "no local usage store: usage is published to the usage queue";

/// Answers every cost lookup with an error.
pub struct NoLocalUsageStore;

#[async_trait::async_trait]
impl InferenceCostRepository for NoLocalUsageStore {
    async fn get_costs_by_inference_ids(
        &self,
        _organization_id: Uuid,
        _inference_ids: Vec<Uuid>,
    ) -> anyhow::Result<Vec<InferenceCost>> {
        anyhow::bail!(NO_STORE)
    }
}
