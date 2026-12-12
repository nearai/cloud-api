use crate::pool::DbPool;
use crate::repositories::utils::map_db_error;
use crate::retry_db;
use anyhow::{Context, Result};
use services::common::RepositoryError;
use std::collections::HashMap;
use uuid::Uuid;

/// Reads what recorded inferences cost, by inference id.
#[derive(Debug, Clone)]
pub struct InferenceCostsRepository {
    pool: DbPool,
}

impl InferenceCostsRepository {
    pub fn new(pool: DbPool) -> Self {
        Self { pool }
    }
}

#[async_trait::async_trait]
impl services::usage::InferenceCostRepository for InferenceCostsRepository {
    /// Returns one entry per requested inference_id that was found for the
    /// organization; callers decide how to represent the missing ones.
    async fn get_costs_by_inference_ids(
        &self,
        organization_id: Uuid,
        inference_ids: Vec<Uuid>,
    ) -> Result<Vec<services::usage::InferenceCost>> {
        if inference_ids.is_empty() {
            return Ok(vec![]);
        }

        let rows = retry_db!("get_costs_by_inference_ids", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query(
                    r#"
                    SELECT inference_id, total_cost
                    FROM organization_usage_log
                    WHERE organization_id = $1 AND inference_id = ANY($2)
                    "#,
                    &[&organization_id, &inference_ids],
                )
                .await
                .map_err(map_db_error)
        })?;

        // Collapse into one entry per inference_id (retried requests can
        // share an id; preserve the pre-existing last-row-wins behavior).
        let found_costs: HashMap<Uuid, i64> = rows
            .iter()
            .filter_map(|row| {
                let inference_id: Option<Uuid> = row.get("inference_id");
                let total_cost: i64 = row.get("total_cost");
                inference_id.map(|id| (id, total_cost))
            })
            .collect();

        Ok(found_costs
            .into_iter()
            .map(
                |(inference_id, cost_nano_usd)| services::usage::InferenceCost {
                    inference_id,
                    cost_nano_usd,
                },
            )
            .collect())
    }
}
