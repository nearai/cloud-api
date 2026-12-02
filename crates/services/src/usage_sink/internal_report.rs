//! Usage reported by trusted infrastructure (`POST /v1/internal/usage`): validated and
//! priced exactly as before, then published unchanged as a version 1 message instead of
//! being written. The consumer treats it as it treats every version 1 report.

use std::sync::Arc;

use async_trait::async_trait;
use cloud_platform_events as ev;
use jiff::Timestamp;
use uuid::Uuid;

use super::{installed, METRIC_PUBLISHED, METRIC_PUBLISH_EXHAUSTED};

pub const METRIC_ADMISSION_ID_IGNORED: &str = "cloud_api.internal_usage.admission_id_ignored";
use crate::metrics::MetricsServiceTrait;
use crate::usage::{
    InferenceCost, InferenceUsageHistoryQuery, InferenceUsageReportRow, ModelRepository,
    OrganizationBalanceInfo, OrganizationLimitsRepository, RecordUsageDbRequest, UsageByModelEntry,
    UsageError, UsageLogEntry, UsageRepository, UsageServiceImpl, UsageServiceTrait,
};

/// A usage repository that writes nothing: it answers a write with the entry the write
/// would have produced, so the usage service's own validation and pricing run unchanged.
struct DryRunRepository;

fn dry_run<T>() -> anyhow::Result<T> {
    anyhow::bail!("not available: usage is published, not stored")
}

#[async_trait]
impl UsageRepository for DryRunRepository {
    async fn record_usage(&self, request: RecordUsageDbRequest) -> anyhow::Result<UsageLogEntry> {
        Ok(UsageLogEntry {
            id: request.inference_id.unwrap_or_else(Uuid::nil),
            organization_id: request.organization_id,
            workspace_id: request.workspace_id,
            api_key_id: request.api_key_id,
            model_id: request.model_id,
            model: request.model_name,
            input_tokens: request.input_tokens,
            output_tokens: request.output_tokens,
            cache_read_tokens: request.cache_read_tokens,
            cache_write_tokens: request.cache_write_tokens,
            billing_details: request.billing_details,
            service_tier: request.service_tier,
            context_band: request.context_band,
            total_tokens: request.input_tokens.saturating_add(request.output_tokens),
            input_cost: request.input_cost,
            output_cost: request.output_cost,
            total_cost: request.total_cost,
            inference_type: request.inference_type,
            created_at: Timestamp::now(),
            ttft_ms: request.ttft_ms,
            avg_itl_ms: request.avg_itl_ms,
            inference_id: request.inference_id,
            provider_request_id: request.provider_request_id,
            stop_reason: request.stop_reason,
            response_id: request.response_id,
            image_count: request.image_count,
            // Nothing was stored, so no billed-usage metric is counted for it.
            was_inserted: false,
            credit_allocations: None,
            funded_amount: None,
            unfunded_amount: None,
            allocation_policy_version: None,
            provider_attribution: request.provider_attribution,
        })
    }

    async fn get_balance(&self, _: Uuid) -> anyhow::Result<Option<OrganizationBalanceInfo>> {
        dry_run()
    }
    async fn get_usage_history(
        &self,
        _: Uuid,
        _: Option<i64>,
        _: Option<i64>,
    ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)> {
        dry_run()
    }
    async fn get_usage_history_by_api_key(
        &self,
        _: Uuid,
        _: Option<&str>,
        _: Option<i64>,
        _: Option<i64>,
    ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)> {
        dry_run()
    }
    async fn get_api_key_spend(&self, _: Uuid) -> anyhow::Result<i64> {
        dry_run()
    }
    async fn get_costs_by_inference_ids(
        &self,
        _: Uuid,
        _: Vec<Uuid>,
    ) -> anyhow::Result<Vec<InferenceCost>> {
        dry_run()
    }
    async fn get_usage_by_model(
        &self,
        _: Uuid,
        _: Timestamp,
        _: Option<Timestamp>,
    ) -> anyhow::Result<Vec<UsageByModelEntry>> {
        dry_run()
    }
    async fn list_inference_usage_history(
        &self,
        _: InferenceUsageHistoryQuery,
    ) -> anyhow::Result<(Vec<InferenceUsageReportRow>, i64)> {
        dry_run()
    }
}

/// The usage service for reports that are published: the same validation, model lookup
/// and pricing as the stored path, and an answer with the same fields, but nothing is
/// written.
pub fn report_pricing_service(
    models: Arc<dyn ModelRepository>,
    limits: Arc<dyn OrganizationLimitsRepository>,
    workspaces: Arc<dyn crate::workspace::WorkspaceServiceTrait>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Arc<dyn UsageServiceTrait + Send + Sync> {
    Arc::new(UsageServiceImpl::new(
        Arc::new(DryRunRepository),
        models,
        limits,
        workspaces,
        metrics,
    ))
}

/// Whether reports are published (a queue is installed) rather than stored.
pub fn reports_are_published() -> bool {
    installed().is_some()
}

/// Publishes the report in `body` (the request body, already validated) as a version 1
/// message, unchanged. `attempts` come from the queue configuration; an exhausted
/// publish is an internal error, so the reporter retries.
pub async fn publish_report(body: &[u8]) -> Result<(), UsageError> {
    let mut report: ev::InternalUsageReport = serde_json::from_slice(body)
        .map_err(|_| UsageError::ValidationError("Invalid request body".to_string()))?;
    let router = installed()
        .ok_or_else(|| UsageError::InternalError("Usage queue is not available".to_string()))?;
    // No monetary hold exists to settle, so a named admission is dropped from the message.
    if report.admission_id.take().is_some() {
        router
            .metrics
            .record_count(METRIC_ADMISSION_ID_IGNORED, 1, &[]);
    }
    let message = ev::UsageEnvelope {
        v: ev::PREVIOUS_USAGE_VERSION,
        producer: ev::Producer::CloudApi,
        emitted_at: Timestamp::now(),
        usage: report,
    }
    .try_to_json()
    .map_err(|_| UsageError::InternalError("Failed to encode usage message".to_string()))?;
    let sent = crate::detached::track(router.publish(&message, u32::MAX)).await;
    match sent {
        Ok(()) => {
            router
                .metrics
                .record_count(METRIC_PUBLISHED, 1, &["result:published"]);
            Ok(())
        }
        Err(_) => {
            router
                .metrics
                .record_count(METRIC_PUBLISH_EXHAUSTED, 1, &["result:exhausted"]);
            tracing::error!(
                error_kind = "usage_publish_exhausted",
                "Reported usage was not published"
            );
            Err(UsageError::InternalError(
                "Failed to publish usage".to_string(),
            ))
        }
    }
}
