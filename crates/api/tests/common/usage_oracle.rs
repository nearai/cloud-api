//! Direct database readers for the billing records the inference tests assert on.
//!
//! Tests that check what an inference request recorded (tokens, cost, stop reason, the
//! organization's spent total and remaining capacity, the cost of one request ID) read the
//! same tables the usage records are written to, with plain SQL. They return the shapes the
//! assertions already use, so a test states the same expectations without an HTTP route in
//! between. The readers are for assertions: a missing row or a failed query panics.

use super::seeding::seed_database;
use api::routes::common::format_amount;
use std::collections::HashMap;
use uuid::Uuid;

/// One recorded inference.
#[derive(Debug, Clone)]
pub struct UsageHistoryEntry {
    pub id: String,
    pub workspace_id: String,
    pub api_key_id: String,
    pub model: String,
    pub input_tokens: i32,
    pub output_tokens: i32,
    pub cache_read_tokens: i32,
    pub cache_write_tokens: i32,
    pub service_tier: Option<String>,
    pub context_band: Option<String>,
    pub billing_details: Option<serde_json::Value>,
    pub total_tokens: i32,
    /// Nano-dollars (scale 9).
    pub total_cost: i64,
    pub inference_type: String,
    pub stop_reason: Option<String>,
    pub response_id: Option<String>,
    pub provider_request_id: Option<String>,
    pub inference_id: Option<String>,
    pub image_count: Option<i32>,
}

/// A page of an organization's recorded inferences, newest first.
#[derive(Debug, Clone)]
pub struct UsageHistory {
    pub data: Vec<UsageHistoryEntry>,
    /// The organization's recorded request count (`total_requests` of its balance).
    pub total: usize,
    pub limit: i64,
    pub offset: i64,
}

/// Capacity of one active credit limit.
#[derive(Debug, Clone)]
pub struct CreditLimitBreakdown {
    pub credit_type: String,
    pub source: Option<String>,
    pub amount: i64,
    pub transferred_out: i64,
    pub effective_capacity: i64,
    pub consumed: i64,
    pub available: i64,
    pub currency: String,
}

/// An organization's spent total and remaining capacity. Amounts are nano-dollars (scale 9).
#[derive(Debug, Clone)]
pub struct OrganizationBalance {
    pub organization_id: String,
    pub legacy_unattributed_amount: i64,
    pub total_spent: i64,
    pub total_spent_display: String,
    pub spend_limit: Option<i64>,
    pub spend_limit_display: Option<String>,
    pub remaining: Option<i64>,
    pub remaining_display: Option<String>,
    pub total_requests: i64,
    pub total_tokens: i64,
    pub credit_limits: Vec<CreditLimitBreakdown>,
    pub unfunded_amount: i64,
}

fn organization_uuid(org_id: &str) -> Uuid {
    Uuid::parse_str(org_id).expect("organization id must be a UUID")
}

/// The newest `limit` usage rows of an organization after skipping `offset`.
pub async fn usage_history(org_id: &str, limit: i64, offset: i64) -> UsageHistory {
    let organization_id = organization_uuid(org_id);
    let database = seed_database().await;
    let client = database
        .pool()
        .get()
        .await
        .expect("Failed to get database connection");
    let rows = client
        .query(
            "SELECT id, workspace_id, api_key_id, model_name, input_tokens, output_tokens,
                    cache_read_tokens, cache_write_tokens, service_tier, context_band,
                    billing_details, total_tokens, total_cost, inference_type, stop_reason,
                    response_id, provider_request_id, inference_id, image_count
             FROM organization_usage_log
             WHERE organization_id = $1
             ORDER BY created_at DESC, id DESC
             LIMIT $2 OFFSET $3",
            &[&organization_id, &limit, &offset],
        )
        .await
        .expect("Failed to read usage history");
    let total: i64 = client
        .query_one(
            "SELECT COALESCE(
                 (SELECT total_requests FROM organization_balance WHERE organization_id = $1),
                 0
             )::BIGINT",
            &[&organization_id],
        )
        .await
        .expect("Failed to read the recorded request count")
        .get(0);
    UsageHistory {
        data: rows
            .iter()
            .map(|row| UsageHistoryEntry {
                id: row.get::<_, Uuid>("id").to_string(),
                workspace_id: row.get::<_, Uuid>("workspace_id").to_string(),
                api_key_id: row.get::<_, Uuid>("api_key_id").to_string(),
                model: row.get("model_name"),
                input_tokens: row.get("input_tokens"),
                output_tokens: row.get("output_tokens"),
                cache_read_tokens: row.get("cache_read_tokens"),
                cache_write_tokens: row.get("cache_write_tokens"),
                service_tier: row.get("service_tier"),
                context_band: row.get("context_band"),
                billing_details: row.get("billing_details"),
                total_tokens: row.get("total_tokens"),
                total_cost: row.get("total_cost"),
                inference_type: row.get("inference_type"),
                stop_reason: row.get("stop_reason"),
                response_id: row
                    .get::<_, Option<Uuid>>("response_id")
                    .map(|id| id.to_string()),
                provider_request_id: row.get("provider_request_id"),
                inference_id: row
                    .get::<_, Option<Uuid>>("inference_id")
                    .map(|id| id.to_string()),
                image_count: row.get("image_count"),
            })
            .collect(),
        total: usize::try_from(total).expect("request count is not negative"),
        limit,
        offset,
    }
}

/// The balance and the active credit limits of an organization. Panics when the organization
/// has neither a usage balance nor a limit.
pub async fn organization_balance(org_id: &str) -> OrganizationBalance {
    let organization_id = organization_uuid(org_id);
    let database = seed_database().await;
    let client = database
        .pool()
        .get()
        .await
        .expect("Failed to get database connection");
    let balance = client
        .query_opt(
            "SELECT total_spent, legacy_unattributed_amount, total_requests, total_tokens
             FROM organization_balance
             WHERE organization_id = $1",
            &[&organization_id],
        )
        .await
        .expect("Failed to read organization balance");
    let limits = client
        .query(
            "SELECT olh.spend_limit, olh.credit_type, olh.source, olh.currency,
                    olh.transferred_out, olh.effective_capacity,
                    COALESCE(consumed.amount, 0)::BIGINT AS consumed,
                    reserved_credit(olh.organization_id, olh.credit_type) AS reserved,
                    COALESCE(balance.unresolved_unfunded_amount, 0)::BIGINT AS unfunded,
                    COALESCE(balance.legacy_unattributed_amount, 0)::BIGINT AS unattributed
             FROM organization_credit_capacities olh
             LEFT JOIN organization_credit_consumption consumed
               ON consumed.organization_id = olh.organization_id
              AND consumed.credit_type = olh.credit_type
             LEFT JOIN organization_balance balance
               ON balance.organization_id = olh.organization_id
             WHERE olh.organization_id = $1 AND olh.effective_until IS NULL
             ORDER BY olh.credit_type, olh.effective_from DESC",
            &[&organization_id],
        )
        .await
        .expect("Failed to read organization limits");
    assert!(
        balance.is_some() || !limits.is_empty(),
        "organization {org_id} has neither usage nor a limit"
    );

    let credit_limits: Vec<CreditLimitBreakdown> = limits
        .iter()
        .map(|row| {
            let effective_capacity: i64 = row.get("effective_capacity");
            let consumed: i64 = row.get("consumed");
            let reserved: i64 = row.get("reserved");
            CreditLimitBreakdown {
                credit_type: row.get("credit_type"),
                source: row.get("source"),
                amount: row.get("spend_limit"),
                transferred_out: row.get("transferred_out"),
                effective_capacity,
                consumed,
                available: effective_capacity
                    .saturating_sub(consumed)
                    .saturating_sub(reserved)
                    .max(0),
                currency: row.get("currency"),
            }
        })
        .collect();
    let (spend_limit, remaining, unfunded_amount) = match limits.first() {
        None => (None, None, 0),
        Some(first) => {
            let unattributed: i64 = first.get("unattributed");
            let spend_limit = credit_limits
                .iter()
                .map(|limit| limit.amount)
                .fold(0_i64, i64::saturating_add);
            let remaining = credit_limits
                .iter()
                .map(|limit| limit.available)
                .fold(0_i64, i64::saturating_add)
                .saturating_sub(unattributed)
                .max(0);
            (Some(spend_limit), Some(remaining), first.get("unfunded"))
        }
    };

    let (total_spent, legacy_unattributed_amount, total_requests, total_tokens) = match &balance {
        Some(row) => (
            row.get("total_spent"),
            row.get("legacy_unattributed_amount"),
            row.get("total_requests"),
            row.get("total_tokens"),
        ),
        None => (0, 0, 0, 0),
    };
    OrganizationBalance {
        organization_id: organization_id.to_string(),
        legacy_unattributed_amount,
        total_spent,
        total_spent_display: format_amount(total_spent),
        spend_limit,
        spend_limit_display: spend_limit.map(format_amount),
        remaining,
        remaining_display: remaining.map(format_amount),
        total_requests,
        total_tokens,
        credit_limits,
        unfunded_amount,
    }
}

/// The recorded cost, in nano-dollars, of each inference ID the organization has a usage row
/// for. IDs without a row are absent from the map.
pub async fn billed_costs(org_id: &str, inference_ids: &[Uuid]) -> HashMap<Uuid, i64> {
    let organization_id = organization_uuid(org_id);
    let database = seed_database().await;
    let client = database
        .pool()
        .get()
        .await
        .expect("Failed to get database connection");
    client
        .query(
            "SELECT inference_id, total_cost
             FROM organization_usage_log
             WHERE organization_id = $1 AND inference_id = ANY($2)",
            &[&organization_id, &inference_ids],
        )
        .await
        .expect("Failed to read billed costs")
        .iter()
        .filter_map(|row| {
            row.get::<_, Option<Uuid>>("inference_id")
                .map(|id| (id, row.get::<_, i64>("total_cost")))
        })
        .collect()
}

/// The recorded cost of the organization's newest usage row, 0 when it has none. The response
/// headers carry the request id, not the usage record's id, so a test that made one request
/// for the organization reads its cost here.
pub async fn latest_billed_cost(org_id: &str) -> i64 {
    usage_history(org_id, 1, 0)
        .await
        .data
        .first()
        .map_or(0, |entry| entry.total_cost)
}

/// The recorded cost of one inference, 0 when the organization has no usage row for it.
pub async fn billed_cost(org_id: &str, inference_id: Uuid) -> i64 {
    billed_costs(org_id, &[inference_id])
        .await
        .remove(&inference_id)
        .unwrap_or(0)
}
