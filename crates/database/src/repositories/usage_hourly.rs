//! Read-side SQL over the usage_hourly aggregate: the `usage_rows` CTE that serves whole
//! settled hours from the aggregate and the rest from raw organization_usage_log rows.

/// Distinct from database_encryption's GLOBAL_WORKER_LOCK_KEY (0x4e454152444245).
pub const USAGE_HOURLY_LOCK_KEY: i64 = 0x55534147454852; // "USAGEHR"
/// Hours the readers re-read from raw rows below the aggregate's newest hour.
pub const REREAD_HOURS: i64 = 3;

/// usage_hourly's columns in table order; `RAW_HOURLY_SELECT` produces the same shape.
pub const USAGE_HOURLY_COLUMNS: &str =
    "hour, organization_id, workspace_id, api_key_id, model_id, \
    model_name, inference_type, served_provider_type, served_provider_tier, served_via_fallback, \
    request_count, input_tokens, output_tokens, cache_read_tokens, total_tokens, total_cost, \
    error_count, incomplete_count, stop_reason_count, \
    ttft_count, ttft_sum_ms, ttft_p50_ms, ttft_p95_ms, ttft_p99_ms, \
    itl_count, itl_sum_ms, itl_p95_ms, last_usage_at, \
    ttft_under_5s_count, ttft_under_10s_count, ttft_under_60s_count";

/// One usage_hourly row per UTC hour and grain from raw rows; callers add FROM, WHERE and
/// `GROUP BY 1..10`. `usage_rows_cte` uses it for the raw-served hours. It must stay equal
/// to the select the aggregate job uses, or raw-served and aggregated hours disagree.
pub const RAW_HOURLY_SELECT: &str = r#"
SELECT
    date_trunc('hour', created_at, 'UTC'), organization_id, workspace_id, api_key_id, model_id, model_name,
    inference_type, served_provider_type, served_provider_tier, served_via_fallback,
    COUNT(*),
    COALESCE(SUM(input_tokens), 0)::BIGINT, COALESCE(SUM(output_tokens), 0)::BIGINT,
    COALESCE(SUM(cache_read_tokens), 0)::BIGINT, COALESCE(SUM(total_tokens), 0)::BIGINT,
    COALESCE(SUM(total_cost), 0)::BIGINT,
    COUNT(*) FILTER (WHERE stop_reason IN ('provider_error', 'timeout')),
    COUNT(*) FILTER (WHERE stop_reason = 'incomplete'),
    COUNT(stop_reason),
    COUNT(ttft_ms), COALESCE(SUM(ttft_ms), 0)::BIGINT,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ttft_ms),
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY ttft_ms),
    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY ttft_ms),
    COUNT(avg_itl_ms), COALESCE(SUM(avg_itl_ms), 0)::DOUBLE PRECISION,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY avg_itl_ms),
    MAX(created_at),
    COUNT(*) FILTER (WHERE ttft_ms < 5000),
    COUNT(*) FILTER (WHERE ttft_ms < 10000),
    COUNT(*) FILTER (WHERE ttft_ms < 60000)
"#;

/// CTEs `usage_bounds, usage_rows`: rows shaped like usage_hourly that cover exactly
/// `[start, end)` (SQL expressions, usually `$n` parameters). Whole hours below the
/// watermark come from usage_hourly; the partial edge hours and everything at or after the
/// watermark come from raw rows grouped by `RAW_HOURLY_SELECT`. The watermark is the earlier
/// of the last computed hour + 1h and the start of the re-read window, so sums,
/// counts and costs equal a raw read of the same range; only cross-hour percentiles are
/// approximate. Raw reads are bounded to the edges plus the re-read tail (an empty aggregate,
/// as during catch-up, reads the whole range raw). Readers select from `usage_rows` without
/// a time predicate of their own.
fn usage_rows_cte(start: &str, end: &str) -> String {
    let reread_hours = REREAD_HOURS;
    format!(
        r#"usage_bounds AS MATERIALIZED (
    SELECT agg_from,
           GREATEST(agg_from, LEAST(date_trunc('hour', ({end})::timestamptz, 'UTC'), watermark)) AS agg_to
    FROM (
        SELECT LEAST(
                   CASE WHEN date_trunc('hour', ({start})::timestamptz, 'UTC') = ({start})::timestamptz
                        THEN ({start})::timestamptz
                        ELSE date_trunc('hour', ({start})::timestamptz, 'UTC') + INTERVAL '1 hour'
                   END,
                   ({end})::timestamptz) AS agg_from,
               LEAST(COALESCE((SELECT MAX(hour) FROM usage_hourly) + INTERVAL '1 hour',
                              '-infinity'::timestamptz),
                     date_trunc('hour', now(), 'UTC') - INTERVAL '{reread_hours} hours') AS watermark
    ) bounds
),
usage_rows AS (
    SELECT {USAGE_HOURLY_COLUMNS} FROM usage_hourly
    WHERE hour >= (SELECT agg_from FROM usage_bounds) AND hour < (SELECT agg_to FROM usage_bounds)
    UNION ALL
    {RAW_HOURLY_SELECT}
    FROM (
        SELECT * FROM organization_usage_log
        WHERE created_at >= ({start})::timestamptz AND created_at < (SELECT agg_from FROM usage_bounds)
        UNION ALL
        SELECT * FROM organization_usage_log
        WHERE created_at >= (SELECT agg_to FROM usage_bounds) AND created_at < ({end})::timestamptz
    ) raw
    GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
)"#
    )
}

/// `sql` with the `usage_rows` CTEs over `[start, end)` prepended, merged into `sql`'s own
/// leading `WITH` when it has one.
pub(crate) fn with_usage_rows(start: &str, end: &str, sql: &str) -> String {
    let cte = usage_rows_cte(start, end);
    match sql.trim_start().strip_prefix("WITH ") {
        Some(rest) => format!("WITH {cte},\n{rest}"),
        None => format!("WITH {cte}\n{sql}"),
    }
}
