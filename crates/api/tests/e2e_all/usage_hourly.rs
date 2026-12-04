//! usage_hourly test support: seed raw rows and fill the aggregate the way reports read it.

use database::repositories::usage_hourly::{
    RAW_HOURLY_SELECT, USAGE_HOURLY_COLUMNS, USAGE_HOURLY_LOCK_KEY,
};
use jiff::{SignedDuration, Timestamp};

pub(crate) fn random_past_hour() -> Timestamp {
    let hours = (uuid::Uuid::new_v4().as_u128() % (20 * 365 * 24)) as i64;
    "2001-01-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap() + SignedDuration::from_hours(hours)
}

/// One raw usage row; total_tokens is input + output.
#[derive(Default)]
struct RawRow<'a> {
    input_tokens: i32,
    output_tokens: i32,
    cache_read_tokens: i32,
    total_cost: i64,
    ttft_ms: Option<i32>,
    avg_itl_ms: Option<f64>,
    stop_reason: Option<&'a str>,
    served_provider_type: Option<&'a str>,
}

async fn insert_raw_row(
    f: &crate::admin_provider_attribution_support::PlatformProviderUsageFixture,
    created_at: Timestamp,
    r: RawRow<'_>,
) {
    let client = f.database.pool().get().await.unwrap();
    client
        .execute(
            "INSERT INTO organization_usage_log (
                organization_id, workspace_id, api_key_id, model_id, model_name,
                input_tokens, output_tokens, total_tokens, cache_read_tokens,
                input_cost, output_cost, total_cost, request_type, inference_type, created_at,
                ttft_ms, avg_itl_ms, stop_reason, served_provider_type, served_via_fallback)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$6::INTEGER + $7::INTEGER,$8,$9,0,$9,'chat_completion','chat_completion',$10,
                     $11,$12,$13,$14,false)",
            &[
                &f.organization_id,
                &f.workspace_id,
                &f.api_key_id,
                &f.model_id,
                &f.model_name,
                &r.input_tokens,
                &r.output_tokens,
                &r.cache_read_tokens,
                &r.total_cost,
                &created_at,
                &r.ttft_ms,
                &r.avg_itl_ms,
                &r.stop_reason,
                &r.served_provider_type,
            ],
        )
        .await
        .unwrap();
}

pub(crate) async fn insert_raw(
    f: &crate::admin_provider_attribution_support::PlatformProviderUsageFixture,
    created_at: Timestamp,
    total_cost: i64,
    tokens: i32,
    ttft_ms: Option<i32>,
    stop_reason: Option<&str>,
    served_provider_type: Option<&str>,
) {
    let row = RawRow {
        input_tokens: tokens,
        total_cost,
        ttft_ms,
        stop_reason,
        served_provider_type,
        ..Default::default()
    };
    insert_raw_row(f, created_at, row).await;
}

/// Recompute `usage_hourly` for `[from, to)` so reports see the rows a test seeded. Both
/// bounds must be whole UTC hours (PR B's recompute rejects anything else). Readers serve
/// only what `usage_hourly` holds (spec §6); `Wait` serializes with every other
/// recompute, and replace semantics over append-only raw rows mean a later recompute never
/// drops another test's rows.
pub(crate) async fn recompute_usage_hours(from: Timestamp, to: Timestamp) {
    let pool = crate::common::db_setup::create_test_pool().await;
    let mut client = pool.get().await.unwrap();
    let tx = client.transaction().await.unwrap();
    tx.execute(
        "SELECT pg_advisory_xact_lock($1)",
        &[&USAGE_HOURLY_LOCK_KEY],
    )
    .await
    .unwrap();
    tx.execute(
        "DELETE FROM usage_hourly WHERE hour >= $1 AND hour < $2",
        &[&from, &to],
    )
    .await
    .unwrap();
    tx.execute(
        &format!(
            "INSERT INTO usage_hourly ({USAGE_HOURLY_COLUMNS}) {RAW_HOURLY_SELECT} \
             FROM organization_usage_log WHERE created_at >= $1 AND created_at < $2 \
             GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"
        ),
        &[&from, &to],
    )
    .await
    .unwrap();
    tx.commit().await.unwrap();
}

/// Floor to the UTC hour.
pub(crate) fn trunc_hour(t: Timestamp) -> Timestamp {
    let secs = t.as_second();
    Timestamp::from_second(secs - secs.rem_euclid(3600)).unwrap()
}

/// Recompute the hours a test's live requests landed in: from ten minutes ago through the
/// current (open) hour. Every e2e test finishes well within ten minutes (nextest
/// terminates at 120 s).
pub(crate) async fn recompute_recent_usage() {
    let now = Timestamp::now();
    recompute_usage_hours(
        trunc_hour(now - SignedDuration::from_mins(10)),
        trunc_hour(now) + SignedDuration::from_hours(1),
    )
    .await;
}

#[tokio::test]
async fn usage_hourly_rejects_rows_without_ttft_threshold_counts() {
    let pool = crate::common::db_setup::create_test_pool().await;
    let client = pool.get().await.unwrap();
    let err = client
        .execute(
            "INSERT INTO usage_hourly (hour, organization_id, workspace_id, api_key_id, model_id,
                model_name, inference_type, served_provider_type, served_provider_tier,
                served_via_fallback, request_count, input_tokens, output_tokens,
                cache_read_tokens, total_tokens, total_cost, error_count, incomplete_count,
                stop_reason_count, ttft_count, ttft_sum_ms, ttft_p50_ms, ttft_p95_ms,
                ttft_p99_ms, itl_count, itl_sum_ms, itl_p95_ms, last_usage_at)
             VALUES ($1, gen_random_uuid(), gen_random_uuid(), gen_random_uuid(),
                gen_random_uuid(), 'pre-v0082', NULL, NULL, NULL, false, 1, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, NULL, NULL, NULL, 0, 0, NULL, $1)",
            &[&random_past_hour()],
        )
        .await
        .expect_err("a pre-V0082 column list must be rejected");
    assert_eq!(
        err.code(),
        Some(&tokio_postgres::error::SqlState::NOT_NULL_VIOLATION)
    );
}
