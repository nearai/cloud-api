//! The usage_hourly table rejects rows written with a pre-V0082 column list.

use jiff::{SignedDuration, Timestamp};

fn random_past_hour() -> Timestamp {
    let hours = (uuid::Uuid::new_v4().as_u128() % (20 * 365 * 24)) as i64;
    "2001-01-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap() + SignedDuration::from_hours(hours)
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
