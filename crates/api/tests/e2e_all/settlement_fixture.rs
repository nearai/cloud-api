//! Fixtures for the tests that run an inference route against a server with the Anthropic
//! messages route on and a mock provider, then check that no budget reservation was left behind.

use crate::common::*;
use std::sync::Arc;
use uuid::Uuid;

pub(super) async fn server() -> (
    axum_test::TestServer,
    Arc<inference_providers::mock::MockProvider>,
    Arc<services::inference_provider_pool::InferenceProviderPool>,
    Arc<database::Database>,
) {
    let database = Arc::new(database::Database::new(db_setup::create_test_pool().await));
    let mut config = test_config();
    config.external_providers.enable_anthropic_messages = true;
    config.external_providers.timeout_seconds = 5;
    config.internal_usage_token = Some("test-internal-secret".into());
    assert_mock_user_in_db(&database).await;
    let auth = api::init_auth_services(database.clone(), &config);
    let (pool, mock) = api::init_inference_providers_with_mocks(&config).await;
    let services = api::init_domain_services_with_pool(
        database.clone(),
        &config,
        pool.clone(),
        Arc::new(services::metrics::MockMetricsService),
        None,
    )
    .await;
    let app = build_app_with_config_and_options(
        database.clone(),
        auth,
        services,
        Arc::new(config),
        E2E_APP_BUILD_OPTIONS,
    );
    (axum_test::TestServer::new(app), mock, pool, database)
}

/// Inference requests place no hold: `count` usage rows exist and no reservation does.
pub(super) async fn assert_clean_settlements(db: &database::Database, org: Uuid, count: i64) {
    let row = db
        .pool()
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT (SELECT count(*) FROM usage_budget_reservations WHERE organization_id=$1),
             reserved_credit($1),
             (SELECT count(*) FROM organization_usage_log WHERE organization_id=$1)",
            &[&org],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, i64>(0), 0, "no reservation is placed");
    assert_eq!(row.get::<_, i64>(1), 0);
    assert_eq!(row.get::<_, i64>(2), count);
}
