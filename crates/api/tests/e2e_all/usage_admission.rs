use crate::common::*;
use database::repositories::PostgresAdminSettingsRepository;
use serde_json::{json, Value};
use services::admin_settings::{AdminSettingsRepository, AdminSettingsService};
use services::usage::budget::policy::{
    AdmissionMode, AdmissionPolicy, AdmissionSettings, UsageAdmissionKey,
};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

pub(super) async fn server(
    settings: AdmissionSettings,
) -> (
    axum_test::TestServer,
    Arc<inference_providers::mock::MockProvider>,
    Arc<services::inference_provider_pool::InferenceProviderPool>,
    Arc<database::Database>,
) {
    let (server, mock, pool, database, _) = server_with_policy(settings).await;
    (server, mock, pool, database)
}

type PolicyFixture = (
    axum_test::TestServer,
    Arc<inference_providers::mock::MockProvider>,
    Arc<services::inference_provider_pool::InferenceProviderPool>,
    Arc<database::Database>,
    Arc<AdminSettingsService>,
);

async fn server_with_policy(settings: AdmissionSettings) -> PolicyFixture {
    let fixture = server_with_stored_policy(serde_json::to_value(settings).unwrap()).await;
    assert!(fixture.4.reload().await);
    fixture
}

async fn server_with_stored_policy(value: Value) -> PolicyFixture {
    let database = Arc::new(database::Database::new(db_setup::create_test_pool().await));
    let mut config = test_config();
    config.external_providers.enable_anthropic_messages = true;
    config.external_providers.timeout_seconds = 5;
    config.internal_usage_token = Some("test-internal-secret".into());
    assert_mock_user_in_db(&database).await;
    let auth = api::init_auth_services(database.clone(), &config);
    let (pool, mock) = api::init_inference_providers_with_mocks(&config).await;
    // Each test changes global defaults on its own connection. The actual repository still
    // reads the organization rows and the global setting in one PostgreSQL statement.
    let policy_pool = db_setup::create_test_pool().await;
    policy_pool.current().unwrap().resize(1);
    policy_pool
        .get()
        .await
        .unwrap()
        .batch_execute(
            "CREATE TEMP TABLE admin_settings (LIKE public.admin_settings INCLUDING ALL)",
        )
        .await
        .unwrap();
    let repository = Arc::new(PostgresAdminSettingsRepository::new(policy_pool));
    repository
        .upsert("usage_admission", value, Uuid::new_v4())
        .await
        .unwrap();
    let settings = Arc::new(
        AdminSettingsService::builder(repository)
            .register::<UsageAdmissionKey>(Arc::new(arc_swap::ArcSwap::from_pointee(
                AdmissionSettings::default(),
            )))
            .build(),
    );
    let services = api::init_domain_services_with_pool(
        database.clone(),
        &config,
        auth.organization_service.clone(),
        pool.clone(),
        Arc::new(services::metrics::MockMetricsService),
        Some(settings.clone()),
    )
    .await;
    let app = build_app_with_config_and_options(
        database.clone(),
        auth,
        services,
        Arc::new(config),
        E2E_APP_BUILD_OPTIONS,
    );
    (
        axum_test::TestServer::new(app),
        mock,
        pool,
        database,
        settings,
    )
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

pub(super) fn enforcing_settings() -> AdmissionSettings {
    AdmissionSettings {
        defaults: AdmissionPolicy {
            mode: AdmissionMode::Enforce,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[tokio::test]
async fn chat_stream_settles_once_without_marking_its_hold_unknown() {
    let (server, _, _, db) = server(enforcing_settings()).await;
    let org = setup_org_with_credits(&server, 10_000_000_000).await;
    let key = get_api_key_for_org(&server, org.id.clone()).await;
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .json(
            &json!({"model":E2E_QWEN_MODEL_NAME,"messages":[{"role":"user","content":"Hi"}],
                       "stream":true,"max_tokens":8}),
        )
        .await;
    response.assert_status_ok();
    assert!(response.text().contains("[DONE]"));
    let org = Uuid::parse_str(&org.id).unwrap();
    let client = db.pool().get().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let posted: bool = client
                .query_one(
                    "SELECT EXISTS (SELECT 1 FROM organization_usage_log WHERE organization_id=$1)",
                    &[&org],
                )
                .await
                .unwrap()
                .get(0);
            if posted {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the stream's background settlement should commit");
    assert_clean_settlements(&db, org, 1).await;
}

#[tokio::test]
async fn audit_and_off_do_not_reject_chat_on_estimation_metadata() {
    for mode in [AdmissionMode::Audit, AdmissionMode::Off] {
        let settings = AdmissionSettings {
            defaults: AdmissionPolicy {
                mode,
                ..Default::default()
            },
            ..Default::default()
        };
        let (server, _, _, db) = server(settings).await;
        setup_qwen_model(&server).await;
        let org = setup_org_with_credits(&server, 1_000_000_000).await;
        let key = get_api_key_for_org(&server, org.id.clone()).await;
        for stream in [false, true] {
            server.post("/v1/chat/completions")
                .add_header("Authorization", format!("Bearer {key}"))
                .json(&json!({"model":E2E_QWEN_MODEL_NAME, "messages":[{"role":"user","content":"hello"}],
                    "max_tokens":8, "max_output_tokens":-1, "stream":stream}))
                .await.assert_status_ok();
        }
        let count: i64 = db
            .pool()
            .get()
            .await
            .unwrap()
            .query_one(
                "SELECT COUNT(*) FROM usage_budget_reservations WHERE organization_id=$1",
                &[&Uuid::parse_str(&org.id).unwrap()],
            )
            .await
            .unwrap()
            .get(0);
        assert_eq!(count, 0);
    }
}
