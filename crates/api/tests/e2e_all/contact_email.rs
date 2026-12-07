//! Notification recipients: a user with only a placeholder address is skipped, and a
//! verified contact email is preferred over the login address.

use crate::common::*;
use api::models::BatchUpdateModelApiRequest;
use database::Database;
use jiff::Timestamp;
use services::admin::AdminRepository;
use services::email::near_placeholder_email;
use std::sync::Arc;
use uuid::Uuid;

/// Stores a verified contact email directly: the routes that wrote it are no
/// longer served here, but the columns are still read.
async fn set_verified_contact_email(
    client: &deadpool_postgres::Object,
    user_id: Uuid,
    address: &str,
) {
    client
        .execute(
            "UPDATE users SET contact_email = $2, contact_email_verified_at = NOW(), \
             email_opt_in_at = NOW() WHERE id = $1",
            &[&user_id, &address],
        )
        .await
        .unwrap();
}

/// A user who signed in with an email address, as a mock session user.
async fn new_email_user(database: &Arc<Database>) -> (String, Uuid, String) {
    let (session, email) = setup_unique_test_session(database).await;
    let user_id = seeding::user_id_for_session(&session);
    (session, user_id, email)
}

/// A user whose only address is the placeholder derived from a NEAR account id.
async fn new_wallet_user(database: &Arc<Database>) -> (String, Uuid) {
    let account_id = format!("ce-{}.testnet", Uuid::new_v4().simple());
    let user_id = Uuid::new_v4();
    database
        .pool()
        .get()
        .await
        .unwrap()
        .execute(
            "INSERT INTO users (id, email, username, display_name, auth_provider,
                                provider_user_id, created_at, updated_at)
             VALUES ($1, $2, $3, $3, 'near', $3, NOW(), NOW())",
            &[&user_id, &near_placeholder_email(&account_id), &account_id],
        )
        .await
        .unwrap();
    (format!("rt_{user_id}"), user_id)
}

fn new_address() -> String {
    format!("ce-{}@example.com", Uuid::new_v4().simple())
}

fn minimal_model_upsert(extra_aliases: &[&str]) -> serde_json::Value {
    let mut v = serde_json::json!({
        "inputCostPerToken":  { "amount": 1_000_000, "currency": "USD" },
        "outputCostPerToken": { "amount": 2_000_000, "currency": "USD" },
        "modelDisplayName":   "Deprecation Test Model",
        "modelDescription":   "Synthetic model for deprecation e2e",
        "contextLength":      4096,
        "maxOutputLength": 1024,
        "verifiable":         false,
        "isActive":           true,
    });
    if !extra_aliases.is_empty() {
        v["aliases"] = serde_json::json!(extra_aliases);
    }
    v
}

async fn create_model(
    server: &axum_test::TestServer,
    name: &str,
    aliases: &[&str],
) -> api::models::ModelWithPricing {
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        name.to_string(),
        serde_json::from_value(minimal_model_upsert(aliases)).unwrap(),
    );
    let updated = seed_models(server, batch, get_session_id()).await;
    updated.into_iter().next().expect("Model should be created")
}

async fn seed_recent_usage(
    database: &database::Database,
    organization_id: uuid::Uuid,
    workspace_id: uuid::Uuid,
    api_key_id: uuid::Uuid,
    model_name: &str,
) {
    let client = database.pool().get().await.unwrap();
    let model_id: uuid::Uuid = client
        .query_one(
            "SELECT id FROM models WHERE model_name = $1",
            &[&model_name],
        )
        .await
        .unwrap()
        .get(0);
    client
        .execute(
            r#"
            INSERT INTO organization_usage_log (
                id, organization_id, workspace_id, api_key_id,
                model_id, model_name, input_tokens, output_tokens,
                total_tokens, input_cost, output_cost, total_cost,
                inference_type, created_at
            ) VALUES ($1, $2, $3, $4, $5, $6, 10, 10, 20, 1, 1, 2,
                      'chat_completion', NOW())
            "#,
            &[
                &uuid::Uuid::new_v4(),
                &organization_id,
                &workspace_id,
                &api_key_id,
                &model_id,
                &model_name,
            ],
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn notification_recipients_skip_placeholder_users_and_use_the_contact_email() {
    let (server, database) = setup_test_server_with_database().await;
    let old = format!("test-contact-email-old-{}", Uuid::new_v4());
    create_model(&server, &old, &[]).await;

    // Two organizations used the model: one owned by a wallet user, one by a
    // user who signs in with an email.
    let (wallet_session, wallet_user) = new_wallet_user(&database).await;
    let (email_session, email_user, login_address) = new_email_user(&database).await;
    for session in [&wallet_session, &email_session] {
        let org_id = create_org_with_session(&server, session).await.id;
        let workspaces = list_workspaces_with_session(&server, org_id.clone(), session).await;
        let workspace = workspaces.first().unwrap();
        let api_key = create_api_key_in_workspace_with_session(
            &server,
            workspace.id.clone(),
            "contact-email".to_string(),
            session,
        )
        .await;
        seed_recent_usage(
            &database,
            Uuid::parse_str(&org_id).unwrap(),
            Uuid::parse_str(&workspace.id).unwrap(),
            Uuid::parse_str(&api_key.id).unwrap(),
            &old,
        )
        .await;
    }

    let repository = database::repositories::AdminCompositeRepository::new(database.pool().clone());
    let since = Timestamp::now() - jiff::SignedDuration::from_hours(30 * 24);
    let recipients = || async {
        let deprecation: Vec<(Uuid, String)> = repository
            .list_model_deprecation_recipients(&old, since)
            .await
            .unwrap()
            .into_iter()
            .map(|recipient| (recipient.user_id, recipient.email))
            .collect();
        let pricing: Vec<(Uuid, String)> = repository
            .list_pricing_change_recipients(std::slice::from_ref(&old), since)
            .await
            .unwrap()
            .into_iter()
            .map(|recipient| (recipient.user_id, recipient.email))
            .collect();
        (deprecation, pricing)
    };

    // The wallet user has only a placeholder address: not a recipient.
    let only_email_user = vec![(email_user, login_address.clone())];
    assert_eq!(
        recipients().await,
        (only_email_user.clone(), only_email_user)
    );

    // Once the contact email is verified, it is the address used.
    let address = new_address();
    set_verified_contact_email(&database.pool().get().await.unwrap(), wallet_user, &address).await;
    let (mut deprecation, mut pricing) = recipients().await;
    let mut expected = vec![(email_user, login_address), (wallet_user, address)];
    deprecation.sort();
    pricing.sort();
    expected.sort();
    assert_eq!(deprecation, expected);
    assert_eq!(pricing, expected);
}
