// E2E tests for unlisted models (`isListed: false`).
//
// An unlisted model is an active, priced catalog row that the public catalog
// endpoints leave out. Trusted services read it from `GET /v1/internal/models`. These tests
// read the catalog from the database, which the model pool and catalog code still do. How a
// model becomes listed or unlisted, and the billing of usage reported for one, are not
// covered here: the platform owns the first, and `internal_usage.rs` covers the second.

use crate::common::*;
use api::models::BatchUpdateModelApiRequest;

const INTERNAL_TOKEN: &str = "unlisted-models-internal-secret";

async fn server_with_internal_token() -> axum_test::TestServer {
    setup_test_server_with_config(|config| {
        config.internal_usage_token = Some(INTERNAL_TOKEN.to_string());
    })
    .await
}

fn unique_model_name(prefix: &str) -> String {
    format!("{prefix}-{}", uuid::Uuid::new_v4())
}

/// Create or update one model by seeding and return its entry.
async fn upsert_model(
    server: &axum_test::TestServer,
    model_name: &str,
    fields: serde_json::Value,
) -> serde_json::Value {
    let mut batch = BatchUpdateModelApiRequest::new();
    batch.insert(
        model_name.to_string(),
        serde_json::from_value(fields).expect("valid model update"),
    );
    let updated = seed_models(server, batch, get_session_id()).await;
    let model = updated
        .into_iter()
        .find(|model| model.model_id == model_name)
        .expect("the upserted model is in the response");
    serde_json::to_value(model).expect("model serializes")
}

/// A priced, active row with no inference URL: what a lane-only model looks like.
fn new_model_fields(is_listed: Option<bool>) -> serde_json::Value {
    let mut fields = serde_json::json!({
        "inputCostPerToken": { "amount": 100, "currency": "USD" },
        "outputCostPerToken": { "amount": 500, "currency": "USD" },
        "modelDisplayName": "Unlisted Test Model",
        "modelDescription": "A model used by the unlisted-model e2e tests",
        "contextLength": 131072,
        "maxOutputLength": 32768,
        "verifiable": false,
        "attestationSupported": false,
        "isActive": true
    });
    if let Some(is_listed) = is_listed {
        fields["isListed"] = serde_json::json!(is_listed);
    }
    fields
}

/// Ids on the public, unauthenticated `GET /v1/models`.
async fn public_model_ids(server: &axum_test::TestServer) -> Vec<String> {
    let response = server.get("/v1/models").await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    response
        .json::<api::models::ModelsResponse>()
        .data
        .into_iter()
        .map(|model| model.id)
        .collect()
}

/// Ids on the public, unauthenticated `GET /v1/model/list`.
async fn public_model_list_ids(server: &axum_test::TestServer) -> Vec<String> {
    let response = server.get("/v1/model/list?limit=100000").await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: serde_json::Value = response.json();
    body["models"]
        .as_array()
        .expect("models is an array")
        .iter()
        .map(|model| model["modelId"].as_str().expect("modelId").to_string())
        .collect()
}

async fn public_model_detail_status(server: &axum_test::TestServer, identifier: &str) -> u16 {
    server
        .get(&format!("/v1/model/{identifier}"))
        .await
        .status_code()
        .as_u16()
}

/// Entries of `GET /v1/internal/models`, read with the service token.
async fn internal_models(server: &axum_test::TestServer) -> Vec<serde_json::Value> {
    let response = server
        .get("/v1/internal/models")
        .add_header("Authorization", format!("Bearer {INTERNAL_TOKEN}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.header("cache-control"), "no-store");
    let body: serde_json::Value = response.json();
    assert_eq!(body["object"], "list");
    body["data"].as_array().expect("data is an array").clone()
}

fn find_model<'a>(models: &'a [serde_json::Value], id: &str) -> Option<&'a serde_json::Value> {
    models.iter().find(|model| model["id"] == id)
}

#[tokio::test]
async fn unlisted_model_is_left_out_of_the_public_catalogs() {
    let server = server_with_internal_token().await;
    let model_name = unique_model_name("unlisted-model");
    let alias = unique_model_name("unlisted-alias");

    let mut fields = new_model_fields(Some(false));
    fields["aliases"] = serde_json::json!([alias]);
    let created = upsert_model(&server, &model_name, fields).await;
    assert_eq!(created["metadata"]["isListed"], false);

    assert!(!public_model_ids(&server).await.contains(&model_name));
    assert!(!public_model_list_ids(&server).await.contains(&model_name));
    assert_eq!(public_model_detail_status(&server, &model_name).await, 404);
    assert_eq!(public_model_detail_status(&server, &alias).await, 404);

    // The internal document carries it, with the public document's shape.
    let internal = internal_models(&server).await;
    let entry = find_model(&internal, &model_name).expect("unlisted model on the internal list");
    assert_eq!(entry["pricing"]["prompt"], "0.0000001");
    assert_eq!(entry["pricing"]["completion"], "0.0000005");
    assert_eq!(entry["context_length"], 131072);
    assert_eq!(entry["max_output_length"], 32768);
}

#[tokio::test]
async fn internal_models_requires_the_service_token() {
    let server = server_with_internal_token().await;

    let missing = server.get("/v1/internal/models").await;
    assert_eq!(missing.status_code(), 401, "{}", missing.text());

    let wrong = server
        .get("/v1/internal/models")
        .add_header("Authorization", "Bearer not-the-token")
        .await;
    assert_eq!(wrong.status_code(), 401, "{}", wrong.text());

    // An API key is not a service token.
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let with_api_key = server
        .get("/v1/internal/models")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(with_api_key.status_code(), 401, "{}", with_api_key.text());
}

#[tokio::test]
async fn internal_models_is_disabled_without_a_configured_token() {
    let server = setup_test_server().await;

    let response = server
        .get("/v1/internal/models")
        .add_header("Authorization", format!("Bearer {INTERNAL_TOKEN}"))
        .await;
    assert_eq!(response.status_code(), 503, "{}", response.text());
    let body: serde_json::Value = response.json();
    assert_eq!(body["error"]["type"], "endpoint_disabled");
}
