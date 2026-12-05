use crate::common::*;

/// A key whose own spend limit is used up is refused with 402 even though the organization
/// still has credit.
#[tokio::test]
async fn test_api_key_spend_limit_enforcement() {
    let server = setup_test_server().await;
    let org = setup_org_with_credits(&server, 10000000000i64).await; // $10.00 USD (high limit)

    // Create API key and set a very low limit
    let workspaces = list_workspaces(&server, org.id.clone()).await;
    let workspace = workspaces.first().unwrap();
    let api_key_resp =
        create_api_key_in_workspace(&server, workspace.id.clone(), "Test API Key".to_string())
            .await;
    let api_key = api_key_resp.key.clone().unwrap();

    // Set API key spend limit to a very low amount (1 nano-dollar)
    seeding::seed_api_key_spend_limit(&api_key_resp.id, 1).await;

    let model_name = setup_qwen_model(&server).await;

    // First request might succeed or fail depending on timing
    let _response1 = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&serde_json::json!({
            "model": model_name,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": false,
            "max_tokens": 10
        }))
        .await;

    // Wait for usage to be recorded
    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;

    // Second request should fail with API key limit exceeded
    let response2 = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&serde_json::json!({
            "model": model_name,
            "messages": [{"role": "user", "content": "Hi again"}],
            "stream": false,
            "max_tokens": 10
        }))
        .await;

    println!("Second request status: {}", response2.status_code());

    assert_eq!(
        response2.status_code(),
        402,
        "Expected 402 Payment Required for API key limit exceeded"
    );

    let error = serde_json::from_str::<api::models::ErrorResponse>(&response2.text())
        .expect("Failed to parse error response");

    assert_eq!(
        error.error.r#type, "api_key_limit_exceeded",
        "Error type should be api_key_limit_exceeded"
    );
    assert!(
        error.error.message.contains("API key spend limit exceeded"),
        "Error message should mention API key limit"
    );
}
