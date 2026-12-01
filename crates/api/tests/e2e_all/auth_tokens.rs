use crate::common::*;
use database::repositories::SessionRepository;

// ============================================
// Refresh Token and Access Token Tests
// ============================================

#[tokio::test]
async fn test_create_access_token_from_refresh_token() {
    let server = setup_test_server().await;
    let refresh_token = get_session_id();

    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {refresh_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(response.status_code(), 200);

    let token_response = response.json::<api::models::AccessAndRefreshTokenResponse>();
    assert!(
        !token_response.access_token.is_empty(),
        "Access token should not be empty"
    );

    println!("✅ Successfully created access token from refresh token");
}

#[tokio::test]
async fn test_create_access_token_without_auth() {
    let server = setup_test_server().await;

    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(
        response.status_code(),
        401,
        "Should reject request without authorization"
    );

    println!("✅ Correctly rejected request without authorization");
}

#[tokio::test]
async fn test_create_access_token_with_invalid_refresh_token() {
    let server = setup_test_server().await;

    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", "Bearer invalid_token_xyz")
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(
        response.status_code(),
        401,
        "Should reject invalid refresh token"
    );

    println!("✅ Correctly rejected invalid refresh token");
}

#[tokio::test]
#[ignore] // MockAuthService doesn't distinguish between token types
async fn test_access_token_cannot_create_new_access_token() {
    let server = setup_test_server().await;

    // First get an access token
    let access_token = get_access_token_from_refresh_token(&server, get_session_id()).await;

    // Try to use access token to create another access token (should fail in production)
    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {access_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(
        response.status_code(),
        401,
        "Access token should not work on refresh token endpoint"
    );

    println!("✅ Correctly rejected access token on refresh token endpoint");
}

#[tokio::test]
async fn test_access_token_works_on_regular_endpoints() {
    let server = setup_test_server().await;
    let access_token = get_access_token_from_refresh_token(&server, get_session_id()).await;

    let response = server
        .get("/v1/organizations")
        .add_header("Authorization", format!("Bearer {access_token}"))
        .await;

    assert_eq!(response.status_code(), 200, "Access token should work");

    println!("✅ Access token works correctly on regular endpoints");
}

#[tokio::test]
async fn test_access_token_can_create_organization() {
    let server = setup_test_server().await;
    let access_token = get_access_token_from_refresh_token(&server, get_session_id()).await;

    let create_request = serde_json::json!({
        "name": format!("test-org-{}", uuid::Uuid::new_v4()),
        "description": "Created with access token"
    });

    let response = server
        .post("/v1/organizations")
        .add_header("Authorization", format!("Bearer {access_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&create_request)
        .await;

    assert_eq!(
        response.status_code(),
        200,
        "Should be able to create organization with access token"
    );

    let org = response.json::<api::models::OrganizationResponse>();
    assert!(!org.id.is_empty(), "Organization should have an ID");
    assert_eq!(org.name, create_request["name"].as_str().unwrap());

    println!("✅ Access token can perform authenticated actions");
}

#[tokio::test]
async fn test_create_access_token_success_user_agent_match() {
    // Spin up full test server (with MockAuthService, DB, etc.)
    let server = setup_test_server().await;

    // Simulate refresh token for user
    let refresh_token = "rt_mock_refresh_token";
    let user_agent = MOCK_USER_AGENT;

    // Perform API request
    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {refresh_token}"))
        .add_header("User-Agent", user_agent)
        .await;

    // Validate response
    assert_eq!(response.status_code(), 200, "Expected 200 OK");
    let body = response.json::<api::models::AccessAndRefreshTokenResponse>();

    assert!(
        body.access_token.len() > 10,
        "Access token should be non-empty"
    );
    assert!(
        body.refresh_token.starts_with("rt_"),
        "Refresh token should start with rt_"
    );

    println!("✅ Success: {body:?}");
}

#[tokio::test]
async fn test_create_access_token_success_user_agent_mismatch() {
    let server = setup_test_server().await;

    let refresh_token = "rt_mock_refresh_token";
    let user_agent = "Different User Agent";

    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {refresh_token}"))
        .add_header("User-Agent", user_agent)
        .await;

    assert_eq!(response.status_code(), 401, "Expected 401 Unauthorized");
    println!("Correctly rejected mismatched User-Agent");
}

#[tokio::test]
async fn test_refresh_token_rotation_reuses_predecessor_briefly() {
    let (server, database) =
        setup_test_server_with_config_and_database(|config| config.auth.mock = false).await;
    let user_id = uuid::Uuid::new_v4();
    let suffix = user_id.simple().to_string();
    let client = database.pool().get().await.unwrap();
    client
        .execute(
            "INSERT INTO users (id, email, username, auth_provider, provider_user_id, created_at, updated_at) \
             VALUES ($1, $2, $3, 'test', $4, NOW() - INTERVAL '30 days', NOW())",
            &[
                &user_id,
                &format!("rotation-http-{suffix}@example.test"),
                &format!("rotation-http-{suffix}"),
                &suffix,
            ],
        )
        .await
        .unwrap();
    drop(client);
    let (_, old_refresh_token) = SessionRepository::new(database.pool().clone())
        .create(user_id, None, MOCK_USER_AGENT.to_string(), 7 * 24)
        .await
        .unwrap();

    // Create an access token using the old refresh token
    let response1 = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {old_refresh_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(response1.status_code(), 200, "First request should succeed");
    let token_response1 = response1.json::<api::models::AccessAndRefreshTokenResponse>();
    let new_refresh_token = token_response1.refresh_token.clone();
    assert!(
        !new_refresh_token.is_empty(),
        "Should receive new refresh token"
    );
    assert_ne!(
        old_refresh_token, new_refresh_token,
        "New refresh token should be different from old one"
    );

    // Validate that the new refresh token has an extended expiration time (7 days = 168 hours)
    let now = jiff::Timestamp::now();
    let expected_expiration = now + jiff::SignedDuration::from_hours(7 * 24);
    let actual_expiration = token_response1.refresh_token_expiration;

    // Allow 5 minutes tolerance for test execution time
    let tolerance = jiff::SignedDuration::from_mins(5);
    let min_expected = expected_expiration - tolerance;
    let max_expected = expected_expiration + tolerance;

    assert!(
        actual_expiration >= min_expected && actual_expiration <= max_expected,
        "New refresh token expiration should be approximately 7 days from now. Expected: {expected_expiration:?}, Actual: {actual_expiration:?}"
    );

    assert!(
        actual_expiration > now,
        "Refresh token expiration should be in the future. Now: {now:?}, Expiration: {actual_expiration:?}"
    );

    // A duplicate request within the reuse window must receive the same
    // successor, allowing clients to recover from concurrent refreshes.
    let response2 = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {old_refresh_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(response2.status_code(), 200);
    let duplicate = response2.json::<api::models::AccessAndRefreshTokenResponse>();
    assert_eq!(duplicate.refresh_token, new_refresh_token);

    // Verify the new refresh token works
    let response3 = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {new_refresh_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;

    assert_eq!(
        response3.status_code(),
        200,
        "New refresh token should work after rotation"
    );

    let token_response3 = response3.json::<api::models::AccessAndRefreshTokenResponse>();
    assert!(
        !token_response3.access_token.is_empty(),
        "Should receive access token with new refresh token"
    );
    assert_eq!(
        token_response3.refresh_token, new_refresh_token,
        "The current refresh token must not rotate again inside the reuse window"
    );

    // Validate that the rotated refresh token also has extended expiration
    let now_after_rotation = jiff::Timestamp::now();
    let expected_expiration_after_rotation =
        now_after_rotation + jiff::SignedDuration::from_hours(7 * 24);
    let actual_expiration_after_rotation = token_response3.refresh_token_expiration;

    let tolerance = jiff::SignedDuration::from_mins(5);
    let min_expected_after = expected_expiration_after_rotation - tolerance;
    let max_expected_after = expected_expiration_after_rotation + tolerance;

    assert!(
        actual_expiration_after_rotation >= min_expected_after
            && actual_expiration_after_rotation <= max_expected_after,
        "Rotated refresh token expiration should be approximately 7 days from now. Expected: {expected_expiration_after_rotation:?}, Actual: {actual_expiration_after_rotation:?}"
    );

    database
        .pool()
        .get()
        .await
        .unwrap()
        .execute("DELETE FROM users WHERE id = $1", &[&user_id])
        .await
        .unwrap();

    println!("✅ Refresh token rotation reuses the predecessor within the grace window");
}

async fn refresh_status(server: &axum_test::TestServer, refresh_token: &str) -> u16 {
    server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {refresh_token}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await
        .status_code()
        .as_u16()
}

async fn organizations_status(server: &axum_test::TestServer, access_token: &str) -> u16 {
    server
        .get("/v1/organizations")
        .add_header("Authorization", format!("Bearer {access_token}"))
        .await
        .status_code()
        .as_u16()
}

/// The stored state of a session row, read without the repository's filters.
async fn raw_session_row(
    database: &database::Database,
    session_id: uuid::Uuid,
) -> Option<(String, jiff::Timestamp)> {
    let client = database.pool().get().await.unwrap();
    client
        .query_opt(
            "SELECT token_hash, expires_at FROM refresh_tokens WHERE id = $1",
            &[&session_id],
        )
        .await
        .unwrap()
        .map(|row| (row.get(0), row.get(1)))
}

/// Mark a session row as minted for the admin client, with every column such a row has.
/// `rotated_seconds_ago` sets when the row was last rotated.
async fn make_admin_client_row(
    database: &database::Database,
    session_id: uuid::Uuid,
    rotated_seconds_ago: i32,
) {
    let client = database.pool().get().await.unwrap();
    let updated = client
        .execute(
            "UPDATE refresh_tokens SET client = 'admin', credential_id = $2, \
             absolute_expires_at = NOW() + INTERVAL '1 hour', last_uv_at = NOW(), \
             expires_at = NOW() + INTERVAL '30 minutes', \
             rotated_at = NOW() - make_interval(secs => $3) WHERE id = $1",
            &[
                &session_id,
                &uuid::Uuid::new_v4(),
                &f64::from(rotated_seconds_ago),
            ],
        )
        .await
        .unwrap();
    assert_eq!(updated, 1);
}

#[tokio::test]
async fn test_admin_client_sessions_are_ignored() {
    let (server, database) =
        setup_test_server_with_config_and_database(|config| config.auth.mock = false).await;
    let user_id = uuid::Uuid::new_v4();
    let suffix = user_id.simple().to_string();
    let client = database.pool().get().await.unwrap();
    client
        .execute(
            "INSERT INTO users (id, email, username, auth_provider, provider_user_id, created_at, updated_at) \
             VALUES ($1, $2, $3, 'test', $4, NOW() - INTERVAL '30 days', NOW())",
            &[
                &user_id,
                &format!("admin-client-{suffix}@example.test"),
                &format!("admin-client-{suffix}"),
                &suffix,
            ],
        )
        .await
        .unwrap();
    drop(client);
    let sessions = SessionRepository::new(database.pool().clone());
    let (admin_session, first_refresh) = sessions
        .create(user_id, None, MOCK_USER_AGENT.to_string(), 24)
        .await
        .unwrap();

    // Rotate once, so both the current token and the previous one are tried below.
    let response = server
        .post("/v1/users/me/access-tokens")
        .add_header("Authorization", format!("Bearer {first_refresh}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .await;
    assert_eq!(response.status_code(), 200);
    let tokens = response.json::<api::models::AccessAndRefreshTokenResponse>();
    assert_eq!(
        organizations_status(&server, &tokens.access_token).await,
        200
    );

    make_admin_client_row(&database, admin_session.id, 0).await;
    let stored = raw_session_row(&database, admin_session.id).await;
    assert!(stored.is_some());

    // An access token bound to the row stops working.
    assert_eq!(
        organizations_status(&server, &tokens.access_token).await,
        401
    );
    // Neither the current token nor its predecessor refreshes it, and nothing is written.
    assert_eq!(refresh_status(&server, &tokens.refresh_token).await, 401);
    assert_eq!(refresh_status(&server, &first_refresh).await, 401);
    assert_eq!(raw_session_row(&database, admin_session.id).await, stored);
    // The same after an older rotation.
    make_admin_client_row(&database, admin_session.id, 120).await;
    let stored = raw_session_row(&database, admin_session.id).await;
    assert_eq!(refresh_status(&server, &tokens.refresh_token).await, 401);

    // The repository neither finds, lists, rotates, extends nor revokes it. Another session of
    // the same user is unaffected.
    let (user_session, user_refresh) = sessions
        .create(user_id, None, MOCK_USER_AGENT.to_string(), 24)
        .await
        .unwrap();
    assert!(sessions
        .get_by_id(admin_session.id)
        .await
        .unwrap()
        .is_none());
    let listed = sessions.list_by_user(user_id).await.unwrap();
    assert_eq!(
        listed.iter().map(|session| session.id).collect::<Vec<_>>(),
        [user_session.id]
    );
    assert!(sessions
        .rotate(
            admin_session.id,
            &tokens.refresh_token,
            "rt_unused_successor",
            24
        )
        .await
        .is_err());
    assert!(!sessions.extend(admin_session.id, 24).await.unwrap());
    assert!(!sessions.revoke(admin_session.id).await.unwrap());
    assert_eq!(raw_session_row(&database, admin_session.id).await, stored);
    assert_eq!(refresh_status(&server, &user_refresh).await, 200);

    database
        .pool()
        .get()
        .await
        .unwrap()
        .execute("DELETE FROM users WHERE id = $1", &[&user_id])
        .await
        .unwrap();
}
