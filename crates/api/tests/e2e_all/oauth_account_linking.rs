use crate::common::*;
use services::auth::{AuthServiceTrait, OAuthManager, OAuthUserInfo, User};
use std::sync::Arc;
use wiremock::{
    matchers::{method, path},
    Mock, MockServer, ResponseTemplate,
};

const UA: &str = "Mozilla/5.0 LocalLinkTest/1.0";

/// A numeric GitHub user id, unique per call.
fn github_id() -> String {
    (uuid::Uuid::new_v4().as_u128() as u64 & ((1 << 52) - 1)).to_string()
}

fn info(provider: &str, email: &str) -> OAuthUserInfo {
    let id = if provider == "github" {
        github_id()
    } else {
        uuid::Uuid::new_v4().to_string()
    };
    OAuthUserInfo {
        provider: provider.into(),
        provider_user_id: id,
        email: email.into(),
        email_verified: true,
        email_authoritative: true,
        username: "link-test".into(),
        display_name: Some("Original profile".into()),
        avatar_url: None,
    }
}

async fn account(auth: &Arc<dyn AuthServiceTrait>, provider: &str) -> (User, OAuthUserInfo) {
    let info = info(
        provider,
        &format!("link-{}@example.test", uuid::Uuid::new_v4()),
    );
    let user = auth.get_or_create_oauth_user(info.clone()).await.unwrap();
    (user, info)
}

type Fixture = (
    axum_test::TestServer,
    Arc<database::Database>,
    Arc<dyn AuthServiceTrait>,
    Arc<database::OAuthStateRepository>,
    MockServer,
);

async fn fixture() -> Fixture {
    fixture_with(Vec::new()).await
}

/// The auth routes against a provider mock, with `AUTH_LOGIN_EMAIL_DOMAINS` set to `domains`.
async fn fixture_with(login_email_domains: Vec<String>) -> Fixture {
    let (_, db) = setup_test_server_with_database().await;
    let provider = MockServer::start().await;
    let mut config = test_config();
    config.auth.mock = false;
    config.auth.login_email_domains = login_email_domains;
    let oauth_config = config::OAuthProviderConfig {
        client_id: "local-test".into(),
        client_secret: "local-secret".into(),
        redirect_uri: "https://cloud-api.near.ai/v1/auth/callback".into(),
    };
    config.auth.github = Some(config::GitHubOAuthConfig {
        client_id: oauth_config.client_id.clone(),
        client_secret: oauth_config.client_secret.clone(),
        redirect_url: oauth_config.redirect_uri.clone(),
    });
    config.auth.google = Some(config::GoogleOAuthConfig {
        client_id: oauth_config.client_id.clone(),
        client_secret: oauth_config.client_secret.clone(),
        redirect_url: oauth_config.redirect_uri.clone(),
    });
    let mut components = api::init_auth_services(db.clone(), &config);
    components.oauth_manager = Arc::new(
        OAuthManager::new(Some(oauth_config.clone()), Some(oauth_config))
            .unwrap()
            .with_test_provider_endpoints("github", &provider.uri())
            .with_test_provider_endpoints("google", &provider.uri()),
    );
    components.auth_state_middleware.oauth_manager = components.oauth_manager.clone();
    let auth = components.auth_service.clone();
    let store = components.state_store.clone();
    let router = axum::Router::new().nest(
        "/v1/auth",
        api::build_auth_routes(Arc::new(components.clone()), Arc::new(config)),
    );
    (
        axum_test::TestServer::new(router),
        db,
        auth,
        store,
        provider,
    )
}

async fn mock_identity(server: &MockServer, identity: &OAuthUserInfo) {
    Mock::given(method("POST")).and(path("/token")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"access_token":"local-provider-token","token_type":"Bearer","expires_in":3600}))).mount(server).await;
    let user = if identity.provider == "github" {
        serde_json::json!({"id":identity.provider_user_id.parse::<i64>().unwrap(),"login":"linked-user","email":identity.email,"name":"Secondary profile"})
    } else {
        serde_json::json!({"id":identity.provider_user_id,"email":identity.email,"verified_email":identity.email_verified,"hd":identity.email_authoritative.then_some("example.test"),"name":"Secondary profile"})
    };
    Mock::given(method("GET"))
        .and(path("/user"))
        .respond_with(ResponseTemplate::new(200).set_body_json(user))
        .mount(server)
        .await;
    Mock::given(method("GET")).and(path("/emails")).respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([{"email":identity.email,"primary":true,"verified":identity.email_verified}]))).mount(server).await;
}

async fn counts(db: &database::Database, user: &User) -> Vec<i64> {
    let client = db.pool().get().await.unwrap();
    let row=client.query_one("SELECT (SELECT count(*) FROM users WHERE id=$1), (SELECT count(*) FROM organization_members WHERE user_id=$1), (SELECT count(*) FROM workspaces WHERE created_by_user_id=$1)",&[&user.id.0]).await.unwrap();
    (0..3).map(|index| row.get(index)).collect()
}

async fn identity_count(db: &database::Database, user: &User) -> i64 {
    db.pool()
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT count(*) FROM user_oauth_identities WHERE user_id=$1",
            &[&user.id.0],
        )
        .await
        .unwrap()
        .get(0)
}

#[tokio::test]
async fn oauth_non_authoritative_google_email_returns_conflict_without_identity_or_session() {
    for (original, incoming) in [("github", "google"), ("google", "github")] {
        let (server, db, auth, store, provider) = fixture().await;
        let (user, mut original_info) = account(&auth, original).await;
        if original == "google" {
            original_info.email_authoritative = false;
            auth.get_or_create_oauth_user(original_info.clone())
                .await
                .unwrap();
        }
        let mut incoming_info = info(incoming, &original_info.email);
        if incoming == "google" {
            incoming_info.email_authoritative = false;
        }
        mock_identity(&provider, &incoming_info).await;
        let before = counts(&db, &user).await;
        let sessions_before: i64 = db
            .pool()
            .get()
            .await
            .unwrap()
            .query_one(
                "SELECT count(*) FROM refresh_tokens WHERE user_id=$1",
                &[&user.id.0],
            )
            .await
            .unwrap()
            .get(0);
        let state = uuid::Uuid::new_v4().to_string();
        store
            .create(
                state.clone(),
                incoming.into(),
                Some("local-verifier".into()),
                None,
            )
            .await
            .unwrap();
        let response = server
            .get(&format!("/v1/auth/callback?state={state}&code=local-code"))
            .add_header("User-Agent", UA)
            .await;
        assert_eq!(response.status_code(), 409);
        let body = response.json::<serde_json::Value>();
        assert_eq!(body["error"], "oauth_provider_conflict");
        assert_eq!(body["existing_provider"], original);
        assert!(body.get("access_token").is_none());
        assert!(body.get("refresh_token").is_none());
        assert_eq!(identity_count(&db, &user).await, 1);
        assert!(database::UserRepository::new(db.pool().clone())
            .get_by_provider(incoming, &incoming_info.provider_user_id)
            .await
            .unwrap()
            .is_none());
        let sessions_after: i64 = db
            .pool()
            .get()
            .await
            .unwrap()
            .query_one(
                "SELECT count(*) FROM refresh_tokens WHERE user_id=$1",
                &[&user.id.0],
            )
            .await
            .unwrap()
            .get(0);
        assert_eq!(sessions_after, sessions_before);
        assert_eq!(counts(&db, &user).await, before);
    }
}

#[tokio::test]
async fn oauth_verified_email_callback_auto_links_and_signs_into_original_account() {
    for verified in [false, true] {
        for (original, incoming) in [("github", "google"), ("google", "github")] {
            let (server, db, auth, store, provider) = fixture().await;
            let (user, original_info) = account(&auth, original).await;
            let mut incoming_info = info(incoming, &original_info.email);
            incoming_info.email_verified = verified;
            mock_identity(&provider, &incoming_info).await;
            let before = counts(&db, &user).await;
            let state = uuid::Uuid::new_v4().to_string();
            store
                .create(
                    state.clone(),
                    incoming.into(),
                    Some("local-verifier".into()),
                    None,
                )
                .await
                .unwrap();
            let response = server
                .get(&format!("/v1/auth/callback?state={state}&code=local-code"))
                .add_header("User-Agent", UA)
                .await;
            let body = response.json::<serde_json::Value>();
            if verified {
                assert_eq!(response.status_code(), 200);
                let token = body["access_token"].as_str().unwrap();
                let signed_in = auth
                    .validate_session_access(token.into(), test_config().auth.encoding_key)
                    .await
                    .unwrap();
                assert_eq!(signed_in.user.id, user.id);
            } else if incoming == "github" {
                // An unverified GitHub address is refused before any account lookup.
                assert_eq!(response.status_code(), 401);
                assert_eq!(body["error"], "access_denied");
                assert!(body.get("access_token").is_none());
            } else {
                assert_eq!(response.status_code(), 409);
                assert_eq!(body["error"], "oauth_provider_conflict");
                assert!(body.get("access_token").is_none());
            }
            assert_eq!(counts(&db, &user).await, before);
            assert_eq!(
                identity_count(&db, &user).await,
                if verified { 2 } else { 1 }
            );
            let stored = database::UserRepository::new(db.pool().clone())
                .get_by_id(user.id.0)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(stored.auth_provider, original);
            assert_eq!(stored.email, user.email);
            assert_eq!(stored.display_name, user.display_name);
        }
    }
}

#[tokio::test]
async fn oauth_google_gmail_callback_auto_links_without_hosted_domain() {
    let (server, db, auth, store, provider) = fixture().await;
    let email = format!("link-{}@gmail.com", uuid::Uuid::new_v4());
    let original = info("github", &email);
    let user = auth.get_or_create_oauth_user(original).await.unwrap();
    let mut incoming = info("google", &email);
    incoming.email_authoritative = false; // The mock omits hd; Gmail itself supplies authority.
    mock_identity(&provider, &incoming).await;
    let state = uuid::Uuid::new_v4().to_string();
    store
        .create(
            state.clone(),
            "google".into(),
            Some("local-verifier".into()),
            None,
        )
        .await
        .unwrap();
    let response = server
        .get(&format!("/v1/auth/callback?state={state}&code=local-code"))
        .add_header("User-Agent", UA)
        .await;
    assert_eq!(response.status_code(), 200);
    let token = response.json::<serde_json::Value>()["access_token"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        auth.validate_session_access(token, test_config().auth.encoding_key)
            .await
            .unwrap()
            .user
            .id,
        user.id
    );
    let row = db.pool().get().await.unwrap().query_one(
        "SELECT email_verified,email_authoritative FROM user_oauth_identities WHERE provider='google' AND provider_user_id=$1",
        &[&incoming.provider_user_id],
    ).await.unwrap();
    assert!(row.get::<_, bool>("email_verified"));
    assert!(row.get::<_, bool>("email_authoritative"));
}

/// One callback for `identity`, whose provider answers it, with an optional frontend callback.
async fn callback_as(
    login_email_domains: &[String],
    identity: &OAuthUserInfo,
    frontend_callback: Option<&str>,
) -> (axum_test::TestResponse, Arc<database::Database>) {
    let (server, db, _, store, provider) = fixture_with(login_email_domains.to_vec()).await;
    mock_identity(&provider, identity).await;
    let state = uuid::Uuid::new_v4().to_string();
    store
        .create(
            state.clone(),
            identity.provider.clone(),
            Some("local-verifier".into()),
            frontend_callback.map(str::to_string),
        )
        .await
        .unwrap();
    let response = server
        .get(&format!("/v1/auth/callback?state={state}&code=local-code"))
        .add_header("User-Agent", UA)
        .await;
    (response, db)
}

async fn has_identity(db: &database::Database, identity: &OAuthUserInfo) -> bool {
    database::UserRepository::new(db.pool().clone())
        .get_by_provider(&identity.provider, &identity.provider_user_id)
        .await
        .unwrap()
        .is_some()
}

#[tokio::test]
async fn login_email_domains_admit_only_authoritative_listed_addresses() {
    let listed = format!("d{}.example.test", uuid::Uuid::new_v4().simple());
    let domains = vec![listed.clone()];
    let refused_body = serde_json::json!({
        "error": "access_denied",
        "error_description": "Sign-in is not available for this account."
    });

    let member = info(
        "google",
        &format!("member-{}@{listed}", uuid::Uuid::new_v4()),
    );
    let (response, db) = callback_as(&domains, &member, None).await;
    assert_eq!(response.status_code(), 200, "google, listed");
    assert!(has_identity(&db, &member).await, "google, listed");

    let mut refused = vec![
        // GitHub never re-checks a verified address, so it is refused even for a listed one.
        (
            "github, verified listed address",
            info("github", &format!("gh-{}@{listed}", uuid::Uuid::new_v4())),
        ),
        (
            "google, other domain",
            info("google", &format!("x-{}@example.org", uuid::Uuid::new_v4())),
        ),
        (
            "github, subdomain",
            info(
                "github",
                &format!("x-{}@mail.{listed}", uuid::Uuid::new_v4()),
            ),
        ),
    ];
    let mut consumer = info(
        "google",
        &format!("consumer-{}@{listed}", uuid::Uuid::new_v4()),
    );
    consumer.email_authoritative = false; // No hosted domain: Google is not authoritative.
    refused.push(("google, no hosted domain", consumer));
    for (case, identity) in refused {
        let (response, db) = callback_as(&domains, &identity, None).await;
        assert_eq!(response.status_code(), 403, "{case}");
        assert_eq!(response.json::<serde_json::Value>(), refused_body, "{case}");
        assert!(!has_identity(&db, &identity).await, "{case}: user row");
    }

    // An unverified GitHub address is refused at the provider step, before the domain list.
    let mut unverified = info(
        "github",
        &format!("unverified-{}@{listed}", uuid::Uuid::new_v4()),
    );
    unverified.email_verified = false;
    let (response, db) = callback_as(&domains, &unverified, None).await;
    assert_eq!(response.status_code(), 401, "github, unverified");
    assert_eq!(
        response.json::<serde_json::Value>()["error"],
        "access_denied",
        "github, unverified"
    );
    assert!(
        !has_identity(&db, &unverified).await,
        "github, unverified: user row"
    );

    // With a frontend callback: 307 to it, the error in the fragment and no tokens.
    let identity = info("google", &format!("x-{}@example.org", uuid::Uuid::new_v4()));
    let callback = "https://cloud.near.ai/auth/callback";
    let (response, db) = callback_as(&domains, &identity, Some(callback)).await;
    assert_eq!(response.status_code(), 307);
    let location = url::Url::parse(response.header("location").to_str().unwrap()).unwrap();
    assert_eq!(location.as_str().split('#').next(), Some(callback));
    let fragment: std::collections::HashMap<String, String> =
        url::form_urlencoded::parse(location.fragment().unwrap_or("").as_bytes())
            .into_owned()
            .collect();
    assert_eq!(fragment.len(), 2, "{fragment:?}");
    assert_eq!(fragment["error"], "access_denied");
    assert!(
        !has_identity(&db, &identity).await,
        "frontend callback: user row"
    );

    // NEAR: refused before the proof is checked.
    let (server, db, _, _, _) = fixture_with(domains.clone()).await;
    let response = server
        .post("/v1/auth/near")
        .add_header("User-Agent", UA)
        .json(&create_near_auth_request_json("refused.near", 0))
        .await;
    assert_eq!(response.status_code(), 403);
    assert_eq!(response.json::<serde_json::Value>(), refused_body);
    assert!(
        database::UserRepository::new(db.pool().clone())
            .get_by_provider("near", "refused.near")
            .await
            .unwrap()
            .is_none(),
        "near: user row"
    );
}

/// One GitHub callback whose provider answers `/user` with `public_email` and `/user/emails`
/// with `emails_status` and `emails`. Earlier answers are cleared first.
async fn github_callback(
    fixture: &Fixture,
    id: &str,
    public_email: Option<&str>,
    emails_status: u16,
    emails: serde_json::Value,
) -> axum_test::TestResponse {
    let (server, _, _, store, provider) = fixture;
    provider.reset().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "access_token": "local-provider-token", "token_type": "Bearer", "expires_in": 3600,
        })))
        .mount(provider)
        .await;
    Mock::given(method("GET"))
        .and(path("/user"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": id.parse::<i64>().unwrap(), "login": "gh-user", "email": public_email,
            "name": "GitHub profile",
        })))
        .mount(provider)
        .await;
    Mock::given(method("GET"))
        .and(path("/emails"))
        .respond_with(ResponseTemplate::new(emails_status).set_body_json(emails))
        .mount(provider)
        .await;
    let state = uuid::Uuid::new_v4().to_string();
    store
        .create(state.clone(), "github".into(), None, None)
        .await
        .unwrap();
    server
        .get(&format!("/v1/auth/callback?state={state}&code=local-code"))
        .add_header("User-Agent", UA)
        .await
}

async fn github_user(db: &database::Database, id: &str) -> Option<database::User> {
    database::UserRepository::new(db.pool().clone())
        .get_by_provider("github", id)
        .await
        .unwrap()
}

async fn refresh_token_count(db: &database::Database, user_id: uuid::Uuid) -> i64 {
    db.pool()
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT count(*) FROM refresh_tokens WHERE user_id=$1",
            &[&user_id],
        )
        .await
        .unwrap()
        .get(0)
}

#[tokio::test]
async fn github_callback_signs_in_only_with_a_verified_email() {
    let fixture = fixture().await;
    let db = fixture.1.clone();
    let address = || format!("gh-{}@example.test", uuid::Uuid::new_v4());

    // Refused before any account is created: no user row and no tokens.
    let unverified = address();
    let absent = address();
    let unreadable = address();
    let refused = [
        (
            "public email unverified",
            Some(unverified.clone()),
            200,
            serde_json::json!([{"email": unverified, "primary": true, "verified": false}]),
        ),
        (
            "public email missing from the list",
            Some(absent),
            200,
            serde_json::json!([{"email": address(), "primary": true, "verified": true}]),
        ),
        (
            "email list not readable",
            Some(unreadable),
            403,
            serde_json::json!({"message": "Resource not accessible"}),
        ),
        (
            "no public email and nothing verified",
            None,
            200,
            serde_json::json!([{"email": address(), "primary": true, "verified": false}]),
        ),
    ];
    for (case, public_email, emails_status, emails) in refused {
        let id = github_id();
        let response = github_callback(
            &fixture,
            &id,
            public_email.as_deref(),
            emails_status,
            emails,
        )
        .await;
        assert_eq!(response.status_code(), 401, "{case}");
        let body = response.json::<serde_json::Value>();
        assert_eq!(body["error"], "access_denied", "{case}");
        assert!(body.get("access_token").is_none(), "{case}");
        assert!(github_user(&db, &id).await.is_none(), "{case}: user row");
    }

    // Without a public email, a verified address is chosen over an unverified primary.
    let id = github_id();
    let verified = address();
    let response = github_callback(
        &fixture,
        &id,
        None,
        200,
        serde_json::json!([
            {"email": address(), "primary": true, "verified": false},
            {"email": verified, "primary": false, "verified": true},
        ]),
    )
    .await;
    assert_eq!(response.status_code(), 200);
    let user = github_user(&db, &id).await.unwrap();
    assert_eq!(user.email, verified);

    // A later login that reports an unverified address is refused and changes nothing.
    let tokens = refresh_token_count(&db, user.id).await;
    let changed = address();
    let response = github_callback(
        &fixture,
        &id,
        Some(&changed),
        200,
        serde_json::json!([
            {"email": changed, "primary": true, "verified": false},
            {"email": verified, "primary": false, "verified": true},
        ]),
    )
    .await;
    assert_eq!(response.status_code(), 401);
    assert_eq!(github_user(&db, &id).await.unwrap().email, verified);
    assert_eq!(refresh_token_count(&db, user.id).await, tokens);

    // A verified change still updates the account email.
    let response = github_callback(
        &fixture,
        &id,
        Some(&changed),
        200,
        serde_json::json!([{"email": changed, "primary": true, "verified": true}]),
    )
    .await;
    assert_eq!(response.status_code(), 200);
    assert_eq!(github_user(&db, &id).await.unwrap().email, changed);
}
