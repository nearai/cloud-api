//! The app router with the cloud-platform adapters pointed at a mock
//! cloud-platform: `/v1/check_api_key` is cloud-platform's verdict, and an
//! unlisted model's grant is read from cloud-platform with the caller's key.

use crate::common::*;
use std::sync::Arc;
use std::time::Duration;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Well formed (`sk-` and 32 more characters) but unknown to the local database.
const CP_VALID: &str = "sk-c0ffee00c0ffee00c0ffee00c0ffee00";
const CP_UNKNOWN: &str = "sk-dead0000dead0000dead0000dead0000";
const VERDICT: &str = r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k"}"#;

fn cp_client(server: &MockServer) -> Arc<database::cp_client::CpClient> {
    Arc::new(
        database::cp_client::CpClient::new(
            &server.uri(),
            Some("sk-service".to_string()),
            &database::cp_client::CpClientConfig::default(),
            None,
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn check_api_key_is_cloud_platforms_verdict_and_grants_use_the_callers_key() {
    let cp = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header(
            "authorization",
            format!("Bearer {CP_VALID}").as_str(),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_string(VERDICT))
        .mount(&cp)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header(
            "authorization",
            format!("Bearer {CP_UNKNOWN}").as_str(),
        ))
        .respond_with(ResponseTemplate::new(401).set_body_string(r#"{"valid":false}"#))
        .mount(&cp)
        .await;

    let client = cp_client(&cp);
    let (server, _db) = setup_test_server_with_domain_services(|domain, db| {
        domain.cloud_platform_check_api_key = Some(Arc::new(
            database::cp_client::ApiKeyVerdicts::new(client.clone(), Duration::from_secs(60)),
        ));
        let local = Arc::new(database::repositories::ModelRepository::new(
            db.pool().clone(),
        ));
        domain.models_service = Arc::new(services::models::ModelsServiceImpl::new(
            domain.inference_provider_pool.clone(),
            Arc::new(database::cp_client::CatalogModels::new(
                local,
                client.clone(),
                Duration::from_secs(30),
                Duration::from_secs(300),
                None,
            )),
        ));
    })
    .await;
    // Request scopes copy the caller's key only when the client is configured.
    database::cp_client::client::mark_configured();

    // /v1/check_api_key: cloud-platform's verdict, body byte for byte.
    let response = server
        .post("/v1/check_api_key")
        .add_header("Authorization", format!("Bearer {CP_VALID}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.text(), VERDICT);
    let response = server
        .post("/v1/check_api_key")
        .add_header("Authorization", format!("Bearer {CP_UNKNOWN}"))
        .await;
    assert_eq!(response.status_code(), 401, "{}", response.text());

    // An unlisted model: its grant is asked for with the caller's own key.
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let api_key = get_api_key_for_org(&server, org.id).await;
    let model_name = format!("cp-e2e/unlisted-{}", uuid::Uuid::new_v4());
    Mock::given(method("GET"))
        .and(path("/v1/internal/catalog/model-lookup"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": uuid::Uuid::new_v4(),
            "model_name": model_name,
            "model_display_name": model_name,
            "model_description": "d",
            "input_cost_per_token": 1,
            "output_cost_per_token": 2,
            "cost_per_image": 0,
            "context_length": 4096,
            "verifiable": false,
            "owned_by": "x",
            "provider_type": "vllm",
            "attestation_supported": false,
            "is_listed": false,
            "created_at": "2026-01-01T00:00:00Z",
        })))
        .mount(&cp)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/internal/catalog/model-access"))
        .and(header(
            "authorization",
            format!("Bearer {api_key}").as_str(),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({"has_access": true})),
        )
        .expect(1..)
        .named("model access with the caller's key")
        .mount(&cp)
        .await;
    // The model has no backend here, so the request itself cannot succeed;
    // what is checked is the grant read above, verified when `cp` drops.
    let response = server
        .post("/v1/score")
        .add_header("Authorization", format!("Bearer {api_key}"))
        .json(&serde_json::json!({"model": model_name, "text_1": "a", "text_2": "b"}))
        .await;
    assert_ne!(response.status_code(), 401, "{}", response.text());
    cp.verify().await;
}

/// A key the local database has never seen, and the answers cloud-platform gives for it.
async fn platform_authenticated_server(
    cp: &MockServer,
) -> (axum_test::TestServer, Arc<database::Database>) {
    let client = cp_client(cp);
    let (server, database) = setup_test_server_with_domain_services(|domain, _db| {
        domain.admission = Some(Arc::new(api::middleware::authorize::Admission::new(
            Arc::new(database::cp_client::Authorizer::new(
                client.clone(),
                Duration::from_secs(1),
            )),
            Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
        )));
    })
    .await;
    (server, database)
}

/// A complete answer of the platform; `extra` is a JSON object of fields to override.
fn grant(extra: &str) -> String {
    let mut body = serde_json::json!({
        "valid": true,
        "organization_id": uuid::Uuid::new_v4(),
        "workspace_id": uuid::Uuid::new_v4(),
        "api_key_id": uuid::Uuid::new_v4(),
        "spend_limit": null, "concurrent_limit": null, "allowed_models": null,
        "fallback_enabled": true, "request_priority": 0,
        "created_by_user_id": uuid::Uuid::new_v4(),
        "api_key_active": true, "workspace_active": true, "organization_active": true,
        "long_context_disabled_models": [], "long_context_disabled_all": false,
        "blocked_model_names": []
    });
    if !extra.is_empty() {
        let overrides: serde_json::Value = serde_json::from_str(extra).unwrap();
        for (key, value) in overrides.as_object().unwrap() {
            body[key] = value.clone();
        }
    }
    body.to_string()
}

#[tokio::test]
async fn api_key_requests_are_authenticated_by_the_platform_alone() {
    // As the server runs: a check with no platform decision in scope fails, so a spawn
    // that lost it would show here.
    let missing = Arc::new(services::metrics::capturing::CapturingMetricsService::new());
    services::request_policy::require_policy(missing.clone());
    let cp = MockServer::start().await;
    let ok = "sk-0000000000000000000000000000aaaa";
    let restricted = "sk-0000000000000000000000000000bbbb";
    let refused = "sk-0000000000000000000000000000cccc";
    let unknown = "sk-0000000000000000000000000000dddd";
    let down = "sk-0000000000000000000000000000eeee";
    for (key, template) in [
        (ok, ResponseTemplate::new(200).set_body_string(grant(""))),
        (
            restricted,
            ResponseTemplate::new(200)
                .set_body_string(grant(r#"{"allowed_models":["not-the-model"]}"#)),
        ),
        (
            refused,
            ResponseTemplate::new(402).set_body_string(
                r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#,
            ),
        ),
        (unknown, ResponseTemplate::new(401)),
        (down, ResponseTemplate::new(500)),
    ] {
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .and(header("authorization", format!("Bearer {key}").as_str()))
            .respond_with(template)
            .mount(&cp)
            .await;
    }
    let (server, _database) = platform_authenticated_server(&cp).await;
    // Usage goes to the queue: the organization has no row to write one to.
    let queue = Arc::new(services::usage_sink::MemorySink::default());
    services::usage_sink::install_from_config(
        services::usage_sink::UsageSinkConfig {
            max_attempts: 1,
            queue_url: "queue-location".into(),
            credentials_url: "http://127.0.0.1:9912".into(),
            region: "us-east-1".into(),
        },
        queue.clone(),
        Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
    );
    let model = setup_qwen_model(&server).await;
    let chat = |key: &str| {
        server
            .post("/v1/chat/completions")
            .add_header("Authorization", format!("Bearer {key}"))
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": "Hello"}]
            }))
    };

    // The key and its organization exist only in the platform's answer.
    let response = chat(ok).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    // The message follows the response when a signature is still being fetched.
    for _ in 0..100 {
        if !queue.sent().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(queue.sent().len(), 1);
    // The organization's model filter comes from the answer too.
    assert_eq!(chat(restricted).await.status_code(), 400);
    // The refusal statuses and bodies are the ones the local checks gave.
    let response = chat(refused).await;
    assert_eq!(response.status_code(), 402);
    let body: serde_json::Value = response.json();
    assert_eq!(body["error"]["type"], "no_credits");
    let response = chat(unknown).await;
    assert_eq!(response.status_code(), 401);
    let body: serde_json::Value = response.json();
    assert_eq!(body["error"]["type"], "invalid_api_key");
    assert_eq!(body["error"]["message"], "Invalid or expired API key");
    let response = chat(down).await;
    assert_eq!(response.status_code(), 503);
    let body: serde_json::Value = response.json();
    assert_eq!(body["error"]["type"], "service_unavailable");
    // A key that is not even well formed never reaches the platform.
    assert_eq!(chat("not-a-key").await.status_code(), 401);
    // No request lost the platform's decision on the way.
    assert!(missing
        .get_metrics()
        .into_iter()
        .all(|m| m.name != services::request_policy::METRIC_POLICY_MISSING));
}

/// Routes that are not metered ask the platform for the key's identity only: an
/// organization out of credit still gets its answers, while a metered route refuses it.
#[tokio::test]
async fn routes_that_are_not_metered_ask_for_the_identity_scope_only() {
    let cp = MockServer::start().await;
    let broke = "sk-0000000000000000000000000000ffff";
    // Identity scope: the key's answer, never a credit refusal.
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(wiremock::matchers::query_param("scope", "identity"))
        .and(header("authorization", format!("Bearer {broke}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_string(grant("")))
        .mount(&cp)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {broke}").as_str()))
        .respond_with(ResponseTemplate::new(402).set_body_string(
            r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#,
        ))
        .mount(&cp)
        .await;
    let (server, _database) = platform_authenticated_server(&cp).await;
    let model = setup_qwen_model(&server).await;
    let auth = format!("Bearer {broke}");

    let response = server
        .get("/v1/models")
        .add_header("Authorization", &auth)
        .await;
    assert_eq!(response.status_code(), 200, "models: {}", response.text());
    let response = server
        .get("/v1/signature/chatcmpl-none")
        .add_header("Authorization", &auth)
        .await;
    assert_ne!(
        response.status_code(),
        402,
        "signature: {}",
        response.text()
    );
    assert_ne!(response.status_code(), 401);
    let response = server
        .get("/v1/attestation/report")
        .add_header("Authorization", &auth)
        .await;
    assert_ne!(response.status_code(), 402, "report: {}", response.text());
    assert_ne!(response.status_code(), 401);
    let response = server
        .get("/v1/responses/resp_none")
        .add_header("Authorization", &auth)
        .await;
    assert_eq!(response.status_code(), 410, "retired: {}", response.text());
    let response = server
        .post("/v1/moderations")
        .add_header("Authorization", &auth)
        .json(&serde_json::json!({"input": "x"}))
        .await;
    assert_eq!(
        response.status_code(),
        501,
        "placeholder: {}",
        response.text()
    );
    let response = server
        .post("/v1/billing/costs")
        .add_header("Authorization", &auth)
        .json(&serde_json::json!({"requestIds": [uuid::Uuid::new_v4()]}))
        .await;
    assert_ne!(response.status_code(), 402, "billing: {}", response.text());
    assert_ne!(response.status_code(), 401);
    let response = server
        .get("/v1/files")
        .add_header("Authorization", &auth)
        .await;
    assert_ne!(response.status_code(), 402, "files: {}", response.text());
    assert_ne!(response.status_code(), 401);

    // A metered route keeps the full check.
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", &auth)
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&serde_json::json!({"model": model, "messages": [{"role": "user", "content": "Hi"}]}))
        .await;
    assert_eq!(response.status_code(), 402);
}

/// Where the platform decides every request, a request that reaches the model filter, the
/// concurrency limit or the long-context check with no decision in scope fails and is
/// counted, and the database is not read instead.
#[tokio::test]
async fn a_request_with_no_platform_decision_fails_and_is_counted() {
    let metrics = Arc::new(services::metrics::capturing::CapturingMetricsService::new());
    services::request_policy::require_policy(metrics.clone());
    let (server, _pool, _mock, _database) = setup_test_server_with_pool().await;
    let model = setup_qwen_model(&server).await;
    let org = setup_org_with_credits(&server, 10_000_000_000i64).await;
    let key = get_api_key_for_org(&server, org.id).await;
    // The key is authenticated locally here, so no policy travels with the request.
    let response = server
        .post("/v1/chat/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", MOCK_USER_AGENT)
        .json(&serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .await;
    assert_eq!(response.status_code(), 500, "{}", response.text());
    let counted = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == services::request_policy::METRIC_POLICY_MISSING)
        .count();
    assert!(counted >= 1);
}

/// The platform's credit refusal on every metered inference route, as the server decides
/// it: 402 before the stream or any provider call, with the platform's body (re-typed for
/// the Anthropic envelope on `/v1/messages`).
#[tokio::test]
async fn a_platform_refusal_is_402_before_any_provider_call_on_every_metered_route() {
    let cp = MockServer::start().await;
    let refused = "sk-0000000000000000000000000000cccc";
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {refused}").as_str()))
        .respond_with(ResponseTemplate::new(402).set_body_string(
            r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#,
        ))
        .mount(&cp)
        .await;
    let client = cp_client(&cp);
    let (server, _database, mock) = setup_test_server_with_config_domain_services_and_mock(
        |config| config.external_providers.enable_anthropic_messages = true,
        |domain, _db| {
            domain.admission = Some(Arc::new(api::middleware::authorize::Admission::new(
                Arc::new(database::cp_client::Authorizer::new(
                    client.clone(),
                    Duration::from_secs(1),
                )),
                Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
            )));
        },
    )
    .await;
    let model = setup_qwen_model(&server).await;
    let auth = format!("Bearer {refused}");

    for stream in [false, true] {
        let chat = server
            .post("/v1/chat/completions")
            .add_header("Authorization", &auth)
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&serde_json::json!({"model": model, "stream": stream,
                "messages": [{"role": "user", "content": "Hello"}]}))
            .await;
        assert_eq!(chat.status_code(), 402, "chat {stream}: {}", chat.text());
        assert_eq!(
            chat.json::<serde_json::Value>()["error"]["type"],
            "no_credits"
        );

        let completions = server
            .post("/v1/completions")
            .add_header("Authorization", &auth)
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&serde_json::json!({"model": model, "prompt": "Hello", "stream": stream}))
            .await;
        assert_eq!(completions.status_code(), 402, "completions {stream}");
        assert_eq!(
            completions.json::<serde_json::Value>()["error"]["type"],
            "no_credits"
        );

        // The refusal comes before the stream starts: a plain 402, not a failed event.
        let responses = server
            .post("/v1/responses")
            .add_header("Authorization", &auth)
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(
                &serde_json::json!({"model": model, "input": "Hi", "stream": stream,
                "max_output_tokens": 10}),
            )
            .await;
        assert_eq!(responses.status_code(), 402, "responses {stream}");
        assert_eq!(
            responses.json::<serde_json::Value>()["error"]["type"],
            "no_credits"
        );

        let messages = server
            .post("/v1/messages")
            .add_header("x-api-key", refused)
            .add_header("anthropic-version", "2023-06-01")
            .json(
                &serde_json::json!({"model": model, "max_tokens": 16, "stream": stream,
                "messages": [{"role": "user", "content": "Hello"}]}),
            )
            .await;
        assert_eq!(messages.status_code(), 402, "messages {stream}");
        let body = messages.json::<serde_json::Value>();
        // The type the local usage check gave a refusal on the Anthropic routes.
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(
            body["error"]["message"],
            "No credits available. Please purchase credits to use the API."
        );
    }
    assert_eq!(mock.chat_completion_call_count(), 0);
}

/// The platform decides on the credential the auth middleware resolved: `x-api-key` when
/// the request has one, otherwise the Bearer token, whatever the other header carries.
#[tokio::test]
async fn the_platform_decides_on_the_credential_authentication_resolved() {
    let cp = MockServer::start().await;
    let funded = "sk-0000000000000000000000000000aaaa";
    let refused = "sk-0000000000000000000000000000cccc";
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {funded}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_string(grant("")))
        .mount(&cp)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {refused}").as_str()))
        .respond_with(ResponseTemplate::new(402).set_body_string(
            r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#,
        ))
        .mount(&cp)
        .await;
    let client = cp_client(&cp);
    let (server, _database, _mock) = setup_test_server_with_config_domain_services_and_mock(
        |config| config.external_providers.enable_anthropic_messages = true,
        |domain, _db| {
            domain.admission = Some(Arc::new(api::middleware::authorize::Admission::new(
                Arc::new(database::cp_client::Authorizer::new(
                    client.clone(),
                    Duration::from_secs(1),
                )),
                Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
            )));
        },
    )
    .await;
    let queue = Arc::new(services::usage_sink::MemorySink::default());
    services::usage_sink::install_from_config(
        services::usage_sink::UsageSinkConfig {
            max_attempts: 1,
            queue_url: "queue-location".into(),
            credentials_url: "http://127.0.0.1:9912".into(),
            region: "us-east-1".into(),
        },
        queue,
        Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
    );
    let model = setup_qwen_model(&server).await;
    let body = serde_json::json!({"model": model, "max_tokens": 16,
        "messages": [{"role": "user", "content": "Hello"}]});
    let send = |x_api_key: Option<&str>, bearer: Option<&str>| {
        let mut request = server
            .post("/v1/messages")
            .add_header("anthropic-version", "2023-06-01");
        if let Some(key) = x_api_key {
            request = request.add_header("x-api-key", key);
        }
        if let Some(key) = bearer {
            request = request.add_header("Authorization", format!("Bearer {key}"));
        }
        request.json(&body)
    };
    // One credential, in either header.
    assert_eq!(send(Some(funded), None).await.status_code(), 200);
    assert_eq!(send(None, Some(funded)).await.status_code(), 200);
    assert_eq!(send(Some(refused), None).await.status_code(), 402);
    assert_eq!(send(None, Some(refused)).await.status_code(), 402);
    // Both headers: the decision is on the `x-api-key` the request is authenticated with.
    assert_eq!(send(Some(refused), Some(funded)).await.status_code(), 402);
    assert_eq!(send(Some(funded), Some(refused)).await.status_code(), 200);
}

/// The external admission route asks the platform about the end user's key as inference
/// does, and places no reservation: a refusal has the platform's body, and a key that is not
/// the billed identity is refused.
#[tokio::test]
async fn the_internal_budget_route_applies_the_platform_credit_decision() {
    let cp = MockServer::start().await;
    let funded = "sk-0000000000000000000000000000aaaa";
    let refused = "sk-0000000000000000000000000000cccc";
    let (org, workspace, api_key) = (
        uuid::Uuid::new_v4(),
        uuid::Uuid::new_v4(),
        uuid::Uuid::new_v4(),
    );
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {funded}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_string(grant(&format!(
            r#"{{"organization_id":"{org}","workspace_id":"{workspace}","api_key_id":"{api_key}"}}"#
        ))))
        .mount(&cp)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/check_api_key"))
        .and(header("authorization", format!("Bearer {refused}").as_str()))
        .respond_with(ResponseTemplate::new(402).set_body_string(
            r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#,
        ))
        .mount(&cp)
        .await;
    let client = cp_client(&cp);
    let (server, _database, _mock) = setup_test_server_with_config_domain_services_and_mock(
        |config| config.internal_usage_token = Some("test-internal-secret".to_string()),
        |domain, _db| {
            domain.admission = Some(Arc::new(api::middleware::authorize::Admission::new(
                Arc::new(database::cp_client::Authorizer::new(
                    client.clone(),
                    Duration::from_secs(1),
                )),
                Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
            )));
        },
    )
    .await;
    let model = setup_qwen_model(&server).await;
    let features = services::usage::budget::UsageFeatures::from_json(
        services::usage::InferenceType::ChatCompletion,
        &serde_json::json!({"max_tokens": 1}),
    )
    .unwrap();
    let body = serde_json::json!({"id": uuid::Uuid::new_v4(), "model": model,
        "organization_id": org, "workspace_id": workspace, "api_key_id": api_key,
        "features": features});
    let admit = |key: Option<&str>| {
        let mut request = server
            .post("/v1/internal/budget")
            .add_header("Authorization", "Bearer test-internal-secret");
        if let Some(key) = key {
            request = request.add_header("x-api-key", key);
        }
        request.json(&body)
    };
    // No end-user key: nothing to decide on, so not allowed.
    assert_eq!(admit(None).await.status_code(), 401);
    // The platform's refusal, with its body.
    let response = admit(Some(refused)).await;
    assert_eq!(response.status_code(), 402);
    assert_eq!(
        response.json::<serde_json::Value>()["error"]["type"],
        "no_credits"
    );
    // Allowed: no reservation is placed.
    let response = admit(Some(funded)).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(response.json::<serde_json::Value>()["id"].is_null());
    // A key that is not the identity being billed is refused.
    let mut other = body.clone();
    other["organization_id"] = serde_json::json!(uuid::Uuid::new_v4());
    let response = server
        .post("/v1/internal/budget")
        .add_header("Authorization", "Bearer test-internal-secret")
        .add_header("x-api-key", funded)
        .json(&other)
        .await;
    assert_eq!(response.status_code(), 403);
}
