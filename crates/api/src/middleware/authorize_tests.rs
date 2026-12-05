use super::*;
use crate::middleware::admit_input::RouteFamily;
use cp_client::admit::{
    AdmissionGrant, Decision, Dispatch, Id, Meter, MeterPrice, RouteCandidate, RouteLimits,
    ServedProviderType, Status, Tier,
};
use services::metrics::capturing::CapturingMetricsService;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

#[test]
fn the_timeout_defaults_to_one_second_and_bad_values_name_the_setting() {
    let config = AuthorizeConfig::from_lookup(|_| None).unwrap();
    assert_eq!(config.timeout, Duration::from_millis(1000));
    let config = AuthorizeConfig::from_lookup(|name| {
        (name == "ADMISSION_AUTHORIZE_TIMEOUT_MS").then(|| "250".to_string())
    })
    .unwrap();
    assert_eq!(config.timeout, Duration::from_millis(250));
    for bad in ["0", "60001", "secret-looking"] {
        let error = AuthorizeConfig::from_lookup(|name| {
            (name == "ADMISSION_AUTHORIZE_TIMEOUT_MS").then(|| bad.to_string())
        })
        .unwrap_err();
        assert!(error.contains("ADMISSION_AUTHORIZE_TIMEOUT_MS"), "{error}");
        assert!(!error.contains("secret-looking"), "{error}");
    }
}

fn setup(server: &MockServer, timeout: Duration) -> (Admission, Arc<CapturingMetricsService>) {
    let metrics = Arc::new(CapturingMetricsService::new());
    let client = Arc::new(
        cp_client::CpClient::new(
            &server.uri(),
            Some("sk-service".to_string()),
            &cp_client::CpClientConfig::default(),
            None,
        )
        .unwrap(),
    );
    let admit = AdmitClient::new(
        client.clone(),
        Arc::new(cp_client::ClientTunables::default),
        "i".into(),
    );
    (
        Admission::new(
            Arc::new(Authorizer::new(client, timeout)),
            admit,
            metrics.clone(),
        ),
        metrics,
    )
}

const ORG: &str = "11111111-1111-4111-8111-111111111111";
const WORKSPACE: &str = "22222222-2222-4222-8222-222222222222";
const KEY: &str = "33333333-3333-4333-8333-333333333333";
fn full_answer(extra: serde_json::Value) -> String {
    let mut body = serde_json::json!({
        "valid": true,
        "organization_id": ORG, "workspace_id": WORKSPACE, "api_key_id": KEY,
        "spend_limit": null, "concurrent_limit": null, "allowed_models": null,
        "fallback_enabled": true, "request_priority": 0,
        "created_by_user_id": "44444444-4444-4444-8444-444444444444",
        "api_key_active": true, "workspace_active": true, "organization_active": true,
        "long_context_disabled_models": [], "long_context_disabled_all": false,
        "blocked_model_names": []
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body.to_string()
}

async fn serve(server: &MockServer, template: ResponseTemplate) {
    Mock::given(any())
        .respond_with(template)
        .mount(server)
        .await;
}

#[tokio::test]
async fn the_identity_answer_becomes_the_request_identity_and_settings() {
    let server = MockServer::start().await;
    serve(
        &server,
        ResponseTemplate::new(200).set_body_string(full_answer(serde_json::json!({
            "spend_limit": 900, "concurrent_limit": 4, "allowed_models": ["m1"],
            "fallback_enabled": false, "request_priority": 3,
            "long_context_disabled_models": ["x"]
        }))),
    )
    .await;
    let (admission, _) = setup(&server, Duration::from_secs(1));
    let granted = admission.identify("sk-a").await.unwrap();
    assert_eq!(granted.organization.id.0.to_string(), ORG);
    assert_eq!(granted.workspace.id.0.to_string(), WORKSPACE);
    assert_eq!(granted.api_key.id.0, KEY);
    assert_eq!(granted.api_key.spend_limit, Some(900));
    assert!(!granted.organization.fallback_enabled());
    assert_eq!(granted.organization.request_priority, 3);
    assert_eq!(
        granted.organization.allowed_models(),
        Some(["m1".to_string()].into_iter().collect())
    );
    let policy = granted.policy.expect("a policy");
    assert!(!policy.admitted);
    assert_eq!(policy.concurrent_limit, Some(4));
    assert!(!policy.long_context.allows("x"));
    assert!(policy.long_context.allows("y"));
}

#[tokio::test]
async fn an_inactive_key_workspace_or_organization_is_the_401_the_local_lookup_gave() {
    for (field, message) in [
        ("api_key_active", "Invalid or expired API key"),
        ("workspace_active", "Workspace not found for API key"),
        ("organization_active", "Workspace not found for API key"),
    ] {
        let server = MockServer::start().await;
        serve(
            &server,
            ResponseTemplate::new(200)
                .set_body_string(full_answer(serde_json::json!({ field: false }))),
        )
        .await;
        let (admission, _) = setup(&server, Duration::from_secs(1));
        let got = admission.identify("sk-a").await.unwrap_err();
        assert_eq!(got.status, StatusCode::UNAUTHORIZED, "{field}");
        assert_eq!(got.body.error.message, message);
        assert_eq!(got.body.error.r#type, "invalid_api_key");
    }
    let server = MockServer::start().await;
    serve(&server, ResponseTemplate::new(401)).await;
    let (admission, _) = setup(&server, Duration::from_secs(1));
    let got = admission.identify("sk-a").await.unwrap_err();
    assert_eq!(got.status, StatusCode::UNAUTHORIZED);
    assert_eq!(got.body.error.message, "Invalid or expired API key");
}

#[tokio::test]
async fn an_identity_answer_that_cannot_be_used_or_an_outage_gives_503() {
    for template in [
        ResponseTemplate::new(500),
        ResponseTemplate::new(200).set_body_string("not json"),
        ResponseTemplate::new(200)
            .set_body_string(full_answer(serde_json::json!({"organization_id": "o"}))),
        ResponseTemplate::new(402).set_body_string("{}"),
        ResponseTemplate::new(429),
        ResponseTemplate::new(200).set_delay(Duration::from_secs(5)),
    ] {
        let server = MockServer::start().await;
        serve(&server, template).await;
        let (admission, metrics) = setup(&server, Duration::from_millis(100));
        let got = admission.identify("sk-a").await.unwrap_err();
        assert_eq!(got.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(got.body.error.r#type, "service_unavailable");
        assert!(metrics
            .get_metrics()
            .iter()
            .any(|m| m.name == METRIC_AUTHORIZE_CP_ERRORS));
    }
}

fn input(family: RouteFamily) -> AdmitInput {
    AdmitInput {
        family,
        model: "org/model".into(),
        input_bytes: 10,
        max_tokens: None,
    }
}

fn denial(code: ErrorCode, retry_after_ms: Option<u64>) -> AdmitDenied {
    AdmitDenied {
        code,
        message: "fixed".into(),
        status: None,
        scope_idx: None,
        reason: None,
        retry_after_ms,
        request_id: Id(Uuid::nil()),
    }
}

/// Every contract code gives the status and body the local checks gave for the same case;
/// rate, concurrency and transient refusals carry the platform's retry hint.
#[test]
fn each_denial_maps_to_todays_refusal() {
    let chat = input(RouteFamily::Chat);
    let cases: [(ErrorCode, u16, &str, Option<u64>); 18] = [
        (ErrorCode::InvalidKey, 401, "invalid_api_key", None),
        (ErrorCode::KeyRevoked, 401, "invalid_api_key", None),
        (ErrorCode::Inactive, 401, "invalid_api_key", None),
        (ErrorCode::BudgetExhausted, 402, "no_credits", None),
        (ErrorCode::Debt, 402, "no_credits", None),
        (ErrorCode::LimitZero, 402, "no_limit_configured", None),
        (
            ErrorCode::InsufficientBudget,
            402,
            "insufficient_credits",
            None,
        ),
        (
            ErrorCode::ModelNotAllowed,
            400,
            "invalid_request_error",
            None,
        ),
        (ErrorCode::ModelNotFound, 400, "invalid_request_error", None),
        (ErrorCode::RateLimited, 429, "rate_limit_exceeded", Some(3)),
        (
            ErrorCode::ConcurrencyLimited,
            429,
            "rate_limit_exceeded",
            Some(3),
        ),
        (
            ErrorCode::InvalidRequest,
            400,
            "invalid_request_error",
            None,
        ),
        (
            ErrorCode::RequestIdReused,
            500,
            "internal_server_error",
            None,
        ),
        (ErrorCode::AttemptReused, 500, "internal_server_error", None),
        (
            ErrorCode::RequestIdConflict,
            500,
            "internal_server_error",
            None,
        ),
        (ErrorCode::NoRoute, 503, "service_unavailable", Some(3)),
        (
            ErrorCode::AdmissionRebuilding,
            503,
            "service_unavailable",
            Some(3),
        ),
        (
            ErrorCode::AdmissionUnavailable,
            503,
            "service_unavailable",
            Some(3),
        ),
    ];
    for (code, status, error_type, retry) in cases {
        let got = refusal(&denial(code, Some(2_500)), &chat, Uuid::nil());
        assert_eq!(got.status.as_u16(), status, "{code:?}");
        assert_eq!(got.body.error.r#type, error_type, "{code:?}");
        assert_eq!(got.retry_after_secs, retry, "{code:?}");
    }
    // Today's exact texts for the refusals tests assert.
    let text = |code| {
        refusal(&denial(code, None), &chat, Uuid::nil())
            .body
            .error
            .message
    };
    assert_eq!(text(ErrorCode::InvalidKey), "Invalid or expired API key");
    assert_eq!(
        text(ErrorCode::BudgetExhausted),
        "No credits available. Please purchase credits to use the API."
    );
    assert_eq!(
        text(ErrorCode::LimitZero),
        "No spending limit configured. Please contact support to set up credits."
    );
    assert_eq!(
        text(ErrorCode::AdmissionUnavailable),
        "Key verification is temporarily unavailable"
    );
}

#[test]
fn a_model_refusal_is_the_one_the_route_gives_today() {
    let chat = refusal(
        &denial(ErrorCode::ModelNotFound, None),
        &input(RouteFamily::Chat),
        Uuid::nil(),
    );
    assert_eq!(chat.status, StatusCode::BAD_REQUEST);
    assert_eq!(chat.body.error.param.as_deref(), Some("model"));
    assert_eq!(
        chat.body.error.message,
        "Model 'org/model' not found. It's not a valid model name or alias."
    );
    for family in [
        RouteFamily::Embeddings,
        RouteFamily::Rerank,
        RouteFamily::Score,
        RouteFamily::ImageGeneration,
        RouteFamily::AudioTranscription,
        RouteFamily::PrivacyClassify,
    ] {
        let got = refusal(
            &denial(ErrorCode::ModelNotAllowed, None),
            &input(family),
            Uuid::nil(),
        );
        assert_eq!(got.status, StatusCode::NOT_FOUND, "{family:?}");
        assert_eq!(got.body.error.r#type, "not_found_error", "{family:?}");
    }
}

fn allowed(candidates: usize) -> AdmitAllowed {
    let candidate = RouteCandidate {
        provider_id: "p".into(),
        provider_type: ServedProviderType::Vllm,
        upstream_model: "m".into(),
        endpoint_ref: "fleet".into(),
        limits: RouteLimits::default(),
        price_idx: 0,
        attested: false,
    };
    AdmitAllowed {
        decision: Decision::Allow,
        status: Status::Ok,
        tier: Tier::Headroom,
        org_id: Id(Uuid::parse_str(ORG).unwrap()),
        api_key_id: Id(Uuid::parse_str(KEY).unwrap()),
        dispatch: Dispatch::default(),
        admission: AdmissionGrant {
            est_micro: 1,
            est_tokens: 1,
            prices: vec![vec![MeterPrice {
                meter: Meter::InputTokens,
                price_per_m_nano: 1,
            }]],
            dp: "dp1".into(),
            scopes: vec![],
            holder: None,
        },
        route: vec![candidate; candidates],
        catalog_version: 1,
        receipt: None,
        request_id: Id(Uuid::nil()),
        route_unknown_provider: 0,
    }
}

/// The key context of an admitted request carries the answer's ids, leaves what the answer
/// does not carry empty, and records that admission decided model access and concurrency.
#[test]
fn an_admitted_key_context_comes_from_the_answer_alone() {
    let one = authenticated_from_admit(&allowed(1));
    assert_eq!(one.organization.id.0.to_string(), ORG);
    assert_eq!(one.workspace.organization_id.0.to_string(), ORG);
    assert_eq!(one.api_key.id.0, KEY);
    assert_eq!(one.workspace.id.0, Uuid::nil());
    assert_eq!(one.api_key.created_by_user_id.0, Uuid::nil());
    assert_eq!(one.organization.request_priority, 0);
    assert_eq!(one.organization.allowed_models(), None);
    assert!(!one.organization.fallback_enabled(), "one candidate");
    let policy = one.policy.expect("a policy");
    assert!(policy.admitted);
    assert_eq!(policy.allowed_models, None);
    assert!(
        !policy.long_context.allows("m"),
        "no policy in the answer: closed"
    );

    let two = authenticated_from_admit(&allowed(2));
    assert!(two.organization.fallback_enabled(), "a second candidate");
}
