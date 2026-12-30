use super::*;
use crate::middleware::admit_input::RouteFamily;
use cp_client::admit::{
    AdmissionGrant, Decision, Dispatch, Id, Identity, Meter, MeterPrice, RouteCandidate,
    RouteLimits, ServedProviderType, Status, Tier,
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
        AdmitClient::new_incarnation(None),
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
        input_tokens_est: Some(3),
        has_encrypted_request: false,
        stream: false,
        documents: Default::default(),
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
        context_limit: None,
        request_id: Some(Id(Uuid::nil())),
    }
}

/// The compatibility table: every contract code, the status, error type, exact message and
/// `Retry-After` the caller gets. Each row is the response cloud-api gave for the same case
/// before admission decided it; a row whose case did not exist (marked) uses an existing
/// generic body; `InsufficientBudget` has its own explanatory text. The contract's own text
/// never reaches the caller.
#[test]
fn each_code_gives_todays_exact_response() {
    let chat = input(RouteFamily::Chat);
    let model_refusal = "Model 'org/model' not found. It's not a valid model name or alias.";
    let unavailable = "Key verification is temporarily unavailable";
    let internal = "Internal server error";
    // (code, status, type, message, Retry-After from the denial's 2.5 s hint)
    let table: [(ErrorCode, u16, &str, &str, Option<u64>); 20] = [
        (
            ErrorCode::InvalidKey,
            401,
            "invalid_api_key",
            "Invalid or expired API key",
            None,
        ),
        (
            ErrorCode::KeyRevoked,
            401,
            "invalid_api_key",
            "Invalid or expired API key",
            None,
        ),
        (
            ErrorCode::Inactive,
            401,
            "invalid_api_key",
            "Invalid or expired API key",
            None,
        ),
        (
            ErrorCode::BudgetExhausted,
            402,
            "no_credits",
            "No credits available. Please purchase credits to use the API.",
            None,
        ),
        (
            ErrorCode::ApiKeyLimitExceeded,
            402,
            "api_key_limit_exceeded",
            "API key spend limit exceeded.",
            None,
        ),
        (
            ErrorCode::Debt,
            402,
            "no_credits",
            "No credits available. Please purchase credits to use the API.",
            None,
        ),
        (
            ErrorCode::LimitZero,
            402,
            "no_limit_configured",
            "No spending limit configured. Please contact support to set up credits.",
            None,
        ),
        (
            ErrorCode::InsufficientBudget,
            402,
            "insufficient_credits",
            "This request could cost more than your remaining credit balance allows. Wait for in-flight requests and pending usage to settle, or add credits.",
            None,
        ),
        (
            ErrorCode::ModelNotAllowed,
            400,
            "invalid_request_error",
            model_refusal,
            None,
        ),
        (
            ErrorCode::ModelNotFound,
            400,
            "invalid_request_error",
            model_refusal,
            None,
        ),
        (
            ErrorCode::ContextLengthExceeded,
            400,
            "invalid_request_error",
            "This request needs more context than this model allows for your organization \
             (limit: 202752 tokens).",
            None,
        ),
        (
            ErrorCode::RateLimited,
            429,
            "rate_limit_exceeded",
            "Rate limit exceeded",
            Some(3),
        ),
        (
            ErrorCode::ConcurrencyLimited,
            429,
            "rate_limit_exceeded",
            "Concurrent request limit exceeded for model org/model.",
            Some(3),
        ),
        // Marked: no such case before admission.
        (
            ErrorCode::InvalidRequest,
            400,
            "invalid_request_error",
            "Invalid request",
            None,
        ),
        (
            ErrorCode::RequestIdReused,
            500,
            "internal_server_error",
            internal,
            None,
        ),
        (
            ErrorCode::AttemptReused,
            500,
            "internal_server_error",
            internal,
            None,
        ),
        (
            ErrorCode::RequestIdConflict,
            500,
            "internal_server_error",
            internal,
            None,
        ),
        (
            ErrorCode::NoRoute,
            503,
            "service_unavailable",
            unavailable,
            Some(3),
        ),
        (
            ErrorCode::AdmissionRebuilding,
            503,
            "service_unavailable",
            unavailable,
            Some(3),
        ),
        (
            ErrorCode::AdmissionUnavailable,
            503,
            "service_unavailable",
            unavailable,
            Some(3),
        ),
    ];
    for code in ErrorCode::ALL {
        assert_eq!(
            table.iter().filter(|row| row.0 == code).count(),
            1,
            "one row per contract code: {code:?}"
        );
    }
    for (code, status, error_type, message, retry) in table {
        let mut sent = denial(code, Some(2_500));
        if code == ErrorCode::ContextLengthExceeded {
            sent.context_limit = Some(202_752);
        }
        let got = refusal(&sent, &chat, Uuid::nil());
        assert_eq!(got.status.as_u16(), status, "{code:?}");
        assert_eq!(got.body.error.r#type, error_type, "{code:?}");
        assert_eq!(got.body.error.message, message, "{code:?}");
        assert_ne!(got.body.error.message, code.message(), "{code:?}");
        assert_eq!(got.retry_after_secs, retry, "{code:?}");
    }
    // The context refusal carries today's code too.
    let mut sent = denial(ErrorCode::ContextLengthExceeded, None);
    sent.context_limit = Some(1_000);
    let got = refusal(&sent, &chat, Uuid::nil());
    assert_eq!(
        got.body.error.code.as_deref(),
        Some("context_length_exceeded")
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
        RouteFamily::Messages,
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
        identity: Identity {
            workspace_id: Id(Uuid::parse_str(WORKSPACE).unwrap()),
            created_by_user_id: Some(Id(Uuid::from_u128(4))),
        },
        dispatch: Dispatch {
            request_priority: -2,
            ..Dispatch::default()
        },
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

#[test]
fn machine_issued_keys_have_no_user_in_either_authorization_path() {
    let mut admitted = allowed(1);
    admitted.identity.created_by_user_id = None;
    let mut answer: serde_json::Value =
        serde_json::from_str(&full_answer(serde_json::json!({}))).unwrap();
    answer["created_by_user_id"] = serde_json::Value::Null;
    let grant: Grant = serde_json::from_value(answer).unwrap();

    let metered = authenticated_from_admit(&admitted);
    let unmetered = authenticated_from(grant).unwrap().unwrap();

    for key in [metered, unmetered] {
        assert!(key.api_key.created_by_user_id.is_none());
        assert!(key.workspace.created_by_user_id.is_none());
        assert!(key.organization.owner_id.is_none());
    }
}

#[test]
fn invalid_creator_id_is_rejected() {
    let mut grant: Grant = serde_json::from_str(&full_answer(serde_json::json!({}))).unwrap();
    grant.created_by_user_id = Some(String::new());

    assert!(authenticated_from(grant).is_none());
}

/// The key context of an admitted request comes from the answer alone: ids from its identity,
/// the priority from its dispatch fields, and a policy that leaves model access to admission.
#[test]
fn an_admitted_key_context_comes_from_the_answer_alone() {
    let one = authenticated_from_admit(&allowed(1));
    assert_eq!(one.organization.id.0.to_string(), ORG);
    assert_eq!(one.workspace.organization_id.0.to_string(), ORG);
    assert_eq!(one.api_key.id.0, KEY);
    assert_eq!(one.workspace.id.0.to_string(), WORKSPACE);
    assert_eq!(one.api_key.workspace_id.0.to_string(), WORKSPACE);
    assert_eq!(
        one.api_key.created_by_user_id.unwrap().0,
        Uuid::from_u128(4)
    );
    assert_eq!(one.organization.request_priority, -2);
    assert_eq!(one.organization.allowed_models(), None);
    assert!(!one.organization.fallback_enabled(), "no fallback flag");
    let policy = one.policy.expect("a policy");
    assert_eq!(policy.allowed_models, None);

    // The permission is the answer's flag, not the route's length.
    let mut with_flag = allowed(1);
    with_flag.dispatch.fallback_enabled = true;
    assert!(authenticated_from_admit(&with_flag)
        .organization
        .fallback_enabled());
    let mut two_without = allowed(2);
    two_without.dispatch.fallback_enabled = false;
    assert!(!authenticated_from_admit(&two_without)
        .organization
        .fallback_enabled());
}

/// With every repeat permit taken, a request whose admit attempts all faulted makes no repeat
/// call and counts it as capped; the caller's answer is the same 503.
#[tokio::test]
async fn a_repeat_over_the_in_flight_cap_makes_no_call_and_is_counted_capped() {
    let server = MockServer::start().await;
    serve(&server, ResponseTemplate::new(503)).await;
    let (admission, metrics) = setup(&server, Duration::from_secs(1));
    let admission = admission.with_repeat_cap(0);

    let rejected = admission
        .admit("sk-a", Uuid::from_u128(9), &input(RouteFamily::Chat))
        .await;
    assert!(rejected.is_err(), "no decision without an answer");
    tokio::time::timeout(Duration::from_secs(10), services::detached::join())
        .await
        .expect("the admit task ended");

    let calls = server.received_requests().await.unwrap().len();
    assert_eq!(
        calls,
        cp_client::ClientTunables::default().admit_attempts as usize,
        "the attempts of the caller's path only"
    );
    let lost: Vec<String> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_ADMIT_LOST_ANSWER)
        .flat_map(|m| m.tags)
        .collect();
    assert_eq!(lost, ["result:capped"]);
}

/// Answers every admit call with 503; the call of `slow` that comes after the attempts of the
/// caller's path (its repeat) is held for `hold`.
struct SlowRepeat {
    slow: Uuid,
    hold: Duration,
    calls: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}

impl wiremock::Respond for SlowRepeat {
    fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        let id = body["request_id"].as_str().unwrap().to_owned();
        let mut calls = self.calls.lock().unwrap();
        let count = calls.entry(id.clone()).or_default();
        *count += 1;
        let attempts = cp_client::ClientTunables::default().admit_attempts as usize;
        if id == self.slow.to_string() && *count > attempts {
            ResponseTemplate::new(503).set_delay(self.hold)
        } else {
            ResponseTemplate::new(503)
        }
    }
}

/// One repeat permit and two lost answers: the repeat of the first holds the permit while it
/// waits for its own deadline, so the second makes no call and is counted capped, and the first
/// is not (the permit is held across the repeat call, not released before it).
#[tokio::test]
async fn a_repeat_still_in_flight_holds_the_only_permit_against_the_next() {
    let server = MockServer::start().await;
    let slow = Uuid::from_u128(9);
    Mock::given(any())
        .respond_with(SlowRepeat {
            slow,
            hold: Duration::from_secs(2),
            calls: Default::default(),
        })
        .mount(&server)
        .await;
    let (admission, metrics) = setup(&server, Duration::from_secs(1));
    let admission = admission.with_repeat_cap(1);
    let attempts = cp_client::ClientTunables::default().admit_attempts as usize;

    assert!(admission
        .admit("sk-a", slow, &input(RouteFamily::Chat))
        .await
        .is_err());
    // The slow repeat is on its way once the server has seen its call.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while server.received_requests().await.unwrap().len() <= attempts {
        assert!(tokio::time::Instant::now() < deadline, "the repeat call");
        tokio::task::yield_now().await;
    }

    assert!(admission
        .admit("sk-a", Uuid::from_u128(10), &input(RouteFamily::Chat))
        .await
        .is_err());
    tokio::time::timeout(Duration::from_secs(10), services::detached::join())
        .await
        .expect("the admit tasks ended");

    let lost: Vec<String> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_ADMIT_LOST_ANSWER)
        .flat_map(|m| m.tags)
        .collect();
    assert_eq!(lost.iter().filter(|tag| *tag == "result:capped").count(), 1);
}
