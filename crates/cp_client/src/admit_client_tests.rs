use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use serde_json::{json, Value};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use super::*;
use crate::admit::{
    AdmissionGrant, Decision, Dispatch, ErrorCode, Identity, Meter, MeterPrice, RouteCandidate,
    RouteLimits, ServedProviderType, Status, Tier,
};
use crate::client::{tests::client, BreakerState};

const REQUEST_ID: Uuid = Uuid::from_u128(0x0197_a3b2_5c4d_7e8f_9a0b_1c2d_3e4f_5a6b);
const INCARNATION: &str = "api-1:0197a3b2-0000-7000-8000-000000000001";
const CREDENTIAL: &str = "sk-ZDRCANARYcallercredential0123456789";

fn tunables(attempts: u32, attempt_ms: u64, total_ms: u64) -> ClientTunables {
    ClientTunables {
        admit_attempts: attempts,
        admit_attempt_timeout: Duration::from_millis(attempt_ms),
        admit_total_budget: Duration::from_millis(total_ms),
        ..ClientTunables::default()
    }
}

fn admit_client(server: &MockServer, t: ClientTunables) -> AdmitClient {
    AdmitClient::new(
        Arc::new(client(server)),
        Arc::new(move || t),
        INCARNATION.into(),
    )
}

fn call(model: &str) -> AdmitCall<'_> {
    AdmitCall {
        request_id: REQUEST_ID,
        key_credential: CREDENTIAL,
        product: Product::Chat,
        model,
        input_bytes: 321,
        max_tokens: Some(64),
        input_tokens_est: Some(80),
    }
}

fn allowed_body(request_id: Uuid) -> Value {
    let candidate = RouteCandidate {
        provider_id: "p".into(),
        provider_type: ServedProviderType::Vllm,
        upstream_model: "m".into(),
        endpoint_ref: "fleet".into(),
        limits: RouteLimits::default(),
        price_idx: 0,
        attested: false,
    };
    serde_json::to_value(AdmitAllowed {
        decision: Decision::Allow,
        status: Status::Ok,
        tier: Tier::Headroom,
        org_id: Id(Uuid::from_u128(1)),
        api_key_id: Id(Uuid::from_u128(2)),
        identity: Identity {
            workspace_id: Id(Uuid::from_u128(3)),
            created_by_user_id: Id(Uuid::from_u128(4)),
        },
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
        route: vec![candidate],
        catalog_version: 7,
        receipt: None,
        request_id: Id(request_id),
        route_unknown_provider: 0,
    })
    .unwrap()
}

fn denial(code: ErrorCode) -> ResponseTemplate {
    ResponseTemplate::new(code.http_status()).set_body_json(json!({
        "code": code, "message": "fixed", "retry_after_ms": 1500,
        "request_id": REQUEST_ID.to_string(),
    }))
}

/// Answers in order; the last repeats.
struct Sequence(Vec<ResponseTemplate>, AtomicUsize);

impl Respond for Sequence {
    fn respond(&self, _: &Request) -> ResponseTemplate {
        let n = self.1.fetch_add(1, Ordering::SeqCst);
        self.0[n.min(self.0.len() - 1)].clone()
    }
}

async fn serve(server: &MockServer, answers: Vec<ResponseTemplate>) {
    Mock::given(method("POST"))
        .and(path(ADMIT_PATH))
        .respond_with(Sequence(answers, AtomicUsize::new(0)))
        .mount(server)
        .await;
}

async fn admit_bodies(server: &MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| serde_json::from_slice(&r.body).unwrap())
        .collect()
}

#[tokio::test]
async fn an_allow_is_one_call_with_the_service_credential_and_only_the_contract_fields() {
    let server = MockServer::start().await;
    serve(
        &server,
        vec![ResponseTemplate::new(200).set_body_json(allowed_body(REQUEST_ID))],
    )
    .await;
    let outcome = admit_client(&server, tunables(3, 500, 1500))
        .admit(&call("org/model"))
        .await
        .unwrap();
    let AdmitOutcome::Allowed { allowed, .. } = outcome else {
        panic!("allowed");
    };
    assert_eq!(allowed.catalog_version, 7);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let auth = requests[0].headers.get("authorization").unwrap();
    assert_eq!(
        auth, "Bearer sk-service",
        "the call carries the service credential"
    );
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    let mut keys: Vec<&str> = body
        .as_object()
        .unwrap()
        .keys()
        .map(|k| k.as_str())
        .collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "attempt",
            "capabilities",
            "holder_hint",
            "incarnation",
            "input_bytes",
            "input_tokens_est",
            "key_credential",
            "max_tokens",
            "model",
            "product",
            "request_id"
        ]
    );
    assert_eq!(body["request_id"], REQUEST_ID.to_string());
    assert_eq!(body["attempt"], 0);
    assert_eq!(body["incarnation"], INCARNATION);
    assert_eq!(body["input_tokens_est"], 80);
    assert_eq!(body["key_credential"], CREDENTIAL);
    assert_eq!(body["product"], "chat");
    assert_eq!(body["model"], "org/model");
    assert_eq!(body["input_bytes"], 321);
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["holder_hint"], Value::Null);
}

#[tokio::test]
async fn every_denial_is_a_decision_made_by_one_call_and_never_opens_the_breaker() {
    for code in ErrorCode::ALL.into_iter().filter(|c| !c.is_fault()) {
        let server = MockServer::start().await;
        serve(&server, vec![denial(code)]).await;
        let admit = admit_client(&server, tunables(3, 500, 1500));
        // More denials than the breaker threshold: it stays closed.
        for _ in 0..6 {
            match admit.admit(&call("m")).await.unwrap() {
                AdmitOutcome::Denied { denial, status } => {
                    assert_eq!(denial.code, code);
                    assert_eq!(status.as_u16(), code.http_status());
                    assert_eq!(retry_after_secs(&denial), Some(2));
                }
                other => panic!("{code:?}: {other:?}"),
            }
        }
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            6,
            "{code:?}"
        );
        assert_eq!(
            admit.client.breaker_state(CallType::Admit),
            BreakerState::Closed,
            "{code:?}"
        );
    }
}

#[tokio::test]
async fn faults_are_retried_with_the_same_request_and_then_the_allow_is_used() {
    let faults = [
        ResponseTemplate::new(500).set_body_json(json!({"message": "internal"})),
        ResponseTemplate::new(502),
        denial(ErrorCode::AdmissionUnavailable),
        ResponseTemplate::new(200)
            .set_body_json(allowed_body(REQUEST_ID))
            .set_delay(Duration::from_secs(5)),
    ];
    for fault in faults {
        let server = MockServer::start().await;
        serve(
            &server,
            vec![
                fault,
                ResponseTemplate::new(200).set_body_json(allowed_body(REQUEST_ID)),
            ],
        )
        .await;
        let outcome = admit_client(&server, tunables(3, 100, 1000))
            .admit(&call("m"))
            .await
            .unwrap();
        assert!(matches!(outcome, AdmitOutcome::Allowed { .. }));
        let bodies = admit_bodies(&server).await;
        assert_eq!(bodies.len(), 2);
        assert_eq!(
            bodies[0], bodies[1],
            "same request_id and attempt on the retry"
        );
    }
}

#[tokio::test]
async fn when_every_attempt_faults_it_is_unavailable_after_the_configured_attempts() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(500)]).await;
    let err = admit_client(&server, tunables(3, 200, 2000))
        .admit(&call("m"))
        .await
        .unwrap_err();
    assert_eq!(
        err,
        AdmitError::Unavailable {
            last_fault: "status"
        }
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 3);

    // A refused connection is a fault too.
    let refused = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{address}")
    };
    let cp = Arc::new(
        CpClient::new(
            &refused,
            Some("sk-service".into()),
            &crate::client::tests::test_config(),
            None,
        )
        .unwrap(),
    );
    let t = tunables(2, 200, 2000);
    let admit = AdmitClient::new(cp, Arc::new(move || t), INCARNATION.into());
    assert_eq!(
        admit.admit(&call("m")).await.unwrap_err(),
        AdmitError::Unavailable {
            last_fault: "transport"
        }
    );
}

#[tokio::test]
async fn faults_open_the_breaker_and_an_open_breaker_makes_no_call() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(503)]).await;
    let admit = admit_client(&server, tunables(1, 200, 2000));
    // The test client opens after five consecutive failures.
    for _ in 0..5 {
        assert!(admit.admit(&call("m")).await.is_err());
    }
    assert_eq!(
        admit.client.breaker_state(CallType::Admit),
        BreakerState::Open
    );
    let before = server.received_requests().await.unwrap().len();
    assert_eq!(
        admit.admit(&call("m")).await.unwrap_err(),
        AdmitError::Unavailable {
            last_fault: "breaker_open"
        }
    );
    assert_eq!(server.received_requests().await.unwrap().len(), before);
}

/// A breaker that opens on an attempt's own fault leaves the next attempt refused: the call
/// still went out once, so the error keeps that fault and not `breaker_open`.
#[tokio::test]
async fn a_breaker_refusal_after_a_sent_attempt_keeps_the_sent_fault() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(503)]).await;
    let admit = admit_client(&server, tunables(1, 200, 2000));
    // The test client opens after five consecutive failures: four are already counted.
    for _ in 0..4 {
        assert!(admit.admit(&call("m")).await.is_err());
    }
    let before = server.received_requests().await.unwrap().len();
    let t = tunables(3, 200, 2000);
    let admit = AdmitClient::new(
        admit.client.clone(),
        Arc::new(move || t),
        INCARNATION.into(),
    );
    assert_eq!(
        admit.admit(&call("m")).await.unwrap_err(),
        AdmitError::Unavailable {
            last_fault: "status"
        }
    );
    assert_eq!(server.received_requests().await.unwrap().len(), before + 1);
}

/// The extra call for a lost answer is one attempt, whatever the attempt count, and sits
/// outside the breaker: it is not held back by an open one and its faults are not counted.
#[tokio::test]
async fn the_repeat_call_is_one_attempt_outside_the_breaker() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(503)]).await;
    let admit = admit_client(&server, tunables(3, 200, 2000));
    for _ in 0..4 {
        assert!(admit.admit_again(&call("m")).await.is_err());
    }
    assert_eq!(
        server.received_requests().await.unwrap().len(),
        4,
        "one each"
    );
    assert_eq!(
        admit.client.breaker_state(CallType::Admit),
        BreakerState::Closed
    );
    // One real fault short of opening, then an open breaker still lets the repeat out.
    for _ in 0..5 {
        assert!(admit.admit(&call("m")).await.is_err());
    }
    assert_eq!(
        admit.client.breaker_state(CallType::Admit),
        BreakerState::Open
    );
    let before = server.received_requests().await.unwrap().len();
    assert!(admit.admit_again(&call("m")).await.is_err());
    assert_eq!(server.received_requests().await.unwrap().len(), before + 1);
}

/// The repeat has its own deadline: an answer slower than the per-attempt timeout and the
/// total budget is a fault for the call on the caller's path, but the repeat waits for it.
#[tokio::test]
async fn the_repeat_call_waits_for_its_own_deadline_not_the_attempt_budget() {
    let server = MockServer::start().await;
    serve(
        &server,
        vec![ResponseTemplate::new(200)
            .set_body_json(allowed_body(REQUEST_ID))
            .set_delay(Duration::from_millis(250))],
    )
    .await;
    let admit = admit_client(
        &server,
        ClientTunables {
            admit_repeat_timeout: Duration::from_secs(5),
            ..tunables(1, 50, 100)
        },
    );
    assert_eq!(
        admit.admit(&call("m")).await.unwrap_err(),
        AdmitError::Unavailable {
            last_fault: "timeout"
        }
    );
    let again = admit.admit_again(&call("m")).await.unwrap();
    assert!(matches!(again, AdmitOutcome::Allowed { .. }), "{again:?}");

    // A repeat slower than its own deadline is a fault.
    let slow = admit_client(
        &server,
        ClientTunables {
            admit_repeat_timeout: Duration::from_millis(100),
            ..tunables(1, 50, 100)
        },
    );
    assert_eq!(
        slow.admit_again(&call("m")).await.unwrap_err(),
        AdmitError::Unavailable {
            last_fault: "timeout"
        }
    );
}

/// The long-context permission is a top-level field of the 200 body, read next to the
/// allow; a body without it, or with `null`, is unrestricted, and a field of the wrong type is unusable.
#[tokio::test]
async fn the_long_context_permission_is_read_from_the_body_and_defaults_to_allowed() {
    let with = |field: Option<Value>| {
        let mut body = allowed_body(REQUEST_ID);
        if let Some(value) = field {
            body["long_context_allowed"] = value;
        }
        ResponseTemplate::new(200).set_body_json(body)
    };
    for (field, expected) in [
        (Some(json!(false)), false),
        (Some(json!(true)), true),
        (Some(Value::Null), true),
        (None, true),
    ] {
        let server = MockServer::start().await;
        serve(&server, vec![with(field.clone())]).await;
        let outcome = admit_client(&server, tunables(1, 500, 1500))
            .admit(&call("m"))
            .await
            .unwrap();
        let AdmitOutcome::Allowed {
            allowed,
            long_context_allowed,
            ..
        } = outcome
        else {
            panic!("allowed");
        };
        assert_eq!(long_context_allowed, expected, "{field:?}");
        assert_eq!(allowed.catalog_version, 7, "the allow decodes as before");
    }

    let server = MockServer::start().await;
    serve(&server, vec![with(Some(json!("no")))]).await;
    match admit_client(&server, tunables(1, 500, 1500))
        .admit(&call("m"))
        .await
    {
        Err(AdmitError::Unusable { kind, grant }) => {
            assert_eq!(kind, "decode");
            assert!(grant.is_some(), "its hold is released");
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn the_total_budget_bounds_the_attempts() {
    let server = MockServer::start().await;
    serve(
        &server,
        vec![ResponseTemplate::new(200)
            .set_body_json(allowed_body(REQUEST_ID))
            .set_delay(Duration::from_secs(5))],
    )
    .await;
    let started = std::time::Instant::now();
    let err = admit_client(&server, tunables(10, 100, 250))
        .admit(&call("m"))
        .await
        .unwrap_err();
    assert_eq!(
        err,
        AdmitError::Unavailable {
            last_fault: "timeout"
        }
    );
    assert!(
        started.elapsed() < Duration::from_millis(2000),
        "{:?}",
        started.elapsed()
    );
    let calls = server.received_requests().await.unwrap().len();
    assert!(
        (2..=3).contains(&calls),
        "{calls} attempts within 250 ms of 100 ms each"
    );
}

#[tokio::test]
async fn the_tunables_are_read_on_every_call() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(500)]).await;
    let attempts = Arc::new(AtomicU32::new(1));
    let source = attempts.clone();
    let admit = AdmitClient::new(
        Arc::new(client(&server)),
        Arc::new(move || tunables(source.load(Ordering::SeqCst), 200, 3000)),
        INCARNATION.into(),
    );
    assert!(admit.admit(&call("m")).await.is_err());
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    attempts.store(3, Ordering::SeqCst);
    assert!(admit.admit(&call("m")).await.is_err());
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
}

#[tokio::test]
async fn a_request_past_the_contract_limit_is_refused_without_a_call() {
    let server = MockServer::start().await;
    serve(&server, vec![ResponseTemplate::new(500)]).await;
    // The events contract's limits: a model past its longest name.
    let model = "m".repeat(cloud_platform_events::admit::MAX_MODEL_LEN + 1);
    assert_eq!(
        admit_client(&server, tunables(3, 200, 1000))
            .admit(&call(&model))
            .await
            .unwrap_err(),
        AdmitError::InvalidRequest
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn an_unusable_answer_is_not_retried() {
    let mut mixed = allowed_body(REQUEST_ID);
    let mut second = mixed["route"][0].clone();
    mixed["route"][0]["attested"] = json!(true);
    second["attested"] = json!(false);
    mixed["route"].as_array_mut().unwrap().push(second);
    let cases = [
        (
            ResponseTemplate::new(200).set_body_string("not json"),
            "decode",
        ),
        (
            ResponseTemplate::new(200).set_body_json(allowed_body(Uuid::from_u128(9))),
            "request_id_mismatch",
        ),
        (
            ResponseTemplate::new(200).set_body_json(mixed),
            "inconsistent_route",
        ),
        (
            ResponseTemplate::new(403).set_body_json(json!({"code": "a_future_code"})),
            "decode",
        ),
    ];
    for (answer, kind) in cases {
        let server = MockServer::start().await;
        serve(&server, vec![answer]).await;
        let error = admit_client(&server, tunables(3, 200, 1000))
            .admit(&call("m"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, AdmitError::Unusable { kind: got, .. } if *got == kind),
            "{kind}: {error:?}"
        );
        // A 200 for this request that decoded keeps its grant, so its hold can be freed.
        if let AdmitError::Unusable { grant, .. } = &error {
            assert_eq!(grant.is_some(), kind == "inconsistent_route", "{kind}");
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 1, "{kind}");
    }
}

#[test]
fn the_incarnation_is_the_instance_id_and_a_boot_uuid() {
    let ours = AdmitClient::new_incarnation(Some("vmm-instance-123"));
    assert!(ours.starts_with("vmm-instance-123:"), "{ours}");
    assert!(is_incarnation(&ours));
    // An instance id outside the contract's shape is not sent.
    for odd in [None, Some(""), Some("has space"), Some("-leading")] {
        let incarnation = AdmitClient::new_incarnation(odd);
        assert!(incarnation.starts_with("cloud-api:"), "{odd:?}");
        assert!(is_incarnation(&incarnation));
    }
    assert_ne!(
        AdmitClient::new_incarnation(None),
        AdmitClient::new_incarnation(None),
        "one boot uuid per process start"
    );
}
