//! The admit fixture of the mock cloud-platform: `POST /v1/admission/admit` answered from the
//! events crate's own wire types (re-exported by `cp_client::admit`), so the fixture cannot
//! drift from the contract the platform serves.
//!
//! A test mounts the answers it needs with [`MockCp::admit`] (one answer for every call) or
//! [`MockCp::admit_sequence`] (answers in order, the last one repeating: a fault on the first
//! replica, then an allow on the second). The mock decodes every request with the same types
//! and answers `400 invalid_request` for one the contract refuses; it echoes the request's
//! `request_id` in every answer, as the platform does, and records every request so a test pins
//! the number of admit calls with [`MockCp::admit_requests_since`].
//!
//! Every metered request of cloud-api makes one admit call; [`MockCp::admit_for`] answers the
//! calls of one key (the key travels in the body's `key_credential`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use cp_client::admit::{
    AdmissionGrant, AdmitAllowed, AdmitDenied, AdmitRequest, Decision, DenialReason, DenialStatus,
    Dispatch, ErrorCode, Id, Meter, MeterPrice, RouteCandidate, RouteLimits, ScopeKind, ScopeRef,
    ServedProviderType, Status, Tier, ADMIT_PATH,
};
use serde_json::json;
use uuid::Uuid;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, Request, Respond, ResponseTemplate};

use crate::cp::MockCp;

/// The size the contract allows an admit request body.
pub const ADMIT_MAX_BODY_BYTES: usize = 4096;
/// The size the contract allows `holder_hint`.
pub const ADMIT_MAX_HOLDER_HINT_BYTES: usize = 128;

/// One answer the mock gives to an admit call.
#[derive(Clone, Debug)]
pub enum AdmitAnswer {
    /// 200 with this body (its `request_id` is replaced by the request's).
    Allow(Box<AdmitAllowed>),
    /// The denial of this code, with the status the contract gives it.
    Deny(ErrorCode),
    /// A 5xx with a body that carries no contract `code`: a fault, not a denial.
    ServerError(u16),
    /// A 200 that arrives only after this delay (past the client's per-attempt timeout).
    Timeout(Duration),
}

/// Route candidate `n`: an `external` provider with its own fleet, price list `n`, not attested.
pub fn candidate(n: u32) -> RouteCandidate {
    RouteCandidate {
        provider_id: format!("fixture-provider-{n}"),
        provider_type: ServedProviderType::External,
        upstream_model: format!("fixture/upstream-{n}"),
        endpoint_ref: format!("fixture-fleet-{n}"),
        limits: RouteLimits {
            max_tokens: Some(8192),
            timeout_ms: Some(30_000),
        },
        price_idx: n,
        attested: false,
    }
}

/// `count` candidates, the first preferred.
pub fn route(count: u32) -> Vec<RouteCandidate> {
    (0..count).map(candidate).collect()
}

/// The allow of `route`: one price list per candidate, in route order. The request id is a
/// placeholder; the mock echoes the request's.
pub fn allowed(route: Vec<RouteCandidate>) -> AdmitAllowed {
    let org = Id(Uuid::from_u128(0x1111_2222_3333_4444_8555_6666_7777_8888));
    let prices = route
        .iter()
        .map(|c| {
            vec![
                MeterPrice {
                    meter: Meter::InputTokens,
                    price_per_m_nano: 100_000_000 + u64::from(c.price_idx),
                },
                MeterPrice {
                    meter: Meter::OutputTokens,
                    price_per_m_nano: 400_000_000 + u64::from(c.price_idx),
                },
            ]
        })
        .collect();
    AdmitAllowed {
        decision: Decision::Allow,
        status: Status::Ok,
        tier: Tier::Headroom,
        org_id: org,
        api_key_id: Id(Uuid::from_u128(0xaaaa_bbbb_cccc_4ddd_8eee_ffff_0000_1111)),
        dispatch: Dispatch::default(),
        admission: AdmissionGrant {
            est_micro: 2_000,
            est_tokens: 900,
            prices,
            dp: "dp1".into(),
            scopes: vec![ScopeRef {
                kind: ScopeKind::ORG,
                id: org,
                window_id: 0,
            }],
            holder: None,
        },
        route,
        catalog_version: 12,
        receipt: None,
        request_id: Id(Uuid::nil()),
        route_unknown_provider: 0,
    }
}

/// [`allowed`] for one tenant: its organization and key ids.
pub fn allowed_for(org_id: Uuid, api_key_id: Uuid, route: Vec<RouteCandidate>) -> AdmitAllowed {
    let mut body = allowed(route);
    body.org_id = Id(org_id);
    body.api_key_id = Id(api_key_id);
    for scope in &mut body.admission.scopes {
        scope.id = Id(org_id);
    }
    body
}

/// The allow the budget store being down yields: `degraded_allow`.
pub fn degraded(route: Vec<RouteCandidate>) -> AdmitAllowed {
    AdmitAllowed {
        decision: Decision::DegradedAllow,
        ..allowed(route)
    }
}

/// The repeat of a request the platform already admitted: `dup`, still a 200.
pub fn dup(route: Vec<RouteCandidate>) -> AdmitAllowed {
    AdmitAllowed {
        status: Status::Dup,
        ..allowed(route)
    }
}

/// The denial of `code`: a fixed text, the outcome class and the retry hint the contract gives
/// the code.
pub fn denied(code: ErrorCode, request_id: Id) -> AdmitDenied {
    let (status, reason) = match code {
        ErrorCode::BudgetExhausted | ErrorCode::Debt | ErrorCode::LimitZero => {
            (Some(DenialStatus::Stop), None)
        }
        ErrorCode::InsufficientBudget => (
            Some(DenialStatus::Insufficient),
            Some(DenialReason::Pending),
        ),
        ErrorCode::RequestIdReused | ErrorCode::AttemptReused => (Some(DenialStatus::Reused), None),
        ErrorCode::RequestIdConflict => (Some(DenialStatus::Conflict), None),
        ErrorCode::RateLimited => (Some(DenialStatus::Rate), None),
        ErrorCode::ConcurrencyLimited => (Some(DenialStatus::Concurrency), None),
        ErrorCode::AdmissionRebuilding => (Some(DenialStatus::Closed), None),
        _ => (None, None),
    };
    let retry_after_ms = matches!(
        code,
        ErrorCode::RateLimited
            | ErrorCode::ConcurrencyLimited
            | ErrorCode::AdmissionRebuilding
            | ErrorCode::NoRoute
    )
    .then_some(1000);
    let name = serde_json::to_value(code).unwrap();
    AdmitDenied {
        code,
        message: name.as_str().unwrap().replace('_', " "),
        status,
        scope_idx: None,
        reason,
        retry_after_ms,
        request_id,
    }
}

/// A URL nothing listens on: a connection to it is refused (the connect-error fault).
pub fn refused_uri() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{address}")
}

/// Why the contract refuses a request, or the decoded request.
fn check(request: &Request) -> Result<AdmitRequest, Id> {
    let nil = Id(Uuid::nil());
    if request.body.len() > ADMIT_MAX_BODY_BYTES {
        return Err(nil);
    }
    let decoded: AdmitRequest = serde_json::from_slice(&request.body).map_err(|_| nil)?;
    let hint_too_long = decoded
        .holder_hint
        .as_ref()
        .is_some_and(|hint| hint.len() > ADMIT_MAX_HOLDER_HINT_BYTES);
    if !decoded.is_valid() || hint_too_long {
        return Err(decoded.request_id);
    }
    Ok(decoded)
}

fn deny(code: ErrorCode, request_id: Id) -> ResponseTemplate {
    let body = denied(code, request_id);
    let mut template = ResponseTemplate::new(code.http_status()).set_body_json(&body);
    if let Some(ms) = body.retry_after_ms {
        template = template.insert_header("retry-after", ms.div_ceil(1000).to_string());
    }
    template
}

/// Answers each admit call from `answers` in order; the last answer repeats.
struct AdmitResponder {
    answers: Vec<AdmitAnswer>,
    next: AtomicUsize,
}

impl Respond for AdmitResponder {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let admitted = match check(request) {
            Ok(admitted) => admitted,
            Err(request_id) => return deny(ErrorCode::InvalidRequest, request_id),
        };
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        match &self.answers[n.min(self.answers.len() - 1)] {
            AdmitAnswer::Allow(body) => {
                let mut body = (**body).clone();
                body.request_id = admitted.request_id;
                ResponseTemplate::new(200).set_body_json(&body)
            }
            AdmitAnswer::Deny(code) => deny(*code, admitted.request_id),
            AdmitAnswer::ServerError(status) => {
                ResponseTemplate::new(*status).set_body_json(json!({"message": "internal error"}))
            }
            AdmitAnswer::Timeout(delay) => {
                let mut body = allowed(route(1));
                body.request_id = admitted.request_id;
                ResponseTemplate::new(200)
                    .set_body_json(&body)
                    .set_delay(*delay)
            }
        }
    }
}

impl MockCp {
    /// Every admit call gets `answer`.
    pub async fn admit(&self, answer: AdmitAnswer) {
        self.admit_sequence(vec![answer]).await;
    }

    /// The admit calls get `answers` in order (a request the contract refuses does not use
    /// one); the last answer repeats.
    pub async fn admit_sequence(&self, answers: Vec<AdmitAnswer>) {
        assert!(!answers.is_empty(), "at least one answer");
        self.mount(
            Mock::given(method("POST"))
                .and(path(ADMIT_PATH))
                .respond_with(AdmitResponder {
                    answers,
                    next: AtomicUsize::new(0),
                })
                // Below the per-key answers: a key's own answer wins.
                .with_priority(10),
        )
        .await;
    }

    /// Every admit call made with `key` as the caller's credential gets `answer`.
    pub async fn admit_for(&self, key: &str, answer: AdmitAnswer) {
        self.admit_sequence_for(key, vec![answer]).await;
    }

    /// The admit calls made with `key` get `answers` in order; the last answer repeats.
    pub async fn admit_sequence_for(&self, key: &str, answers: Vec<AdmitAnswer>) {
        assert!(!answers.is_empty(), "at least one answer");
        self.mount(
            Mock::given(method("POST"))
                .and(path(ADMIT_PATH))
                .and(body_partial_json(json!({ "key_credential": key })))
                .respond_with(AdmitResponder {
                    answers,
                    next: AtomicUsize::new(0),
                })
                .with_priority(5),
        )
        .await;
    }

    /// The admit requests received after `mark` ([`MockCp::mark`]), decoded, in arrival
    /// order. A body that does not decode is not listed (count it with [`MockCp::calls`]).
    pub async fn admit_requests_since(&self, mark: usize) -> Vec<AdmitRequest> {
        self.requests()
            .await
            .iter()
            .skip(mark)
            .filter(|r| r.method.as_str() == "POST" && r.url.path() == ADMIT_PATH)
            .filter_map(|r| serde_json::from_slice(&r.body).ok())
            .collect()
    }

    /// Fails unless exactly one admit call arrived after `mark`.
    pub async fn assert_one_admit_since(&self, mark: usize) {
        let calls = self
            .requests()
            .await
            .iter()
            .skip(mark)
            .filter(|r| r.method.as_str() == "POST" && r.url.path() == ADMIT_PATH)
            .count();
        assert_eq!(calls, 1, "admit calls since the mark");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cp_client::admit::{candidate_attempt, Capabilities, Product, MAX_ATTEMPT};
    use std::time::Instant;

    const REQUEST_ID: &str = "0197a3b2-5c4d-7e8f-9a0b-1c2d3e4f5a6b";
    const CREDENTIAL: &str = "sk-ZDRCANARYadmitcredential0123456789";

    fn request(attempt: u16) -> AdmitRequest {
        AdmitRequest {
            request_id: Id(Uuid::parse_str(REQUEST_ID).unwrap()),
            attempt,
            incarnation: "instance-1:boot-1".into(),
            key_credential: CREDENTIAL.into(),
            product: Product::Chat,
            model: "fixture/model".into(),
            input_bytes: 100,
            max_tokens: Some(64),
            holder_hint: None,
            capabilities: Capabilities::default(),
        }
    }

    async fn post(uri: &str, body: &[u8]) -> reqwest::Response {
        reqwest::Client::new()
            .post(format!("{uri}{ADMIT_PATH}"))
            .header("content-type", "application/json")
            .header("authorization", "Bearer service-token")
            .body(body.to_vec())
            .send()
            .await
            .unwrap()
    }

    async fn admit(cp: &MockCp, request: &AdmitRequest) -> reqwest::Response {
        post(&cp.uri(), &serde_json::to_vec(request).unwrap()).await
    }

    /// Every allow scenario survives the events types both ways, over the wire too: the body
    /// the mock serves decodes to the fixture with the request's id, and the route is usable.
    #[tokio::test]
    async fn every_allow_scenario_round_trips_through_the_events_types() {
        let mut attested = route(2);
        attested.iter_mut().for_each(|c| c.attested = true);
        let scenarios = [
            allowed(route(1)),
            allowed(route(3)),
            allowed(attested),
            degraded(route(2)),
            dup(route(2)),
        ];
        for scenario in scenarios {
            assert!(scenario.route_is_consistent());
            let back: AdmitAllowed =
                serde_json::from_value(serde_json::to_value(&scenario).unwrap()).unwrap();
            assert_eq!(back, scenario);

            let cp = MockCp::start().await;
            cp.admit(AdmitAnswer::Allow(Box::new(scenario.clone())))
                .await;
            let response = admit(&cp, &request(0)).await;
            assert_eq!(response.status(), 200);
            let served: AdmitAllowed = response.json().await.unwrap();
            assert_eq!(served.request_id.0.to_string(), REQUEST_ID);
            assert_eq!(
                AdmitAllowed {
                    request_id: scenario.request_id,
                    ..served
                },
                scenario
            );
        }
        // Candidate `k` of a route admitted at attempt `a0` is attempt `a0 + k`.
        assert_eq!(candidate_attempt(3, 2), Some(5));
    }

    /// Every denial of the contract has its status, its code and the request's id, and the
    /// ones with a retry hint carry it.
    #[tokio::test]
    async fn every_denial_is_served_with_the_contract_status() {
        for code in ErrorCode::ALL {
            let cp = MockCp::start().await;
            cp.admit(AdmitAnswer::Deny(code)).await;
            let response = admit(&cp, &request(0)).await;
            assert_eq!(response.status(), code.http_status(), "{code:?}");
            let retry_after = response.headers().get("retry-after").cloned();
            let body: AdmitDenied = response.json().await.unwrap();
            assert_eq!(body.code, code);
            assert_eq!(body.request_id.0.to_string(), REQUEST_ID);
            assert_eq!(body.retry_after_ms.is_some(), retry_after.is_some());
            if matches!(code.http_status(), 429) {
                assert!(body.retry_after_ms.is_some(), "{code:?}");
            }
        }
    }

    /// A fault is not a denial: a 5xx without a code does not decode as one, a late answer
    /// outlasts the client's timeout, and nothing answers on a refused connection.
    #[tokio::test]
    async fn faults_carry_no_contract_code() {
        let cp = MockCp::start().await;
        cp.admit(AdmitAnswer::ServerError(502)).await;
        let response = admit(&cp, &request(0)).await;
        assert_eq!(response.status(), 502);
        assert!(response.json::<AdmitDenied>().await.is_err());

        let cp = MockCp::start().await;
        cp.admit(AdmitAnswer::Timeout(Duration::from_millis(600)))
            .await;
        let started = Instant::now();
        let outcome = reqwest::Client::new()
            .post(format!("{}{ADMIT_PATH}", cp.uri()))
            .timeout(Duration::from_millis(100))
            .body(serde_json::to_vec(&request(0)).unwrap())
            .send()
            .await;
        assert!(outcome.unwrap_err().is_timeout());
        assert!(started.elapsed() < Duration::from_millis(500));

        let outcome = reqwest::Client::new()
            .post(format!("{}{ADMIT_PATH}", refused_uri()))
            .body("{}")
            .send()
            .await;
        assert!(outcome.unwrap_err().is_connect());
    }

    /// A sequence answers in order and the last answer repeats: a fault on the first replica,
    /// then the allow. Every call is recorded, so a test pins the number of admit calls.
    #[tokio::test]
    async fn a_sequence_is_answered_in_order_and_every_call_is_recorded() {
        let cp = MockCp::start().await;
        cp.admit_sequence(vec![
            AdmitAnswer::ServerError(503),
            AdmitAnswer::Allow(Box::new(allowed(route(2)))),
        ])
        .await;
        let mark = cp.mark().await;
        let mut statuses = Vec::new();
        for attempt in [0, 0, 0] {
            statuses.push(admit(&cp, &request(attempt)).await.status().as_u16());
        }
        assert_eq!(statuses, [503, 200, 200]);
        let seen = cp.admit_requests_since(mark).await;
        assert_eq!(seen.len(), 3);
        assert!(seen
            .iter()
            .all(|r| r.request_id.0.to_string() == REQUEST_ID));
        // Pinned from the third call on, exactly one admit arrived.
        cp.assert_one_admit_since(mark + 2).await;
        assert_eq!(cp.bearers("POST", ADMIT_PATH).await[0], "service-token");
    }

    /// What the contract refuses is a 400 `invalid_request` before any scenario answer, and
    /// does not use one up: a body past 4 KiB, a `holder_hint` past 128 bytes, an attempt past
    /// the wire bound, a body that is not a request. The limits are inclusive.
    #[tokio::test]
    async fn a_request_the_contract_refuses_is_a_400_invalid_request() {
        let cp = MockCp::start().await;
        cp.admit(AdmitAnswer::Allow(Box::new(allowed(route(1)))))
            .await;

        let mut long_hint = request(0);
        long_hint.holder_hint = Some("h".repeat(ADMIT_MAX_HOLDER_HINT_BYTES + 1));
        let mut late = request(0);
        late.attempt = MAX_ATTEMPT + 1;
        assert!(!late.is_valid());
        let mut big = request(0);
        big.model = "m".repeat(ADMIT_MAX_BODY_BYTES);
        let bad_product = json!({
            "request_id": REQUEST_ID, "attempt": 0, "incarnation": "i", "key_credential": "k",
            "product": "p".repeat(65), "model": "m", "input_bytes": 1,
        });
        for refused in [long_hint, late, big] {
            let response = admit(&cp, &refused).await;
            assert_eq!(response.status(), 400);
            let body: AdmitDenied = response.json().await.unwrap();
            assert_eq!(body.code, ErrorCode::InvalidRequest);
        }
        let response = post(&cp.uri(), bad_product.to_string().as_bytes()).await;
        assert_eq!(response.status(), 400);
        assert_eq!(
            response.json::<AdmitDenied>().await.unwrap().code,
            ErrorCode::InvalidRequest
        );

        let mut at_limit = request(MAX_ATTEMPT);
        at_limit.holder_hint = Some("h".repeat(ADMIT_MAX_HOLDER_HINT_BYTES));
        assert!(at_limit.is_valid());
        assert_eq!(admit(&cp, &at_limit).await.status(), 200);
    }

    /// The request's `Debug` output (what a log line would hold) never shows the credential or
    /// the model, though the recorded request keeps the credential the client sent.
    #[tokio::test]
    async fn the_request_debug_never_prints_the_credential() {
        let cp = MockCp::start().await;
        cp.admit(AdmitAnswer::Allow(Box::new(allowed(route(1)))))
            .await;
        admit(&cp, &request(0)).await;
        let seen = cp.admit_requests_since(0).await;
        assert_eq!(seen[0].key_credential, CREDENTIAL);
        let shown = format!("{:?}", seen[0]);
        assert!(!shown.contains(CREDENTIAL) && !shown.contains("fixture/model"));
        assert!(shown.contains(REQUEST_ID));
    }
}
