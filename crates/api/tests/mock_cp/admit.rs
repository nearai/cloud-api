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
//! Every metered request of cloud-api makes one admit call (plus at most one extra call when
//! its answer was lost); [`MockCp::admit_for`] answers the
//! calls of one key (the key travels in the body's `key_credential`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use cp_client::admit::{
    AdmitAllowed, AdmitDenied, AdmitRequest, ErrorCode, Id, RouteCandidate, RouteLimits,
    ServedProviderType, ADMIT_PATH,
};
use cp_client::admit::{Meter, MeterPrice};
use serde_json::json;
use uuid::Uuid;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, Request, Respond, ResponseTemplate};

use crate::cp::MockCp;

use cloud_platform_events::admit::fixtures;
/// The contract's own limits, as the events crate names them.
pub use cloud_platform_events::admit::{
    MAX_BODY_BYTES as ADMIT_MAX_BODY_BYTES, MAX_HOLDER_HINT_LEN as ADMIT_MAX_HOLDER_HINT_BYTES,
};

/// The 200 fixture of the events crate named `name` (`allow`, `allow_dup`, `allow_degraded`).
pub fn allowed_fixture(name: &str) -> AdmitAllowed {
    let (_, body) = fixtures::ALLOWED
        .iter()
        .find(|(fixture, _)| *fixture == name)
        .expect("an allow fixture of that name");
    serde_json::from_str(body).expect("the fixture decodes")
}

/// One answer the mock gives to an admit call.
#[derive(Clone, Debug)]
pub enum AdmitAnswer {
    /// 200 with this body (its `request_id` is replaced by the request's).
    Allow(Box<AdmitAllowed>),
    AllowWithVersion(Box<AdmitAllowed>, Option<u32>),
    /// 200 with this body and the top-level `long_context_allowed` flag set to this value.
    AllowWithLongContext(Box<AdmitAllowed>, bool),
    /// The denial of this code, with the status the contract gives it.
    Deny(ErrorCode),
    /// A 5xx with a body that carries no contract `code`: a fault, not a denial.
    ServerError(u16),
    /// 200 with this body, after this delay.
    AllowAfter(Duration, Box<AdmitAllowed>),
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

/// The allow of `route`: the events crate's `allow` fixture with this route and one price
/// list per candidate (the fixture's first list), in route order. The request id is a
/// placeholder; the mock echoes the request's.
pub fn allowed(route: Vec<RouteCandidate>) -> AdmitAllowed {
    with_route(allowed_fixture("allow"), route)
}

fn with_route(mut body: AdmitAllowed, route: Vec<RouteCandidate>) -> AdmitAllowed {
    let mut prices = body.admission.prices[0].clone();
    // The fixture prices tokens; the routes this tier drives also meter cached and
    // cache-write tokens, images and audio seconds. A line with no admitted price is still
    // published and reported at no less than the admitted estimate, so the fixture lists them all.
    for (meter, price_per_m_nano) in [
        (Meter::CachedInputTokens, 27_000_000),
        (Meter::CacheWriteTokens, 337_500_000),
        (Meter::Images, 40_000_000_000_000),
        (Meter::AudioSeconds, 100_000_000_000),
    ] {
        prices.push(MeterPrice {
            meter,
            price_per_m_nano,
        });
    }
    body.admission.prices = route.iter().map(|_| prices.clone()).collect();
    body.route = route;
    body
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

/// The allow the budget store being down yields: the `allow_degraded` fixture.
pub fn degraded(route: Vec<RouteCandidate>) -> AdmitAllowed {
    with_route(allowed_fixture("allow_degraded"), route)
}

/// The repeat of a request the platform already admitted: the `allow_dup` fixture, a 200.
pub fn dup(route: Vec<RouteCandidate>) -> AdmitAllowed {
    with_route(allowed_fixture("allow_dup"), route)
}

/// The denial of `code`: the events crate's fixture for the code, with `request_id`.
pub fn denied(code: ErrorCode, request_id: Id) -> AdmitDenied {
    let (_, body) = fixtures::DENIED
        .iter()
        .find(|(fixture, _)| *fixture == code)
        .expect("a denial fixture for every code");
    let mut denial: AdmitDenied = serde_json::from_str(body).expect("the fixture decodes");
    denial.request_id = Some(request_id);
    denial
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
    if !decoded.is_valid() {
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
                ResponseTemplate::new(200)
                    .insert_header("x-contract-version", "10")
                    .set_body_json(&body)
            }
            AdmitAnswer::AllowWithVersion(body, version) => {
                let mut body = (**body).clone();
                body.request_id = admitted.request_id;
                let response = ResponseTemplate::new(200).set_body_json(&body);

                match version {
                    Some(version) => {
                        response.insert_header("x-contract-version", version.to_string())
                    }
                    None => response,
                }
            }
            AdmitAnswer::AllowWithLongContext(body, long_context_allowed) => {
                let mut body = (**body).clone();
                body.request_id = admitted.request_id;
                let mut value = serde_json::to_value(&body).expect("the allow serializes");
                value["long_context_allowed"] = json!(long_context_allowed);
                ResponseTemplate::new(200)
                    .insert_header("x-contract-version", "10")
                    .set_body_json(value)
            }
            AdmitAnswer::AllowAfter(delay, body) => {
                let mut body = (**body).clone();
                body.request_id = admitted.request_id;
                ResponseTemplate::new(200)
                    .insert_header("x-contract-version", "10")
                    .set_body_json(&body)
                    .set_delay(*delay)
            }
            AdmitAnswer::Deny(code) => deny(*code, admitted.request_id),
            AdmitAnswer::ServerError(status) => {
                ResponseTemplate::new(*status).set_body_json(json!({"message": "internal error"}))
            }
            AdmitAnswer::Timeout(delay) => {
                let mut body = allowed(route(1));
                body.request_id = admitted.request_id;
                ResponseTemplate::new(200)
                    .insert_header("x-contract-version", "10")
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
    use cp_client::admit::{
        candidate_attempt, Capabilities, Decision, Product, Status, MAX_ATTEMPT,
    };
    use std::time::Instant;

    const REQUEST_ID: &str = "0197a3b2-5c4d-7e8f-9a0b-1c2d3e4f5a6b";
    const CREDENTIAL: &str = "sk-ZDRCANARYadmitcredential0123456789";

    fn request(attempt: u16) -> AdmitRequest {
        AdmitRequest {
            request_id: Id(Uuid::parse_str(REQUEST_ID).unwrap()),
            attempt,
            incarnation: "instance-1:0197a3b2-0000-7000-8000-000000000001".into(),
            key_credential: CREDENTIAL.into(),
            product: Product::Chat,
            model: "fixture/model".into(),
            input_bytes: 100,
            max_tokens: Some(64),
            holder_hint: None,
            input_tokens_est: Some(40),
            capabilities: Capabilities::default(),
        }
    }

    /// Every contract fixture of the events crate decodes with the types cloud-api reads
    /// (re-exported by `cp_client::admit`), and the mock serves the fixture bodies: the 200
    /// variants and every denial, so the mock cannot drift from the contract.
    #[tokio::test]
    async fn every_contract_fixture_decodes_and_the_mock_serves_them() {
        let fixture_request: AdmitRequest = serde_json::from_str(fixtures::REQUEST).unwrap();
        assert!(fixture_request.is_valid());
        for (name, body) in fixtures::ALLOWED {
            let decoded: AdmitAllowed = serde_json::from_str(body).unwrap();
            assert!(decoded.route_is_consistent(), "{name}");
        }
        assert_eq!(
            allowed_fixture("allow_degraded").decision,
            Decision::DegradedAllow
        );
        assert_eq!(allowed_fixture("allow_dup").status, Status::Dup);
        assert_eq!(fixtures::DENIED.len(), ErrorCode::ALL.len());
        for (code, body) in fixtures::DENIED {
            let fixture: AdmitDenied = serde_json::from_str(body).unwrap();
            assert_eq!(fixture.code, *code);
            let cp = MockCp::start().await;
            cp.admit(AdmitAnswer::Deny(*code)).await;
            let served: AdmitDenied = admit(&cp, &request(0)).await.json().await.unwrap();
            assert_eq!(
                AdmitDenied {
                    request_id: fixture.request_id,
                    ..served
                },
                fixture,
                "{code:?}"
            );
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
            assert_eq!(body.request_id.unwrap().0.to_string(), REQUEST_ID);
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
