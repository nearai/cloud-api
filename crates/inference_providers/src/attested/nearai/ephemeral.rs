//! Requests pinned to an ephemeral model key.

use super::fleet::Fleet;

use crate::{AttestationError, CompletionError};
use reqwest::{header::HeaderMap, Response};
use sha2::{Digest, Sha512};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub(super) struct DispatchOptions<'a> {
    pub timeout: Duration,
    pub streaming: bool,
    pub messages: Option<&'a [crate::ChatMessage]>,
}

pub const STALE_MODEL_KEY: &str = "stale_model_key";
pub const EPHEMERAL_REPLICA_UNAVAILABLE: &str = "ephemeral_replica_unavailable";

#[derive(serde::Deserialize)]
struct EphemeralRequestModel {
    model: String,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ReceiptAlgorithm {
    Ed25519,
    Ecdsa,
    MlDsa65,
    MlDsa87,
}

pub(super) fn pq_requested(headers: &HeaderMap) -> bool {
    requested(headers)
        && matches!(
            ReceiptAlgorithm::from_headers(headers),
            Ok(ReceiptAlgorithm::MlDsa65 | ReceiptAlgorithm::MlDsa87)
        )
}

impl ReceiptAlgorithm {
    pub(super) fn from_headers(headers: &HeaderMap) -> Result<Self, CompletionError> {
        match headers
            .get("x-signing-algo")
            .and_then(|value| value.to_str().ok())
        {
            Some(algo) if algo.eq_ignore_ascii_case("ed25519") => Ok(Self::Ed25519),
            Some(algo) if algo.eq_ignore_ascii_case("ecdsa") => Ok(Self::Ecdsa),
            Some("ml-dsa-65") => Ok(Self::MlDsa65),
            Some("ml-dsa-87") => Ok(Self::MlDsa87),
            _ => Err(CompletionError::CompletionError(
                "Missing ephemeral signing algorithm".into(),
            )),
        }
    }

    pub(super) fn as_slice(self) -> &'static [&'static str] {
        match self {
            Self::Ed25519 => &["ed25519"],
            Self::Ecdsa => &["ecdsa"],
            Self::MlDsa65 => &["ml-dsa-65"],
            Self::MlDsa87 => &["ml-dsa-87"],
        }
    }
}

pub(super) fn requested(headers: &HeaderMap) -> bool {
    headers
        .get("x-key-mode")
        .is_some_and(|mode| mode == "ephemeral")
}

pub(super) fn stale_model_key() -> CompletionError {
    CompletionError::HttpError {
        status_code: 409,
        message: STALE_MODEL_KEY.to_string(),
        is_external: false,
    }
}

fn replica_unavailable() -> CompletionError {
    CompletionError::HttpError {
        status_code: 503,
        message: EPHEMERAL_REPLICA_UNAVAILABLE.to_string(),
        is_external: false,
    }
}

pub(super) fn ephemeral_report_key(
    report: &serde_json::Map<String, serde_json::Value>,
    model: &str,
    requested_algo: Option<&str>,
) -> Option<(ReceiptAlgorithm, String)> {
    let (algorithm, length) = match requested_algo {
        Some("ed25519") => (ReceiptAlgorithm::Ed25519, 64),
        Some("ecdsa") => (ReceiptAlgorithm::Ecdsa, 128),
        Some("ml-dsa-65") => (ReceiptAlgorithm::MlDsa65, 1952 * 2),
        Some("ml-dsa-87") => (ReceiptAlgorithm::MlDsa87, 2592 * 2),
        _ => return None,
    };
    if report.get("key_mode").and_then(|v| v.as_str()) != Some("ephemeral")
        || report.get("model_name").and_then(|v| v.as_str()) != Some(model)
        || report.get("signing_algo").and_then(|v| v.as_str()) != requested_algo
    {
        return None;
    }
    let key = report.get("signing_public_key")?.as_str()?;
    if key.len() != length || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let suite = match algorithm {
        ReceiptAlgorithm::MlDsa65 => 3,
        ReceiptAlgorithm::MlDsa87 => 4,
        _ => return Some((algorithm, key.to_owned())),
    };

    // The pin is stable across challenges and TLS certificate changes.
    let encryption = report.get("encryption_public_key")?.as_str()?;
    if encryption.len() != 1216 * 2 {
        return None;
    }
    let mut hash = Sha512::new_with_prefix(b"nearai-e2ee-bundle-v1\0");
    hash.update(format!(
        "nearai-ephemeral-xwing-{}-model-key-v1\0",
        requested_algo?
    ));
    hash.update(hex::decode(encryption).ok()?);
    hash.update(hex::decode(key).ok()?);
    hash.update(u32::try_from(model.len()).ok()?.to_be_bytes());
    hash.update(model.as_bytes());

    Some((
        algorithm,
        format!("{suite:02x}{}", hex::encode(hash.finalize())),
    ))
}

#[derive(Clone, Copy)]
enum LookupOutcome {
    Found,
    Missing,
    Unavailable,
    GatewayBusy,
    Cancelled,
}

// A provider can serve several models on the same backend. Each model's
// signing algorithms have independent pins and rotation lifetimes.
pub(super) type EphemeralRoutes = HashMap<(Option<usize>, ReceiptAlgorithm, String), String>;

type LookupKey = (String, String);
type LookupResult = Option<(LookupOutcome, Instant)>;

#[derive(Default)]
pub(super) struct EphemeralLookupState {
    entries: HashMap<LookupKey, tokio::sync::watch::Sender<LookupResult>>,
}

// Cancellation must also release followers and briefly cache an unavailable result.
struct LookupCompletion(tokio::sync::watch::Sender<LookupResult>);

impl Drop for LookupCompletion {
    fn drop(&mut self) {
        self.0.send_if_modified(|result| {
            if result.is_none() {
                *result = Some((LookupOutcome::Cancelled, Instant::now()));
                true
            } else {
                false
            }
        });
    }
}

fn legacy_decryption_error(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v.pointer("/error/message")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|message| {
            matches!(
                message.as_str(),
                "Invalid encrypted request" | "Decryption failed"
            )
        })
}

pub(super) async fn bounded_error_body(mut response: Response) -> Result<String, String> {
    const LIMIT: usize = 64 * 1024;
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "Error response read failed")?
    {
        if bytes.len().saturating_add(chunk.len()) > LIMIT {
            return Err("Error response exceeds size limit".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

impl Fleet {
    pub(super) fn observe_ephemeral_report(
        &self,
        index: Option<usize>,
        report: &serde_json::Map<String, serde_json::Value>,
        model: &str,
        requested_algo: Option<&str>,
    ) -> bool {
        let Some((algorithm, key)) = ephemeral_report_key(report, model, requested_algo) else {
            return false;
        };

        let mut routes = self
            .ephemeral_routes
            .write()
            .unwrap_or_else(|e| e.into_inner());
        routes
            .retain(|(_, _, name), observed| name != model || !observed.eq_ignore_ascii_case(&key));
        routes.insert(
            (index, algorithm, model.to_owned()),
            key.to_ascii_lowercase(),
        );
        true
    }

    fn ephemeral_route(&self, model: &str, key: &str) -> Option<Option<usize>> {
        let routes = self
            .ephemeral_routes
            .read()
            .unwrap_or_else(|e| e.into_inner());
        routes.iter().find_map(|((index, _, name), observed)| {
            (name == model && observed.eq_ignore_ascii_case(key)).then_some(*index)
        })
    }

    fn forget_ephemeral_route(&self, index: Option<usize>, model: &str, key: &str) {
        self.ephemeral_routes
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(slot, _, name), observed| {
                *slot != index || name != model || !observed.eq_ignore_ascii_case(key)
            });
    }

    pub(super) async fn resolve_ephemeral_route(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        if self.ephemeral_route(model, key).is_some() {
            return Ok(true);
        }

        // A completion can arrive at a different Gateway process than the
        // attestation request. Get the route using a signer-filtered lookup.
        self.lookup_ephemeral_key(model, key).await
    }

    async fn lookup_ephemeral_key(&self, model: &str, key: &str) -> Result<bool, CompletionError> {
        const CACHE_TTL: Duration = Duration::from_secs(2);
        const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);
        const CACHE_LIMIT: usize = 256;

        let unavailable = || CompletionError::HttpError {
            status_code: 503,
            message: "Ephemeral model key routing is temporarily unavailable".to_string(),
            is_external: false,
        };
        if self.ephemeral_route(model, key).is_some() {
            return Ok(true);
        }

        let cache_key = (model.to_owned(), key.to_ascii_lowercase());
        let (mut receiver, leader) = {
            let mut state = self
                .ephemeral_lookups
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.entries.retain(|_, sender| {
                sender.borrow().is_none_or(|(outcome, completed)| {
                    !matches!(outcome, LookupOutcome::Found | LookupOutcome::GatewayBusy)
                        && completed.elapsed() < CACHE_TTL
                })
            });
            if let Some(sender) = state.entries.get(&cache_key) {
                (sender.subscribe(), None)
            } else {
                if state.entries.len() >= CACHE_LIMIT {
                    let oldest = state
                        .entries
                        .iter()
                        .filter_map(|(key, sender)| {
                            sender
                                .borrow()
                                .map(|(_, completed)| (key.clone(), completed))
                        })
                        .min_by_key(|(_, completed)| *completed);
                    if let Some((key, _)) = oldest {
                        state.entries.remove(&key);
                    } else {
                        return Err(unavailable());
                    }
                }
                let (sender, receiver) = tokio::sync::watch::channel(None);
                state.entries.insert(cache_key, sender.clone());
                (receiver, Some(LookupCompletion(sender)))
            }
        };

        if let Some(completion) = leader {
            let outcome = if let Ok(_permit) = self.ephemeral_lookup_slots.try_acquire() {
                let timeout = self.config.control_timeout().min(LOOKUP_TIMEOUT);
                match tokio::time::timeout(timeout, self.collect_ephemeral_key_report(model, key))
                    .await
                {
                    Ok(Ok(())) => LookupOutcome::Found,
                    Ok(Err(
                        AttestationError::SigningAddressNotFound(_)
                        | AttestationError::ProviderNotFound(_),
                    )) => LookupOutcome::Missing,
                    _ => LookupOutcome::Unavailable,
                }
            } else {
                LookupOutcome::GatewayBusy
            };
            completion.0.send_replace(Some((outcome, Instant::now())));
        } else if receiver.borrow().is_none() {
            tokio::time::timeout(LOOKUP_TIMEOUT, receiver.changed())
                .await
                .map_err(|_| unavailable())?
                .map_err(|_| unavailable())?;
        }

        let outcome = *receiver.borrow();
        match outcome {
            Some((LookupOutcome::Found, _)) => Ok(self.ephemeral_route(model, key).is_some()),
            Some((LookupOutcome::Missing, _)) => Ok(false),
            Some((LookupOutcome::Unavailable, _)) => Err(replica_unavailable()),
            _ => Err(unavailable()),
        }
    }

    pub(super) async fn send_ephemeral(
        &self,
        path: &str,
        headers: HeaderMap,
        body: bytes::Bytes,
        timeout: Duration,
    ) -> Result<(Response, Option<usize>), CompletionError> {
        self.send_ephemeral_tracked(
            path,
            headers,
            body,
            DispatchOptions {
                timeout,
                streaming: false,
                messages: None,
            },
        )
        .await
        .map(|(response, index, _lease)| (response, index))
    }

    pub(super) async fn send_ephemeral_tracked(
        &self,
        path: &str,
        headers: HeaderMap,
        body: bytes::Bytes,
        options: DispatchOptions<'_>,
    ) -> Result<(Response, Option<usize>, Option<super::fleet::RouteLease>), CompletionError> {
        let DispatchOptions {
            timeout,
            streaming,
            messages,
        } = options;
        let pinned = headers
            .get("x-model-pub-key")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(stale_model_key)?
            .to_owned();
        let request: EphemeralRequestModel = serde_json::from_slice(&body).map_err(|_| {
            CompletionError::InvalidResponse("Invalid encrypted request model".into())
        })?;
        if self.ephemeral_route(&request.model, &pinned).is_none() {
            self.resolve_ephemeral_route(&request.model, &pinned)
                .await?;
        }
        let index = self
            .ephemeral_route(&request.model, &pinned)
            .ok_or_else(stale_model_key)?;
        let lease = index.map(|index| match messages {
            Some(messages) => self.reserve_index(self.route_key(messages), index),
            None => self.reserve_index(0, index),
        });
        let (client, url) = match index {
            Some(index) => {
                let url = self
                    .rotation_url(index as u64, path)
                    .ok_or_else(stale_model_key)?;
                (self.get_or_verify_index_client(index).await?.client, url)
            }
            None => (
                self.fallback_client.clone(),
                format!("{}{}", self.config.base_url, path),
            ),
        };

        // Only one dispatch. The serving proxy also checks the key before
        // decryption in case index membership changed since discovery.
        let builder = client.post(url).headers(headers).body(body.clone());
        let response = if streaming {
            tokio::time::timeout(timeout, builder.send())
                .await
                .map_err(|_| replica_unavailable())?
        } else {
            builder.timeout(timeout).send().await
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                if super::is_reqwest_pre_execution_connect_error(&error) {
                    if let Some(index) = index {
                        self.clear_index(index);
                    }
                    self.forget_ephemeral_route(index, &request.model, &pinned);
                    if !self.lookup_ephemeral_key(&request.model, &pinned).await? {
                        return Err(stale_model_key());
                    }
                }
                return Err(replica_unavailable());
            }
        };
        let status = response.status();
        if !status.is_success() {
            let error_body = bounded_error_body(response).await.unwrap_or_default();
            let error_code = crate::extract_error_code(&error_body);
            let stale = match (status.as_u16(), error_code.as_deref()) {
                (409, Some(STALE_MODEL_KEY)) => true,
                // Older v4 proxies can reject the payload with an untyped
                // 400. Verify the pin with a fresh lookup before evicting it.
                (400, None) if legacy_decryption_error(&error_body) => {
                    self.forget_ephemeral_route(index, &request.model, &pinned);
                    matches!(
                        self.lookup_ephemeral_key(&request.model, &pinned).await,
                        Ok(false)
                    )
                }
                _ => false,
            };
            if stale {
                self.forget_ephemeral_route(index, &request.model, &pinned);
                return Err(stale_model_key());
            }
            if matches!(status.as_u16(), 429 | 502 | 503 | 504) {
                return Err(CompletionError::HttpError {
                    status_code: if status.as_u16() == 429 { 429 } else { 503 },
                    message: EPHEMERAL_REPLICA_UNAVAILABLE.into(),
                    is_external: false,
                });
            }
            return Err(super::classify_upstream_http_error(
                status.as_u16(),
                &error_body,
            ));
        }

        Ok((response, index, lease))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attested::nearai::{Config, Provider};
    use crate::InferenceProvider;
    use reqwest::header::HeaderValue;
    use serde_json::json;
    use wiremock::matchers::{body_string, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn pq_report_pin_matches_both_keys_and_model() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../../../../../test-fixtures/pq-v4.json")).unwrap();
        for case in cases {
            let algorithm = case["algorithm"].as_str();
            let model = case["model"].as_str().unwrap();
            let size = case["signing_size"].as_u64().unwrap() as usize;
            let mut report = json!({
                "key_mode": "ephemeral",
                "signing_algo": algorithm,
                "model_name": model,
                "encryption_public_key": "11".repeat(1216),
                "signing_public_key": "22".repeat(size),
            });
            let pin = |report: &serde_json::Value| {
                ephemeral_report_key(report.as_object().unwrap(), model, algorithm)
                    .map(|(_, key)| key)
            };

            assert_eq!(pin(&report).as_deref(), case["pin"].as_str());
            report["encryption_public_key"] = json!("55".repeat(1216));
            assert_ne!(pin(&report).as_deref(), case["pin"].as_str());
            report["encryption_public_key"] = json!("");
            assert!(pin(&report).is_none());
        }
    }

    #[test]
    fn pq_routes_for_shared_backends_rotate_independently() {
        let provider = Provider::new(Config::new("https://example.test".to_string(), None, None));
        let fleet = &provider.fleet;

        for (algorithm, size) in [("ml-dsa-65", 1952), ("ml-dsa-87", 2592)] {
            let observe = |model: &str, byte: &str| {
                let report = json!({
                    "key_mode": "ephemeral",
                    "signing_algo": algorithm,
                    "model_name": model,
                    "encryption_public_key": byte.repeat(1216),
                    "signing_public_key": "22".repeat(size),
                });
                let report = report.as_object().unwrap();
                assert!(fleet.observe_ephemeral_report(Some(0), report, model, Some(algorithm)));
                ephemeral_report_key(report, model, Some(algorithm))
                    .unwrap()
                    .1
            };

            let first = observe("first", "11");
            let second = observe("second", "11");

            assert_eq!(fleet.ephemeral_route("first", &first), Some(Some(0)));
            assert_eq!(fleet.ephemeral_route("second", &second), Some(Some(0)));
            assert_eq!(fleet.ephemeral_route("second", &first), None);

            let rotated = observe("first", "33");
            fleet.forget_ephemeral_route(Some(0), "first", &first);

            assert_eq!(fleet.ephemeral_route("first", &first), None);
            assert_eq!(fleet.ephemeral_route("first", &rotated), Some(Some(0)));
            assert_eq!(fleet.ephemeral_route("second", &second), Some(Some(0)));
        }
    }

    #[test]
    fn observing_a_moved_ephemeral_key_replaces_its_index() {
        let provider = Provider::new(Config::new("https://example.test".to_string(), None, None));
        let fleet = &provider.fleet;
        let key = "ab".repeat(32);
        let mut report = serde_json::Map::new();
        report.insert("key_mode".into(), json!("ephemeral"));
        report.insert("model_name".into(), json!("test-model"));
        report.insert("signing_algo".into(), json!("ed25519"));
        report.insert("signing_public_key".into(), json!(key));
        fleet.store_backend_count(4);

        assert!(fleet.observe_ephemeral_report(Some(3), &report, "test-model", Some("ed25519")));
        assert!(fleet.observe_ephemeral_report(Some(0), &report, "test-model", Some("ed25519")));

        assert_eq!(fleet.ephemeral_route("test-model", &key), Some(Some(0)));
        assert_eq!(fleet.ephemeral_routes.read().unwrap().len(), 1);

        fleet.store_backend_count(2);

        assert!(fleet.ephemeral_route("test-model", &key).is_none());
    }

    #[tokio::test]
    async fn interleaved_ephemeral_reports_preserve_both_signing_algorithms() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let fleet = &provider.fleet;
        let model = "test-model";
        let ed_key = "ab".repeat(32);
        let ec_key = "cd".repeat(64);
        let next_ed_key = "ef".repeat(32);
        let observe = |key: &str, algorithm| {
            let report = json!({
                "key_mode": "ephemeral",
                "model_name": model,
                "signing_algo": algorithm,
                "signing_public_key": key,
            });
            assert!(fleet.observe_ephemeral_report(
                None,
                report.as_object().unwrap(),
                model,
                Some(algorithm)
            ));
        };

        observe(&ed_key, "ed25519");
        assert!(fleet.resolve_ephemeral_route(model, &ed_key).await.unwrap());
        observe(&ec_key, "ecdsa");

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("x-model-pub-key", &ed_key))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&backend)
            .await;
        let (response, _) = fleet
            .send_ephemeral(
                "/v1/chat/completions",
                request_headers(&ed_key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_secs(2),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), 200);
        observe(&next_ed_key, "ed25519");
        assert_eq!(fleet.ephemeral_route(model, &ed_key), None);
        assert_eq!(fleet.ephemeral_route(model, &next_ed_key), Some(None));
        assert_eq!(fleet.ephemeral_route(model, &ec_key), Some(None));
        backend.verify().await;
    }

    fn request_headers(key: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));
        headers.insert("x-signing-algo", HeaderValue::from_static("ed25519"));
        headers.insert("x-model-pub-key", HeaderValue::from_str(key).unwrap());
        headers
    }

    #[tokio::test]
    async fn pq_cold_lookup_checks_the_bundle_before_dispatch() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../../../../../test-fixtures/pq-v4.json")).unwrap();

        for case in cases.iter().filter(|case| case["tls"] == false) {
            let algorithm = case["algorithm"].as_str().unwrap();
            let model = case["model"].as_str().unwrap();
            let key = case["pin"].as_str().unwrap();
            let size = case["signing_size"].as_u64().unwrap() as usize;
            let backend = MockServer::start().await;
            let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
            let body = format!(r#"{{ "model" : "{model}" }}"#);
            let report = json!({
                "key_mode": "ephemeral",
                "signing_algo": algorithm,
                "model_name": model,
                "encryption_public_key": "11".repeat(1216),
                "signing_public_key": "22".repeat(size),
            });
            Mock::given(method("GET"))
                .and(path("/v1/attestation/report"))
                .and(query_param("signing_algo", algorithm))
                .and(query_param("key_mode", "ephemeral"))
                .respond_with(ResponseTemplate::new(200).set_body_json(report))
                .expect(2)
                .mount(&backend)
                .await;
            Mock::given(method("POST"))
                .and(header("x-model-pub-key", key))
                .and(header("x-signing-algo", algorithm))
                .and(body_string(body.clone()))
                .respond_with(ResponseTemplate::new(200))
                .expect(1)
                .mount(&backend)
                .await;

            let stale = format!("{:.2}{}", key, "00".repeat(64));
            assert!(!provider
                .fleet
                .resolve_ephemeral_route(model, &stale)
                .await
                .unwrap());

            let mut headers = request_headers(key);
            headers.insert("x-signing-algo", algorithm.parse().unwrap());
            headers.insert("x-encryption-version", HeaderValue::from_static("4"));
            let (response, _) = provider
                .fleet
                .send_ephemeral(
                    "/v1/chat/completions",
                    headers,
                    body.into(),
                    Duration::from_secs(2),
                )
                .await
                .unwrap();

            assert_eq!(response.status(), 200);
            backend.verify().await;
        }
    }

    #[tokio::test]
    async fn ephemeral_error_body_is_bounded() {
        let backend = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(400).set_body_string("x".repeat(65537)))
            .mount(&backend)
            .await;
        let response = reqwest::Client::new()
            .get(backend.uri())
            .send()
            .await
            .unwrap();

        assert_eq!(
            bounded_error_body(response).await.unwrap_err(),
            "Error response exceeds size limit"
        );
    }

    #[tokio::test]
    async fn ephemeral_direct_dispatch_uses_completion_read_timeout() {
        let backend = MockServer::start().await;
        // A zero control timeout: a read bounded by it could not wait for the answer below.
        let provider = Provider::new(Config {
            base_url: backend.uri(),
            api_key: None,
            control_timeout_seconds: 0,
            completion_timeout_seconds: 5,
        });
        let fleet = &provider.fleet;
        let key = "ab".repeat(32);
        fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(100)))
            .expect(1)
            .mount(&backend)
            .await;
        Mock::given(method("POST"))
            .and(path("/slow"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(4)))
            .expect(1)
            .mount(&backend)
            .await;

        let (response, _) = fleet
            .send_ephemeral(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        response.bytes().await.unwrap();

        let error = fleet
            .send_ephemeral(
                "/slow",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_millis(500),
            )
            .await
            .unwrap_err();

        assert!(
            matches!(
                error,
                CompletionError::HttpError {
                    status_code: 503,
                    ref message,
                    ..
                } if message == EPHEMERAL_REPLICA_UNAVAILABLE
            ),
            "{error:?}"
        );
        assert_eq!(fleet.ephemeral_route("test-model", &key), Some(None));
        backend.verify().await;
    }

    #[tokio::test]
    async fn ephemeral_connect_failure_rechecks_a_retired_pin_without_dispatching_again() {
        let backend = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&backend)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&backend)
            .await;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_address = listener.local_addr().unwrap();
        drop(listener);

        let mut provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let fleet = std::sync::Arc::get_mut(&mut provider.fleet).unwrap();
        fleet.fallback_client = reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(format!("http://{dead_address}")).unwrap())
            .build()
            .unwrap();
        let key = "ab".repeat(32);
        fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );

        let result = fleet
            .send_ephemeral(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_secs(2),
            )
            .await;

        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 409,
                ..
            })
        ));
        assert!(fleet.ephemeral_route("test-model", &key).is_none());
        backend.verify().await;
    }

    #[tokio::test]
    async fn ephemeral_connect_error_evicts_the_cached_index_client() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let provider = Provider::new(Config::new(
            format!("http://model.mock.test:{}", address.port()),
            None,
            Some(2),
        ));
        let fleet = &provider.fleet;
        let client = reqwest::Client::builder()
            .no_proxy()
            .resolve("model-i0.mock.test", address)
            .build()
            .unwrap();
        fleet.store_backend_count(1);
        *fleet.index_clients[0].lock().unwrap() = Some(crate::VerifiedBackendClient {
            client,
            verbatim_request: crate::VerbatimRequestSupport::Unknown,
        });
        let key = "ab".repeat(32);
        fleet.ephemeral_routes.write().unwrap().insert(
            (Some(0), ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );

        let result = fleet
            .send_ephemeral(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_secs(2),
            )
            .await;

        assert!(result.is_err());
        assert!(fleet.index_clients[0].lock().unwrap().is_none());
        assert!(fleet.ephemeral_route("test-model", &key).is_none());
    }

    #[test]
    fn pq_json_receipt_tracks_the_signer_and_serving_index_until_release() {
        let provider = Provider::new(Config::new("https://example.test".to_string(), None, None));
        let fleet = &provider.fleet;

        for algorithm in ["ml-dsa-65", "ml-dsa-87"] {
            let mut headers = HeaderMap::new();
            headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));
            headers.insert("x-signing-algo", HeaderValue::from_static(algorithm));

            // A missing lookup ID must not discard completed inference output.
            fleet
                .track_ephemeral_receipt(&headers, "", Some(1))
                .unwrap();
            assert!(!fleet.signature_rotation.lock().unwrap().contains_key(""));

            fleet
                .track_ephemeral_receipt(&headers, "result", Some(1))
                .unwrap();

            assert_eq!(fleet.chat_signature_algorithms("result"), &[algorithm]);
            assert_eq!(
                fleet.signature_rotation.lock().unwrap().get("result"),
                Some(&1)
            );

            fleet.unpin_chat("result");

            assert!(!fleet
                .signature_rotation
                .lock()
                .unwrap()
                .contains_key("result"));
            assert!(!fleet
                .ephemeral_receipts
                .lock()
                .unwrap()
                .contains_key("result"));
        }
    }

    #[test]
    fn ephemeral_stream_receipt_uses_only_its_signing_algorithm_until_unpinned() {
        let provider = Provider::new(Config::new("https://example.test".to_string(), None, None));
        let fleet = &provider.fleet;
        fleet
            .pending_ephemeral_receipts
            .lock()
            .unwrap()
            .insert("request-hash".to_string(), ReceiptAlgorithm::Ed25519);

        fleet.pin_chat("request-hash", "chat-id");

        assert_eq!(fleet.chat_signature_algorithms("chat-id"), &["ed25519"]);
        assert_eq!(
            fleet.chat_signature_algorithms("other-chat"),
            &["ecdsa", "ed25519"]
        );

        fleet.unpin_chat("chat-id");

        assert_eq!(
            fleet.chat_signature_algorithms("chat-id"),
            &["ecdsa", "ed25519"]
        );

        fleet
            .pending_ephemeral_receipts
            .lock()
            .unwrap()
            .insert("ecdsa-hash".to_owned(), ReceiptAlgorithm::Ecdsa);
        fleet.pin_chat("ecdsa-hash", "ecdsa-id");

        assert_eq!(fleet.chat_signature_algorithms("ecdsa-id"), &["ecdsa"]);
    }

    #[tokio::test]
    async fn an_attestation_service_outage_does_not_mark_the_pin_stale() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&backend)
            .await;

        let error = provider
            .fleet
            .resolve_ephemeral_route("test-model", &key)
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            CompletionError::HttpError {
                status_code: 503,
                ..
            }
        ));
        backend.verify().await;
    }

    #[tokio::test]
    async fn a_legacy_rejection_marks_the_pin_stale_only_when_discovery_confirms_it() {
        let model = "test-model";
        let key = "ab".repeat(32);
        let live_report = json!({
            "key_mode": "ephemeral",
            "model_name": model,
            "signing_algo": "ed25519",
            "signing_public_key": key,
        });
        let legacy_report = json!({
            "model_name": model,
            "signing_algo": "ed25519",
            "signing_public_key": "cd".repeat(32),
        });
        let cases = [
            (ResponseTemplate::new(404), true),
            (
                ResponseTemplate::new(200).set_body_json(legacy_report),
                true,
            ),
            (
                ResponseTemplate::new(200).set_body_json(&live_report),
                false,
            ),
            (ResponseTemplate::new(503), false),
        ];

        for (discovery, expected_stale) in cases {
            let backend = MockServer::start().await;
            let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
            let fleet = &provider.fleet;
            assert!(fleet.observe_ephemeral_report(
                None,
                live_report.as_object().unwrap(),
                model,
                Some("ed25519"),
            ));
            Mock::given(method("POST"))
                .and(path("/v1/chat/completions"))
                .and(header("x-key-mode", "ephemeral"))
                .and(header("x-model-pub-key", &key))
                .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                    "error": {"type": "bad_request", "message": "Decryption failed"}
                })))
                .expect(1)
                .mount(&backend)
                .await;
            Mock::given(method("GET"))
                .and(path("/v1/attestation/report"))
                .and(query_param("model", model))
                .and(query_param("key_mode", "ephemeral"))
                .and(query_param("signing_algo", "ed25519"))
                .and(query_param("signing_address", &key))
                .respond_with(discovery)
                .expect(1)
                .mount(&backend)
                .await;
            let mut headers = HeaderMap::new();
            headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));
            headers.insert("x-signing-algo", HeaderValue::from_static("ed25519"));
            headers.insert("x-model-pub-key", HeaderValue::from_str(&key).unwrap());
            let body = bytes::Bytes::from(
                serde_json::to_vec(&json!({"model": model, "encrypted_request": "ab"})).unwrap(),
            );

            let error = fleet
                .send_ephemeral(
                    "/v1/chat/completions",
                    headers,
                    body,
                    Duration::from_secs(2),
                )
                .await
                .unwrap_err();

            let CompletionError::HttpError {
                status_code,
                message,
                ..
            } = error
            else {
                panic!("unexpected completion error: {error:?}");
            };
            let expected_error = if expected_stale {
                (409, STALE_MODEL_KEY)
            } else {
                (400, "Decryption failed")
            };
            assert_eq!((status_code, message.as_str()), expected_error);
            if expected_stale {
                assert!(fleet.ephemeral_route("test-model", &key).is_none());
            }
            backend.verify().await;
        }
    }

    #[tokio::test]
    async fn a_new_gateway_discovers_the_pin_and_forwards_only_the_exact_envelope() {
        assert_cold_pin_routes("ed25519", "signing_address", "ab".repeat(32)).await;
        assert_cold_pin_routes("ecdsa", "signing_public_key", "ab".repeat(64)).await;
    }

    async fn assert_cold_pin_routes(algo: &str, filter: &str, key: String) {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let model = "test-model";
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .and(query_param("key_mode", "ephemeral"))
            .and(query_param("signing_algo", algo))
            .and(query_param(filter, &key))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "key_mode": "ephemeral",
                "model_name": model,
                "signing_algo": algo,
                "signing_public_key": key,
            })))
            .expect(1)
            .mount(&backend)
            .await;
        let raw = bytes::Bytes::from_static(
            br#"{ "model": "test-model", "encrypted": "exact request bytes" }"#,
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("x-model-pub-key", &key))
            .and(header("x-key-mode", "ephemeral"))
            .and(header("x-signing-algo", algo))
            .and(body_string(
                r#"{ "model": "test-model", "encrypted": "exact request bytes" }"#,
            ))
            .respond_with(ResponseTemplate::new(409).set_body_json(json!({
                "error": {"code": STALE_MODEL_KEY}
            })))
            .expect(1)
            .mount(&backend)
            .await;
        let mut headers = HeaderMap::new();
        headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));
        headers.insert("x-signing-algo", HeaderValue::from_str(algo).unwrap());
        headers.insert("x-model-pub-key", HeaderValue::from_str(&key).unwrap());

        assert!(provider
            .fleet
            .resolve_ephemeral_route(model, &key)
            .await
            .unwrap());
        let error = provider
            .fleet
            .send_ephemeral("/v1/chat/completions", headers, raw, Duration::from_secs(2))
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            CompletionError::HttpError {
                status_code: 409,
                ..
            }
        ));
        assert!(provider.fleet.ephemeral_route("test-model", &key).is_none());
        backend.verify().await;
    }
    #[tokio::test]
    async fn ephemeral_chat_lease_counts_its_prefix_on_the_pinned_index() {
        let backend = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&backend)
            .await;
        let address = *backend.address();
        let provider = Provider::new(Config::new(
            format!("http://glm.mock.test:{}", address.port()),
            None,
            Some(2),
        ));
        *provider.fleet.index_clients[2].lock().unwrap() = Some(crate::VerifiedBackendClient {
            client: reqwest::Client::builder()
                .resolve("glm-i2.mock.test", address)
                .build()
                .unwrap(),
            verbatim_request: crate::VerbatimRequestSupport::Unknown,
        });
        let key = "ab".repeat(32);
        provider.fleet.ephemeral_routes.write().unwrap().insert(
            (Some(2), ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );
        let messages: Vec<crate::ChatMessage> = vec![serde_json::from_value(
            json!({"role": "user", "content": "synthetic ephemeral prefix"}),
        )
        .unwrap()];
        let route_key = provider.fleet.route_key(&messages);

        let (_response, index, lease) = provider
            .fleet
            .send_ephemeral_tracked(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                DispatchOptions {
                    timeout: Duration::from_secs(2),
                    streaming: false,
                    messages: Some(&messages),
                },
            )
            .await
            .unwrap();

        assert_eq!(index, Some(2));
        assert_eq!(provider.fleet.prefix_load(route_key, 2), 1);
        drop(lease);
        assert_eq!(provider.fleet.prefix_load(route_key, 2), 0);
        backend.verify().await;
    }

    #[tokio::test]
    async fn ephemeral_stream_body_outlives_header_timeout() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            assert!(socket.read(&mut request).await.unwrap() > 0);
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\na")
                .await
                .unwrap();
            // sleep: the body has to arrive after the 100 ms header timeout.
            tokio::time::sleep(Duration::from_millis(300)).await;
            socket.write_all(b"b").await.unwrap();
        });
        let provider = Provider::new(Config::new(format!("http://{address}"), None, Some(2)));
        let key = "ab".repeat(32);
        provider.fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );

        let (response, _, _) = provider
            .fleet
            .send_ephemeral_tracked(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                DispatchOptions {
                    timeout: Duration::from_millis(100),
                    streaming: true,
                    messages: None,
                },
            )
            .await
            .unwrap();

        assert_eq!(response.bytes().await.unwrap().as_ref(), b"ab");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn ephemeral_lookups_coalesce_and_cache_confirmed_absence() {
        for present in [true, false] {
            let backend = MockServer::start().await;
            let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
            let key = "ab".repeat(32);
            let response = if present {
                ResponseTemplate::new(200).set_body_json(json!({"key_mode":"ephemeral", "model_name":"test-model", "signing_algo":"ed25519", "signing_public_key":key}))
            } else {
                ResponseTemplate::new(404)
            };
            Mock::given(method("GET"))
                .and(path("/v1/attestation/report"))
                .respond_with(response.set_delay(Duration::from_millis(30)))
                .expect(1)
                .mount(&backend)
                .await;

            let results = futures_util::future::join_all(
                (0..8).map(|_| provider.fleet.resolve_ephemeral_route("test-model", &key)),
            )
            .await;

            for result in results {
                assert_eq!(result.unwrap(), present);
            }
            backend.verify().await;
        }
    }

    #[tokio::test]
    async fn ordinary_client_errors_do_not_refresh_attestations() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        provider.fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_json(json!({"error":{"message":"Invalid parameter", "code":null}})),
            )
            .expect(1)
            .mount(&backend)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&backend)
            .await;

        let result = provider
            .fleet
            .send_ephemeral(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                Duration::from_secs(2),
            )
            .await;

        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 400,
                ..
            })
        ));
        assert_eq!(
            provider.fleet.ephemeral_route("test-model", &key),
            Some(None)
        );
        backend.verify().await;
    }

    #[tokio::test]
    async fn distinct_cold_pins_both_resolve() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key_a = "ab".repeat(32);
        let key_b = "cd".repeat(32);

        for (key, delay) in [
            (&key_a, Duration::from_millis(500)),
            (&key_b, Duration::ZERO),
        ] {
            Mock::given(method("GET"))
                .and(query_param("signing_address", key))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({
                            "key_mode": "ephemeral",
                            "model_name": "test-model",
                            "signing_algo": "ed25519",
                            "signing_public_key": key,
                        }))
                        .set_delay(delay),
                )
                .expect(1)
                .mount(&backend)
                .await;
        }

        let (first, second) = tokio::join!(
            provider.fleet.resolve_ephemeral_route("test-model", &key_a),
            tokio::time::timeout(
                Duration::from_millis(250),
                provider.fleet.resolve_ephemeral_route("test-model", &key_b)
            ),
        );

        assert!(first.unwrap());
        assert!(second.unwrap().unwrap());
        backend.verify().await;
    }
    #[tokio::test]
    async fn unavailable_lookups_coalesce_and_reuse_the_short_cache() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503).set_delay(Duration::from_millis(30)))
            .expect(1)
            .mount(&backend)
            .await;

        let results = futures_util::future::join_all(
            (0..8).map(|_| provider.fleet.lookup_ephemeral_key("test-model", &key)),
        )
        .await;

        assert!(results.into_iter().all(|result| result.is_err()));
        assert!(provider
            .fleet
            .lookup_ephemeral_key("test-model", &key)
            .await
            .is_err());
        backend.verify().await;
    }
    #[tokio::test]
    async fn cold_lookup_capacity_is_untagged_and_does_not_cache_rejection() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        let permits = provider
            .fleet
            .ephemeral_lookup_slots
            .acquire_many(4)
            .await
            .unwrap();
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&backend)
            .await;

        let error = provider
            .fleet
            .resolve_ephemeral_route("test-model", &key)
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            CompletionError::HttpError {
                status_code: 503,
                message,
                ..
            } if message != EPHEMERAL_REPLICA_UNAVAILABLE
        ));
        assert!(backend.received_requests().await.unwrap().is_empty());

        drop(permits);

        assert!(!provider
            .fleet
            .resolve_ephemeral_route("test-model", &key)
            .await
            .unwrap());
        backend.verify().await;
    }

    #[tokio::test]
    async fn ephemeral_replica_http_failures_return_recovery_signal_without_replay() {
        for status in [429, 502, 503, 504] {
            let backend = MockServer::start().await;
            let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
            let key = "ab".repeat(32);
            provider.fleet.ephemeral_routes.write().unwrap().insert(
                (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
                key.clone(),
            );
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(status))
                .expect(1)
                .mount(&backend)
                .await;

            let error = provider
                .fleet
                .send_ephemeral(
                    "/v1/chat/completions",
                    request_headers(&key),
                    bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                    Duration::from_secs(2),
                )
                .await
                .unwrap_err();

            let expected_status = if status == 429 { 429 } else { 503 };
            assert!(matches!(
                error,
                CompletionError::HttpError {
                    status_code,
                    message,
                    ..
                } if status_code == expected_status && message == EPHEMERAL_REPLICA_UNAVAILABLE
            ));
            backend.verify().await;
        }
    }

    #[tokio::test]
    async fn ephemeral_unreachable_pin_returns_recovery_signal_on_warm_and_cold_requests() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let mut provider = Provider::new(Config::new(format!("http://{address}"), None, Some(1)));
        let fleet = std::sync::Arc::get_mut(&mut provider.fleet).unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        fleet.client = client.clone();
        fleet.fallback_client = client;
        let key = "ab".repeat(32);
        provider.fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );

        for _ in 0..2 {
            let error = provider
                .fleet
                .send_ephemeral(
                    "/v1/chat/completions",
                    request_headers(&key),
                    bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                    Duration::from_secs(1),
                )
                .await
                .unwrap_err();

            assert!(matches!(
                error,
                CompletionError::HttpError {
                    status_code: 503,
                    message,
                    ..
                } if message == EPHEMERAL_REPLICA_UNAVAILABLE
            ));
            assert!(provider.fleet.ephemeral_route("test-model", &key).is_none());
        }
    }

    #[tokio::test]
    async fn ephemeral_stream_header_timeout_returns_recovery_signal() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        provider.fleet.ephemeral_routes.write().unwrap().insert(
            (None, ReceiptAlgorithm::Ed25519, "test-model".into()),
            key.clone(),
        );
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(1)))
            .expect(1)
            .mount(&backend)
            .await;

        let result = provider
            .fleet
            .send_ephemeral_tracked(
                "/v1/chat/completions",
                request_headers(&key),
                bytes::Bytes::from_static(br#"{"model":"test-model"}"#),
                DispatchOptions {
                    timeout: Duration::from_millis(100),
                    streaming: true,
                    messages: None,
                },
            )
            .await;

        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 503,
                message,
                ..
            }) if message == EPHEMERAL_REPLICA_UNAVAILABLE
        ));
        backend.verify().await;
    }

    #[tokio::test]
    async fn canceled_lookup_releases_waiters_and_caches_unavailability() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503).set_delay(Duration::from_secs(1)))
            .expect(1)
            .mount(&backend)
            .await;

        let result = tokio::time::timeout(
            Duration::from_millis(50),
            provider.fleet.resolve_ephemeral_route("test-model", &key),
        )
        .await;
        assert!(result.is_err());
        let next = tokio::time::timeout(
            Duration::from_millis(100),
            provider.fleet.lookup_ephemeral_key("test-model", &key),
        )
        .await;

        assert!(next.unwrap().is_err());
        backend.verify().await;
    }
}
