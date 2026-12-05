use super::{attestation::ReportQuery, fleet::Fleet};
use crate::retry_admission::RequestAdmissionExt;
use crate::{AttestationError, CompletionError};
use reqwest::{header::HeaderMap, Response};
use std::time::Duration;

pub const STALE_MODEL_KEY: &str = "stale_model_key";

#[derive(serde::Deserialize)]
struct EphemeralRequestModel {
    model: String,
}

#[derive(Clone, Copy)]
pub(super) enum ReceiptAlgorithm {
    Ed25519,
    Ecdsa,
}

impl ReceiptAlgorithm {
    pub(super) fn from_headers(headers: &HeaderMap) -> Result<Self, CompletionError> {
        match headers
            .get("x-signing-algo")
            .and_then(|value| value.to_str().ok())
        {
            Some(algo) if algo.eq_ignore_ascii_case("ed25519") => Ok(Self::Ed25519),
            Some(algo) if algo.eq_ignore_ascii_case("ecdsa") => Ok(Self::Ecdsa),
            _ => Err(CompletionError::CompletionError(
                "Missing ephemeral signing algorithm".into(),
            )),
        }
    }

    pub(super) fn as_slice(self) -> &'static [&'static str] {
        match self {
            Self::Ed25519 => &["ed25519"],
            Self::Ecdsa => &["ecdsa"],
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

impl Fleet {
    pub(super) fn observe_ephemeral_report(
        &self,
        index: Option<usize>,
        report: &serde_json::Map<String, serde_json::Value>,
        model: &str,
        requested_algo: Option<&str>,
    ) -> bool {
        let length = match requested_algo {
            Some("ed25519") => 64,
            Some("ecdsa") => 128,
            _ => return false,
        };
        if report.get("key_mode").and_then(|v| v.as_str()) != Some("ephemeral")
            || report.get("model_name").and_then(|v| v.as_str()) != Some(model)
            || report.get("signing_algo").and_then(|v| v.as_str()) != requested_algo
        {
            return false;
        }
        let Some(key) = report.get("signing_public_key").and_then(|v| v.as_str()) else {
            return false;
        };
        if key.len() != length || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }

        let mut routes = self
            .ephemeral_routes
            .write()
            .unwrap_or_else(|e| e.into_inner());
        routes.retain(|_, observed| !observed.eq_ignore_ascii_case(key));
        routes.insert(index, key.to_ascii_lowercase());
        true
    }

    fn ephemeral_route(&self, key: &str) -> Option<Option<usize>> {
        let routes = self
            .ephemeral_routes
            .read()
            .unwrap_or_else(|e| e.into_inner());
        routes
            .iter()
            .find_map(|(index, observed)| observed.eq_ignore_ascii_case(key).then_some(*index))
    }

    pub(super) async fn resolve_ephemeral_route(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        if self.ephemeral_route(key).is_some() {
            return Ok(true);
        }

        // A completion can arrive at a different Gateway process than the
        // attestation request. Get the route using a signer-filtered lookup.
        self.lookup_ephemeral_key(model, key).await
    }

    async fn lookup_ephemeral_key(&self, model: &str, key: &str) -> Result<bool, CompletionError> {
        let query = ReportQuery::ephemeral_lookup(model.to_owned(), key);
        match self.collect_attestation_reports(query).await {
            Ok(reports) => Ok(reports.iter().any(|report| {
                report
                    .get("signing_public_key")
                    .and_then(|value| value.as_str())
                    .is_some_and(|observed| observed.eq_ignore_ascii_case(key))
            })),
            Err(
                AttestationError::SigningAddressNotFound(_) | AttestationError::ProviderNotFound(_),
            ) => Ok(false),
            Err(_) => Err(CompletionError::HttpError {
                status_code: 503,
                message: "Ephemeral model key routing is temporarily unavailable".to_string(),
                is_external: false,
            }),
        }
    }

    pub(super) async fn send_ephemeral(
        &self,
        path: &str,
        headers: HeaderMap,
        body: bytes::Bytes,
        timeout: Duration,
    ) -> Result<(Response, Option<usize>), CompletionError> {
        let pinned = headers
            .get("x-model-pub-key")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(stale_model_key)?
            .to_owned();
        let index = self.ephemeral_route(&pinned).ok_or_else(stale_model_key)?;
        let (client, url) = match index {
            Some(index) => {
                let url = self
                    .rotation_url(index as u64, path)
                    .ok_or_else(stale_model_key)?;
                (self.get_or_verify_index_client(index).await?.client, url)
            }
            None => (
                self.client.clone(),
                format!("{}{}", self.config.base_url, path),
            ),
        };

        // Only one dispatch. The serving proxy also checks the key before
        // decryption in case index membership changed since discovery.
        let response = client
            .post(url)
            .headers(headers)
            .body(body.clone())
            .timeout(timeout)
            .send_with_admission()
            .await
            .map_err(|error| CompletionError::CompletionError(error.without_url().to_string()))?;
        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            let error_code = crate::extract_error_code(&error_body);
            let stale = match (status.as_u16(), error_code.as_deref()) {
                (409, Some(STALE_MODEL_KEY)) => true,
                // Older v4 proxies can reject the payload with an untyped
                // 400. Verify the pin with a fresh lookup before evicting it.
                (400, None) => match serde_json::from_slice::<EphemeralRequestModel>(&body) {
                    Ok(request) => {
                        matches!(
                            self.lookup_ephemeral_key(&request.model, &pinned).await,
                            Ok(false)
                        )
                    }
                    Err(_) => false,
                },
                _ => false,
            };
            if stale {
                self.ephemeral_routes
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|observed_index, observed| {
                        *observed_index != index || !observed.eq_ignore_ascii_case(&pinned)
                    });
                return Err(stale_model_key());
            }
            return Err(super::classify_upstream_http_error(
                status.as_u16(),
                &error_body,
            ));
        }

        Ok((response, index))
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

        assert_eq!(fleet.ephemeral_route(&key), Some(Some(0)));
        assert_eq!(fleet.ephemeral_routes.read().unwrap().len(), 1);

        fleet.store_backend_count(2);

        assert!(fleet.ephemeral_route(&key).is_none());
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
            assert_eq!(fleet.ephemeral_route(&key).is_none(), expected_stale);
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
        let raw = bytes::Bytes::from_static(b"exact request bytes");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("x-model-pub-key", &key))
            .and(header("x-key-mode", "ephemeral"))
            .and(header("x-signing-algo", algo))
            .and(body_string("exact request bytes"))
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
        assert!(provider.fleet.ephemeral_route(&key).is_none());
        backend.verify().await;
    }
}
