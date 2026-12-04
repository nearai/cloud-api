use super::{attestation::ReportQuery, fleet::Fleet};
use crate::retry_admission::RequestAdmissionExt;
use crate::{AttestationError, CompletionError};
use reqwest::{header::HeaderMap, Response};
use std::time::Duration;

pub const STALE_MODEL_KEY: &str = "stale_model_key";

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
    ) -> bool {
        if report.get("key_mode").and_then(|v| v.as_str()) != Some("ephemeral")
            || report.get("model_name").and_then(|v| v.as_str()) != Some(model)
            || report.get("signing_algo").and_then(|v| v.as_str()) != Some("ed25519")
        {
            return false;
        }
        let Some(key) = report.get("signing_public_key").and_then(|v| v.as_str()) else {
            return false;
        };
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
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
        let query = ReportQuery::ephemeral_lookup(model.to_owned(), key.to_owned());
        match self.collect_attestation_reports(query).await {
            Ok(_) => Ok(self.ephemeral_route(key).is_some()),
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
            .map(str::to_owned);
        let index = pinned
            .as_deref()
            .and_then(|key| self.ephemeral_route(key))
            .ok_or_else(stale_model_key)?;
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
            .body(body)
            .timeout(timeout)
            .send_with_admission()
            .await
            .map_err(|error| CompletionError::CompletionError(error.without_url().to_string()))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            if status.as_u16() == 409
                && crate::extract_error_code(&body).as_deref() == Some(STALE_MODEL_KEY)
            {
                if let Some(key) = pinned {
                    self.ephemeral_routes
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain(|observed_index, observed| {
                            *observed_index != index || !observed.eq_ignore_ascii_case(&key)
                        });
                }
                return Err(stale_model_key());
            }
            return Err(super::classify_upstream_http_error(status.as_u16(), &body));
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

        assert!(fleet.observe_ephemeral_report(Some(3), &report, "test-model"));
        assert!(fleet.observe_ephemeral_report(Some(0), &report, "test-model"));

        assert_eq!(fleet.ephemeral_route(&key), Some(Some(0)));
        assert_eq!(fleet.ephemeral_routes.read().unwrap().len(), 1);

        fleet.store_backend_count(2);

        assert!(fleet.ephemeral_route(&key).is_none());
    }

    #[test]
    fn ephemeral_stream_receipt_uses_only_ed25519_until_unpinned() {
        let provider = Provider::new(Config::new("https://example.test".to_string(), None, None));
        let fleet = &provider.fleet;
        fleet
            .pending_ephemeral_receipts
            .lock()
            .unwrap()
            .insert("request-hash".to_string());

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
    async fn a_new_gateway_discovers_the_pin_and_forwards_only_the_exact_envelope() {
        let backend = MockServer::start().await;
        let provider = Provider::new(Config::new(backend.uri(), None, Some(2)));
        let key = "ab".repeat(32);
        let model = "test-model";
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .and(query_param("key_mode", "ephemeral"))
            .and(query_param("signing_address", &key))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "key_mode": "ephemeral",
                "model_name": model,
                "signing_algo": "ed25519",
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
            .and(body_string("exact request bytes"))
            .respond_with(ResponseTemplate::new(409).set_body_json(json!({
                "error": {"code": STALE_MODEL_KEY}
            })))
            .expect(1)
            .mount(&backend)
            .await;
        let mut headers = HeaderMap::new();
        headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));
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
