//! Platform service pricing and usage (web search) through the platform API.
//!
//! Serves `ServiceUsageServiceTrait`. Both routes answer only for the caller's
//! own API key, so each call forwards the key in scope for the request
//! ([`current_caller_credential`]); without one the call fails. The key is
//! never logged and never part of any `Debug` output.
//!
//! The price is read before the tool runs (`GET /v1/internal/service-pricing/{name}`,
//! a 404 meaning no active service) and the usage is recorded after it
//! (`POST /v1/internal/service-usage`). The usage call carries the
//! `inference_id` of the search, and the platform records one row per
//! organization and `inference_id`, so a repeated call is harmless. That is
//! why a usage call that timed out, could not connect or got a 5xx is sent
//! once more with the same body. A 4xx is never retried.

use std::sync::Arc;

use async_trait::async_trait;
use reqwest::{Method, StatusCode};
use serde::Deserialize;
use services::service_usage::ports::{
    RecordServiceUsageWithPricingParams, ServiceUsageServiceTrait,
};
use services::service_usage::ServiceUsageError;
use uuid::Uuid;

use super::client::{current_caller_credential, CallType, CpClient, CpError, Credential};

/// Usage calls sent for one record: the first and at most one more.
const MAX_USAGE_ATTEMPTS: usize = 2;

/// The platform's answer for an active service. Unknown fields are ignored.
#[derive(Deserialize)]
struct PricingDto {
    service_id: Uuid,
    cost_per_unit: i64,
}

pub struct PlatformServiceUsage {
    client: Arc<CpClient>,
}

impl std::fmt::Debug for PlatformServiceUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlatformServiceUsage")
            .finish_non_exhaustive()
    }
}

impl PlatformServiceUsage {
    pub fn new(client: Arc<CpClient>) -> Self {
        Self { client }
    }

    async fn pricing(&self, service_name: &str) -> Result<Option<(Uuid, i64)>, CpError> {
        let token = current_caller_credential().ok_or(CpError::NoCallerCredential)?;
        let response = self
            .client
            .send(
                CallType::ServicePricingRead,
                Method::GET,
                &["v1", "internal", "service-pricing", service_name],
                &[],
                Credential::Caller(&token),
                None,
            )
            .await?;
        match response.status {
            StatusCode::OK => {
                let pricing: PricingDto = response.json()?;
                Ok(Some((pricing.service_id, pricing.cost_per_unit)))
            }
            StatusCode::NOT_FOUND => Ok(None),
            status => Err(CpError::Status(status)),
        }
    }

    /// Whether the usage call may be sent again: it never reached an answer
    /// (timeout, connection failure) or the platform failed (5xx).
    fn retryable(error: &CpError) -> bool {
        match error {
            CpError::Timeout | CpError::Transport => true,
            CpError::Status(status) => status.is_server_error(),
            _ => false,
        }
    }

    async fn record(&self, params: &RecordServiceUsageWithPricingParams) -> Result<(), CpError> {
        let token = current_caller_credential().ok_or(CpError::NoCallerCredential)?;
        let body = serde_json::json!({
            "service_id": params.service_id,
            "cost_per_unit": params.cost_per_unit,
            "quantity": params.quantity,
            "inference_id": params.inference_id,
        });
        let mut attempt = 1;
        loop {
            let result = self
                .client
                .send(
                    CallType::ServiceUsage,
                    Method::POST,
                    &["v1", "internal", "service-usage"],
                    &[],
                    Credential::Caller(&token),
                    Some(&body),
                )
                .await;
            let error = match result {
                Ok(response) if response.status.is_success() => return Ok(()),
                Ok(response) => CpError::Status(response.status),
                Err(error) => error,
            };
            // Without an `inference_id` a repeat could be recorded twice.
            if attempt < MAX_USAGE_ATTEMPTS
                && params.inference_id.is_some()
                && Self::retryable(&error)
            {
                attempt += 1;
                continue;
            }
            return Err(error);
        }
    }
}

#[async_trait]
impl ServiceUsageServiceTrait for PlatformServiceUsage {
    async fn get_active_service_pricing(
        &self,
        service_name: &str,
    ) -> anyhow::Result<Option<(Uuid, i64)>> {
        self.pricing(service_name).await.map_err(|error| {
            tracing::warn!(kind = error.kind(), "service pricing read failed");
            anyhow::anyhow!("service pricing read failed: {}", error.kind())
        })
    }

    async fn record_service_usage_with_pricing(
        &self,
        params: &RecordServiceUsageWithPricingParams,
    ) -> Result<(), ServiceUsageError> {
        self.record(params).await.map_err(|error| {
            tracing::warn!(kind = error.kind(), "service usage record failed");
            match error {
                // The platform refuses an unknown service or an overflowing cost with a 400.
                CpError::Status(StatusCode::BAD_REQUEST) => {
                    ServiceUsageError::ServiceNotFound(params.service_id.to_string())
                }
                other => ServiceUsageError::InternalError(other.kind().to_string()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::client::tests::{client, test_config};
    use super::super::client::with_caller_credential;
    use super::*;
    use std::time::Duration;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const BEARER: &str = "sk-caller-secret";

    fn adapter(server: &MockServer) -> PlatformServiceUsage {
        PlatformServiceUsage::new(Arc::new(client(server)))
    }

    fn params(inference_id: Option<Uuid>) -> RecordServiceUsageWithPricingParams {
        RecordServiceUsageWithPricingParams {
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            service_id: Uuid::new_v4(),
            cost_per_unit: 7,
            quantity: 1,
            inference_id,
        }
    }

    async fn as_caller<F: std::future::Future>(fut: F) -> F::Output {
        with_caller_credential(BEARER.to_string(), fut).await
    }

    #[tokio::test]
    async fn pricing_found_is_the_service_id_and_cost() {
        let server = MockServer::start().await;
        let service_id = Uuid::new_v4();
        Mock::given(method("GET"))
            .and(path("/v1/internal/service-pricing/web_search"))
            .and(header("authorization", format!("Bearer {BEARER}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "service_id": service_id, "cost_per_unit": 42, "something_new": true
            })))
            .expect(1)
            .mount(&server)
            .await;
        let got = as_caller(adapter(&server).get_active_service_pricing("web_search"))
            .await
            .unwrap();
        assert_eq!(got, Some((service_id, 42)));
    }

    #[tokio::test]
    async fn pricing_not_found_is_none() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(404))
            .expect(1)
            .mount(&server)
            .await;
        let got = as_caller(adapter(&server).get_active_service_pricing("web_search"))
            .await
            .unwrap();
        assert_eq!(got, None);
    }

    #[tokio::test]
    async fn pricing_failure_is_an_error_not_none() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let got = as_caller(adapter(&server).get_active_service_pricing("web_search")).await;
        assert!(got.is_err());
    }

    #[tokio::test]
    async fn usage_204_is_recorded_with_the_callers_bearer_and_the_body() {
        let server = MockServer::start().await;
        let inference_id = Uuid::new_v4();
        let wanted = params(Some(inference_id));
        Mock::given(method("POST"))
            .and(path("/v1/internal/service-usage"))
            .and(header("authorization", format!("Bearer {BEARER}").as_str()))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        as_caller(adapter(&server).record_service_usage_with_pricing(&wanted))
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "service_id": wanted.service_id,
                "cost_per_unit": 7,
                "quantity": 1,
                "inference_id": inference_id,
            })
        );
    }

    #[tokio::test]
    async fn usage_400_is_service_not_found_and_not_retried() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400))
            .expect(1)
            .mount(&server)
            .await;
        let got = as_caller(
            adapter(&server).record_service_usage_with_pricing(&params(Some(Uuid::new_v4()))),
        )
        .await;
        assert!(matches!(got, Err(ServiceUsageError::ServiceNotFound(_))));
    }

    #[tokio::test]
    async fn usage_401_is_an_internal_error_and_not_retried() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(401))
            .expect(1)
            .mount(&server)
            .await;
        let got = as_caller(
            adapter(&server).record_service_usage_with_pricing(&params(Some(Uuid::new_v4()))),
        )
        .await;
        assert!(matches!(got, Err(ServiceUsageError::InternalError(_))));
    }

    #[tokio::test]
    async fn usage_5xx_then_204_retries_once_with_the_same_inference_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        let inference_id = Uuid::new_v4();
        as_caller(adapter(&server).record_service_usage_with_pricing(&params(Some(inference_id))))
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        let ids: Vec<serde_json::Value> = requests
            .iter()
            .map(|r| {
                serde_json::from_slice::<serde_json::Value>(&r.body).unwrap()["inference_id"]
                    .clone()
            })
            .collect();
        assert_eq!(ids[0], serde_json::json!(inference_id));
        assert_eq!(ids[0], ids[1]);
    }

    #[tokio::test]
    async fn usage_5xx_twice_is_an_error_after_two_calls() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(2)
            .mount(&server)
            .await;
        let got = as_caller(
            adapter(&server).record_service_usage_with_pricing(&params(Some(Uuid::new_v4()))),
        )
        .await;
        assert!(matches!(got, Err(ServiceUsageError::InternalError(_))));
    }

    #[tokio::test]
    async fn usage_timeout_is_retried_once_then_fails() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(204).set_delay(Duration::from_secs(2)))
            .expect(2)
            .mount(&server)
            .await;
        let config = super::super::config::CpClientConfig {
            write_timeout: Duration::from_millis(100),
            ..test_config()
        };
        let client =
            CpClient::new(&server.uri(), Some("sk-service".to_string()), &config, None).unwrap();
        let got = as_caller(
            PlatformServiceUsage::new(Arc::new(client))
                .record_service_usage_with_pricing(&params(Some(Uuid::new_v4()))),
        )
        .await;
        assert!(matches!(got, Err(ServiceUsageError::InternalError(_))));
    }

    #[tokio::test]
    async fn without_a_caller_key_nothing_is_sent() {
        let server = MockServer::start().await;
        Mock::given(wiremock::matchers::any())
            .respond_with(ResponseTemplate::new(204))
            .expect(0)
            .mount(&server)
            .await;
        let adapter = adapter(&server);
        assert!(adapter
            .get_active_service_pricing("web_search")
            .await
            .is_err());
        assert!(adapter
            .record_service_usage_with_pricing(&params(Some(Uuid::new_v4())))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn the_bearer_is_in_no_debug_or_error_text() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let adapter = adapter(&server);
        let usage =
            as_caller(adapter.record_service_usage_with_pricing(&params(Some(Uuid::new_v4()))))
                .await
                .unwrap_err();
        let pricing = as_caller(adapter.get_active_service_pricing("web_search"))
            .await
            .unwrap_err();
        for text in [
            format!("{adapter:?}"),
            format!("{usage:?} {usage}"),
            format!("{pricing:?} {pricing}"),
        ] {
            assert!(!text.contains(BEARER), "{text}");
        }
    }
}
