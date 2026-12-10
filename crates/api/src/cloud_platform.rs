//! Cloud-platform wiring. `CLOUD_PLATFORM_URL` and `CLOUD_PLATFORM_API_KEY_FILE` are
//! required: the catalog, the chat-signature read, the key and credit decision and
//! `/v1/check_api_key` are served by the cloud-platform adapters. A chat-signature
//! read that cloud-platform cannot answer fails (see `cp_client::signature`).

use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use cp_client::{ApiKeyVerdicts, CpClient, CpClientConfig, Verdict};
use services::metrics::MetricsServiceTrait;

use crate::models::ErrorResponse;

/// The configured cloud-platform client and the tuning it was built with.
pub struct CloudPlatform {
    pub client: Arc<CpClient>,
    pub catalog_ttl: Duration,
    pub catalog_max_stale: Duration,
    pub check_api_key_ttl: Duration,
    /// How the runtime configuration is first loaded and polled.
    pub runtime_config: cp_client::RuntimeConfigOptions,
}

/// Builds the client from the connection settings. Errors name the setting,
/// never its value.
pub fn build(
    config: &CpClientConfig,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> anyhow::Result<CloudPlatform> {
    let client = CpClient::from_config(config, Some(metrics))?;
    Ok(CloudPlatform {
        client: Arc::new(client),
        catalog_ttl: config.catalog_ttl,
        catalog_max_stale: config.catalog_max_stale,
        check_api_key_ttl: config.check_api_key_ttl,
        runtime_config: cp_client::RuntimeConfigOptions::default(),
    })
}

enum BearerError {
    Missing,
    Malformed,
}

/// The bearer token of the `Authorization` header.
fn bearer_token(headers: &HeaderMap) -> Result<&str, BearerError> {
    let value = headers
        .get(AUTHORIZATION)
        .ok_or(BearerError::Missing)?
        .to_str()
        .map_err(|_| BearerError::Malformed)?;
    value.strip_prefix("Bearer ").ok_or(BearerError::Malformed)
}

fn unauthorized(error: BearerError) -> Response {
    let (message, code) = match error {
        BearerError::Missing => ("Missing authorization header", "missing_auth_header"),
        BearerError::Malformed => ("Invalid authorization header format", "invalid_auth_header"),
    };
    (
        StatusCode::UNAUTHORIZED,
        Json(ErrorResponse::new(message.to_string(), code.to_string())),
    )
        .into_response()
}

fn verdict_response(verdict: Verdict) -> Response {
    (
        verdict.status,
        [(CONTENT_TYPE, "application/json")],
        verdict.body,
    )
        .into_response()
}

/// The answer to a key that is not even well formed, the same 401 the key middleware gives.
fn malformed_key() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(ErrorResponse::new(
            "Invalid or expired API key".to_string(),
            "invalid_api_key".to_string(),
        )),
    )
        .into_response()
}

/// Check API key validity
///
/// Answers with cloud-platform's verdict on the provided API key (via Bearer token)
/// and the organization's credit. An outage with no fresh verdict, or too many key
/// checks in flight, is a 503, never a 401.
///
/// This endpoint is designed for external model gateways to authenticate user
/// requests before forwarding to inference engines. It is not subject to the
/// per-key request rate limit of the inference endpoints, so a gateway can call it
/// once per request; admission control is the gateway's job.
///
/// A key that fails the format check (`sk-` and 35 characters,
/// `services::common::is_valid_api_key_format`) is refused here without a call.
#[utoipa::path(
    post,
    path = "/v1/check_api_key",
    tag = "Gateway",
    responses(
        (status = 200, description = "API key is valid and has sufficient credits", body = crate::routes::gateway::CheckApiKeyResponse),
        (status = 401, description = "Invalid or missing API key", body = ErrorResponse),
        (status = 402, description = "Insufficient credits or spend limit exceeded", body = ErrorResponse),
        (status = 503, description = "The key cannot be verified right now", body = ErrorResponse)
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn check_api_key_from_cloud_platform(
    State(verdicts): State<Arc<ApiKeyVerdicts>>,
    headers: HeaderMap,
) -> Response {
    let bearer = match bearer_token(&headers) {
        Ok(bearer) => bearer,
        Err(error) => return unauthorized(error),
    };
    if !services::common::is_valid_api_key_format(bearer) {
        return malformed_key();
    }
    match verdicts.check(bearer).await {
        Ok(verdict) => verdict_response(verdict),
        Err(error) => {
            tracing::warn!(
                error_kind = error.kind(),
                "cloud-platform key check unavailable"
            );
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse::new(
                    "Key verification is temporarily unavailable".to_string(),
                    "service_unavailable".to_string(),
                )),
            )
                .into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use axum::routing::post;
    use axum::Router;
    use services::metrics::capturing::CapturingMetricsService;
    use tower::ServiceExt;
    use wiremock::matchers::{any, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn metrics() -> Arc<dyn MetricsServiceTrait> {
        Arc::new(CapturingMetricsService::new())
    }

    #[test]
    fn an_unreadable_key_file_fails_naming_the_setting_only() {
        let config = CpClientConfig::from_lookup(|name| match name {
            "CLOUD_PLATFORM_URL" => Some("http://127.0.0.1:9".to_string()),
            "CLOUD_PLATFORM_API_KEY_FILE" => Some("/nonexistent/cp-key".to_string()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let error = format!("{:#}", build(&config, metrics()).err().unwrap());
        assert!(error.contains("CLOUD_PLATFORM_API_KEY_FILE"), "{error}");
        assert!(!error.contains("/nonexistent"), "{error}");
    }

    fn cp_client(server: &MockServer) -> Arc<CpClient> {
        Arc::new(
            CpClient::new(
                &server.uri(),
                Some("sk-service".to_string()),
                &CpClientConfig::default(),
                None,
            )
            .unwrap(),
        )
    }

    fn on_router(server: &MockServer) -> Router {
        let verdicts = Arc::new(ApiKeyVerdicts::new(
            cp_client(server),
            Duration::from_secs(60),
        ));
        Router::new()
            .route("/check_api_key", post(check_api_key_from_cloud_platform))
            .with_state(verdicts)
    }

    async fn call(router: Router, bearer: Option<&str>) -> (StatusCode, Vec<u8>) {
        let mut builder = HttpRequest::builder().method("POST").uri("/check_api_key");
        if let Some(bearer) = bearer {
            builder = builder.header("authorization", format!("Bearer {bearer}"));
        }
        let response = router
            .oneshot(builder.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, body.to_vec())
    }

    const VALID: &str =
        r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k"}"#;

    /// Well formed: `sk-` and 32 more characters.
    const CALLER: &str = "sk-0123456789abcdef0123456789abcdef";
    const OTHER: &str = "sk-fedcba9876543210fedcba9876543210";

    #[tokio::test]
    async fn refuses_a_missing_key_without_calling_cloud_platform() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        let (status, body) = call(on_router(&server), None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "missing_auth_header");
    }

    #[tokio::test]
    async fn forwards_the_verdict_body_byte_for_byte() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .respond_with(ResponseTemplate::new(200).set_body_string(VALID))
            .expect(1)
            .mount(&server)
            .await;
        let (status, body) = call(on_router(&server), Some(CALLER)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, VALID.as_bytes());
    }

    #[tokio::test]
    async fn answers_503_not_401_when_cloud_platform_is_down() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let (status, _) = call(on_router(&server), Some(OTHER)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn refuses_a_malformed_key_without_calling_cloud_platform() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(VALID))
            .expect(0)
            .mount(&server)
            .await;
        assert!(services::common::is_valid_api_key_format(CALLER));
        for malformed in [
            "sk-short",
            "pk-0123456789abcdef0123456789abcdef",
            &format!("{CALLER}0"),
        ] {
            let (status, body) = call(on_router(&server), Some(malformed)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{malformed}");
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["type"], "invalid_api_key");
            assert_eq!(body["error"]["message"], "Invalid or expired API key");
        }
    }
}
