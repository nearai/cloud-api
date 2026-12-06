use crate::{models::ErrorResponse, routes::api::AppState};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Json as ResponseJson,
};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use utoipa::ToSchema;
use uuid::Uuid;

type UsageError = (StatusCode, ResponseJson<ErrorResponse>);

// ============================================
// Usage recording response
// ============================================

/// Usage-recording response body — tagged union matching the request type.
/// Returned by `POST /v1/internal/usage`. All costs use fixed scale of 9
/// (nano-dollars) and USD currency.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RecordUsageResponse {
    /// Response for token-based chat completion usage
    ChatCompletion {
        /// Unique ID of the recorded usage entry
        id: String,
        /// Model name
        model: String,
        /// Input tokens recorded
        input_tokens: i32,
        /// Output tokens recorded
        output_tokens: i32,
        /// Total tokens (input + output)
        total_tokens: i32,
        /// Number of prompt tokens that were cache hits (subset of input_tokens)
        cache_read_tokens: i32,
        /// Number of prompt tokens written to provider cache (subset of input_tokens)
        cache_write_tokens: i32,
        /// Input cost in nano-dollars (scale 9)
        input_cost: i64,
        /// Output cost in nano-dollars (scale 9)
        output_cost: i64,
        /// Total cost in nano-dollars (scale 9)
        total_cost: i64,
        /// Human-readable total cost (e.g., "$0.00123")
        total_cost_display: String,
        /// Timestamp of the recorded entry (RFC3339)
        created_at: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        credit_allocations: Option<Vec<services::usage::CreditAllocation>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        funded_amount: Option<i64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unfunded_amount: Option<i64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        allocation_policy_version: Option<String>,
    },
    /// Response for image generation usage
    ImageGeneration {
        /// Unique ID of the recorded usage entry
        id: String,
        /// Model name
        model: String,
        /// Number of images generated
        image_count: i32,
        /// Total cost in nano-dollars (scale 9)
        total_cost: i64,
        /// Human-readable total cost (e.g., "$5.00")
        total_cost_display: String,
        /// Timestamp of the recorded entry (RFC3339)
        created_at: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        credit_allocations: Option<Vec<services::usage::CreditAllocation>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        funded_amount: Option<i64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unfunded_amount: Option<i64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        allocation_policy_version: Option<String>,
    },
}

// =====================================================================
// POST /v1/internal/usage — Service-token-authenticated usage recording
// =====================================================================
//
// This endpoint is the sole usage-recording entry point for trusted
// infrastructure reporters (today: inference-proxy). It replaced the
// removed `sk-…`-authenticated `POST /v1/usage` — which let any holder of
// that key submit arbitrary usage rows on the org's behalf — and instead
// requires a shared `CLOUD_API_USAGE_TOKEN` service secret and carries the
// subject identity (`organization_id`, `workspace_id`, `api_key_id`) in
// the body. The body may also carry `discount_to_user`, the fraction an
// aggregator lane publishes in its models document; the platform, which
// prices the report, applies and bounds it.
//
// Threat model:
// - Anyone holding `CLOUD_API_USAGE_TOKEN` can submit usage rows for any
//   org. The token therefore lives only on trusted infrastructure
//   (inference-proxy CVMs) and is rotated alongside other service secrets.
//
// The body shape is the existing `RecordUsageApiRequest` flattened under a
// wrapper that adds the three identity fields and the optional
// `discount_to_user`, so reporters keep one builder.

/// Request body for `POST /v1/internal/usage`. The `usage` field is
/// flattened, so the on-the-wire shape is `RecordUsageApiRequest` JSON with
/// four extra top-level keys: the three identity fields and the optional
/// `discount_to_user`.
///
/// `ToSchema` is intentionally not derived: `RecordUsageApiRequest`
/// doesn't implement `PartialSchema` (its OpenAPI doc was hand-rolled via
/// `request_body = serde_json::Value`), and `#[serde(flatten)]` requires
/// the inner type to be a known schema. Internal endpoints aren't surfaced
/// in the public OpenAPI doc anyway.
#[derive(Debug, Deserialize)]
pub struct RecordUsageInternalRequest {
    pub admission_id: Option<Uuid>,
    /// UUID of the organization to bill. **Trusted as provided** —
    /// `record_usage_from_api` does not cross-validate that this org
    /// owns the supplied `workspace_id` or `api_key_id`, matching the
    /// stated threat model (any holder of `CLOUD_API_USAGE_TOKEN` is
    /// allowed to write rows on behalf of any tenant). Reporters must
    /// supply mutually consistent values; cloud-api enforces only
    /// existence of the model named in the inner `usage` payload.
    pub organization_id: String,
    /// UUID of the workspace the usage belongs to. Trusted as provided
    /// (see `organization_id`).
    pub workspace_id: String,
    /// UUID of the API key the usage should be attributed to (for
    /// per-key analytics). Trusted as provided.
    pub api_key_id: String,
    /// Optional provider-side discount as the fraction of the list price the
    /// subject is *not* charged (`0.2` = 20% off), mirroring the
    /// `discount_to_user` an aggregator lane publishes in its models
    /// document. The platform applies it after catalog pricing and bounds it.
    /// Omitted or `0` bills at list price.
    pub discount_to_user: Option<f64>,
    /// The standard usage payload.
    #[serde(flatten)]
    pub usage: services::usage::RecordUsageApiRequest,
}

/// Validate the `Authorization: Bearer …` header against the configured
/// `internal_usage_token` in constant time. Shared by every `/v1/internal/*`
/// route. Returns:
/// - `Ok(())` on match.
/// - `Err(503)` if the endpoint is disabled (token not configured).
/// - `Err(401)` if the header is missing or doesn't match.
pub(crate) fn verify_internal_usage_token(
    headers: &HeaderMap,
    expected: Option<&str>,
) -> Result<(), UsageError> {
    let expected = expected.ok_or_else(|| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            ResponseJson(ErrorResponse::new(
                "Internal endpoint is not configured on this deployment".to_string(),
                "endpoint_disabled".to_string(),
            )),
        )
    })?;
    let provided = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer "));
    let unauthorized = || {
        (
            StatusCode::UNAUTHORIZED,
            ResponseJson(ErrorResponse::new(
                "Invalid or missing service token".to_string(),
                "unauthorized".to_string(),
            )),
        )
    };
    let provided = provided.ok_or_else(unauthorized)?;
    if provided.as_bytes().ct_eq(expected.as_bytes()).into() {
        Ok(())
    } else {
        Err(unauthorized())
    }
}

/// The largest report body read (the size an extractor would have accepted by default).
const INTERNAL_USAGE_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Record usage from a trusted internal reporter.
///
/// Auth: `Authorization: Bearer <CLOUD_API_USAGE_TOKEN>`. The endpoint is
/// disabled (503) until that env var is set on the cloud-api side.
///
/// The platform prices and records the report: once the token is checked, the body, the
/// `Authorization` header and the `Content-Type` are forwarded unchanged to the platform's
/// `POST /v1/internal/usage`, and its status and body are returned unchanged. The platform
/// unreachable is 503 `usage_unavailable`. Nothing is priced, recorded or published here.
pub async fn record_usage_internal(
    State(app_state): State<AppState>,
    request: axum::extract::Request,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    use http_body_util::BodyExt;
    let (parts, body) = request.into_parts();
    let headers = parts.headers;
    // Auth before anything reads the body (an extractor would buffer it first), so a disabled
    // endpoint stays 503 and an unauthenticated caller costs no buffering and learns nothing
    // about the body.
    if let Err(error) =
        verify_internal_usage_token(&headers, app_state.config.internal_usage_token.as_deref())
    {
        return error.into_response();
    }
    let body = match http_body_util::Limited::new(body, INTERNAL_USAGE_MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(e) if e.is::<http_body_util::LengthLimitError>() => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                ResponseJson(ErrorResponse::new(
                    "Request body exceeds the maximum allowed size".to_string(),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
        Err(_) => return StatusCode::BAD_REQUEST.into_response(),
    };
    // The verified header, as received (never logged).
    let Some(authorization) = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    match app_state
        .usage_reports
        .forward(authorization, content_type, body)
        .await
    {
        Ok(answer) => {
            let status = StatusCode::from_u16(answer.status).unwrap_or(StatusCode::BAD_GATEWAY);
            (
                status,
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                answer.body,
            )
                .into_response()
        }
        Err(services::usage_sink::Unreachable) => {
            tracing::error!(
                error_kind = "usage_unavailable",
                "Usage report could not reach the platform"
            );
            (
                StatusCode::SERVICE_UNAVAILABLE,
                ResponseJson(ErrorResponse::new(
                    "Usage recording is unavailable; retry later".to_string(),
                    "usage_unavailable".to_string(),
                )),
            )
                .into_response()
        }
    }
}

#[cfg(test)]
mod internal_usage_tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers_with_bearer(token: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        h
    }

    #[test]
    fn verify_returns_503_when_endpoint_unconfigured() {
        // Default deployment posture: usage recording is disabled until the
        // operator sets CLOUD_API_USAGE_TOKEN. There is no longer a legacy
        // fallback, so reporters simply cannot submit usage until then.
        let h = headers_with_bearer("anything");
        let err = verify_internal_usage_token(&h, None).unwrap_err();
        assert_eq!(err.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn verify_returns_401_on_missing_header() {
        let err = verify_internal_usage_token(&HeaderMap::new(), Some("svc")).unwrap_err();
        assert_eq!(err.0, StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn verify_returns_401_on_wrong_token() {
        let h = headers_with_bearer("not-the-right-one");
        let err = verify_internal_usage_token(&h, Some("the-actual-secret")).unwrap_err();
        assert_eq!(err.0, StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn verify_returns_401_on_missing_bearer_prefix() {
        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("svc-token"));
        let err = verify_internal_usage_token(&h, Some("svc-token")).unwrap_err();
        assert_eq!(err.0, StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn verify_accepts_matching_token() {
        let h = headers_with_bearer("the-actual-secret");
        assert!(verify_internal_usage_token(&h, Some("the-actual-secret")).is_ok());
    }

    #[test]
    fn verify_rejects_close_but_not_equal_tokens() {
        // Sanity that we're comparing the whole string, not a prefix.
        let h = headers_with_bearer("svc-token-tampered");
        let err = verify_internal_usage_token(&h, Some("svc-token")).unwrap_err();
        assert_eq!(err.0, StatusCode::UNAUTHORIZED);
    }
}
