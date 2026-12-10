use crate::{models::ErrorResponse, routes::api::AppState};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Json as ResponseJson,
};
use serde::Deserialize;
use subtle::ConstantTimeEq;
use uuid::Uuid;

type UsageError = (StatusCode, ResponseJson<ErrorResponse>);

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
// the body. Each accepted report is published as one usage record; nothing
// is forwarded or read from a database. The body may also carry
// `discount_to_user`, the fraction an aggregator lane publishes in its
// models document. It must be a multiple of 0.0001 in [0, 1) and not exceed
// `INTERNAL_USAGE_MAX_DISCOUNT` (anything else is a 400 and nothing is
// published); the ledger applies it when pricing.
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
    /// document. It must be a multiple of 0.0001 in `[0, 1)` and not exceed
    /// `INTERNAL_USAGE_MAX_DISCOUNT` (default 0.5); anything else is rejected
    /// with 400 and nothing is published. Omitted or `0` bills at list price.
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
/// Each accepted report is published as one usage record whose `request_id` is derived from
/// the report's `id`, so a report sent again has the same identity and is booked once. The
/// only lookup is the model name, through the cached catalog. Answers:
/// - 200 once the record is published;
/// - 404 `model_not_found` for a model the catalog does not have, with nothing published;
/// - 400 (413 past the size limit) for a malformed report, which the sender must not retry;
/// - 401/503 for the token as for every `/v1/internal/*` route;
/// - 503 when the record could not be published, which the sender retries.
///
/// `admission_id` is accepted and ignored. Logs carry the route's status and our ids only,
/// never a field of the body.
pub async fn record_usage_internal(
    State(app_state): State<AppState>,
    request: axum::extract::Request,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    use http_body_util::BodyExt;
    let (parts, body) = request.into_parts();
    // Auth before anything reads the body (an extractor would buffer it first), so a disabled
    // endpoint stays 503 and an unauthenticated caller costs no buffering and learns nothing
    // about the body.
    if let Err(error) = verify_internal_usage_token(
        &parts.headers,
        app_state.config.internal_usage_token.as_deref(),
    ) {
        return error.into_response();
    }
    let invalid = |status: StatusCode, message: &str| {
        (
            status,
            ResponseJson(ErrorResponse::new(
                message.to_string(),
                "invalid_request_error".to_string(),
            )),
        )
            .into_response()
    };
    let body = match http_body_util::Limited::new(body, INTERNAL_USAGE_MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(e) if e.is::<http_body_util::LengthLimitError>() => {
            return invalid(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body exceeds the maximum allowed size",
            );
        }
        Err(_) => return StatusCode::BAD_REQUEST.into_response(),
    };
    let Ok(report) = serde_json::from_slice::<RecordUsageInternalRequest>(&body) else {
        return invalid(StatusCode::BAD_REQUEST, "Malformed usage report");
    };
    let ids = (
        Uuid::parse_str(&report.organization_id),
        Uuid::parse_str(&report.workspace_id),
        Uuid::parse_str(&report.api_key_id),
    );
    let (Ok(organization_id), Ok(workspace_id), Ok(api_key_id)) = ids else {
        return invalid(
            StatusCode::BAD_REQUEST,
            "organization_id, workspace_id and api_key_id must be UUIDs",
        );
    };
    // A report for a model the catalog does not know is refused and nothing is published.
    // An unreadable or empty name is left to the report's own validation (a 400).
    #[derive(Deserialize)]
    struct ReportedModel {
        model: String,
    }
    // The record is priced and published under the catalog's name for the model, so a report
    // that names an alias is published under the canonical name.
    let mut canonical_model = None;
    if let Ok(ReportedModel { model }) = serde_json::from_slice(&body) {
        if !model.trim().is_empty() {
            use services::models::{ModelCaller, ModelsError};
            match app_state
                .models_service
                .resolve_and_get_model(&model, ModelCaller::Trusted)
                .await
            {
                Ok(resolved) => {
                    if resolved.model_name != model {
                        canonical_model = Some(resolved.model_name);
                    }
                }
                Err(ModelsError::NotFound(_)) => {
                    return (
                        StatusCode::NOT_FOUND,
                        ResponseJson(ErrorResponse::new(
                            "The reported model is not in the catalog".to_string(),
                            "model_not_found".to_string(),
                        )),
                    )
                        .into_response();
                }
                Err(_) => {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        ResponseJson(ErrorResponse::new(
                            "Usage recording is unavailable; retry later".to_string(),
                            "usage_unavailable".to_string(),
                        )),
                    )
                        .into_response();
                }
            }
        }
    }
    let report = match canonical_model {
        Some(name) => {
            let renamed = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|mut value| {
                    value["model"] = serde_json::Value::String(name);
                    serde_json::from_value::<RecordUsageInternalRequest>(value).ok()
                });
            match renamed {
                Some(renamed) => renamed,
                None => return invalid(StatusCode::BAD_REQUEST, "Malformed usage report"),
            }
        }
        None => report,
    };
    let identity = services::usage::BillingIdentity {
        organization_id,
        workspace_id,
        api_key_id,
        // The ledger prices by the model name the record carries.
        model_id: Uuid::nil(),
    };
    match services::usage_sink::publish_report(
        identity,
        report.discount_to_user,
        app_state.config.internal_usage_max_discount,
        &report.usage,
    )
    .await
    {
        Ok(request_id) => (
            StatusCode::OK,
            ResponseJson(serde_json::json!({ "request_id": request_id })),
        )
            .into_response(),
        Err(services::usage_sink::ReportError::Invalid(message)) => {
            invalid(StatusCode::BAD_REQUEST, message)
        }
        Err(services::usage_sink::ReportError::Unavailable) => {
            tracing::error!(
                %organization_id,
                error_kind = "usage_unavailable",
                "Usage report was not published"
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
