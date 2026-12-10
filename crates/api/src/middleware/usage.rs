use axum::{
    extract::Request,
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::Response,
};

use super::auth::AuthenticatedApiKey;
use crate::models::{AnthropicErrorResponse, ErrorResponse};

/// A rejected usage check: status, headers and body.
pub type UsageRejection = (StatusCode, HeaderMap, axum::Json<ErrorResponse>);

fn without_headers((status, body): (StatusCode, axum::Json<ErrorResponse>)) -> UsageRejection {
    (status, HeaderMap::new(), body)
}

/// The Anthropic error type of a refusal: a server error is `api_error`, anything else
/// (a 402 for credit or spend) `invalid_request_error`.
pub(super) fn anthropic_refusal_type(status: StatusCode) -> &'static str {
    if status.is_server_error() {
        "api_error"
    } else {
        "invalid_request_error"
    }
}

/// Requires the key the platform decided on. The key middleware already asked the
/// platform, whose one answer covers the key and the credit and spend decision, so there
/// is nothing left to decide here.
pub async fn usage_check_middleware(
    request: Request,
    next: Next,
) -> Result<Response, UsageRejection> {
    if request.extensions().get::<AuthenticatedApiKey>().is_none() {
        return Err(without_headers((
            StatusCode::UNAUTHORIZED,
            axum::Json(ErrorResponse::new(
                "API key authentication required".to_string(),
                "unauthorized".to_string(),
            )),
        )));
    }
    Ok(next.run(request).await)
}

/// [`usage_check_middleware`] for the native Anthropic routes, with the error envelope
/// Anthropic SDKs expect.
pub async fn anthropic_usage_check_middleware(
    request: Request,
    next: Next,
) -> Result<Response, (StatusCode, HeaderMap, axum::Json<AnthropicErrorResponse>)> {
    if request.extensions().get::<AuthenticatedApiKey>().is_none() {
        return Err((
            StatusCode::UNAUTHORIZED,
            HeaderMap::new(),
            axum::Json(AnthropicErrorResponse::new(
                "authentication_error",
                "API key authentication required",
            )),
        ));
    }
    Ok(next.run(request).await)
}
