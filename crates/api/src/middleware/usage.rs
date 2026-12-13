use axum::http::StatusCode;

/// The Anthropic error type of a refusal: a server error is `api_error`, anything else
/// (a 402 for credit or spend) `invalid_request_error`.
pub(super) fn anthropic_refusal_type(status: StatusCode) -> &'static str {
    if status.is_server_error() {
        "api_error"
    } else {
        "invalid_request_error"
    }
}
