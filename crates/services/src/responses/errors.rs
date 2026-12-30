#[derive(Debug, thiserror::Error)]
pub enum ResponseError {
    #[error("Invalid parameters: {0}")]
    InvalidParams(String),
    #[error("Internal error: {0}")]
    InternalError(String),
    #[error(transparent)]
    Completion(#[from] crate::completions::CompletionError),
    #[error("Stream interrupted")]
    StreamInterrupted,
}

impl ResponseError {
    pub fn http_status_code(&self) -> u16 {
        match self {
            ResponseError::InvalidParams(_) => 400,
            ResponseError::Completion(error) => completion_http_status_code(error),
            ResponseError::InternalError(_) | ResponseError::StreamInterrupted => 500,
        }
    }

    /// Whether this failure was caused by the client's request (bad params,
    /// the org's own rate limit, provider-rejected params mapped
    /// to `InvalidParams` upstream) rather than by our infrastructure.
    ///
    /// Deliberately variant-based, not "status is 4xx":
    /// `CompletionError::ProviderError` passes the raw upstream status
    /// through, where 401/403/407 mean OUR backend credentials are broken and
    /// 408 is an upstream timeout — those must keep logging at ERROR.
    pub fn is_client_caused(&self) -> bool {
        match self {
            ResponseError::InvalidParams(_) => true,
            ResponseError::Completion(error) => matches!(
                error,
                crate::completions::CompletionError::InvalidModel(_)
                    | crate::completions::CompletionError::InvalidParams(_)
                    | crate::completions::CompletionError::RateLimitExceeded(_)
            ),
            ResponseError::InternalError(_) | ResponseError::StreamInterrupted => false,
        }
    }

    pub fn response_error(&self) -> crate::responses::models::ResponseError {
        match self {
            ResponseError::InvalidParams(msg) => response_error(msg, "invalid_request_error", None),
            ResponseError::InternalError(msg) => response_error(
                &format!("Internal server error: {msg}"),
                "internal_server_error",
                None,
            ),
            ResponseError::Completion(error) => completion_response_error(error),
            ResponseError::StreamInterrupted => {
                response_error("Stream interrupted", "stream_error", None)
            }
        }
    }
}

fn completion_http_status_code(error: &crate::completions::CompletionError) -> u16 {
    match error {
        crate::completions::CompletionError::InvalidModel(_)
        | crate::completions::CompletionError::InvalidParams(_)
        | crate::completions::CompletionError::E2eeReplay(_) => 400,
        crate::completions::CompletionError::RateLimitExceeded(_) => 429,
        crate::completions::CompletionError::Admission { status_code, .. }
        | crate::completions::CompletionError::ProviderError { status_code, .. } => *status_code,
        crate::completions::CompletionError::ServiceOverloaded(_)
        | crate::completions::CompletionError::UpstreamOverloaded { .. } => 429,
        crate::completions::CompletionError::InternalError(_) => 500,
    }
}

fn completion_response_error(
    error: &crate::completions::CompletionError,
) -> crate::responses::models::ResponseError {
    match error {
        crate::completions::CompletionError::InvalidModel(msg) => {
            let mut error = response_error(msg, "invalid_request_error", None);
            error.param = Some("model".to_string());
            error
        }
        crate::completions::CompletionError::InvalidParams(msg) => {
            response_error(msg, "invalid_request_error", None)
        }
        crate::completions::CompletionError::E2eeReplay(msg) => {
            response_error(msg, "invalid_request_error", Some("e2ee_replay"))
        }
        crate::completions::CompletionError::RateLimitExceeded(msg) => {
            let message = if msg.is_empty() {
                "Rate limit exceeded"
            } else {
                msg
            };
            response_error(message, "rate_limit_exceeded", None)
        }
        crate::completions::CompletionError::Admission {
            status_code,
            message,
        } => response_error(
            message,
            crate::usage::admission_error_type(*status_code, message),
            None,
        ),
        crate::completions::CompletionError::ProviderError {
            status_code,
            message,
        } => {
            let error_type = match status_code {
                502 => "bad_gateway",
                503 => "service_overloaded",
                504 => "gateway_timeout",
                _ => "provider_error",
            };
            response_error(message, error_type, None)
        }
        crate::completions::CompletionError::ServiceOverloaded(msg) => {
            response_error(msg, "service_overloaded", None)
        }
        crate::completions::CompletionError::UpstreamOverloaded { .. } => response_error(
            "All inference backends are overloaded. Please retry with exponential backoff.",
            "service_overloaded",
            None,
        ),
        crate::completions::CompletionError::InternalError(msg) => response_error(
            &format!("Internal server error: {msg}"),
            "internal_server_error",
            None,
        ),
    }
}

fn response_error(
    message: &str,
    error_type: &str,
    code: Option<&str>,
) -> crate::responses::models::ResponseError {
    crate::responses::models::ResponseError {
        message: message.to_string(),
        type_: error_type.to_string(),
        param: None,
        code: code.map(str::to_string),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::completions::CompletionError;

    #[test]
    fn test_responses_api_service_overloaded_returns_429() {
        let completion_err = CompletionError::ServiceOverloaded("all backends busy".to_string());
        let response_err = ResponseError::Completion(completion_err);
        assert_eq!(
            response_err.http_status_code(),
            429,
            "ServiceOverloaded should map to HTTP 429 in the Responses API"
        );
    }

    #[test]
    fn test_responses_api_service_overloaded_error_type() {
        let completion_err = CompletionError::ServiceOverloaded("all backends busy".to_string());
        let response_err = ResponseError::Completion(completion_err);
        let error_body = response_err.response_error();
        assert_eq!(
            error_body.type_,
            "service_overloaded",
            "ServiceOverloaded should carry type=service_overloaded in the Responses API error body"
        );
    }

    #[test]
    fn test_responses_api_rate_limit_returns_429() {
        let completion_err = CompletionError::RateLimitExceeded("quota exceeded".to_string());
        let response_err = ResponseError::Completion(completion_err);
        assert_eq!(response_err.http_status_code(), 429);
        assert_eq!(response_err.response_error().type_, "rate_limit_exceeded");
    }
}
