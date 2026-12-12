//! The public error type of a refused request.

pub fn admission_error_type(status: u16, message: &str) -> &'static str {
    match status {
        400 => "invalid_request_error",
        402 if message.starts_with("Limit exceeded: API key spend limit exceeded.") => {
            "api_key_limit_exceeded"
        }
        402 => "insufficient_credits",
        403 => "permission_error",
        429 => "rate_limit_exceeded",
        _ => "service_overloaded",
    }
}
