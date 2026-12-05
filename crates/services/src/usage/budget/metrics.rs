use crate::usage::UsageError;

pub fn error_reason(error: &UsageError) -> &'static str {
    match error {
        UsageError::LimitExceeded(_) => "budget_exceeded",
        UsageError::CapacityExceeded => "unsettled_limit",
        UsageError::Unauthorized(_) => "unauthorized",
        UsageError::ValidationError(_) | UsageError::CostCalculationOverflow(_) => {
            "invalid_estimate"
        }
        UsageError::ModelNotFound(_) => "model_unavailable",
        _ => "unavailable",
    }
}
