use crate::usage::TextPricingProfile;
use jiff::Timestamp;

/// Complete future prices, in the same nano-dollar units as the current model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpcomingModelPricing {
    pub effective_at: Timestamp,
    pub input_cost_per_token: i64,
    pub output_cost_per_token: i64,
    pub cache_read_cost_per_token: Option<i64>,
    pub cost_per_image: i64,
    pub text_pricing: Option<TextPricingProfile>,
}
