use super::UsageError;
use serde::{Deserialize, Serialize};

const NANO_USD_PER_USD: i128 = 1_000_000_000;

/// Versioned, exact text pricing stored in the model catalog.
///
/// Rates are decimal USD strings per one million tokens. Strings are used on
/// purpose: provider list prices must never pass through a binary float.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextPricingProfile {
    pub version: u32,
    pub currency: String,
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_threshold: Option<i32>,
    pub tiers: TextPricingTiers,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextPricingTiers {
    pub default: TextTierPricing,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flex: Option<TextTierPricing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<TextTierPricing>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextTierPricing {
    pub short: TextTokenRates,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long: Option<TextTokenRates>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextTokenRates {
    pub uncached_input: String,
    pub cached_input: String,
    /// Absent when the provider publishes no price for this token class. A
    /// positive unpriced class is billed at the highest applicable input rate
    /// and raises the critical billing fallback signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<String>,
    pub output: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextServiceTier {
    Default,
    Flex,
    Priority,
}

impl TextServiceTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedRates {
    uncached_input: i128,
    cached_input: i128,
    cache_write: Option<i128>,
    output: i128,
}

impl TextPricingProfile {
    pub fn from_json(value: serde_json::Value) -> Result<Self, UsageError> {
        let profile: Self = serde_json::from_value(value).map_err(|error| {
            UsageError::ValidationError(format!("invalid textPricing profile: {error}"))
        })?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn validate(&self) -> Result<(), UsageError> {
        if self.version != 1 {
            return Err(UsageError::ValidationError(
                "textPricing.version must be 1".to_string(),
            ));
        }
        if self.currency != "USD" {
            return Err(UsageError::ValidationError(
                "textPricing.currency must be USD".to_string(),
            ));
        }
        if self.unit != "million_tokens" {
            return Err(UsageError::ValidationError(
                "textPricing.unit must be million_tokens".to_string(),
            ));
        }
        if self.long_context_threshold.is_some_and(|value| value <= 0) {
            return Err(UsageError::ValidationError(
                "textPricing.longContextThreshold must be positive".to_string(),
            ));
        }

        let tiers = [
            (TextServiceTier::Default, Some(&self.tiers.default)),
            (TextServiceTier::Flex, self.tiers.flex.as_ref()),
            (TextServiceTier::Priority, self.tiers.priority.as_ref()),
        ];
        let has_long = tiers
            .iter()
            .filter_map(|(_, tier)| *tier)
            .any(|tier| tier.long.is_some());
        if has_long && self.long_context_threshold.is_none() {
            return Err(UsageError::ValidationError(
                "textPricing.longContextThreshold is required when long rates are configured"
                    .to_string(),
            ));
        }
        if self.long_context_threshold.is_some() && self.tiers.default.long.is_none() {
            return Err(UsageError::ValidationError(
                "default textPricing tier must include long rates when longContextThreshold is configured"
                    .to_string(),
            ));
        }

        for (name, tier) in tiers
            .into_iter()
            .filter_map(|(name, tier)| tier.map(|t| (name, t)))
        {
            tier.short.parse().map_err(|error| {
                UsageError::ValidationError(format!(
                    "invalid {} short textPricing rates: {error}",
                    name.as_str()
                ))
            })?;
            if let Some(long) = &tier.long {
                long.parse().map_err(|error| {
                    UsageError::ValidationError(format!(
                        "invalid {} long textPricing rates: {error}",
                        name.as_str()
                    ))
                })?;
            }
        }
        Ok(())
    }

    pub fn supports_tier(&self, tier: TextServiceTier) -> bool {
        self.tier(tier).is_some()
    }

    fn tier(&self, tier: TextServiceTier) -> Option<&TextTierPricing> {
        match tier {
            TextServiceTier::Default => Some(&self.tiers.default),
            TextServiceTier::Flex => self.tiers.flex.as_ref(),
            TextServiceTier::Priority => self.tiers.priority.as_ref(),
        }
    }
}

impl TextTokenRates {
    fn parse(&self) -> Result<ParsedRates, UsageError> {
        Ok(ParsedRates {
            uncached_input: parse_rate(&self.uncached_input)?,
            cached_input: parse_rate(&self.cached_input)?,
            cache_write: self.cache_write.as_deref().map(parse_rate).transpose()?,
            output: parse_rate(&self.output)?,
        })
    }
}

fn parse_rate(value: &str) -> Result<i128, UsageError> {
    if value.is_empty() {
        return Err(UsageError::ValidationError(
            "rate must be a non-empty decimal string".to_string(),
        ));
    }
    let mut parts = value.split('.');
    let whole = parts.next().unwrap_or_default();
    let fraction = parts.next();
    if parts.next().is_some()
        || whole.is_empty()
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|digits| {
            digits.is_empty()
                || digits.len() > 9
                || !digits.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return Err(UsageError::ValidationError(format!(
            "'{value}' is not a non-negative decimal with at most 9 fractional digits"
        )));
    }
    let whole = whole.parse::<i128>().map_err(|_| {
        UsageError::ValidationError(format!("rate '{value}' is outside the supported range"))
    })?;
    let mut nanos = whole.checked_mul(NANO_USD_PER_USD).ok_or_else(|| {
        UsageError::ValidationError(format!("rate '{value}' is outside the supported range"))
    })?;
    if let Some(fraction) = fraction {
        let fraction_value = fraction
            .parse::<i128>()
            .map_err(|_| UsageError::ValidationError(format!("invalid decimal rate '{value}'")))?;
        let scale = 10_i128.pow((9 - fraction.len()) as u32);
        nanos = nanos
            .checked_add(fraction_value.checked_mul(scale).ok_or_else(|| {
                UsageError::ValidationError(format!(
                    "rate '{value}' is outside the supported range"
                ))
            })?)
            .ok_or_else(|| {
                UsageError::ValidationError(format!(
                    "rate '{value}' is outside the supported range"
                ))
            })?;
    }
    Ok(nanos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> TextPricingProfile {
        TextPricingProfile {
            version: 1,
            currency: "USD".to_string(),
            unit: "million_tokens".to_string(),
            long_context_threshold: Some(272_000),
            tiers: TextPricingTiers {
                default: TextTierPricing {
                    short: TextTokenRates {
                        uncached_input: "5.00".to_string(),
                        cached_input: "0.50".to_string(),
                        cache_write: Some("6.25".to_string()),
                        output: "30.00".to_string(),
                    },
                    long: Some(TextTokenRates {
                        uncached_input: "10.00".to_string(),
                        cached_input: "1.00".to_string(),
                        cache_write: Some("12.50".to_string()),
                        output: "45.00".to_string(),
                    }),
                },
                flex: Some(TextTierPricing {
                    short: TextTokenRates {
                        uncached_input: "2.50".to_string(),
                        cached_input: "0.25".to_string(),
                        cache_write: Some("3.125".to_string()),
                        output: "15.00".to_string(),
                    },
                    long: Some(TextTokenRates {
                        uncached_input: "5.00".to_string(),
                        cached_input: "0.50".to_string(),
                        cache_write: Some("6.25".to_string()),
                        output: "22.50".to_string(),
                    }),
                }),
                priority: Some(TextTierPricing {
                    short: TextTokenRates {
                        uncached_input: "10.00".to_string(),
                        cached_input: "1.00".to_string(),
                        cache_write: Some("12.50".to_string()),
                        output: "60.00".to_string(),
                    },
                    long: Some(TextTokenRates {
                        uncached_input: "20.00".to_string(),
                        cached_input: "2.00".to_string(),
                        cache_write: Some("25.00".to_string()),
                        output: "90.00".to_string(),
                    }),
                }),
            },
        }
    }

    #[test]
    fn allows_tier_that_is_only_advertised_for_short_context() {
        let mut profile = profile();
        profile.tiers.flex.as_mut().unwrap().long = None;
        assert!(profile.validate().is_ok());
        assert!(profile.supports_tier(TextServiceTier::Flex));
    }
}
