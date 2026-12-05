//! Admission policy: the mode and the unsettled-execution limits of a hold.

pub(in crate::usage) const ESTIMATOR_VERSION: u32 = 3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionMode {
    // The wire default permits the server policy to decide; it does not enable holds.
    #[default]
    Enforce,
    Audit,
    Off,
}

impl AdmissionMode {
    /// Both values come from trusted operators, never from public inference requests.
    pub fn combined(self, requested: Self) -> Self {
        match (self, requested) {
            (Self::Off, _) | (_, Self::Off) => Self::Off,
            (Self::Audit, _) | (_, Self::Audit) => Self::Audit,
            _ => Self::Enforce,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionPolicy {
    pub mode: AdmissionMode,
    pub organization_max_unsettled: i32,
    pub key_max_unsettled: i32,
    pub reservation_ttl_seconds: i32,
    pub unknown_outcome_ttl_seconds: i32,
}

impl Default for AdmissionPolicy {
    fn default() -> Self {
        Self {
            mode: AdmissionMode::Audit,
            organization_max_unsettled: 64,
            key_max_unsettled: 16,
            reservation_ttl_seconds: 7200,
            unknown_outcome_ttl_seconds: 300,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct EstimatePolicy {
    pub margin_basis_points: u32,
    pub minimum_nano_usd: i64,
    pub bytes_per_token: u32,
    pub default_output_tokens: i32,
    pub image_input_tokens: i32,
    pub audio_input_tokens: i32,
    pub video_input_tokens: i32,
    pub unknown_input_tokens: i32,
    pub audio_bytes_per_second: u32,
    pub default_audio_seconds: i32,
    pub decision_output_tokens: i32,
}

/// Local input allowances and cost scaling used by the estimator.
pub(super) const ESTIMATE_POLICY: EstimatePolicy = EstimatePolicy {
    margin_basis_points: 5_000,
    minimum_nano_usd: 1_000,
    bytes_per_token: 3,
    default_output_tokens: 4096,
    image_input_tokens: 2048,
    audio_input_tokens: 8192,
    video_input_tokens: 16384,
    unknown_input_tokens: 16384,
    audio_bytes_per_second: 1024,
    default_audio_seconds: 60,
    decision_output_tokens: 128,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_can_only_narrow_the_mode() {
        assert_eq!(
            AdmissionMode::Enforce.combined(AdmissionMode::Audit),
            AdmissionMode::Audit
        );
        assert_eq!(
            AdmissionMode::Off.combined(AdmissionMode::Enforce),
            AdmissionMode::Off
        );
        assert_eq!(
            AdmissionMode::Audit.combined(AdmissionMode::Enforce),
            AdmissionMode::Audit
        );
    }
}
