use crate::attestation::{ita::ItaClientError, AttestationError};

/// Which verifier call failed. A verifier 400 means different things for each.
#[derive(Debug, Clone, Copy)]
pub(in crate::attestation::ita) enum ItaCall {
    /// Requesting a verifier nonce: the caller sends nothing the verifier sees.
    Nonce,
    /// Submitting evidence. `caller_set_policy` is true when the caller sent
    /// `policy_ids`, `policy_must_match` or `token_signing_alg`.
    Attest { caller_set_policy: bool },
}

pub(in crate::attestation::ita) fn map_ita_client_error(
    error: ItaClientError,
    call: ItaCall,
) -> AttestationError {
    match error {
        ItaClientError::MissingCredentials | ItaClientError::InvalidConfig { .. } => {
            AttestationError::ItaUnavailable {
                reason: "ITA client is not configured".to_string(),
            }
        }
        ItaClientError::RateLimited { retry_after } => {
            AttestationError::ItaRateLimited { retry_after }
        }
        ItaClientError::Timeout => AttestationError::ItaTimeout,
        ItaClientError::NonRetryableStatus { status, detail } if status.as_u16() == 400 => {
            let reason = append_detail(
                format!("ITA rejected the request with status {status}"),
                detail,
            );
            match call {
                // The caller's policy parameters can make the verifier refuse.
                ItaCall::Attest {
                    caller_set_policy: true,
                } => AttestationError::ItaRequestRejected { reason },
                // Nothing the caller sent reaches the verifier here, so the
                // evidence we built or the nonce request is at fault.
                ItaCall::Attest {
                    caller_set_policy: false,
                } => AttestationError::ItaInvalidEvidence { reason },
                ItaCall::Nonce => AttestationError::ItaBadUpstream { reason },
            }
        }
        ItaClientError::NonRetryableStatus { status, .. } => {
            // For auth/infra statuses the body is account text, so only the
            // bare status is logged and returned.
            tracing::warn!(status = %status, "ITA returned non-retryable status");
            AttestationError::ItaBadUpstream {
                reason: format!("ITA returned status {status}"),
            }
        }
        ItaClientError::TransientStatus { status } => AttestationError::ItaBadUpstream {
            reason: format!("ITA transient status {status} remained after retries"),
        },
        ItaClientError::Transport { .. }
        | ItaClientError::ClientBuild { .. }
        | ItaClientError::InvalidRequestId
        | ItaClientError::UpstreamResponse { .. }
        | ItaClientError::InvalidVerifierNonce { .. } => AttestationError::ItaBadUpstream {
            reason: error.to_string(),
        },
    }
}

fn append_detail(base: String, detail: Option<String>) -> String {
    match detail {
        Some(detail) => format!("{base}: {detail}"),
        None => base,
    }
}

#[cfg(test)]
#[path = "client_error_mapping_tests.rs"]
mod tests;

pub(in crate::attestation) fn ita_client_error_class(error: &ItaClientError) -> &'static str {
    match error {
        ItaClientError::MissingCredentials => "missing_credentials",
        ItaClientError::InvalidConfig { .. } => "invalid_config",
        ItaClientError::InvalidRequestId => "invalid_request_id",
        ItaClientError::ClientBuild { .. } => "client_build",
        ItaClientError::Timeout => "timeout",
        ItaClientError::Transport { .. } => "transport",
        ItaClientError::RateLimited { .. } => "rate_limited",
        ItaClientError::NonRetryableStatus { .. } => "non_retryable_status",
        ItaClientError::TransientStatus { .. } => "transient_status",
        ItaClientError::UpstreamResponse { .. } => "upstream_response",
        ItaClientError::InvalidVerifierNonce { .. } => "invalid_verifier_nonce",
    }
}
