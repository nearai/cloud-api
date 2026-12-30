use super::{attestation_report_error_response, ita_token_error_response};
use axum::http::StatusCode;
use services::attestation::AttestationError;

/// One value of every variant. The match below has no catch-all arm, so a new
/// variant fails to compile until it is listed here and given a status.
fn every_variant() -> Vec<AttestationError> {
    let all = vec![
        AttestationError::SignatureNotFound("id".into()),
        AttestationError::ProviderError("fetch failed".into()),
        AttestationError::RepositoryError("repo".into()),
        AttestationError::ClientError("client".into()),
        AttestationError::InvalidParameter("bad".into()),
        AttestationError::UnknownModel("m".into()),
        AttestationError::SigningAddressNotFound("0xabc".into()),
        AttestationError::NoProviderForModel("m".into()),
        AttestationError::InternalError("internal".into()),
        AttestationError::ItaUnavailable {
            reason: "off".into(),
        },
        AttestationError::ItaRateLimited {
            retry_after: Some("7".into()),
        },
        AttestationError::ItaTimeout,
        AttestationError::AttestationNotSupported("m".into()),
        AttestationError::ItaBadUpstream {
            reason: "upstream".into(),
        },
        AttestationError::ItaInvalidEvidence {
            reason: "evidence".into(),
        },
        AttestationError::ItaUnsupportedProviderEvidence,
        AttestationError::ItaRequestRejected {
            reason: "policy".into(),
        },
        AttestationError::OwnerConflict,
        AttestationError::StreamDisconnected,
    ];
    for error in &all {
        match error {
            AttestationError::SignatureNotFound(_)
            | AttestationError::ProviderError(_)
            | AttestationError::RepositoryError(_)
            | AttestationError::ClientError(_)
            | AttestationError::InvalidParameter(_)
            | AttestationError::UnknownModel(_)
            | AttestationError::SigningAddressNotFound(_)
            | AttestationError::NoProviderForModel(_)
            | AttestationError::AttestationNotSupported(_)
            | AttestationError::InternalError(_)
            | AttestationError::ItaUnavailable { .. }
            | AttestationError::ItaRateLimited { .. }
            | AttestationError::ItaTimeout
            | AttestationError::ItaBadUpstream { .. }
            | AttestationError::ItaInvalidEvidence { .. }
            | AttestationError::ItaUnsupportedProviderEvidence
            | AttestationError::ItaRequestRejected { .. }
            | AttestationError::OwnerConflict
            | AttestationError::StreamDisconnected => {}
        }
    }
    all
}

const BAD_REQUEST: u16 = 400;
const NOT_FOUND: u16 = 404;
const TOO_MANY: u16 = 429;
const INTERNAL: u16 = 500;
const BAD_GATEWAY: u16 = 502;
const UNAVAILABLE: u16 = 503;
const TIMEOUT: u16 = 504;

/// Expected status of each variant: (report route, ita-token route).
fn expected(error: &AttestationError) -> (u16, u16) {
    match error {
        AttestationError::SignatureNotFound(_) => (NOT_FOUND, NOT_FOUND),
        AttestationError::ProviderError(_) => (UNAVAILABLE, UNAVAILABLE),
        AttestationError::RepositoryError(_) => (INTERNAL, INTERNAL),
        AttestationError::ClientError(_) => (BAD_REQUEST, BAD_REQUEST),
        AttestationError::InvalidParameter(_) => (BAD_REQUEST, BAD_REQUEST),
        AttestationError::UnknownModel(_) => (BAD_REQUEST, BAD_REQUEST),
        AttestationError::SigningAddressNotFound(_) => (NOT_FOUND, NOT_FOUND),
        AttestationError::NoProviderForModel(_) => (UNAVAILABLE, UNAVAILABLE),
        AttestationError::AttestationNotSupported(_) => (BAD_REQUEST, BAD_REQUEST),
        AttestationError::InternalError(_) => (INTERNAL, INTERNAL),
        AttestationError::ItaUnavailable { .. } => (INTERNAL, UNAVAILABLE),
        AttestationError::ItaRateLimited { .. } => (INTERNAL, TOO_MANY),
        AttestationError::ItaTimeout => (INTERNAL, TIMEOUT),
        AttestationError::ItaBadUpstream { .. } => (INTERNAL, BAD_GATEWAY),
        AttestationError::ItaInvalidEvidence { .. } => (INTERNAL, BAD_GATEWAY),
        AttestationError::ItaUnsupportedProviderEvidence => (INTERNAL, BAD_REQUEST),
        AttestationError::ItaRequestRejected { .. } => (INTERNAL, BAD_REQUEST),
        AttestationError::OwnerConflict => (INTERNAL, INTERNAL),
        AttestationError::StreamDisconnected => (INTERNAL, INTERNAL),
    }
}

#[test]
fn every_variant_has_the_expected_status_on_both_routes() {
    for error in every_variant() {
        let (report, ita) = expected(&error);
        let kind = error.kind();
        let (status, _) = attestation_report_error_response(error.clone());
        assert_eq!(
            status,
            StatusCode::from_u16(report).unwrap(),
            "report: {kind}"
        );
        let response = ita_token_error_response(error);
        assert_eq!(
            response.status(),
            StatusCode::from_u16(ita).unwrap(),
            "ita-token: {kind}"
        );
    }
}

#[test]
fn rate_limit_keeps_its_retry_after_header() {
    let response = ita_token_error_response(AttestationError::ItaRateLimited {
        retry_after: Some("7".into()),
    });
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()["retry-after"], "7");
}
