//! Attestation route handlers.
//!
//! Route classification. Every attestation route must be
//! listed here with an explicit auth decision; wiring lives in
//! `build_attestation_routes` (crate root):
//!
//! | Route                           | Auth    | Rationale |
//! |---------------------------------|---------|-----------|
//! | `GET /v1/attestation/report`    | Optional API key | Public so a client can verify the gateway before it sends a credential. Anonymous callers see listed models only; a key that is sent is validated, and its organization decides whether an unlisted model resolves. Anonymous requests can collect fresh evidence (a nonce or a report-cache miss), so only `ANONYMOUS_REPORT_CONCURRENCY` of them run at once per instance (429 beyond that). Retrieval is not billed and never creates usage records. |
//! | `GET /v1/signature/{chat_id}`   | API key | Stored signatures are visible across workspaces in the calling organization. A disconnect is visible only in the calling workspace. |
//! | `GET /v1/attestation/ita-token` | Public  | Deliberate exception — see `build_public_attestation_routes`. Listed models only. |
//! | `GET /v1/attestation/pins` | Public | Deliberate exception — see `build_public_attestation_routes`. |

use crate::{ohttp_gateway::OhttpAttestation, routes::api::AppState};
use axum::{routing::get, Router};
use services::models::ModelsServiceTrait;
use std::sync::Arc;
use tokio::sync::Semaphore;

mod alias;
mod errors;
pub(crate) mod ita_token;
mod ita_token_models;
pub(crate) mod pins;
pub(crate) mod report;
pub(crate) mod signature;

pub use ita_token::get_ita_token;
pub use ita_token_models::{
    ItaModelAliasResolved, ItaModelTokenItem, ItaTokenItem, ItaTokenQuery, ItaTokenResponse,
};
pub use pins::get_attested_pins;
pub use report::{
    get_attestation_report, AttestationQuery, AttestationResponse, DstackCpuQuote, Evidence,
    NvidiaPayload, QuoteResponse, VerifyRequest, VpcInfo,
};
pub use signature::{
    get_signature, SignatureQuery, SignatureResponse, SignatureUnavailableResponse,
};

#[derive(Clone)]
pub struct AttestationRouteState {
    pub attestation_service: Arc<dyn services::attestation::ports::AttestationServiceTrait>,
    pub models_service: Arc<dyn ModelsServiceTrait>,
    pub ohttp_attestation: Option<OhttpAttestation>,
    /// Permits for anonymous report requests; see
    /// [`report::ANONYMOUS_REPORT_CONCURRENCY`].
    pub anonymous_reports: Arc<Semaphore>,
}

impl From<AppState> for AttestationRouteState {
    fn from(app_state: AppState) -> Self {
        Self {
            attestation_service: app_state.attestation_service,
            models_service: app_state.models_service,
            ohttp_attestation: app_state.ohttp_attestation,
            anonymous_reports: Arc::new(Semaphore::new(report::ANONYMOUS_REPORT_CONCURRENCY)),
        }
    }
}

/// Attestation routes that are served WITHOUT authentication.
///
/// `GET /v1/attestation/ita-token` and `GET /v1/attestation/pins` take no
/// credential at all, and keeping them public is an explicit, documented
/// decision. For `ita-token`:
///
/// - The response contains exclusively TEE attestation evidence signed by
///   Intel Trust Authority (gateway and model provider JWTs) — no customer
///   data, no per-request data, nothing key-scoped.
/// - It exists so third parties can verify the platform's TEE claims without
///   first creating an account, mirroring the public verifiability of the
///   per-model `*.completions.near.ai` attestation endpoints.
/// - Abuse is bounded upstream: Intel Trust Authority rate limits are
///   propagated to callers as 429 responses.
///
/// `pins` is a provider-neutral transparency endpoint: per attested backup
/// provider (`tinfoil`, `chutes`) it lists the compiled pins and any runtime
/// trust the provider accepts, such as Tinfoil's admin-added model pins with
/// their Sigstore provenance (no raw bundles, no customer data), so anyone can
/// see which trust inputs are live. It is cheap: the body is rendered once per
/// set of trust versions.
///
/// Any route added here must be justified the same way and reflected in the
/// classification table in the module docs above. `GET /v1/attestation/report`
/// is not here because it reads an API key when one is sent (see
/// `build_attestation_routes` in the crate root).
pub fn build_public_attestation_routes(
    state: AttestationRouteState,
    pins_sources: Vec<Arc<dyn services::attestation::pins_view::ProviderPinsSource>>,
) -> Router {
    Router::new()
        .route("/attestation/ita-token", get(get_ita_token))
        .with_state(state)
        .route(
            "/attestation/pins",
            get(get_attested_pins).with_state(pins::AttestedPinsState::new(pins_sources)),
        )
}

#[cfg(test)]
mod tests {
    use super::{
        errors::{attestation_report_error_response, signature_error_response},
        signature::validate_signing_algo,
    };
    use axum::{http::StatusCode, response::Json as ResponseJson};
    use services::attestation::AttestationError;

    mod ita_token_route_test_support;
    mod ita_token_route_tests;
    mod report_route_tests;

    #[test]
    fn signature_not_found_uses_standard_not_found_envelope() {
        let (status, ResponseJson(body)) = signature_error_response(
            AttestationError::SignatureNotFound("chatcmpl-test:ecdsa".to_string()),
        );

        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body.error.message,
            "Signature not found: chatcmpl-test:ecdsa"
        );
        assert_eq!(body.error.r#type, "not_found_error");
        assert_eq!(body.error.param, None);
        assert_eq!(body.error.code, None);
    }

    #[test]
    fn an_unanswered_signature_read_is_503_with_retry_after() {
        use axum::http::header::RETRY_AFTER;
        let response = super::errors::signature_lookup_error_response(
            AttestationError::Unavailable("timeout".to_string()),
        );
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers().get(RETRY_AFTER).unwrap(), "1");

        // A miss stays 404, with no Retry-After.
        let miss = super::errors::signature_lookup_error_response(
            AttestationError::SignatureNotFound("chatcmpl-test:ecdsa".to_string()),
        );
        assert_eq!(miss.status(), StatusCode::NOT_FOUND);
        assert!(miss.headers().get(RETRY_AFTER).is_none());

        // Other failures stay 500.
        let internal = super::errors::signature_lookup_error_response(
            AttestationError::InternalError("status".to_string()),
        );
        assert_eq!(internal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(internal.headers().get(RETRY_AFTER).is_none());
    }

    #[test]
    fn invalid_report_nonce_is_400_with_param() {
        let (status, ResponseJson(body)) =
            attestation_report_error_response(AttestationError::InvalidParameter(
                "Nonce must be exactly 32 bytes, got 1 bytes".to_string(),
            ));

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body.error.message,
            "Invalid parameter: Nonce must be exactly 32 bytes, got 1 bytes"
        );
        assert_eq!(body.error.r#type, "invalid_request_error");
        assert_eq!(body.error.param.as_deref(), Some("nonce"));
        assert_eq!(body.error.code, None);
    }

    #[test]
    fn unknown_report_model_is_400_like_chat_completions() {
        let (status, ResponseJson(body)) = attestation_report_error_response(
            AttestationError::UnknownModel("test-org/no-such-model".to_string()),
        );

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body.error.message,
            "Model 'test-org/no-such-model' not found. It's not a valid model name or alias."
        );
        assert_eq!(body.error.r#type, "invalid_request_error");
        assert_eq!(body.error.param.as_deref(), Some("model"));
        assert_eq!(body.error.code, None);
    }

    #[test]
    fn allow_pq_receipt_lookup() {
        for algo in ["ml-dsa-65", "ml-dsa-87"] {
            assert!(validate_signing_algo(Some(algo)).is_ok());
        }
    }

    #[test]
    fn invalid_signature_algorithm_is_rejected_before_lookup() {
        let (status, ResponseJson(body)) =
            validate_signing_algo(Some("rsa")).expect_err("rsa must be rejected");

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body.error.message, "Invalid signing algorithm: rsa");
        assert_eq!(body.error.r#type, "invalid_request_error");
        assert_eq!(body.error.param.as_deref(), Some("signing_algo"));
        assert_eq!(body.error.code, None);
    }

    #[test]
    fn supported_signature_algorithms_are_accepted() {
        assert!(validate_signing_algo(None).is_ok());
        assert!(validate_signing_algo(Some("ecdsa")).is_ok());
        assert!(validate_signing_algo(Some("ed25519")).is_ok());
        assert!(validate_signing_algo(Some("ECDSA")).is_ok());
        assert!(validate_signing_algo(Some("ED25519")).is_ok());
    }
}
