use super::{errors::*, AttestationRouteState};
use crate::{middleware::auth::AuthenticatedApiKey, models::ErrorResponse};
use axum::{
    extract::{Extension, Path, Query, State},
    http::StatusCode,
    response::{Json as ResponseJson, Response},
};
use serde::{Deserialize, Serialize};
use services::attestation::SignatureLookupResult;
use utoipa::{IntoParams, ToSchema};

/// Query parameters for signature endpoint
#[derive(Debug, Serialize, Deserialize, ToSchema, IntoParams)]
pub struct SignatureQuery {
    pub model: Option<String>,
    pub signing_algo: Option<String>,
}

/// Response for signature endpoint
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct SignatureResponse {
    /// ML-DSA uses distinct signed arrays for model and gateway receipts.
    /// The gateway binds the response ID and SHA-256 body digests.
    /// For classical signatures the format depends on `signature_kind`:
    /// - `provider_tee`: `"{model_id}:{request_hash}:{response_hash}"` —
    ///   signed inside the model-serving TEE over the bytes the model backend
    ///   emitted.
    /// - `gateway`: `"{request_hash}:{response_hash}"` — signed by the
    ///   cloud-api gateway TEE over the exact bytes the client received.
    pub text: String,
    pub signature: String,
    pub signing_address: String,
    pub signing_algo: String,
    /// Which key produced this signature: `"provider_tee"` (model-serving TEE)
    /// or `"gateway"` (cloud-api gateway TEE). Gateway signatures cover
    /// client-facing bytes, including Incognito completions and rewritten
    /// responses. They do not prove model execution inside a TEE.
    /// Omitted for signatures stored before the kind was recorded, whose
    /// provenance is unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature_kind: Option<String>,
}

impl From<services::attestation::ChatSignature> for SignatureResponse {
    fn from(sig: services::attestation::ChatSignature) -> Self {
        Self {
            text: sig.text,
            signature: sig.signature,
            signing_address: sig.signing_address,
            signing_algo: sig.signing_algo,
            signature_kind: sig.signature_kind.map(|kind| kind.as_str().to_string()),
        }
    }
}

/// Response when signature is unavailable (e.g., due to client disconnect)
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct SignatureUnavailableResponse {
    pub error_code: String,
    pub message: String,
}

/// Get completion or Responses API signature
///
/// Get a cryptographic signature for a chat completion or completed stateless
/// `resp_*` response. Use an API key from the organization that created the
/// response. Keys from other workspaces in that organization can also retrieve
/// the signature. A key from another organization cannot retrieve it.
///
/// If the caller's own workspace recorded a client disconnect and no signature
/// is available, the response is HTTP 200 with `STREAM_DISCONNECTED`. A model
/// without per-response signatures can return `SIGNATURE_UNSUPPORTED`.
/// Other missing signatures return HTTP 404. If the signature store does not answer
/// in time, the response is HTTP 503 with a `Retry-After` header. Other lookup
/// failures return a 500.
#[utoipa::path(
    get,
    path = "/v1/signature/{chat_id}",
    params(
        ("chat_id" = String, Path, description = "Chat completion ID or resp_* Responses API ID"),
        SignatureQuery
    ),
    responses(
        (status = 200, description = "Signature for the calling organization, or a reason the signature is unavailable", body = SignatureResponse),
        (status = 404, description = "Signature not found", body = ErrorResponse),
        (status = 400, description = "Invalid parameters", body = ErrorResponse),
        (status = 503, description = "The signature store did not answer in time; retry after the interval in the `Retry-After` header", body = ErrorResponse, headers(("Retry-After" = String, description = "Seconds to wait before retrying")))
    ),
    security(
        ("api_key" = [])
    ),
    tag = "Attestation"
)]
pub async fn get_signature(
    Path(chat_id): Path<String>,
    Query(params): Query<SignatureQuery>,
    State(state): State<AttestationRouteState>,
    Extension(_api_key): Extension<AuthenticatedApiKey>,
) -> Result<ResponseJson<serde_json::Value>, Response> {
    validate_signing_algo(params.signing_algo.as_deref()).map_err(error_tuple_into_response)?;

    let signing_algo = params.signing_algo;
    let result = state
        .attestation_service
        .get_chat_signature(chat_id.as_str(), signing_algo)
        .await
        .map_err(signature_lookup_error_response)?;

    // Handle both Found and Unavailable results
    match result {
        SignatureLookupResult::Found(signature) => {
            let response: SignatureResponse = signature.into();
            serde_json::to_value(response)
                .map(ResponseJson)
                .map_err(|e| {
                    error_tuple_into_response(internal_error_response(format!(
                        "Failed to serialize signature response: {e}"
                    )))
                })
        }
        SignatureLookupResult::Unavailable {
            error_code,
            message,
        } => {
            let response = SignatureUnavailableResponse {
                error_code,
                message,
            };
            serde_json::to_value(response)
                .map(ResponseJson)
                .map_err(|e| {
                    error_tuple_into_response(internal_error_response(format!(
                        "Failed to serialize unavailable response: {e}"
                    )))
                })
        }
    }
}

pub(super) fn validate_signing_algo(
    signing_algo: Option<&str>,
) -> Result<(), (StatusCode, ResponseJson<ErrorResponse>)> {
    match signing_algo.map(str::to_ascii_lowercase).as_deref() {
        None | Some("ecdsa" | "ed25519" | "ml-dsa-65" | "ml-dsa-87") => Ok(()),
        Some(signing_algo) => Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid signing algorithm: {signing_algo}"),
            "invalid_request_error",
            Some("signing_algo"),
        )),
    }
}
