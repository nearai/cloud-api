use super::{errors::*, AttestationRouteState};
use crate::{middleware::auth::AuthenticatedApiKey, models::ErrorResponse};
use axum::{
    extract::{Extension, Path, Query, State},
    http::StatusCode,
    response::Json as ResponseJson,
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
/// `resp_*` response. Any valid API key can read a stored signature, whichever
/// organization or workspace created it, so that third parties can verify a
/// response; this includes signatures stored before owners were recorded.
/// When no signature is stored for the ID but the calling key's own workspace
/// has a stream for that ID that ended with a client disconnect, the response
/// is 200 with `error_code` `STREAM_DISCONNECTED`. Any other missing ID,
/// including one whose disconnected stream belongs to another workspace, is
/// reported as not found. The platform decides both from the caller's key;
/// when it cannot answer, the response is a 5xx, never not found.
#[utoipa::path(
    get,
    path = "/v1/signature/{chat_id}",
    params(
        ("chat_id" = String, Path, description = "Chat completion ID or resp_* Responses API ID"),
        SignatureQuery
    ),
    responses(
        (status = 200, description = "Signature retrieved (from any workspace), or `STREAM_DISCONNECTED` for the calling workspace's disconnected stream", body = SignatureResponse),
        (status = 404, description = "Signature not found", body = ErrorResponse),
        (status = 400, description = "Invalid parameters", body = ErrorResponse)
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
) -> Result<ResponseJson<serde_json::Value>, (StatusCode, ResponseJson<ErrorResponse>)> {
    validate_signing_algo(params.signing_algo.as_deref())?;

    let signing_algo = params.signing_algo;
    let result = state
        .attestation_service
        .get_chat_signature(chat_id.as_str(), signing_algo)
        .await
        .map_err(signature_error_response)?;

    // Handle both Found and Unavailable results
    match result {
        SignatureLookupResult::Found(signature) => {
            let response: SignatureResponse = signature.into();
            serde_json::to_value(response)
                .map(ResponseJson)
                .map_err(|e| {
                    internal_error_response(format!("Failed to serialize signature response: {e}"))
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
                    internal_error_response(format!(
                        "Failed to serialize unavailable response: {e}"
                    ))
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
