use super::{
    alias::{attach_alias_header, resolve_attestation_alias},
    errors::{attestation_report_error_response, error_response},
    AttestationRouteState,
};
use crate::{
    middleware::auth::AuthenticatedApiKey, models::ErrorResponse, ohttp_gateway::OhttpAttestation,
};
use axum::{
    extract::{Query, State},
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Json as ResponseJson},
    Extension,
};
use inference_providers::{ProviderFilter, ProviderSource};
use serde::{Deserialize, Serialize};
use services::models::ModelCaller;
use utoipa::{IntoParams, ToSchema};

/// Anonymous report requests allowed to run at once on one instance. Any of
/// them can collect fresh gateway and model evidence: a nonce skips the report
/// cache, and without one a new `signing_address` (or any other part of the
/// cache key) misses it. Without a bound, anyone could keep the evidence
/// collectors busy. A cache hit holds its permit for milliseconds. Requests
/// with an API key do not take a permit.
pub(crate) const ANONYMOUS_REPORT_CONCURRENCY: usize = 8;

/// Seconds a client is told to wait when every anonymous permit is taken.
const ANONYMOUS_REPORT_RETRY_AFTER_SECS: u32 = 1;

/// Query parameters for attestation report
#[derive(Debug, Serialize, Deserialize, ToSchema, IntoParams)]
pub struct AttestationQuery {
    pub model: Option<String>,
    /// Select ml-dsa-65 or ml-dsa-87 for the gateway alone or with ephemeral model keys.
    pub signing_algo: Option<String>,
    pub nonce: Option<String>,
    pub signing_address: Option<String>,
    /// Request a process-scoped model key.
    pub key_mode: Option<String>,
    /// Include the TLS certificate SPKI fingerprint in the report-data binding.
    /// Include the verified TLS fingerprint in the gateway binding. Defaults to false.
    pub include_tls_fingerprint: Option<bool>,
    /// Restrict the report to a specific provider.
    /// Accepted values: `near` (NEAR AI's own TEE fleet), `chutes`, or `tinfoil` (attested third-party sources).
    /// NEAR reports include the model's healthy backends across its NEAR fleets.
    /// When omitted, the first successful source is used; sources are not mixed.
    pub provider: Option<String>,
}

/// Evidence item in NVIDIA payload
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct Evidence {
    pub certificate: String,
}

/// NVIDIA attestation payload
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct NvidiaPayload {
    pub nonce: String,
    pub evidence_list: Vec<Evidence>,
}

/// VPC information in attestation
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct VpcInfo {
    /// VPC server app ID
    pub vpc_server_app_id: Option<String>,
    /// VPC hostname of this node
    pub vpc_hostname: Option<String>,
}

/// Response for attestation report endpoint
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct DstackCpuQuote {
    /// The signing address used for the attestation
    pub signing_address: String,
    /// Encoded ML-DSA verification key, present only for PQ gateway quotes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signing_public_key: Option<String>,
    /// Algorithm used for the gateway attestation.
    pub signing_algo: String,
    /// The attestation quote in hexadecimal format
    pub intel_quote: String,
    /// The event log associated with the quote
    pub event_log: String,
    /// ML-DSA binds the entire key, TLS flag, optional fingerprint and nonce with SHA-512.
    /// Classical quotes store the nonce in the final 32 bytes.
    /// For classical quotes with TLS binding, the first 32 bytes are
    /// SHA-256(signing_address || tls_cert_fingerprint).
    pub report_data: String,
    /// The nonce used in the attestation request
    pub request_nonce: String,
    /// Application info from Dstack
    pub info: serde_json::Value,
    /// VPC information (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vpc: Option<VpcInfo>,
    /// SHA-256 hash of the TLS certificate's SPKI, if requested via include_tls_fingerprint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_cert_fingerprint: Option<String>,
}

impl From<services::attestation::models::DstackCpuQuote> for DstackCpuQuote {
    fn from(quote: services::attestation::models::DstackCpuQuote) -> Self {
        Self {
            signing_address: quote.signing_address,
            signing_public_key: quote.signing_public_key,
            signing_algo: quote.signing_algo,
            intel_quote: quote.intel_quote,
            event_log: quote.event_log,
            report_data: quote.report_data,
            request_nonce: quote.request_nonce,
            info: quote.info,
            vpc: quote.vpc.map(|v| VpcInfo {
                vpc_server_app_id: v.vpc_server_app_id,
                vpc_hostname: v.vpc_hostname,
            }),
            tls_cert_fingerprint: quote.tls_cert_fingerprint,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct AttestationResponse {
    pub gateway_attestation: DstackCpuQuote,
    /// Model reports from the selected source. NEAR includes each discovered
    /// backend's evidence; distinct backends can share a signing public key.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub model_attestations: Vec<serde_json::Map<String, serde_json::Value>>,
    /// PEM-encoded TLS certificate read from `TLS_CERT_PATH` when `include_tls_fingerprint=true`.
    /// `report_data` binds `tls_cert_fingerprint` (the SHA-256 hash of the TLS SPKI) together with
    /// `signing_address`, not the PEM bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_certificate: Option<String>,
    /// Hex-encoded OHTTP key configuration (RFC 9458). Present only when OHTTP_ENABLED=true.
    /// Legacy flat field; mirrors `ohttp_attestation.key_config` when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ohttp_key_config: Option<String>,
    /// OHTTP key attestation payload. Includes an Ed25519 signature over the decoded
    /// `key_config` bytes so clients can verify the HPKE key is bound to the TEE.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ohttp_attestation: Option<OhttpAttestation>,
}

impl From<services::attestation::models::AttestationReport> for AttestationResponse {
    fn from(report: services::attestation::models::AttestationReport) -> Self {
        Self {
            gateway_attestation: report.gateway_attestation.into(),
            model_attestations: report.model_attestations,
            tls_certificate: report.tls_certificate,
            ohttp_key_config: None,
            ohttp_attestation: None,
        }
    }
}

/// Get attestation report
///
/// Get hardware attestation report for TEE verification. The API key is
/// optional, so a client can verify the gateway before it sends any
/// credential. Without a key, listed models only; with one, also the unlisted
/// models the key's organization may use. A key that is sent must be valid.
/// Report retrieval is non-billable — no usage or billing records are created.
///
/// With `model=...&provider=chutes`, the Chutes entry in `model_attestations` includes
/// `quote_b64`, `certificate_b64`, `e2e_pubkey`, `nonce`, and `gpu_evidence` for
/// the selected verified instance. `gpu_evidence` preserves every GPU's `arch`,
/// `certificate` (base64 device certificate chain), and `evidence` (base64 SPDM
/// evidence) from the same evidence request as the CPU quote and certificate.
/// `gpu_verdict` remains available as verification metadata.
///
/// The GPU challenge is `SHA256(UTF8(nonce + e2e_pubkey))`, using the returned
/// nonce's hex text and public key's base64 text without decoding either input.
/// Pass the hex-encoded digest as the NVIDIA verification nonce; it is also bound
/// into the CPU quote's `report_data[0:32]`. The raw client nonce is not the GPU
/// challenge.
#[utoipa::path(
    get,
    path = "/v1/attestation/report",
    params(
        AttestationQuery
    ),
    responses(
        (status = 200, description = "Attestation report retrieved", body = AttestationResponse),
        (status = 400, description = "Invalid nonce, signing_algo or provider, unknown model (a model the caller may not use is reported as unknown), or a model that cannot be attested", body = ErrorResponse),
        (status = 401, description = "An API key was sent and is invalid", body = ErrorResponse),
        (status = 404, description = "No backend serving the model has the requested signing_address", body = ErrorResponse),
        (status = 429, description = "Too many anonymous requests in progress; retry after `Retry-After` seconds or send an API key", body = ErrorResponse),
        (status = 503, description = "No provider can attest the model, or a provider failed", body = ErrorResponse)
    ),
    security(
        (),
        ("api_key" = [])
    ),
    tag = "Attestation"
)]
pub async fn get_attestation_report(
    Query(params): Query<AttestationQuery>,
    State(state): State<AttestationRouteState>,
    api_key: Option<Extension<AuthenticatedApiKey>>,
    headers: HeaderMap,
) -> Result<axum::response::Response, (StatusCode, ResponseJson<ErrorResponse>)> {
    // An unlisted model has a report only for an organization that may use it.
    let caller = match api_key {
        Some(Extension(api_key)) => ModelCaller::Organization(api_key.organization.id.0),
        None => ModelCaller::Anonymous,
    };
    // Held until the report is built.
    let _report_permit = if caller == ModelCaller::Anonymous {
        match state.anonymous_reports.clone().try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => return Ok(anonymous_reports_busy()),
        }
    } else {
        None
    };
    let alias_resolved = resolve_attestation_alias(
        params.model.as_deref(),
        &state.models_service,
        caller,
        &headers,
    )
    .await?;
    let provider_filter = match params
        .provider
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None => None,
        Some("near") => Some(ProviderFilter::Near),
        Some("chutes") => Some(ProviderFilter::Source(ProviderSource::Chutes)),
        Some("tinfoil") => Some(ProviderFilter::Source(ProviderSource::Tinfoil)),
        Some(unknown) => {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                format!(
                    "Unknown provider '{unknown}'. Accepted values: 'near', 'chutes', 'tinfoil'."
                ),
                "invalid_request_error",
                Some("provider"),
            ));
        }
    };

    let report = if let Some(mode) = params.key_mode.as_deref() {
        let signing_algo = params
            .signing_algo
            .as_deref()
            .unwrap_or("ecdsa")
            .to_ascii_lowercase();
        let valid = mode == "ephemeral"
            && matches!(signing_algo.as_str(), "ed25519" | "ecdsa" | "ml-dsa-65" | "ml-dsa-87")
            && matches!(provider_filter, None | Some(ProviderFilter::Near))
            && !params.include_tls_fingerprint.unwrap_or(false);
        let (Some(model), Some(nonce), true) = (params.model, params.nonce, valid) else {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "Ephemeral attestation requires a model, caller nonce, supported signing algorithm, provider near, and no TLS fingerprint"
                    .to_string(),
                "invalid_request_error",
                Some("key_mode"),
            ));
        };

        state
            .attestation_service
            .get_ephemeral_attestation_report(
                model,
                signing_algo,
                nonce,
                params.signing_address,
                caller,
            )
            .await
    } else {
        state
            .attestation_service
            .get_attestation_report(
                params.model,
                params.signing_algo,
                params.nonce,
                params.signing_address,
                params.include_tls_fingerprint.unwrap_or(false),
                provider_filter,
                caller,
            )
            .await
    }
    .map_err(attestation_report_error_response)?;

    let mut response: AttestationResponse = report.into();
    if let Some(ohttp) = &state.ohttp_attestation {
        response.ohttp_key_config = Some(ohttp.key_config.clone());
        response.ohttp_attestation = Some(ohttp.clone());
    }
    let mut http_response = axum::response::IntoResponse::into_response(ResponseJson(response));
    if let Some((requested, canonical)) = alias_resolved {
        attach_alias_header(&mut http_response, &requested, &canonical);
    }
    Ok(http_response)
}

fn anonymous_reports_busy() -> axum::response::Response {
    tracing::debug!("Anonymous attestation report refused: all permits in use");
    (
        StatusCode::TOO_MANY_REQUESTS,
        [(
            RETRY_AFTER,
            HeaderValue::from(ANONYMOUS_REPORT_RETRY_AFTER_SECS),
        )],
        ResponseJson(ErrorResponse::new(
            "Too many anonymous attestation requests are in progress. \
             Retry shortly, or send an API key."
                .to_string(),
            "rate_limit_exceeded".to_string(),
        )),
    )
        .into_response()
}

#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct VerifyRequest {
    pub request_hash: Option<String>,
}

/// Quote response containing gateway quote and allowlist
#[derive(Debug, Serialize, ToSchema)]
pub struct QuoteResponse {
    /// The attestation quote in hexadecimal format
    pub intel_quote: String,
    /// The event log associated with the quote
    pub event_log: String,
}

impl From<services::attestation::models::DstackCpuQuote> for QuoteResponse {
    fn from(response: services::attestation::models::DstackCpuQuote) -> Self {
        Self {
            intel_quote: response.intel_quote,
            event_log: response.event_log,
        }
    }
}
