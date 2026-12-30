use serde::{Deserialize, Serialize};
/// Error types for attestation operations
#[derive(Debug, Clone, thiserror::Error)]
pub enum AttestationError {
    #[error("Signature not found: {0}")]
    SignatureNotFound(String),

    #[error("Provider error: {0}")]
    ProviderError(String),

    #[error("Repository error: {0}")]
    RepositoryError(String),

    #[error("Client error: {0}")]
    ClientError(String),

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// The requested model is neither a catalog model name nor an alias. The
    /// message matches the one `/v1/chat/completions` returns for this case.
    #[error("Model '{0}' not found. It's not a valid model name or alias.")]
    UnknownModel(String),

    /// No backend serving the model has the requested signing address.
    #[error("Signing address not found: {0}")]
    SigningAddressNotFound(String),

    /// No provider is registered, or none is serving, for the model.
    #[error("No provider is available for model '{0}'")]
    NoProviderForModel(String),

    /// The model can never be attested, so asking for its attestation is a
    /// request the caller should not make.
    #[error("Attestation is not available for model '{0}'")]
    AttestationNotSupported(String),

    #[error("Internal error: {0}")]
    InternalError(String),

    #[error("ITA attestation is unavailable: {reason}")]
    ItaUnavailable { reason: String },

    #[error("ITA rate limited")]
    ItaRateLimited { retry_after: Option<String> },

    #[error("ITA request timed out")]
    ItaTimeout,

    #[error("ITA upstream error: {reason}")]
    ItaBadUpstream { reason: String },

    /// Evidence the service collected cannot be used (malformed, bound to the
    /// wrong nonce, report data mismatch). A failure on our side.
    #[error("ITA evidence is invalid: {reason}")]
    ItaInvalidEvidence { reason: String },

    /// The model's provider does not offer evidence the verifier accepts.
    #[error("The model's provider does not offer ITA-compatible evidence")]
    ItaUnsupportedProviderEvidence,

    /// The verifier refused the request, and the caller had supplied policy
    /// parameters that can cause that.
    #[error("ITA rejected the request: {reason}")]
    ItaRequestRejected { reason: String },

    /// A signature with the same id and algorithm is already stored for
    /// another owner, or with no owner. The existing row is left unchanged.
    #[error("Signature is already stored for another owner")]
    OwnerConflict,

    /// No signature is stored for the id, and the platform reports that the
    /// caller's own stream for it ended with a client disconnect. Only a
    /// repository reading from the platform returns it; the service turns it
    /// into the `STREAM_DISCONNECTED` answer, so it never reaches a route.
    #[error("Stream disconnected before a signature was stored")]
    StreamDisconnected,
}

impl From<inference_providers::models::AttestationError> for AttestationError {
    /// Keep what the provider layer knows: a missing signer and a missing
    /// provider are told apart from a failed fetch.
    fn from(error: inference_providers::models::AttestationError) -> Self {
        use inference_providers::models::AttestationError as Provider;
        match error {
            Provider::SigningAddressNotFound(address) => {
                AttestationError::SigningAddressNotFound(address)
            }
            Provider::ProviderNotFound(model) => AttestationError::NoProviderForModel(model),
            Provider::NotSupported(model) => AttestationError::AttestationNotSupported(model),
            other @ (Provider::FetchError(_)
            | Provider::InvalidResponse(_)
            | Provider::Unknown(_)) => AttestationError::ProviderError(other.to_string()),
        }
    }
}

impl AttestationError {
    /// A constant label for logs. The variants' messages can carry ids or
    /// upstream error text, so logs use this instead of the error itself.
    pub fn kind(&self) -> &'static str {
        match self {
            AttestationError::SignatureNotFound(_) => "signature_not_found",
            AttestationError::ProviderError(_) => "provider_error",
            AttestationError::RepositoryError(_) => "repository_error",
            AttestationError::ClientError(_) => "client_error",
            AttestationError::InvalidParameter(_) => "invalid_parameter",
            AttestationError::UnknownModel(_) => "unknown_model",
            AttestationError::SigningAddressNotFound(_) => "signing_address_not_found",
            AttestationError::NoProviderForModel(_) => "no_provider_for_model",
            AttestationError::AttestationNotSupported(_) => "attestation_not_supported",
            AttestationError::InternalError(_) => "internal_error",
            AttestationError::ItaUnavailable { .. } => "ita_unavailable",
            AttestationError::ItaRateLimited { .. } => "ita_rate_limited",
            AttestationError::ItaTimeout => "ita_timeout",
            AttestationError::ItaBadUpstream { .. } => "ita_bad_upstream",
            AttestationError::ItaInvalidEvidence { .. } => "ita_invalid_evidence",
            AttestationError::ItaUnsupportedProviderEvidence => "ita_unsupported_provider_evidence",
            AttestationError::ItaRequestRejected { .. } => "ita_request_rejected",
            AttestationError::OwnerConflict => "owner_conflict",
            AttestationError::StreamDisconnected => "stream_disconnected",
        }
    }
}

/// Result of looking up a signature that includes fallback cases
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SignatureLookupResult {
    /// Signature found successfully
    Found(ChatSignature),
    /// Signature unavailable (e.g., due to client disconnect)
    Unavailable { error_code: String, message: String },
}

/// Which key produced a stored chat signature.
///
/// The two kinds sign different payloads:
/// - [`SignatureKind::ProviderTee`]: the model signs a classical hash pair
///   with the model ID or a versioned ML-DSA receipt covering the encrypted bodies.
/// - [`SignatureKind::Gateway`]: signed by the cloud-api gateway TEE over
///   the body digest pair (also bound to the response ID for ML-DSA), covering the exact bytes the client
///   received. Used when the gateway rewrites the stream (usage accounting or
///   stripping, redaction), so the provider's byte-exact signature can no
///   longer match, and for attested providers without per-response signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignatureKind {
    /// Signed by the model-serving TEE (provider signature, stored verbatim).
    ProviderTee,
    /// Signed by the cloud-api gateway TEE over the client-visible bytes.
    Gateway,
}

impl SignatureKind {
    /// Database string representation (matches the serde snake_case form).
    pub fn as_str(&self) -> &'static str {
        match self {
            SignatureKind::ProviderTee => "provider_tee",
            SignatureKind::Gateway => "gateway",
        }
    }

    /// Parse the database string representation. Returns `None` for unknown
    /// values so an unexpected row degrades to "kind unknown" instead of
    /// failing the whole signature lookup.
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "provider_tee" => Some(SignatureKind::ProviderTee),
            "gateway" => Some(SignatureKind::Gateway),
            _ => None,
        }
    }
}

/// The organization and workspace of the API key that created a signature.
///
/// Taken only from the authenticated API key, never from request content.
/// Stored signatures are read within the caller's organization. Ownership
/// stays separate from [`ChatSignature`], which is returned to customers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignatureOwner {
    /// Explicit selection for gateway receipts only. Provider receipts keep their own signer.
    pub gateway_profile: Option<super::GatewayProfile>,
    pub organization_id: uuid::Uuid,
    pub workspace_id: uuid::Uuid,
}

/// The request and attempt whose usage event bills the response a signature is for: the
/// `request_id` and `attempt` of that event, taken from the request's usage and nowhere else.
///
/// Not part of [`ChatSignature`], which is returned to customers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignatureRequest {
    pub request_id: uuid::Uuid,
    pub attempt: u16,
}

/// Chat signature for cryptographic verification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSignature {
    /// The text being signed (typically contains hashes)
    pub text: String,
    /// The cryptographic signature
    pub signature: String,
    /// The address that created the signature
    pub signing_address: String,
    /// The signing algorithm used (e.g., "ecdsa")
    pub signing_algo: String,
    /// Which key produced this signature. `None` for rows stored before the
    /// kind was recorded (their provenance is unknown — both provider-TEE and
    /// gateway writes predate the column), so it is surfaced as absent rather
    /// than guessed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_kind: Option<SignatureKind>,
}

/// VPC (Virtual Private Cloud) metadata included in attestation reports
/// This information is helpful to identify the VPC server and this VPC node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VpcInfo {
    /// VPC server app ID
    pub vpc_server_app_id: Option<String>,
    /// VPC hostname of this node
    pub vpc_hostname: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// The report data that contains signing address and nonce
    #[serde(default)]
    pub report_data: String,
    /// The nonce used in the attestation request
    pub request_nonce: String,
    /// Application info from Dstack
    pub info: serde_json::Value,
    /// VPC information (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vpc: Option<VpcInfo>,
    /// SHA-256 hash of the TLS certificate's SPKI, if requested.
    /// Classical quotes bind this in the first half. ML-DSA binds it in the full digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_cert_fingerprint: Option<String>,
}

impl DstackCpuQuote {
    pub fn from_quote_and_nonce(
        signing_address: String,
        signing_algo: String,
        vpc: Option<VpcInfo>,
        info: dstack_sdk::dstack_client::InfoResponse,
        quote: dstack_sdk::dstack_client::GetQuoteResponse,
        nonce: String,
        tls_cert_fingerprint: Option<String>,
    ) -> Self {
        Self {
            signing_address,
            signing_public_key: None,
            signing_algo,
            intel_quote: quote.quote,
            event_log: quote.event_log,
            report_data: quote.report_data,
            request_nonce: nonce,
            info: serde_json::to_value(info).unwrap_or_default(),
            vpc,
            tls_cert_fingerprint,
        }
    }
}

// `Clone` so the no-nonce report cache can store an `Arc<AttestationReport>` and
// hand owned copies back to the trait method (which returns by value).
#[derive(Clone)]
pub struct AttestationReport {
    pub gateway_attestation: DstackCpuQuote,
    pub model_attestations: Vec<serde_json::Map<String, serde_json::Value>>,
    pub tls_certificate: Option<String>,
}
