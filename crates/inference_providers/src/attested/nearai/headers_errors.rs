//! Request headers, chat payload preparation and upstream error mapping.

use super::fleet::Fleet;
use super::{
    encryption_headers, placement_headers, tracing_headers, CACHE_SALT_HEADER, INCLUDE_USAGE_HEADER,
};
use crate::{
    ChatCompletionParams, CompletionError, EmbeddingError, ImageGenerationError,
    PrivacyClassifyError, RerankError, ScoreError,
};
use reqwest::header::HeaderValue;

pub(super) enum NonChatEndpoint {
    ImageGeneration,
    Score,
    Rerank,
    Embeddings,
}

impl NonChatEndpoint {
    pub(super) fn path(&self) -> &'static str {
        match self {
            Self::ImageGeneration => "/v1/images/generations",
            Self::Score => "/v1/score",
            Self::Rerank => "/v1/rerank",
            Self::Embeddings => "/v1/embeddings",
        }
    }
}

/// Request body variant sent to a NEAR backend: raw client wire bytes when
/// verbatim forwarding is active, or serialized `ChatCompletionParams` otherwise.
pub(super) enum ChatRequestBody<'a> {
    Raw(bytes::Bytes),
    Json(&'a ChatCompletionParams),
}

impl ChatRequestBody<'_> {
    pub(super) fn apply(self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            Self::Raw(bytes) => builder.body(bytes),
            Self::Json(params) => builder.json(params),
        }
    }
}

/// Prepared chat completion payload that can dispatch either verbatim raw wire
/// bytes (with header-carried `cache_salt` / `include_usage`, no `X-Request-Hash`)
/// to upgraded backends or serialized JSON (with `X-Request-Hash`) to legacy
/// backends during a mixed-fleet rollout.
pub(super) struct PreparedChatPayload {
    pub(super) base_headers: reqwest::header::HeaderMap,
    pub(super) request_hash_header: HeaderValue,
    pub(super) params: ChatCompletionParams,
    pub(super) raw_body: Option<bytes::Bytes>,
    pub(super) cache_salt_header: Option<HeaderValue>,
    pub(super) is_stream: bool,
}

impl PreparedChatPayload {
    pub(super) fn is_e2ee_v4(&self) -> bool {
        self.base_headers
            .get("X-Encryption-Version")
            .and_then(|v| v.to_str().ok())
            == Some("4")
    }

    pub(super) fn headers_and_body(
        &self,
        supports_verbatim: bool,
    ) -> Result<(reqwest::header::HeaderMap, ChatRequestBody<'_>), CompletionError> {
        let mut headers = self.base_headers.clone();
        let is_e2ee_v4 = self.is_e2ee_v4();
        if supports_verbatim || is_e2ee_v4 {
            if let Some(raw) = &self.raw_body {
                if let Some(salt) = &self.cache_salt_header {
                    headers.insert(CACHE_SALT_HEADER, salt.clone());
                }
                if self.is_stream {
                    headers.insert(INCLUDE_USAGE_HEADER, HeaderValue::from_static("true"));
                }
                return Ok((headers, ChatRequestBody::Raw(raw.clone())));
            }
            if is_e2ee_v4 {
                return Err(CompletionError::CompletionError(
                    "E2EE v4 requires unmodified raw request bytes".to_string(),
                ));
            }
            return Ok((headers, ChatRequestBody::Json(&self.params)));
        }
        headers.insert("X-Request-Hash", self.request_hash_header.clone());
        Ok((headers, ChatRequestBody::Json(&self.params)))
    }
}

/// Convert any displayable error to ImageGenerationError::GenerationError
pub(super) fn to_image_gen_error<E: std::fmt::Display>(e: E) -> ImageGenerationError {
    ImageGenerationError::GenerationError(e.to_string())
}

/// Convert any displayable error to RerankError::GenerationError
pub(super) fn to_rerank_error<E: std::fmt::Display>(e: E) -> RerankError {
    RerankError::GenerationError(e.to_string())
}

/// Convert any displayable error to ScoreError::GenerationError
pub(super) fn to_score_error<E: std::fmt::Display>(e: E) -> ScoreError {
    ScoreError::GenerationError(e.to_string())
}

/// Convert any displayable error to EmbeddingError::RequestFailed
pub(super) fn to_embedding_error<E: std::fmt::Display>(e: E) -> EmbeddingError {
    EmbeddingError::RequestFailed(e.to_string())
}

/// Convert any displayable error to PrivacyClassifyError::RequestFailed
pub(super) fn to_privacy_classify_error<E: std::fmt::Display>(e: E) -> PrivacyClassifyError {
    PrivacyClassifyError::RequestFailed(e.to_string())
}

/// Format an error including its full `source()` chain.
///
/// `reqwest::Error`'s `Display` impl returns only the outer wrapper
/// (e.g. `"error sending request for url (...)"`). The underlying cause —
/// `"connection closed before message completed"`, `"broken pipe"`,
/// hyper/h2 stream resets, rustls handshake errors — lives in
/// `source()` and is otherwise discarded when we convert to
/// `CompletionError::CompletionError(String)`. Walk the chain so the
/// transport-level reason ends up in logs.
pub(super) fn completion_error_kind(error: &CompletionError) -> &'static str {
    match error {
        CompletionError::Admission { .. } => "admission",
        CompletionError::CompletionError(_) => "completion_error",
        CompletionError::HttpError { .. } => "http_error",
        CompletionError::InvalidResponse(_) => "invalid_response",
        CompletionError::Unknown(_) => "unknown",
        CompletionError::ClientMediaError(_) => "client_media_error",
        CompletionError::NoPubKeyProvider(_) => "no_pub_key_provider",
        CompletionError::E2eeReplay(_) => "e2ee_replay",
        CompletionError::Timeout { .. } => "timeout",
    }
}

/// Build a typed `CompletionError` from an upstream HTTP non-2xx response,
/// classifying `400` + `error.code == "e2ee_replay"` as `CompletionError::E2eeReplay`
/// so retry and fallback logic never relies on error-message substring matching.
pub(super) fn classify_upstream_http_error(status_code: u16, error_text: &str) -> CompletionError {
    let message = crate::extract_error_message(error_text);
    if status_code == 400 && crate::extract_error_code(error_text).as_deref() == Some("e2ee_replay")
    {
        return CompletionError::E2eeReplay(message);
    }
    CompletionError::HttpError {
        status_code,
        message,
        is_external: false,
    }
}

pub(super) fn map_non_chat_dispatch_error<E>(
    err: CompletionError,
    http_err: fn(u16, String) -> E,
    replay_err: fn(String) -> E,
    other_err: fn(String) -> E,
) -> E {
    match err {
        CompletionError::HttpError {
            status_code,
            message,
            ..
        } => http_err(status_code, message),
        CompletionError::E2eeReplay(message) => replay_err(message),
        CompletionError::NoPubKeyProvider(message) => http_err(421, message),
        CompletionError::Admission {
            status_code,
            message,
        } => http_err(status_code, message),
        other => other_err(other.to_string()),
    }
}

/// True when a `reqwest::Error` is a guaranteed pre-execution connect or TLS
/// SPKI-fingerprint rejection (safe to clear stale index client and retry once
/// even for E2EE v4). Read timeouts and post-write resets return `false`.
pub(super) fn is_reqwest_pre_execution_connect_error(e: &reqwest::Error) -> bool {
    let msg = e.to_string();
    (!e.is_timeout() || e.is_connect())
        && (e.is_connect()
            || msg.contains("does not match any attested fingerprint")
            || msg.contains("TLS connections blocked"))
}

pub(super) fn headers_are_e2ee_v4(headers: &reqwest::header::HeaderMap) -> bool {
    headers
        .get("X-Encryption-Version")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "4")
}

pub(super) fn format_error_chain<E: std::error::Error>(e: &E) -> String {
    let mut out = e.to_string();
    let mut source: Option<&dyn std::error::Error> = e.source();
    while let Some(err) = source {
        out.push_str(": caused by: ");
        out.push_str(&err.to_string());
        source = err.source();
    }
    out
}

/// Send the authenticated request's ids as `X-Request-Id`, `X-Org-Id` and
/// `X-Workspace-Id`, when a request is in scope. Called only on inference
/// requests and the signature fetch for a request's own completion, never on
/// discovery, attestation or model-list calls.
///
/// When the current span carries a valid OpenTelemetry context, the W3C
/// `traceparent` header is sent too (never `tracestate`). Without an enabled
/// tracer there is no valid context and nothing is added.
pub(super) fn insert_tracing_context_headers(headers: &mut reqwest::header::HeaderMap) {
    if let Some(traceparent) = crate::tracing_context::current_traceparent() {
        if let Ok(value) = HeaderValue::from_str(&traceparent) {
            headers.insert("traceparent", value);
        }
    }
    let Some(context) = crate::tracing_context::current_tracing_context() else {
        return;
    };
    for (name, id) in [
        ("X-Request-Id", context.request_id),
        ("X-Org-Id", context.org_id),
        ("X-Workspace-Id", context.workspace_id),
    ] {
        // A UUID's hyphenated form is always a valid header value.
        if let Ok(value) = HeaderValue::from_str(&id.to_string()) {
            headers.insert(name, value);
        }
    }
}

impl Fleet {
    /// Build base HTTP request headers (Content-Type + bearer auth).
    pub(super) fn build_headers(&self) -> Result<reqwest::header::HeaderMap, String> {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("Content-Type", HeaderValue::from_static("application/json"));

        if let Some(ref api_key) = self.config.api_key {
            let auth_value = format!("Bearer {api_key}");
            let header_value = HeaderValue::from_str(&auth_value)
                .map_err(|e| format!("Invalid API key format: {e}"))?;
            headers.insert("Authorization", header_value);
        }

        Ok(headers)
    }

    /// Whether a CompletionError is a connection/transport failure (vs an
    /// HTTP-level error from the backend).
    pub(super) fn is_connection_error(err: &CompletionError) -> bool {
        match err {
            CompletionError::CompletionError(msg) => {
                msg.contains("error sending request")
                    || msg.contains("connection closed")
                    || msg.contains("connection reset")
                    || msg.contains("broken pipe")
                    || msg.contains("does not match any attested fingerprint")
                    || msg.contains("TLS connections blocked")
            }
            _ => false,
        }
    }

    /// True for errors that guarantee the upstream never received the HTTP
    /// request (connect failure or SPKI-fingerprint mismatch before TLS
    /// handshake completed). Safe to clear and retry once for E2EE v4.
    pub(super) fn is_v4_pre_execution_connect_error(err: &CompletionError) -> bool {
        match err {
            CompletionError::CompletionError(msg) => {
                msg.contains("does not match any attested fingerprint")
                    || msg.contains("TLS connections blocked")
                    || msg.contains("tcp connect error")
                    || msg.contains("Connection refused")
            }
            _ => false,
        }
    }

    /// Move encryption values out of `extra` and onto HTTP headers, returning the
    /// `x_model_pub_key` pin that was removed.
    ///
    /// Chat and non-chat dispatch use the pin to select a backend holding the key.
    pub(super) fn prepare_encryption_headers(
        &self,
        headers: &mut reqwest::header::HeaderMap,
        extra: &mut std::collections::HashMap<String, serde_json::Value>,
    ) -> Option<String> {
        // Extract and forward x_signing_algo as HTTP header, then remove from extra
        if let Some(algo) = extra
            .remove(encryption_headers::SIGNING_ALGO)
            .as_ref()
            .and_then(|v| v.as_str())
        {
            if let Ok(value) = HeaderValue::from_str(algo) {
                headers.insert("X-Signing-Algo", value);
            }
        }

        // Extract and forward x_client_pub_key as HTTP header, then remove from extra
        if let Some(pub_key) = extra
            .remove(encryption_headers::CLIENT_PUB_KEY)
            .as_ref()
            .and_then(|v| v.as_str())
        {
            if let Ok(value) = HeaderValue::from_str(pub_key) {
                headers.insert("X-Client-Pub-Key", value);
            }
        }

        // Retain the routing pin for affinity and ephemeral header forwarding.
        let pinned_pub_key = extra
            .remove(encryption_headers::MODEL_PUB_KEY)
            .and_then(|value| value.as_str().map(str::to_string));

        // Retired routing keys are denied: a client-supplied value never
        // reaches the serialized request body or an HTTP header.
        for key in placement_headers::LEGACY_DENIED_EXTRA_KEYS {
            extra.remove(key);
        }

        // Extract and forward x_encryption_version as HTTP header, then remove from extra
        if let Some(version) = extra
            .remove(encryption_headers::ENCRYPTION_VERSION)
            .as_ref()
            .and_then(|v| v.as_str())
        {
            if let Ok(value) = HeaderValue::from_str(version) {
                headers.insert("X-Encryption-Version", value);
            }
        }

        // Extract and forward x_encrypt_all_fields as HTTP header, then remove from extra
        if let Some(val) = extra
            .remove(encryption_headers::ENCRYPT_ALL_FIELDS)
            .as_ref()
            .and_then(|v| v.as_str())
        {
            if let Ok(value) = HeaderValue::from_str(val) {
                headers.insert("X-Encrypt-All-Fields", value);
            }
        }

        if extra
            .remove(encryption_headers::KEY_MODE)
            .as_ref()
            .and_then(|mode| mode.as_str())
            == Some("ephemeral")
        {
            headers.insert("X-Key-Mode", HeaderValue::from_static("ephemeral"));
            if let Some(key) = pinned_pub_key
                .as_deref()
                .and_then(|key| HeaderValue::from_str(key).ok())
            {
                headers.insert("X-Model-Pub-Key", key);
            }
        }

        pinned_pub_key
    }

    pub(super) fn prepare_priority_header(
        headers: &mut reqwest::header::HeaderMap,
        params: &mut ChatCompletionParams,
    ) {
        headers.insert(
            "x-nearai-priority",
            HeaderValue::from(params.request_priority),
        );
        params.strip_client_priority();
    }

    /// Set the tracing headers on an inference request and drop the tracing
    /// keys from `extra` so they never reach the JSON body.
    ///
    /// The ids come only from the authenticated request in scope
    /// ([`crate::tracing_context`]); a key of the same name in `extra` (for
    /// example a field in a client's chat body) is discarded, never sent.
    /// Independent of `prepare_encryption_headers` — call order does not matter.
    pub(super) fn prepare_tracing_headers(
        &self,
        headers: &mut reqwest::header::HeaderMap,
        extra: &mut std::collections::HashMap<String, serde_json::Value>,
    ) {
        for key in [
            tracing_headers::REQUEST_ID,
            tracing_headers::ORG_ID,
            tracing_headers::WORKSPACE_ID,
        ] {
            extra.remove(key);
        }
        insert_tracing_context_headers(headers);
    }
}
