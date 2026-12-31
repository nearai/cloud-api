mod attestation;
pub mod ephemeral;
mod fleet;
mod prefix_router;
#[cfg(test)]
mod signature_recovery_tests;
#[cfg(test)]
mod systemone_tests;
#[cfg(test)]
mod tracing_context_tests;
#[cfg(test)]
mod verbatim_tests;

use crate::spki_verifier::{FingerprintState, SharedTlsRoots};
use crate::{
    is_client_audio_input_status, models::StreamOptions, sse_parser::new_sse_parser,
    AttestationError, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, BackendVerifyError, ChatCompletionParams, ChatCompletionResponse,
    ChatCompletionResponseWithBytes, ChatSignature, CompletionError, CompletionParams,
    EmbeddingError, ImageEditError, ImageEditParams, ImageEditResponseWithBytes,
    ImageGenerationError, ImageGenerationParams, ImageGenerationResponse,
    ImageGenerationResponseWithBytes, InferenceProvider, ListModelsError, ModelInfo,
    ModelsResponse, PrivacyClassifyError, RerankError, RerankParams, RerankResponse, SSEEvent,
    ScoreError, ScoreParams, ScoreResponse, StreamingResult, StreamingResultExt, SystemOneRequest,
    SystemOneResponseWithBytes,
};
use async_trait::async_trait;
use fleet::Fleet;
use prefix_router::PrefixRouter;
use reqwest::{header::HeaderValue, Client};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

/// Response header advertised by `inference-proxy` builds that hash received
/// wire bodies directly (never honoring `X-Request-Hash`) and accept
/// `X-NearAI-Include-Usage` and `X-NearAI-Cache-Salt` from trusted gateways.
pub const VERBATIM_REQUEST_HEADER: &str = "x-nearai-verbatim-request";

/// Trusted-gateway header asking a verbatim-capable `inference-proxy` to inject
/// streaming usage options (`include_usage` and `continuous_usage_stats`)
/// after hashing the wire request body.
pub const INCLUDE_USAGE_HEADER: &str = "x-nearai-include-usage";

/// Trusted-gateway header passing the organization-scoped `cache_salt` to a
/// verbatim-capable `inference-proxy` so it can inject `cache_salt` post-hash.
pub const CACHE_SALT_HEADER: &str = "x-nearai-cache-salt";

/// True when an upstream HTTP response advertises verbatim request forwarding.
pub fn response_supports_verbatim_request(response: &reqwest::Response) -> bool {
    response
        .headers()
        .get(VERBATIM_REQUEST_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "1")
}

enum NonChatEndpoint {
    ImageGeneration,
    Score,
    Rerank,
    Embeddings,
}

impl NonChatEndpoint {
    fn path(&self) -> &'static str {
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
enum ChatRequestBody<'a> {
    Raw(bytes::Bytes),
    Json(&'a ChatCompletionParams),
}

impl ChatRequestBody<'_> {
    fn apply(self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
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
struct PreparedChatPayload {
    base_headers: reqwest::header::HeaderMap,
    request_hash_header: HeaderValue,
    params: ChatCompletionParams,
    raw_body: Option<bytes::Bytes>,
    cache_salt_header: Option<HeaderValue>,
    is_stream: bool,
}

impl PreparedChatPayload {
    fn is_e2ee_v4(&self) -> bool {
        self.base_headers
            .get("X-Encryption-Version")
            .and_then(|v| v.to_str().ok())
            == Some("4")
    }

    fn headers_and_body(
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
fn to_image_gen_error<E: std::fmt::Display>(e: E) -> ImageGenerationError {
    ImageGenerationError::GenerationError(e.to_string())
}

/// Convert any displayable error to RerankError::GenerationError
fn to_rerank_error<E: std::fmt::Display>(e: E) -> RerankError {
    RerankError::GenerationError(e.to_string())
}

/// Convert any displayable error to ScoreError::GenerationError
fn to_score_error<E: std::fmt::Display>(e: E) -> ScoreError {
    ScoreError::GenerationError(e.to_string())
}

/// Convert any displayable error to EmbeddingError::RequestFailed
fn to_embedding_error<E: std::fmt::Display>(e: E) -> EmbeddingError {
    EmbeddingError::RequestFailed(e.to_string())
}

/// Backoff schedule for retrying a signature fetch that returned 404 on every
/// reachable backend. The backend signs in a background task that finalizes
/// *after* the final stream chunk, then caches the signature; cloud-api fetches
/// in the hot path the instant the stream ends, so an initial 404 ("Chat id not
/// found or expired") is usually a race — the signature lands a few ms later —
/// not a permanent miss.
///
/// Index = number of attempts already completed (0 = wait before the 2nd
/// attempt). The array length bounds retries to `len + 1` total attempts, and
/// the sum (350ms) caps the extra hot-path latency well under the caller's 5s
/// FINALIZE_TIMEOUT. Non-404 statuses and transport errors are definitive and
/// never reach this path.
const SIGNATURE_FETCH_BACKOFFS_MS: [u64; 2] = [100, 250];

/// Backoff to wait before the next signature-fetch retry, or `None` once
/// retries are exhausted. See [`SIGNATURE_FETCH_BACKOFFS_MS`].
fn signature_fetch_backoff(completed_attempts: usize) -> Option<Duration> {
    SIGNATURE_FETCH_BACKOFFS_MS
        .get(completed_attempts)
        .map(|ms| Duration::from_millis(*ms))
}

/// Convert any displayable error to PrivacyClassifyError::RequestFailed
fn to_privacy_classify_error<E: std::fmt::Display>(e: E) -> PrivacyClassifyError {
    PrivacyClassifyError::RequestFailed(e.to_string())
}

/// Which connection a signature fetch uses.
enum SignatureConnection {
    /// The pooled, verified client of the chat's pinned index.
    Pooled,
    /// A new verified client for the given backend index.
    New { index: u64, client: Client },
}

fn deadline_error() -> CompletionError {
    CompletionError::Timeout {
        operation: "Signature fetch on a new connection".to_string(),
        timeout_seconds: 0,
    }
}

/// A failed signature request: a timeout is [`CompletionError::Timeout`], any
/// other transport failure is [`CompletionError::CompletionError`].
fn signature_transport_error(
    error: &reqwest::Error,
    operation: &str,
    timeout: Duration,
) -> CompletionError {
    if error.is_timeout() {
        return CompletionError::Timeout {
            operation: operation.to_string(),
            timeout_seconds: timeout.as_secs(),
        };
    }
    CompletionError::CompletionError(format!(
        "{operation} transport error: {}",
        format_error_chain(error)
    ))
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
fn completion_error_kind(error: &CompletionError) -> &'static str {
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
fn classify_upstream_http_error(status_code: u16, error_text: &str) -> CompletionError {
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

fn map_non_chat_dispatch_error<E>(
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
fn is_reqwest_pre_execution_connect_error(e: &reqwest::Error) -> bool {
    let msg = e.to_string();
    (!e.is_timeout() || e.is_connect())
        && (e.is_connect()
            || msg.contains("does not match any attested fingerprint")
            || msg.contains("TLS connections blocked"))
}

fn headers_are_e2ee_v4(headers: &reqwest::header::HeaderMap) -> bool {
    headers
        .get("X-Encryption-Version")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "4")
}

fn format_error_chain<E: std::error::Error>(e: &E) -> String {
    let mut out = e.to_string();
    let mut source: Option<&dyn std::error::Error> = e.source();
    while let Some(err) = source {
        out.push_str(": caused by: ");
        out.push_str(&err.to_string());
        source = err.source();
    }
    out
}

/// Request-body keys that name the tracing ids. Cloud-api no longer puts
/// them in `extra` (the ids travel in [`crate::tracing_context`]); every
/// provider still drops them so a client body field of the same name cannot
/// reach a backend or be taken for an authenticated id.
pub(crate) mod tracing_headers {
    pub const REQUEST_ID: &str = "x_request_id";
    pub const ORG_ID: &str = "x_org_id";
    pub const WORKSPACE_ID: &str = "x_workspace_id";
}

/// Send the authenticated request's ids as `X-Request-Id`, `X-Org-Id` and
/// `X-Workspace-Id`, when a request is in scope. Called only on inference
/// requests and the signature fetch for a request's own completion, never on
/// discovery, attestation or model-list calls.
///
/// When the current span carries a valid OpenTelemetry context, the W3C
/// `traceparent` header is sent too (never `tracestate`). Without an enabled
/// tracer there is no valid context and nothing is added.
fn insert_tracing_context_headers(headers: &mut reqwest::header::HeaderMap) {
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

/// Internal upstream routing headers, never taken from client input: a key of
/// either name in `params.extra` is dropped.
pub mod upstream_headers {
    /// The replica index on the target backend.
    pub const REPLICA_HINT: &str = "x-nearai-replica";
    /// The host id that goes with [`REPLICA_HINT`].
    pub const REPLICA_HINT_HOST: &str = "x-nearai-replica-host";

    /// Every header above: none may come from client input.
    pub(crate) const ALL: [&str; 2] = [REPLICA_HINT, REPLICA_HINT_HOST];
}

/// Encryption header keys used in params.extra for passing encryption information.
/// `pub(crate)` so other providers (e.g. the Chutes path) can strip/reject these
/// internal client-E2EE markers instead of hardcoding the strings.
pub(crate) mod encryption_headers {
    /// Key for signing algorithm (x-signing-algo header)
    pub const SIGNING_ALGO: &str = "x_signing_algo";
    /// Key for client public key (x-client-pub-key header)
    pub const CLIENT_PUB_KEY: &str = "x_client_pub_key";
    /// Key for model public key (x-model-pub-key header)
    /// Forward this pin only when the model must verify an ephemeral key.
    pub const MODEL_PUB_KEY: &str = "x_model_pub_key";
    /// Key for encryption version (x-encryption-version header)
    pub const ENCRYPTION_VERSION: &str = "x_encryption_version";
    pub const KEY_MODE: &str = "x_key_mode";
    /// Key for full field encryption opt-in (x-encrypt-all-fields header)
    pub const ENCRYPT_ALL_FIELDS: &str = "x_encrypt_all_fields";
}

/// Retired routing keys in `params.extra`. Nothing writes or reads these; they
/// stay on a deny-list so a client-supplied value is still stripped before any
/// upstream (this provider, Chutes, external).
pub mod placement_headers {
    /// The retired affinity-key and affinity-source extra keys.
    pub const LEGACY_DENIED_EXTRA_KEYS: [&str; 2] =
        ["x_placement_affinity", "x_placement_affinity_source"];
}

/// True when a client's raw JSON `extra` fields contain any internal header
/// marker or engine-control keys that `cloud-api` strips before sending a
/// serialized body.
pub fn contains_stripped_internal_keys(
    extra: &std::collections::HashMap<String, serde_json::Value>,
) -> bool {
    placement_headers::LEGACY_DENIED_EXTRA_KEYS
        .iter()
        .chain(upstream_headers::ALL.iter())
        .chain(
            [
                "rid",
                "request_id",
                "priority",
                "request_priority",
                tracing_headers::REQUEST_ID,
                tracing_headers::ORG_ID,
                tracing_headers::WORKSPACE_ID,
                encryption_headers::SIGNING_ALGO,
                encryption_headers::CLIENT_PUB_KEY,
                encryption_headers::MODEL_PUB_KEY,
                encryption_headers::ENCRYPTION_VERSION,
                encryption_headers::KEY_MODE,
                encryption_headers::ENCRYPT_ALL_FIELDS,
            ]
            .iter(),
        )
        .any(|key| extra.contains_key(*key))
}

/// Configuration for vLLM provider.
///
/// Two timeouts are kept independent because they have very different shapes:
/// - **Completion** (chat/text completion, audio, image, embeddings, rerank, score):
///   reasoning models routinely take several minutes per request. The timeout has
///   to be generous enough that the model can finish its CoT before we give up.
/// - **Control** (models list, attestation report, signature fetch, streaming TTFB):
///   these are metadata or first-byte ops that should return promptly. A long timeout
///   here just delays the user's error message when something is actually wrong.
///
/// Both are tunable per-deployment via env vars (see `Config::new`).
#[derive(Clone)]
pub struct Config {
    pub base_url: String,
    pub api_key: Option<String>,
    /// Total per-request timeout for completion-style operations.
    pub completion_timeout_seconds: i64,
    /// Total per-request timeout for control-plane operations and streaming TTFB.
    pub control_timeout_seconds: i64,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "completion_timeout_seconds",
                &self.completion_timeout_seconds,
            )
            .field("control_timeout_seconds", &self.control_timeout_seconds)
            .finish()
    }
}

impl Config {
    /// Default completion timeout. Reasoning models can spend several minutes
    /// on a single non-streaming request; 600s is a comfortable ceiling that
    /// still surfaces genuinely stuck requests.
    pub const DEFAULT_COMPLETION_TIMEOUT_SECS: i64 = 600;
    /// Default control timeout. Covers TTFB on streaming requests, attestation
    /// report fetches, models-list and signature lookups. Reasoning models
    /// (GLM-5.1, Qwen3.5) can delay TTFB by minutes when the backend queues a
    /// request behind a long thinking phase, and attestation TDX-quote + GPU
    /// evidence collection can also cross 90s under load. 300s gives enough
    /// headroom for those without masking a sustained backend stall.
    pub const DEFAULT_CONTROL_TIMEOUT_SECS: i64 = 300;

    /// Construct a config. The `timeout_seconds` parameter, when supplied, sets
    /// the **completion** timeout only (control stays at its default / env value).
    /// When `None`, both timeouts are read from env vars:
    /// `VLLM_PROVIDER_COMPLETION_TIMEOUT` and `VLLM_PROVIDER_CONTROL_TIMEOUT`.
    pub fn new(base_url: String, api_key: Option<String>, timeout_seconds: Option<i64>) -> Self {
        let completion = timeout_seconds.unwrap_or_else(Self::completion_timeout_from_env);
        let control = Self::control_timeout_from_env();
        Self {
            base_url,
            api_key,
            completion_timeout_seconds: completion,
            control_timeout_seconds: control,
        }
    }

    /// Read the completion timeout from env, falling back to the default.
    pub fn completion_timeout_from_env() -> i64 {
        std::env::var("VLLM_PROVIDER_COMPLETION_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Self::DEFAULT_COMPLETION_TIMEOUT_SECS)
    }

    /// Read the control timeout from env, falling back to the default.
    pub fn control_timeout_from_env() -> i64 {
        std::env::var("VLLM_PROVIDER_CONTROL_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Self::DEFAULT_CONTROL_TIMEOUT_SECS)
    }

    pub fn completion_timeout(&self) -> Duration {
        Duration::from_secs(self.completion_timeout_seconds.max(0) as u64)
    }

    pub fn control_timeout(&self) -> Duration {
        Duration::from_secs(self.control_timeout_seconds.max(0) as u64)
    }
}

fn merge_model_responses(responses: Vec<ModelsResponse>) -> ModelsResponse {
    let mut responses = responses.into_iter();
    let Some(mut merged) = responses.next() else {
        return ModelsResponse {
            object: "list".to_string(),
            data: Vec::new(),
        };
    };

    let mut by_id: HashMap<String, usize> = merged
        .data
        .iter()
        .enumerate()
        .map(|(index, model)| (model.id.clone(), index))
        .collect();

    for response in responses {
        for model in response.data {
            if let Some(index) = by_id.get(&model.id).copied() {
                merge_model_metadata(&mut merged.data[index], &model);
            } else {
                by_id.insert(model.id.clone(), merged.data.len());
                merged.data.push(model);
            }
        }
    }

    merged
}

fn merge_model_metadata(existing: &mut ModelInfo, candidate: &ModelInfo) {
    if let Some(context_length) = [
        existing.advertised_context_length(),
        candidate.advertised_context_length(),
    ]
    .into_iter()
    .flatten()
    .max()
    {
        existing.context_length = Some(context_length);
        if let Some(provider) = existing.top_provider.as_mut() {
            provider.context_length = Some(context_length);
        }
    }

    if let Some(max_output_length) = [
        existing.advertised_max_output_length(),
        candidate.advertised_max_output_length(),
    ]
    .into_iter()
    .flatten()
    .max()
    {
        existing.max_output_length = Some(max_output_length);
        if let Some(provider) = existing.top_provider.as_mut() {
            provider.max_completion_tokens = Some(max_output_length);
        }
    }
}

struct ModelsRequest {
    client: Client,
    headers: reqwest::header::HeaderMap,
    timeout: Duration,
    url: String,
}

async fn send_models_request(
    request: ModelsRequest,
) -> Result<(ModelsResponse, bool), ListModelsError> {
    let response = request
        .client
        .get(&request.url)
        .headers(request.headers)
        .timeout(request.timeout)
        .send()
        .await
        .map_err(|e| ListModelsError::FetchError(format!("{e:?}")))?;

    if !response.status().is_success() {
        return Err(ListModelsError::FetchError(format!(
            "HTTP {}: {}",
            response.status(),
            response.status().canonical_reason().unwrap_or("Unknown")
        )));
    }

    let verbatim = response_supports_verbatim_request(&response);
    let models_response = response
        .json()
        .await
        .map_err(|_| ListModelsError::InvalidResponse)?;

    Ok((models_response, verbatim))
}

/// vLLM provider implementation
///
/// Provides inference through vLLM's OpenAI-compatible API endpoints.
/// Supports both chat completions and text completions with streaming.
pub struct Provider {
    /// All NEAR-AI model-proxy state and behavior: config + clients, the TLS
    /// fingerprint pin state, the backend verifier, and the routing state
    /// (prefix affinity, rotation-index addressing, signature pins). Provider is
    /// becoming a thin trait adapter over this; methods currently still on the
    /// provider read their state via `self.fleet.*` until they move too.
    fleet: Arc<Fleet>,
}

/// Client-construction + attestation helpers, owned by Fleet (it holds
/// the config, clients, TLS roots, fingerprint state, and verifier). Moved off
/// Provider in step 4b; the provider's remaining methods call these via
/// `self.fleet.*` until they move in 4c.
impl Fleet {
    /// Block all TLS connections (attestation failed). Only blocks from
    /// Bootstrap — doesn't override an existing Pinned set.
    pub(super) fn block_connections(&self) {
        self.fingerprint_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .block();
    }

    /// Number of verified fingerprints currently pinned.
    pub(super) fn pinned_fingerprint_count(&self) -> usize {
        self.fingerprint_state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pinned_count()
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

    /// Clear an index's client so it is re-verified on next use (called on a
    /// connection error — a stale H2 connection must not be reused unverified).
    pub(super) fn clear_index(&self, index: usize) {
        *self.index_clients[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.clear_index_verbatim(index);
    }

    fn models_url_for(&self, index: Option<usize>) -> String {
        index
            .and_then(|i| self.rotation_url(i as u64, "/v1/models"))
            .unwrap_or_else(|| format!("{}/v1/models", self.config.base_url))
    }

    /// Record verbatim-forwarding capability observed on an inference response.
    ///
    /// A response carrying `X-NearAI-Verbatim-Request: 1` always records
    /// `Supported`. Absent headers only record `Legacy` on successful (`2xx`)
    /// responses so headerless errors from a front proxy (such as `429` or
    /// `503`) cannot downgrade a verified `Supported` backend.
    fn observe_index_inference_response(&self, index: usize, response: &reqwest::Response) {
        if response_supports_verbatim_request(response) {
            self.observe_index_verbatim(index, true);
        } else if response.status().is_success() {
            self.observe_index_verbatim(index, false);
        }
    }

    fn observe_fallback_inference_response(&self, response: &reqwest::Response) {
        if response_supports_verbatim_request(response) {
            self.observe_fallback_verbatim(true);
        } else if response.status().is_success() {
            self.observe_fallback_verbatim(false);
        }
    }

    /// Resolve whether `target` supports verbatim request forwarding before
    /// sending a chat request. The per-response observation (refreshed by every
    /// chat response) takes precedence over the snapshot taken at verification
    /// time, so a backend whose proxy was upgraded or rolled back in place is
    /// followed without clearing its client. The snapshot is used only while the
    /// observed state is `Unknown`. When capability is `Unknown` (for example on the
    /// fallback client after an inline verification failure or during
    /// channel-binding backoff) and `has_raw_body` is true, probe `GET /v1/models`
    /// once on `target.client` so an upgraded backend receives verbatim bytes
    /// rather than serialized JSON + `X-Request-Hash`.
    async fn resolve_verbatim_for_attempt(
        &self,
        index: Option<usize>,
        target: &crate::VerifiedBackendClient,
        has_raw_body: bool,
    ) -> bool {
        let observed = match index {
            Some(i) => self.index_verbatim(i),
            None => self.fallback_verbatim_support(),
        };
        let state = match observed {
            crate::VerbatimRequestSupport::Unknown => target.verbatim_request,
            known => known,
        };
        match state {
            crate::VerbatimRequestSupport::Supported => return true,
            crate::VerbatimRequestSupport::Legacy => return false,
            crate::VerbatimRequestSupport::Unknown => {}
        }
        if !has_raw_body {
            return false;
        }
        // Only probe a concrete backend (specific rotation index or single
        // non-rotation backend), never a multi-backend canonical URL.
        if index.is_none() && self.rotation_url(0, "").is_some() {
            return false;
        }
        let Ok(headers) = self.build_headers() else {
            return false;
        };
        let probe_url = self.models_url_for(index);
        let probe_timeout = Duration::from_secs(2).min(self.config.control_timeout());
        if let Ok(resp) = target
            .client
            .get(&probe_url)
            .headers(headers)
            .timeout(probe_timeout)
            .send()
            .await
        {
            if resp.status().is_success() {
                let supported = response_supports_verbatim_request(&resp);
                // `/v1/models` may be answered by a front proxy that never sets
                // the header, so it is only a hint. Return the resulting
                // observed state: an inference response observed concurrently
                // must not be contradicted by the probe.
                let observed = match index {
                    Some(i) => {
                        self.observe_index_verbatim_hint(i, supported);
                        self.index_verbatim(i)
                    }
                    None => {
                        self.observe_fallback_verbatim_hint(supported);
                        self.fallback_verbatim_support()
                    }
                };
                return observed.is_supported();
            }
        }
        false
    }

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

    /// Maximum inline-verification retries when creating a verified index client.
    const INLINE_VERIFY_RETRIES: usize = 2;

    /// How long an index is not verified again after inline verification
    /// failed the TLS channel-binding check (a non-retryable failure). Bounds
    /// the attestation load during a certificate-renewal skew, when every
    /// request to the index would otherwise trigger a new attestation.
    pub(super) const CHANNEL_BINDING_BACKOFF: Duration = Duration::from_secs(30);

    /// Time left before `index` may be verified again after a channel-binding
    /// failure, if any.
    fn channel_binding_backoff_remaining(&self, index: usize) -> Option<Duration> {
        let failed_at = (*self.channel_binding_failed_at[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner()))?;
        Self::CHANNEL_BINDING_BACKOFF
            .checked_sub(failed_at.elapsed())
            .filter(|remaining| !remaining.is_zero())
    }

    /// Spawn background tasks to pre-warm the per-index clients for the live
    /// backend indices (`0..rotation_count()`). No-op without a verifier or
    /// before any fingerprint is pinned (Bootstrap/Blocked) — every task would
    /// otherwise fail the security guard and log noise.
    pub(super) fn pre_warm(self: Arc<Self>) {
        if self.backend_verifier.is_none() {
            return;
        }
        if self.pinned_fingerprint_count() == 0 {
            tracing::debug!(
                "Pre-warm skipped: no fingerprints pinned (Bootstrap or Blocked state)"
            );
            return;
        }
        let count = self.rotation_count();
        if count == 0 {
            tracing::debug!("Pre-warm skipped: rotation count is 0 (no backend count yet)");
            return;
        }
        tracing::info!(num_indices = count, "Pre-warming per-index clients");
        for index in 0..count {
            let fleet = self.clone();
            tokio::spawn(async move {
                match fleet.get_or_verify_index_client(index).await {
                    Ok(_) => tracing::debug!(index, "Index pre-warm complete"),
                    Err(e) => tracing::warn!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Index pre-warm failed; will retry inline on first use"
                    ),
                }
            });
        }
    }

    /// The URL an index client is verified against: the index's rotation SNI,
    /// or the canonical base URL when rotation parts are missing.
    fn index_verify_url(&self, index: usize) -> String {
        match self.rotation_url(index as u64, "") {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => self.config.base_url.clone(),
        }
    }

    /// Open and verify a new connection to backend `index`, through the same
    /// verifier as the pooled index client. The client is returned to the
    /// caller only: it is never stored in `index_clients`. It takes no
    /// `verification_semaphore` permit (live requests need them) and does not
    /// start a channel-binding backoff, but it respects one that is active.
    async fn verify_new_index_client(&self, index: usize) -> Result<Client, CompletionError> {
        if index >= self.index_clients.len() {
            return Err(CompletionError::InvalidResponse(
                "backend index out of range".to_string(),
            ));
        }
        if self.channel_binding_backoff_remaining(index).is_some() {
            return Err(CompletionError::CompletionError(
                "backend index is in channel-binding backoff".to_string(),
            ));
        }
        let verifier = self.backend_verifier.as_ref().ok_or_else(|| {
            CompletionError::InvalidResponse("no backend verifier configured".to_string())
        })?;
        verifier
            .create_verified_client_with_capabilities(&self.index_verify_url(index))
            .await
            .map(|verified| verified.client)
            .map_err(|e| CompletionError::CompletionError(e.to_string()))
    }

    /// Get the client for a backend index, creating + verifying it inline if
    /// needed. Verification targets the index's rotation SNI
    /// (`<canonical>-i<index>.<base>`) so the pinned H2 connection lands on
    /// backend `index`. Bounded by `verification_semaphore`; on exhausted
    /// retries falls back to `fallback_client` only once a fingerprint is
    /// pinned (else fails closed). A TLS channel-binding failure is not
    /// retried, and the index is not verified again for
    /// `CHANNEL_BINDING_BACKOFF`.
    pub(super) async fn get_or_verify_index_client(
        &self,
        index: usize,
    ) -> Result<crate::VerifiedBackendClient, CompletionError> {
        // Defensive bound. By construction every caller derives `index` from
        // `select_index`/`fallback_indices_for` (both bounded by `rotation_count()`
        // ≤ `MAX_FANOUT` = `index_clients.len()`) or from a `signature_rotation`
        // pin that was recorded under the same bound — so this never trips
        // today. Guard anyway rather than index-panic: this is attestation
        // hot-path code and a future caller mustn't be able to crash the worker.
        if index >= self.index_clients.len() {
            return Err(CompletionError::CompletionError(format!(
                "backend index {index} out of range (max {})",
                self.index_clients.len()
            )));
        }
        // Fast path: index already has a verified client + capability snapshot.
        {
            let guard = self.index_clients[index]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref verified) = *guard {
                return Ok(verified.clone());
            }
        }

        // Slow path: inline verification.
        let verifier = match self.backend_verifier.as_ref() {
            Some(v) => v,
            None => {
                return Err(CompletionError::CompletionError(
                    "No backend verifier configured for lazy index creation".to_string(),
                ));
            }
        };

        if let Some(remaining) = self.channel_binding_backoff_remaining(index) {
            return self.channel_binding_backoff(index, remaining);
        }

        // Bound concurrent inline verifications (thundering-herd guard). The
        // permit is held for the whole retry loop; the first success fills the
        // index slot and subsequent waiters take the fast path after re-checking.
        let _permit = self
            .verification_semaphore
            .acquire()
            .await
            .expect("verification semaphore should never be closed");

        // Re-check after acquiring the permit.
        {
            let guard = self.index_clients[index]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref verified) = *guard {
                return Ok(verified.clone());
            }
        }
        // A concurrent verification of this index may have just failed the
        // channel-binding check while this task waited for the permit.
        if let Some(remaining) = self.channel_binding_backoff_remaining(index) {
            return self.channel_binding_backoff(index, remaining);
        }

        // Verify against the index's rotation SNI so the pinned connection lands
        // on backend `index`. If rotation parts are missing (non-rotation URL),
        // fall back to the canonical base_url — but in that mode callers reach
        // the canonical path and don't request index clients on the hot path.
        //
        // Trim the trailing slash: `rotation_url(index, "")` yields
        // `https://<canonical>-i<index>.<base>/`, and `create_verified_client`
        // appends the probe path as `{base_url}/v1/...`. Without the trim that
        // becomes `//v1/models`, which model-proxy's nginx sidecar does not
        // match — every index client would fail verification in production
        // (localhost tests can't catch this, as they disable rotation). The
        // canonical base_url has no trailing slash by convention.
        let verify_url = self.index_verify_url(index);

        let mut last_err = None;
        let mut attempts = 0;
        for _attempt in 0..=Self::INLINE_VERIFY_RETRIES {
            attempts += 1;
            match verifier
                .create_verified_client_with_capabilities(&verify_url)
                .await
            {
                Ok(verified) => {
                    if verified.verbatim_request != crate::VerbatimRequestSupport::Unknown {
                        // The snapshot may come from a `/v1/models` probe (fast
                        // path), so it is treated as a hint.
                        self.observe_index_verbatim_hint(
                            index,
                            verified.supports_verbatim_request(),
                        );
                    }
                    let mut guard = self.index_clients[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(ref existing) = *guard {
                        return Ok(existing.clone());
                    }
                    *guard = Some(verified.clone());
                    *self.channel_binding_failed_at[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = None;
                    return Ok(verified);
                }
                Err(e) => {
                    let guard = self.index_clients[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(ref existing) = *guard {
                        return Ok(existing.clone());
                    }
                    drop(guard);
                    if matches!(e, BackendVerifyError::ChannelBinding(_)) {
                        // The report and the certificate came from the same
                        // connection: another attempt reaches the same backend
                        // and fails the same way, at the cost of a new
                        // attestation.
                        *self.channel_binding_failed_at[index]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(tokio::time::Instant::now());
                        tracing::warn!(
                            index,
                            error_kind = "channel_binding",
                            backoff_secs = Self::CHANNEL_BINDING_BACKOFF.as_secs(),
                            "Inline backend verification failed the TLS channel binding check; not retrying"
                        );
                        last_err = Some(e);
                        break;
                    }
                    tracing::warn!(
                        index,
                        error_kind = "backend_verification_failed",
                        "Inline backend verification failed, retrying"
                    );
                    last_err = Some(e);
                }
            }
        }

        // Retries exhausted, or a non-retryable failure. Fall back to the
        // non-pinned client ONLY if a fingerprint is already pinned (its
        // verifier still rejects unknown SPKIs); in Bootstrap, fail closed to
        // avoid unauthenticated connections.
        let error_kind = match &last_err {
            Some(BackendVerifyError::ChannelBinding(_)) => "channel_binding",
            Some(BackendVerifyError::Other(_)) => "backend_verification_failed",
            None => "unknown",
        };
        let err_msg = format!(
            "Inline backend verification failed after {attempts} attempt(s): {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        );
        if self.pinned_fingerprint_count() > 0 {
            tracing::warn!(
                index,
                attempts,
                error_kind,
                "Inline backend verification failed; serving with fallback client"
            );
            Ok(crate::VerifiedBackendClient {
                client: self.fallback_client.clone(),
                verbatim_request: self.index_verbatim(index),
            })
        } else {
            tracing::warn!(
                index,
                attempts,
                error_kind,
                "Inline backend verification failed in Bootstrap state; \
                 refusing fallback to prevent unauthenticated connections"
            );
            Err(CompletionError::CompletionError(err_msg))
        }
    }

    /// `get_or_verify_index_client` for an index that is backing off after a
    /// channel-binding failure: no verification, straight to the same fallback
    /// decision. Logged at debug level; the failure itself was logged once.
    fn channel_binding_backoff(
        &self,
        index: usize,
        remaining: Duration,
    ) -> Result<crate::VerifiedBackendClient, CompletionError> {
        let err_msg = format!(
            "Inline backend verification of index {index} failed the TLS channel binding check; \
             not verifying it again for {}s",
            remaining.as_secs().max(1)
        );
        if self.pinned_fingerprint_count() > 0 {
            tracing::debug!(
                index,
                error_kind = "channel_binding_backoff",
                "Serving with fallback client"
            );
            Ok(crate::VerifiedBackendClient {
                client: self.fallback_client.clone(),
                verbatim_request: self.index_verbatim(index),
            })
        } else {
            tracing::debug!(
                index,
                error_kind = "channel_binding_backoff",
                "Refusing fallback in Bootstrap state"
            );
            Err(CompletionError::CompletionError(err_msg))
        }
    }
}

impl Provider {
    /// Create a new vLLM provider with the given configuration.
    /// Without a `BackendVerifier`, per-index clients are pre-created eagerly
    /// (legacy behavior for tests and non-TEE environments).
    pub fn new(config: Config) -> Self {
        let fingerprint_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        Self::new_with_fingerprint_state(config, fingerprint_state)
    }

    /// Create a new vLLM provider sharing an existing fingerprint state.
    /// Without a `BackendVerifier`, per-index clients are pre-created eagerly.
    pub fn new_with_fingerprint_state(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            None,
            Self::inline_verify_concurrency_from_env(),
        )
    }

    /// Create a new vLLM provider with inline backend verification.
    /// Per-index clients are created lazily: on first use, the verifier connects
    /// to the index's backend, verifies attestation, pins the fingerprint, and
    /// returns a client whose H2 connection is pinned to that verified backend.
    pub fn new_with_verifier(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        verifier: Arc<dyn crate::BackendVerifier>,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            Some(verifier),
            Self::inline_verify_concurrency_from_env(),
        )
    }

    /// Test-only constructor that accepts an explicit `inline_verify_concurrency`
    /// so tests can exercise the semaphore logic without mutating env vars.
    #[cfg(test)]
    fn new_with_verifier_and_concurrency(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        verifier: Arc<dyn crate::BackendVerifier>,
        inline_verify_concurrency: usize,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            Some(verifier),
            inline_verify_concurrency,
        )
    }

    /// Read `INLINE_VERIFY_CONCURRENCY` from the environment, falling back to 4.
    fn inline_verify_concurrency_from_env() -> usize {
        std::env::var("INLINE_VERIFY_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1)
    }

    fn build(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        backend_verifier: Option<Arc<dyn crate::BackendVerifier>>,
        inline_verify_concurrency: usize,
    ) -> Self {
        let tls_roots = SharedTlsRoots::load();

        // reqwest's read_timeout is a per-chunk idle timeout. For non-streaming
        // chat completion the connection is silent the entire inference time
        // (server computes, then sends the body in one shot) — so read_timeout
        // must be ≥ completion_timeout or it fires first and bypasses our
        // configured per-request budget.
        let completion_timeout = config.completion_timeout();
        let control_timeout = config.control_timeout();

        // General-purpose client for non-completion requests. Like the fallback
        // and bucket clients, it does not follow redirects: every request goes
        // to a URL derived from `base_url`, and backends do not redirect.
        let client = Client::builder()
            .use_preconfigured_tls(tls_roots.build_config(fingerprint_state.clone()))
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .read_timeout(control_timeout)
            .build()
            .expect("Failed to create HTTP client");

        // Fallback client: like the general client but with completion-timeout
        // read settings, so it can be used for long-running inference requests
        // when inline bucket verification fails.
        let fallback_client = Client::builder()
            .use_preconfigured_tls(tls_roots.build_config(fingerprint_state.clone()))
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .read_timeout(completion_timeout)
            .build()
            .expect("Failed to create fallback HTTP client");

        let inline_verify_concurrency = inline_verify_concurrency.max(1);
        let verification_semaphore = Arc::new(Semaphore::new(inline_verify_concurrency));

        let prefix_router = Arc::new(PrefixRouter::new());

        // Per-index clients: one slot per rotation index, sized to the hard
        // fan-out cap. Lazily filled when a verifier is available (each index
        // gets a verified client pinned to backend `i` on first use), or
        // eagerly pre-created (legacy / non-TEE mode).
        let index_clients: Vec<std::sync::Mutex<Option<crate::VerifiedBackendClient>>> =
            if backend_verifier.is_some() {
                (0..crate::rotation::MAX_FANOUT)
                    .map(|_| std::sync::Mutex::new(None))
                    .collect()
            } else {
                (0..crate::rotation::MAX_FANOUT)
                    .map(|_| {
                        let builder = Client::builder()
                            .use_preconfigured_tls(
                                tls_roots.build_config(fingerprint_state.clone()),
                            )
                            .pool_max_idle_per_host(1)
                            .http2_adaptive_window(true)
                            .connect_timeout(Duration::from_secs(5))
                            .read_timeout(completion_timeout);
                        // Index clients need the H2 connection to stay sticky to a
                        // single backend across long idle gaps; see
                        // `crate::bucket_keepalive`.
                        let c = crate::bucket_keepalive::apply(builder)
                            .build()
                            .expect("Failed to create index HTTP client");
                        std::sync::Mutex::new(Some(crate::VerifiedBackendClient {
                            client: c,
                            verbatim_request: crate::VerbatimRequestSupport::Legacy,
                        }))
                    })
                    .collect()
            };

        // Pre-parse the base URL into rotation parts once. URLs that don't fit
        // the rotation scheme (one-label host, IP literal, etc.) yield `None`,
        // disabling rotation fallback for that provider — the canonical-SNI
        // attempt's error simply propagates as it did before.
        let rotation_parts = url::Url::parse(&config.base_url)
            .ok()
            .as_ref()
            .and_then(crate::rotation::split_inference_url);

        Self {
            fleet: Arc::new(Fleet::new(
                rotation_parts,
                prefix_router,
                index_clients,
                config,
                client,
                tls_roots,
                fallback_client,
                verification_semaphore,
                fingerprint_state,
                backend_verifier,
            )),
        }
    }

    /// Access the provider's configuration.
    pub fn config(&self) -> &Config {
        &self.fleet.config
    }

    /// Get a reference to the shared fingerprint state.
    pub fn fingerprint_state(&self) -> Arc<std::sync::RwLock<FingerprintState>> {
        self.fleet.fingerprint_state.clone()
    }

    /// Add a verified SPKI fingerprint. Transitions Bootstrap → Pinned,
    /// or adds to existing Pinned set. Unblocks a Blocked provider.
    pub fn add_verified_fingerprint(&self, fingerprint: String) {
        self.fleet
            .fingerprint_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .add_fingerprint(fingerprint);
    }

    /// Block all TLS connections (attestation verification failed).
    /// Only blocks from Bootstrap state — does not override existing Pinned fingerprints.
    pub fn block_connections(&self) {
        self.fleet.block_connections();
    }

    /// Returns the number of verified fingerprints currently pinned.
    pub fn pinned_fingerprint_count(&self) -> usize {
        self.fleet.pinned_fingerprint_count()
    }

    /// Spawn background tasks to pre-warm the live per-index clients (delegates
    /// to [`Fleet::pre_warm`]; no-op without a verifier or before any
    /// fingerprint is pinned).
    pub fn pre_warm(self: Arc<Self>) {
        self.fleet.clone().pre_warm();
    }
}

/// Network/IO helpers (rotation-SNI fallback + request header prep), owned by
/// Fleet. Moved off Provider in step 4c.
impl Fleet {
    fn track_ephemeral_receipt(
        &self,
        headers: &reqwest::header::HeaderMap,
        id: &str,
        index: Option<usize>,
    ) -> Result<(), CompletionError> {
        if !ephemeral::requested(headers) {
            return Ok(());
        }
        if id.trim().is_empty() {
            if ephemeral::pq_requested(headers) {
                return Ok(());
            }
            return Err(CompletionError::InvalidResponse(
                "Missing v4 receipt identifier".into(),
            ));
        }

        let algorithm = ephemeral::ReceiptAlgorithm::from_headers(headers)?;
        self.ephemeral_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.to_owned(), algorithm);
        if let Some(index) = index {
            self.signature_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id.to_owned(), index as u64);
        }

        Ok(())
    }

    /// Dispatch a non-chat request (images, score, rerank, embeddings) with
    /// model-key pinning, stale TLS client eviction + single re-verify retry,
    /// and pre-execution 429/503 sibling failover.
    ///
    /// Returns `(response, served_backend_index)` where `served_backend_index`
    /// is `Some(index)` whenever the request ran on a pinned rotation backend
    /// (allowing callers like `image_generation` to record `signature_rotation`).
    async fn send_non_chat_pinned(
        &self,
        endpoint: NonChatEndpoint,
        headers: &reqwest::header::HeaderMap,
        body: bytes::Bytes,
        pinned_pub_key: Option<&str>,
        routing_seed: &str,
        timeout: Duration,
    ) -> Result<(reqwest::Response, Option<usize>), CompletionError> {
        let path = endpoint.path();
        if ephemeral::requested(headers) {
            return self
                .send_ephemeral(path, headers.clone(), body, timeout)
                .await;
        }
        let is_v4 = headers_are_e2ee_v4(headers);
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key)?;
        }

        let send_once = |client: &reqwest::Client, url: &str| {
            client
                .post(url)
                .headers(headers.clone())
                .body(body.clone())
                .timeout(timeout)
                .send()
        };

        // Embedding receipts live on the serving backend. Use an index even
        // without a model key so a reconnect cannot move the signature GET.
        let needs_index =
            pinned_pub_key.is_some() || matches!(endpoint, NonChatEndpoint::Embeddings);
        if !needs_index || self.rotation_count() == 0 {
            let url = format!("{}{}", self.config.base_url, path);
            let response = send_once(&self.client, &url).await.map_err(|e| {
                if e.is_timeout() && !e.is_connect() {
                    CompletionError::Timeout {
                        operation: path.to_string(),
                        timeout_seconds: timeout.as_secs(),
                    }
                } else {
                    CompletionError::CompletionError(format_error_chain(&e))
                }
            })?;
            let status = response.status();
            if status.is_success() {
                return Ok((response, None));
            }
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        // Unkeyed embeddings used to make a single POST. Indexed routing
        // must not replay them after a potentially completed inference.
        let pre_execution_only = is_v4 || pinned_pub_key.is_none();
        let primary_lease = self
            .acquire_systemone_index(routing_seed, pinned_pub_key)
            .ok_or_else(|| CompletionError::HttpError {
                status_code: 503,
                message: "No rotation backend currently available".to_string(),
                is_external: false,
            })?;
        let primary_index = primary_lease.index();
        let route_key = primary_lease.route_key();
        let mut candidates = vec![primary_index];
        candidates.extend(self.fallback_indices_for_with_policy(
            primary_index,
            pinned_pub_key,
            is_v4,
        ));
        drop(primary_lease);

        let mut last_error: Option<CompletionError> = None;
        for index in candidates {
            let _lease = self.reserve_index(route_key, index);
            let url = self
                .rotation_url(index as u64, path)
                .unwrap_or_else(|| format!("{}{}", self.config.base_url, path));
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        path,
                        error_kind = completion_error_kind(&e),
                        "Non-chat pinned index client verification failed, trying next sibling"
                    );
                    last_error = Some(e);
                    continue;
                }
            };

            let send_res = match send_once(&verified.client, &url).await {
                Ok(resp) => Ok(resp),
                Err(e) if is_reqwest_pre_execution_connect_error(&e) => {
                    // Stale TLS SPKI fingerprint or dropped connection before
                    // sending: evict the cached per-index client, re-verify,
                    // and retry once on the same index.
                    let orig_err = CompletionError::CompletionError(format_error_chain(&e));
                    self.clear_index(index);
                    match self.get_or_verify_index_client(index).await {
                        Ok(fresh) => match send_once(&fresh.client, &url).await {
                            Ok(resp) => Ok(resp),
                            Err(e2) if is_reqwest_pre_execution_connect_error(&e2) => {
                                last_error =
                                    Some(CompletionError::CompletionError(format_error_chain(&e2)));
                                continue;
                            }
                            Err(e2) => {
                                return Err(if e2.is_timeout() && !e2.is_connect() {
                                    CompletionError::Timeout {
                                        operation: path.to_string(),
                                        timeout_seconds: timeout.as_secs(),
                                    }
                                } else {
                                    CompletionError::CompletionError(format_error_chain(&e2))
                                });
                            }
                        },
                        Err(verify_err) => {
                            tracing::debug!(
                                index,
                                path,
                                error_kind = completion_error_kind(&verify_err),
                                "Non-chat index re-verification failed after connect/TLS error"
                            );
                            last_error = Some(orig_err);
                            continue;
                        }
                    }
                }
                Err(e) => Err(if e.is_timeout() && !e.is_connect() {
                    CompletionError::Timeout {
                        operation: path.to_string(),
                        timeout_seconds: timeout.as_secs(),
                    }
                } else {
                    CompletionError::CompletionError(format_error_chain(&e))
                }),
            };

            let response = match send_res {
                Ok(r) => r,
                Err(err) => {
                    if pre_execution_only {
                        return Err(err);
                    }
                    last_error = Some(err);
                    continue;
                }
            };

            let status = response.status();
            if status.is_success() {
                return Ok((response, Some(index)));
            }

            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            let err = classify_upstream_http_error(status_code, &error_text);

            // If an internal retry hit `e2ee_replay` after an earlier retryable
            // error, return the earlier error instead of a misleading 400.
            if matches!(err, CompletionError::E2eeReplay(_)) {
                return Err(last_error.unwrap_or(err));
            }

            if Fleet::is_rotation_retryable_status_for(status_code, pre_execution_only) {
                last_error = Some(err);
                continue;
            }
            return Err(err);
        }

        Err(last_error.unwrap_or_else(|| CompletionError::HttpError {
            status_code: 503,
            message: "All matching backends unavailable".to_string(),
            is_external: false,
        }))
    }

    /// Move encryption values out of `extra` and onto HTTP headers, returning the
    /// `x_model_pub_key` pin that was removed.
    ///
    /// Chat and non-chat dispatch use the pin to select a backend holding the key.
    fn prepare_encryption_headers(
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

    fn prepare_priority_header(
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
    fn prepare_tracing_headers(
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

    /// Send a streaming HTTP POST request with TTFB timeout protection.
    ///
    /// Uses `tokio::time::timeout` only around `.send()` so the timeout applies to TTFB only
    /// (connect + response headers), not to body consumption. reqwest's `.timeout()` on the
    /// `RequestBuilder` applies to the full request lifecycle including body streaming, which
    /// kills long-running SSE streams at 30s.
    ///
    /// `client_override` allows using a dedicated client for connection pinning.
    async fn send_streaming_chat_request(
        &self,
        url: &str,
        headers: reqwest::header::HeaderMap,
        body: ChatRequestBody<'_>,
        client_override: Option<&Client>,
    ) -> Result<reqwest::Response, CompletionError> {
        let client = client_override.unwrap_or(&self.client);
        let ttfb_timeout_secs = self.config.control_timeout_seconds.max(0) as u64;
        let response = tokio::time::timeout(
            self.config.control_timeout(),
            body.apply(client.post(url).headers(headers)).send(),
        )
        .await
        .map_err(|_| CompletionError::Timeout {
            operation: "chat_completion_stream".to_string(),
            timeout_seconds: ttfb_timeout_secs,
        })?
        .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        Ok(response)
    }

    async fn send_streaming_request<T: serde::Serialize + Send + Sync>(
        &self,
        url: &str,
        headers: reqwest::header::HeaderMap,
        params: &T,
        client_override: Option<&Client>,
    ) -> Result<reqwest::Response, CompletionError> {
        let client = client_override.unwrap_or(&self.client);
        let ttfb_timeout_secs = self.config.control_timeout_seconds.max(0) as u64;
        let response = tokio::time::timeout(
            self.config.control_timeout(),
            client.post(url).headers(headers).json(params).send(),
        )
        .await
        // TTFB stalls indicate the same backend is stuck — surface as
        // `Timeout` (non-retryable in the pool) for consistency with the
        // non-streaming path. Pre-`Timeout` this was an `HttpError 504` and
        // got retried up to 4× by the pool, burning 4 × control_timeout for
        // no gain. We still don't surface fingerprint mismatches as Timeout
        // — those land in the second `?` arm below.
        .map_err(|_| CompletionError::Timeout {
            operation: "chat_completion_stream".to_string(),
            timeout_seconds: ttfb_timeout_secs,
        })?
        .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(classify_upstream_http_error(status_code, &error_text));
        }

        Ok(response)
    }

    /// Status codes that warrant a rotation-SNI retry. Mirrors the pool's
    /// `classify_retry_decision` ("retryable_http_5xx" + 429 + 408), but
    /// evaluated here so the rotation fallback fires *before* the canonical
    /// 5xx escapes to the pool's same-provider backoff loop (which would
    /// only re-hit the sticky bucket → same overloaded backend). 408 is
    /// included because the pool already treats it as "next-provider-
    /// worthy" — keeping the gates in sync avoids a taxonomy mismatch
    /// where the pool would retry on 408 but rotation wouldn't.
    fn is_rotation_retryable_status(status_code: u16) -> bool {
        status_code == 408 || status_code == 429 || (500..=599).contains(&status_code)
    }

    /// E2EE v4 and unkeyed embeddings only retry guaranteed pre-execution
    /// backpressure. A signing failure can arrive after inference has run.
    fn is_rotation_retryable_status_for(status_code: u16, pre_execution_only: bool) -> bool {
        if pre_execution_only {
            status_code == 429 || status_code == 503
        } else {
            Self::is_rotation_retryable_status(status_code)
        }
    }

    /// Walk the fallback indices (ordered fastest-EMA first) until one returns
    /// a 2xx (or every backend has been exhausted). Called by `chat_completion`
    /// after the sticky index's attempt returns 5xx/429. Each index uses its
    /// pooled, attestation-verified client (`get_or_verify_index_client`), so a
    /// served completion is always from a verified backend, and the served
    /// index is recorded in `signature_rotation` so the signature fetch reuses
    /// the same warm connection.
    ///
    /// `canonical_err` is the error that triggered the fallback; if all
    /// indices return retryable failures it surfaces as the final error to
    /// preserve the original `status_code` for `map_provider_error`.
    async fn try_chat_completion_fallback_indices(
        &self,
        indices: &[usize],
        route_key: u64,
        payload: &PreparedChatPayload,
        timeout: Duration,
        canonical_err: CompletionError,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        // `last_error` tracks only HttpError-shaped failures so the pool's
        // `classify_retry_decision` sees a typed `retryable_http_5xx` (or
        // 429) at the end. Transport-level failures from the fallback loop
        // (Timeout, generic CompletionError) are logged but never overwrite
        // `last_error`: if every index produced only transport
        // errors, we fall back to `canonical_err` (always an HttpError 5xx/
        // 429 by call-site construction) instead of returning a misleading
        // `CompletionError(...)` that would classify as
        // `retryable_connection_keyword`.
        let is_v4 = payload.is_e2ee_v4();
        let mut last_error = canonical_err;
        for &index in indices {
            let url = match self.rotation_url(index as u64, "/v1/chat/completions") {
                Some(u) => u,
                None => continue,
            };
            let _route_lease = self.reserve_index(route_key, index);
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Fallback index client unavailable, trying next backend"
                    );
                    continue;
                }
            };
            let supports_verbatim = self
                .resolve_verbatim_for_attempt(
                    Some(index),
                    &verified,
                    !is_v4 && payload.raw_body.is_some(),
                )
                .await;
            let (attempt_headers, attempt_body) = payload.headers_and_body(supports_verbatim)?;
            let send_res = attempt_body
                .apply(verified.client.post(&url).headers(attempt_headers))
                .timeout(timeout)
                .send()
                .await;
            let response = match send_res {
                Ok(r) => {
                    self.observe_index_inference_response(index, &r);
                    r
                }
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = "transport",
                        is_timeout = e.is_timeout(),
                        is_connect = e.is_connect(),
                        "Fallback index chat_completion attempt errored"
                    );
                    // For E2EE v4, only try another sibling if this attempt
                    // failed before sending request bytes (connect/TLS).
                    if is_v4 && !is_reqwest_pre_execution_connect_error(&e) {
                        return Err(if e.is_timeout() && !e.is_connect() {
                            CompletionError::Timeout {
                                operation: "chat_completion".to_string(),
                                timeout_seconds: timeout.as_secs(),
                            }
                        } else {
                            CompletionError::CompletionError(format_error_chain(&e))
                        });
                    }
                    continue;
                }
            };
            if !response.status().is_success() {
                let status_code = response.status().as_u16();
                let error_text = response
                    .text()
                    .await
                    .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                let err = classify_upstream_http_error(status_code, &error_text);
                if matches!(err, CompletionError::E2eeReplay(_)) {
                    // Internal fallback hit replay cache: preserve the earlier
                    // retryable error instead of surfacing a client 400.
                    return Err(last_error);
                }
                if Fleet::is_rotation_retryable_status_for(status_code, is_v4) {
                    tracing::debug!(
                        index,
                        status_code,
                        "Fallback index chat_completion backend still retryable, trying next"
                    );
                    last_error = err;
                    continue;
                }
                // Non-retryable error (4xx, or ambiguous 5xx under v4): surface immediately.
                return Err(err);
            }

            let raw_bytes = response
                .bytes()
                .await
                .map_err(|e| CompletionError::CompletionError(format_error_chain(&e)))?
                .to_vec();
            let chat_completion_response: ChatCompletionResponse = if is_v4 {
                crate::parse_v4_chat_completion_response(&raw_bytes)
                    .map_err(CompletionError::InvalidResponse)?
            } else {
                serde_json::from_slice(&raw_bytes).map_err(|e| {
                    CompletionError::CompletionError(format!("Failed to parse response: {e}"))
                })?
            };

            let chat_id = chat_completion_response.id.clone();
            self.signature_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(chat_id, index as u64);
            tracing::info!(
                index,
                "Fallback index chat_completion served by alternative backend"
            );
            return Ok(ChatCompletionResponseWithBytes {
                response: chat_completion_response,
                raw_bytes,
                serving: crate::ServingProvider::of(self),
            });
        }
        Err(last_error)
    }

    /// Streaming sibling of `try_chat_completion_fallback_indices`.
    ///
    /// A first-frame E2EE v4 `encrypted_abort` is returned directly to the
    /// caller without failing over, because execution may already have started
    /// on the backend that emitted the abort.
    async fn try_stream_fallback_indices(
        &self,
        indices: &[usize],
        route_key: u64,
        payload: &PreparedChatPayload,
        request_hash: &str,
        canonical_err: CompletionError,
    ) -> Result<StreamingResult, CompletionError> {
        let is_v4 = payload.is_e2ee_v4();
        let mut last_error = canonical_err;
        for &index in indices {
            let url = match self.rotation_url(index as u64, "/v1/chat/completions") {
                Some(u) => u,
                None => continue,
            };
            let route_lease = self.reserve_index(route_key, index);
            let verified = match self.get_or_verify_index_client(index).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Fallback index stream client unavailable, trying next backend"
                    );
                    continue;
                }
            };
            // Capture the send instant for the per-backend TTFT measurement.
            let started = std::time::Instant::now();
            let supports_verbatim = self
                .resolve_verbatim_for_attempt(
                    Some(index),
                    &verified,
                    !is_v4 && payload.raw_body.is_some(),
                )
                .await;
            let (attempt_headers, attempt_body) = payload.headers_and_body(supports_verbatim)?;
            let response = match self
                .send_streaming_chat_request(
                    &url,
                    attempt_headers,
                    attempt_body,
                    Some(&verified.client),
                )
                .await
            {
                Ok(r) => {
                    self.observe_index_inference_response(index, &r);
                    r
                }
                Err(e) => match &e {
                    CompletionError::E2eeReplay(_) => {
                        return Err(last_error);
                    }
                    CompletionError::HttpError { status_code, .. }
                        if !Fleet::is_rotation_retryable_status_for(*status_code, is_v4) =>
                    {
                        return Err(e);
                    }
                    CompletionError::HttpError { status_code, .. } => {
                        tracing::debug!(
                            index,
                            status = *status_code,
                            "Fallback index stream attempt returned retryable status, trying next backend"
                        );
                        last_error = e;
                        continue;
                    }
                    _ if is_v4 && !Fleet::is_v4_pre_execution_connect_error(&e) => {
                        return Err(e);
                    }
                    _ => {
                        tracing::debug!(
                            index,
                            error_kind = completion_error_kind(&e),
                            "Fallback index stream attempt failed transport, trying next backend"
                        );
                        continue;
                    }
                },
            };
            let stream: StreamingResult = if is_v4 {
                Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
            } else {
                Box::pin(new_sse_parser(response.bytes_stream(), true))
            };
            let (first_err_status, stream) =
                Self::peek_first_payload_status_for(stream, is_v4).await;
            if let Some(status_code) = first_err_status {
                tracing::debug!(
                    index,
                    status_code,
                    "Fallback index stream attempt: first chunk was an error, trying next backend"
                );
                last_error = CompletionError::HttpError {
                    status_code,
                    message: "Upstream stream emitted an error event".to_string(),
                    is_external: false,
                };
                drop(stream);
                continue;
            }
            self.pending_rotation
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_hash.to_string(), index as u64);
            tracing::info!(
                index,
                "Fallback index chat_completion_stream served by alternative backend"
            );
            let probed: StreamingResult = Box::pin(TtftProbe::new(
                stream,
                self.backend_stats.clone(),
                index,
                payload.params.routing.prompt_tokens,
                started,
                Some(route_lease),
            ));
            return Ok(probed);
        }
        Err(last_error)
    }

    async fn peek_first_payload_status_for(
        stream: StreamingResult,
        is_e2ee_v4: bool,
    ) -> (Option<u16>, StreamingResult) {
        const MAX_LEADING_CONTROL_EVENTS: usize = 32;
        let mut peekable = StreamingResultExt::peekable(stream);
        let mut leading_control: Vec<Result<SSEEvent, CompletionError>> = Vec::new();
        while leading_control.len() < MAX_LEADING_CONTROL_EVENTS
            && matches!(peekable.peek().await, Some(Ok(event)) if event.chunk.is_none())
        {
            if let Some(ev) = tokio_stream::StreamExt::next(&mut peekable).await {
                leading_control.push(ev);
            }
        }

        let err_status = match peekable.peek().await {
            Some(Err(CompletionError::HttpError { status_code, .. }))
                if Fleet::is_rotation_retryable_status_for(*status_code, is_e2ee_v4) =>
            {
                Some(*status_code)
            }
            _ => None,
        };

        let stream: StreamingResult = if leading_control.is_empty() {
            Box::pin(peekable)
        } else {
            Box::pin(futures_util::StreamExt::chain(
                futures_util::stream::iter(leading_control),
                peekable,
            ))
        };
        (err_status, stream)
    }

    #[cfg(test)]
    async fn peek_first_payload_status(stream: StreamingResult) -> (Option<u16>, StreamingResult) {
        Self::peek_first_payload_status_for(stream, false).await
    }
}

/// Stream adapter that measures time-to-first-content-token for a backend
/// index and folds it into the per-index TTFT EMA.
///
/// It holds only a clone of the `backend_stats` Arc (not `&Fleet`), so the
/// measurement happens lazily as the client consumes the stream — after the
/// originating Fleet method has returned. The probe records exactly once, on
/// the first SSE event that carries parsed content (`event.chunk.is_some()`),
/// then becomes a transparent pass-through. No request/response content is
/// touched or logged — only a latency number bound to an index.
struct TtftProbe<S> {
    inner: S,
    stats: Arc<std::sync::Mutex<Vec<fleet::BackendStat>>>,
    index: usize,
    /// Whether the TTFT feeds the steering EMA (`fleet::learns_ttft`).
    learn_ttft: bool,
    /// Send instant; `None` once the first content TTFT has been recorded.
    start: Option<std::time::Instant>,
    /// Keeps this backend counted as live until the stream completes or the
    /// caller drops it. `None` is used only by focused unit tests.
    _route_lease: Option<fleet::RouteLease>,
}

impl<S> TtftProbe<S> {
    fn new(
        inner: S,
        stats: Arc<std::sync::Mutex<Vec<fleet::BackendStat>>>,
        index: usize,
        prompt_tokens: Option<u64>,
        start: std::time::Instant,
        route_lease: Option<fleet::RouteLease>,
    ) -> Self {
        Self {
            inner,
            stats,
            index,
            learn_ttft: fleet::learns_ttft(prompt_tokens),
            start: Some(start),
            _route_lease: route_lease,
        }
    }
}

impl<S> futures_util::Stream for TtftProbe<S>
where
    S: futures_util::Stream<Item = Result<SSEEvent, CompletionError>> + Unpin,
{
    type Item = Result<SSEEvent, CompletionError>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let polled = std::pin::Pin::new(&mut self.inner).poll_next(cx);
        if let std::task::Poll::Ready(Some(Ok(ref event))) = polled {
            // Only a content-bearing chunk counts as the first token; leading
            // control events (keepalives, blank separators) don't.
            if event.chunk.is_some() {
                if let Some(start) = self.start.take() {
                    let ttft_ms = start.elapsed().as_millis() as f64;
                    if self.learn_ttft {
                        let index = self.index;
                        let mut stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(s) = stats.get_mut(index) {
                            fleet::update_ema(s, ttft_ms);
                        }
                    }
                }
            }
        } else if matches!(polled, std::task::Poll::Ready(None)) {
            self._route_lease.take();
        }
        polled
    }
}

impl Fleet {
    /// Fetch a chat signature from the backend that produced it. `Pooled`
    /// reuses the warm verified index client; `New` opens one new verified
    /// connection to the given index and leaves the pooled client alone.
    async fn fetch_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
        connection: &SignatureConnection,
    ) -> Result<ChatSignature, CompletionError> {
        let signing_algo = signing_algo.unwrap_or_else(|| "ecdsa".to_string());
        let encoded_chat_id = urlencoding::encode(chat_id);
        let path_and_query = format!("/v1/signature/{encoded_chat_id}?signing_algo={signing_algo}");
        let canonical_url = format!("{}{}", self.config.base_url, path_and_query);
        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        insert_tracing_context_headers(&mut headers);
        let timeout = self.config.control_timeout();

        // Resolve the backend-index target once; it's stable across retries.
        // Every index-routed completion records `signature_rotation[chat_id] =
        // index`, so the signature lives on that *specific* backend. We reuse
        // the warm, pooled, attestation-verified index client — the same
        // connection that served the completion — to fetch it. Only chats with
        // no pin (the count==0 canonical path) fall back to the general LB
        // client.
        let rotation_index = match connection {
            SignatureConnection::Pooled => self.chat_signature_backend_index(chat_id),
            SignatureConnection::New { index, .. } => Some(*index),
        };
        let rotation_target = if let Some(index) = rotation_index {
            match self.rotation_url(index, "") {
                None if matches!(connection, SignatureConnection::New { .. }) => {
                    return Err(CompletionError::InvalidResponse(
                        "backend index has no rotation URL".to_string(),
                    ));
                }
                Some(base) => {
                    let url = format!("{}{}", base.trim_end_matches('/'), path_and_query);
                    // Reuse the pooled, verified index client (same warm
                    // connection as the completion). Lazy-create + verify it if
                    // it was cleared (e.g. a count change reset the slot).
                    let client = match connection {
                        SignatureConnection::Pooled => self
                            .get_or_verify_index_client(index as usize)
                            .await
                            .map(|verified| verified.client),
                        SignatureConnection::New { client, .. } => Ok(client.clone()),
                    };
                    match client {
                        Ok(client) => Some((index, url, client)),
                        Err(e) => {
                            tracing::debug!(
                                index,
                                error_kind = completion_error_kind(&e),
                                "Signature index client unavailable"
                            );
                            None
                        }
                    }
                }
                None => None,
            }
        } else {
            None
        };

        // No pin → walk the general-purpose LB client (count==0 canonical path).
        let clients_to_try: Vec<&Client> = vec![&self.client];

        // The backend signs in a background task that finalizes *after* the
        // final stream chunk, then caches the signature. cloud-api fetches in
        // the hot path the instant the stream ends, so a 404 on every reachable
        // backend is usually a signing race (the signature lands a few ms
        // later), not a permanent miss. Retry the whole fetch with a short,
        // bounded backoff. Only a 404 is retried: a non-404 status is
        // definitive, and a transport error is definitive on the pinned index
        // backend or once it reaches the general client.
        //
        // Latency bound: the backoffs add at most their sum (~350ms), but each
        // request also keeps its own `control_timeout`, so a slow (not fast-404)
        // backend can still take longer per attempt. The overall fetch is
        // ultimately bounded by the caller's hot-path FINALIZE_TIMEOUT, which
        // cancels the whole store if it runs long.
        let mut last_error: Option<CompletionError> = None;
        for attempt in 0..=SIGNATURE_FETCH_BACKOFFS_MS.len() {
            // For an index-pinned chat the signature was produced on that
            // *specific* backend, so its response is the ONLY authoritative one:
            // the general client can't have the signature, and probing it risks
            // a non-authoritative 5xx/transport error suppressing a retryable
            // index 404 (the signature would then be lost). So when an index pin
            // exists we talk only to it — a 404 is the signing-race signal
            // (retry), and any non-404 status or transport error (e.g. a TLS
            // SPKI/attestation mismatch) is definitive and fails fast. Without a
            // pin we walk the general client and treat an all-404 sweep as the
            // race signal.
            let retryable;
            if let Some((index, rotation_url, client)) = &rotation_target {
                let index = *index;
                match client
                    .get(rotation_url.as_str())
                    .headers(headers.clone())
                    .timeout(timeout)
                    .send()
                    .await
                {
                    Ok(response) if response.status().is_success() => {
                        return response
                            .json()
                            .await
                            .map_err(|e| CompletionError::InvalidResponse(format_error_chain(&e)));
                    }
                    Ok(response) => {
                        let status = response.status().as_u16();
                        let error_text = response
                            .text()
                            .await
                            .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                        last_error = Some(CompletionError::HttpError {
                            status_code: status,
                            message: format!("Rotation-SNI signature fetch failed: {error_text}"),
                            is_external: false,
                        });
                        // 404 == signing race on the authoritative backend.
                        retryable = status == 404;
                        tracing::debug!(
                            index,
                            status,
                            "Rotation-SNI signature fetch did not return 2xx"
                        );
                    }
                    Err(e) => {
                        last_error = Some(signature_transport_error(
                            &e,
                            "Rotation-SNI signature fetch",
                            timeout,
                        ));
                        retryable = false;
                        tracing::debug!(
                            index,
                            error_kind = "transport",
                            is_timeout = e.is_timeout(),
                            is_connect = e.is_connect(),
                            "Rotation-SNI signature fetch errored"
                        );
                    }
                }
            } else {
                // Bucket client, then general LB client.
                let client_count = clients_to_try.len();
                let mut all_clients_404 = false;
                for (idx, &client) in clients_to_try.iter().enumerate() {
                    let response = match client
                        .get(&canonical_url)
                        .headers(headers.clone())
                        .timeout(timeout)
                        .send()
                        .await
                    {
                        Ok(response) => response,
                        // A transport error on a non-final client (e.g. a stale
                        // bucket connection to a dead backend) shouldn't abort
                        // the whole fetch — fall through to the next client.
                        // Only the last client's transport error is fatal, and
                        // transport errors never arm the 404 retry.
                        Err(e) => {
                            let error = signature_transport_error(&e, "Signature fetch", timeout);
                            if idx + 1 < client_count {
                                tracing::debug!(
                                    error_kind = "transport",
                                    is_timeout = e.is_timeout(),
                                    is_connect = e.is_connect(),
                                    "Signature fetch transport error; trying next client"
                                );
                                last_error = Some(error);
                                continue;
                            }
                            return Err(error);
                        }
                    };

                    if response.status().is_success() {
                        let signature = response.json().await.map_err(|e| {
                            CompletionError::InvalidResponse(format_error_chain(&e))
                        })?;
                        return Ok(signature);
                    }

                    let status = response.status().as_u16();
                    let error_text = response
                        .text()
                        .await
                        .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                    last_error = Some(CompletionError::HttpError {
                        status_code: status,
                        message: format!("Signature fetch failed: {error_text}"),
                        is_external: false,
                    });

                    // 404 == signature not present on this backend; try the next
                    // client. Any other status is definitive.
                    if status == 404 {
                        all_clients_404 = true;
                    } else {
                        all_clients_404 = false;
                        break;
                    }
                }
                retryable = all_clients_404;
            }

            // A 404 (signing race) is the only retryable outcome. Back off and
            // re-fetch — unless retries are exhausted or the failure was
            // definitive.
            if retryable {
                if let Some(backoff) = signature_fetch_backoff(attempt) {
                    tracing::debug!(
                        attempt = attempt + 1,
                        "Signature not yet present on backend (404); retrying after backoff"
                    );
                    tokio::time::sleep(backoff).await;
                    continue;
                }
            }
            break;
        }

        Err(last_error.unwrap_or_else(|| {
            CompletionError::CompletionError("Signature fetch failed".to_string())
        }))
    }
}

#[async_trait]
impl InferenceProvider for Fleet {
    fn signature_fetch_timeout(&self) -> Option<Duration> {
        Some(self.config.control_timeout())
    }

    fn supports_systemone(&self) -> bool {
        true
    }

    async fn systemone(
        &self,
        request: SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|_| CompletionError::CompletionError("Invalid request hash".into()))?,
        );
        let mut lease = self.acquire_systemone_index(&request_hash, model_pub_key);
        let route_key = lease.as_ref().map(|lease| lease.route_key());
        let indices = match &lease {
            Some(lease) => std::iter::once(lease.index())
                .chain(self.fallback_indices_for(lease.index(), model_pub_key))
                .map(Some)
                .collect::<Vec<_>>(),
            None => vec![None],
        };
        let timeout_seconds = self.config.completion_timeout_seconds.max(1) as u64;
        let mut last_error = None;
        for index in indices {
            let _lease = lease.take().or_else(|| {
                index
                    .zip(route_key)
                    .map(|(index, key)| self.reserve_index(key, index))
            });
            let attempt = async {
                let (client, url) = match index {
                    Some(index) => (
                        self.get_or_verify_index_client(index).await?.client,
                        self.rotation_url(index as u64, "/v1/systemone")
                            .expect("rotation lease requires a rotation URL"),
                    ),
                    None => (
                        self.fallback_client.clone(),
                        format!("{}/v1/systemone", self.config.base_url),
                    ),
                };
                let response = client
                    .post(url)
                    .headers(headers.clone())
                    .json(&request)
                    .timeout(Duration::from_secs(timeout_seconds))
                    .send()
                    .await
                    .map_err(|e| crate::systemone::transport_error(e, timeout_seconds))?;
                let response = crate::systemone::read_response(response, &request, false).await?;
                let decision_id = response.provider_decision_id()?;
                if let Some(index) = index {
                    self.signature_rotation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(decision_id.to_owned(), index as u64);
                }
                Ok(response)
            }
            .await;
            match attempt {
                Ok(response) => return Ok(response),
                Err(error) => {
                    // Never replay a successful but malformed response or an
                    // ambiguous read timeout. Those may already have incurred cost.
                    let retryable = match &error {
                        CompletionError::HttpError { status_code, .. } => {
                            Self::is_rotation_retryable_status(*status_code)
                        }
                        CompletionError::CompletionError(_) => true,
                        _ => false,
                    };
                    if !retryable {
                        return Err(error);
                    }
                    if let Some(index) = index {
                        if matches!(error, CompletionError::CompletionError(_)) {
                            self.clear_index(index);
                        }
                    }
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.expect("at least one System One backend was attempted"))
    }

    /// NEAR's own attested fleet. `Provider` (which wraps `Fleet`) is what the pool
    /// actually registers, but mirror the tier here too so the verifiable filter can
    /// never misclassify a `Fleet` as plaintext if one is ever pooled directly.
    fn tier(&self) -> crate::ProviderTier {
        crate::ProviderTier::Near
    }

    fn provider_source(&self) -> crate::ProviderSource {
        crate::ProviderSource::Vllm
    }

    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        self.fetch_signature(chat_id, signing_algo, &SignatureConnection::Pooled)
            .await
    }

    fn chat_signature_backend_index(&self, chat_id: &str) -> Option<u64> {
        self.signature_rotation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .copied()
    }

    async fn get_signatures_on_new_connection(
        &self,
        chat_id: &str,
        signing_algos: &[&'static str],
        backend_index: u64,
        deadline: tokio::time::Instant,
        results: crate::SignatureResults,
    ) {
        // One verified connection for all algorithms, no fallback if it fails.
        let client = match tokio::time::timeout_at(
            deadline,
            self.verify_new_index_client(backend_index as usize),
        )
        .await
        {
            Ok(Ok(client)) => Ok(client),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(deadline_error()),
        };
        let client = match client {
            Ok(client) => client,
            Err(error) => {
                for algo in signing_algos {
                    let _ = results.send((algo, Err(error.clone())));
                }
                return;
            }
        };
        // After a backend count change the index may name another verified
        // backend, which ends as a 404 for this chat; accepted.
        let connection = SignatureConnection::New {
            index: backend_index,
            client,
        };
        futures_util::future::join_all(signing_algos.iter().map(|algo| async {
            let fetch = self.fetch_signature(chat_id, Some(algo.to_string()), &connection);
            let result = tokio::time::timeout_at(deadline, fetch)
                .await
                .unwrap_or_else(|_| Err(deadline_error()));
            let _ = results.send((*algo, result));
        }))
        .await;
    }

    fn pin_chat_connection(&self, request_hash: &str, chat_id: &str) {
        self.pin_chat(request_hash, chat_id);
    }

    fn unpin_chat_connection(&self, chat_id: &str) {
        self.unpin_chat(chat_id);
    }

    fn set_backend_count(&self, count: usize) {
        self.store_backend_count(count);
    }

    fn set_known_backend_keys(&self, keys: std::collections::HashSet<String>) {
        Fleet::set_known_backend_keys(self, keys);
    }

    fn count_generation(&self) -> u64 {
        self.current_count_generation()
    }

    fn apply_discovery(&self, push: crate::DiscoveryPush) -> bool {
        self.apply_discovery_push(push)
    }

    fn chat_signature_algorithms(&self, chat_id: &str) -> &'static [&'static str] {
        self.ephemeral_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .map_or(&["ecdsa", "ed25519"], |algorithm| algorithm.as_slice())
    }

    async fn resolve_ephemeral_model_key(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        self.resolve_ephemeral_route(model, key).await
    }

    async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.collect_attestation_reports(attestation::ReportQuery::ephemeral(
            model,
            signing_algo,
            nonce,
            signing_address,
        ))
        .await
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        self.fetch_attestation_at(
            &self.client,
            &self.config.base_url,
            &attestation::ReportQuery::new(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            ),
        )
        .await
    }

    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.collect_attestation_reports(attestation::ReportQuery::new(
            model,
            signing_algo,
            nonce,
            signing_address,
            include_tls_fingerprint,
        ))
        .await
    }

    /// Lists all available models from the vLLM server
    async fn models(&self) -> Result<ModelsResponse, ListModelsError> {
        let canonical_url = format!("{}/v1/models", self.config.base_url);
        tracing::debug!("Listing models from vLLM server, url: {}", canonical_url);

        let headers = self.build_headers().map_err(ListModelsError::FetchError)?;
        let timeout = self.config.control_timeout();
        let client = self.client.clone();
        let rotation_count = self.rotation_count();
        let mut requests = Vec::with_capacity(rotation_count + 1);
        requests.push((
            None,
            ModelsRequest {
                client: client.clone(),
                headers: headers.clone(),
                timeout,
                url: canonical_url,
            },
        ));

        requests.extend((0..rotation_count).filter_map(|index| {
            self.rotation_url(index as u64, "/v1/models").map(|url| {
                (
                    Some(index),
                    ModelsRequest {
                        client: client.clone(),
                        headers: headers.clone(),
                        timeout,
                        url,
                    },
                )
            })
        }));

        let results = futures_util::future::join_all(requests.into_iter().map(
            |(rotation_index, request)| async move {
                (rotation_index, send_models_request(request).await)
            },
        ))
        .await;

        let mut responses = Vec::with_capacity(results.len());
        let mut first_error = None;
        for (rotation_index, result) in results {
            match result {
                Ok((response, verbatim)) => {
                    match rotation_index {
                        // Models listings may come from a front proxy: a hint.
                        Some(index) => self.observe_index_verbatim_hint(index, verbatim),
                        None => self.observe_fallback_verbatim_hint(verbatim),
                    }
                    responses.push(response);
                }
                Err(error) => {
                    let error_kind = match &error {
                        ListModelsError::FetchError(_) => "fetch",
                        ListModelsError::InvalidResponse => "invalid_response",
                        ListModelsError::Unknown => "unknown",
                    };
                    tracing::warn!(
                        is_rotation = rotation_index.is_some(),
                        error_kind,
                        "Failed to list models from backend"
                    );
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }

        if responses.is_empty() {
            return Err(first_error.unwrap_or(ListModelsError::Unknown));
        }

        Ok(merge_model_responses(responses))
    }

    /// Performs a streaming chat completion request
    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        let mut streaming_params = params;
        let raw_body = streaming_params.raw_body.take();
        let cache_salt_header = streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // Ensure streaming and token usage are enabled on the legacy serialized
        // payload (used for un-upgraded backends or gateway-mutated bodies).
        // #666: self-hosted vLLM serves a verbatim copy of `ChatMessage.content`,
        // so drop Anthropic prompt-caching breakpoints before routing and
        // serialization.
        crate::strip_cache_control(&mut streaming_params.messages);
        streaming_params.set_stream_fields(Some(true));

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut streaming_params);
        streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: true,
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let started = std::time::Instant::now();
            let (response, index, lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout: self.config.control_timeout(),
                        streaming: true,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            self.pending_ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_hash.clone(), algorithm);
            if let Some(index) = index {
                self.pending_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(request_hash, index as u64);
            }
            let stream = crate::new_v4_sse_parser(response.bytes_stream(), true);
            return Ok(match index {
                Some(index) => Box::pin(TtftProbe::new(
                    stream,
                    self.backend_stats.clone(),
                    index,
                    payload.params.routing.prompt_tokens,
                    started,
                    lease,
                )),
                None => Box::pin(stream),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve a backend rotation index: deterministic prefix affinity keeps
        // initial requests cache-hot, established conversations stay on a
        // stable home, and TTFT steering excludes pathological backends.
        // `None` means rotation is unavailable (cold-start before discovery's
        // first count, or a non-rotation URL like `localhost`) - serve via the
        // canonical fallback path (no index, no per-backend measurement) so
        // those paths keep working unchanged.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = self
                    .send_streaming_chat_request(
                        &url,
                        attempt_headers,
                        attempt_body,
                        Some(&self.fallback_client),
                    )
                    .await?;
                self.observe_fallback_inference_response(&response);
                let sse_stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                return Ok(sse_stream);
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // The index client maintains a persistent H2 connection to a verified
        // backend (`<canonical>-i<index>.<base>`) via L4 passthrough -> prefix
        // cache hits. Index clients are lazily filled: on first use, inline
        // verification connects to the index's backend, verifies attestation,
        // and pins the client.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;
        let (primary_headers, primary_body) = payload.headers_and_body(primary_verbatim)?;
        // Capture the send instant for the per-backend TTFT measurement.
        let started = std::time::Instant::now();
        let primary_send = match self
            .send_streaming_chat_request(
                &url,
                primary_headers,
                primary_body,
                Some(&verified.client),
            )
            .await
        {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                Ok(r)
            }
            Err(orig_err)
                if if is_v4 {
                    Fleet::is_v4_pre_execution_connect_error(&orig_err)
                } else {
                    Fleet::is_connection_error(&orig_err)
                } =>
            {
                // Connection dropped or fingerprint mismatch on reconnect:
                // clear the index client and re-verify with a fresh attestation.
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (retry_headers, retry_body) = payload.headers_and_body(retry_verbatim)?;
                let retry_res = match self
                    .send_streaming_chat_request(
                        &url,
                        retry_headers,
                        retry_body,
                        Some(&fresh.client),
                    )
                    .await
                {
                    Err(CompletionError::E2eeReplay(_)) => Err(orig_err),
                    other => other,
                };
                if let Ok(ref r) = retry_res {
                    self.observe_index_inference_response(index, r);
                }
                retry_res
            }
            Err(e) => Err(e),
        };

        // Decision tree before exposing the stream:
        //   - HTTP-level retryable rejection (5xx/429, or 429/503 for v4): walk
        //     the other matching backend indices ordered by EMA.
        //   - HTTP 200 + first SSE chunk is a retryable error frame: walk
        //     matching siblings. A v4 first-frame `encrypted_abort` is returned
        //     directly to the caller because execution may already have started.
        //   - Otherwise: record the index, wrap the stream in a TTFT probe, and
        //     return it as the live stream.
        match primary_send {
            Ok(response) => {
                let stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                let (first_err_status, stream) =
                    Self::peek_first_payload_status_for(stream, is_v4).await;
                if let Some(status_code) = first_err_status {
                    drop(stream);
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        CompletionError::HttpError {
                            status_code,
                            message: "Upstream stream emitted an error event".to_string(),
                            is_external: false,
                        },
                    )
                    .await
                } else {
                    self.pending_rotation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(request_hash, index as u64);
                    let probed: StreamingResult = Box::pin(TtftProbe::new(
                        stream,
                        self.backend_stats.clone(),
                        index,
                        payload.params.routing.prompt_tokens,
                        started,
                        Some(route_lease),
                    ));
                    Ok(probed)
                }
            }
            Err(canonical_err) => match &canonical_err {
                CompletionError::HttpError { status_code, .. }
                    if Fleet::is_rotation_retryable_status_for(*status_code, is_v4) =>
                {
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        canonical_err,
                    )
                    .await
                }
                _ => Err(canonical_err),
            },
        }
    }

    /// Performs a chat completion request
    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        let mut non_streaming_params = params;
        let raw_body = non_streaming_params.raw_body.take();
        let cache_salt_header = non_streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // #666: drop Anthropic prompt-caching breakpoints before forwarding to
        // self-hosted vLLM (see the streaming path for the rationale).
        crate::strip_cache_control(&mut non_streaming_params.messages);

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut non_streaming_params);
        non_streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            non_streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut non_streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut non_streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: non_streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: false,
        };

        let timeout_secs = self.config.completion_timeout_seconds.max(0) as u64;
        let timeout = Duration::from_secs(timeout_secs);

        // Distinguish timeout from other transport errors so the pool can refuse
        // to retry timeouts (a re-send hits the same model with the same prompt).
        // Connect-level timeouts are excluded: those usually indicate transient
        // network blips and are worth retrying via the index-clear path below.
        let map_send_err = |e: reqwest::Error| -> CompletionError {
            if e.is_timeout() && !e.is_connect() {
                CompletionError::Timeout {
                    operation: "chat_completion".to_string(),
                    timeout_seconds: timeout_secs,
                }
            } else {
                CompletionError::CompletionError(format_error_chain(&e))
            }
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let (response, index, _lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout,
                        streaming: false,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
            let response = crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?;
            self.ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(response.id.clone(), algorithm);
            if let Some(index) = index {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(response.id.clone(), index as u64);
            }
            return Ok(ChatCompletionResponseWithBytes {
                response,
                raw_bytes,
                serving: crate::ServingProvider::of(self),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve the backend rotation index (deterministic first-turn prefix
        // affinity, stable conversation homes, and latency steering). `None`
        // -> canonical fallback path (cold-start / non-rotation URL): one shot
        // via the non-pinned fallback client, no index recorded.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = attempt_body
                    .apply(self.fallback_client.post(&url).headers(attempt_headers))
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(map_send_err)?;
                self.observe_fallback_inference_response(&response);
                if !response.status().is_success() {
                    let status_code = response.status().as_u16();
                    let error_text = response
                        .text()
                        .await
                        .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                    return Err(classify_upstream_http_error(status_code, &error_text));
                }
                let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
                let chat_completion_response: ChatCompletionResponse = if is_v4 {
                    crate::parse_v4_chat_completion_response(&raw_bytes)
                        .map_err(CompletionError::InvalidResponse)?
                } else {
                    serde_json::from_slice(&raw_bytes).map_err(|e| {
                        CompletionError::CompletionError(format!("Failed to parse response: {e}"))
                    })?
                };
                return Ok(ChatCompletionResponseWithBytes {
                    response: chat_completion_response,
                    raw_bytes,
                    serving: crate::ServingProvider::of(self),
                });
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // Route to the index's verified client, posting at the index's rotation
        // SNI so completion + signature land on the same backend.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;

        let send = |target: &crate::VerifiedBackendClient, supports_verbatim: bool| {
            let (hdrs, body) = payload.headers_and_body(supports_verbatim)?;
            Ok::<_, CompletionError>(
                body.apply(target.client.post(&url).headers(hdrs))
                    .timeout(timeout)
                    .send(),
            )
        };

        let mut reconnect_orig_err: Option<CompletionError> = None;
        let response = match send(&verified, primary_verbatim)?.await {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                r
            }
            // Connection dropped or fingerprint mismatch on reconnect: clear
            // the index client and re-verify with a fresh attestation. For
            // E2EE v4, restrict this retry strictly to pre-execution connect/TLS
            // failures and preserve `orig_err` if the retry collides with replay.
            Err(e)
                if if is_v4 {
                    is_reqwest_pre_execution_connect_error(&e)
                } else {
                    (!e.is_timeout() || e.is_connect())
                        && (e.is_connect()
                            || e.to_string()
                                .contains("does not match any attested fingerprint")
                            || e.to_string().contains("error sending request"))
                } =>
            {
                reconnect_orig_err = Some(map_send_err(e));
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let r = send(&fresh, retry_verbatim)?.await.map_err(map_send_err)?;
                self.observe_index_inference_response(index, &r);
                r
            }
            Err(e) => return Err(map_send_err(e)),
        };

        if !response.status().is_success() {
            let status = response.status();
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            let canonical_err = classify_upstream_http_error(status_code, &error_text);
            if matches!(canonical_err, CompletionError::E2eeReplay(_)) {
                if let Some(orig) = reconnect_orig_err {
                    return Err(orig);
                }
            }
            if Fleet::is_rotation_retryable_status_for(status_code, is_v4) {
                drop(route_lease);
                return self
                    .try_chat_completion_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        timeout,
                        canonical_err,
                    )
                    .await;
            }
            return Err(canonical_err);
        }

        // Get the raw bytes first for exact hash verification
        let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();

        // Parse the response from the raw bytes
        let chat_completion_response: ChatCompletionResponse = if is_v4 {
            crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(|e| {
                CompletionError::CompletionError(format!("Failed to parse response: {e}"))
            })?
        };

        // Store the effective backend index for signature fetching.
        // For non-streaming, we know the chat_id immediately.
        let chat_id = chat_completion_response.id.clone();
        self.signature_rotation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(chat_id, index as u64);

        Ok(ChatCompletionResponseWithBytes {
            response: chat_completion_response,
            raw_bytes,
            serving: crate::ServingProvider::of(self),
        })
    }

    /// Performs a streaming text completion request
    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        let url = format!("{}/v1/completions", self.config.base_url);

        // Ensure streaming and token usage are enabled
        let mut streaming_params = params;
        streaming_params.stream = Some(true);
        streaming_params.stream_options = Some(StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: Some(true),
            extra: Default::default(),
        });

        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        insert_tracing_context_headers(&mut headers);
        let response = self
            .send_streaming_request(&url, headers, &streaming_params, None)
            .await?;

        // Use the SSE parser to handle the stream properly
        let sse_stream = new_sse_parser(response.bytes_stream(), false);
        Ok(Box::pin(sse_stream))
    }

    /// Performs an image generation request
    async fn image_generation(
        &self,
        mut params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        let mut headers = self.build_headers().map_err(to_image_gen_error)?;

        // Forward tracing and encryption headers from extra to HTTP headers
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        if !is_v4 {
            headers.insert(
                "X-Request-Hash",
                HeaderValue::from_str(&request_hash).map_err(to_image_gen_error)?,
            );
        }

        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_image_gen_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::ImageGeneration,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &request_hash,
                Duration::from_secs(180),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| ImageGenerationError::HttpError {
                        status_code,
                        message,
                    },
                    ImageGenerationError::E2eeReplay,
                    ImageGenerationError::GenerationError,
                )
            })?;

        // Get raw bytes first for exact hash verification (same pattern as chat_completion)
        let raw_bytes = response.bytes().await.map_err(to_image_gen_error)?.to_vec();

        // Parse the response from the raw bytes
        let image_response: ImageGenerationResponse = if is_v4 {
            crate::models::parse_v4_image_generation_with_receipt(
                &raw_bytes,
                ephemeral::pq_requested(&headers),
            )
            .map_err(to_image_gen_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_image_gen_error)?
        };

        if ephemeral::requested(&headers) {
            self.track_ephemeral_receipt(&headers, &image_response.id, served_index)
                .map_err(to_image_gen_error)?;
        } else if let Some(index) = served_index {
            if !image_response.id.is_empty() {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(image_response.id.clone(), index as u64);
            }
        }

        Ok(ImageGenerationResponseWithBytes {
            response: image_response,
            raw_bytes,
        })
    }

    async fn audio_transcription(
        &self,
        mut params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        let url = format!("{}/v1/audio/transcriptions", self.config.base_url);

        // Detect content type from filename
        let content_type = crate::models::detect_audio_content_type(&params.filename);

        // Build multipart form
        let file_part = reqwest::multipart::Part::bytes(params.file_bytes)
            .file_name(params.filename.clone())
            .mime_str(&content_type)
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;

        let mut form = reqwest::multipart::Form::new()
            .part("file", file_part)
            .text("model", params.model.clone());

        if let Some(language) = params.language {
            form = form.text("language", language);
        }

        if let Some(response_format) = params.response_format {
            form = form.text("response_format", response_format);
        }

        if let Some(temperature) = params.temperature {
            form = form.text("temperature", temperature.to_string());
        }

        if let Some(granularities) = params.timestamp_granularities {
            for granularity in granularities {
                form = form.text("timestamp_granularities[]", granularity);
            }
        }

        // Build headers (no Content-Type - reqwest sets it automatically for multipart)
        let mut headers = self
            .build_headers()
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;
        // Forward tracing and encryption headers from extra to HTTP headers
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        self.prepare_encryption_headers(&mut headers, &mut params.extra);
        // Remove Content-Type header - reqwest will set it automatically for multipart
        headers.remove("Content-Type");
        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?,
        );

        // Send request with timeout
        let response = self
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .timeout(self.config.completion_timeout())
            .send()
            .await
            .map_err(|e| {
                tracing::debug!(
                    error_type = %e.status().map(|s| s.as_u16()).unwrap_or(0),
                    is_timeout = e.is_timeout(),
                    is_connect = e.is_connect(),
                    "Audio transcription send failed"
                );
                AudioTranscriptionError::TranscriptionError(e.to_string())
            })?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            // Log genuine client-input 4xx (malformed/unsupported/oversized
            // audio) at warn so a burst of bad uploads does not page on-call.
            // Everything else — 401/403 (our backend creds), 404 (missing/stale
            // route), 408 (timeout), 429, and 5xx — is a real infra/transient
            // fault and stays at error so it still alerts.
            if is_client_audio_input_status(status_code) {
                tracing::warn!(
                    status_code,
                    "Audio transcription request rejected by provider (client input)"
                );
            } else {
                tracing::error!(
                    status_code,
                    "Audio transcription request failed with HTTP error"
                );
            }
            return Err(AudioTranscriptionError::HttpError {
                status_code,
                message,
            });
        }

        let transcription_response: AudioTranscriptionResponse =
            response.json().await.map_err(|e| {
                tracing::debug!(
                    error_kind = "deserialize",
                    is_decode = e.is_decode(),
                    "Audio transcription response deserialization failed"
                );
                AudioTranscriptionError::TranscriptionError(e.to_string())
            })?;

        Ok(transcription_response)
    }

    /// Performs an image edit request
    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        let url = format!("{}/v1/images/edits", self.config.base_url);

        // Build headers without Content-Type (let reqwest set multipart boundary)
        let mut headers = reqwest::header::HeaderMap::new();

        if let Some(ref api_key) = self.config.api_key {
            let auth_value = format!("Bearer {api_key}");
            let header_value = HeaderValue::from_str(&auth_value)
                .map_err(|e| ImageEditError::EditError(format!("Invalid API key format: {e}")))?;
            headers.insert("Authorization", header_value);
        }

        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|e| ImageEditError::EditError(format!("Invalid request hash: {e}")))?,
        );
        insert_tracing_context_headers(&mut headers);

        // Dereference Arc<Vec<u8>> to get &[u8] for efficient handling
        let image_data: &[u8] = &params.image;

        // Detect image MIME type based on magic bytes
        let image_mime_type = if image_data.len() >= 3 && &image_data[0..3] == b"\xFF\xD8\xFF" {
            "image/jpeg"
        } else if image_data.len() >= 4 && &image_data[0..4] == b"\x89PNG" {
            "image/png"
        } else {
            "image/jpeg" // Default to jpeg
        };

        // Build multipart form data
        let mut form = reqwest::multipart::Form::new();

        // Add text fields first (clone strings since Arc doesn't allow moving)
        form = form.text("model", params.model.clone());
        form = form.text("prompt", params.prompt.clone());

        // Add image as image[] field (vLLM expects array syntax)
        let image_part = reqwest::multipart::Part::bytes(image_data.to_vec())
            .file_name("image.bin")
            .mime_str(image_mime_type)
            .map_err(|e| ImageEditError::EditError(format!("Invalid image MIME type: {e}")))?;
        form = form.part("image[]", image_part);

        // Add optional text parameters
        if let Some(size) = params.size.as_ref() {
            form = form.text("size", size.clone());
        }
        if let Some(response_format) = params.response_format.as_ref() {
            form = form.text("response_format", response_format.clone());
        }

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .timeout(Duration::from_secs(180))
            .send()
            .await
            .map_err(|e| ImageEditError::EditError(format!("Request failed: {e}")))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ImageEditError::HttpError {
                status_code,
                message,
            });
        }

        // Get raw bytes first for exact hash verification (same pattern as image_generation)
        let raw_bytes = response
            .bytes()
            .await
            .map_err(|e| ImageEditError::EditError(format!("Failed to read response body: {e}")))?
            .to_vec();

        // Parse the response from the raw bytes
        let edit_response: ImageGenerationResponse = serde_json::from_slice(&raw_bytes)
            .map_err(|e| ImageEditError::EditError(format!("Failed to parse response: {e}")))?;

        Ok(ImageEditResponseWithBytes {
            response: edit_response,
            raw_bytes,
        })
    }

    /// Performs a document scoring request
    async fn score(
        &self,
        mut params: ScoreParams,
        request_hash: String,
    ) -> Result<ScoreResponse, ScoreError> {
        let mut headers = self.build_headers().map_err(to_score_error)?;
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        if !is_v4 {
            headers.insert(
                "X-Request-Hash",
                reqwest::header::HeaderValue::from_str(&request_hash).map_err(to_score_error)?,
            );
        }
        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_score_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Score,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &request_hash,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| ScoreError::HttpError {
                        status_code,
                        message,
                    },
                    ScoreError::E2eeReplay,
                    ScoreError::GenerationError,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_score_error)?.to_vec();
        let mut score_response: ScoreResponse = if is_v4 {
            crate::models::parse_v4_score_with_receipt(
                &raw_bytes,
                ephemeral::pq_requested(&headers),
            )
            .map_err(to_score_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_score_error)?
        };
        self.track_ephemeral_receipt(&headers, &score_response.id, served_index)
            .map_err(to_score_error)?;
        score_response.raw_bytes = Some(raw_bytes);
        Ok(score_response)
    }

    async fn rerank(&self, mut params: RerankParams) -> Result<RerankResponse, RerankError> {
        let mut headers = self.build_headers().map_err(to_rerank_error)?;
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        let routing_seed = params
            .raw_body
            .as_ref()
            .map(|b| hex::encode(<sha2::Sha256 as sha2::Digest>::digest(b)))
            .unwrap_or_else(|| params.model.clone());
        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_rerank_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Rerank,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &routing_seed,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| RerankError::HttpError {
                        status_code,
                        message,
                    },
                    RerankError::E2eeReplay,
                    RerankError::GenerationError,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_rerank_error)?.to_vec();
        let mut rerank_response: RerankResponse = if is_v4 {
            crate::parse_v4_rerank_response(&raw_bytes).map_err(to_rerank_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_rerank_error)?
        };
        self.track_ephemeral_receipt(&headers, &rerank_response.id, served_index)
            .map_err(to_rerank_error)?;
        rerank_response.raw_bytes = Some(raw_bytes);
        Ok(rerank_response)
    }

    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        mut extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError> {
        let mut headers = self.build_headers().map_err(to_embedding_error)?;
        self.prepare_tracing_headers(&mut headers, &mut extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        let routing_seed = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&body));
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Embeddings,
                &headers,
                body,
                pinned_pub_key.as_deref(),
                &routing_seed,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| EmbeddingError::HttpError {
                        status_code,
                        message,
                    },
                    EmbeddingError::E2eeReplay,
                    EmbeddingError::RequestFailed,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_embedding_error)?;
        if is_v4 {
            crate::validate_v4_json_envelope(&raw_bytes).map_err(to_embedding_error)?;
        }
        if ephemeral::requested(&headers) {
            let id = match crate::v4_receipt_id(&raw_bytes) {
                Ok(id) => id,
                Err(_) if ephemeral::pq_requested(&headers) => return Ok(raw_bytes),
                Err(error) => return Err(to_embedding_error(error)),
            };
            self.track_ephemeral_receipt(&headers, &id, served_index)
                .map_err(to_embedding_error)?;
        } else if let Some(index) = served_index {
            if let Some(id) = crate::extract_json_response_id(&raw_bytes) {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(id, index as u64);
            }
        }
        Ok(raw_bytes)
    }

    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        mut extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError> {
        let url = format!("{}/v1/privacy/classify", self.config.base_url);

        let mut headers = self.build_headers().map_err(to_privacy_classify_error)?;
        self.prepare_tracing_headers(&mut headers, &mut extra);
        self.prepare_encryption_headers(&mut headers, &mut extra);

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .timeout(self.config.completion_timeout())
            .send()
            .await
            .map_err(to_privacy_classify_error)?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            if status_code == 503 {
                // An overload answer carries nothing callers use beyond the
                // status and Retry-After; skip reading the body.
                return Err(PrivacyClassifyError::from_upstream_status(
                    status_code,
                    retry_after.as_deref(),
                    String::new(),
                ));
            }
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(PrivacyClassifyError::from_upstream_status(
                status_code,
                retry_after.as_deref(),
                message,
            ));
        }

        let raw_bytes = response.bytes().await.map_err(to_privacy_classify_error)?;
        Ok(raw_bytes)
    }
}

/// Provider is a thin trait adapter: every InferenceProvider call delegates
/// to its Fleet, which holds all NEAR-AI model-proxy state and logic.
#[async_trait]
impl InferenceProvider for Provider {
    fn signature_fetch_timeout(&self) -> Option<Duration> {
        self.fleet.signature_fetch_timeout()
    }

    fn supports_systemone(&self) -> bool {
        true
    }

    async fn systemone(
        &self,
        request: SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        self.fleet
            .systemone(request, request_hash, model_pub_key)
            .await
    }

    /// NEAR AI's own attested TEE fleet — the primary tier for any model NEAR
    /// serves; an attested third party (Chutes) sits behind it as fallback.
    fn tier(&self) -> crate::ProviderTier {
        crate::ProviderTier::Near
    }

    fn provider_source(&self) -> crate::ProviderSource {
        crate::ProviderSource::Vllm
    }

    async fn models(&self) -> Result<ModelsResponse, ListModelsError> {
        self.fleet.models().await
    }
    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        self.fleet
            .chat_completion_stream(params, request_hash)
            .await
    }
    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        self.fleet.chat_completion(params, request_hash).await
    }
    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        self.fleet.text_completion_stream(params).await
    }
    async fn image_generation(
        &self,
        params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        self.fleet.image_generation(params, request_hash).await
    }
    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        self.fleet.image_edit(params, request_hash).await
    }
    async fn score(
        &self,
        params: ScoreParams,
        request_hash: String,
    ) -> Result<ScoreResponse, ScoreError> {
        self.fleet.score(params, request_hash).await
    }
    async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError> {
        self.fleet.rerank(params).await
    }
    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError> {
        self.fleet.embeddings_raw(body, extra).await
    }
    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError> {
        self.fleet.privacy_classify_raw(body, extra).await
    }
    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        self.fleet.get_signature(chat_id, signing_algo).await
    }
    fn chat_signature_backend_index(&self, chat_id: &str) -> Option<u64> {
        self.fleet.chat_signature_backend_index(chat_id)
    }
    async fn get_signatures_on_new_connection(
        &self,
        chat_id: &str,
        signing_algos: &[&'static str],
        backend_index: u64,
        deadline: tokio::time::Instant,
        results: crate::SignatureResults,
    ) {
        self.fleet
            .get_signatures_on_new_connection(
                chat_id,
                signing_algos,
                backend_index,
                deadline,
                results,
            )
            .await
    }
    fn pin_chat_connection(&self, request_hash: &str, chat_id: &str) {
        self.fleet.pin_chat_connection(request_hash, chat_id)
    }
    fn unpin_chat_connection(&self, chat_id: &str) {
        self.fleet.unpin_chat_connection(chat_id)
    }
    fn set_backend_count(&self, count: usize) {
        self.fleet.set_backend_count(count)
    }
    fn set_backend_keys(&self, map: std::collections::HashMap<String, Vec<usize>>) {
        self.fleet.set_backend_keys(map)
    }
    fn set_known_backend_keys(&self, keys: std::collections::HashSet<String>) {
        self.fleet.set_known_backend_keys(keys)
    }
    fn count_generation(&self) -> u64 {
        self.fleet.count_generation()
    }
    fn apply_discovery(&self, push: crate::DiscoveryPush) -> bool {
        self.fleet.apply_discovery(push)
    }
    fn chat_signature_algorithms(&self, chat_id: &str) -> &'static [&'static str] {
        self.fleet.chat_signature_algorithms(chat_id)
    }

    async fn resolve_ephemeral_model_key(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        self.fleet.resolve_ephemeral_route(model, key).await
    }

    async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.fleet
            .get_ephemeral_attestation_reports(model, signing_algo, nonce, signing_address)
            .await
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        self.fleet
            .get_attestation_report(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await
    }
    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.fleet
            .get_attestation_reports(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await
    }
    async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        self.fleet.audio_transcription(params, request_hash).await
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cache_salt_tests;
#[cfg(test)]
mod priority_tests;
