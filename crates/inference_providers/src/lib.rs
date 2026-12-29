//! Inference providers crate for handling multiple AI inference backends
//!
//! This crate provides a streaming-first trait interface for different inference providers,
//! enabling seamless switching between different AI model backends.
//!
//! # Streaming-First Design
//!
//! All completion methods return streams of chunks rather than complete responses.
//! This design choice provides several benefits:
//!
//! - **Consistent API**: All methods behave the same way
//! - **Real-time UX**: Stream chunks as they arrive for better user experience  
//! - **Flexibility**: Clients can choose to block or stream based on their needs
//! - **Reduced complexity**: Single completion path rather than dual sync/async APIs
//!
//! # Usage
//!
//! ```rust,ignore
//! use inference_providers::{InferenceProvider, ChatCompletionParams};
//! use futures_util::StreamExt;
//!
//! async fn example<P: InferenceProvider>(provider: P) {
//!     let params = ChatCompletionParams {
//!         model: "gpt-4".to_string(),
//!         messages: vec![/* your messages */],
//!         max_completion_tokens: Some(100),
//!         temperature: Some(0.7),
//!         stream: Some(true),
//!         // ... other parameters
//!     };
//!
//!     // Stream chunks as they arrive
//!     let mut stream = provider.chat_completion_stream(params).await?;
//!     while let Some(chunk) = stream.next().await {
//!         match chunk {
//!             Ok(StreamChunk::Chat(chat_chunk)) => {
//!                 if chat_chunk.usage.is_some() {
//!                     println!("Final chunk with usage: {:?}", chat_chunk.usage);
//!                 } else if let Some(choice) = chat_chunk.choices.first() {
//!                     if let Some(delta) = &choice.delta {
//!                         println!("Delta content: {:?}", delta.content);
//!                     }
//!                 }
//!             }
//!             Ok(StreamChunk::Text(text_chunk)) => {
//!                 if let Some(choice) = text_chunk.choices.first() {
//!                     println!("Text content: {}", choice.text);
//!                 }
//!             }
//!             Err(e) => eprintln!("Stream error: {}", e),
//!         }
//!     }
//! }
//! ```

use reqwest::Client;

pub mod anthropic_raw;
pub mod attested;
pub mod bucket_keepalive;
pub mod chunk_builder;
pub mod mock;
pub mod models;
pub mod non_attested;
pub mod placement_io;
pub mod responses_raw;
pub mod rotation;
pub mod spki_verifier;
pub mod sse_parser;
pub mod systemone;
pub mod thought_signature;
pub mod tracing_context;

// Attested NEAR-AI fleet provider. Use the module path (`nearai::Provider`,
// `nearai::Config`) rather than a bare re-export to keep the names unambiguous.
pub use attested::nearai;

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_core::Stream;
use models::*;
use tokio_stream::StreamExt;

// Re-export commonly used types for convenience
pub use anthropic_raw::{
    AnthropicRawEndpoint, AnthropicRawError, AnthropicRawHeaders, AnthropicRawRequest,
    AnthropicRawResponse,
};
pub use mock::MockProvider;
pub use models::strip_cache_control;
pub use models::strip_reasoning_content;
pub use models::{
    is_client_audio_input_status, parse_v4_chat_completion_response,
    parse_v4_image_generation_response, parse_v4_rerank_response, parse_v4_score_response,
    AudioOutput, AudioTranscriptionError, AudioTranscriptionParams, AudioTranscriptionResponse,
    ChatCompletionParams, ChatCompletionResponse, ChatCompletionResponseChoice,
    ChatCompletionResponseWithBytes, ChatDelta, ChatMessage, ChatResponseMessage, ChatServiceTier,
    ChatSignature, CompletionError, CompletionParams, EmbeddingError, FinishReason, FunctionChoice,
    FunctionDefinition, ImageData, ImageEditError, ImageEditParams, ImageEditResponse,
    ImageEditResponseWithBytes, ImageGenerationError, ImageGenerationParams,
    ImageGenerationResponse, ImageGenerationResponseWithBytes, MessageRole, ModelInfo,
    PlacementContext, PrivacyClassifyError, RerankError, RerankParams, RerankResponse,
    RerankResult, RerankScore, RerankUsage, ScoreError, ScoreParams, ScoreResponse, ScoreResult,
    ScoreUsage, StreamChunk, StreamOptions, TokenUsage, ToolChoice, ToolDefinition,
    TranscriptionSegment, TranscriptionWord, UpstreamCacheSalt, V4SseFrameKind, CACHE_SALT_FIELD,
};
pub use sse_parser::{
    new_external_sse_parser, new_sse_parser, new_v4_sse_parser, BufferedSSEParser, SSEEvent,
    SSEEventParser, SSEParser,
};
pub use systemone::{SystemOneRequest, SystemOneResponse, SystemOneResponseWithBytes};
// Chunk builder for external provider parsers
pub use chunk_builder::ChunkContext;

// Non-attested (third-party) provider exports
pub use non_attested::external::{
    AnthropicBackend, ExternalProvider, ExternalProviderConfig, GeminiBackend,
    OpenAiCompatibleBackend, ProviderConfig,
};

/// Trust tier of an inference provider, along the attestation axis introduced in
/// the `attested::` / `non_attested::` module split.
///
/// This is the taxonomy the inference stack branches on — *can we cryptographically
/// verify what served the response?* — not the engine or who operates the backend:
///
/// - [`ProviderTier::Near`] — NEAR AI's own TEE fleet ([`attested::nearai`]). Full
///   chain: per-request TDX quote + GPU evidence + TLS-SPKI pin + per-response
///   signature, all rooted in NEAR's own KMS / compose-manager / gateway.
/// - [`ProviderTier::Attested3p`] — a third party that produces a *verifiable* TEE
///   attestation we can bind to the response (e.g. Chutes, future siblings of
///   `attested::nearai`). Earns the "attested" badge **only** when the per-response
///   bindings that NEAR's verifier requires (fresh nonce, signing key, TLS
///   fingerprint, authenticated measurement) are present; otherwise it is
///   [`ProviderTier::NonAttested`].
/// - [`ProviderTier::NonAttested`] — plaintext third parties
///   ([`non_attested::external`]: OpenAI / Anthropic / Gemini / OpenRouter) with no
///   verifiable attestation. No "verified" badge.
///
/// PR1 of the Chutes integration: this enum is the scaffolding that later PRs use to
/// select a per-provider measurement policy and report-data verifier at pool
/// construction time. It carries no behavior on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderTier {
    /// NEAR AI's own attested TEE fleet (`attested::nearai`).
    Near,
    /// A third party with a verifiable, response-bound TEE attestation
    /// (`attested::<provider>`, e.g. Chutes).
    Attested3p,
    /// A plaintext third party with no verifiable attestation
    /// (`non_attested::external`).
    NonAttested,
}

/// Concrete inference-engine implementation backing a provider.
///
/// Used for usage attribution and analytics so requests can be grouped by the
/// serving implementation even when multiple implementations share a trust tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderSource {
    /// NEAR AI's own attested vLLM/SGLang fleet (`attested::nearai`).
    Vllm,
    /// A plaintext, non-attested third party (`non_attested::external`).
    External,
    /// A Chutes-attested third party (`attested::chutes`).
    Chutes,
    /// A Tinfoil-attested third party (attested::tinfoil).
    Tinfoil,
}

impl ProviderSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            ProviderSource::Vllm => "vllm",
            ProviderSource::External => "external",
            ProviderSource::Chutes => "chutes",
            ProviderSource::Tinfoil => "tinfoil",
        }
    }

    /// Every source, in discriminant order (`DisabledSources` bit order).
    pub const ALL: [ProviderSource; 4] = [Self::Vllm, Self::External, Self::Chutes, Self::Tinfoil];

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.as_str() == s)
    }
}

/// A set of provider sources, one bit per [`ProviderSource`]. `Copy` so it
/// can live in the admin settings snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisabledSources(u8);

impl DisabledSources {
    const fn bit(s: ProviderSource) -> u8 {
        1 << (s as u8)
    }

    pub const fn contains(self, s: ProviderSource) -> bool {
        self.0 & Self::bit(s) != 0
    }

    pub fn insert(&mut self, s: ProviderSource) {
        self.0 |= Self::bit(s)
    }

    pub fn iter(self) -> impl Iterator<Item = ProviderSource> {
        ProviderSource::ALL
            .into_iter()
            .filter(move |s| self.contains(*s))
    }
}

/// Who served a request: the trust tier plus the concrete source. Drives the
/// `x-serving-provider` response header label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ServingProvider {
    pub tier: ProviderTier,
    pub source: ProviderSource,
}

impl ServingProvider {
    pub fn of<P: InferenceProvider + ?Sized>(p: &P) -> Self {
        Self {
            tier: p.tier(),
            source: p.provider_source(),
        }
    }

    /// A plaintext, non-attested external provider (OpenAI-compatible, Anthropic, Gemini).
    pub const EXTERNAL: ServingProvider = ServingProvider {
        tier: ProviderTier::NonAttested,
        source: ProviderSource::External,
    };

    /// `x-serving-provider` value: "near" | "non-attested" | <3P source name>.
    /// An `Attested3p` tier with a non-3P source (inconsistent attribution)
    /// is clamped to "attested-3p" rather than emitting "vllm"/"external".
    pub const fn label(self) -> &'static str {
        match self.tier {
            ProviderTier::Near => "near",
            ProviderTier::NonAttested => "non-attested",
            ProviderTier::Attested3p => match self.source {
                ProviderSource::Chutes | ProviderSource::Tinfoil => self.source.as_str(),
                ProviderSource::Vllm | ProviderSource::External => "attested-3p",
            },
        }
    }
}

/// Which providers an attestation report request is restricted to
/// (`?provider=near|chutes|tinfoil`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderFilter {
    /// NEAR AI's own attested fleet.
    Near,
    /// Attested third-party providers of one concrete source.
    Source(ProviderSource),
}

impl ProviderFilter {
    pub fn matches<P: InferenceProvider + ?Sized>(self, p: &P) -> bool {
        match self {
            Self::Near => p.tier() == ProviderTier::Near,
            Self::Source(s) => p.tier() == ProviderTier::Attested3p && p.provider_source() == s,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Near => "near",
            Self::Source(s) => s.as_str(),
        }
    }
}

impl ProviderTier {
    /// Whether this tier carries a verifiable TEE attestation we gate a
    /// "verified" badge on. True for [`Near`](ProviderTier::Near) and
    /// [`Attested3p`](ProviderTier::Attested3p); false for
    /// [`NonAttested`](ProviderTier::NonAttested).
    pub fn is_attested(self) -> bool {
        matches!(self, ProviderTier::Near | ProviderTier::Attested3p)
    }

    /// Stable, lowercase label for logs and metric tags (low cardinality).
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderTier::Near => "near",
            ProviderTier::Attested3p => "attested_3p",
            ProviderTier::NonAttested => "non_attested",
        }
    }
}

/// Whether an attested NEAR backend advertised verbatim request support
/// (`X-NearAI-Verbatim-Request: 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerbatimRequestSupport {
    /// Capability has not been observed yet (for example, fallback client
    /// after inline verification failure or during channel-binding backoff).
    #[default]
    Unknown,
    /// Confirmed legacy backend (probe succeeded without the capability header).
    Legacy,
    /// Confirmed upgraded backend (`X-NearAI-Verbatim-Request: 1` observed).
    Supported,
}

impl VerbatimRequestSupport {
    pub fn from_header(supported: bool) -> Self {
        if supported {
            Self::Supported
        } else {
            Self::Legacy
        }
    }

    pub fn is_supported(self) -> bool {
        matches!(self, Self::Supported)
    }
}

/// Verified backend HTTP client and protocol capabilities observed on the
/// verification probe (`GET /v1/models` or `GET /v1/attestation/report`).
#[derive(Clone, Debug)]
pub struct VerifiedBackendClient {
    pub client: Client,
    /// Observed `X-NearAI-Verbatim-Request` capability for this backend.
    /// `Unknown` is kept distinct from `Legacy` so fallback/backoff clients
    /// can probe before falling back to serialized JSON + `X-Request-Hash`.
    pub verbatim_request: VerbatimRequestSupport,
}

impl VerifiedBackendClient {
    pub fn supports_verbatim_request(&self) -> bool {
        self.verbatim_request.is_supported()
    }
}

/// Creates a verified `reqwest::Client` with an H2 connection to a specific backend.
///
/// Used by `nearai::Provider` for inline backend verification: when a bucket needs a new
/// client, the verifier connects to model-proxy, fetches the backend's attestation
/// report, verifies it (TDX quote, GPU evidence, image hash), pins the TLS fingerprint,
/// and returns the client with its established connection.
#[async_trait::async_trait]
pub trait BackendVerifier: Send + Sync {
    /// Connect to `base_url`, verify the backend's attestation, and return a client
    /// whose H2 connection is pinned to that verified backend.
    async fn create_verified_client(&self, base_url: &str) -> Result<Client, BackendVerifyError>;

    /// Connect to `base_url`, verify the backend's attestation, and return the
    /// verified client together with response-header capabilities observed on
    /// the probe. Defaults to [`Self::create_verified_client`] with
    /// [`VerbatimRequestSupport::Unknown`].
    async fn create_verified_client_with_capabilities(
        &self,
        base_url: &str,
    ) -> Result<VerifiedBackendClient, BackendVerifyError> {
        let client = self.create_verified_client(base_url).await?;
        Ok(VerifiedBackendClient {
            client,
            verbatim_request: VerbatimRequestSupport::Unknown,
        })
    }
}

/// Why [`BackendVerifier::create_verified_client`] failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackendVerifyError {
    /// The attestation report was verified, but the certificate presented on
    /// the connection that carried it is not the attested one (or the report
    /// attests no fingerprint, or the certificate could not be read). Report
    /// and certificate come from the same connection, so verifying the same
    /// backend again gives the same result: callers should not retry.
    #[error("{0}")]
    ChannelBinding(String),
    /// Any other failure (connection, HTTP status, report parsing, quote or
    /// GPU evidence verification). May be transient.
    #[error("{0}")]
    Other(String),
}

impl From<String> for BackendVerifyError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

/// Try to extract a human-readable error message from a JSON error response body.
///
/// Supports common formats:
///   - OpenAI/Anthropic: `{"error": {"message": "..."}}`
///   - vLLM flat: `{"object": "error", "message": "...", "type": "..."}`
///   - vLLM/FastAPI: `{"detail": "..."}`
///   - Falls back to the raw body if none match
pub fn extract_error_message(body: &str) -> String {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(body) {
        // OpenAI/Anthropic format: {"error": {"message": "..."}}
        if let Some(msg) = json
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return msg.to_string();
        }
        // vLLM flat format: {"object":"error","message":"...","type":"..."}
        // Distinguished from envelope JSON by the top-level `message` field
        // (we don't want to pick up `message` fields nested deep elsewhere).
        if let Some(msg) = json.get("message").and_then(|m| m.as_str()) {
            return msg.to_string();
        }
        // FastAPI format: {"detail": "..."}
        if let Some(detail) = json.get("detail").and_then(|d| d.as_str()) {
            return detail.to_string();
        }
    }
    body.to_string()
}

/// Extract a structured string `error.code` (or top-level `code`) from an
/// upstream JSON error response body (for example `"e2ee_replay"`).
pub fn extract_error_code(body: &str) -> Option<String> {
    let json = serde_json::from_str::<serde_json::Value>(body).ok()?;
    json.get("error")
        .and_then(|e| e.get("code"))
        .and_then(|c| c.as_str())
        .or_else(|| json.get("code").and_then(|c| c.as_str()))
        .map(str::to_string)
}

/// True iff `s` is a non-empty, even-length ASCII hex string.
pub fn is_valid_non_empty_hex(s: &str) -> bool {
    !s.is_empty() && s.len().is_multiple_of(2) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn validate_v4_outer_metadata_field(key: &str, value: &serde_json::Value) -> Result<(), String> {
    match key {
        "id" | "object" | "model" => {
            if value.is_string() {
                Ok(())
            } else {
                Err(format!("E2EE v4 outer field '{key}' must be a JSON string"))
            }
        }
        "service_tier" => {
            if value.is_string() || value.is_null() {
                Ok(())
            } else {
                Err("E2EE v4 outer field 'service_tier' must be a string or null".to_string())
            }
        }
        "created" => {
            if value.is_i64() || value.is_u64() {
                Ok(())
            } else {
                Err("E2EE v4 outer field 'created' must be an integer".to_string())
            }
        }
        "usage" => {
            if value.is_object() || value.is_null() {
                Ok(())
            } else {
                Err("E2EE v4 outer field 'usage' must be an object or null".to_string())
            }
        }
        other => Err(format!(
            "Unexpected outer field '{other}' in E2EE v4 response envelope"
        )),
    }
}

/// Extract the lookup identifier without reserializing the encrypted body.
pub fn v4_receipt_id(raw: &[u8]) -> Result<String, String> {
    extract_json_response_id(raw).ok_or_else(|| "Missing v4 receipt identifier".to_string())
}

/// Validate an E2EE v4 non-streaming JSON response envelope against the outer
/// field allowlist and require a non-empty hex `encrypted_response`.
pub fn validate_v4_json_envelope(
    raw_bytes: &[u8],
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let val: serde_json::Value =
        serde_json::from_slice(raw_bytes).map_err(|_| "Response is not valid JSON".to_string())?;
    let obj = val
        .as_object()
        .ok_or_else(|| "E2EE v4 response must be a JSON object".to_string())?;
    let mut saw_ciphertext = false;
    for (key, value) in obj {
        if key == "encrypted_response" {
            if value.as_str().is_none_or(|s| !is_valid_non_empty_hex(s)) {
                return Err(
                    "E2EE v4 'encrypted_response' must be a non-empty hex string".to_string(),
                );
            }
            saw_ciphertext = true;
        } else {
            validate_v4_outer_metadata_field(key, value)?;
        }
    }
    if !saw_ciphertext {
        return Err("Upstream did not return an E2EE v4 encrypted_response envelope".to_string());
    }
    Ok(obj.clone())
}

/// Extract a unique top-level string `id` from a JSON object. Match the receipt
/// store's 1–255 visible ASCII bytes before pinning a backend or tracking usage.
/// Never trim or truncate an identifier used to look up signed bytes.
pub fn extract_json_response_id(raw_bytes: &[u8]) -> Option<String> {
    struct Visitor;
    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Option<String>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut found = None;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                if key == "id" {
                    if found.is_some() {
                        return Err(serde::de::Error::duplicate_field("id"));
                    }
                    found = Some(map.next_value::<String>()?);
                } else {
                    let _ = map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
            Ok(found.filter(|id| {
                (1..=255).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_graphic())
            }))
        }
    }

    let mut de = serde_json::Deserializer::from_slice(raw_bytes);
    let id = serde::Deserializer::deserialize_map(&mut de, Visitor).ok()??;
    de.end().ok()?;
    Some(id)
}

/// Validate an E2EE v4 SSE JSON event against the outer field allowlist,
/// requiring exactly one non-empty hex ciphertext marker (`encrypted_event`,
/// `encrypted_end`, or `encrypted_abort`).
pub fn validate_v4_sse_event_object(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<V4SseFrameKind, String> {
    let mut kind: Option<V4SseFrameKind> = None;
    for (key, value) in obj {
        let marker = match key.as_str() {
            "encrypted_event" => Some(V4SseFrameKind::Event),
            "encrypted_end" => Some(V4SseFrameKind::End),
            "encrypted_abort" => Some(V4SseFrameKind::Abort),
            _ => None,
        };
        if let Some(frame_kind) = marker {
            if kind.is_some() {
                return Err(
                    "E2EE v4 SSE frame must contain at most one ciphertext marker".to_string(),
                );
            }
            if value.as_str().is_none_or(|s| !is_valid_non_empty_hex(s)) {
                return Err(format!(
                    "E2EE v4 SSE '{key}' must be a non-empty hex string"
                ));
            }
            kind = Some(frame_kind);
        } else {
            validate_v4_outer_metadata_field(key, value)?;
        }
    }
    kind.ok_or_else(|| "E2EE v4 SSE frame missing required ciphertext marker".to_string())
}

/// Type alias for streaming completion results
///
/// This represents a stream of SSE events where each event contains:
/// - `raw_bytes` - The exact bytes received from the source (for forwarding)
/// - `chunk` - The parsed StreamChunk for processing
pub type StreamingResult = Pin<Box<dyn Stream<Item = Result<SSEEvent, CompletionError>> + Send>>;

/// Type alias for peekable streaming completion results
pub type PeekableStreamingResult = tokio_stream::adapters::Peekable<StreamingResult>;

/// Extension trait to add peekable functionality to StreamingResult
pub trait StreamingResultExt {
    /// Convert this streaming result into a peekable stream
    fn peekable(self) -> PeekableStreamingResult;
}

impl StreamingResultExt for StreamingResult {
    fn peekable(self) -> PeekableStreamingResult {
        StreamExt::peekable(self)
    }
}

/// Verified `host_id -> backend index` map from the latest discovery cycle,
/// plus the attested signing keys for those hosts. Built only from probes
/// that carried a verified [`placement::snapshot::HostKey`]-worthy replica
/// report key, so an unmapped host is never routed to by the placer — it
/// falls open onto `Fleet::acquire_index` instead.
#[derive(Clone, Default)]
pub struct BackendHosts {
    pub index_by_host: std::collections::HashMap<String, usize>,
    pub keys: placement::KeyRegistry,
    pub count: usize,
}

/// Outcome of [`InferenceProvider::poll_backend_count`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountPoll {
    /// Not polled: no placement, no host that has published, or no rotation.
    Skipped,
    /// The count read failed; nothing changed.
    Failed,
    Unchanged,
    /// The count is unchanged but the host map was built for another count:
    /// the rediscovery a change asked for has not landed yet.
    HostMapStale,
    /// The healthy count moved from `old` to `new`, and `new` is stored.
    Changed {
        old: usize,
        new: usize,
    },
}

/// One discovery cycle's results for a provider (see
/// [`InferenceProvider::apply_discovery`]).
pub struct DiscoveryPush {
    /// [`InferenceProvider::count_generation`] read before the cycle began.
    pub generation: u64,
    pub count: usize,
    pub keys: std::collections::HashMap<String, Vec<usize>>,
    /// Lowercased signing public keys verified across every live backend on a
    /// complete homogeneous discovery cycle. Empty on incomplete or divergent
    /// cycles so strict E2EE v4 pinning never assumes homogeneity from partial
    /// coverage.
    pub known_keys: std::collections::HashSet<String>,
    pub hosts: BackendHosts,
    /// The cycle covered every healthy backend. A cycle that did not, and
    /// saw no replica-report key, keeps the provider's last key registry.
    pub complete: bool,
}

/// Where [`InferenceProvider::get_signatures_on_new_connection`] sends each algorithm's result.
pub type SignatureResults =
    tokio::sync::mpsc::UnboundedSender<(&'static str, Result<ChatSignature, CompletionError>)>;

#[async_trait]
pub trait InferenceProvider {
    /// Lists all available models from this provider
    ///
    /// Returns a list of `ModelInfo` structs containing model details like ID, name,
    /// description, and context length.
    async fn models(&self) -> Result<ModelsResponse, ListModelsError>;

    /// Performs a streaming chat completion request
    ///
    /// Returns a stream of `StreamChunk` objects that can be processed incrementally
    /// to provide real-time responses to users. The stream will emit chunks as they
    /// become available from the underlying provider.
    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError>;

    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError>;

    /// Performs a streaming text completion request
    ///
    /// Returns a stream of `StreamChunk` objects for incremental text generation.
    /// Similar to chat completion but for raw text prompts rather than conversations.
    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError>;

    /// Typed decisions via the System One protocol, independent of provider trust tier.
    async fn systemone(
        &self,
        _request: SystemOneRequest,
        _request_hash: String,
        _model_pub_key: Option<&str>,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        Err(CompletionError::CompletionError(
            "System One is unavailable for this provider".into(),
        ))
    }

    fn supports_systemone(&self) -> bool {
        false
    }

    /// Performs an image generation request
    ///
    /// Returns generated images based on the provided text prompt.
    /// Includes raw bytes for TEE signature verification.
    async fn image_generation(
        &self,
        params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError>;

    /// Performs an image edit request
    ///
    /// Returns edited images based on the provided image and prompt.
    /// Includes raw bytes for TEE signature verification.
    /// Accepts Arc<ImageEditParams> to avoid unnecessary cloning during retries (image data is already Arc-wrapped).
    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError>;

    /// Performs a document reranking request
    ///
    /// Returns documents reranked by relevance to the provided query.
    /// Returns scored and ranked results.
    /// Performs a text similarity scoring request
    ///
    /// Compares two texts and returns a similarity score using a reranker model.
    async fn score(
        &self,
        params: ScoreParams,
        request_hash: String,
    ) -> Result<ScoreResponse, ScoreError>;

    async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError>;

    /// Performs an embeddings request as a raw passthrough.
    ///
    /// Accepts the raw JSON request body and returns the raw JSON response bytes.
    /// No deserialization is performed — the cloud API proxies the request as-is.
    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError>;

    /// Performs a privacy classification request as a raw passthrough.
    ///
    /// Accepts the raw JSON request body and returns the raw JSON response bytes.
    /// No deserialization is performed — the cloud API proxies the request as-is to
    /// the backend's `/v1/privacy/classify` endpoint.
    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError>;

    /// Native stateless Responses transport, deliberately separate from chat.
    async fn responses_raw(
        &self,
        _body: serde_json::Value,
    ) -> Result<responses_raw::ResponsesRawResponse, CompletionError> {
        Err(CompletionError::CompletionError(
            "Native Responses is unavailable for this provider".into(),
        ))
    }

    fn supports_responses_raw(&self) -> bool {
        false
    }

    /// Performs a native Anthropic Messages request without schema conversion.
    ///
    /// Implementations must preserve the upstream status, response headers, and
    /// body bytes. The default rejects providers that are not backed by the
    /// Anthropic Messages API.
    async fn anthropic_raw(
        &self,
        _request: AnthropicRawRequest,
    ) -> Result<AnthropicRawResponse, AnthropicRawError> {
        Err(AnthropicRawError::UnsupportedProvider)
    }

    /// Whether [`Self::anthropic_raw`] is implemented for this provider.
    fn supports_anthropic_raw(&self) -> bool {
        false
    }

    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError>;

    /// The backend index that holds the signature of `chat_id`, when the
    /// provider has pinned one. Read it before [`Self::unpin_chat_connection`]
    /// clears the pin. Default `None`.
    fn chat_signature_backend_index(&self, _chat_id: &str) -> Option<u64> {
        None
    }

    /// Fetch the signatures of `signing_algos` from backend `backend_index`, all
    /// over one new verified connection instead of the pooled one, and send each
    /// algorithm's result to `results` as it arrives, one per algorithm. A fetch
    /// still running at `deadline` ends as a timeout without affecting the others.
    /// The pooled client is left unchanged and a connection that fails
    /// verification fails every fetch. The default does not support it.
    async fn get_signatures_on_new_connection(
        &self,
        _chat_id: &str,
        signing_algos: &[&'static str],
        _backend_index: u64,
        _deadline: tokio::time::Instant,
        results: SignatureResults,
    ) {
        for algo in signing_algos {
            let _ = results.send((
                algo,
                Err(CompletionError::InvalidResponse(
                    "signature fetch on a new connection is not supported".to_string(),
                )),
            ));
        }
    }

    /// The provider client's own configured timeout for a signature fetch, when it has one.
    /// The whole fetch (retries included) is bounded by it; `None` leaves the fetch to the
    /// client's per-request timeouts.
    fn signature_fetch_timeout(&self) -> Option<std::time::Duration> {
        None
    }

    /// Pin a dedicated TLS connection to a chat_id for signature fetching.
    /// Called by the pool after peeking the chat_id from the stream.
    /// For L4 load-balanced backends, this ensures the signature fetch
    /// goes over the same TLS connection that served the completion.
    fn pin_chat_connection(&self, _request_hash: &str, _chat_id: &str) {}

    /// Whether this provider exposes per-response chat signatures via
    /// [`Self::get_signature`]. Default `true` (the historical behavior). A
    /// provider whose response integrity is the transport itself — e.g. Chutes,
    /// where it's the ML-KEM E2EE channel's AEAD tag rather than a signed
    /// response — returns `false`, so the attestation flow skips the
    /// signature-fetch/store step instead of erroring on every completion.
    fn supports_chat_signatures(&self) -> bool {
        true
    }

    /// The trust tier of this provider — see [`ProviderTier`]. Drives provider
    /// ordering in the pool (NEAR-served models prefer their own attested fleet
    /// and fall back to an attested third party like Chutes only when the NEAR
    /// backends can't fulfill the request). Default [`ProviderTier::NonAttested`];
    /// `attested::nearai` returns [`ProviderTier::Near`] and `attested::chutes`
    /// returns [`ProviderTier::Attested3p`].
    fn tier(&self) -> ProviderTier {
        ProviderTier::NonAttested
    }

    /// Concrete provider implementation backing this instance. Defaults to
    /// [`ProviderSource::External`]; NEAR and Chutes providers override it.
    fn provider_source(&self) -> ProviderSource {
        ProviderSource::External
    }

    /// Whether this provider can serve **streaming** completions. Default `true`.
    /// A provider that gates streaming (e.g. Chutes when `CHUTES_ENABLE_STREAMING`
    /// is off — its stream protocol has no authenticated frame ordering) returns
    /// `false`, so the pool prefers a streaming-capable sibling for streaming
    /// requests instead of falling through to a hard "streaming not enabled" error
    /// that would mask the primary's failure and suppress its retry.
    fn supports_streaming(&self) -> bool {
        true
    }

    /// Whether this provider can serve a request carrying **client-facing E2EE**
    /// intent (the client asked cloud-api to encrypt the response to its own key,
    /// via `x_client_pub_key`). Default `true`. A provider that can't (e.g. Chutes,
    /// whose responses arrive over its own ML-KEM channel and which rejects the
    /// client encryption headers) returns `false`, so the pool prefers a capable
    /// sibling for such requests instead of falling through to a hard rejection
    /// that masks the primary's failure and suppresses its retry.
    fn supports_client_e2ee(&self) -> bool {
        true
    }

    /// Whether this provider can enforce this public-key routing constraint
    /// during per-request backend discovery, without a pool signing-key entry.
    /// Returning true only accepts the key's format: the provider MUST select
    /// and verify a backend with that exact key, or fail closed, on every attempt.
    fn supports_per_request_pubkey_routing(&self, _public_key: &str) -> bool {
        false
    }

    /// Look up a process-scoped model key before any inference is dispatched.
    async fn resolve_ephemeral_model_key(
        &self,
        _model: &str,
        _key: &str,
    ) -> Result<bool, CompletionError> {
        Ok(false)
    }

    fn chat_signature_algorithms(&self, _chat_id: &str) -> &'static [&'static str] {
        &["ecdsa", "ed25519"]
    }

    /// Clean up the dedicated client for a chat_id after signature fetching.
    fn unpin_chat_connection(&self, _chat_id: &str) {}

    /// Update the provider's view of how many healthy backends sit behind its
    /// canonical SNI. Discovery calls this after each cycle so the traffic-
    /// time fallback path knows how many rotation-SNI indices to iterate when
    /// the sticky backend returns a 5xx. Default is a no-op — only providers
    /// that participate in model-proxy rotation (vLLM) override it.
    fn set_backend_count(&self, _count: usize) {}

    /// Update the provider's pubkey-to-backend-index map from discovery so a
    /// model-pubkey-pinned request reaches a backend holding the private key.
    /// An empty map means no restriction. Call this after `set_backend_count`,
    /// because a count change clears stale index bindings. Rotation providers
    /// override this default no-op.
    fn set_backend_keys(&self, _map: std::collections::HashMap<String, Vec<usize>>) {}

    /// Update the set of signing public keys confirmed across every live
    /// backend of a complete homogeneous discovery cycle. Used by strict E2EE
    /// v4 pinning to distinguish a verified homogeneous fleet from cold or
    /// incomplete discovery and to reject unknown keys. Call this after
    /// `set_backend_count`.
    fn set_known_backend_keys(&self, _keys: std::collections::HashSet<String>) {}

    /// Update the provider's verified host map from discovery: which backend
    /// index each attested host holds this cycle, and the attested keys for
    /// those hosts. Default is a no-op — only providers that participate in
    /// smart placement override it. Rebuilt every discovery cycle; a partial
    /// cycle may omit hosts, which is accepted (the placer treats an unmapped
    /// host as legacy and fails open).
    fn set_backend_hosts(&self, _hosts: BackendHosts) {}

    /// Re-read the healthy backend count (`GET /backends/count`) with
    /// `client`, for a provider whose placement hosts have published, and
    /// store it at once when it changed. Model-proxy maps rotation index
    /// `-i<N>` over its live healthy set, so a changed count means the host
    /// map from the last discovery may point indices at the wrong hosts;
    /// storing the count makes that map stale, and placement legacy, until
    /// the next discovery. Default: [`CountPoll::Skipped`].
    async fn poll_backend_count(&self, _client: &reqwest::Client) -> CountPoll {
        CountPoll::Skipped
    }

    /// The version of this provider's backend count: every applied
    /// discovery push and every count change [`Self::poll_backend_count`]
    /// stores advances it. Read it before a discovery cycle starts and pass
    /// it back in [`DiscoveryPush::generation`].
    fn count_generation(&self) -> u64 {
        0
    }

    /// Apply a discovery cycle's count, key map and host map, unless the
    /// count moved on since the cycle began (a newer poll or push): then the
    /// whole push is discarded and `false` returned, so a slow cycle never
    /// replaces a newer count with the one it read. Default: apply
    /// unconditionally.
    fn apply_discovery(&self, push: DiscoveryPush) -> bool {
        self.set_backend_count(push.count);
        self.set_backend_keys(push.keys);
        self.set_known_backend_keys(push.known_keys);
        self.set_backend_hosts(push.hosts);
        true
    }

    /// Install smart placement for this provider's model. Default is a no-op — only
    /// providers that participate in smart placement override it; without
    /// it every request takes the existing routing path.
    fn set_placement(&self, _handles: placement_io::PlacementHandles) {}

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError>;

    /// Reports for the serving backends behind this provider. Providers without
    /// backend discovery retain their single-report contract. A fleet override
    /// must not silently return a partial collection after a fetch failure.
    /// Success must contain at least one report. Use `SigningAddressNotFound`
    /// when no backend matches a requested signer, or `ProviderNotFound` when
    /// the provider has no serving backends; an empty successful collection is
    /// a contract violation and fails the whole source group.
    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.get_attestation_report(
            model,
            signing_algo,
            nonce,
            signing_address,
            include_tls_fingerprint,
        )
        .await
        .map(|report| vec![report])
    }

    /// Discover process-scoped model keys. Only NEAR providers implement this.
    async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        _signing_algo: String,
        _nonce: String,
        _signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        Err(AttestationError::ProviderNotFound(model))
    }

    /// Performs an audio transcription request
    ///
    /// Accepts audio file bytes and returns transcription with word-level timing,
    /// segments, and metadata using Whisper models.
    async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError>;
}

#[cfg(test)]
mod provider_tier_tests {
    use super::{ProviderSource, ProviderTier, ServingProvider};

    #[test]
    fn serving_label_is_near_non_attested_or_3p_source() {
        use ProviderSource::*;
        use ProviderTier::*;
        assert_eq!(
            ServingProvider {
                tier: Near,
                source: Vllm
            }
            .label(),
            "near"
        );
        assert_eq!(
            ServingProvider {
                tier: NonAttested,
                source: External
            }
            .label(),
            "non-attested"
        );
        assert_eq!(
            ServingProvider {
                tier: Attested3p,
                source: Chutes
            }
            .label(),
            "chutes"
        );
        assert_eq!(
            ServingProvider {
                tier: Attested3p,
                source: Tinfoil
            }
            .label(),
            "tinfoil"
        );
    }

    #[test]
    fn attested_tiers_gate_the_verified_badge() {
        assert!(ProviderTier::Near.is_attested());
        assert!(ProviderTier::Attested3p.is_attested());
        assert!(!ProviderTier::NonAttested.is_attested());
    }
}

#[cfg(test)]
mod extract_error_message_tests {
    use super::extract_error_message;

    #[test]
    fn test_openai_nested_format() {
        let body = r#"{"error":{"message":"Invalid API key","type":"auth_error"}}"#;
        assert_eq!(extract_error_message(body), "Invalid API key");
    }

    #[test]
    fn test_vllm_flat_format() {
        // vLLM/sglang emit this shape for validation errors.
        let body = r#"{"object":"error","message":"dimensions parameter is not supported for this model","type":"BadRequestError","param":null,"code":400}"#;
        assert_eq!(
            extract_error_message(body),
            "dimensions parameter is not supported for this model"
        );
    }

    #[test]
    fn test_fastapi_detail_format() {
        let body = r#"{"detail":"Validation failed"}"#;
        assert_eq!(extract_error_message(body), "Validation failed");
    }

    #[test]
    fn test_unknown_json_falls_back_to_body() {
        let body = r#"{"weird_shape":true}"#;
        assert_eq!(extract_error_message(body), body);
    }

    #[test]
    fn test_non_json_falls_back_to_body() {
        let body = "plain text error";
        assert_eq!(extract_error_message(body), body);
    }

    #[test]
    fn test_prefers_nested_error_over_flat_message() {
        // If both shapes are present, prefer the explicit error envelope.
        let body =
            r#"{"error":{"message":"from envelope"},"message":"from flat","type":"whatever"}"#;
        assert_eq!(extract_error_message(body), "from envelope");
    }
}

#[cfg(test)]
mod provider_identity_tests {
    use super::*;
    use crate::mock::MockProvider;

    fn mock(tier: ProviderTier, source: ProviderSource) -> MockProvider {
        MockProvider::new()
            .with_tier(tier)
            .with_provider_source(source)
    }

    #[test]
    fn filter_source_matches_only_same_attested_3p_source() {
        let chutes = mock(ProviderTier::Attested3p, ProviderSource::Chutes);
        let tinfoil = mock(ProviderTier::Attested3p, ProviderSource::Tinfoil);
        assert!(ProviderFilter::Source(ProviderSource::Chutes).matches(&chutes));
        assert!(!ProviderFilter::Source(ProviderSource::Chutes).matches(&tinfoil));
        assert!(ProviderFilter::Source(ProviderSource::Tinfoil).matches(&tinfoil));
        assert!(!ProviderFilter::Near.matches(&chutes));
    }

    #[test]
    fn filter_source_never_matches_near_or_non_attested() {
        for source in ProviderSource::ALL {
            for tier in [ProviderTier::Near, ProviderTier::NonAttested] {
                let p = mock(tier, source);
                assert!(!ProviderFilter::Source(source).matches(&p));
            }
        }
        assert!(ProviderFilter::Near.matches(&mock(ProviderTier::Near, ProviderSource::Vllm)));
        assert!(!ProviderFilter::Near
            .matches(&mock(ProviderTier::NonAttested, ProviderSource::External)));
    }

    #[test]
    fn disabled_sources_round_trips_every_source() {
        let mut d = DisabledSources::default();
        assert_eq!(d.iter().count(), 0);
        for (i, s) in ProviderSource::ALL.into_iter().enumerate() {
            assert!(!d.contains(s));
            d.insert(s);
            assert!(d.contains(s));
            assert_eq!(d.iter().count(), i + 1);
            assert_eq!(ProviderSource::parse(s.as_str()), Some(s));
        }
        assert_eq!(d.iter().collect::<Vec<_>>(), ProviderSource::ALL.to_vec());
        assert_eq!(ProviderSource::parse("banana"), None);
        let mut one = DisabledSources::default();
        one.insert(ProviderSource::Tinfoil);
        assert_eq!(
            one.iter().collect::<Vec<_>>(),
            vec![ProviderSource::Tinfoil]
        );
    }

    #[test]
    fn serving_label_clamps_inconsistent_attested_3p_source() {
        let l = |tier, source| ServingProvider { tier, source }.label();
        assert_eq!(
            l(ProviderTier::Attested3p, ProviderSource::Chutes),
            "chutes"
        );
        assert_eq!(
            l(ProviderTier::Attested3p, ProviderSource::Tinfoil),
            "tinfoil"
        );
        assert_eq!(
            l(ProviderTier::Attested3p, ProviderSource::External),
            "attested-3p"
        );
        assert_eq!(
            l(ProviderTier::Attested3p, ProviderSource::Vllm),
            "attested-3p"
        );
        assert_eq!(l(ProviderTier::Near, ProviderSource::External), "near");
        assert_eq!(ServingProvider::EXTERNAL.label(), "non-attested");
    }

    #[test]
    fn mock_attested_3p_defaults_source_to_chutes() {
        let m = MockProvider::new().with_tier(ProviderTier::Attested3p);
        assert_eq!(m.provider_source(), ProviderSource::Chutes);
        let m = MockProvider::new()
            .with_provider_source(ProviderSource::Tinfoil)
            .with_tier(ProviderTier::Attested3p);
        assert_eq!(m.provider_source(), ProviderSource::Tinfoil);
    }
}
