use crate::responses::models::ResponseId;
use crate::UserId;
use async_trait::async_trait;
use inference_providers::StreamingResult;
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};
use uuid::Uuid;

/// Default concurrent request limit per organization per model
pub const DEFAULT_CONCURRENT_LIMIT: u32 = 64;

/// RAII lease for one organization/model concurrency slot.
///
/// Routes that bypass the typed completion request path can hold this guard
/// until their upstream response body completes or is dropped.
#[derive(Debug)]
pub struct ConcurrentRequestGuard {
    counter: Arc<AtomicU32>,
}

impl ConcurrentRequestGuard {
    pub(crate) fn new(counter: Arc<AtomicU32>) -> Self {
        Self { counter }
    }
}

impl Drop for ConcurrentRequestGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Release);
    }
}

// Domain types defined directly here (following dependency inversion)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionId(Uuid);

impl From<Uuid> for CompletionId {
    fn from(uuid: Uuid) -> Self {
        CompletionId(uuid)
    }
}

impl std::fmt::Display for CompletionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "comp_{}", self.0)
    }
}

// Error types
#[derive(Debug, thiserror::Error)]
pub enum CompletionError {
    #[error("{message}")]
    Admission { status_code: u16, message: String },
    #[error("Invalid model: {0}")]
    InvalidModel(String),

    #[error("Rate limit exceeded: {0}")]
    RateLimitExceeded(String),

    #[error("Invalid parameters: {0}")]
    InvalidParams(String),

    /// The request needs more context than the model allows for its
    /// organization, which may not use the model's long-context tier.
    /// `limit` is the base tier's capacity in tokens.
    #[error("{}", crate::inference_provider_pool::long_context_limit_message(*limit))]
    ContextLengthExceeded { limit: u32 },

    #[error("E2EE replay nonce rejected: {0}")]
    E2eeReplay(String),

    #[error("Provider error (HTTP {status_code}): {message}")]
    ProviderError { status_code: u16, message: String },

    #[error("Service overloaded: {0}")]
    ServiceOverloaded(String),

    /// The upstream backend answered 503 at capacity. `retry_after_secs` is
    /// its `Retry-After` delta-seconds, when it sent one.
    #[error("Upstream overloaded")]
    UpstreamOverloaded { retry_after_secs: Option<u64> },

    #[error("Internal error: {0}")]
    InternalError(String),
}

// Request/Response models
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRequest {
    /// Operator-controlled scheduler priority. Never accepted from or exposed in JSON.
    #[serde(skip)]
    pub request_priority: inference_providers::models::RequestPriority,
    /// The `x-session-id` request header, if present. Used only to derive a
    /// placement affinity key (see `completions::affinity::derive`); never
    /// accepted from or exposed in the JSON body, and never logged.
    #[serde(skip)]
    pub session_hint: Option<String>,
    /// The request id the API layer minted at ingress (a client value is never
    /// accepted). Propagated downstream as `X-Request-Id` so every hop can join on it.
    pub request_id: uuid::Uuid,
    pub model: String,
    pub messages: Vec<CompletionMessage>,
    /// Effective output limit, normalized from the Chat API's two token-limit fields.
    pub max_tokens: Option<i64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: Option<Vec<String>>,
    pub stream: Option<bool>,
    pub n: Option<i64>,
    pub service_tier: Option<inference_providers::ChatServiceTier>,
    pub user_id: UserId,    // For provider user field
    pub api_key_id: String, // For usage tracking (ID only, no name)
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    /// Whether providers explicitly registered as fallbacks may be used.
    pub fallback_enabled: bool,
    pub metadata: Option<serde_json::Value>,
    /// Whether to store the output (required for metadata to be sent to OpenAI)
    pub store: Option<bool>,
    pub body_hash: String,
    /// Response ID when called from Responses API (for usage tracking FK)
    pub response_id: Option<ResponseId>,
    /// Inference id minted for this request's usage record when that record goes to the
    /// queue sink; `None` keeps the database write and the id derived from the provider's.
    /// Never accepted from a client.
    #[serde(skip)]
    pub inference_id: Option<uuid::Uuid>,
    /// Skip provider-side chat signature fetch/storage because the API route
    /// will store a gateway signature over bytes it rewrites before returning.
    pub skip_provider_chat_signature: bool,

    /// Original Chat Completions JSON, retained in memory only for a
    /// provider-specific wire adapter. It is never logged or persisted.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub original_request: Option<serde_json::Value>,

    /// Exact unmodified client wire body bytes for verbatim forwarding to an
    /// attested NEAR backend when the gateway has not rewritten the request
    /// body. Never logged, serialized, or persisted.
    #[serde(skip)]
    pub raw_body: Option<bytes::Bytes>,

    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// Tool call information for completion messages
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionToolCall {
    /// Tool call ID (e.g., "toolu_xxx" for Anthropic, "call_xxx" for OpenAI)
    pub id: String,
    /// Tool name (e.g., "web_search")
    pub name: String,
    /// JSON-encoded arguments for the tool
    pub arguments: String,
    /// Thought signature for Gemini 3 models (internal use only, not exposed to clients)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionMessage {
    pub role: String,
    pub content: serde_json::Value,
    /// Tool call ID - required for tool role messages to match with assistant's tool_calls
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool calls made by the assistant - required for assistant messages that invoke tools
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<CompletionToolCall>>,
    /// Prior-turn reasoning echoed by the client so thinking models can
    /// continue across tool calls. Redacted like other client text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub capabilities: ModelCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub chat: bool,
    pub completion: bool,
    pub embeddings: bool,
}

// Port/Trait definitions (no implementations!)

/// Repository trait for fetching organization concurrent limits
/// Used by CompletionService to look up per-org rate limits
#[async_trait]
pub trait OrganizationConcurrentLimitRepository: Send + Sync {
    /// Get the concurrent request limit for an organization
    /// Returns None if no custom limit is set (use default)
    async fn get_concurrent_limit(&self, org_id: Uuid) -> Result<Option<u32>, anyhow::Error>;
}

/// The organization concurrency limit has no database source when the platform API decides
/// every request; a request with no decision in scope fails before this is asked.
pub struct NoLimitSource;

#[async_trait]
impl OrganizationConcurrentLimitRepository for NoLimitSource {
    async fn get_concurrent_limit(&self, _org_id: Uuid) -> Result<Option<u32>, anyhow::Error> {
        anyhow::bail!("the concurrency limit comes from the platform decision")
    }
}

#[cfg_attr(test, mockall::automock)]
#[async_trait]
pub trait CompletionServiceTrait: Send + Sync {
    /// Acquire one organization/model concurrency slot for a direct transport
    /// route. The returned lease releases the slot when dropped.
    async fn acquire_concurrent_slot(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
    ) -> Result<ConcurrentRequestGuard, CompletionError>;

    /// Whether `organization_id` may use the long-context tier of
    /// `model_name` (canonical), for a direct transport route that builds its
    /// own routing hints. From the organization's access policy alone, also
    /// for a model without such a tier now; the pool enforces it only where a
    /// tier boundary exists.
    async fn long_context_allowed(&self, organization_id: Uuid, model_name: &str) -> bool;

    /// [`Self::long_context_allowed`], with an internal error when the platform decides
    /// every request and none is in scope.
    async fn try_long_context_allowed(
        &self,
        organization_id: Uuid,
        model_name: &str,
    ) -> Result<bool, CompletionError> {
        Ok(self.long_context_allowed(organization_id, model_name).await)
    }

    /// Fail with [`CompletionError::ContextLengthExceeded`] when `request`
    /// needs more context than its organization may use on the model, for a
    /// route that does other paid work before dispatch. An unknown model or a
    /// failed model lookup fails here with dispatch's error. Dispatch checks
    /// again.
    async fn check_long_context_limit(
        &self,
        request: &CompletionRequest,
    ) -> Result<(), CompletionError>;

    /// Create a streaming completion
    async fn create_chat_completion_stream(
        &self,
        request: CompletionRequest,
    ) -> Result<StreamingResult, CompletionError>;

    /// Create a completion on the model the request names. The model is
    /// resolved for the request's organization.
    async fn create_chat_completion(
        &self,
        request: CompletionRequest,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
        self.run_chat_completion(request, None).await
    }

    /// Create a completion on a model the platform chose for its own work,
    /// such as a conversation title. `model` replaces `request.model` and is
    /// resolved as a trusted caller, so the work does not depend on the
    /// grants of the organization it is done (and billed) for.
    ///
    /// A model name from a request cannot take this path: a
    /// [`PlatformModel`](crate::models::PlatformModel) cannot be built from a
    /// string.
    async fn create_platform_chat_completion(
        &self,
        model: crate::models::PlatformModel,
        request: CompletionRequest,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
        self.run_chat_completion(request, Some(model)).await
    }

    /// The completion behind [`Self::create_chat_completion`] and
    /// [`Self::create_platform_chat_completion`]. Implement this one; call
    /// one of those two. With a platform model, `request.model` is ignored.
    async fn run_chat_completion(
        &self,
        request: CompletionRequest,
        platform_model: Option<crate::models::PlatformModel>,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError>;

    /// Execute an audio transcription request with concurrent request limiting
    async fn audio_transcription(
        &self,
        organization_id: uuid::Uuid,
        model_id: uuid::Uuid,
        model_name: &str,
        params: inference_providers::AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<inference_providers::AudioTranscriptionResponse, CompletionError>;

    /// Execute a rerank request with proper concurrent request limiting.
    ///
    /// Each organization has a per-model concurrent request limit (default: 64).
    /// This method acquires a concurrent slot before calling the inference provider.
    /// If the limit is exceeded, returns CompletionError::RateLimitExceeded (429 HTTP status).
    /// Slots are automatically released after the provider call (success or error).
    async fn try_rerank(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        params: inference_providers::RerankParams,
    ) -> Result<inference_providers::RerankResponse, CompletionError>;

    /// Execute an embeddings request as a raw passthrough with concurrent request limiting.
    async fn try_embeddings(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, CompletionError>;

    /// Execute a privacy classification request as a raw passthrough with concurrent request limiting.
    async fn try_privacy_classify(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, CompletionError>;

    /// Execute a score request with proper concurrent request limiting.
    ///
    /// Each organization has a per-model concurrent request limit (default: 64).
    /// This method acquires a concurrent slot before calling the inference provider.
    /// If the limit is exceeded, returns CompletionError::RateLimitExceeded (429 HTTP status).
    /// Slots are automatically released after the provider call (success or error).
    async fn try_score(
        &self,
        organization_id: Uuid,
        model_id: Uuid,
        model_name: &str,
        request_hash: String,
        params: inference_providers::ScoreParams,
    ) -> Result<inference_providers::ScoreResponse, CompletionError>;

    /// Resolve an active model by canonical name or alias, for `caller` (for
    /// capability checks, etc.). `None` if the name is unknown or names an
    /// unlisted model the caller may not use.
    async fn get_model(
        &self,
        model_name: &str,
        caller: crate::models::ModelCaller,
    ) -> Result<Option<crate::models::ModelWithPricing>, anyhow::Error>;

    /// Get the inference provider pool for direct access
    fn get_inference_provider_pool(
        &self,
    ) -> std::sync::Arc<crate::inference_provider_pool::InferenceProviderPool>;

    /// Drop the cached concurrent-limit entry for an organization so the next
    /// request reads the freshly-written value from the repository.
    ///
    /// Called by the admin service after a successful PATCH of
    /// `organizations.concurrent_limit` so admin changes take effect
    /// immediately instead of waiting for the 5-minute TTL.
    async fn invalidate_org_concurrent_limit(&self, org_id: Uuid);
}
