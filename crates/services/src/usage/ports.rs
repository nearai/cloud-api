use super::provider_attribution::ProviderAttribution;
use super::text_pricing::{TextPricingProfile, TextServiceTier};
use crate::responses::models::ResponseId;
pub use crate::usage::reporting::{InferenceUsageHistoryQuery, InferenceUsageReportRow};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Type of inference operation being performed
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceType {
    /// Standard chat completion (non-streaming)
    ChatCompletion,
    /// Streaming chat completion
    ChatCompletionStream,
    /// Image generation from text prompt
    ImageGeneration,
    /// Image editing/inpainting
    ImageEdit,
    /// Audio transcription
    AudioTranscription,
    /// Document reranking
    Rerank,
    /// Text similarity scoring
    Score,
    /// Text embeddings
    Embedding,
    /// Privacy classification (PII span detection)
    PrivacyClassify,
    /// Typed decisions through the System One protocol.
    Decisions,
}

impl InferenceType {
    /// Convert to string representation for database storage
    pub fn as_str(&self) -> &str {
        match self {
            InferenceType::ChatCompletion => "chat_completion",
            InferenceType::ChatCompletionStream => "chat_completion_stream",
            InferenceType::ImageGeneration => "image_generation",
            InferenceType::ImageEdit => "image_edit",
            InferenceType::AudioTranscription => "audio_transcription",
            InferenceType::Rerank => "rerank",
            InferenceType::Score => "score",
            InferenceType::Embedding => "embedding",
            InferenceType::PrivacyClassify => "privacy_classify",
            InferenceType::Decisions => "decisions",
        }
    }
}

impl std::fmt::Display for InferenceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl std::str::FromStr for InferenceType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "chat_completion" => Ok(InferenceType::ChatCompletion),
            "chat_completion_stream" => Ok(InferenceType::ChatCompletionStream),
            "image_generation" => Ok(InferenceType::ImageGeneration),
            "image_edit" => Ok(InferenceType::ImageEdit),
            "audio_transcription" => Ok(InferenceType::AudioTranscription),
            "rerank" => Ok(InferenceType::Rerank),
            "score" => Ok(InferenceType::Score),
            "embedding" => Ok(InferenceType::Embedding),
            "privacy_classify" => Ok(InferenceType::PrivacyClassify),
            "decisions" => Ok(InferenceType::Decisions),
            _ => Err(format!("Unknown inference type: {}", s)),
        }
    }
}

/// Why an inference stream ended
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Stream completed normally (model emitted stop token)
    Completed,
    /// Stream ended without the provider ever declaring a finish reason
    Incomplete,
    /// Hit max tokens limit
    Length,
    /// Content was filtered by safety systems
    ContentFilter,
    /// Client closed connection mid-stream
    ClientDisconnect,
    /// Provider returned an error during stream
    ProviderError,
    /// Request timed out
    Timeout,
    /// Tool/function call requested by model
    ToolCalls,
    /// Model decided to stop (explicit stop sequence)
    Stop,
    /// Request was rate limited (HTTP 429)
    RateLimited,
    /// Unmapped stop reason - stores the original value
    Other(String),
}

impl StopReason {
    /// Convert to database string representation
    pub fn as_str(&self) -> &str {
        match self {
            StopReason::Completed => "completed",
            StopReason::Incomplete => "incomplete",
            StopReason::Length => "length",
            StopReason::ContentFilter => "content_filter",
            StopReason::ClientDisconnect => "client_disconnect",
            StopReason::ProviderError => "provider_error",
            StopReason::Timeout => "timeout",
            StopReason::ToolCalls => "tool_calls",
            StopReason::Stop => "stop",
            StopReason::RateLimited => "rate_limited",
            StopReason::Other(s) => s.as_str(),
        }
    }

    /// Parse from database string representation
    pub fn parse(s: &str) -> Self {
        match s {
            "completed" => StopReason::Completed,
            "incomplete" => StopReason::Incomplete,
            "length" => StopReason::Length,
            "content_filter" => StopReason::ContentFilter,
            "client_disconnect" => StopReason::ClientDisconnect,
            "provider_error" => StopReason::ProviderError,
            "timeout" => StopReason::Timeout,
            "tool_calls" => StopReason::ToolCalls,
            "stop" => StopReason::Stop,
            "rate_limited" => StopReason::RateLimited,
            other => StopReason::Other(other.to_string()),
        }
    }

    /// Parse from OpenAI-compatible finish_reason field (string version)
    pub fn from_finish_reason(reason: &str) -> Self {
        match reason {
            "stop" => StopReason::Stop,
            "length" => StopReason::Length,
            "content_filter" => StopReason::ContentFilter,
            "tool_calls" | "function_call" => StopReason::ToolCalls,
            other => StopReason::Other(other.to_string()),
        }
    }

    /// Convert from inference provider's FinishReason enum
    pub fn from_provider_finish_reason(reason: &inference_providers::FinishReason) -> Self {
        match reason {
            inference_providers::FinishReason::Stop => StopReason::Stop,
            inference_providers::FinishReason::Length => StopReason::Length,
            inference_providers::FinishReason::ContentFilter => StopReason::ContentFilter,
            inference_providers::FinishReason::ToolCalls => StopReason::ToolCalls,
        }
    }

    /// Resolve why a finished stream ended, from the signals the interceptor observed
    pub fn for_stream_outcome(
        error: Option<&inference_providers::CompletionError>,
        stream_completed: bool,
        finish_reason: Option<&inference_providers::FinishReason>,
    ) -> Self {
        match (error, stream_completed, finish_reason) {
            (Some(err), _, _) => Self::from_completion_error(err),
            (None, false, _) => StopReason::ClientDisconnect,
            (None, true, Some(reason)) => Self::from_provider_finish_reason(reason),
            (None, true, None) => StopReason::Incomplete,
        }
    }

    /// Map from inference provider CompletionError to StopReason
    pub fn from_completion_error(err: &inference_providers::CompletionError) -> Self {
        match err {
            inference_providers::CompletionError::Admission { status_code, .. }
            | inference_providers::CompletionError::HttpError { status_code, .. } => {
                match status_code {
                    408 => StopReason::Timeout,
                    429 => StopReason::RateLimited,
                    500..=599 => StopReason::ProviderError,
                    _ => StopReason::ProviderError,
                }
            }
            inference_providers::CompletionError::CompletionError(msg) => {
                let msg_lower = msg.to_lowercase();
                if msg_lower.contains("timeout") {
                    StopReason::Timeout
                } else if msg_lower.contains("rate limit") || msg_lower.contains("too many") {
                    StopReason::RateLimited
                } else {
                    StopReason::ProviderError
                }
            }
            inference_providers::CompletionError::InvalidResponse(_) => StopReason::ProviderError,
            inference_providers::CompletionError::NoPubKeyProvider(_) => StopReason::ProviderError,
            inference_providers::CompletionError::E2eeReplay(_) => StopReason::ProviderError,
            inference_providers::CompletionError::Unknown(_) => StopReason::ProviderError,
            // Internal stop-reason label only (not the client-facing status,
            // which is a 400). Grouped with the other non-timeout/non-ratelimit
            // error variants, matching the siblings above.
            inference_providers::CompletionError::ClientMediaError(_) => StopReason::ProviderError,
            inference_providers::CompletionError::Timeout { .. } => StopReason::Timeout,
        }
    }
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

// ============================================
// Service Traits
// ============================================

#[async_trait::async_trait]
pub trait UsageServiceTrait: Send + Sync {
    async fn credit_provider_policy_version(&self) -> Result<i64, UsageError> {
        Err(UsageError::InternalError(
            "Credit provider policy unavailable".into(),
        ))
    }

    fn measure_admission(&self, _organization_id: Uuid) -> bool {
        true
    }

    /// Release expired reservations without charging their estimates.
    async fn expire_budgets(&self) -> Result<u64, UsageError> {
        Ok(0)
    }
    async fn admit_external(
        &self,
        _identity: BillingIdentity,
        _features: super::budget::UsageFeatures,
        _report_id: Uuid,
        _mode: super::budget::policy::AdmissionMode,
    ) -> Result<super::budget::BudgetAdmission, UsageError> {
        Err(UsageError::InternalError(
            "external monetary admission is unavailable".into(),
        ))
    }

    /// Stop counting an abandoned attempt as running while temporarily retaining its funding.
    async fn mark_budget_unknown(
        &self,
        _organization_id: Uuid,
        _id: Uuid,
    ) -> Result<(), UsageError> {
        Err(UsageError::InternalError(
            "unknown budget outcome is unavailable".into(),
        ))
    }

    /// Release only an attempt known not to have reached upstream execution.
    async fn release_budget(&self, _organization_id: Uuid, _id: Uuid) -> Result<(), UsageError> {
        Err(UsageError::InternalError(
            "budget release is unavailable".into(),
        ))
    }

    /// Reserve an immutable local estimate and claim this execution exactly once.
    async fn admit(
        &self,
        _identity: BillingIdentity,
        _features: super::budget::UsageFeatures,
    ) -> Result<Option<Uuid>, UsageError> {
        Err(UsageError::InternalError(
            "monetary admission is unavailable".into(),
        ))
    }

    /// Record usage after an API call completes
    async fn record_usage(
        &self,
        request: RecordUsageServiceRequest,
    ) -> Result<UsageLogEntry, UsageError>;

    /// Record usage from the public API endpoint.
    /// Resolves model by name, validates per-variant fields, and delegates to `record_usage`.
    /// `discount` is applied after catalog pricing (see [`UsageDiscount`]).
    async fn record_usage_from_api(
        &self,
        organization_id: Uuid,
        workspace_id: Uuid,
        api_key_id: Uuid,
        request: RecordUsageApiRequest,
        discount: Option<UsageDiscount>,
        admission_id: Option<Uuid>,
    ) -> Result<UsageLogEntry, UsageError>;

    /// Check if organization can make an API call (pre-flight check)
    async fn check_can_use(&self, organization_id: Uuid) -> Result<UsageCheckResult, UsageError>;

    /// Get current balance for an organization
    async fn get_balance(
        &self,
        organization_id: Uuid,
    ) -> Result<Option<OrganizationBalanceInfo>, UsageError>;

    /// Get usage history for an organization
    /// Returns a tuple of (entries, total), where total is the organization's
    /// recorded request count rather than a scan of its rows
    async fn get_usage_history(
        &self,
        organization_id: Uuid,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError>;

    /// Get current spending limit for an organization
    async fn get_limit(
        &self,
        organization_id: Uuid,
    ) -> Result<Option<OrganizationLimit>, UsageError>;

    /// Get active credit limit rows that contribute to the unified limit.
    async fn get_credit_limits(
        &self,
        organization_id: Uuid,
    ) -> Result<Vec<OrganizationCreditLimit>, UsageError>;

    /// Get usage history for a specific API key
    /// Returns a tuple of (entries, total_count)
    async fn get_usage_history_by_api_key(
        &self,
        api_key_id: Uuid,
        credit_type: Option<&str>,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError>;

    /// Get usage history for a specific API key with permission checking
    /// This method verifies the user has access to the workspace and that the API key exists
    /// Returns a tuple of (entries, total_count)
    async fn get_api_key_usage_history_with_permissions(
        &self,
        workspace_id: Uuid,
        api_key_id: Uuid,
        user_id: Uuid,
        credit_type: Option<&str>,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> Result<(Vec<UsageLogEntry>, i64), UsageError>;

    /// Get costs by inference IDs (for HuggingFace billing integration)
    /// Returns costs for each inference_id that was found and belongs to the organization
    async fn get_costs_by_inference_ids(
        &self,
        organization_id: Uuid,
        inference_ids: Vec<Uuid>,
    ) -> Result<Vec<InferenceCost>, UsageError>;

    /// Get per-model usage aggregation for an organization from `start_date` up to
    /// `end_date` (exclusive; open-ended when `None`).
    /// Returns one row per model: summed tokens, summed cost (nano-dollars), and request count.
    async fn get_usage_by_model(
        &self,
        organization_id: Uuid,
        start_date: Timestamp,
        end_date: Option<Timestamp>,
    ) -> Result<Vec<UsageByModelEntry>, UsageError>;

    async fn list_inference_usage_history(
        &self,
        query: InferenceUsageHistoryQuery,
    ) -> Result<(Vec<InferenceUsageReportRow>, i64), UsageError>;
}

// ============================================
// Repository Traits
// ============================================

#[async_trait::async_trait]
pub trait UsageRepository: Send + Sync {
    async fn credit_provider_policy_version(&self) -> anyhow::Result<i64> {
        anyhow::bail!("Credit provider policy unavailable")
    }

    async fn mark_budget_unknown(
        &self,
        _organization_id: Uuid,
        _id: Uuid,
        _grace_seconds: i32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("unknown budget outcome is unavailable")
    }
    async fn release_budget(&self, _organization_id: Uuid, _id: Uuid) -> anyhow::Result<()> {
        anyhow::bail!("budget release is unavailable")
    }
    async fn expire_budgets(&self) -> anyhow::Result<u64> {
        Ok(0)
    }
    async fn admit_budget(
        &self,
        _reservation: &super::budget::BudgetReservation,
    ) -> Result<(), UsageError> {
        Err(UsageError::InternalError(
            "monetary admission is unavailable".into(),
        ))
    }

    /// Record usage and update balance atomically.
    async fn record_usage(&self, request: RecordUsageDbRequest) -> anyhow::Result<UsageLogEntry>;

    /// Get current balance for an organization
    async fn get_balance(
        &self,
        organization_id: Uuid,
    ) -> anyhow::Result<Option<OrganizationBalanceInfo>>;

    /// Get usage history for an organization
    /// Returns a tuple of (entries, total), where total is the organization's
    /// recorded request count rather than a scan of its rows
    async fn get_usage_history(
        &self,
        organization_id: Uuid,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)>;

    /// Get usage history for a specific API key
    /// Returns a tuple of (entries, total_count)
    async fn get_usage_history_by_api_key(
        &self,
        api_key_id: Uuid,
        credit_type: Option<&str>,
        limit: Option<i64>,
        offset: Option<i64>,
    ) -> anyhow::Result<(Vec<UsageLogEntry>, i64)>;

    /// Get total spend for a specific API key
    async fn get_api_key_spend(&self, api_key_id: Uuid) -> anyhow::Result<i64>;

    /// Get costs by inference IDs (for HuggingFace billing integration)
    /// Returns costs for each inference_id that was found and belongs to the organization
    async fn get_costs_by_inference_ids(
        &self,
        organization_id: Uuid,
        inference_ids: Vec<Uuid>,
    ) -> anyhow::Result<Vec<InferenceCost>>;

    /// Whether a usage row of `organization_id` and `workspace_id` for `id`
    /// ended with [`StopReason::ClientDisconnect`]. `id` matches the row's
    /// `provider_request_id`; a `resp_<uuid>` id also matches its `response_id`.
    /// Rows of any other organization or workspace never match.
    ///
    /// The default answers `false`, so an implementation without the lookup
    /// reports every missing signature as not found.
    async fn has_client_disconnect_usage(
        &self,
        _organization_id: Uuid,
        _workspace_id: Uuid,
        _id: &str,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Get per-model usage aggregation for an organization from `start_date` up to
    /// `end_date` (exclusive; open-ended when `None`).
    async fn get_usage_by_model(
        &self,
        organization_id: Uuid,
        start_date: Timestamp,
        end_date: Option<Timestamp>,
    ) -> anyhow::Result<Vec<UsageByModelEntry>>;

    async fn list_inference_usage_history(
        &self,
        query: InferenceUsageHistoryQuery,
    ) -> anyhow::Result<(Vec<InferenceUsageReportRow>, i64)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HourlyProgress {
    /// Latest `hour` present in usage_hourly (None when the table is empty).
    pub max_hour: Option<Timestamp>,
    /// First raw UTC hour at or after `max_hour + 1h` (or the oldest raw hour when max_hour is None).
    pub next_raw_hour: Option<Timestamp>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecomputeReport {
    pub rows_written: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DayTotals {
    pub request_count: i64,
    pub total_tokens: i64,
    pub total_cost: i64,
    pub ttft_count: i64,
    pub error_count: i64,
    pub incomplete_count: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DayParity {
    pub day: jiff::civil::Date,
    pub raw: DayTotals,
    pub aggregate: DayTotals,
}

impl DayParity {
    pub fn is_ok(&self) -> bool {
        self.raw == self.aggregate
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateLockBehavior {
    /// Return `Ok(None)` when another transaction holds the aggregate lock.
    SkipIfBusy,
    /// Wait for the aggregate lock. The transaction statement timeout still applies.
    Wait,
}

#[async_trait::async_trait]
pub trait UsageHourlyRepository: Send + Sync {
    async fn progress(&self) -> anyhow::Result<HourlyProgress>;
    /// Replace usage_hourly rows for [from, to) from raw. `SkipIfBusy` returns `Ok(None)`
    /// when another transaction holds the aggregate lock.
    async fn recompute(
        &self,
        from: Timestamp,
        to: Timestamp,
        lock_behavior: AggregateLockBehavior,
    ) -> anyhow::Result<Option<RecomputeReport>>;
    async fn day_parity(&self, day: jiff::civil::Date) -> anyhow::Result<DayParity>;
}

#[async_trait::async_trait]
pub trait ModelRepository: Send + Sync {
    /// Get model by name
    async fn get_model_by_name(&self, model_name: &str) -> anyhow::Result<Option<ModelPricing>>;

    /// Get model by UUID
    async fn get_model_by_id(&self, model_id: Uuid) -> anyhow::Result<Option<ModelPricing>>;
}

#[async_trait::async_trait]
pub trait OrganizationLimitsRepository: Send + Sync {
    /// Get current limits for an organization
    async fn get_current_limits(
        &self,
        organization_id: Uuid,
    ) -> anyhow::Result<Option<OrganizationLimit>>;

    /// Get current limit rows for an organization.
    async fn get_current_limit_breakdown(
        &self,
        organization_id: Uuid,
    ) -> anyhow::Result<Vec<OrganizationCreditLimit>>;
}

// ============================================
// Service Data Structures
// ============================================

/// Request to record usage from the public API.
/// Uses a tagged union (`#[serde(tag = "type")]`) so each usage kind
/// carries only its relevant fields and the set is extensible.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RecordUsageApiRequest {
    /// Token-based chat completion usage
    ChatCompletion {
        /// Model name to look up pricing
        model: String,
        /// Number of input/prompt tokens
        input_tokens: Option<i32>,
        /// Number of output/completion tokens
        output_tokens: Option<i32>,
        /// Number of prompt tokens that were cache hits
        cache_read_tokens: Option<i32>,
        /// External identifier (e.g., provider request ID) used as
        /// an idempotency key. Stored as `provider_request_id` and
        /// hashed to a deterministic UUID v5 for `inference_id`.
        /// Duplicate calls with the same id within the same org
        /// return the existing record without double-charging.
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Image generation or editing
    ImageGeneration {
        /// Model name to look up pricing
        model: String,
        /// Number of images generated
        image_count: i32,
        /// External identifier (e.g., provider request ID) used as
        /// an idempotency key. Stored as `provider_request_id` and
        /// hashed to a deterministic UUID v5 for `inference_id`.
        /// Duplicate calls with the same id within the same org
        /// return the existing record without double-charging.
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Audio transcription billed by whole seconds of input duration.
    AudioTranscription {
        model: String,
        /// Positive duration rounded up to the nearest second.
        duration_seconds: i32,
        /// External idempotency key (see [`Self::ChatCompletion`]'s `id`)
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Input-token-billed, output-less inference. Bills
    /// `input_tokens × input_cost_per_token` on the named model (no output
    /// cost, no cache pricing) and differs from its siblings only in the
    /// recorded `inference_type` label. inference-proxy reports these for
    /// direct `sk-` requests to the matching `completions.near.ai`
    /// endpoints — previously mislabeled as `chat_completion`, or (for
    /// privacy classify) dropped entirely. See nearai/infra#169.
    Embedding {
        /// Model name to look up pricing
        model: String,
        /// Number of input tokens (must be positive)
        input_tokens: i32,
        /// External idempotency key (see [`Self::ChatCompletion`]'s `id`)
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Document reranking (billed like [`Self::Embedding`])
    Rerank {
        model: String,
        input_tokens: i32,
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Text similarity scoring (billed like [`Self::Embedding`])
    Score {
        model: String,
        input_tokens: i32,
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
    /// Privacy/PII classification (billed like [`Self::Embedding`])
    PrivacyClassify {
        model: String,
        input_tokens: i32,
        id: String,
        #[serde(flatten)]
        provider_attribution: ProviderAttribution,
    },
}

/// Request to record usage (service layer)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheWriteBilling {
    /// Cache-write tokens, included in `input_tokens`.
    pub tokens: i32,
    /// Explicit cache-write price in nano-dollars per token.
    pub cost_per_token: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordUsageServiceRequest {
    /// Monetary reservation, distinct from the public provider-derived inference id.
    pub budget_id: Option<Uuid>,
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    pub model_id: Uuid,
    pub input_tokens: i32,
    pub output_tokens: i32,
    /// Number of prompt tokens that were cache hits (subset of input_tokens)
    pub cache_read_tokens: i32,
    /// Optional separately-priced cache writes (also a subset of input_tokens).
    pub cache_write: Option<CacheWriteBilling>,
    /// Cache-write tokens for an exact text pricing profile. These are also a
    /// subset of input_tokens; the rate comes from the selected profile row.
    pub profiled_cache_write_tokens: i32,
    /// Explicit tier forwarded to the provider for profiled text models.
    pub requested_service_tier: Option<TextServiceTier>,
    /// Tier returned by the provider. Kept as a string so unknown future
    /// values can trigger fail-safe pricing instead of deserialization loss.
    pub provider_service_tier: Option<String>,
    pub inference_type: InferenceType,
    /// Time to first token in milliseconds
    pub ttft_ms: Option<i32>,
    /// Average inter-token latency in milliseconds
    pub avg_itl_ms: Option<f64>,
    /// Inference UUID (hashed from provider_request_id)
    pub inference_id: Option<Uuid>,
    /// Raw request ID from the inference provider (e.g., vLLM chat_id)
    pub provider_request_id: Option<String>,
    /// Why the inference stream ended
    pub stop_reason: Option<StopReason>,
    /// Response ID for Response API calls (FK to responses table)
    pub response_id: Option<ResponseId>,
    /// Number of images generated (for image generation requests)
    pub image_count: Option<i32>,
    pub provider_attribution: ProviderAttribution,
    /// Provider-side discount applied after catalog pricing (see
    /// [`UsageDiscount`]). `None` records the row at list price.
    pub discount: Option<UsageDiscount>,
    /// How a write whose `(organization_id, inference_id)` already exists is
    /// handled. `true` (the default, for reporters that may retry) treats it as
    /// a retry and returns the stored row. `false` (the inference pipeline, which
    /// writes once per request it served) records it under a new
    /// `inference_id`, so a provider id seen before is not taken for a retry.
    pub dedupe_on_conflict: bool,
}

/// Who a usage row bills and for which catalog model. Named fields keep the
/// four same-typed ids from being transposed at a call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingIdentity {
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    pub model_id: Uuid,
}

impl RecordUsageServiceRequest {
    /// A request carrying only who is billed and the kind of inference, with
    /// every measurement zero or absent. Callers fill in what they measured
    /// with struct-update syntax:
    ///
    /// ```ignore
    /// RecordUsageServiceRequest {
    ///     input_tokens,
    ///     stop_reason: Some(StopReason::Completed),
    ///     ..RecordUsageServiceRequest::base(identity, InferenceType::Embedding)
    /// }
    /// ```
    ///
    /// A new billing field gets its neutral value here, once.
    pub fn base(identity: BillingIdentity, inference_type: InferenceType) -> Self {
        let BillingIdentity {
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
        } = identity;
        Self {
            budget_id: None,
            organization_id,
            workspace_id,
            api_key_id,
            model_id,
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: 0,
            cache_write: None,
            profiled_cache_write_tokens: 0,
            requested_service_tier: None,
            provider_service_tier: None,
            inference_type,
            ttft_ms: None,
            avg_itl_ms: None,
            inference_id: None,
            provider_request_id: None,
            stop_reason: None,
            response_id: None,
            image_count: None,
            provider_attribution: ProviderAttribution::default(),
            discount: None,
            dedupe_on_conflict: true,
        }
    }
}

/// Basis points in one whole (100%).
const DISCOUNT_BASIS_POINTS_PER_UNIT: i128 = 10_000;

/// A provider-side discount applied to one usage row after pricing, held in
/// basis points (1 bp = 0.01%).
///
/// Trusted reporters carry it on `POST /v1/internal/usage` as
/// `discount_to_user`: the same fraction an aggregator lane publishes in its
/// models document, so the price a user is shown and the amount the ledger
/// records come from one setting. The catalog rate stays the list price; the
/// discounted amounts are what the row is recorded (and credit-allocated)
/// at, and the list amounts are kept in `billing_details` so every invoice
/// line can be traced back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageDiscount {
    basis_points: u16,
}

/// Costs after [`UsageDiscount::apply_to_costs`], plus the `billing_details`
/// document carrying the list amounts.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscountedCosts {
    pub input_cost: i64,
    pub output_cost: i64,
    pub total_cost: i64,
    pub billing_details: serde_json::Value,
}

impl UsageDiscount {
    /// Organization discounts accept whole basis points, including fully discounted usage.
    pub fn from_basis_points(basis_points: u16) -> Result<Self, UsageError> {
        if basis_points == 0 || basis_points > 10_000 {
            return Err(UsageError::ValidationError(
                "discount_basis_points must be between 1 and 10000".into(),
            ));
        }
        Ok(Self { basis_points })
    }

    /// Parse a fraction of the list price such as `0.2` (20% off).
    ///
    /// Returns `Ok(None)` for `0` (no discount). Rejects non-finite values,
    /// anything outside `[0, 1)` (a discount of 100% or more would record
    /// free or negative rows) and fractions that are not a multiple of
    /// `0.0001` within a small float tolerance, so a row is never recorded
    /// at a rate the reporter did not mean.
    pub fn from_fraction(fraction: f64) -> Result<Option<Self>, UsageError> {
        if !fraction.is_finite() || !(0.0..1.0).contains(&fraction) {
            return Err(UsageError::ValidationError(
                "discount_to_user must be a number in the range [0, 1)".into(),
            ));
        }
        let scaled = fraction * DISCOUNT_BASIS_POINTS_PER_UNIT as f64;
        let rounded = scaled.round();
        // A fraction just below 1 (e.g. 0.99999999995) passes the range check
        // but rounds to 10_000 bp, which would record every amount as zero.
        if rounded >= DISCOUNT_BASIS_POINTS_PER_UNIT as f64 {
            return Err(UsageError::ValidationError(
                "discount_to_user must stay below 1 (a 100% discount is not allowed)".into(),
            ));
        }
        if (scaled - rounded).abs() > 1e-6 {
            return Err(UsageError::ValidationError(
                "discount_to_user must be a multiple of 0.0001".into(),
            ));
        }
        // `rounded` is in [0, 10_000) here, so the narrowing cast is exact.
        let basis_points = rounded as u16;
        if basis_points == 0 {
            return Ok(None);
        }
        Ok(Some(Self { basis_points }))
    }

    /// The discount in basis points (`2_000` = 20% off).
    pub fn basis_points(&self) -> u16 {
        self.basis_points
    }

    /// The discount as a fraction of the list price (`0.2` = 20% off).
    pub fn fraction(&self) -> f64 {
        self.basis_points as f64 / DISCOUNT_BASIS_POINTS_PER_UNIT as f64
    }

    /// Discount one non-negative nano-dollar amount, rounding half up.
    pub fn apply(&self, list_amount: i64) -> Result<i64, UsageError> {
        if list_amount < 0 {
            return Err(UsageError::ValidationError(
                "amounts must be non-negative before discounting".into(),
            ));
        }
        let keep = DISCOUNT_BASIS_POINTS_PER_UNIT - i128::from(self.basis_points);
        let discounted = (i128::from(list_amount) * keep + DISCOUNT_BASIS_POINTS_PER_UNIT / 2)
            / DISCOUNT_BASIS_POINTS_PER_UNIT;
        i64::try_from(discounted).map_err(|_| {
            UsageError::CostCalculationOverflow(format!(
                "Discounted amount overflow: {list_amount} at {} bp",
                self.basis_points
            ))
        })
    }

    /// Discount the priced input and output amounts, recompute the total from
    /// the discounted parts, and record the list amounts under
    /// `billing_details.discount`, merged into any existing pricing snapshot.
    ///
    /// Each component is rounded on its own, so `total_cost` can differ by one
    /// nano-dollar from rounding the list total once. Any pricing snapshot
    /// already in `billing_details` (for example a profiled row's
    /// `rounding.rounded_total`) keeps its list-price figures; the `discount`
    /// block is what explains the net amounts on the row.
    pub fn apply_to_costs(
        &self,
        list_input_cost: i64,
        list_output_cost: i64,
        billing_details: Option<serde_json::Value>,
    ) -> Result<DiscountedCosts, UsageError> {
        let input_cost = self.apply(list_input_cost)?;
        let output_cost = self.apply(list_output_cost)?;
        let total_cost = input_cost.checked_add(output_cost).ok_or_else(|| {
            UsageError::CostCalculationOverflow(format!(
                "Discounted total overflow: {input_cost} + {output_cost}"
            ))
        })?;
        let list_total_cost = list_input_cost
            .checked_add(list_output_cost)
            .ok_or_else(|| {
                UsageError::CostCalculationOverflow(format!(
                    "List total overflow: {list_input_cost} + {list_output_cost}"
                ))
            })?;
        let discount = serde_json::json!({
            "discount_to_user": self.fraction(),
            "basis_points": self.basis_points,
            "list_input_cost": list_input_cost,
            "list_output_cost": list_output_cost,
            "list_total_cost": list_total_cost,
        });
        let billing_details = match billing_details {
            Some(serde_json::Value::Object(mut snapshot)) => {
                snapshot.insert("discount".to_string(), discount);
                serde_json::Value::Object(snapshot)
            }
            // The column is constrained to JSON objects, so a non-object
            // snapshot cannot come from the database; keep it rather than
            // drop it if a caller ever passes one.
            Some(other) => serde_json::json!({ "snapshot": other, "discount": discount }),
            None => serde_json::json!({ "discount": discount }),
        };
        Ok(DiscountedCosts {
            input_cost,
            output_cost,
            total_cost,
            billing_details,
        })
    }
}

/// Request to record usage (database layer)
/// All costs use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct RecordUsageDbRequest {
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    pub model_id: Uuid,
    pub model_name: String, // Denormalized canonical model name
    pub input_tokens: i32,
    pub output_tokens: i32,
    pub cache_read_tokens: i32,
    pub cache_write_tokens: i32,
    pub billing_details: Option<serde_json::Value>,
    pub service_tier: Option<String>,
    pub context_band: Option<String>,
    pub input_cost: i64,
    pub output_cost: i64,
    pub total_cost: i64,
    pub inference_type: InferenceType,
    /// Time to first token in milliseconds
    pub ttft_ms: Option<i32>,
    /// Average inter-token latency in milliseconds
    pub avg_itl_ms: Option<f64>,
    /// Inference UUID (hashed from provider_request_id)
    pub inference_id: Option<Uuid>,
    /// Raw request ID from the inference provider (e.g., vLLM chat_id)
    pub provider_request_id: Option<String>,
    /// Why the inference stream ended
    pub stop_reason: Option<StopReason>,
    /// Response ID for Response API calls (FK to responses table)
    pub response_id: Option<ResponseId>,
    /// Number of images generated (for image generation requests)
    pub image_count: Option<i32>,
    pub provider_attribution: ProviderAttribution,
    /// See [`RecordUsageServiceRequest::dedupe_on_conflict`].
    pub dedupe_on_conflict: bool,
}

/// Model pricing information
/// All costs use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct ModelPricing {
    pub id: Uuid,
    pub model_name: String, // Canonical model name
    pub input_cost_per_token: i64,
    pub output_cost_per_token: i64,
    pub cost_per_image: i64,
    /// Cost per cached input token. `None` = cache pricing disabled (cached
    /// tokens billed at `input_cost_per_token`); `Some(x)` (x >= 0) = cached
    /// tokens billed at `x` (`Some(0)` = genuinely free).
    pub cache_read_cost_per_token: Option<i64>,
    pub text_pricing: Option<TextPricingProfile>,
}

/// Organization spending limit
/// All amounts use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct OrganizationLimit {
    pub spend_limit: i64,
    /// Remaining attributed capacity across active credit types.
    pub available: i64,
    /// Unresolved overage from already-executed usage. New usage is blocked
    /// while this is positive. Added capacity automatically settles the debt.
    pub unfunded: i64,
}

/// One active credit source contributing to an organization's spending limit.
/// All amounts use fixed scale of 9 (nano-dollars) and USD currency.
#[derive(Debug, Clone)]
pub struct OrganizationCreditLimit {
    pub credit_type: String,
    pub source: Option<String>,
    /// Gross allocated amount before transfers.
    pub amount: i64,
    /// Nonnegative capacity transferred out to other organizations.
    pub transferred_out: i64,
    /// Net capacity for this source: `max(amount - transferred_out, 0)`.
    pub effective_capacity: i64,
    pub consumed: i64,
    /// Remaining spendable capacity: `max(effective_capacity - consumed, 0)`.
    pub available: i64,
    pub currency: String,
}

/// Immutable portion of a usage charge paid by one credit type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
pub struct CreditAllocation {
    #[serde(rename = "type")]
    pub credit_type: String,
    pub amount: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub organization_limit_id: Option<Uuid>,
    pub policy_version: String,
}

/// Cost breakdown for a request
/// All costs use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct CostBreakdown {
    pub input_cost: i64,
    pub output_cost: i64,
    pub total_cost: i64,
}

/// Inference cost for billing (HuggingFace compatible)
/// Cost is in nano-USD (10^-9 USD)
#[derive(Debug, Clone)]
pub struct InferenceCost {
    pub inference_id: Uuid,
    pub cost_nano_usd: i64,
}

/// Result of checking if organization can use credits
/// All amounts use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub enum UsageCheckResult {
    Allowed { remaining: i64 },
    LimitExceeded { spent: i64, limit: i64 },
    NoCredits,  // No credits available - must purchase credits
    NoLimitSet, // No spending limit configured - must set limit
}

/// Organization balance information
/// All amounts use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct OrganizationBalanceInfo {
    pub organization_id: Uuid,
    /// Historical consumption not yet assigned to a credit type, in nano-USD.
    pub legacy_unattributed_amount: i64,
    pub total_spent: i64,
    pub last_usage_at: Option<Timestamp>,
    pub total_requests: i64,
    pub total_tokens: i64,
    pub updated_at: Timestamp,
}

/// Per-model usage aggregation over a time window.
/// Cost is in nano-dollars (scale 9).
#[derive(Debug, Clone)]
pub struct UsageByModelEntry {
    pub model: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub total_cost: i64,
    pub request_count: i64,
}

/// Usage log entry
/// All costs use fixed scale of 9 (nano-dollars) and USD currency
#[derive(Debug, Clone)]
pub struct UsageLogEntry {
    pub id: Uuid,
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    pub model_id: Uuid,
    pub model: String, // Canonical model name from models table
    pub input_tokens: i32,
    pub output_tokens: i32,
    pub cache_read_tokens: i32,
    pub cache_write_tokens: i32,
    pub billing_details: Option<serde_json::Value>,
    pub service_tier: Option<String>,
    pub context_band: Option<String>,
    pub total_tokens: i32,
    pub input_cost: i64,
    pub output_cost: i64,
    pub total_cost: i64,
    pub inference_type: InferenceType,
    pub created_at: Timestamp,
    /// Time to first token in milliseconds
    pub ttft_ms: Option<i32>,
    /// Average inter-token latency in milliseconds
    pub avg_itl_ms: Option<f64>,
    /// Inference UUID (hashed from provider_request_id)
    pub inference_id: Option<Uuid>,
    /// Raw request ID from the inference provider (e.g., vLLM chat_id)
    pub provider_request_id: Option<String>,
    /// Why the inference stream ended
    pub stop_reason: Option<StopReason>,
    /// Response ID for Response API calls (FK to responses table)
    pub response_id: Option<ResponseId>,
    /// Number of images generated (for image generation requests)
    pub image_count: Option<i32>,
    /// True if this was a newly inserted record, false if it was a duplicate.
    /// This flag is used internally to prevent double-counting cost metrics
    /// when idempotent requests are retried with the same inference_id.
    /// The database balance is correctly updated only for new inserts,
    /// and this flag ensures metrics tracking follows the same pattern.
    pub was_inserted: bool,
    /// None marks pre-attribution historical usage. New zero-cost usage uses
    /// Some(empty), preserving the distinction without fake allocations.
    pub credit_allocations: Option<Vec<CreditAllocation>>,
    pub funded_amount: Option<i64>,
    pub unfunded_amount: Option<i64>,
    pub allocation_policy_version: Option<String>,
    pub provider_attribution: ProviderAttribution,
}

// ============================================
// Error Types
// ============================================

#[derive(Debug, Clone)]
pub enum UsageError {
    ProviderCreditsUnavailable,
    ModelNotFound(String),
    InternalError(String),
    LimitExceeded(String),
    CapacityExceeded,
    AdmissionPolicyUnavailable,
    Unauthorized(String),
    NotFound(String),
    CostCalculationOverflow(String),
    ValidationError(String),
    ReportingTimeout,
}

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UsageError::ProviderCreditsUnavailable => {
                write!(f, "No eligible credits for the selected provider")
            }
            UsageError::ModelNotFound(msg) => write!(f, "Model not found: {msg}"),
            UsageError::InternalError(msg) => write!(f, "Internal error: {msg}"),
            UsageError::LimitExceeded(msg) => write!(f, "Limit exceeded: {msg}"),
            UsageError::AdmissionPolicyUnavailable => write!(f, "Admission policy unavailable"),
            UsageError::CapacityExceeded => write!(f, "Too many unsettled executions"),
            UsageError::Unauthorized(msg) => write!(f, "Unauthorized: {msg}"),
            UsageError::NotFound(msg) => write!(f, "Not found: {msg}"),
            UsageError::CostCalculationOverflow(msg) => {
                write!(f, "Cost calculation overflow: {msg}")
            }
            UsageError::ValidationError(msg) => write!(f, "Validation error: {msg}"),
            UsageError::ReportingTimeout => write!(f, "Usage reporting query timed out"),
        }
    }
}

impl std::error::Error for UsageError {}

#[cfg(test)]
mod tests {
    use super::StopReason;
    use inference_providers::{CompletionError, FinishReason};

    #[test]
    fn stream_without_a_finish_reason_is_incomplete() {
        assert_eq!(
            StopReason::for_stream_outcome(None, true, None),
            StopReason::Incomplete
        );
    }

    #[test]
    fn declared_finish_reason_maps_to_the_provider_value() {
        assert_eq!(
            StopReason::for_stream_outcome(None, true, Some(&FinishReason::Stop)),
            StopReason::Stop
        );
        assert_eq!(
            StopReason::for_stream_outcome(None, true, Some(&FinishReason::Length)),
            StopReason::Length
        );
    }

    #[test]
    fn unfinished_stream_is_a_disconnect() {
        assert_eq!(
            StopReason::for_stream_outcome(None, false, None),
            StopReason::ClientDisconnect
        );
    }

    #[test]
    fn error_outranks_disconnect_and_incomplete() {
        let error = CompletionError::Timeout {
            operation: "stream".to_string(),
            timeout_seconds: 30,
        };
        assert_eq!(
            StopReason::for_stream_outcome(Some(&error), false, None),
            StopReason::Timeout
        );
    }

    #[test]
    fn incomplete_round_trips_through_its_database_string() {
        assert_eq!(StopReason::Incomplete.as_str(), "incomplete");
        assert_eq!(StopReason::parse("incomplete"), StopReason::Incomplete);
    }
}
