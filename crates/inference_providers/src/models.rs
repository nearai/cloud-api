use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: MessageRole,
    /// Message content - passthrough any structure (text string or array of content parts)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Prior-turn reasoning echoed by the client (`reasoning_content`) so a
    /// thinking model can continue its chain of thought across tool calls.
    /// Serialized verbatim for OpenAI-compatible open-model engines
    /// (vLLM/SGLang, Chutes); see `strip_reasoning_content` for upstreams
    /// with strict message schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Drop `reasoning_content` from every message before sending to an upstream
/// whose message schema rejects unknown properties (OpenAI/Azure-style
/// `openai_compatible` externals). Self-hosted and attested engines keep it:
/// interleaved thinking across tool calls depends on it.
pub fn strip_reasoning_content(messages: &mut [ChatMessage]) {
    for msg in messages.iter_mut() {
        msg.reasoning_content = None;
    }
}

/// Remove every `cache_control` breakpoint from a chat message's content parts.
///
/// #666: the API model now preserves `cache_control` on text/image content parts
/// so it survives the re-serialize into [`ChatMessage::content`] and reaches the
/// Anthropic converter. Every OTHER upstream (self-hosted vLLM, openai_compatible,
/// gemini, Chutes) serializes `ChatMessage.content` verbatim into its outgoing
/// request, and those APIs may 400 on an unknown `cache_control` field on a
/// content part. Pre-#666 the breakpoint was silently dropped at deserialization,
/// so it never reached them; this restores that exact behaviour for the
/// non-Anthropic paths. Anthropic must NOT call this — it reads `cache_control`
/// off the content to build its native breakpoints.
///
/// Only touches array-shaped content (the OpenAI content-parts form); a bare
/// string content never carries a breakpoint and is left untouched, so the
/// common (uncached / string-content) request stays byte-identical to before.
pub fn strip_cache_control(messages: &mut [ChatMessage]) {
    for msg in messages.iter_mut() {
        let Some(serde_json::Value::Array(parts)) = msg.content.as_mut() else {
            continue;
        };
        for part in parts.iter_mut() {
            if let Some(obj) = part.as_object_mut() {
                obj.remove("cache_control");
            }
        }
    }
}

/// Delta message in streaming chat completions
/// All fields are optional as they may not be present in every chunk
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<MessageRole>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Preserve any additional fields the upstream emits that we don't
    /// have an explicit slot for. Without this, serde silently drops
    /// unknown delta fields on deserialize and they never reach the
    /// client. Specifically: the inference-proxy's server-side agent
    /// loop (nearai/inference-proxy#144) emits a synthetic
    /// `delta.nearai_tool_result` chunk between iterations carrying
    /// the tool's grounded output — without flatten this chunk is
    /// stripped before it leaves cloud-api, even though the
    /// `tool_calls` and final `content` make it through.
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Tool call in a message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Tool call ID (optional in streaming mode where it may come in a later chunk)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Tool type (optional in streaming mode where it may come in a later chunk)
    #[serde(rename = "type")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    pub function: FunctionCall,
    /// Index of the tool call in streaming responses (for tracking multiple parallel tool calls)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<i64>,
    /// Thought signature for Gemini 3 models (required for tool calls to work correctly)
    /// Only included if the model returned one - older models don't use this
    #[serde(flatten, with = "crate::thought_signature")]
    pub thought_signature: Option<String>,
}

/// Delta tool call in streaming chat completions
/// All fields are optional as they may not be present in every chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
    /// Thought signature for Gemini tool-call replay, emitted in both wire formats
    #[serde(flatten, with = "crate::thought_signature")]
    pub thought_signature: Option<String>,
}

/// Function call details
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    /// Function name (optional in streaming mode where it may come in a later chunk)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Delta function call in streaming chat completions
/// All fields are optional as they may not be present in every chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// Tool definition for available tools
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub type_: String,
    pub function: FunctionDefinition,
}

/// Function definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: serde_json::Value,
    /// The client's `function.strict`, kept for adapters that translate tools
    /// to another wire format (the OpenAI Responses bridge, whose default is
    /// strict). Never serialized, so Chat Completions bodies are unchanged.
    #[serde(default, skip_serializing)]
    pub strict: Option<bool>,
}

/// Tool choice specification
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    String(String), // "none", "auto", "required"
    Function {
        #[serde(rename = "type")]
        type_: String, // "function"
        function: FunctionChoice,
    },
}

/// Function choice specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionChoice {
    pub name: String,
}

/// Streaming options
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamOptions {
    /// Whether to include usage statistics in the final chunk
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,

    /// Whether to send incremental usage stats in every chunk (vLLM-specific)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuous_usage_stats: Option<bool>,

    /// Provider-specific streaming options that should survive typed parsing.
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// OpenAI Chat Completions processing tier. `fast` is accepted as the public
/// alias and normalized to the canonical `priority` value before forwarding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatServiceTier {
    Auto,
    Default,
    Flex,
    #[serde(alias = "fast")]
    Priority,
}

/// Operator scheduler priority, in the inclusive range -1000..=1000; default 0.
/// Higher values run first. The organization admin service and database CHECK
/// validate writes; request paths carry the value loaded from that column.
pub type RequestPriority = i32;

/// Routing-only placement inputs: the pool's size estimate and class, and
/// the completion service's affinity key. Set in process, on
/// [`ChatCompletionParams::placement`], and never serialized, so a client
/// cannot set any of it and none of it reaches an upstream body.
#[derive(Clone, Default)]
pub struct PlacementContext {
    /// Input tokens only: prefill cost, lane load and the context-window
    /// requirement. Output length (`max_tokens`) never enters routing.
    pub prompt_tokens: Option<u64>,
    /// The prompt exceeds the model's base-tier capacity: the lane class
    /// placement admits on, and the tier class the pool routes on.
    pub prefill_heavy: bool,
    /// Derived from customer identity or content: never logged (the
    /// placement crate's key type has no `Debug`).
    pub affinity: Option<placement::affinity::AffinityKey>,
    pub affinity_source: placement::decision::AffinitySource,
    /// Explicit session affinity for encrypted chat when placement falls back.
    pub legacy_session_affinity: Option<placement::affinity::AffinityKey>,
}

impl std::fmt::Debug for PlacementContext {
    // Manual: prints whether an affinity key is present, never the key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlacementContext")
            .field("prompt_tokens", &self.prompt_tokens)
            .field("prefill_heavy", &self.prefill_heavy)
            .field("affinity", &self.affinity.is_some())
            .field("affinity_source", &self.affinity_source)
            .field(
                "legacy_session_affinity",
                &self.legacy_session_affinity.is_some(),
            )
            .finish()
    }
}

/// Request body field that selects an engine's prompt-cache namespace.
pub const CACHE_SALT_FIELD: &str = "cache_salt";

/// Server-derived prompt-cache namespace for engines that support
/// `cache_salt`. Set in process on [`ChatCompletionParams::upstream_cache_salt`],
/// never deserialized from a client body. The value is derived from tenant
/// identity, so `Debug` never prints it.
#[derive(Clone, PartialEq, Eq)]
pub struct UpstreamCacheSalt(String);

impl UpstreamCacheSalt {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for UpstreamCacheSalt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UpstreamCacheSalt(<redacted>)")
    }
}

/// Parameters for chat completion requests (matches OpenAI API)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionParams {
    /// Operator-controlled scheduler priority. Never accepted from or exposed in JSON.
    #[serde(skip)]
    pub request_priority: RequestPriority,
    /// Routing-only facts from the pool. Never accepted from or sent in JSON.
    #[serde(skip)]
    pub placement: PlacementContext,
    /// Model ID to use for the completion
    pub model: String,

    /// List of messages comprising the conversation so far
    pub messages: Vec<ChatMessage>,

    /// Maximum number of completion tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<i64>,

    /// Legacy parameter - use max_completion_tokens instead
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,

    /// Sampling temperature between 0 and 2
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Nucleus sampling parameter (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Number of chat completion choices to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<i64>,

    /// Whether to stream back partial progress
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Stop sequences (up to 4)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,

    /// Frequency penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Presence penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Logit bias for specific tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<serde_json::Map<String, serde_json::Value>>,

    /// Whether to return log probabilities
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,

    /// Number of most likely tokens to return at each position
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<i64>,

    /// Unique identifier for the end-user
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// Random seed for deterministic sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    /// Tools that the model may call
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,

    /// Controls which tool is called by the model
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Whether to enable parallel function calling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// Metadata for the request (up to 16 key-value pairs)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,

    /// Whether to store the output for model distillation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    /// Streaming options
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ChatServiceTier>,

    /// Output modalities: ["text"], ["audio"], or ["text", "audio"] (for Qwen3-Omni)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,

    /// Original Chat Completions JSON for protocol-specific adapters. This
    /// in-memory sidecar is never serialized to an upstream provider.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub original_request: Option<serde_json::Value>,

    /// Organization-scoped prompt-cache namespace set by the completion
    /// service. Never accepted from or serialized to JSON directly; providers
    /// whose engines support `cache_salt` write it with
    /// [`Self::apply_upstream_cache_salt`].
    #[serde(skip)]
    pub upstream_cache_salt: Option<UpstreamCacheSalt>,

    /// Exact unmodified client request bytes for verbatim forwarding to an
    /// attested NEAR backend that supports header-carried gateway controls
    /// (`X-NearAI-Cache-Salt`, `X-NearAI-Include-Usage`) without `X-Request-Hash`.
    /// `None` whenever the gateway mutated the request body or translated from
    /// another API surface. Never serialized or logged.
    #[serde(skip)]
    pub raw_body: Option<bytes::Bytes>,

    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

impl ChatCompletionParams {
    /// Remove a client `cache_salt` from `extra` and the original request
    /// sidecar, returning the `extra` value. A client salt is an input to the
    /// server namespace, never forwarded as is.
    pub fn take_client_cache_salt(&mut self) -> Option<serde_json::Value> {
        if let Some(original) = self
            .original_request
            .as_mut()
            .and_then(|value| value.as_object_mut())
        {
            original.remove(CACHE_SALT_FIELD);
        }
        self.extra.remove(CACHE_SALT_FIELD)
    }

    /// Replace any body `cache_salt` with the server-derived namespace. With
    /// no server namespace the body carries no `cache_salt` at all, so client
    /// input can never select an engine cache namespace.
    pub fn apply_upstream_cache_salt(&mut self) {
        self.extra.remove(CACHE_SALT_FIELD);
        if let Some(salt) = &self.upstream_cache_salt {
            self.extra.insert(
                CACHE_SALT_FIELD.to_string(),
                serde_json::Value::String(salt.as_str().to_string()),
            );
        }
    }

    /// Streaming fields on an upstream request are the server's to set. They
    /// leave `extra` as well: it serializes after the typed fields, so a copy
    /// there would replace them on the wire.
    pub fn set_stream_fields(&mut self, continuous_usage_stats: Option<bool>) {
        self.stream = Some(true);
        self.stream_options = Some(StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats,
            extra: Default::default(),
        });
        self.extra.remove("stream");
        self.extra.remove("stream_options");
    }

    /// Customer JSON cannot select scheduler policy, including in adapters
    /// that use the original request sidecar. Preserve unrelated provider fields.
    pub fn strip_client_priority(&mut self) {
        self.extra.remove("priority");
        self.extra.remove("request_priority");
        if let Some(original) = self
            .original_request
            .as_mut()
            .and_then(|value| value.as_object_mut())
        {
            original.remove("priority");
            original.remove("request_priority");
        }
    }

    /// The engine assigns its own request id: customer JSON cannot set `rid`
    /// (SGLang) or `request_id` (vLLM), including in the original request
    /// sidecar.
    pub fn strip_client_request_ids(&mut self) {
        self.extra.remove("rid");
        self.extra.remove("request_id");
        if let Some(original) = self
            .original_request
            .as_mut()
            .and_then(|value| value.as_object_mut())
        {
            original.remove("rid");
            original.remove("request_id");
        }
    }

    /// Third-party providers get neither our internal user id nor a request to
    /// keep the exchange: `store` retains it in our provider account, and
    /// `metadata` is only accepted alongside `store`. A client's own `user`
    /// stays in `extra`; client copies of `store` and `metadata` are removed.
    pub fn strip_third_party_retention(&mut self) {
        self.user = None;
        self.store = None;
        self.metadata = None;
        self.extra.remove("store");
        self.extra.remove("metadata");
        if let Some(original) = self
            .original_request
            .as_mut()
            .and_then(|value| value.as_object_mut())
        {
            original.remove("store");
            original.remove("metadata");
        }
    }
}

/// Parameters for text completion requests (legacy OpenAI API)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionParams {
    /// Model ID to use for completion
    pub model: String,

    /// Text prompt to complete
    pub prompt: String,

    /// Maximum number of tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,

    /// Sampling temperature (0-2)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Nucleus sampling (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Number of completions to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<i64>,

    /// Whether to stream partial progress
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Stop sequences
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,

    /// Frequency penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Presence penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Logit bias for specific tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<serde_json::Map<String, serde_json::Value>>,

    /// Include log probabilities for N most likely tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<i64>,

    /// Echo the prompt in the completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub echo: Option<bool>,

    /// Generate best_of completions server-side
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_of: Option<i64>,

    /// Random seed for deterministic sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    /// Unique identifier for end-user
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// Text suffix for completion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,

    /// Streaming options
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
    #[serde(alias = "function_call")]
    ToolCalls,
}

/// Deserialize an optional usage detail without letting a malformed value fail
/// the enclosing chunk or response: anything that is not a valid `T` becomes
/// `None`. Upstream usage parse errors would otherwise surface as stream errors
/// (see `sse_parser.rs`) or failed non-streaming responses.
fn deserialize_lenient<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Ok(None);
    }
    // No usage field is an array, and serde would map one onto a struct's
    // fields by position.
    let parsed = if value.is_array() {
        None
    } else {
        serde_json::from_value(value).ok()
    };
    if parsed.is_none() {
        // Distinguishes "reported a count we could not parse" from "reported
        // none". The value itself is not logged.
        tracing::debug!(
            detail_type = std::any::type_name::<T>(),
            "Discarding malformed usage detail"
        );
    }
    Ok(parsed)
}

/// OpenAI's `usage.completion_tokens_details`, a breakdown of
/// `completion_tokens`. Typed so that a re-serialized response carries only
/// these standard keys, never a provider's extras (the allowlist intent of
/// `TokenUsage`, #465).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CompletionTokensDetails {
    /// Tokens spent on reasoning. This is the field OpenAI-compatible clients
    /// read for the reasoning count.
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_tokens: Option<i32>,
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub audio_tokens: Option<i32>,
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub accepted_prediction_tokens: Option<i32>,
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub rejected_prediction_tokens: Option<i32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: i32,
    pub completion_tokens: i32,
    pub total_tokens: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<serde_json::Value>,
    /// OpenAI-standard breakdown of `completion_tokens` (OpenAI, OpenRouter
    /// and vLLM report the reasoning count here).
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// SGLang's top-level reasoning count, as the provider sent it. Deprecated
    /// alias of `completion_tokens_details.reasoning_tokens`, kept for existing
    /// readers. For the effective, clamped count use `reasoning_tokens()`.
    #[serde(
        default,
        deserialize_with = "deserialize_lenient",
        skip_serializing_if = "Option::is_none"
    )]
    pub reasoning_tokens: Option<i32>,
}

impl TokenUsage {
    pub fn new(prompt_tokens: i32, completion_tokens: i32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            ..Default::default()
        }
    }

    /// Same as `new` but with `prompt_tokens_details.cached_tokens` set for cache-hit testing.
    pub fn new_with_cache(prompt_tokens: i32, completion_tokens: i32, cached_tokens: i32) -> Self {
        let details = if cached_tokens != 0 {
            Some(serde_json::json!({ "cached_tokens": cached_tokens }))
        } else {
            None
        };
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: details,
            ..Default::default()
        }
    }

    /// Number of prompt tokens that were cache hits (OpenAI-style prompt_tokens_details.cached_tokens).
    /// Returns 0 if missing or invalid.
    /// Clamps to [0, prompt_tokens] to avoid invalid usage when providers report inconsistent values.
    pub fn cached_tokens(&self) -> i32 {
        let Some(ref details) = self.prompt_tokens_details else {
            return 0;
        };
        let Some(v) = details.get("cached_tokens") else {
            return 0;
        };
        let n = v
            .as_i64()
            .and_then(|n64| i32::try_from(n64).ok())
            .unwrap_or(0);
        n.min(self.prompt_tokens).max(0)
    }

    /// Number of prompt tokens used to create an Anthropic prompt-cache entry.
    /// This provider-specific detail is a non-overlapping subset of
    /// `prompt_tokens`, after cache-read tokens are accounted for.
    pub fn cache_creation_tokens(&self) -> i32 {
        let Some(ref details) = self.prompt_tokens_details else {
            return 0;
        };
        let Some(value) = details.get("cache_creation_tokens") else {
            return 0;
        };
        let tokens = value
            .as_i64()
            .and_then(|value| i32::try_from(value).ok())
            .unwrap_or(0)
            .max(0);
        tokens.min(self.prompt_tokens.saturating_sub(self.cached_tokens()))
    }

    /// Number of OpenAI prompt tokens written to implicit cache. This remains
    /// separate from Anthropic's `cache_creation_tokens` field.
    pub fn cache_write_tokens(&self) -> i32 {
        let Some(ref details) = self.prompt_tokens_details else {
            return 0;
        };
        let Some(value) = details.get("cache_write_tokens") else {
            return 0;
        };
        let tokens = value
            .as_i64()
            .and_then(|value| i32::try_from(value).ok())
            .unwrap_or(0)
            .max(0);
        tokens.min(self.prompt_tokens.saturating_sub(self.cached_tokens()))
    }

    /// Reasoning tokens the provider reported: the standard
    /// `completion_tokens_details.reasoning_tokens`, else SGLang's top-level
    /// `reasoning_tokens`. `None` when the provider reported neither.
    /// For internal use, the count is clamped to `[0, completion_tokens]`,
    /// since reasoning is a subset of the completion. The wire keeps the
    /// provider's own values (see `ensure_standard_reasoning_details`).
    pub fn reasoning_tokens(&self) -> Option<i32> {
        self.completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens)
            .or(self.reasoning_tokens)
            .map(|tokens| tokens.min(self.completion_tokens).max(0))
    }

    /// Fill `completion_tokens_details.reasoning_tokens`, where OpenAI-compatible
    /// clients read the count, when the provider reported one only in SGLang's
    /// top-level field. The provider's value is copied unmodified, so both
    /// fields carry the same number; a negative value is not copied. An
    /// existing standard value is left as is, the legacy field is kept, and
    /// nothing is added when the provider reported no count.
    pub fn ensure_standard_reasoning_details(&mut self) {
        if self
            .completion_tokens_details
            .as_ref()
            .is_some_and(|details| details.reasoning_tokens.is_some())
        {
            return;
        }
        let Some(tokens) = self.reasoning_tokens.filter(|tokens| *tokens >= 0) else {
            return;
        };
        self.completion_tokens_details
            .get_or_insert_with(CompletionTokensDetails::default)
            .reasoning_tokens = Some(tokens);
    }
}

/// Audio output data (for Qwen3-Omni and similar models)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioOutput {
    /// Base64-encoded audio data
    pub data: String,
    /// MIME type of the audio (e.g., "audio/wav", "audio/mp3")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

/// Validated E2EE v4 SSE frame kind, populated exclusively by the v4 SSE parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum V4SseFrameKind {
    Event,
    End,
    Abort,
}

/// Chat completion streaming chunk (matches OpenAI format).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique identifier for the completion
    pub id: String,

    /// Object type - always "chat.completion.chunk"
    pub object: String,

    /// Unix timestamp of when the chunk was created
    pub created: i64,

    /// Model used for the completion
    pub model: String,

    /// Backend configuration fingerprint
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,

    /// List of completion choices
    pub choices: Vec<ChatChoice>,

    /// Usage statistics (typically only in final chunk). OpenAI-compatible
    /// streaming chunks carry this as `null` until final usage is available.
    pub usage: Option<TokenUsage>,

    /// Actual processing tier used by the provider. Kept as a string so an
    /// unknown future value reaches the billing fail-safe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,

    /// Token IDs for the prompt (typically only in first chunk)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<i64>>,

    /// Modality indicator for Qwen3-Omni streaming ("text" or "audio")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modality: Option<String>,

    /// Set only by the E2EE v4 SSE parser when a negotiated v4 frame passed
    /// strict outer validation. Never deserialized from wire JSON.
    #[serde(skip)]
    pub v4_frame_kind: Option<V4SseFrameKind>,

    /// Preserve any additional top-level fields the upstream emits on a
    /// streaming chunk that we don't have an explicit slot for, so they
    /// survive the re-serialized streaming path (auto-redact / alias /
    /// non-OpenAI upstream normalization) instead of being silently
    /// dropped. Note: sglang attaches streaming hidden states inside
    /// `choices[].delta` (see [`ChatDelta::extra`]), not at this level.
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// Text completion streaming chunk (matches OpenAI legacy format)
///
/// Represents a single chunk in a streaming text completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunk {
    /// Unique identifier for the completion
    pub id: String,

    /// Object type - always "text_completion"
    pub object: String,

    /// Unix timestamp of when the chunk was created
    pub created: i64,

    /// Model used for the completion
    pub model: String,

    /// Backend configuration fingerprint
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,

    /// List of completion choices
    pub choices: Vec<TextChoice>,

    /// Usage statistics (typically only in final chunk)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

/// Choice in a chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    /// Choice index
    pub index: i64,

    /// Incremental message delta
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<ChatDelta>,

    /// Log probabilities for the choice tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogProbs>,

    /// Reason why generation finished
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,

    /// Provider-reported stop string or token ID, when available.
    #[serde(skip_serializing)]
    pub stop_reason: Option<serde_json::Value>,

    /// Token IDs generated in this chunk (streaming responses)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<i64>>,
}

/// Choice in a text completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextChoice {
    /// Choice index
    pub index: i64,

    /// Generated text content
    pub text: String,

    /// Log probabilities for the choice tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<TextLogProbs>,

    /// Reason why generation finished
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
}

/// Log probabilities for chat completion tokens
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogProbs {
    /// Log probabilities for each token
    pub content: Vec<TokenLogProb>,
}

/// Log probabilities for text completion tokens
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLogProbs {
    /// Tokens generated
    pub tokens: Vec<String>,
    /// Log probabilities for each token
    pub token_logprobs: Vec<Option<f32>>,
    /// Top log probabilities for each position
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<serde_json::Map<String, serde_json::Value>>>,
    /// Text offsets for each token
    pub text_offset: Vec<i64>,
}

/// UTF-8 token bytes or field-level E2EE ciphertext, forwarded without decryption.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LogProbBytes {
    Plain(Vec<u8>),
    Encrypted(String),
}

/// Log probability information for a single token
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogProb {
    /// The token
    pub token: String,
    /// Log probability of the token
    pub logprob: f32,
    /// UTF-8 bytes of the token, or their encrypted wire representation
    pub bytes: LogProbBytes,
    /// Top alternative tokens at this position
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<Vec<TopLogProb>>,
}

/// Top alternative token with log probability
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogProb {
    /// The token
    pub token: String,
    /// Log probability of the token
    pub logprob: f32,
    /// UTF-8 bytes of the token, or their encrypted wire representation
    pub bytes: LogProbBytes,
}

/// Generic streaming chunk that can represent either format
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StreamChunk {
    /// Chat completion chunk
    Chat(ChatCompletionChunk),
    /// Text completion chunk
    Text(CompletionChunk),
}

/// Complete (non-streaming) chat completion response (matches OpenAI format)
///
/// Represents the full response from a non-streaming chat completion request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique identifier for the completion
    pub id: String,

    /// Object type - always "chat.completion"
    pub object: String,

    /// Unix timestamp of when the completion was created
    pub created: i64,

    /// Model used for the completion
    pub model: String,

    /// List of completion choices
    pub choices: Vec<ChatCompletionResponseChoice>,

    /// Service tier used for processing the request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,

    /// Backend configuration fingerprint
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,

    /// Usage statistics
    pub usage: TokenUsage,

    /// Log probabilities for the prompt tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs: Option<serde_json::Value>,

    /// Token IDs for the prompt
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<i64>>,

    /// KV cache transfer parameters
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_transfer_params: Option<serde_json::Value>,

    /// Preserve any additional top-level fields the upstream emits that we
    /// don't have an explicit slot for (e.g. sglang's `sglext`/`metadata`),
    /// so they survive re-serialized response paths instead of being
    /// silently dropped. Per-choice provider fields (such as sglang's
    /// `hidden_states`) are captured by the catch-all on
    /// [`ChatCompletionResponseChoice`] instead.
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// Wrapper for chat completion response that includes raw bytes.
#[derive(Debug, Clone)]
pub struct ChatCompletionResponseWithBytes {
    /// The parsed response
    pub response: ChatCompletionResponse,

    /// For vLLM backends, `raw_bytes` are the exact bytes returned by the provider,
    /// and are used for hash/attestation verification.
    ///
    /// For external backends, `raw_bytes` are the bytes of our synthesized response,
    /// not the original provider HTTP body.
    pub raw_bytes: Vec<u8>,

    /// Which provider (trust tier and source) served this completion.
    /// Populated by each provider implementation so callers can surface it as an
    /// `x-serving-provider` response header without reaching back into the pool.
    pub serving: crate::ServingProvider,
}

/// Choice in a complete (non-streaming) chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponseChoice {
    /// Choice index
    pub index: i64,

    /// Complete message from the assistant
    pub message: ChatResponseMessage,

    /// Log probabilities for the choice tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<LogProbs>,

    /// Reason why generation finished
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,

    /// Token IDs generated for this choice
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<i64>>,

    /// Preserve any additional fields the upstream emits at the choice
    /// level that we don't have an explicit slot for. Without this, serde
    /// silently drops unknown per-choice fields on deserialize, so they
    /// never reach the client on re-serialized response paths (e.g. the
    /// auto-redact path, which rebuilds the body from this struct instead
    /// of forwarding the provider's raw bytes).
    ///
    /// Specifically: sglang attaches per-layer activations to each choice
    /// as `choices[].hidden_states` (sibling of `message`) when a request
    /// sets `return_hidden_states` — see
    /// sglang `entrypoints/openai/protocol.py::ChatCompletionResponseChoice`.
    /// Streaming hidden states live in `choices[].delta` and are covered by
    /// the catch-all on [`ChatDelta`] instead.
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// Message in a complete chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    /// Role of the message sender
    pub role: MessageRole,

    /// Text content of the message
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,

    /// Refusal message if the model refused to respond
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,

    /// Annotations for the message
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<serde_json::Value>,

    /// Audio content (if any)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,

    /// Legacy function call (deprecated, use tool_calls)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,

    /// Tool calls made by the model
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// Reasoning content for models that support chain-of-thought
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

impl Default for ChatResponseMessage {
    fn default() -> Self {
        Self {
            role: MessageRole::Assistant,
            content: None,
            refusal: None,
            annotations: None,
            audio: None,
            function_call: None,
            tool_calls: None,
            reasoning_content: None,
            reasoning: None,
        }
    }
}

/// Model object (matches OpenAI API)
/// Describes an OpenAI model offering that can be used with the API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// The Unix timestamp (in seconds) when the model was created
    pub created: i64,
    /// The model identifier, which can be referenced in the API endpoints
    pub id: String,
    /// The object type, which is always "model"
    pub object: String,
    /// The organization that owns the model
    pub owned_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_length: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_provider: Option<TopProviderInfo>,
}

impl ModelInfo {
    pub fn advertised_context_length(&self) -> Option<i32> {
        [
            self.context_length,
            self.max_model_len,
            self.top_provider
                .as_ref()
                .and_then(|provider| provider.context_length),
        ]
        .into_iter()
        .flatten()
        .filter(|value| *value > 0)
        .max()
    }

    pub fn advertised_max_output_length(&self) -> Option<i32> {
        [
            self.max_output_length,
            self.top_provider
                .as_ref()
                .and_then(|provider| provider.max_completion_tokens),
        ]
        .into_iter()
        .flatten()
        .filter(|value| *value > 0)
        .max()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopProviderInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<i32>,
}

/// vLLM returns OpenAI-compatible models response
#[derive(Deserialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

/// List models errors
#[derive(Debug, Error)]
pub enum ListModelsError {
    #[error("Failed to fetch models: {0}")]
    FetchError(String),
    #[error("Invalid response format")]
    InvalidResponse,
    #[error("Unknown error")]
    Unknown,
}

/// Chat completions errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum CompletionError {
    #[error("Admission refused ({status_code}): {message}")]
    Admission { status_code: u16, message: String },
    #[error("Failed to perform completion: {0}")]
    CompletionError(String),
    #[error("HTTP error {status_code}: {message}")]
    HttpError {
        status_code: u16,
        message: String,
        /// Whether this error came from an external provider (Anthropic/OpenAI/Gemini)
        /// vs our own vLLM infrastructure. External provider 4xx errors are mapped to 5xx
        /// since they represent infrastructure issues, not client errors.
        #[serde(default)]
        is_external: bool,
    },
    #[error("Invalid response format")]
    InvalidResponse(String),
    #[error("Unknown error")]
    Unknown(String),
    /// The engine could not fetch or decode a client-supplied image/video
    /// (unreachable URL, non-image bytes, "cannot identify image file"). This is
    /// a permanent client-input error: it is classified here on the RAW upstream
    /// body (before URL redaction) and carried as a typed variant so the status
    /// mapping doesn't have to re-derive it from the sanitized message.
    /// Non-retryable; surfaced to the client as a 400.
    #[error("Client media fetch/decode error: {0}")]
    ClientMediaError(String),
    /// No provider found matching the requested E2EE public key.
    /// Client should refresh their attestation report and retry.
    #[error("No provider found for encryption key: {0}")]
    NoPubKeyProvider(String),
    /// Upstream model TEE rejected a duplicate E2EE v4 request nonce
    /// (`error.code == "e2ee_replay"`). Non-retryable client error unless it
    /// occurred on an internal gateway retry after an earlier retryable error.
    #[error("Duplicate encrypted request nonce: {0}")]
    E2eeReplay(String),
    /// The request exceeded the per-call timeout configured on the provider.
    /// Distinct from connection errors: the request was sent and the server is
    /// (probably) still working — retrying the same request would just hit the
    /// same wall, so the pool treats this as non-retryable.
    ///
    /// `operation` is owned (not `&'static str`) so the `Deserialize` derive on
    /// this enum stays usable from arbitrary input lifetimes.
    #[error("Request timed out after {timeout_seconds}s during {operation}")]
    Timeout {
        operation: String,
        timeout_seconds: u64,
    },
}

/// Parameters for image generation requests
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationParams {
    /// Model ID to use for generation
    pub model: String,
    /// Text prompt describing the image to generate
    pub prompt: String,
    /// Number of images to generate (1-10, default: 1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<i32>,
    /// Size of the generated images in WxH format (e.g., "1024x1024", "512x512")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Response format: "b64_json" or "url" (only "b64_json" is supported for verifiable models)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// Quality of the generated image: "standard" or "hd" ("quality" parameter is not supported for verifiable models)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    /// Style of the generated image: "vivid" or "natural" ("style" parameter is not supported for verifiable models)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    /// Extra parameters for encryption headers and other pass-through data
    #[serde(flatten, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
    /// Verbatim client request body bytes forwarded untouched for E2EE v4 envelopes.
    #[serde(skip)]
    pub raw_body: Option<bytes::Bytes>,
}

/// Plaintext image billing metadata surfaced on E2EE v4 image generation responses.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImageGenerationUsage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<i32>,
}

/// Response from image generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationResponse {
    /// Unique identifier for the generation
    pub id: String,
    /// Unix timestamp of when the generation was created
    pub created: i64,
    /// Generated images
    pub data: Vec<ImageData>,
    /// Optional plaintext usage metadata (for E2EE v4 billing)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ImageGenerationUsage>,
    /// E2EE v4 encrypted response payload
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted_response: Option<String>,
}

/// Individual generated image
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageData {
    /// Base64-encoded image data (when response_format is "b64_json")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// URL to the generated image (when response_format is "url")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Revised prompt used for generation (if model modified it)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// Image generation response with raw bytes for TEE verification
#[derive(Debug, Clone)]
pub struct ImageGenerationResponseWithBytes {
    /// The parsed response
    pub response: ImageGenerationResponse,
    /// The raw bytes from the provider response (for hash verification)
    pub raw_bytes: Vec<u8>,
}

/// Image generation errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum ImageGenerationError {
    #[error("Failed to generate image: {0}")]
    GenerationError(String),
    #[error("HTTP error {status_code}: {message}")]
    HttpError { status_code: u16, message: String },
    #[error("E2EE replay rejected: {0}")]
    E2eeReplay(String),
}

/// Parameters for image edit requests
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEditParams {
    /// Model ID to use for editing
    pub model: String,
    /// Text prompt describing the edits to make
    pub prompt: String,
    /// Image bytes to edit (raw PNG/JPEG data)
    /// Wrapped in Arc to avoid cloning large data (up to 50 MiB) during retry attempts.
    /// Cloning ImageEditParams is now cheap (clones only the Arc pointer, not the data).
    pub image: Arc<Vec<u8>>,
    /// Size of the generated images in WxH format (e.g., "1024x1024", "512x512")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Response format: "b64_json" or "url" (only "b64_json" is supported for verifiable models)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
}

/// Image edit response (reuses same structure as image generation)
pub type ImageEditResponse = ImageGenerationResponse;

/// Image edit response with raw bytes (for TEE verification)
pub type ImageEditResponseWithBytes = ImageGenerationResponseWithBytes;

/// Image edit errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum ImageEditError {
    #[error("Failed to edit image: {0}")]
    EditError(String),
    #[error("HTTP error {status_code}: {message}")]
    HttpError { status_code: u16, message: String },
}

// ========== Rerank Models ==========

/// Parameters for document reranking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankParams {
    /// Model ID to use for reranking
    pub model: String,
    /// Query to rerank documents against
    pub query: String,
    /// Documents to rerank
    pub documents: Vec<String>,
    /// Extra parameters for future extensions
    #[serde(flatten, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
    /// Verbatim client request body bytes forwarded untouched for E2EE v4 envelopes.
    #[serde(skip)]
    pub raw_body: Option<bytes::Bytes>,
}

/// Response from document reranking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResponse {
    /// Unique identifier for the rerank request
    pub id: String,
    /// Model used for reranking
    pub model: String,
    /// Reranked results
    pub results: Vec<RerankResult>,
    /// Usage information (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<RerankUsage>,
    /// E2EE v4 encrypted response payload
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted_response: Option<String>,
    /// Raw provider response bytes preserved for verbatim E2EE v4 passthrough.
    #[serde(skip)]
    pub raw_bytes: Option<Vec<u8>>,
}

/// A numeric rerank score or its E2EE ciphertext.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum RerankScore {
    Plain(f64),
    Encrypted(String),
}

impl RerankScore {
    pub fn as_number(&self) -> Option<f64> {
        match self {
            Self::Plain(score) => Some(*score),
            Self::Encrypted(_) => None,
        }
    }
}

impl From<f64> for RerankScore {
    fn from(score: f64) -> Self {
        Self::Plain(score)
    }
}

/// Individual reranked result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    /// Index of the document in the original input
    pub index: i32,
    /// Relevance score (typically 0.0 to 1.0), or E2EE ciphertext.
    pub relevance_score: RerankScore,
    /// The document (can be string or object depending on provider)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<serde_json::Value>,
}

/// Usage information for rerank request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankUsage {
    /// Input tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i32>,
    /// Total number of tokens used
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<i32>,
}

/// Reranking errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum RerankError {
    #[error("Failed to rerank documents: {0}")]
    GenerationError(String),
    #[error("HTTP error {status_code}: {message}")]
    HttpError { status_code: u16, message: String },
    #[error("E2EE replay rejected: {0}")]
    E2eeReplay(String),
}

/// Attestation report errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum AttestationError {
    #[error("Failed to fetch attestation report: {0}")]
    FetchError(String),
    #[error("Invalid response format")]
    InvalidResponse(String),
    #[error("Signing address not found on this provider: {0}")]
    SigningAddressNotFound(String),
    #[error("No serving backends registered for this fleet")]
    NoServingBackends,
    #[error("No provider found that supports attestation reports for model: {0}")]
    ProviderNotFound(String),
    #[error("Unknown error")]
    Unknown(String),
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
}

// ========================================
// Audio Transcription
// ========================================

/// Parameters for audio transcription request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionParams {
    /// Model identifier (e.g., "openai/whisper-large-v3")
    pub model: String,

    /// Audio file bytes
    #[serde(skip)]
    pub file_bytes: Vec<u8>,

    /// Original filename (for content-type detection)
    #[serde(skip)]
    pub filename: String,

    /// Language code (e.g., "en", "es", optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,

    /// Response format: "json", "text", "verbose_json"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,

    /// Sampling temperature (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Timestamp granularities: "word", "segment"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp_granularities: Option<Vec<String>>,

    /// Additional provider-specific parameters
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

/// Word-level timing information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// Segment-level transcription with timing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    pub id: i32,
    pub seek: i32,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<i32>,
    pub temperature: f64,
    /// Optional: may be null in some provider responses
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_logprob: Option<f64>,
    /// Optional: may be null in some provider responses
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compression_ratio: Option<f64>,
    /// Optional: may be null in some provider responses
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_speech_prob: Option<f64>,
}

/// Audio transcription response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionResponse {
    /// Transcribed text
    pub text: String,

    /// Total audio duration in seconds (may be a string in some provider responses)
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(deserialize_with = "deserialize_duration")]
    pub duration: Option<f64>,

    /// Duration reported by providers using the audio usage object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<AudioTranscriptionUsage>,

    /// Detected language code
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,

    /// Transcription segments with timing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<TranscriptionSegment>>,

    /// Word-level timing information
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TranscriptionWord>>,

    /// Unique identifier for the transcription
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// Usage shape returned by duration-based transcription providers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionUsage {
    #[serde(rename = "type")]
    pub usage_type: Option<String>,
    #[serde(default, deserialize_with = "deserialize_duration")]
    pub seconds: Option<f64>,
}

impl AudioTranscriptionResponse {
    pub fn billable_duration(&self) -> Option<f64> {
        self.duration
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .or_else(|| {
                self.usage.as_ref().and_then(|usage| {
                    (usage.usage_type.as_deref() == Some("duration"))
                        .then_some(usage.seconds)
                        .flatten()
                        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                })
            })
    }
}

/// Custom deserializer to handle duration as either string or number
fn deserialize_duration<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    use serde_json::Value;

    let value = Value::deserialize(deserializer)?;
    match value {
        Value::Null => Ok(None),
        Value::Number(n) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| Error::custom("duration must be a valid f64")),
        Value::String(s) => s
            .parse::<f64>()
            .ok()
            .map(Some)
            .ok_or_else(|| Error::custom("duration string must be a valid number")),
        _ => Err(Error::custom("duration must be a number or string")),
    }
}

/// Audio transcription errors
#[derive(Debug, Error, Clone, Serialize, Deserialize)]
pub enum AudioTranscriptionError {
    #[error("Admission refused ({status_code}): {message}")]
    Admission { status_code: u16, message: String },
    #[error("Transcription error: {0}")]
    TranscriptionError(String),

    #[error("HTTP error {status_code}: {message}")]
    HttpError { status_code: u16, message: String },
}

/// Whether an audio-transcription HTTP status returned by the provider is a
/// genuine client-input rejection (malformed / unsupported / oversized audio)
/// rather than a provider-side failure.
///
/// Client-input 4xx (400/413/415/422) are surfaced to the caller as
/// `invalid_request_error`, logged at warn (so a burst of bad uploads does not
/// page on-call), and not retried across providers — the same payload fails
/// everywhere. Everything else — 401/403 (our backend credentials), 404
/// (missing/stale route), 408 (timeout), 429 (rate limit), and 5xx — is a
/// server-side failure: logged at error, eligible for failover, and surfaced as
/// a 5xx, never as misleading bad-audio guidance.
pub fn is_client_audio_input_status(status_code: u16) -> bool {
    matches!(status_code, 400 | 413 | 415 | 422)
}

/// Utility function to detect audio MIME type from filename extension
///
/// Used by audio transcription providers to set proper Content-Type headers
/// in multipart form uploads.
///
/// # Examples
///
/// ```
/// # use inference_providers::models::detect_audio_content_type;
/// assert_eq!(detect_audio_content_type("speech.mp3"), "audio/mpeg");
/// assert_eq!(detect_audio_content_type("recording.wav"), "audio/wav");
/// assert_eq!(detect_audio_content_type("unknown.xyz"), "application/octet-stream");
/// ```
pub fn detect_audio_content_type(filename: &str) -> String {
    let ext = filename.rsplit('.').next().unwrap_or("");
    match ext.to_lowercase().as_str() {
        "mp3" => "audio/mpeg",
        "mp4" | "m4a" => "audio/mp4",
        "wav" => "audio/wav",
        "webm" => "audio/webm",
        "flac" => "audio/flac",
        "ogg" => "audio/ogg",
        _ => "application/octet-stream",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcription_duration_accepts_both_provider_shapes() {
        let verbose: AudioTranscriptionResponse = serde_json::from_value(serde_json::json!({
            "text": "ok", "duration": "3.2"
        }))
        .unwrap();
        assert_eq!(verbose.billable_duration(), Some(3.2));

        let usage: AudioTranscriptionResponse = serde_json::from_value(serde_json::json!({
            "text": "ok", "usage": {"type": "duration", "seconds": 4.5}
        }))
        .unwrap();
        assert_eq!(usage.billable_duration(), Some(4.5));

        let invalid: AudioTranscriptionResponse = serde_json::from_value(serde_json::json!({
            "text": "ok", "duration": 0, "usage": {"type": "tokens", "seconds": 10}
        }))
        .unwrap();
        assert_eq!(invalid.billable_duration(), None);
    }

    #[test]
    fn set_stream_fields_is_the_only_copy_on_the_wire() {
        for value in [
            serde_json::Value::Null,
            serde_json::json!("x"),
            serde_json::json!([]),
            serde_json::json!(true),
            serde_json::json!({"include_usage": false}),
        ] {
            let mut params: ChatCompletionParams = serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [],
            }))
            .unwrap();
            params.extra.insert("stream_options".to_string(), value);
            params
                .extra
                .insert("stream".to_string(), serde_json::json!(false));

            params.set_stream_fields(Some(true));

            let wire = serde_json::to_string(&params).unwrap();
            assert_eq!(wire.matches("\"stream_options\"").count(), 1);
            assert_eq!(wire.matches("\"stream\"").count(), 1);
            let parsed: serde_json::Value = serde_json::from_str(&wire).unwrap();
            assert_eq!(parsed["stream"], true);
            assert_eq!(parsed["stream_options"]["include_usage"], true);
            assert_eq!(parsed["stream_options"]["continuous_usage_stats"], true);
        }
    }

    #[test]
    fn strip_client_request_ids_leaves_other_fields() {
        let mut params: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [],
            "rid": "client-rid",
            "request_id": "client-request-id",
            "top_k": 5,
        }))
        .unwrap();
        params.original_request = Some(serde_json::json!({
            "rid": "client-rid",
            "request_id": "client-request-id",
            "top_k": 5,
        }));

        params.strip_client_request_ids();

        let wire: serde_json::Value = serde_json::to_value(&params).unwrap();
        assert!(wire.get("rid").is_none());
        assert!(wire.get("request_id").is_none());
        assert_eq!(wire["top_k"], 5);
        let original = params.original_request.unwrap();
        assert!(original.get("rid").is_none());
        assert!(original.get("request_id").is_none());
        assert_eq!(original["top_k"], 5);
    }

    #[test]
    fn chat_response_preserves_plaintext_and_encrypted_logprob_bytes() {
        for bytes in [
            serde_json::json!([65, 0, 255]),
            serde_json::json!("04aabbcc"),
        ] {
            let logprobs = serde_json::json!({"content": [{
                "token": "token-or-ciphertext", "logprob": -1.0, "bytes": bytes,
                "top_logprobs": [{"token": "alternative", "logprob": -2.0, "bytes": bytes}]
            }]});
            let response: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
                "id": "chat-test", "object": "chat.completion", "created": 1, "model": "test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "encrypted"},
                    "logprobs": logprobs, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            }))
            .unwrap();
            let serialized = serde_json::to_value(response).unwrap();
            assert_eq!(serialized["choices"][0]["logprobs"], logprobs);
        }
    }

    #[test]
    fn placement_context_is_not_serialized() {
        let mut params: ChatCompletionParams =
            serde_json::from_value(serde_json::json!({"model": "m", "messages": []})).unwrap();
        params.placement = PlacementContext {
            prompt_tokens: Some(1),
            prefill_heavy: true,
            affinity: Some(placement::affinity::AffinityKey::from_bytes([7; 16])),
            affinity_source: placement::decision::AffinitySource::Header,
            legacy_session_affinity: Some(placement::affinity::AffinityKey::from_bytes([8; 16])),
        };
        let body = serde_json::to_value(&params).unwrap();
        assert!(body.get("placement").is_none());
        for key in [
            "prompt_tokens",
            "prefill_heavy",
            "affinity",
            "legacy_session_affinity",
        ] {
            assert!(body.get(key).is_none(), "{key} leaked");
        }
        // The redacting Debug never prints the key.
        let debug = format!("{:?}", params.placement);
        assert!(debug.contains("affinity: true"), "{debug}");
        assert!(!debug.contains("[7"), "{debug}");
    }

    #[test]
    fn client_json_cannot_set_placement_context() {
        let params: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [],
            "placement": {"prefill_heavy": true, "prompt_tokens": 5},
        }))
        .unwrap();
        assert!(!params.placement.prefill_heavy);
        assert_eq!(params.placement.prompt_tokens, None);
        assert!(params.placement.affinity.is_none());
    }

    #[test]
    fn model_info_advertised_context_length_uses_backend_metadata() {
        let model = ModelInfo {
            id: "test/model".to_string(),
            object: "model".to_string(),
            created: 0,
            owned_by: "vllm".to_string(),
            context_length: Some(16_384),
            max_model_len: Some(32_768),
            max_output_length: None,
            top_provider: Some(TopProviderInfo {
                context_length: Some(65_536),
                max_completion_tokens: None,
            }),
        };

        assert_eq!(model.advertised_context_length(), Some(65_536));
    }

    #[test]
    fn model_info_advertised_max_output_length_uses_provider_metadata() {
        let cases = [
            (
                "top-level only",
                serde_json::json!({
                    "id": "test/top-level",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "max_output_length": 4_096
                }),
                Some(4_096),
            ),
            (
                "nested only",
                serde_json::json!({
                    "id": "test/nested",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "top_provider": {
                        "max_completion_tokens": 8_192
                    }
                }),
                Some(8_192),
            ),
            (
                "both use maximum",
                serde_json::json!({
                    "id": "test/both",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "max_output_length": 4_096,
                    "top_provider": {
                        "max_completion_tokens": 16_384
                    }
                }),
                Some(16_384),
            ),
            (
                "root max_completion_tokens ignored",
                serde_json::json!({
                    "id": "test/root-only",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "max_completion_tokens": 32_768
                }),
                None,
            ),
            (
                "zero ignored",
                serde_json::json!({
                    "id": "test/zero",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "max_output_length": 0,
                    "top_provider": {
                        "max_completion_tokens": 0
                    }
                }),
                None,
            ),
            (
                "negative ignored",
                serde_json::json!({
                    "id": "test/negative",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "max_output_length": -1,
                    "top_provider": {
                        "max_completion_tokens": -2
                    }
                }),
                None,
            ),
            (
                "missing",
                serde_json::json!({
                    "id": "test/missing",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm"
                }),
                None,
            ),
        ];

        for (case, value, expected) in cases {
            let model: ModelInfo =
                serde_json::from_value(value).expect("provider model metadata should parse");

            assert_eq!(model.advertised_max_output_length(), expected, "{case}");
        }
    }

    #[test]
    fn model_info_advertised_max_output_length_rejects_malformed_values() {
        let malformed_values = [
            serde_json::json!({
                "id": "test/string",
                "object": "model",
                "created": 0,
                "owned_by": "vllm",
                "max_output_length": "4096"
            }),
            serde_json::json!({
                "id": "test/out-of-range",
                "object": "model",
                "created": 0,
                "owned_by": "vllm",
                "top_provider": {
                    "max_completion_tokens": 2_147_483_648_i64
                }
            }),
        ];

        for value in malformed_values {
            assert!(serde_json::from_value::<ModelInfo>(value).is_err());
        }
    }

    /// #666 NO-LEAK: `strip_cache_control` removes the breakpoint from each
    /// content part so the JSON serialized toward a non-Anthropic upstream
    /// (vLLM / openai_compatible / Chutes) carries no `cache_control` — restoring
    /// the exact bytes those upstreams received before #666.
    #[test]
    fn test_strip_cache_control_removes_breakpoints_from_parts() {
        let mut messages = vec![ChatMessage {
            reasoning_content: None,
            role: MessageRole::User,
            content: Some(serde_json::json!([
                {
                    "type": "text",
                    "text": "Cached context",
                    "cache_control": {"type": "ephemeral"}
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/a.png"},
                    "cache_control": {"type": "ephemeral"}
                },
                {"type": "text", "text": "Volatile"}
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        strip_cache_control(&mut messages);

        let json = serde_json::to_string(&messages).unwrap();
        assert!(
            !json.contains("cache_control"),
            "no cache_control may reach a non-Anthropic upstream: {json}"
        );
        // Content survives intact — only the breakpoint is removed.
        assert!(json.contains("Cached context"));
        assert!(json.contains("Volatile"));
        assert!(json.contains("https://example.com/a.png"));
    }

    /// Prior-turn reasoning must reach OpenAI-compatible open-model engines
    /// verbatim (thinking models continue across tool calls only then), and
    /// must be absent for upstreams with strict message schemas.
    #[test]
    fn test_reasoning_content_serializes_and_strips() {
        let mut messages = vec![ChatMessage {
            role: MessageRole::Assistant,
            content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: Some("The secret word is xylophone".to_string()),
        }];
        let json = serde_json::to_string(&messages).unwrap();
        assert!(
            json.contains("\"reasoning_content\":\"The secret word is xylophone\""),
            "{json}"
        );

        strip_reasoning_content(&mut messages);
        let json = serde_json::to_string(&messages).unwrap();
        assert!(!json.contains("reasoning_content"), "{json}");

        // Absent → omitted on the wire (byte-identical to before the field existed).
        let plain: ChatMessage = serde_json::from_str(r#"{"role":"user","content":"hi"}"#).unwrap();
        assert!(plain.reasoning_content.is_none());
        assert_eq!(
            serde_json::to_string(&plain).unwrap(),
            r#"{"role":"user","content":"hi"}"#
        );
    }

    /// String content never carries a breakpoint and must be left untouched, so
    /// the common (uncached / string-content) request stays byte-identical.
    #[test]
    fn test_strip_cache_control_leaves_string_content_untouched() {
        let original = ChatMessage {
            reasoning_content: None,
            role: MessageRole::User,
            content: Some(serde_json::Value::String("Hello".to_string())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        };
        let mut messages = vec![original.clone()];
        let before = serde_json::to_string(&messages).unwrap();
        strip_cache_control(&mut messages);
        let after = serde_json::to_string(&messages).unwrap();
        assert_eq!(before, after, "string content must be byte-identical");
    }

    #[test]
    fn test_chat_completion_response_deserialization() {
        let json_response = r#"{
            "id":"chatcmpl-047346ea58694a589185856879eef398",
            "object":"chat.completion",
            "created":1760402549,
            "model":"Qwen/Qwen3-30B-A3B-Instruct-2507",
            "choices":[{
                "index":0,
                "message":{
                    "role":"assistant",
                    "content":"Hello world",
                    "refusal":null,
                    "annotations":null,
                    "audio":null,
                    "function_call":null,
                    "tool_calls":[],
                    "reasoning_content":null
                },
                "logprobs":null,
                "finish_reason":"stop",
                "stop_reason":null,
                "token_ids":null
            }],
            "service_tier":null,
            "system_fingerprint":null,
            "usage":{
                "prompt_tokens":14,
                "total_tokens":17,
                "completion_tokens":3,
                "prompt_tokens_details":null
            },
            "prompt_logprobs":null,
            "prompt_token_ids":null,
            "kv_transfer_params":null
        }"#;

        let response: ChatCompletionResponse = serde_json::from_str(json_response).unwrap();

        assert_eq!(response.id, "chatcmpl-047346ea58694a589185856879eef398");
        assert_eq!(response.object, "chat.completion");
        assert_eq!(response.created, 1760402549);
        assert_eq!(response.model, "Qwen/Qwen3-30B-A3B-Instruct-2507");
        assert_eq!(response.choices.len(), 1);

        let choice = &response.choices[0];
        assert_eq!(choice.index, 0);
        assert_eq!(choice.finish_reason, Some("stop".to_string()));
        assert_eq!(choice.message.content, Some("Hello world".to_string()));

        assert_eq!(response.usage.prompt_tokens, 14);
        assert_eq!(response.usage.completion_tokens, 3);
        assert_eq!(response.usage.total_tokens, 17);
    }

    #[test]
    fn test_chat_completion_response_deserialization_glm() {
        let json_resp = r#"{
  "id": "chatcmpl-eb7ab012b12841e4974381bfc9d3956f",
  "object": "chat.completion",
  "created": 1761923999,
  "model": "zai-org/GLM-4.6-FP8",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "\nThank you for asking! As a large language model, I don't have feelings or a personal state, but I am operating perfectly and am ready to help.\n\nI hope you're doing well! What can I do for you today?",
        "refusal": null,
        "annotations": null,
        "audio": null,
        "function_call": null,
        "tool_calls": [],
        "reasoning_content": "1.  **Analyze the User's Input:**\n    *   The user's query is \"How are you?\".\n    *   This is a very common, simple, and direct greeting/inquiry.\n    *   It's a social pleasantry, not typically a request for deep, factual information.\n    *   It's a conversation starter.\n\n2.  **Identify the Core Question:** The user is asking about my state of being.\n\n3.  **Recognize my nature:** I am an AI. I am a large language model.\n    *   I don't *feel* emotions (happy, sad, tired, etc.). I don't have a physical body. I don't have personal experiences or a \"day\" in the human sense.\n    *   A simple \"I'm fine, thanks!\" is technically inaccurate and can be misleading. It anthropomorphizes me in a way that isn't helpful.\n    *   A purely technical, robotic answer like \"My systems are operating at 100% efficiency\" is cold, unhelpful, and doesn't acknowledge the user's intent to be polite and conversational. It shuts down the interaction.\n\n4.  **Synthesize a Good Answer Strategy:** The best answer should accomplish several things:\n    *   **Acknowledge the user's kindness:** Start by thanking them for asking. This is polite and mirrors the social function of the question.\n    *   **Address the question accurately (but briefly):** State my nature as an AI and explain that I don't have feelings or a personal state. This manages expectations and is truthful.\n    *   **Pivot back to the user:** The original question is part of a social contract. The expected next step is for the asker to receive a similar question back. It's a turn-taking mechanism. Asking \"How are you?\" back is polite and keeps the conversation flowing.\n    *   **Offer to help:** My primary function is to assist. After the social niceties are done, I should always steer the conversation back to my purpose. This is the most helpful way to be \"good\" at being an AI assistant. Phrases like \"I'm here to help,\" \"What can I do for you today?\" or \"How can I assist you?\" are perfect for this.\n\n5.  **Drafting - Attempt 1 (Too Robotic):**\n    *   \"As an AI, I do not have feelings. My operational parameters are optimal. How may I assist you?\"\n    *   *Critique:* Too technical, a bit cold. \"Operational parameters\" is jargon.\n\n6.  **Drafting - Attempt 2 (Too Anthropomorphic):**\n    *   \"I'm doing great, thanks for asking! I'm excited to help you. What are you up to?\"\n    *   *Critique:* Misleading. I'm not \"great\" or \"excited.\" It creates a false persona. This can be jarring if the user then asks me something that reveals my non-human nature.\n\n7.  **Drafting - Attempt 3 (The Goldilocks Zone - Just Right):**\n    *   Start with politeness: \"Thank you for asking!\"\n    *   State my nature clearly and simply: \"I'm an AI, so I don't have feelings or a personal state like humans do.\" (This is a very common and effective phrase).\n    *   Reframe the \"state\" in terms of my function: \"...but I'm operating at full capacity and ready to help!\" or \"I'm functioning perfectly and ready to assist you.\" This uses AI-appropriate language (\"operating,\" \"functioning\") while still conveying a positive, ready-to-work state.\n    *   Turn the question back to the user and offer help: \"How are you doing today? And what can I do for you?\"\n\n8.  **Refining and Finalizing the Response from Attempt 3:**\n    *   Let's blend the elements smoothly.\n    *   \"Thank you for asking!\" -> Good start.\n    *   \"As a large language model, I don't have feelings, but I am functioning perfectly and ready to help!\" -> This is excellent. It combines the politeness, the accurate self-description, and the positive functional state.\n    *   \"I hope you're doing well!\" -> A nice touch. Instead of just asking \"How are you?\", stating a hope for the user's well-being is also very polite and less demanding.\n    *   \"What can I do for you today?\" -> The crucial pivot to assistance.\n\n9.  **Construct the Final Output:**\n    *   Combine the best parts into a cohesive, friendly, and accurate response. I'll create a few variations to give myself options, but the core elements are the same.\n\n    *   *Variation A (Standard):* \"Thank you for asking! As an AI, I don't have feelings, but I'm operating perfectly and ready to help. I hope you're doing well! What can I do for you today?\"\n    *   *Variation B (Slightly more concise):* \"I'm doing well, thank you! As an AI, I'm always ready and functioning at my best. How can I assist you?\"\n    *   *Variation C (A bit more playful/eloquent):* \"I'm functioning perfectly, thanks for asking! While I don't experience 'feelings' in the human sense, I'm powered up and ready to tackle any question or task you have. I hope you're having a great day. What's on your mind?\"\n\n    *   Variation A is the most balanced and widely applicable. It's polite, honest, and helpful. I'll go with a version very similar to that. The final selected response in the example output is a slightly more streamlined version of this thought process. It hits all the key points: thank you, I'm an AI so I don't have feelings, I'm ready to help, and how can I help you. This is the most useful and safe template for this kind of question."
      },
      "logprobs": null,
      "finish_reason": "stop",
      "stop_reason": 151336,
      "token_ids": null
    }
  ],
  "service_tier": null,
  "system_fingerprint": null,
  "usage": {
    "prompt_tokens": 9,
    "total_tokens": 1313,
    "completion_tokens": 1304,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "kv_transfer_params": null
}"#;

        let resp: ChatCompletionResponse = serde_json::from_str(json_resp).unwrap();
        assert_eq!(resp.id, "chatcmpl-eb7ab012b12841e4974381bfc9d3956f");
        assert_eq!(resp.choices.len(), 1);
        let choice = &resp.choices[0];
        assert_eq!(choice.index, 0);
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        assert!(choice.message.content.is_some());
    }

    #[test]
    fn chat_delta_preserves_unknown_fields_round_trip() {
        // Regression for the inference-proxy agent-loop path
        // (nearai/inference-proxy#144): the proxy emits a synthetic
        // `delta.nearai_tool_result` chunk between iterations. Without
        // the flattened `extra` catch-all, serde silently drops it on
        // deserialize and clients never see the tool grounding.
        let json_chunk = r#"{
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "zai-org/GLM-5.1-FP8",
            "choices": [{
                "index": 0,
                "delta": {
                    "nearai_tool_result": {
                        "tool_call_id": "call_1",
                        "name": "web_context_search",
                        "status": "ok",
                        "output": "[1] result..."
                    }
                }
            }]
        }"#;

        let chunk: ChatCompletionChunk = serde_json::from_str(json_chunk).unwrap();
        let delta = chunk.choices[0]
            .delta
            .as_ref()
            .expect("delta should deserialize");

        // The synthetic field is preserved verbatim in the catch-all.
        let tool_result = delta
            .extra
            .get("nearai_tool_result")
            .expect("nearai_tool_result must survive deserialization");
        assert_eq!(tool_result["tool_call_id"], "call_1");
        assert_eq!(tool_result["name"], "web_context_search");
        assert_eq!(tool_result["status"], "ok");

        // And round-trips on re-serialization so clients see the
        // same shape we got from upstream.
        let reserialized = serde_json::to_string(&chunk).unwrap();
        assert!(reserialized.contains("\"nearai_tool_result\""));
        assert!(reserialized.contains("\"web_context_search\""));
        assert!(reserialized.contains("\"call_1\""));
    }

    #[test]
    fn non_streaming_choice_preserves_hidden_states_round_trip() {
        // sglang attaches per-layer activations to each choice as
        // `choices[].hidden_states` (a sibling of `message`) when a
        // request sets `return_hidden_states`. Without the choice-level
        // `extra` catch-all, serde drops it on deserialize, so it never
        // reaches the client on re-serialized response paths (e.g.
        // auto-redact). See sglang
        // entrypoints/openai/protocol.py::ChatCompletionResponseChoice.
        let json_response = r#"{
            "id": "chatcmpl-hidden",
            "object": "chat.completion",
            "created": 1,
            "model": "sglang-model",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop",
                "hidden_states": [[0.1, 0.2], [0.3, 0.4]]
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
        }"#;

        let response: ChatCompletionResponse = serde_json::from_str(json_response).unwrap();
        let hidden_states = response.choices[0]
            .extra
            .get("hidden_states")
            .expect("per-choice hidden_states must survive deserialization");
        assert_eq!(hidden_states[1][0], 0.3);

        let reserialized = serde_json::to_string(&response).unwrap();
        assert!(reserialized.contains("\"hidden_states\""));
    }

    #[test]
    fn streaming_delta_preserves_hidden_states_round_trip() {
        // sglang attaches streaming hidden states inside the delta as
        // `choices[].delta.hidden_states` (see protocol.py::DeltaMessage).
        // This is already covered by the `ChatDelta` catch-all; this test
        // locks that behavior for the hidden-states use case specifically.
        let json_chunk = r#"{
            "id": "chatcmpl-hidden",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "sglang-model",
            "choices": [{
                "index": 0,
                "delta": { "hidden_states": [[0.1, 0.2]] }
            }]
        }"#;

        let chunk: ChatCompletionChunk = serde_json::from_str(json_chunk).unwrap();
        let delta = chunk.choices[0]
            .delta
            .as_ref()
            .expect("delta should deserialize");
        let hidden_states = delta
            .extra
            .get("hidden_states")
            .expect("delta hidden_states must survive deserialization");
        assert_eq!(hidden_states[0][1], 0.2);

        let reserialized = serde_json::to_string(&chunk).unwrap();
        assert!(reserialized.contains("\"hidden_states\""));
    }

    #[test]
    fn response_preserves_top_level_unknown_fields_round_trip() {
        // Top-level provider fields we don't model (e.g. sglang's
        // `sglext`/`metadata`) must survive re-serialized response paths
        // via the top-level `extra` catch-all.
        let json_response = r#"{
            "id": "chatcmpl-meta",
            "object": "chat.completion",
            "created": 1,
            "model": "sglang-model",
            "choices": [],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 },
            "sglext": { "spec_verify_ct": 3 }
        }"#;

        let response: ChatCompletionResponse = serde_json::from_str(json_response).unwrap();
        assert_eq!(
            response
                .extra
                .get("sglext")
                .expect("top-level sglext must survive")["spec_verify_ct"],
            3
        );

        let reserialized = serde_json::to_string(&response).unwrap();
        assert!(reserialized.contains("\"sglext\""));
    }

    #[test]
    fn token_usage_keeps_openai_and_anthropic_cache_writes_separate() {
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1_000,
            "completion_tokens": 10,
            "total_tokens": 1_010,
            "prompt_tokens_details": {
                "cached_tokens": 200,
                "cache_write_tokens": 300,
                "cache_creation_tokens": 400
            }
        }))
        .unwrap();

        assert_eq!(usage.cached_tokens(), 200);
        assert_eq!(usage.cache_write_tokens(), 300);
        assert_eq!(usage.cache_creation_tokens(), 400);
    }

    #[test]
    fn token_usage_clamps_cache_classes_to_non_overlapping_prompt_tokens() {
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 100,
            "completion_tokens": 0,
            "total_tokens": 100,
            "prompt_tokens_details": {
                "cached_tokens": 80,
                "cache_write_tokens": 90,
                "cache_creation_tokens": 90
            }
        }))
        .unwrap();

        assert_eq!(usage.cached_tokens(), 80);
        assert_eq!(usage.cache_write_tokens(), 20);
        assert_eq!(usage.cache_creation_tokens(), 20);
    }

    #[test]
    fn token_usage_reads_sglang_top_level_reasoning_count() {
        // SGLang's shape: the count sits at the top level of `usage`.
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 20,
            "total_tokens": 120,
            "completion_tokens": 100,
            "prompt_tokens_details": null,
            "reasoning_tokens": 14
        }))
        .unwrap();

        assert_eq!(usage.reasoning_tokens, Some(14));
        assert_eq!(usage.completion_tokens_details, None);
        assert_eq!(usage.reasoning_tokens(), Some(14));
    }

    #[test]
    fn token_usage_reads_openai_completion_tokens_details() {
        // OpenAI / OpenRouter / vLLM shape; unknown detail keys are not kept.
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 20,
            "completion_tokens": 100,
            "total_tokens": 120,
            "completion_tokens_details": {
                "reasoning_tokens": 64,
                "audio_tokens": 0,
                "accepted_prediction_tokens": 1,
                "rejected_prediction_tokens": 2,
                "image_tokens": 5
            }
        }))
        .unwrap();

        assert_eq!(
            usage.completion_tokens_details,
            Some(CompletionTokensDetails {
                reasoning_tokens: Some(64),
                audio_tokens: Some(0),
                accepted_prediction_tokens: Some(1),
                rejected_prediction_tokens: Some(2),
            })
        );
        assert_eq!(usage.reasoning_tokens, None);
        assert_eq!(usage.reasoning_tokens(), Some(64));
        assert_eq!(
            serde_json::to_value(&usage).unwrap()["completion_tokens_details"],
            serde_json::json!({
                "reasoning_tokens": 64,
                "audio_tokens": 0,
                "accepted_prediction_tokens": 1,
                "rejected_prediction_tokens": 2
            })
        );
    }

    #[test]
    fn token_usage_prefers_standard_reasoning_count_over_legacy() {
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 50,
            "total_tokens": 51,
            "completion_tokens_details": { "reasoning_tokens": 7 },
            "reasoning_tokens": 5
        }))
        .unwrap();

        assert_eq!(usage.reasoning_tokens(), Some(7));
    }

    #[test]
    fn token_usage_without_reasoning_count_reports_none_and_serializes_unchanged() {
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7
        }))
        .unwrap();

        assert_eq!(usage.reasoning_tokens(), None);
        usage.ensure_standard_reasoning_details();
        assert_eq!(
            serde_json::to_value(&usage).unwrap(),
            serde_json::json!({ "prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7 })
        );
        assert_eq!(
            serde_json::to_value(TokenUsage::new(1, 2)).unwrap(),
            serde_json::json!({ "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3 })
        );
    }

    #[test]
    fn token_usage_tolerates_malformed_reasoning_details() {
        // A malformed provider detail must not fail parsing: the SSE parser
        // turns a chunk parse error into a stream error.
        for (details, legacy) in [
            (serde_json::json!("oops"), serde_json::json!("14")),
            (serde_json::json!([1, 2]), serde_json::json!(1.5)),
            (serde_json::json!(null), serde_json::json!({ "n": 1 })),
            (serde_json::json!(42), serde_json::json!(99_999_999_999_i64)),
        ] {
            let chunk: ChatCompletionChunk = serde_json::from_value(serde_json::json!({
                "id": "chatcmpl-x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                    "completion_tokens_details": details,
                    "reasoning_tokens": legacy
                }
            }))
            .expect("malformed usage details must not fail chunk parsing");
            let usage = chunk.usage.expect("usage should parse");
            assert_eq!(usage.completion_tokens, 2);
            assert_eq!(usage.completion_tokens_details, None);
            assert_eq!(usage.reasoning_tokens, None);
            assert_eq!(usage.reasoning_tokens(), None);
        }

        // One malformed detail field does not discard its valid siblings.
        let usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 20,
            "total_tokens": 21,
            "completion_tokens_details": { "reasoning_tokens": 9, "audio_tokens": "x" }
        }))
        .unwrap();
        assert_eq!(
            usage.completion_tokens_details,
            Some(CompletionTokensDetails {
                reasoning_tokens: Some(9),
                ..Default::default()
            })
        );
    }

    #[test]
    fn token_usage_reasoning_count_is_clamped_to_completion_tokens() {
        let usage = |details: serde_json::Value, legacy: serde_json::Value| -> TokenUsage {
            serde_json::from_value(serde_json::json!({
                "prompt_tokens": 1,
                "completion_tokens": 100,
                "total_tokens": 101,
                "completion_tokens_details": details,
                "reasoning_tokens": legacy
            }))
            .unwrap()
        };

        let null = serde_json::Value::Null;
        assert_eq!(
            usage(null.clone(), serde_json::json!(150)).reasoning_tokens(),
            Some(100)
        );
        assert_eq!(
            usage(null.clone(), serde_json::json!(-3)).reasoning_tokens(),
            Some(0)
        );
        assert_eq!(
            usage(serde_json::json!({ "reasoning_tokens": 101 }), null).reasoning_tokens(),
            Some(100)
        );
    }

    #[test]
    fn ensure_standard_reasoning_details_mirrors_legacy_count_without_inventing() {
        // SGLang shape: the count is copied into the standard location and the
        // legacy field stays for existing readers.
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 20,
            "completion_tokens": 100,
            "total_tokens": 120,
            "reasoning_tokens": 14
        }))
        .unwrap();
        usage.ensure_standard_reasoning_details();
        usage.ensure_standard_reasoning_details();
        assert_eq!(
            serde_json::to_value(&usage).unwrap(),
            serde_json::json!({
                "prompt_tokens": 20,
                "completion_tokens": 100,
                "total_tokens": 120,
                "completion_tokens_details": { "reasoning_tokens": 14 },
                "reasoning_tokens": 14
            })
        );

        // An existing standard value wins; other detail fields are kept.
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 50,
            "total_tokens": 51,
            "completion_tokens_details": { "reasoning_tokens": 7, "audio_tokens": 2 },
            "reasoning_tokens": 5
        }))
        .unwrap();
        usage.ensure_standard_reasoning_details();
        assert_eq!(
            usage.completion_tokens_details,
            Some(CompletionTokensDetails {
                reasoning_tokens: Some(7),
                audio_tokens: Some(2),
                ..Default::default()
            })
        );
        assert_eq!(usage.reasoning_tokens, Some(5));

        // Details without a reasoning count get it from the legacy field.
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 50,
            "total_tokens": 51,
            "completion_tokens_details": { "audio_tokens": 2 },
            "reasoning_tokens": 5
        }))
        .unwrap();
        usage.ensure_standard_reasoning_details();
        assert_eq!(
            usage.completion_tokens_details,
            Some(CompletionTokensDetails {
                reasoning_tokens: Some(5),
                audio_tokens: Some(2),
                ..Default::default()
            })
        );
    }

    #[test]
    fn ensure_standard_reasoning_details_copies_the_raw_value() {
        // The wire carries the provider's number in both fields, even when it
        // is inconsistent; only the internal accessor clamps.
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 100,
            "total_tokens": 101,
            "reasoning_tokens": 150
        }))
        .unwrap();
        usage.ensure_standard_reasoning_details();
        let wire = serde_json::to_value(&usage).unwrap();
        assert_eq!(wire["completion_tokens_details"]["reasoning_tokens"], 150);
        assert_eq!(wire["reasoning_tokens"], 150);
        assert_eq!(usage.reasoning_tokens(), Some(100));

        // A negative count is not copied into the standard field.
        let mut usage: TokenUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1,
            "completion_tokens": 100,
            "total_tokens": 101,
            "reasoning_tokens": -3
        }))
        .unwrap();
        usage.ensure_standard_reasoning_details();
        assert_eq!(usage.completion_tokens_details, None);
        assert_eq!(usage.reasoning_tokens, Some(-3));
    }

    #[test]
    fn chat_responses_preserve_actual_service_tier() {
        let response: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-tier",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-5.6-sol",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "service_tier": "default"
        }))
        .unwrap();
        assert_eq!(response.service_tier.as_deref(), Some("default"));

        let chunk: ChatCompletionChunk = serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-tier",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-5.6-sol",
            "choices": [],
            "usage": null,
            "service_tier": "priority"
        }))
        .unwrap();
        assert_eq!(chunk.service_tier.as_deref(), Some("priority"));
    }

    #[test]
    fn fast_service_tier_alias_serializes_canonically_as_priority() {
        let tier: ChatServiceTier = serde_json::from_str("\"fast\"").unwrap();
        assert_eq!(tier, ChatServiceTier::Priority);
        assert_eq!(serde_json::to_string(&tier).unwrap(), "\"priority\"");
    }
}

// Score models for text similarity endpoint

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreParams {
    pub model: String,
    pub text_1: String,
    pub text_2: String,
    pub extra: std::collections::HashMap<String, serde_json::Value>,
    /// Verbatim client request body bytes forwarded untouched for E2EE v4 envelopes.
    #[serde(skip)]
    pub raw_body: Option<bytes::Bytes>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub data: Vec<ScoreResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ScoreUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted_response: Option<String>,
    /// Raw provider response bytes preserved for verbatim E2EE v4 passthrough.
    #[serde(skip)]
    pub raw_bytes: Option<Vec<u8>>,
}

fn require_non_empty_v4_id(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    endpoint: &str,
) -> Result<String, String> {
    obj.remove("id")
        .and_then(|v| v.as_str().map(str::to_string))
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| format!("Missing or empty E2EE v4 {endpoint} response id"))
}

/// Parse an E2EE v4 non-streaming chat completion envelope into
/// `ChatCompletionResponse`, enforcing the strict outer allowlist, a non-empty
/// response `id`, and a non-empty hex `encrypted_response`.
pub fn parse_v4_chat_completion_response(
    raw_bytes: &[u8],
) -> Result<ChatCompletionResponse, String> {
    let mut obj = crate::validate_v4_json_envelope(raw_bytes)?;
    let encrypted_response = obj
        .remove("encrypted_response")
        .and_then(|v| v.as_str().map(str::to_string))
        .ok_or_else(|| "Missing encrypted_response".to_string())?;
    let id = require_non_empty_v4_id(&mut obj, "chat")?;
    let object = obj
        .remove("object")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "chat.completion".to_string());
    let created = obj.remove("created").and_then(|v| v.as_i64()).unwrap_or(0);
    let model = obj
        .remove("model")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let service_tier = obj
        .remove("service_tier")
        .and_then(|v| v.as_str().map(str::to_string));
    let usage = match obj.remove("usage") {
        Some(v) if !v.is_null() => serde_json::from_value::<TokenUsage>(v)
            .map_err(|e| format!("Invalid E2EE v4 usage metadata: {e}"))?,
        _ => TokenUsage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: None,
            completion_tokens_details: None,
            reasoning_tokens: None,
        },
    };
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "encrypted_response".to_string(),
        serde_json::Value::String(encrypted_response),
    );
    Ok(ChatCompletionResponse {
        id,
        object,
        created,
        model,
        choices: Vec::new(),
        service_tier,
        system_fingerprint: None,
        usage,
        prompt_logprobs: None,
        prompt_token_ids: None,
        kv_transfer_params: None,
        extra,
    })
}

/// Parse an E2EE v4 image generation envelope into `ImageGenerationResponse`.
pub fn parse_v4_image_generation_response(
    raw_bytes: &[u8],
) -> Result<ImageGenerationResponse, String> {
    parse_v4_image_generation_with_receipt(raw_bytes, false)
}

pub(crate) fn parse_v4_image_generation_with_receipt(
    raw_bytes: &[u8],
    allow_missing_id: bool,
) -> Result<ImageGenerationResponse, String> {
    let mut obj = crate::validate_v4_json_envelope(raw_bytes)?;
    let encrypted_response = obj
        .remove("encrypted_response")
        .and_then(|v| v.as_str().map(str::to_string))
        .ok_or_else(|| "Missing encrypted_response".to_string())?;
    let id = if allow_missing_id
        && obj
            .get("id")
            .is_none_or(|v| v.as_str().is_some_and(|id| id.trim().is_empty()))
    {
        String::new()
    } else {
        require_non_empty_v4_id(&mut obj, "image")?
    };
    let created = obj.remove("created").and_then(|v| v.as_i64()).unwrap_or(0);
    let usage = match obj.remove("usage") {
        Some(v) if !v.is_null() => Some(
            serde_json::from_value::<ImageGenerationUsage>(v)
                .map_err(|e| format!("Invalid E2EE v4 image usage metadata: {e}"))?,
        ),
        _ => None,
    };
    Ok(ImageGenerationResponse {
        id,
        created,
        data: Vec::new(),
        usage,
        encrypted_response: Some(encrypted_response),
    })
}

/// Parse an E2EE v4 rerank envelope into `RerankResponse`.
pub fn parse_v4_rerank_response(raw_bytes: &[u8]) -> Result<RerankResponse, String> {
    let mut obj = crate::validate_v4_json_envelope(raw_bytes)?;
    let encrypted_response = obj
        .remove("encrypted_response")
        .and_then(|v| v.as_str().map(str::to_string))
        .ok_or_else(|| "Missing encrypted_response".to_string())?;
    let id = obj
        .remove("id")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let model = obj
        .remove("model")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let usage = match obj.remove("usage") {
        Some(v) if !v.is_null() => Some(
            serde_json::from_value::<RerankUsage>(v)
                .map_err(|e| format!("Invalid E2EE v4 rerank usage metadata: {e}"))?,
        ),
        _ => None,
    };
    Ok(RerankResponse {
        id,
        model,
        results: Vec::new(),
        usage,
        encrypted_response: Some(encrypted_response),
        raw_bytes: Some(raw_bytes.to_vec()),
    })
}

/// Parse an E2EE v4 score envelope into `ScoreResponse`.
pub fn parse_v4_score_response(raw_bytes: &[u8]) -> Result<ScoreResponse, String> {
    parse_v4_score_with_receipt(raw_bytes, false)
}

pub(crate) fn parse_v4_score_with_receipt(
    raw_bytes: &[u8],
    allow_missing_id: bool,
) -> Result<ScoreResponse, String> {
    let mut obj = crate::validate_v4_json_envelope(raw_bytes)?;
    let encrypted_response = obj
        .remove("encrypted_response")
        .and_then(|v| v.as_str().map(str::to_string))
        .ok_or_else(|| "Missing encrypted_response".to_string())?;
    let id = if allow_missing_id
        && obj
            .get("id")
            .is_none_or(|v| v.as_str().is_some_and(|id| id.trim().is_empty()))
    {
        String::new()
    } else {
        require_non_empty_v4_id(&mut obj, "score")?
    };
    let object = obj
        .remove("object")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let created = obj.remove("created").and_then(|v| v.as_i64()).unwrap_or(0);
    let model = obj
        .remove("model")
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let usage = match obj.remove("usage") {
        Some(v) if !v.is_null() => Some(
            serde_json::from_value::<ScoreUsage>(v)
                .map_err(|e| format!("Invalid E2EE v4 score usage metadata: {e}"))?,
        ),
        _ => None,
    };
    Ok(ScoreResponse {
        id,
        object,
        created,
        model,
        data: Vec::new(),
        usage,
        encrypted_response: Some(encrypted_response),
        raw_bytes: Some(raw_bytes.to_vec()),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreResult {
    pub index: i32,
    pub score: f64,
    pub object: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum ScoreError {
    #[error("Generation error: {0}")]
    GenerationError(String),

    #[error("HTTP {status_code}: {message}")]
    HttpError { status_code: u16, message: String },

    #[error("E2EE replay rejected: {0}")]
    E2eeReplay(String),
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum EmbeddingError {
    #[error("Embedding request failed: {0}")]
    RequestFailed(String),

    #[error("HTTP {status_code}: {message}")]
    HttpError { status_code: u16, message: String },

    #[error("E2EE replay rejected: {0}")]
    E2eeReplay(String),
}

#[derive(Debug, thiserror::Error)]
pub enum PrivacyClassifyError {
    #[error("Privacy classify request failed: {0}")]
    RequestFailed(String),

    #[error("HTTP {status_code}: {message}")]
    HttpError { status_code: u16, message: String },

    /// The backend answered HTTP 503: it is at capacity and the request was
    /// not processed. `retry_after_secs` is its `Retry-After` header when
    /// that header held a delta-seconds value.
    #[error("Privacy classify backend overloaded")]
    Overloaded { retry_after_secs: Option<u64> },
}

impl PrivacyClassifyError {
    /// Error for a non-success upstream response. A 503 becomes
    /// [`Self::Overloaded`] and drops the body; any other status keeps it in
    /// [`Self::HttpError`] for callers that sanitize it.
    pub fn from_upstream_status(
        status_code: u16,
        retry_after: Option<&str>,
        message: String,
    ) -> Self {
        if status_code == 503 {
            Self::Overloaded {
                retry_after_secs: retry_after.and_then(parse_retry_after_secs),
            }
        } else {
            Self::HttpError {
                status_code,
                message,
            }
        }
    }
}

/// Parse a `Retry-After` header holding delta-seconds. The HTTP-date form
/// and anything else that is not a plain non-negative integer yield `None`.
fn parse_retry_after_secs(value: &str) -> Option<u64> {
    let value = value.trim();
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

#[cfg(test)]
mod v4_model_tests {
    use super::*;

    #[test]
    fn plaintext_response_structs_reject_missing_required_payload_fields() {
        let chat = br#"{"id":"c1","object":"chat.completion","created":1,"model":"m","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"encrypted_response":"aabb"}"#;
        assert!(
            serde_json::from_slice::<ChatCompletionResponse>(chat).is_err(),
            "plaintext ChatCompletionResponse must require choices"
        );

        let image = br#"{"id":"img1","created":1,"encrypted_response":"aabb"}"#;
        assert!(
            serde_json::from_slice::<ImageGenerationResponse>(image).is_err(),
            "plaintext ImageGenerationResponse must require data"
        );

        let rerank = br#"{"id":"rr1","model":"m","encrypted_response":"aabb"}"#;
        assert!(
            serde_json::from_slice::<RerankResponse>(rerank).is_err(),
            "plaintext RerankResponse must require results"
        );

        let score =
            br#"{"id":"sc1","object":"list","created":1,"model":"m","encrypted_response":"aabb"}"#;
        assert!(
            serde_json::from_slice::<ScoreResponse>(score).is_err(),
            "plaintext ScoreResponse must require data"
        );
    }

    #[test]
    fn v4_parsers_accept_valid_envelopes_and_reject_malformed_or_plaintext_leaks() {
        let with_id = br#"{"id":"resp-1","encrypted_response":"0a1b2c3d"}"#;
        let chat = parse_v4_chat_completion_response(with_id).expect("valid v4 chat");
        assert_eq!(chat.id, "resp-1");
        assert_eq!(
            chat.extra.get("encrypted_response"),
            Some(&serde_json::Value::String("0a1b2c3d".to_string()))
        );
        let img = parse_v4_image_generation_response(with_id).expect("valid v4 image");
        assert_eq!(img.id, "resp-1");
        assert_eq!(img.encrypted_response.as_deref(), Some("0a1b2c3d"));
        let rerank = parse_v4_rerank_response(with_id).expect("valid v4 rerank");
        assert_eq!(rerank.encrypted_response.as_deref(), Some("0a1b2c3d"));
        let score = parse_v4_score_response(with_id).expect("valid v4 score");
        assert_eq!(score.id, "resp-1");
        assert_eq!(score.encrypted_response.as_deref(), Some("0a1b2c3d"));

        // Chat, image, and score routes hash `response.id` into their billing
        // dedupe key, so missing or blank IDs must be rejected.
        for missing_id in [
            br#"{"encrypted_response":"0a1b2c3d"}"#.as_slice(),
            br#"{"id":"","encrypted_response":"0a1b2c3d"}"#.as_slice(),
            br#"{"id":"   ","encrypted_response":"0a1b2c3d"}"#.as_slice(),
        ] {
            assert!(parse_v4_chat_completion_response(missing_id).is_err());
            assert!(parse_v4_image_generation_response(missing_id).is_err());
            assert!(parse_v4_score_response(missing_id).is_err());
        }

        let bad_payloads: &[&[u8]] = &[
            br#"{"id":"r1","encrypted_response":""}"#,
            br#"{"id":"r1","encrypted_response":"abc"}"#,
            br#"{"id":"r1","encrypted_response":"zzzz"}"#,
            br#"{"id":"r1","encrypted_response":"aabb","choices":[]}"#,
            br#"{"id":"r1","encrypted_response":"aabb","results":[]}"#,
            br#"{"id":"r1","encrypted_response":"aabb","data":[]}"#,
            br#"{"id":"r1","encrypted_response":"aabb","unexpected":1}"#,
        ];
        for bad in bad_payloads {
            assert!(
                parse_v4_chat_completion_response(bad).is_err(),
                "chat v4 parser must reject {:?}",
                String::from_utf8_lossy(bad)
            );
            assert!(
                parse_v4_image_generation_response(bad).is_err(),
                "image v4 parser must reject {:?}",
                String::from_utf8_lossy(bad)
            );
            assert!(
                parse_v4_rerank_response(bad).is_err(),
                "rerank v4 parser must reject {:?}",
                String::from_utf8_lossy(bad)
            );
            assert!(
                parse_v4_score_response(bad).is_err(),
                "score v4 parser must reject {:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }
}
