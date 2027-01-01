//! Mock implementation of InferenceProvider for testing
//!
//! This module provides a mock provider that generates realistic responses
//! without requiring external dependencies like VLLM.

#![allow(clippy::too_many_lines, reason = "test double, built only for tests")]

use crate::{
    AttestationError, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, ChatChoice, ChatCompletionChunk, ChatCompletionParams,
    ChatCompletionResponse, ChatCompletionResponseChoice, ChatCompletionResponseWithBytes,
    ChatDelta, ChatResponseMessage, ChatServiceTier, ChatSignature, CompletionChunk,
    CompletionError, CompletionParams, EmbeddingError, FinishReason, FunctionCallDelta, ImageData,
    ImageEditError, ImageEditParams, ImageEditResponseWithBytes, ImageGenerationError,
    ImageGenerationParams, ImageGenerationResponse, ImageGenerationResponseWithBytes,
    ListModelsError, MessageRole, ModelInfo, ModelsResponse, PrivacyClassifyError, RerankError,
    RerankParams, RerankResponse, RerankResult, RerankUsage, SSEEvent, ScoreError, ScoreParams,
    ScoreResponse, ScoreResult, ScoreUsage, StreamChunk, StreamingResult, TokenUsage,
    ToolCallDelta, TranscriptionSegment, TranscriptionWord,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures_util::stream;
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, RwLock};

/// Lightweight PII detector used only by [`MockProvider::privacy_classify_raw`]
/// to simulate the privacy-filter model in tests. Matches obvious shapes:
/// email, US-style phone, SSN-like sequences. Not used in production.
///
/// The output mirrors the privacy-filter response shape (per-span object
/// with `category`, `start`, `end`, `score`, `text`).
fn detect_simple_pii_spans(text: &str) -> Vec<serde_json::Value> {
    use std::sync::LazyLock;
    static EMAIL_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
            .expect("the literal pattern is valid")
    });
    static SSN_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").expect("the literal pattern is valid")
    });
    static PHONE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\+?\d[\d\-\s]{7,}\d").expect("the literal pattern is valid")
    });

    let mut out: Vec<serde_json::Value> = Vec::new();
    for m in EMAIL_RE.find_iter(text) {
        out.push(serde_json::json!({
            "category": "private_email",
            "start": m.start(),
            "end": m.end(),
            "score": 0.99,
            "text": m.as_str(),
        }));
    }
    for m in SSN_RE.find_iter(text) {
        out.push(serde_json::json!({
            "category": "account_number",
            "start": m.start(),
            "end": m.end(),
            "score": 0.99,
            "text": m.as_str(),
        }));
    }
    for m in PHONE_RE.find_iter(text) {
        // Skip if this match is already covered by SSN (which also matches
        // a 3-2-4 digit pattern); SSN is the more specific category.
        let overlaps_ssn = SSN_RE
            .find_iter(text)
            .any(|s| !(m.end() <= s.start() || m.start() >= s.end()));
        if !overlaps_ssn {
            out.push(serde_json::json!({
                "category": "private_phone",
                "start": m.start(),
                "end": m.end(),
                "score": 0.99,
                "text": m.as_str(),
            }));
        }
    }
    out
}

fn compute_sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

fn service_tier_name(tier: Option<ChatServiceTier>) -> Option<String> {
    tier.map(|tier| {
        match tier {
            ChatServiceTier::Auto => "auto",
            ChatServiceTier::Default => "default",
            ChatServiceTier::Flex => "flex",
            ChatServiceTier::Priority => "priority",
        }
        .to_string()
    })
}

/// Hash pair for signature generation
#[derive(Clone, Debug)]
struct SignatureHashes {
    request_hash: String,
    response_hash: String,
}

/// Request matcher for conditional responses
#[derive(Clone)]
pub enum RequestMatcher {
    /// Match any request
    Any,
    /// Match a tool-loop round by the number of tool results in its transcript.
    ToolResultCount(usize),
    /// Match requests with exact prompt text (checks all text content in messages)
    /// Timestamps are automatically normalized to [TIME] for matching across test runs
    ExactPrompt(String),
    /// Match requests with exact prompt text and specific tool names
    /// Checks that all specified tool names are present in the request tools
    PromptWithTools {
        prompt: String,
        tool_names: Vec<String>,
    },
}

impl RequestMatcher {
    /// Check if this matcher matches the given parameters
    pub fn matches(&self, params: &ChatCompletionParams) -> bool {
        match self {
            Self::Any => true,
            Self::ToolResultCount(expected) => {
                params
                    .messages
                    .iter()
                    .filter(|message| message.role == MessageRole::Tool)
                    .count()
                    == *expected
            }
            Self::ExactPrompt(prompt) => {
                // Extract all text from messages and check if it equals the prompt
                let all_text = Self::extract_text_from_messages(&params.messages);
                // Normalize timestamps in both to allow matching regardless of when request was made
                let normalized_text = Self::normalize_timestamps(&all_text);
                let normalized_prompt = Self::normalize_timestamps(prompt);
                normalized_text == normalized_prompt
            }
            Self::PromptWithTools { prompt, tool_names } => {
                // Check prompt matches
                let all_text = Self::extract_text_from_messages(&params.messages);
                let normalized_text = Self::normalize_timestamps(&all_text);
                let normalized_prompt = Self::normalize_timestamps(prompt);
                if normalized_text != normalized_prompt {
                    return false;
                }

                // Check all expected tools are present
                let request_tool_names: Vec<&str> = params
                    .tools
                    .as_ref()
                    .map(|tools| tools.iter().map(|t| t.function.name.as_str()).collect())
                    .unwrap_or_default();

                tool_names
                    .iter()
                    .all(|name| request_tool_names.contains(&name.as_str()))
            }
        }
    }

    /// Extract all text content from messages (handles serde_json::Value content)
    fn extract_text_from_messages(messages: &[crate::ChatMessage]) -> String {
        messages
            .iter()
            .filter_map(|msg| msg.content.as_ref())
            .filter_map(|c| match c {
                serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
                serde_json::Value::Array(parts) => {
                    // Extract text from content parts array
                    let text: String = parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join(" ");
                    if text.is_empty() {
                        None
                    } else {
                        Some(text)
                    }
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Normalize timestamps in text by replacing ISO 8601 datetime patterns with [TIME]
    /// This allows exact matching of prompts regardless of when they were sent
    pub fn normalize_timestamps(text: &str) -> String {
        use regex::Regex;
        // Match ISO 8601 format: 2025-12-02T21:59:30.374311+00:00
        // Also match the human-readable part: (Tuesday, December 02, 2025 at 21:59:30 UTC)
        let iso_regex = Regex::new(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+\+\d{2}:\d{2}")
            .expect("the literal pattern is valid");
        let human_regex =
            Regex::new(r"\([A-Za-z]+, [A-Za-z]+ \d{2}, \d{4} at \d{2}:\d{2}:\d{2} UTC\)")
                .expect("the literal pattern is valid");

        let text = iso_regex.replace_all(text, "[TIME]").to_string();
        let text = human_regex.replace_all(&text, "[TIME]").to_string();
        text
    }
}

/// A tool call to be included in the response
#[derive(Clone, Debug)]
pub struct ToolCall {
    /// Tool name (e.g., "server:tool_name" for MCP tools)
    pub name: String,
    /// JSON arguments for the tool
    pub arguments: String,
}

impl ToolCall {
    /// Create a new tool call
    pub fn new(name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            arguments: arguments.into(),
        }
    }
}

/// The comment a [`ResponseTemplate::with_leading_keepalive`] stream starts with.
const KEEPALIVE: &[u8] = b": keep-alive\n\n";

/// Template for generating responses
#[derive(Clone)]
pub struct ResponseTemplate {
    content: String,
    completion_gate: Option<Arc<tokio::sync::Semaphore>>,
    /// Fail the call, once any completion gate is released, with this error and no usage.
    error_after_gate: Option<CompletionError>,
    /// Hold a stream after this many events until the gate is released.
    stream_pause: Option<(usize, Arc<tokio::sync::Semaphore>)>,
    reasoning_content: Option<String>,
    /// Simulate an upstream stream error after N chunks.
    stream_error_after_chunks: Option<(usize, CompletionError)>,
    /// Start a stream with a keep-alive comment: an event with no parsed chunk.
    leading_keepalive: bool,
    usage_omitted: bool,
    /// Tool calls to include in the response
    tool_calls: Option<Vec<ToolCall>>,
    /// If set, usage will include prompt_tokens_details.cached_tokens (for cache-hit tests)
    cache_tokens: Option<i32>,
    /// If set, the response `model` field echoes this value instead of the
    /// request's model param — simulates external backends that answer with
    /// their upstream model name (`provider_config.model_name` overrides).
    model_override: Option<String>,
}

impl ResponseTemplate {
    /// Create a new response template with the given content
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            completion_gate: None,
            error_after_gate: None,
            stream_pause: None,
            reasoning_content: None,
            stream_error_after_chunks: None,
            leading_keepalive: false,
            usage_omitted: false,
            tool_calls: None,
            cache_tokens: None,
            model_override: None,
        }
    }

    /// Echo `model` in responses instead of the request's model param
    /// (simulates upstream model-name overrides on external providers).
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }

    /// Hold responses until a test releases permits, without delaying admission itself.
    pub fn with_completion_gate(mut self, gate: Arc<tokio::sync::Semaphore>) -> Self {
        self.completion_gate = Some(gate);
        self
    }

    /// Fail the call with `error`, after the completion gate (if any) is released: the
    /// provider took the request and then failed without reporting usage.
    pub fn with_error_after_gate(mut self, error: CompletionError) -> Self {
        self.error_after_gate = Some(error);
        self
    }

    /// Hold a stream before its event number `events` (counting from zero) until `gate` is
    /// released: a stream that is half sent, for a client that leaves in the middle of it.
    pub fn with_stream_pause_after(
        mut self,
        events: usize,
        gate: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.stream_pause = Some((events, gate));
        self
    }

    async fn wait_for_completion(&self) -> Result<(), CompletionError> {
        if let Some(gate) = &self.completion_gate {
            gate.acquire()
                .await
                .expect("test gate remains open")
                .forget();
        }
        match &self.error_after_gate {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// Set cache_read_tokens for usage (prompt_tokens_details.cached_tokens) in non-stream and stream final chunk.
    pub fn with_cache_tokens(mut self, cached_tokens: i32) -> Self {
        self.cache_tokens = Some(cached_tokens);
        self
    }

    fn token_usage(
        &self,
        input_tokens: i32,
        output_tokens: i32,
        reasoning_tokens: i32,
    ) -> TokenUsage {
        let mut usage = TokenUsage::new(input_tokens, output_tokens);
        let mut details = serde_json::Map::new();
        if let Some(tokens) = self.cache_tokens {
            details.insert("cached_tokens".to_string(), tokens.into());
        }
        if !details.is_empty() {
            usage.prompt_tokens_details = Some(details.into());
        }
        // A reasoning model served by SGLang reports its reasoning count as a
        // top-level `usage.reasoning_tokens`, not in `completion_tokens_details`.
        if self.reasoning_content.is_some() {
            usage.reasoning_tokens = Some(reasoning_tokens);
        }
        usage
    }

    /// Set reasoning content for this template
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }

    pub fn with_usage_omitted(mut self) -> Self {
        self.usage_omitted = true;
        self
    }

    /// Simulate an upstream stream error after N chunks
    pub fn with_stream_error_after(mut self, chunks: usize, error: CompletionError) -> Self {
        self.stream_error_after_chunks = Some((chunks, error));
        self
    }

    /// See `leading_keepalive`.
    pub fn with_leading_keepalive(mut self) -> Self {
        self.leading_keepalive = true;
        self
    }

    /// Add tool calls to this response
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Generate a ChatCompletionResponse from this template
    fn generate_response(
        &self,
        id: String,
        created: i64,
        model: String,
        input_tokens: i32,
        requested_service_tier: Option<String>,
    ) -> ChatCompletionResponse {
        let model = self.model_override.clone().unwrap_or(model);
        // Reasoning is part of the completion. Count it like the streamed
        // chunks do: one token per `' '`-separated segment (see
        // `generate_chunks`), so both modes report the same reasoning count.
        let reasoning_tokens = self
            .reasoning_content
            .as_deref()
            .map_or(0, |reasoning| reasoning.split(' ').count() as i32);
        let output_tokens = self.content.split_whitespace().count() as i32 + reasoning_tokens;

        // Convert tool calls if present
        let tool_calls = self.tool_calls.as_ref().map(|calls| {
            calls
                .iter()
                .enumerate()
                .map(|(i, tc)| crate::ToolCall {
                    id: Some(format!("call_{}", i)),
                    type_: Some("function".to_string()),
                    index: None,
                    function: crate::FunctionCall {
                        name: Some(tc.name.clone()),
                        arguments: Some(tc.arguments.clone()),
                    },
                    thought_signature: None,
                })
                .collect()
        });

        let finish_reason = if tool_calls.is_some() {
            "tool_calls"
        } else {
            "stop"
        };

        ChatCompletionResponse {
            id,
            object: "chat.completion".to_string(),
            created,
            model,
            choices: vec![ChatCompletionResponseChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: MessageRole::Assistant,
                    content: if self.content.is_empty() {
                        None
                    } else {
                        Some(self.content.clone())
                    },
                    refusal: None,
                    annotations: None,
                    audio: None,
                    function_call: None,
                    tool_calls,
                    reasoning_content: self.reasoning_content.clone(),
                    reasoning: self.reasoning_content.clone(),
                },
                logprobs: None,
                finish_reason: Some(finish_reason.to_string()),
                token_ids: None,
                extra: Default::default(),
            }],
            service_tier: requested_service_tier,
            system_fingerprint: None,
            usage: self.token_usage(input_tokens, output_tokens, reasoning_tokens),
            prompt_logprobs: None,
            prompt_token_ids: None,
            kv_transfer_params: None,
            extra: Default::default(),
        }
    }

    /// Generate streaming chunks from this template
    /// Streams word-by-word (split by spaces) for more realistic tokenization
    /// Includes cumulative usage in every chunk (simulates continuous_usage_stats: true)
    fn generate_chunks(
        &self,
        id: String,
        created: i64,
        model: String,
        input_tokens: i32,
        requested_service_tier: Option<String>,
    ) -> Vec<ChatCompletionChunk> {
        let model = self.model_override.clone().unwrap_or(model);
        let mut chunks = Vec::new();
        let mut output_token_count = 0;
        let mut reasoning_token_count = 0;

        // Stream reasoning content word by word if present
        if let Some(reasoning) = &self.reasoning_content {
            let words: Vec<&str> = reasoning.split(' ').collect();
            for (i, word) in words.iter().enumerate() {
                output_token_count += 1;
                reasoning_token_count += 1;
                let word_with_space = if i == 0 {
                    word.to_string()
                } else {
                    format!(" {}", word)
                };
                chunks.push(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    system_fingerprint: None,
                    choices: vec![ChatChoice {
                        index: 0,
                        delta: Some(ChatDelta {
                            role: None,
                            content: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                            reasoning_content: Some(word_with_space.clone()),
                            reasoning: Some(word_with_space),
                            extra: Default::default(),
                        }),
                        logprobs: None,
                        finish_reason: None,
                        stop_reason: None,
                        token_ids: None,
                    }],
                    usage: Some(self.token_usage(
                        input_tokens,
                        output_token_count,
                        reasoning_token_count,
                    )),
                    service_tier: requested_service_tier.clone(),
                    prompt_token_ids: None,
                    modality: None,
                    v4_frame_kind: None,
                    extra: Default::default(),
                });
            }
        }

        // Stream content if present (not empty)
        if !self.content.is_empty() {
            let words: Vec<&str> = self.content.split(' ').collect();
            for (i, word) in words.iter().enumerate() {
                output_token_count += 1;
                let word_with_space = if i == 0 {
                    word.to_string()
                } else {
                    format!(" {}", word)
                };
                let is_last_content = i == words.len() - 1;
                let finish_reason = if is_last_content && self.tool_calls.is_none() {
                    Some(FinishReason::Stop)
                } else {
                    None
                };
                chunks.push(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    system_fingerprint: None,
                    choices: vec![ChatChoice {
                        index: 0,
                        delta: Some(ChatDelta {
                            role: None,
                            content: Some(word_with_space),
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                            reasoning_content: None,
                            reasoning: None,
                            extra: Default::default(),
                        }),
                        logprobs: None,
                        finish_reason,
                        stop_reason: None,
                        token_ids: None,
                    }],
                    usage: Some(self.token_usage(
                        input_tokens,
                        output_token_count,
                        reasoning_token_count,
                    )),
                    service_tier: requested_service_tier.clone(),
                    prompt_token_ids: None,
                    modality: None,
                    v4_frame_kind: None,
                    extra: Default::default(),
                });
            }
        }

        // Stream tool calls if present
        if let Some(tool_calls) = &self.tool_calls {
            for (idx, tc) in tool_calls.iter().enumerate() {
                let tool_call_id = format!("call_{}", idx);
                let is_last_tool = idx == tool_calls.len() - 1;

                // First chunk: tool call start with name
                output_token_count += 1;
                chunks.push(ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    system_fingerprint: None,
                    choices: vec![ChatChoice {
                        index: 0,
                        delta: Some(ChatDelta {
                            role: None,
                            content: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: Some(vec![ToolCallDelta {
                                id: Some(tool_call_id),
                                type_: Some("function".to_string()),
                                index: Some(idx as i64),
                                function: Some(FunctionCallDelta {
                                    name: Some(tc.name.clone()),
                                    arguments: None,
                                }),
                                thought_signature: None,
                            }]),
                            reasoning_content: None,
                            reasoning: None,
                            extra: Default::default(),
                        }),
                        logprobs: None,
                        finish_reason: None,
                        stop_reason: None,
                        token_ids: None,
                    }],
                    usage: Some(self.token_usage(
                        input_tokens,
                        output_token_count,
                        reasoning_token_count,
                    )),
                    service_tier: requested_service_tier.clone(),
                    prompt_token_ids: None,
                    modality: None,
                    v4_frame_kind: None,
                    extra: Default::default(),
                });

                // Stream arguments split by spaces (like content)
                let arg_parts: Vec<&str> = tc.arguments.split(' ').collect();
                for (i, part) in arg_parts.iter().enumerate() {
                    output_token_count += 1;
                    let part_with_space = if i == 0 {
                        part.to_string()
                    } else {
                        format!(" {}", part)
                    };
                    let is_last_part = i == arg_parts.len() - 1;
                    let finish_reason = if is_last_part && is_last_tool {
                        Some(FinishReason::ToolCalls)
                    } else {
                        None
                    };
                    chunks.push(ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        system_fingerprint: None,
                        choices: vec![ChatChoice {
                            index: 0,
                            delta: Some(ChatDelta {
                                role: None,
                                content: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: Some(vec![ToolCallDelta {
                                    id: None,
                                    type_: None,
                                    index: Some(idx as i64),
                                    function: Some(FunctionCallDelta {
                                        name: None,
                                        arguments: Some(part_with_space),
                                    }),
                                    thought_signature: None,
                                }]),
                                reasoning_content: None,
                                reasoning: None,
                                extra: Default::default(),
                            }),
                            logprobs: None,
                            finish_reason,
                            stop_reason: None,
                            token_ids: None,
                        }],
                        usage: Some(self.token_usage(
                            input_tokens,
                            output_token_count,
                            reasoning_token_count,
                        )),
                        service_tier: requested_service_tier.clone(),
                        prompt_token_ids: None,
                        modality: None,
                        v4_frame_kind: None,
                        extra: Default::default(),
                    });
                }
            }
        }

        // Final chunk with final usage
        chunks.push(ChatCompletionChunk {
            id,
            object: "chat.completion.chunk".to_string(),
            created,
            model,
            system_fingerprint: None,
            choices: vec![],
            usage: Some(self.token_usage(input_tokens, output_token_count, reasoning_token_count)),
            service_tier: requested_service_tier,
            prompt_token_ids: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        });

        if self.usage_omitted {
            chunks.pop();
            for chunk in &mut chunks {
                chunk.usage = None;
            }
        }

        chunks
    }
}

/// Configuration for a single expectation
struct MockExpectation {
    matcher: RequestMatcher,
    response: ResponseTemplate,
}

/// Configuration for the mock provider
struct MockConfig {
    expectations: Vec<MockExpectation>,
    default_response: ResponseTemplate,
    /// When set, all chat completion calls return this error instead of generating a response
    error_override: Option<CompletionError>,
    /// When set, all chat completion streams are created successfully and then yield this error.
    stream_error_override: Option<CompletionError>,
    /// When set, all embeddings calls return this error instead of generating a response
    embedding_error_override: Option<EmbeddingError>,
    /// When set, all rerank calls return this error instead of generating a response
    rerank_error_override: Option<RerankError>,
    omit_audio_duration: bool,
    /// Errors the next image edit calls return, one per call; then they succeed.
    image_edit_errors: std::collections::VecDeque<ImageEditError>,
    /// When set, privacy classify calls return this instead of running the
    /// built-in shape-based detector.
    privacy_classify_override: Option<PrivacyClassifyOverride>,
    /// When set, embeddings and rerank responses report zero usage.
    report_zero_usage: bool,
    /// When set, every call that is not chat completion waits on this semaphore before it
    /// answers; a test that releases no permit holds the call for good.
    operation_gate: Option<Arc<tokio::sync::Semaphore>>,
}

/// Scripted privacy-classify outcome for [`MockProvider::set_privacy_classify_override`].
/// Lets tests drive unusual upstream usage shapes and upstream HTTP failures.
#[derive(Clone, Debug)]
pub enum PrivacyClassifyOverride {
    /// Return this JSON body verbatim as the upstream response.
    Body(serde_json::Value),
    /// Fail as if the upstream returned this HTTP status.
    HttpError { status_code: u16, message: String },
    /// Fail as if the upstream answered 503 with this `Retry-After` value.
    Overloaded { retry_after_secs: Option<u64> },
}

/// Builder for configuring a single expectation
pub struct MockExpectationBuilder {
    config: Arc<Mutex<MockConfig>>,
    matcher: RequestMatcher,
}

impl MockExpectationBuilder {
    /// Set the response for this expectation
    pub async fn respond_with(self, response: ResponseTemplate) {
        let mut config = self.config.lock().await;
        config.expectations.push(MockExpectation {
            matcher: self.matcher,
            response,
        });
    }
}

type AnthropicRawHandler = Arc<
    dyn Fn(crate::anthropic_raw::AnthropicRawRequest) -> crate::anthropic_raw::AnthropicRawResponse
        + Send
        + Sync,
>;
type EmbeddingsRawHandler = Arc<dyn Fn(bytes::Bytes) -> serde_json::Value + Send + Sync>;
type ResponsesHandler =
    Arc<dyn Fn(serde_json::Value) -> crate::responses_raw::ResponsesRawResponse + Send + Sync>;
type AttestationReportsHandler = Arc<
    dyn Fn(
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            bool,
        ) -> futures_util::future::BoxFuture<
            'static,
            Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError>,
        > + Send
        + Sync,
>;
type PrivacyClassifyHandler =
    Arc<dyn Fn(bytes::Bytes) -> Result<bytes::Bytes, PrivacyClassifyError> + Send + Sync>;
type SystemOneHandler = Arc<
    dyn Fn(
            crate::SystemOneRequest,
            Option<&str>,
        ) -> Result<crate::SystemOneResponseWithBytes, CompletionError>
        + Send
        + Sync,
>;

/// How a scripted signature fetch ends.
#[derive(Clone, Copy)]
pub enum ScriptedFetch {
    /// Succeeds after this many milliseconds.
    Delay(u64),
    Stall,
    Timeout,
    Status,
    Transport,
}

struct SignatureScript {
    backend_index: Option<u64>,
    pooled: std::collections::HashMap<&'static str, ScriptedFetch>,
    new_connection: std::collections::HashMap<&'static str, ScriptedFetch>,
    new_connection_fetches: std::sync::Mutex<Vec<(String, u64)>>,
}

impl SignatureScript {
    /// The failure a scripted fetch ends with; `None` when it succeeds.
    async fn fail(&self, fetch: Option<&ScriptedFetch>) -> Option<CompletionError> {
        Some(match fetch? {
            ScriptedFetch::Delay(ms) => {
                tokio::time::sleep(std::time::Duration::from_millis(*ms)).await;
                return None;
            }
            ScriptedFetch::Stall => std::future::pending().await,
            ScriptedFetch::Timeout => CompletionError::Timeout {
                operation: "signature fetch".into(),
                timeout_seconds: 1,
            },
            ScriptedFetch::Status => CompletionError::HttpError {
                status_code: 500,
                message: "synthetic".into(),
                is_external: false,
            },
            ScriptedFetch::Transport => CompletionError::CompletionError("synthetic".into()),
        })
    }
}

/// Mock provider that implements InferenceProvider for testing
pub struct MockProvider {
    signature_script: Option<Arc<SignatureScript>>,
    responses_handler: Option<ResponsesHandler>,
    anthropic_raw_handler: Option<AnthropicRawHandler>,
    embeddings_raw_handler: Option<EmbeddingsRawHandler>,
    attestation_reports_handler: Option<AttestationReportsHandler>,
    attestation_error: Option<AttestationError>,
    systemone_handler: Option<SystemOneHandler>,
    privacy_classify_handler: Option<PrivacyClassifyHandler>,
    /// List of available mock models
    models: Vec<ModelInfo>,
    /// Map of chat_id to (request_hash, response_hash) for signature generation
    signature_hashes: Arc<RwLock<std::collections::HashMap<String, SignatureHashes>>>,
    /// Signatures in the form a TEE provider returns them, which the usage queue accepts.
    provider_tee_signatures: Arc<std::sync::atomic::AtomicBool>,
    /// Configuration for conditional responses (thread-safe)
    config: Arc<Mutex<MockConfig>>,
    /// Last chat completion params received (for test assertions)
    last_chat_params: Arc<Mutex<Option<ChatCompletionParams>>>,
    /// Numeric policy metadata only, for multi-request propagation assertions.
    chat_request_priorities: Arc<Mutex<Vec<i32>>>,
    /// Each chat request's priority with its serialized messages, so a test can tie a
    /// priority to the request that carried it.
    chat_request_priority_log: Arc<Mutex<Vec<(i32, String)>>>,
    /// Number of chat-completion requests received, across streaming and
    /// non-streaming calls. Useful for asserting one-shot API behavior.
    chat_completion_call_count: Arc<std::sync::atomic::AtomicUsize>,
    /// When true, get_attestation_report returns an error (simulates blocked/broken backend)
    fail_attestation: Arc<std::sync::atomic::AtomicBool>,
    /// Trust tier reported by [`InferenceProvider::tier`]; defaults to
    /// `NonAttested`. Set via [`MockProvider::with_tier`] to exercise tiered
    /// provider selection (e.g. a `Near` primary with an `Attested3p` fallback).
    tier: crate::ProviderTier,
    /// Explicit source; `None` derives it from the tier (Attested3p => Chutes).
    provider_source: Option<crate::ProviderSource>,
    /// Value reported by [`InferenceProvider::supports_streaming`]; defaults to
    /// `true`. Set via [`MockProvider::with_streaming_support`] to exercise the
    /// streaming-capability filter (e.g. a Chutes-like fallback with streaming off).
    supports_streaming: bool,
    /// Value reported by [`InferenceProvider::supports_client_e2ee`]; defaults to
    /// `true`. Set via [`MockProvider::with_client_e2ee_support`] to exercise the
    /// client-E2EE-capability filter (e.g. a Chutes-like fallback that rejects it).
    supports_client_e2ee: bool,
    /// Value reported by [`InferenceProvider::supports_chat_signatures`]; defaults
    /// to `true`. Set via [`MockProvider::with_chat_signature_support`] to model a
    /// provider whose response integrity does not use per-response signatures.
    supports_chat_signatures: bool,
    /// Chat ids passed to [`InferenceProvider::unpin_chat_connection`], in call
    /// order. Lets lifecycle tests assert the signature-fetch routing pin was
    /// released. `std::sync::Mutex` because the trait method is synchronous.
    unpinned_chat_ids: Arc<std::sync::Mutex<Vec<String>>>,
    /// Chat ids passed to [`InferenceProvider::pin_chat_connection`], in call order.
    pinned_chat_ids: Arc<std::sync::Mutex<Vec<String>>>,
    chat_id_override: Option<String>,
    /// `signing_algo` of every [`InferenceProvider::get_attestation_report`]
    /// call, in call order, so tests can assert what the gateway forwarded.
    attestation_signing_algos: Arc<std::sync::Mutex<Vec<Option<String>>>>,
    /// The tracing context each inference call saw, in call order, so tests
    /// can assert which tenant ids a self-hosted backend would receive.
    tracing_calls: Arc<std::sync::Mutex<Vec<TracingCall>>>,
    /// The JSON each non-chat inference call would send upstream, by operation.
    request_bodies: Arc<std::sync::Mutex<Vec<(&'static str, serde_json::Value)>>>,
}

/// One inference call and the tracing context in scope when it was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TracingCall {
    pub operation: &'static str,
    pub context: Option<crate::tracing_context::TracingContext>,
}

impl MockProvider {
    /// Script the signature fetches: the backend index the chat is pinned to and,
    /// per algorithm, how the pooled fetch and the fetch on a new connection end.
    /// An algorithm that is not listed succeeds.
    pub fn with_signature_script(
        mut self,
        backend_index: impl Into<Option<u64>>,
        pooled: &[(&'static str, ScriptedFetch)],
        new_connection: &[(&'static str, ScriptedFetch)],
    ) -> Self {
        self.signature_script = Some(Arc::new(SignatureScript {
            backend_index: backend_index.into(),
            pooled: pooled.iter().copied().collect(),
            new_connection: new_connection.iter().copied().collect(),
            new_connection_fetches: std::sync::Mutex::new(Vec::new()),
        }));
        self
    }

    /// `(algorithm, backend index)` of every scripted fetch on a new connection.
    pub fn new_connection_fetches(&self) -> Vec<(String, u64)> {
        self.signature_script
            .as_ref()
            .map(|script| {
                script
                    .new_connection_fetches
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            })
            .unwrap_or_default()
    }

    async fn plain_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        let signing_algo = signing_algo.unwrap_or_else(|| "ecdsa".to_string());

        if self
            .provider_tee_signatures
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            let hashes = self.signature_hashes.read().await;
            let (request_hash, response_hash) = hashes
                .get(chat_id)
                .map(|h| (h.request_hash.clone(), h.response_hash.clone()))
                .unwrap_or_else(|| ("a".repeat(64), "b".repeat(64)));
            return Ok(ChatSignature {
                text: format!("mock-model:{request_hash}:{response_hash}"),
                signature: format!("0x{}", "c".repeat(130)),
                signing_address: format!("0x{}", "d".repeat(40)),
                signing_algo,
            });
        }

        // Check if we have registered hashes for this chat_id
        let hashes = self.signature_hashes.read().await;
        if let Some(sig_hashes) = hashes.get(chat_id) {
            // Return signature in the correct format "request_hash:response_hash"
            let signature_text =
                format!("{}:{}", sig_hashes.request_hash, sig_hashes.response_hash);
            // Generate a deterministic mock signature based on the hashes and algorithm
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut hasher = DefaultHasher::new();
            signature_text.hash(&mut hasher);
            signing_algo.hash(&mut hasher);
            let sig_hash = format!("{:x}", hasher.finish());

            Ok(ChatSignature {
                text: signature_text,
                signature: format!("0x{sig_hash}"),
                signing_address: "mock-address".to_string(),
                signing_algo,
            })
        } else {
            // Fallback to old mock signature format if hashes not registered
            Ok(ChatSignature {
                text: format!("mock-signature-text-{chat_id}"),
                signature: format!("mock-signature-{chat_id}"),
                signing_address: "mock-address".to_string(),
                signing_algo,
            })
        }
    }

    /// Inspect native Privacy requests and return exact response bytes in tests.
    pub fn with_privacy_classify_handler(
        mut self,
        handler: impl Fn(bytes::Bytes) -> Result<bytes::Bytes, PrivacyClassifyError>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.privacy_classify_handler = Some(Arc::new(handler));
        self
    }

    pub fn with_systemone_handler(
        mut self,
        handler: impl Fn(
                crate::SystemOneRequest,
                Option<&str>,
            ) -> Result<crate::SystemOneResponseWithBytes, CompletionError>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.systemone_handler = Some(Arc::new(handler));
        self
    }

    /// Install a native Responses fixture without affecting chat fixtures.
    pub fn with_responses_handler(
        mut self,
        handler: impl Fn(serde_json::Value) -> crate::responses_raw::ResponsesRawResponse
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.responses_handler = Some(Arc::new(handler));
        self
    }

    /// Install a native Anthropic Messages fixture without affecting chat fixtures.
    pub fn with_anthropic_raw_handler(
        mut self,
        handler: impl Fn(
                crate::anthropic_raw::AnthropicRawRequest,
            ) -> crate::anthropic_raw::AnthropicRawResponse
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.anthropic_raw_handler = Some(Arc::new(handler));
        self
    }

    /// Install a custom raw embeddings JSON fixture without affecting chat fixtures.
    pub fn with_embeddings_raw_handler(
        mut self,
        handler: impl Fn(bytes::Bytes) -> serde_json::Value + Send + Sync + 'static,
    ) -> Self {
        self.embeddings_raw_handler = Some(Arc::new(handler));
        self
    }

    /// Hold every call that is not chat completion (embeddings, rerank, score, images,
    /// privacy classify, native Responses and Anthropic) on `gate` until it has a permit.
    /// Pass `None` to release them.
    pub async fn set_operation_gate(&self, gate: Option<Arc<tokio::sync::Semaphore>>) {
        self.config.lock().await.operation_gate = gate;
    }

    async fn pass_operation_gate(&self) {
        let gate = self.config.lock().await.operation_gate.clone();
        if let Some(gate) = gate {
            gate.acquire()
                .await
                .expect("test gate remains open")
                .forget();
        }
    }

    /// Make every single-report call fail with this error.
    pub fn with_attestation_error(mut self, error: AttestationError) -> Self {
        self.attestation_error = Some(error);
        self
    }

    /// Supply a fleet report collection for provider-pool tests.
    pub fn with_attestation_reports_handler(
        self,
        handler: impl Fn(
                String,
                Option<String>,
                Option<String>,
                Option<String>,
                bool,
            )
                -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.with_async_attestation_reports_handler(move |model, algo, nonce, address, tls| {
            let result = handler(model, algo, nonce, address, tls);
            async move { result }
        })
    }

    /// Supply an asynchronous collection, e.g. to coordinate concurrent fleets.
    pub fn with_async_attestation_reports_handler<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(String, Option<String>, Option<String>, Option<String>, bool) -> Fut
            + Send
            + Sync
            + 'static,
        Fut: std::future::Future<
                Output = Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError>,
            > + Send
            + 'static,
    {
        self.attestation_reports_handler =
            Some(Arc::new(move |model, algo, nonce, address, tls| {
                Box::pin(handler(model, algo, nonce, address, tls))
            }));
        self
    }

    /// Create a new mock provider with default models
    pub fn new() -> Self {
        let models = vec![ModelInfo {
            id: "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string(),
            object: "model".to_string(),
            created: 1762544256,
            owned_by: "vllm".to_string(),
            context_length: None,
            max_model_len: None,
            max_output_length: None,
            top_provider: None,
        }];
        Self {
            models,
            signature_hashes: Arc::new(RwLock::new(std::collections::HashMap::new())),
            provider_tee_signatures: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            config: Arc::new(Mutex::new(MockConfig {
                expectations: Vec::new(),
                default_response: ResponseTemplate::new("1. 2. 3."),
                error_override: None,
                stream_error_override: None,
                embedding_error_override: None,
                rerank_error_override: None,
                image_edit_errors: Default::default(),
                omit_audio_duration: false,
                privacy_classify_override: None,
                report_zero_usage: false,
                operation_gate: None,
            })),
            last_chat_params: Arc::new(Mutex::new(None)),
            chat_request_priorities: Arc::new(Mutex::new(Vec::new())),
            chat_request_priority_log: Arc::new(Mutex::new(Vec::new())),
            chat_completion_call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            fail_attestation: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            tier: crate::ProviderTier::NonAttested,
            provider_source: None,
            supports_streaming: true,
            supports_client_e2ee: true,
            supports_chat_signatures: true,
            signature_script: None,
            unpinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            pinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            chat_id_override: None,
            attestation_signing_algos: Arc::new(std::sync::Mutex::new(Vec::new())),
            tracing_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
            request_bodies: Arc::new(std::sync::Mutex::new(Vec::new())),
            responses_handler: None,
            anthropic_raw_handler: None,
            embeddings_raw_handler: None,
            attestation_reports_handler: None,
            attestation_error: None,
            systemone_handler: None,
            privacy_classify_handler: None,
        }
    }

    /// Create a new mock provider that accepts any model (useful for tests)
    /// This bypasses model validation to accept any model name
    pub fn new_accept_all() -> Self {
        // Return empty models list - we'll override is_valid_model to always return true
        Self {
            models: vec![],
            signature_hashes: Arc::new(RwLock::new(std::collections::HashMap::new())),
            provider_tee_signatures: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            config: Arc::new(Mutex::new(MockConfig {
                expectations: Vec::new(),
                default_response: ResponseTemplate::new("1. 2. 3."),
                error_override: None,
                stream_error_override: None,
                embedding_error_override: None,
                rerank_error_override: None,
                image_edit_errors: Default::default(),
                omit_audio_duration: false,
                privacy_classify_override: None,
                report_zero_usage: false,
                operation_gate: None,
            })),
            last_chat_params: Arc::new(Mutex::new(None)),
            chat_request_priorities: Arc::new(Mutex::new(Vec::new())),
            chat_request_priority_log: Arc::new(Mutex::new(Vec::new())),
            chat_completion_call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            fail_attestation: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            tier: crate::ProviderTier::NonAttested,
            provider_source: None,
            supports_streaming: true,
            supports_client_e2ee: true,
            supports_chat_signatures: true,
            signature_script: None,
            unpinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            pinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            chat_id_override: None,
            attestation_signing_algos: Arc::new(std::sync::Mutex::new(Vec::new())),
            tracing_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
            request_bodies: Arc::new(std::sync::Mutex::new(Vec::new())),
            responses_handler: None,
            anthropic_raw_handler: None,
            embeddings_raw_handler: None,
            attestation_reports_handler: None,
            attestation_error: None,
            systemone_handler: None,
            privacy_classify_handler: None,
        }
    }

    /// Create a mock provider with custom model list
    pub fn with_models(models: Vec<ModelInfo>) -> Self {
        Self {
            models,
            signature_hashes: Arc::new(RwLock::new(std::collections::HashMap::new())),
            provider_tee_signatures: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            config: Arc::new(Mutex::new(MockConfig {
                expectations: Vec::new(),
                default_response: ResponseTemplate::new("1. 2. 3."),
                error_override: None,
                stream_error_override: None,
                embedding_error_override: None,
                rerank_error_override: None,
                image_edit_errors: Default::default(),
                omit_audio_duration: false,
                privacy_classify_override: None,
                report_zero_usage: false,
                operation_gate: None,
            })),
            last_chat_params: Arc::new(Mutex::new(None)),
            chat_request_priorities: Arc::new(Mutex::new(Vec::new())),
            chat_request_priority_log: Arc::new(Mutex::new(Vec::new())),
            chat_completion_call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            fail_attestation: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            tier: crate::ProviderTier::NonAttested,
            provider_source: None,
            supports_streaming: true,
            supports_client_e2ee: true,
            supports_chat_signatures: true,
            signature_script: None,
            unpinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            pinned_chat_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
            chat_id_override: None,
            attestation_signing_algos: Arc::new(std::sync::Mutex::new(Vec::new())),
            tracing_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
            request_bodies: Arc::new(std::sync::Mutex::new(Vec::new())),
            responses_handler: None,
            anthropic_raw_handler: None,
            embeddings_raw_handler: None,
            attestation_reports_handler: None,
            attestation_error: None,
            systemone_handler: None,
            privacy_classify_handler: None,
        }
    }

    /// Set the trust tier this mock reports from [`InferenceProvider::tier`].
    /// Used to exercise tiered provider selection (NEAR-primary / Chutes-fallback
    /// and the verifiable-never-falls-back-to-plaintext rule).
    pub fn with_tier(mut self, tier: crate::ProviderTier) -> Self {
        self.tier = tier;
        self
    }

    pub fn with_provider_source(mut self, provider_source: crate::ProviderSource) -> Self {
        self.provider_source = Some(provider_source);
        self
    }

    /// Set whether this mock reports streaming support (default `true`). Used to
    /// exercise the streaming-capability filter (a streaming-disabled fallback).
    pub fn with_streaming_support(mut self, supported: bool) -> Self {
        self.supports_streaming = supported;
        self
    }

    /// Set whether this mock reports client-E2EE support (default `true`). Used to
    /// exercise the client-E2EE-capability filter (a Chutes-like fallback).
    pub fn with_client_e2ee_support(mut self, supported: bool) -> Self {
        self.supports_client_e2ee = supported;
        self
    }

    /// Set whether this mock exposes per-response chat signatures (default
    /// `true`). Used to exercise the lifecycle for providers such as Chutes,
    /// which use a different integrity mechanism.
    pub fn with_chat_signature_support(mut self, supported: bool) -> Self {
        self.supports_chat_signatures = supported;
        self
    }

    /// Make get_attestation_report return an error (simulates blocked/broken backend).
    pub fn set_fail_attestation(&self, fail: bool) {
        self.fail_attestation
            .store(fail, std::sync::atomic::Ordering::Relaxed);
    }

    /// Get the scheduler priorities recorded across mock completion calls.
    pub async fn chat_request_priorities(&self) -> Vec<i32> {
        self.chat_request_priorities.lock().await.clone()
    }

    /// Each chat request's priority paired with its serialized messages.
    pub async fn chat_request_priority_log(&self) -> Vec<(i32, String)> {
        self.chat_request_priority_log.lock().await.clone()
    }

    /// Get the last chat completion params received by the mock provider.
    /// Every inference call recorded so far, with the tracing context it saw.
    pub fn tracing_calls(&self) -> Vec<TracingCall> {
        self.tracing_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn record_tracing(&self, operation: &'static str) {
        self.tracing_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(TracingCall {
                operation,
                context: crate::tracing_context::current_tracing_context(),
            });
    }

    fn record_body(&self, operation: &'static str, body: serde_json::Value) {
        self.request_bodies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((operation, body));
    }

    /// The JSON the last call of `operation` (`image_generation`, `score`, `rerank`,
    /// `embeddings_raw`, `privacy_classify_raw`) would have sent upstream.
    pub fn last_request_body(&self, operation: &str) -> Option<serde_json::Value> {
        self.request_bodies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rev()
            .find(|(op, _)| *op == operation)
            .map(|(_, body)| body.clone())
    }

    pub async fn last_chat_params(&self) -> Option<ChatCompletionParams> {
        self.last_chat_params.lock().await.clone()
    }

    /// Number of calls made to `chat_completion` or `chat_completion_stream`.
    pub fn chat_completion_call_count(&self) -> usize {
        self.chat_completion_call_count
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Chat ids passed to [`crate::InferenceProvider::pin_chat_connection`], in call order; an
    /// empty id is a pin released without a chat.
    pub fn pinned_chat_ids(&self) -> Vec<String> {
        self.pinned_chat_ids
            .lock()
            .map(|ids| ids.clone())
            .unwrap_or_default()
    }

    /// Chat ids for which [`crate::InferenceProvider::unpin_chat_connection`]
    /// was called, in call order. Used by lifecycle tests to assert the
    /// signature-fetch routing pin was released.
    pub fn unpinned_chat_ids(&self) -> Vec<String> {
        self.unpinned_chat_ids
            .lock()
            .map(|ids| ids.clone())
            .unwrap_or_default()
    }

    /// `signing_algo` of every attestation-report call, in call order.
    /// Includes the calls pool registration makes to fetch signing keys.
    pub fn attestation_signing_algos(&self) -> Vec<Option<String>> {
        self.attestation_signing_algos
            .lock()
            .map(|algos| algos.clone())
            .unwrap_or_default()
    }

    /// Makes `get_signature` answer in the form a TEE provider does: a text of model id and
    /// two hashes, a hex address and a full-length hex signature.
    pub fn use_provider_tee_signatures(&self) {
        self.provider_tee_signatures
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Register request and response hashes for a chat_id
    /// This allows MockProvider to return signatures in the correct format "request_hash:response_hash"
    pub async fn register_signature_hashes(
        &self,
        chat_id: String,
        request_hash: String,
        response_hash: String,
    ) {
        let mut hashes = self.signature_hashes.write().await;
        hashes.insert(
            chat_id,
            SignatureHashes {
                request_hash,
                response_hash,
            },
        );
    }

    /// Add a conditional response for a specific matcher
    pub fn when(&self, matcher: RequestMatcher) -> MockExpectationBuilder {
        MockExpectationBuilder {
            config: self.config.clone(),
            matcher,
        }
    }

    /// Set the default response for requests that don't match any expectation
    pub async fn set_default_response(&self, response: ResponseTemplate) {
        let mut config = self.config.lock().await;
        config.default_response = response;
    }

    /// Set an error override — when set, all chat completion calls return this error
    /// instead of generating a response. Pass `None` to clear the override.
    pub async fn set_error_override(&self, error: Option<CompletionError>) {
        let mut config = self.config.lock().await;
        config.error_override = error;
    }

    /// Set a stream error override — when set, chat completion stream creation succeeds
    /// and the returned stream yields this error.
    /// Pass `None` to clear the override.
    pub async fn set_stream_error_override(&self, error: Option<CompletionError>) {
        let mut config = self.config.lock().await;
        config.stream_error_override = error;
    }

    /// Override the embeddings response with an error (useful for testing error paths).
    /// Pass `None` to clear the override.
    pub async fn set_embedding_error_override(&self, error: Option<EmbeddingError>) {
        let mut config = self.config.lock().await;
        config.embedding_error_override = error;
    }

    /// Override the rerank response with an error (useful for testing error paths).
    /// Pass `None` to clear the override.
    pub async fn set_rerank_error_override(&self, error: Option<RerankError>) {
        let mut config = self.config.lock().await;
        config.rerank_error_override = error;
    }

    /// Fail the next image edit calls with `errors`, one per call.
    pub async fn set_image_edit_errors(&self, errors: Vec<ImageEditError>) {
        self.config.lock().await.image_edit_errors = errors.into();
    }

    /// Model providers whose JSON format has text but no duration receipt.
    pub async fn omit_audio_duration(&self) {
        self.config.lock().await.omit_audio_duration = true;
    }

    /// Override privacy classify responses (body or HTTP error). Pass `None`
    /// to restore the built-in detector.
    pub async fn set_privacy_classify_override(&self, outcome: Option<PrivacyClassifyOverride>) {
        let mut config = self.config.lock().await;
        config.privacy_classify_override = outcome;
    }

    /// Make embeddings and rerank responses report zero usage, for tests of
    /// the zero-unit billing rule. Pass `false` to restore the fixed counts.
    pub async fn set_report_zero_usage(&self, enabled: bool) {
        let mut config = self.config.lock().await;
        config.report_zero_usage = enabled;
    }

    /// Generate a completion ID
    fn generate_id(&self) -> String {
        format!("cmpl-{}", uuid::Uuid::new_v4())
    }

    /// Return one provider ID across independent completions.
    pub fn with_chat_id(mut self, id: impl Into<String>) -> Self {
        self.chat_id_override = Some(id.into());
        self
    }

    /// Generate a chat completion ID
    fn generate_chat_id(&self) -> String {
        if let Some(id) = &self.chat_id_override {
            return id.clone();
        }
        // These IDs are persisted in the shared E2E database. A timestamp hash
        // can collide when separate nextest processes generate responses in
        // the same clock tick, allowing one test to overwrite another test's
        // signature row. UUIDs keep mock responses isolated across processes.
        format!("chatcmpl-{}", uuid::Uuid::new_v4())
    }

    /// Wire-format encoding for streamed mock chat chunks, as an upstream
    /// would emit them. Deliberately differs from serde struct serialization
    /// in two ways real OpenAI-format upstreams do: alphabetically ordered
    /// keys (`serde_json::to_value` uses a sorted map) and an extra field our
    /// `ChatCompletionChunk` struct doesn't know (like vLLM's `matched_stop`).
    /// Decode→re-encode through the typed struct can never reproduce these
    /// bytes, so a response-hash match in tests proves the gateway forwarded
    /// the upstream bytes verbatim (issue #701).
    fn mock_chunk_wire_bytes(chunk: &ChatCompletionChunk) -> Result<Vec<u8>, CompletionError> {
        let mut value = serde_json::to_value(chunk).map_err(|e| {
            CompletionError::CompletionError(format!("Failed to serialize mock chunk to JSON: {e}"))
        })?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "mock_upstream_only_field".to_string(),
                serde_json::Value::String("dropped-by-typed-parse".to_string()),
            );
        }
        Ok(format!("data: {value}\n\n").into_bytes())
    }

    /// Get current timestamp
    fn current_timestamp(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("the clock is after 1970")
            .as_secs() as i64
    }

    /// Check if a model is valid
    fn is_valid_model(&self, model: &str) -> bool {
        // If models list is empty, accept all models (for accept_all mode)
        if self.models.is_empty() {
            return true;
        }
        self.models.iter().any(|m| m.id == model)
    }

    /// Generate streaming text completion chunks
    fn generate_text_chunks(&self, params: &CompletionParams) -> Vec<CompletionChunk> {
        let id = self.generate_id();
        let created = self.current_timestamp();
        let model = params.model.clone();

        let content_parts = vec![
            " Paris", ".", " The", " capital", " of", " Italy", " is", " Rome", ".", " The",
            " capital", " of", " Spain", " is", " Madrid", ".", " The", " capital", " of",
            " Germany",
        ];

        let mut chunks = Vec::new();

        for (i, part) in content_parts.iter().enumerate() {
            chunks.push(CompletionChunk {
                id: id.clone(),
                object: "text_completion".to_string(),
                created,
                model: model.clone(),
                system_fingerprint: None,
                choices: vec![crate::models::TextChoice {
                    index: 0,
                    text: part.to_string(),
                    logprobs: None,
                    finish_reason: if i == content_parts.len() - 1 {
                        Some(FinishReason::Length)
                    } else {
                        None
                    },
                }],
                usage: None,
            });
        }

        // Final chunk with usage
        chunks.push(CompletionChunk {
            id: id.clone(),
            object: "text_completion".to_string(),
            created,
            model: model.clone(),
            system_fingerprint: None,
            choices: vec![],
            usage: Some(TokenUsage::new(6, 20)),
        });

        chunks
    }
}

impl Default for MockProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl crate::InferenceProvider for MockProvider {
    fn supports_systemone(&self) -> bool {
        self.systemone_handler.is_some()
    }

    async fn systemone(
        &self,
        request: crate::SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<crate::SystemOneResponseWithBytes, CompletionError> {
        self.record_tracing("systemone");
        let handler = self
            .systemone_handler
            .as_ref()
            .ok_or_else(|| CompletionError::CompletionError("No System One fixture".into()))?;
        let response = handler(request, model_pub_key)?;
        if let Some(id) = &response.response.id {
            self.register_signature_hashes(
                id.clone(),
                request_hash,
                hex::encode(Sha256::digest(&response.raw_bytes)),
            )
            .await;
        }
        Ok(response)
    }

    fn supports_responses_raw(&self) -> bool {
        self.responses_handler.is_some()
    }

    fn supports_anthropic_raw(&self) -> bool {
        self.anthropic_raw_handler.is_some()
    }

    async fn anthropic_raw(
        &self,
        request: crate::anthropic_raw::AnthropicRawRequest,
    ) -> Result<crate::anthropic_raw::AnthropicRawResponse, crate::anthropic_raw::AnthropicRawError>
    {
        self.pass_operation_gate().await;
        self.anthropic_raw_handler
            .as_ref()
            .map(|handler| handler(request))
            .ok_or(crate::anthropic_raw::AnthropicRawError::UnsupportedProvider)
    }

    async fn responses_raw(
        &self,
        body: serde_json::Value,
    ) -> Result<crate::responses_raw::ResponsesRawResponse, CompletionError> {
        self.pass_operation_gate().await;
        self.responses_handler
            .as_ref()
            .map(|handler| handler(body))
            .ok_or_else(|| CompletionError::CompletionError("No native Responses fixture".into()))
    }

    fn tier(&self) -> crate::ProviderTier {
        self.tier
    }

    fn provider_source(&self) -> crate::ProviderSource {
        self.provider_source.unwrap_or(match self.tier {
            crate::ProviderTier::Attested3p => crate::ProviderSource::Chutes,
            crate::ProviderTier::Near | crate::ProviderTier::NonAttested => {
                crate::ProviderSource::External
            }
        })
    }

    fn supports_streaming(&self) -> bool {
        self.supports_streaming
    }

    fn supports_client_e2ee(&self) -> bool {
        self.supports_client_e2ee
    }

    fn supports_chat_signatures(&self) -> bool {
        self.supports_chat_signatures
    }

    fn pin_chat_connection(&self, _request_hash: &str, chat_id: &str) {
        if let Ok(mut ids) = self.pinned_chat_ids.lock() {
            ids.push(chat_id.to_string());
        }
    }

    fn unpin_chat_connection(&self, chat_id: &str) {
        if let Ok(mut ids) = self.unpinned_chat_ids.lock() {
            ids.push(chat_id.to_string());
        }
    }

    async fn models(&self) -> Result<ModelsResponse, ListModelsError> {
        Ok(ModelsResponse {
            object: "list".to_string(),
            data: self.models.clone(),
        })
    }

    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        self.record_tracing("chat_completion_stream");
        self.chat_request_priorities
            .lock()
            .await
            .push(params.request_priority);
        self.chat_request_priority_log.lock().await.push((
            params.request_priority,
            serde_json::to_string(&params.messages).unwrap_or_default(),
        ));
        self.chat_completion_call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        *self.last_chat_params.lock().await = Some(params.clone());

        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(CompletionError::HttpError {
                status_code: 404,
                message: format!("The model `{}` does not exist.", params.model),
                is_external: false,
            });
        }

        // Check for matching expectation (and error override)
        let response_template = {
            let config = self.config.lock().await;
            if let Some(ref error) = config.error_override {
                return Err(error.clone());
            }
            if let Some(ref error) = config.stream_error_override {
                let stream = stream::iter(vec![Err(error.clone())]);
                return Ok(Box::pin(stream));
            }
            config
                .expectations
                .iter()
                .find(|exp| exp.matcher.matches(&params))
                .map(|exp| exp.response.clone())
                .unwrap_or_else(|| config.default_response.clone())
        };

        response_template.wait_for_completion().await?;

        // Calculate input tokens from messages (rough estimate: 1 word ≈ 1 token)
        let input_tokens: i32 = params
            .messages
            .iter()
            .filter_map(|m| m.content.as_ref())
            .map(Self::count_tokens_in_content)
            .sum();
        // Ensure at least some input tokens for very short messages
        let input_tokens = input_tokens.max(6);

        // Generate chunks from the matched response template
        // Always use the template - it now supports tool calls
        let id = self.generate_chat_id();
        let created = self.current_timestamp();
        let model = params.model.clone();
        let requested_service_tier = service_tier_name(params.service_tier);
        let mut chunks = response_template.generate_chunks(
            id,
            created,
            model,
            input_tokens,
            requested_service_tier,
        );

        let stream_error =
            if let Some((error_at, error)) = &response_template.stream_error_after_chunks {
                chunks.truncate(*error_at);
                Some(error.clone())
            } else {
                None
            };

        // Register signature hashes for this chat_id.
        // response_hash is computed over the exact wire bytes this mock emits
        // (mock_chunk_wire_bytes) plus the final "data: [DONE]\n\n" terminator —
        // mirroring inference-proxy, which signs the bytes it actually sends.
        // IMPORTANT: mock_chunk_wire_bytes deliberately uses a DIFFERENT (but
        // semantically equal) JSON encoding than serde struct serialization
        // (alphabetically sorted keys via serde_json::to_value). The gateway
        // can only reproduce this hash by forwarding the upstream bytes
        // verbatim — re-serializing the parsed chunk yields different bytes.
        // This makes the e2e signature tests a regression guard for byte-exact
        // streaming passthrough (issue #701).
        let chat_id_opt = chunks.first().map(|c| c.id.clone());
        if let Some(chat_id) = chat_id_opt {
            let mut accumulated: Vec<u8> = Vec::new();
            if response_template.leading_keepalive {
                accumulated.extend_from_slice(KEEPALIVE);
            }
            for chunk in &chunks {
                accumulated.extend_from_slice(&Self::mock_chunk_wire_bytes(chunk)?);
            }
            if stream_error.is_none() {
                accumulated.extend_from_slice(b"data: [DONE]\n\n");
            }
            let response_hash = compute_sha256_hex(&accumulated);
            self.register_signature_hashes(chat_id, request_hash, response_hash)
                .await;
        }

        let send_done = stream_error.is_none();

        // Convert chunks to an SSE event stream carrying the exact wire bytes
        // alongside the parsed chunk, like the real BufferedSSEParser does.
        // The trailing [DONE] terminator is emitted as a chunk-less control
        // event, matching the lossless passthrough parser behavior.
        let stream = stream::iter(
            chunks
                .into_iter()
                .map(move |chunk| {
                    let raw_bytes = Bytes::from(Self::mock_chunk_wire_bytes(&chunk)?);
                    Ok(SSEEvent {
                        raw_bytes,
                        chunk: Some(StreamChunk::Chat(chunk)),
                        raw_passthrough: true,
                    })
                })
                .chain(send_done.then(|| {
                    Ok(SSEEvent {
                        raw_bytes: Bytes::from_static(b"data: [DONE]\n\n"),
                        chunk: None,
                        raw_passthrough: true,
                    })
                }))
                .chain(stream_error.into_iter().map(Err)),
        );

        let keepalive = response_template.leading_keepalive.then(|| {
            Ok(SSEEvent {
                raw_bytes: Bytes::from_static(KEEPALIVE),
                chunk: None,
                raw_passthrough: true,
            })
        });
        let stream = futures_util::StreamExt::chain(stream::iter(keepalive), stream);

        if let Some((paused_at, gate)) = response_template.stream_pause.clone() {
            use futures_util::StreamExt as _;
            let paused = stream.enumerate().then(move |(index, event)| {
                let gate = gate.clone();
                async move {
                    if index == paused_at {
                        gate.acquire()
                            .await
                            .expect("test gate remains open")
                            .forget();
                    }
                    event
                }
            });
            return Ok(Box::pin(paused));
        }
        Ok(Box::pin(stream))
    }

    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        self.record_tracing("chat_completion");
        self.chat_request_priorities
            .lock()
            .await
            .push(params.request_priority);
        self.chat_request_priority_log.lock().await.push((
            params.request_priority,
            serde_json::to_string(&params.messages).unwrap_or_default(),
        ));
        self.chat_completion_call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        *self.last_chat_params.lock().await = Some(params.clone());

        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(CompletionError::HttpError {
                status_code: 404,
                message: format!("The model `{}` does not exist.", params.model),
                is_external: false,
            });
        }

        let id = self.generate_chat_id();
        let created = self.current_timestamp();
        let model = params.model.clone();

        // Find matching expectation in config (and check error override)
        let response_template = {
            let config = self.config.lock().await;
            if let Some(ref error) = config.error_override {
                return Err(error.clone());
            }
            config
                .expectations
                .iter()
                .find(|exp| exp.matcher.matches(&params))
                .map(|exp| exp.response.clone())
                .unwrap_or_else(|| config.default_response.clone())
        };

        // Calculate input tokens from messages (rough estimate: 1 word ≈ 1 token)
        let input_tokens: i32 = params
            .messages
            .iter()
            .filter_map(|m| m.content.as_ref())
            .map(Self::count_tokens_in_content)
            .sum();
        // Ensure at least some input tokens for very short messages
        let input_tokens = input_tokens.max(6);

        response_template.wait_for_completion().await?;

        // Keep a stable chat_id for both the response and signature registration.
        let response = response_template.generate_response(
            id.clone(),
            created,
            model,
            input_tokens,
            service_tier_name(params.service_tier),
        );

        let raw_bytes = serde_json::to_vec(&response)
            .map_err(|e| CompletionError::CompletionError(format!("Failed to serialize: {e}")))?;

        // Register signature hashes for non-streaming chat completions (hash of exact JSON bytes).
        let response_hash = compute_sha256_hex(&raw_bytes);
        self.register_signature_hashes(id, request_hash, response_hash)
            .await;

        Ok(ChatCompletionResponseWithBytes {
            response,
            raw_bytes,
            serving: crate::ServingProvider::of(self),
        })
    }

    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(CompletionError::HttpError {
                status_code: 404,
                message: format!("The model `{}` does not exist.", params.model),
                is_external: false,
            });
        }

        let chunks = self.generate_text_chunks(&params);

        // Convert chunks to SSE stream
        let stream = stream::iter(chunks.into_iter().map(move |chunk| {
            let json_str = serde_json::to_string(&chunk).expect("a chunk serializes to JSON");
            let raw_bytes = Bytes::from(format!("data: {json_str}\n\n"));
            Ok(SSEEvent {
                raw_bytes,
                chunk: Some(StreamChunk::Text(chunk)),
                raw_passthrough: true,
            })
        }));

        Ok(Box::pin(stream))
    }

    async fn image_generation(
        &self,
        params: ImageGenerationParams,
        _request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        self.record_tracing("image_generation");
        self.pass_operation_gate().await;
        self.record_body(
            "image_generation",
            serde_json::to_value(&params).unwrap_or_default(),
        );
        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(ImageGenerationError::GenerationError(format!(
                "The model `{}` does not exist.",
                params.model
            )));
        }

        let n = params.n.unwrap_or(1);
        let created = self.current_timestamp();

        // Generate mock image data
        let data: Vec<ImageData> = (0..n)
            .map(|i| ImageData {
                b64_json: Some(format!("mock_base64_image_data_{}", i)),
                url: None,
                revised_prompt: Some(params.prompt.clone()),
            })
            .collect();

        let response = ImageGenerationResponse {
            id: format!("img-{}", self.generate_id()),
            created,
            data,
            usage: None,
            encrypted_response: None,
        };

        // Serialize to raw bytes for TEE verification consistency
        let raw_bytes = serde_json::to_vec(&response)
            .map_err(|e| ImageGenerationError::GenerationError(e.to_string()))?;

        Ok(ImageGenerationResponseWithBytes {
            response,
            raw_bytes,
        })
    }

    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        _request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        self.record_tracing("image_edit");
        self.pass_operation_gate().await;
        if let Some(error) = self.config.lock().await.image_edit_errors.pop_front() {
            return Err(error);
        }
        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(ImageEditError::EditError(format!(
                "The model `{}` does not exist.",
                params.model
            )));
        }

        let created = self.current_timestamp();

        // Generate mock edited image data (always 1 image for edit)
        let data = vec![ImageData {
            b64_json: Some("mock_base64_edited_image_data_0".to_string()),
            url: None,
            revised_prompt: Some(params.prompt.clone()),
        }];

        let response = ImageGenerationResponse {
            id: format!("img-edit-{}", self.generate_id()),
            created,
            data,
            usage: None,
            encrypted_response: None,
        };

        // Serialize to raw bytes for TEE verification consistency
        let raw_bytes =
            serde_json::to_vec(&response).map_err(|e| ImageEditError::EditError(e.to_string()))?;

        Ok(ImageEditResponseWithBytes {
            response,
            raw_bytes,
        })
    }

    async fn score(
        &self,
        params: ScoreParams,
        _request_hash: String,
    ) -> Result<ScoreResponse, ScoreError> {
        self.record_tracing("score");
        self.pass_operation_gate().await;
        self.record_body("score", serde_json::to_value(&params).unwrap_or_default());
        // Mock implementation returns a similarity score based on text length similarity
        let len_1 = params.text_1.len() as f64;
        let len_2 = params.text_2.len() as f64;
        let mock_score: f64 = 1.0 - ((len_1 - len_2).abs() / len_1.max(len_2).max(1.0));

        Ok(ScoreResponse {
            id: format!("score-{}", uuid::Uuid::new_v4()),
            object: "list".to_string(),
            created: self.current_timestamp(),
            model: params.model.clone(),
            data: vec![ScoreResult {
                index: 0,
                score: mock_score.clamp(0.0, 1.0),
                object: "score".to_string(),
            }],
            usage: Some(ScoreUsage {
                prompt_tokens: Some((len_1 + len_2) as i32 / 4),
                total_tokens: Some((len_1 + len_2) as i32 / 4),
                completion_tokens: Some(0),
                prompt_tokens_details: None,
            }),
            encrypted_response: None,
            raw_bytes: None,
        })
    }

    async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError> {
        self.record_tracing("rerank");
        self.pass_operation_gate().await;
        self.record_body("rerank", serde_json::to_value(&params).unwrap_or_default());
        if let Some(ref error) = self.config.lock().await.rerank_error_override {
            return Err(error.clone());
        }
        // Check for invalid model
        if !self.is_valid_model(&params.model) {
            return Err(RerankError::GenerationError(format!(
                "The model `{}` does not exist.",
                params.model
            )));
        }

        // Generate mock reranked results with decreasing relevance scores
        let mut results: Vec<RerankResult> = (0..params.documents.len())
            .map(|i| {
                // Generate decreasing relevance scores (1.0 for first, 0.0 for last)
                let relevance_score =
                    (params.documents.len() as f64 - i as f64) / params.documents.len() as f64;
                RerankResult {
                    index: i as i32,
                    relevance_score: relevance_score.into(),
                    document: Some(serde_json::Value::String(params.documents[i].clone())),
                }
            })
            .collect();

        // Sort by relevance score descending
        results.sort_by(|a, b| {
            b.relevance_score
                .as_number()
                .partial_cmp(&a.relevance_score.as_number())
                .expect("mock scores are finite")
        });

        let total_tokens = if self.config.lock().await.report_zero_usage {
            0
        } else {
            50
        };
        let response = RerankResponse {
            id: format!("rerank-{}", self.generate_id()),
            model: params.model.clone(),
            results,
            usage: Some(RerankUsage {
                prompt_tokens: None,
                total_tokens: Some(total_tokens),
            }),
            encrypted_response: None,
            raw_bytes: None,
        };

        Ok(response)
    }

    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError> {
        self.record_tracing("embeddings_raw");
        self.pass_operation_gate().await;
        self.record_body(
            "embeddings_raw",
            serde_json::from_slice(&body).unwrap_or_default(),
        );
        let tokens = {
            let config = self.config.lock().await;
            if let Some(ref error) = config.embedding_error_override {
                return Err(error.clone());
            }
            if config.report_zero_usage {
                0
            } else {
                10
            }
        };
        let response_json = if let Some(ref handler) = self.embeddings_raw_handler {
            handler(body)
        } else {
            let embedding: Vec<f64> = vec![0.0; 384];
            serde_json::json!({
                "id": format!("emb-{}", self.generate_id()),
                "object": "list",
                "data": [{
                    "object": "embedding",
                    "embedding": embedding,
                    "index": 0
                }],
                "model": "mock-embedding-model",
                "usage": {
                    "prompt_tokens": tokens,
                    "total_tokens": tokens
                }
            })
        };
        let bytes = serde_json::to_vec(&response_json)
            .map_err(|e| EmbeddingError::RequestFailed(e.to_string()))?;
        Ok(bytes::Bytes::from(bytes))
    }

    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError> {
        self.record_tracing("privacy_classify_raw");
        self.pass_operation_gate().await;
        self.record_body(
            "privacy_classify_raw",
            serde_json::from_slice(&body).unwrap_or_default(),
        );
        if let Some(handler) = &self.privacy_classify_handler {
            return handler(body);
        }
        if let Some(outcome) = self.config.lock().await.privacy_classify_override.clone() {
            return match outcome {
                PrivacyClassifyOverride::Body(json) => serde_json::to_vec(&json)
                    .map(bytes::Bytes::from)
                    .map_err(|e| PrivacyClassifyError::RequestFailed(e.to_string())),
                PrivacyClassifyOverride::HttpError {
                    status_code,
                    message,
                } => Err(PrivacyClassifyError::from_upstream_status(
                    status_code,
                    None,
                    message,
                )),
                PrivacyClassifyOverride::Overloaded { retry_after_secs } => {
                    Err(PrivacyClassifyError::Overloaded { retry_after_secs })
                }
            };
        }

        // Echo the requested model so round-trip assertions in tests are meaningful.
        let parsed: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        let model = parsed
            .get("model")
            .and_then(|m| m.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| "mock-privacy-filter".to_string());

        // Materialize the inputs into a Vec<String> regardless of whether the
        // caller sent a single string or an array. We mirror the privacy-
        // filter contract here so the auto_redact pipeline can be exercised
        // without a live PII model.
        let inputs: Vec<String> = match parsed.get("input") {
            Some(serde_json::Value::String(s)) => vec![s.clone()],
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect(),
            _ => Vec::new(),
        };

        // Per-item usage matches the original mock contract (10 tokens) so
        // tests asserting on billing math don't have to track input length.
        // Only the `spans` field is computed from the input.
        let data: Vec<serde_json::Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let spans = detect_simple_pii_spans(text);
                serde_json::json!({
                    "index": i,
                    "spans": spans,
                    "usage": {"input_tokens": 10}
                })
            })
            .collect();

        let response_json = serde_json::json!({
            "model": model,
            "data": data,
        });
        let bytes = serde_json::to_vec(&response_json)
            .map_err(|e| PrivacyClassifyError::RequestFailed(e.to_string()))?;
        Ok(bytes::Bytes::from(bytes))
    }

    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        self.record_tracing("get_signature");
        let signing_algo = signing_algo.unwrap_or_else(|| "ecdsa".to_string());
        if let Some(script) = &self.signature_script {
            if let Some(error) = script.fail(script.pooled.get(signing_algo.as_str())).await {
                return Err(error);
            }
        }
        self.plain_signature(chat_id, Some(signing_algo)).await
    }

    fn chat_signature_backend_index(&self, _chat_id: &str) -> Option<u64> {
        self.signature_script
            .as_ref()
            .and_then(|script| script.backend_index)
    }

    async fn get_signatures_on_new_connection(
        &self,
        chat_id: &str,
        signing_algos: &[&'static str],
        backend_index: u64,
        deadline: tokio::time::Instant,
        results: crate::SignatureResults,
    ) {
        // One "connection" for the batch; each fetch has the deadline on its own.
        futures_util::future::join_all(signing_algos.iter().map(|algo| {
            let results = &results;
            async move {
                let result = match &self.signature_script {
                    None => Err(CompletionError::InvalidResponse(
                        "not supported".to_string(),
                    )),
                    Some(script) => {
                        script
                            .new_connection_fetches
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((algo.to_string(), backend_index));
                        let fetch = async {
                            match script.fail(script.new_connection.get(algo)).await {
                                Some(error) => Err(error),
                                None => self.plain_signature(chat_id, Some(algo.to_string())).await,
                            }
                        };
                        tokio::time::timeout_at(deadline, fetch)
                            .await
                            .unwrap_or_else(|_| {
                                Err(CompletionError::Timeout {
                                    operation: "signature fetch".into(),
                                    timeout_seconds: 0,
                                })
                            })
                    }
                };
                let _ = results.send((*algo, result));
            }
        }))
        .await;
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        _nonce: Option<String>,
        _signing_address: Option<String>,
        _include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        if let Ok(mut algos) = self.attestation_signing_algos.lock() {
            algos.push(signing_algo.clone());
        }
        if self
            .fail_attestation
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(AttestationError::FetchError(
                "Mock attestation failure (simulating blocked backend)".to_string(),
            ));
        }
        if let Some(error) = &self.attestation_error {
            return Err(error.clone());
        }
        // Same check as inference-proxy: only the exact lowercase names pass.
        if !matches!(signing_algo.as_deref(), None | Some("ecdsa" | "ed25519")) {
            return Err(AttestationError::FetchError(
                "HTTP 400 Bad Request: Invalid signing algorithm. Must be 'ed25519' or 'ecdsa'"
                    .to_string(),
            ));
        }
        let mut report = serde_json::Map::new();
        report.insert("model".to_string(), serde_json::Value::String(model));
        report.insert(
            "attestation".to_string(),
            serde_json::Value::String("mock-attestation".to_string()),
        );

        // Include signing_public_key for encryption tests
        // ECDSA: 128 hex chars (64 bytes) - uncompressed point (x and y coordinates, 32 bytes each)
        // Ed25519: 64 hex chars (32 bytes) - public key bytes
        let mock_signing_public_key = match signing_algo.as_deref() {
            Some("ecdsa") => "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            Some("ed25519") => "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
            _ => "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", // default to ecdsa format (128 hex chars)
        };
        report.insert(
            "signing_public_key".to_string(),
            serde_json::Value::String(mock_signing_public_key.to_string()),
        );

        Ok(report)
    }

    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        if let Some(handler) = &self.attestation_reports_handler {
            return handler(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await;
        }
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

    async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        _request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        self.record_tracing("audio_transcription");
        // Test hook: when set, return the injected error (e.g. a provider
        // HttpError) so tests can exercise the error-mapping path.

        // Mock implementation returns simple transcription with mock timing
        let file_size_kb = params.file_bytes.len() / 1024;
        let mock_duration = (file_size_kb as f64) * 0.1; // Assume ~0.1s per KB
        let mock_text = format!("Mock transcription for file: {}", params.filename);
        let verbose_json = params.response_format.as_deref() == Some("verbose_json");
        let wants_word_timestamps = verbose_json
            && params
                .timestamp_granularities
                .as_deref()
                .is_some_and(|granularities| granularities.iter().any(|value| value == "word"));
        let wants_segment_timestamps = verbose_json
            && params
                .timestamp_granularities
                .as_deref()
                .is_none_or(|granularities| granularities.iter().any(|value| value == "segment"));

        let config = self.config.lock().await;
        Ok(AudioTranscriptionResponse {
            text: mock_text.clone(),
            duration: (verbose_json && !config.omit_audio_duration).then_some(mock_duration),
            usage: (!verbose_json && !config.omit_audio_duration)
                .then_some(mock_duration.ceil())
                .map(|seconds| crate::models::AudioTranscriptionUsage {
                    usage_type: Some("duration".to_string()),
                    seconds: Some(seconds),
                }),
            language: params.language.or(Some("en".to_string())),
            segments: wants_segment_timestamps.then(|| {
                vec![TranscriptionSegment {
                    id: 0,
                    seek: 0,
                    start: 0.0,
                    end: mock_duration,
                    text: mock_text,
                    tokens: vec![50364, 15947],
                    temperature: 0.0,
                    avg_logprob: Some(-0.5),
                    compression_ratio: Some(1.0),
                    no_speech_prob: Some(0.0),
                }]
            }),
            words: wants_word_timestamps.then(|| {
                vec![
                    TranscriptionWord {
                        word: "Mock".to_string(),
                        start: 0.0,
                        end: 0.5,
                    },
                    TranscriptionWord {
                        word: "transcription".to_string(),
                        start: 0.5,
                        end: 1.5,
                    },
                ]
            }),
            id: None,
        })
    }
}

impl MockProvider {
    /// Count tokens in content (handles serde_json::Value)
    fn count_tokens_in_content(content: &serde_json::Value) -> i32 {
        match content {
            serde_json::Value::String(s) => s.split_whitespace().count() as i32,
            serde_json::Value::Array(parts) => {
                // Sum token counts from text parts
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .map(|t| t.split_whitespace().count() as i32)
                    .sum()
            }
            _ => 0,
        }
    }
}
