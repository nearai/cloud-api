//! Chat Completions over OpenAI's Responses API.
//!
//! Every chat request bound for an OpenAI host (`api.openai.com` or Azure
//! OpenAI, see [`is_openai_source`]) is sent to `{base_url}/responses` as a
//! stateless request (`store: false`), streaming or not, with or without
//! tools. The response, or the SSE stream, is translated back to chat format.
//! Other OpenAI-compatible hosts keep using `/chat/completions`.
//!
//! Chat parameters map as follows:
//! - `messages` become `input` items; `tools`, `tool_choice` and
//!   `parallel_tool_calls` keep their meaning; `response_format` and
//!   `verbosity` go under `text`; `reasoning_effort` becomes
//!   `reasoning.effort`; `max_tokens` / `max_completion_tokens` become
//!   `max_output_tokens` (raised to the Responses minimum when lower);
//!   `service_tier` is forwarded and the tier that served the request is
//!   reported back.
//! - Forwarded unchanged when the client sends them, with the same meaning
//!   on Responses: `user`, `safety_identifier`, `prompt_cache_key` and
//!   `prompt_cache_retention`. The typed `user` field set by the service is
//!   not sent upstream.
//! - Dropped because Responses has no equivalent: `frequency_penalty`,
//!   `presence_penalty`, `seed`, `prediction`, and the open-model sampling
//!   knobs (`top_k`, `min_p`, ...). The request still runs, without them.
//! - Rejected with a 400 naming the field: `stop`, `n` other than 1,
//!   `logprobs` / `top_logprobs`, a non-empty `logit_bias`, non-text
//!   `modalities`, `audio`, `web_search_options`, `functions` /
//!   `function_call`, `prompt_cache_options`, the stateful Responses keys
//!   (`previous_response_id`, `conversation`, `background`), non-function
//!   tools, and content parts other than text, image and file.
//! - Any other key is dropped.
//!
//! Text from separate output message items (for example a commentary message
//! followed by the final answer) is joined with a blank line, streaming or
//! not.

use super::{is_openai_source, BackendConfig, OpenAiCompatibleBackend};
use crate::chunk_builder::ChunkContext;
use crate::sse_parser::{BufferedSSEParser, SSEEventParser};
use crate::{
    ChatCompletionParams, ChatCompletionResponse, ChatCompletionResponseChoice,
    ChatCompletionResponseWithBytes, ChatResponseMessage, CompletionError, CompletionTokensDetails,
    FinishReason, FunctionCall, MessageRole, StreamChunk, StreamingResult, TokenUsage, ToolCall,
};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::HashMap;

use super::super::backend::ExternalBackend;

mod request;
use request::build_request;

/// Cap on an upstream error body we read into memory.
const MAX_ERROR_BODY_BYTES: usize = 1024 * 1024;
/// Cap on a non-streaming upstream response body.
const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Put between the text of two separate output message items.
const MESSAGE_SEPARATOR: &str = "\n\n";

/// Whether a chat request for this backend goes through `/responses`.
pub(super) fn routes(config: &BackendConfig) -> bool {
    is_openai_source(&config.base_url)
}

fn bad_request(message: &str) -> CompletionError {
    CompletionError::HttpError {
        status_code: 400,
        message: message.to_string(),
        is_external: false,
    }
}

fn upstream_failure(message: Option<&str>) -> CompletionError {
    CompletionError::HttpError {
        status_code: 502,
        message: message
            .filter(|m| !m.is_empty())
            .unwrap_or("Upstream response failed")
            .to_string(),
        is_external: true,
    }
}

// ---------------------------------------------------------------------------
// Response translation
// ---------------------------------------------------------------------------

fn count(usage: &Value, key: &str) -> Result<Option<i32>, CompletionError> {
    match usage.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|n| i32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| CompletionError::InvalidResponse("invalid usage".to_string())),
    }
}

/// Convert Responses `usage` to chat usage. Invalid counts are an error:
/// billing depends on them.
fn convert_usage(usage: &Value) -> Result<TokenUsage, CompletionError> {
    let missing = || CompletionError::InvalidResponse("missing usage".to_string());
    let prompt = count(usage, "input_tokens")?.ok_or_else(missing)?;
    let completion = count(usage, "output_tokens")?.ok_or_else(missing)?;
    let total = match count(usage, "total_tokens")? {
        Some(total) => total,
        None => prompt.checked_add(completion).ok_or_else(missing)?,
    };
    // Kept whole: billing reads `cached_tokens` and `cache_write_tokens`.
    let input_details = usage
        .get("input_tokens_details")
        .filter(|d| d.is_object())
        .cloned();
    if let Some(details) = &input_details {
        for key in ["cached_tokens", "cache_write_tokens"] {
            count(details, key)?;
        }
    }
    let reasoning = match usage.get("output_tokens_details") {
        Some(details) => count(details, "reasoning_tokens")?,
        None => None,
    };
    Ok(TokenUsage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
        prompt_tokens_details: input_details,
        completion_tokens_details: reasoning.map(|r| CompletionTokensDetails {
            reasoning_tokens: Some(r),
            ..Default::default()
        }),
        reasoning_tokens: None,
    })
}

fn error_message(resp: &Value) -> Option<&str> {
    resp.get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
}

/// Finish reason for a terminal response object.
/// Truncation wins over tool calls: a call cut off by the output limit has
/// incomplete arguments.
fn finish_reason(resp: &Value, saw_tool_call: bool) -> FinishReason {
    if resp.get("status").and_then(Value::as_str) == Some("incomplete") {
        match resp
            .get("incomplete_details")
            .and_then(|d| d.get("reason"))
            .and_then(Value::as_str)
        {
            Some("max_output_tokens" | "reasoning_deadline_exceeded") => {
                return FinishReason::Length
            }
            Some("content_filter") => return FinishReason::ContentFilter,
            _ => {}
        }
    }
    if saw_tool_call {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    }
}

fn finish_reason_str(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::ToolCalls => "tool_calls",
    }
}

fn invalid(message: &str) -> CompletionError {
    CompletionError::InvalidResponse(message.to_string())
}

fn convert_response(resp: &Value) -> Result<ChatCompletionResponse, CompletionError> {
    if matches!(
        resp.get("status").and_then(Value::as_str),
        Some("failed" | "cancelled")
    ) {
        return Err(upstream_failure(error_message(resp)));
    }
    let id = resp
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("missing response id"))?;

    let mut text = String::new();
    let mut refusal = String::new();
    let mut tool_calls = Vec::new();
    for item in resp
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                let mut item_text = String::new();
                for part in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                item_text.push_str(t);
                            }
                        }
                        Some("refusal") => {
                            if let Some(r) = part.get("refusal").and_then(Value::as_str) {
                                refusal.push_str(r);
                            }
                        }
                        _ => {}
                    }
                }
                // Separate message items (commentary, then the answer) are
                // kept apart by a blank line.
                if !item_text.is_empty() {
                    if !text.is_empty() {
                        text.push_str(MESSAGE_SEPARATOR);
                    }
                    text.push_str(&item_text);
                }
            }
            Some("function_call") => {
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("function call is missing call_id"))?;
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("function call is missing name"))?;
                tool_calls.push(ToolCall {
                    id: Some(call_id.to_string()),
                    type_: Some("function".to_string()),
                    function: FunctionCall {
                        name: Some(name.to_string()),
                        arguments: Some(
                            item.get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}")
                                .to_string(),
                        ),
                    },
                    index: None,
                    thought_signature: None,
                });
            }
            _ => {}
        }
    }

    let usage = convert_usage(
        resp.get("usage")
            .filter(|u| u.is_object())
            .ok_or_else(|| invalid("missing usage"))?,
    )?;
    let reason = finish_reason(resp, !tool_calls.is_empty());

    let message = ChatResponseMessage {
        role: MessageRole::Assistant,
        content: (!text.is_empty()).then_some(text),
        refusal: (!refusal.is_empty()).then_some(refusal),
        annotations: None,
        audio: None,
        function_call: None,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        reasoning_content: None,
        reasoning: None,
    };
    Ok(ChatCompletionResponse {
        id: id.to_string(),
        object: "chat.completion".to_string(),
        created: resp.get("created_at").and_then(Value::as_i64).unwrap_or(0),
        model: resp
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        choices: vec![ChatCompletionResponseChoice {
            index: 0,
            message,
            logprobs: None,
            finish_reason: Some(finish_reason_str(&reason).to_string()),
            token_ids: None,
            extra: Default::default(),
        }],
        service_tier: resp
            .get("service_tier")
            .and_then(Value::as_str)
            .map(str::to_string),
        system_fingerprint: None,
        usage,
        prompt_logprobs: None,
        prompt_token_ids: None,
        kv_transfer_params: None,
        extra: Default::default(),
    })
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

/// Per-stream translation state.
#[derive(Default)]
pub(super) struct ResponsesChatState {
    ctx: Option<ChunkContext>,
    /// Responses `output_index` -> chat tool-call index.
    tool_indexes: HashMap<u64, i64>,
    saw_tool_call: bool,
    /// `output_index` of the message item that last streamed text, once any
    /// text was streamed. A delta without `output_index` counts as the same
    /// item.
    text_output_index: Option<Option<u64>>,
}

pub(super) struct ResponsesChatEventParser;

impl ResponsesChatEventParser {
    fn context(state: &ResponsesChatState) -> Result<&ChunkContext, CompletionError> {
        state
            .ctx
            .as_ref()
            .ok_or_else(|| invalid("event before response.created"))
    }
}

impl SSEEventParser for ResponsesChatEventParser {
    type State = ResponsesChatState;

    fn parse_event(
        state: &mut Self::State,
        data: &str,
    ) -> Result<Option<StreamChunk>, CompletionError> {
        if data.trim() == "[DONE]" {
            return Ok(None);
        }
        let event: Value =
            serde_json::from_str(data).map_err(|_| invalid("Failed to parse event"))?;
        let Some(kind) = event.get("type").and_then(Value::as_str) else {
            return Ok(None);
        };
        let chunk = match kind {
            "response.created" => {
                let resp = event.get("response").unwrap_or(&Value::Null);
                let ctx = ChunkContext::new(
                    resp.get("id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("missing response id"))?
                        .to_string(),
                    resp.get("model")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    resp.get("created_at").and_then(Value::as_i64).unwrap_or(0),
                );
                let chunk = ctx.role_chunk();
                state.ctx = Some(ctx);
                chunk
            }
            "response.output_text.delta" => {
                Self::context(state)?;
                let Some(delta) = event
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|d| !d.is_empty())
                else {
                    return Ok(None);
                };
                let output_index = event.get("output_index").and_then(Value::as_u64);
                let new_item = match state.text_output_index {
                    None => false,
                    Some(previous) => {
                        output_index.is_some() && previous.is_some() && previous != output_index
                    }
                };
                if output_index.is_some() || state.text_output_index.is_none() {
                    state.text_output_index = Some(output_index);
                }
                let ctx = Self::context(state)?;
                if new_item {
                    ctx.text_chunk(format!("{MESSAGE_SEPARATOR}{delta}"))
                } else {
                    ctx.text_chunk(delta.to_string())
                }
            }
            "response.refusal.delta" => {
                let ctx = Self::context(state)?;
                let Some(delta) = event
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|d| !d.is_empty())
                else {
                    return Ok(None);
                };
                let mut chunk = ctx.text_chunk(String::new());
                if let Some(d) = chunk.choices.first_mut().and_then(|c| c.delta.as_mut()) {
                    d.content = None;
                    d.extra.insert("refusal".to_string(), json!(delta));
                }
                chunk
            }
            "response.output_item.added" => {
                Self::context(state)?;
                let item = event.get("item").unwrap_or(&Value::Null);
                if item.get("type").and_then(Value::as_str) != Some("function_call") {
                    return Ok(None);
                }
                let output_index = event
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid("missing output_index"))?;
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("function call is missing call_id"))?;
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("function call is missing name"))?;
                let next = i64::try_from(state.tool_indexes.len())
                    .map_err(|_| invalid("too many tool calls"))?;
                let index = *state.tool_indexes.entry(output_index).or_insert(next);
                state.saw_tool_call = true;
                let ctx = Self::context(state)?;
                ctx.tool_call_start_chunk(index, call_id.to_string(), name.to_string())
            }
            "response.function_call_arguments.delta" => {
                let ctx = Self::context(state)?;
                let output_index = event
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid("missing output_index"))?;
                let index = *state
                    .tool_indexes
                    .get(&output_index)
                    .ok_or_else(|| invalid("arguments for unknown function call"))?;
                let delta = event
                    .get("delta")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("missing arguments delta"))?;
                ctx.tool_call_args_chunk(index, delta.to_string())
            }
            "response.completed" | "response.incomplete" => {
                let ctx = Self::context(state)?;
                let resp = event.get("response").unwrap_or(&Value::Null);
                let usage = convert_usage(
                    resp.get("usage")
                        .filter(|u| u.is_object())
                        .ok_or_else(|| invalid("missing usage"))?,
                )?;
                let reason = finish_reason(resp, state.saw_tool_call);
                let mut chunk = ctx.finish_chunk(Some(reason), usage);
                // The tier that served the request, which billing uses.
                chunk.service_tier = resp
                    .get("service_tier")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                chunk
            }
            "response.failed" => {
                let resp = event.get("response").unwrap_or(&Value::Null);
                return Err(upstream_failure(error_message(resp)));
            }
            "error" => {
                return Err(upstream_failure(
                    event.get("message").and_then(Value::as_str),
                ));
            }
            _ => return Ok(None),
        };
        Ok(Some(StreamChunk::Chat(chunk)))
    }
}

type ResponsesChatSseParser<S> = BufferedSSEParser<S, ResponsesChatEventParser, CompletionError>;

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

/// Read up to `cap` bytes of a body. `None` when the cap is exceeded.
async fn collect_capped(
    mut body: crate::responses_raw::ResponsesRawBody,
    cap: usize,
) -> Result<Option<Vec<u8>>, CompletionError> {
    let mut out = Vec::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        if out.len().saturating_add(chunk.len()) > cap {
            return Ok(None);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(Some(out))
}

/// Error for a non-success upstream status. The body is read with a cap and
/// never logged.
async fn http_error(response: crate::responses_raw::ResponsesRawResponse) -> CompletionError {
    let status_code = response.status.as_u16();
    let mut body = response.body;
    let mut bytes = Vec::new();
    while let Some(Ok(chunk)) = body.next().await {
        let room = MAX_ERROR_BODY_BYTES.saturating_sub(bytes.len());
        bytes.extend(chunk.iter().take(room));
        if bytes.len() >= MAX_ERROR_BODY_BYTES {
            break;
        }
    }
    CompletionError::HttpError {
        status_code,
        message: crate::extract_error_message(&String::from_utf8_lossy(&bytes)),
        is_external: true,
    }
}

pub(super) async fn chat_completion(
    backend: &OpenAiCompatibleBackend,
    config: &BackendConfig,
    model: &str,
    params: ChatCompletionParams,
) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
    let body = build_request(&params, false)?;
    let response = backend.responses_raw(config, model, body).await?;
    if !response.status.is_success() {
        return Err(http_error(response).await);
    }
    let bytes = collect_capped(response.body, MAX_RESPONSE_BYTES)
        .await?
        .ok_or_else(|| invalid("response too large"))?;
    let parsed: Value = serde_json::from_slice(&bytes)
        .map_err(|_| CompletionError::CompletionError("Failed to parse response".to_string()))?;
    let response = convert_response(&parsed)?;
    let raw_bytes = serde_json::to_vec(&response).map_err(|_| {
        CompletionError::CompletionError("Failed to serialize response".to_string())
    })?;
    Ok(ChatCompletionResponseWithBytes {
        response,
        raw_bytes,
        serving: crate::ServingProvider::EXTERNAL,
    })
}

pub(super) async fn chat_completion_stream(
    backend: &OpenAiCompatibleBackend,
    config: &BackendConfig,
    model: &str,
    params: ChatCompletionParams,
) -> Result<StreamingResult, CompletionError> {
    let body = build_request(&params, true)?;
    let response = backend.responses_raw(config, model, body).await?;
    if !response.status.is_success() {
        return Err(http_error(response).await);
    }
    // The raw bytes are Responses events, not chat SSE, so the parser keeps
    // `passthrough_raw()` off and the route layer re-serializes the chunks.
    let parser: ResponsesChatSseParser<_> =
        BufferedSSEParser::new(response.body, ResponsesChatState::default());
    Ok(Box::pin(parser))
}

#[cfg(test)]
#[path = "chat_via_responses_tests.rs"]
mod tests;
