//! Chat Completions request translation to a stateless Responses body.

use super::bad_request;
use crate::{ChatCompletionParams, CompletionError, MessageRole, ToolChoice};
use serde_json::{json, Map, Value};

/// Smallest `max_output_tokens` the Responses API accepts.
const MIN_OUTPUT_TOKENS: i64 = 16;

/// Keys of `extra` forwarded unchanged: Responses accepts them with the same
/// meaning as Chat Completions.
const FORWARDED_EXTRA_KEYS: &[&str] = &[
    "user",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
];

/// Keys of `extra` rejected with a 400:
/// - `previous_response_id`, `conversation` and `background` would make the
///   request stateful; chat requests stay stateless.
/// - `prompt_cache_options` selects a 12-hour cache write, whose rate cannot be
///   billed from chat usage.
/// - The others have no Responses equivalent that keeps their meaning.
const REJECTED_EXTRA_KEYS: &[&str] = &[
    "audio",
    "web_search_options",
    "functions",
    "function_call",
    "prompt_cache_options",
    "previous_response_id",
    "conversation",
    "background",
];

/// Keys of `extra` translated or validated below rather than forwarded.
const TRANSLATED_EXTRA_KEYS: &[&str] = &[
    "reasoning_effort",
    "reasoning",
    "verbosity",
    "response_format",
    "logprobs",
    "top_logprobs",
    "modalities",
    "logit_bias",
    "parallel_tool_calls",
    "tools",
    "tool_choice",
];

fn convert_part(part: &Value) -> Result<Value, CompletionError> {
    const UNSUPPORTED: &str = "unsupported content part type for this model";
    let obj = part.as_object().ok_or_else(|| bad_request(UNSUPPORTED))?;
    match obj.get("type").and_then(Value::as_str) {
        Some("text") => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| bad_request("invalid text content part"))?;
            Ok(json!({"type": "input_text", "text": text}))
        }
        Some("image_url") => {
            let (url, nested_detail) = match obj.get("image_url") {
                Some(Value::String(url)) => (url.as_str(), None),
                Some(Value::Object(image)) => (
                    image
                        .get("url")
                        .and_then(Value::as_str)
                        .ok_or_else(|| bad_request("invalid image content part"))?,
                    image.get("detail").and_then(Value::as_str),
                ),
                _ => return Err(bad_request("invalid image content part")),
            };
            // The API layer keeps `detail` beside `image_url`; raw OpenAI
            // requests nest it inside.
            let detail = obj.get("detail").and_then(Value::as_str).or(nested_detail);
            Ok(json!({
                "type": "input_image",
                "image_url": url,
                "detail": detail.unwrap_or("auto"),
            }))
        }
        Some("file") => {
            // The API layer sends `{"type":"file","file_id":..}`; raw OpenAI
            // requests nest the fields in a `file` object.
            let file = match obj.get("file") {
                Some(Value::Object(file)) => file,
                None => obj,
                Some(_) => return Err(bad_request("invalid file content part")),
            };
            let mut out = Map::new();
            out.insert("type".to_string(), json!("input_file"));
            for key in ["file_data", "file_id", "filename"] {
                if let Some(value) = file.get(key).filter(|v| !v.is_null()) {
                    out.insert(key.to_string(), value.clone());
                }
            }
            if out.len() == 1 {
                return Err(bad_request("invalid file content part"));
            }
            Ok(Value::Object(out))
        }
        _ => Err(bad_request(UNSUPPORTED)),
    }
}

/// Convert chat content (string or parts array) to Responses input content.
fn convert_content(content: Option<&Value>) -> Result<Value, CompletionError> {
    match content {
        None | Some(Value::Null) => Ok(Value::String(String::new())),
        Some(Value::String(text)) => Ok(Value::String(text.clone())),
        Some(Value::Array(parts)) => Ok(Value::Array(
            parts
                .iter()
                .map(convert_part)
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Some(_) => Err(bad_request("invalid message content")),
    }
}

/// Assistant text as a plain string; non-text parts are rejected.
fn assistant_text(content: Option<&Value>) -> Result<String, CompletionError> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(bad_request(
                        "unsupported assistant content part type for this model",
                    ));
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                }
            }
            Ok(out)
        }
        Some(_) => Err(bad_request("invalid message content")),
    }
}

fn convert_messages(params: &ChatCompletionParams) -> Result<Vec<Value>, CompletionError> {
    let mut input = Vec::with_capacity(params.messages.len());
    for message in &params.messages {
        match message.role {
            MessageRole::System | MessageRole::User => {
                let role = if message.role == MessageRole::System {
                    "system"
                } else {
                    "user"
                };
                input.push(json!({
                    "role": role,
                    "content": convert_content(message.content.as_ref())?,
                }));
            }
            MessageRole::Assistant => {
                let text = assistant_text(message.content.as_ref())?;
                if !text.is_empty() {
                    input.push(json!({"role": "assistant", "content": text}));
                }
                for call in message.tool_calls.iter().flatten() {
                    let call_id = call
                        .id
                        .as_deref()
                        .ok_or_else(|| bad_request("tool call is missing an id"))?;
                    let name = call
                        .function
                        .name
                        .as_deref()
                        .ok_or_else(|| bad_request("tool call is missing a function name"))?;
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": call.function.arguments.as_deref().unwrap_or("{}"),
                    }));
                }
            }
            MessageRole::Tool => {
                let call_id = message
                    .tool_call_id
                    .as_deref()
                    .ok_or_else(|| bad_request("tool message is missing tool_call_id"))?;
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": convert_content(message.content.as_ref())?,
                }));
            }
        }
    }
    Ok(input)
}

fn convert_tools(params: &ChatCompletionParams) -> Result<Vec<Value>, CompletionError> {
    let mut tools = Vec::new();
    for tool in params.tools.iter().flatten() {
        if tool.type_ != "function" {
            return Err(bad_request("unsupported tool type for this model"));
        }
        // Responses defaults `strict` to true and Chat Completions to false;
        // keep the chat meaning unless the client asked for strict explicitly.
        let strict = tool.function.strict.unwrap_or(false);
        let mut out = Map::new();
        out.insert("type".to_string(), json!("function"));
        out.insert("name".to_string(), json!(tool.function.name));
        if let Some(description) = &tool.function.description {
            out.insert("description".to_string(), json!(description));
        }
        out.insert("parameters".to_string(), tool.function.parameters.clone());
        out.insert("strict".to_string(), json!(strict));
        tools.push(Value::Object(out));
    }
    Ok(tools)
}

/// Convert a raw chat `tools` array that the service left in `extra` because
/// it did not parse as typed tools (for example a function without
/// `parameters`). Only function tools are accepted.
fn convert_raw_tools(raw: &Value) -> Result<Vec<Value>, CompletionError> {
    const UNSUPPORTED: &str = "unsupported tool type for this model";
    let tools = raw.as_array().ok_or_else(|| bad_request(UNSUPPORTED))?;
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(bad_request(UNSUPPORTED));
        }
        let function = tool
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| bad_request("invalid function tool"))?;
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bad_request("invalid function tool"))?;
        let mut converted = Map::new();
        converted.insert("type".to_string(), json!("function"));
        converted.insert("name".to_string(), json!(name));
        if let Some(description) = function.get("description").and_then(Value::as_str) {
            converted.insert("description".to_string(), json!(description));
        }
        // Chat allows omitting `parameters` for a function with no arguments.
        let parameters = function
            .get("parameters")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        converted.insert("parameters".to_string(), parameters);
        let strict = function
            .get("strict")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        converted.insert("strict".to_string(), json!(strict));
        out.push(Value::Object(converted));
    }
    Ok(out)
}

fn convert_response_format(format: &Value) -> Result<Value, CompletionError> {
    const INVALID: &str = "unsupported response_format for this model";
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(json!({"type": "text"})),
        Some("json_object") => Ok(json!({"type": "json_object"})),
        Some("json_schema") => {
            let schema = format
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| bad_request(INVALID))?;
            let name = schema
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad_request(INVALID))?;
            let body = schema.get("schema").ok_or_else(|| bad_request(INVALID))?;
            let mut out = Map::new();
            out.insert("type".to_string(), json!("json_schema"));
            out.insert("name".to_string(), json!(name));
            out.insert("schema".to_string(), body.clone());
            for key in ["strict", "description"] {
                if let Some(value) = schema.get(key).filter(|v| !v.is_null()) {
                    out.insert(key.to_string(), value.clone());
                }
            }
            Ok(Value::Object(out))
        }
        _ => Err(bad_request(INVALID)),
    }
}

/// Apply `f` to a top-level object field of the request body, creating (or
/// replacing a non-object value with) an empty object first.
fn with_object_field(
    body: &mut Map<String, Value>,
    key: &str,
    f: impl FnOnce(&mut Map<String, Value>),
) {
    let slot = body
        .entry(key.to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !slot.is_object() {
        *slot = Value::Object(Map::new());
    }
    if let Value::Object(map) = slot {
        f(map);
    }
}

fn unsupported(field: &str) -> CompletionError {
    bad_request(&format!("{field} is not supported for this model"))
}

/// Reject chat parameters that have no Responses equivalent.
fn reject_unsupported(params: &ChatCompletionParams) -> Result<(), CompletionError> {
    if !matches!(params.n, None | Some(1)) {
        return Err(unsupported("n other than 1"));
    }
    if params.stop.as_ref().is_some_and(|s| !s.is_empty()) {
        return Err(unsupported("stop"));
    }
    // The chat route leaves these in `extra`; internal callers use the typed
    // fields. Check both.
    let extra = |key: &str| params.extra.get(key).filter(|v| !v.is_null());
    if params.logprobs == Some(true)
        || params.top_logprobs.is_some()
        || extra("logprobs").is_some_and(|v| v != &Value::Bool(false))
        || extra("top_logprobs").is_some()
    {
        return Err(unsupported("logprobs"));
    }
    if params.logit_bias.as_ref().is_some_and(|b| !b.is_empty())
        || extra("logit_bias").is_some_and(|v| !v.as_object().is_some_and(Map::is_empty))
    {
        return Err(unsupported("logit_bias"));
    }
    let text_only = |modalities: &[Value]| modalities == [json!("text")];
    if params
        .modalities
        .as_ref()
        .is_some_and(|m| m.len() != 1 || m.first().map(String::as_str) != Some("text"))
        || extra("modalities").is_some_and(|v| !v.as_array().is_some_and(|m| text_only(m)))
    {
        return Err(unsupported("modalities"));
    }
    if let Some(key) = REJECTED_EXTRA_KEYS.iter().find(|key| extra(key).is_some()) {
        return Err(unsupported(key));
    }
    // A `tool_choice` the service could not parse stays in `extra`
    // (chat-shaped `allowed_tools` or `custom` choices).
    if extra("tool_choice").is_some() {
        return Err(bad_request("unsupported tool_choice for this model"));
    }
    Ok(())
}

/// Translate chat params to a stateless Responses request body (without `model`).
pub(super) fn build_request(
    params: &ChatCompletionParams,
    stream: bool,
) -> Result<Value, CompletionError> {
    reject_unsupported(params)?;

    let mut body = Map::new();

    // Forward only keys with the same meaning on Responses; the typed fields
    // below overwrite any collision, so `store`, `input`, etc. cannot be set
    // through `extra`.
    let mut dropped = 0usize;
    for (key, value) in &params.extra {
        if FORWARDED_EXTRA_KEYS.contains(&key.as_str()) {
            if !value.is_null() {
                body.insert(key.clone(), value.clone());
            }
        } else if !TRANSLATED_EXTRA_KEYS.contains(&key.as_str()) {
            dropped += 1;
        }
    }
    if dropped > 0 {
        tracing::debug!(dropped, "Dropped chat params with no Responses equivalent");
    }

    body.insert("input".to_string(), Value::Array(convert_messages(params)?));
    body.insert("store".to_string(), json!(false));
    body.insert("stream".to_string(), json!(stream));

    let mut tools = convert_tools(params)?;
    if tools.is_empty() {
        if let Some(raw) = params.extra.get("tools").filter(|v| !v.is_null()) {
            tools = convert_raw_tools(raw)?;
        }
    }
    if !tools.is_empty() {
        body.insert("tools".to_string(), Value::Array(tools));
        match &params.tool_choice {
            Some(ToolChoice::String(choice)) => {
                body.insert("tool_choice".to_string(), json!(choice));
            }
            Some(ToolChoice::Function { function, .. }) => {
                body.insert(
                    "tool_choice".to_string(),
                    json!({"type": "function", "name": function.name}),
                );
            }
            None => {}
        }
        let parallel = params.parallel_tool_calls.map(Value::Bool).or_else(|| {
            params
                .extra
                .get("parallel_tool_calls")
                .filter(|v| v.is_boolean())
                .cloned()
        });
        if let Some(parallel) = parallel {
            body.insert("parallel_tool_calls".to_string(), parallel);
        }
    }
    if let Some(temperature) = params.temperature {
        body.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = params.top_p {
        body.insert("top_p".to_string(), json!(top_p));
    }
    if let Some(max) = params.max_completion_tokens.or(params.max_tokens) {
        body.insert(
            "max_output_tokens".to_string(),
            json!(max.max(MIN_OUTPUT_TOKENS)),
        );
    }
    if let Some(tier) = &params.service_tier {
        let tier = serde_json::to_value(tier).map_err(|_| bad_request("invalid service_tier"))?;
        body.insert("service_tier".to_string(), tier);
    }

    // `reasoning.effort` wins over `reasoning_effort`. Other fields of a
    // `reasoning` object are not forwarded.
    let effort = match params.extra.get("reasoning") {
        None | Some(Value::Null) => None,
        Some(Value::Object(reasoning)) => match reasoning.get("effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(effort)) => Some(effort.clone()),
            Some(_) => return Err(bad_request("invalid reasoning")),
        },
        Some(_) => return Err(bad_request("invalid reasoning")),
    };
    let effort = match (effort, params.extra.get("reasoning_effort")) {
        (Some(effort), _) => Some(effort),
        (None, None | Some(Value::Null)) => None,
        (None, Some(Value::String(effort))) => Some(effort.clone()),
        (None, Some(_)) => return Err(bad_request("invalid reasoning_effort")),
    };
    if let Some(effort) = effort {
        body.insert("reasoning".to_string(), json!({ "effort": effort }));
    }
    match params.extra.get("verbosity") {
        None | Some(Value::Null) => {}
        Some(Value::String(verbosity)) => with_object_field(&mut body, "text", |t| {
            t.insert("verbosity".to_string(), json!(verbosity));
        }),
        Some(_) => return Err(bad_request("invalid verbosity")),
    }
    if let Some(format) = params.extra.get("response_format").filter(|v| !v.is_null()) {
        let format = convert_response_format(format)?;
        with_object_field(&mut body, "text", |t| {
            t.insert("format".to_string(), format);
        });
    }

    let body = Value::Object(body);
    // Defence in depth: the body must stay stateless (`previous_response_id`,
    // `conversation`, `background`).
    if !crate::responses_raw::is_stateless(&body) {
        return Err(bad_request(
            "stateful Responses parameters are not supported on chat completions",
        ));
    }
    Ok(body)
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
