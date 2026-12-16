//! Gemini format converter
//!
//! Converts Google Gemini API format to OpenAI-compatible format.
//! This module handles:
//! - Request conversion (OpenAI → Gemini)
//! - Response/event parsing (Gemini → OpenAI)
//! - Tool call support

use crate::{
    chunk_builder::ChunkContext, models::CompletionTokensDetails, ChatMessage, CompletionError,
    FunctionCall, MessageRole, SSEEventParser, StreamChunk, TokenUsage, ToolCall, ToolDefinition,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

// =============================================================================
// Gemini Request Types
// =============================================================================

/// Gemini part format - can contain text or function call
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeminiPart {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<GeminiFunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_response: Option<GeminiFunctionResponse>,
    /// Inline image (or other binary) data, base64-encoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<GeminiInlineData>,
    /// Reference to remote media by URI (Gemini fetches it itself).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_data: Option<GeminiFileData>,
    /// Thought signature for Gemini 3 models - required for tool calls to work correctly
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// Inline base64 media payload for a Gemini part (`inlineData`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiInlineData {
    pub mime_type: String,
    /// Exact base64 payload, forwarded verbatim (no re-encoding).
    pub data: String,
}

/// Remote media reference for a Gemini part (`fileData`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFileData {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    pub file_uri: String,
}

impl GeminiPart {
    pub fn text(s: String) -> Self {
        Self {
            text: Some(s),
            function_call: None,
            function_response: None,
            inline_data: None,
            file_data: None,
            thought_signature: None,
        }
    }

    pub fn inline_image(mime_type: String, data: String) -> Self {
        Self {
            text: None,
            function_call: None,
            function_response: None,
            inline_data: Some(GeminiInlineData { mime_type, data }),
            file_data: None,
            thought_signature: None,
        }
    }

    pub fn file_image(mime_type: Option<String>, file_uri: String) -> Self {
        Self {
            text: None,
            function_call: None,
            function_response: None,
            inline_data: None,
            file_data: Some(GeminiFileData {
                mime_type,
                file_uri,
            }),
            thought_signature: None,
        }
    }

    pub fn function_response(name: String, response: serde_json::Value) -> Self {
        Self {
            text: None,
            function_call: None,
            function_response: Some(GeminiFunctionResponse { name, response }),
            inline_data: None,
            file_data: None,
            thought_signature: None,
        }
    }

    pub fn function_call_with_signature(
        name: String,
        args: serde_json::Value,
        thought_signature: Option<String>,
    ) -> Self {
        Self {
            text: None,
            function_call: Some(GeminiFunctionCall { name, args }),
            function_response: None,
            inline_data: None,
            file_data: None,
            thought_signature,
        }
    }
}

/// Function call in Gemini response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiFunctionCall {
    pub name: String,
    pub args: serde_json::Value,
}

/// Function response for tool results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiFunctionResponse {
    pub name: String,
    pub response: serde_json::Value,
}

/// Gemini content format
///
/// Both `role` and `parts` are marked `#[serde(default)]` because Google's
/// `generateContent` response may omit either field when no usable output
/// was produced (typically when `finishReason` is `MAX_TOKENS`, `SAFETY`, or
/// `RECITATION`). Defaulting to empty values lets the parser succeed and the
/// downstream code treat it as an empty completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiContent {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub parts: Vec<GeminiPart>,
}

/// Gemini system instruction
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiSystemInstruction {
    pub parts: Vec<GeminiPart>,
}

/// Gemini generation config
#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    /// Deterministic-sampling seed. Gemini's native API supports this via
    /// `generationConfig.seed`; OpenAI clients send the OpenAI-standard `seed`
    /// (nearai/cloud-api #669).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// Structured-output MIME type. `"application/json"` enables Gemini's JSON
    /// mode (raw JSON, no markdown fences) for `response_format: json_object`
    /// and `json_schema` (nearai/cloud-api #668).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    /// Structured-output schema, translated from a non-strict OpenAI
    /// `json_schema` and sanitized to Gemini's OpenAPI 3.0 subset
    /// (nearai/cloud-api #668). Lossy: keywords Gemini's OpenAPI subset rejects
    /// (`additionalProperties`, `$ref`, `$defs`, `oneOf`, ...) are dropped.
    ///
    /// Mutually exclusive with `response_json_schema`: Gemini rejects a request
    /// that sets both. We only ever populate one of the two.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<serde_json::Value>,
    /// Structured-output schema sent as **standard JSON Schema**, used for
    /// strict requests (`response_format.json_schema.strict == true`). Unlike
    /// `response_schema`, this preserves constraints the client asked for —
    /// `additionalProperties: false`, `$ref`, `$defs`, `oneOf` — so we don't
    /// silently weaken a strict schema (nearai/cloud-api #720 review).
    ///
    /// Gemini's REST API expects `responseJsonSchema` and treats it as mutually
    /// exclusive with `responseSchema`; it must be paired with
    /// `responseMimeType: application/json`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_json_schema: Option<serde_json::Value>,
}

/// Gemini function declaration (tool definition)
#[derive(Debug, Clone, Serialize)]
pub struct GeminiFunctionDeclaration {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: serde_json::Value,
}

/// Gemini tools wrapper
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiTools {
    pub function_declarations: Vec<GeminiFunctionDeclaration>,
}

/// Gemini request format
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRequest {
    pub contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<GeminiSystemInstruction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GeminiGenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<GeminiTools>>,
}

// =============================================================================
// Gemini Response Types
// =============================================================================

/// Gemini response candidate
///
/// `content` is `Option` because Google omits the field entirely on some
/// terminal-only responses (e.g. safety-blocked candidates that return only
/// `finishReason`). Consumers must treat a missing `content` the same as a
/// content with empty `parts`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiCandidate {
    #[serde(default)]
    pub content: Option<GeminiContent>,
    pub finish_reason: Option<String>,
}

/// Gemini usage metadata
///
/// Google's `totalTokenCount` is the sum of four separately reported counts:
/// `promptTokenCount`, `toolUsePromptTokenCount`, `candidatesTokenCount` and
/// `thoughtsTokenCount`. We read the parts and rebuild the total from them
/// (see `to_token_usage`), so `totalTokenCount` itself is not parsed.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeminiUsageMetadata {
    /// Prompt size, including the cached part (`cached_content_token_count`).
    #[serde(default)]
    pub prompt_token_count: i32,
    /// Visible output only. Thinking is reported in `thoughts_token_count`.
    #[serde(default)]
    pub candidates_token_count: i32,
    /// Thinking tokens. Google bills them at the output rate, on top of
    /// `candidates_token_count`. Absent on models that do not think.
    #[serde(default)]
    pub thoughts_token_count: i32,
    /// Prompt tokens served from Google's cache (explicit or implicit). A
    /// subset of `prompt_token_count`, not an addition to it.
    #[serde(default)]
    pub cached_content_token_count: i32,
    /// Input tokens Google's built-in tools (search, code execution, URL
    /// context) feed back to the model. Reported outside `prompt_token_count`
    /// and billed as input. This backend only sends function declarations, so
    /// the field is absent today.
    #[serde(default)]
    pub tool_use_prompt_token_count: i32,
}

impl GeminiUsageMetadata {
    /// Convert to the OpenAI-shaped usage that billing reads.
    ///
    /// - `prompt_tokens` = prompt + tool-use prompt
    /// - `completion_tokens` = candidates + thoughts
    /// - `total_tokens` = `prompt_tokens` + `completion_tokens`, which equals
    ///   Google's `totalTokenCount`
    ///
    /// Thinking is also exposed as `completion_tokens_details.reasoning_tokens`
    /// and cache hits as `prompt_tokens_details.cached_tokens`; both are
    /// omitted when zero. A negative count is treated as zero.
    pub fn to_token_usage(&self) -> TokenUsage {
        let thoughts = self.thoughts_token_count.max(0);
        let cached = self.cached_content_token_count.max(0);
        let prompt_tokens = self
            .prompt_token_count
            .max(0)
            .saturating_add(self.tool_use_prompt_token_count.max(0));
        let completion_tokens = self.candidates_token_count.max(0).saturating_add(thoughts);

        TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: (cached > 0)
                .then(|| serde_json::json!({ "cached_tokens": cached })),
            completion_tokens_details: (thoughts > 0).then(|| CompletionTokensDetails {
                reasoning_tokens: Some(thoughts),
                ..Default::default()
            }),
            reasoning_tokens: None,
        }
    }
}

/// Gemini response format
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiResponse {
    pub candidates: Vec<GeminiCandidate>,
    /// `None` when the event carried no `usageMetadata`, which is not the
    /// same as zero usage.
    #[serde(default)]
    pub usage_metadata: Option<GeminiUsageMetadata>,
}

// =============================================================================
// Conversion Functions
// =============================================================================

/// Infer an image MIME type from a remote URL's path extension.
///
/// Gemini's `fileData` requires a `mimeType` for media references; a bare URL
/// carries none, so we derive it from the file extension. Returns `None` when
/// the extension is missing or unrecognised, so the caller can skip the part
/// instead of emitting a `fileData` that Gemini would reject.
///
/// Query strings and fragments are stripped before inspecting the extension
/// (e.g. `https://host/cat.jpg?sig=abc#frag` → `jpg`). Matching is
/// case-insensitive.
fn mime_type_from_url(url: &str) -> Option<String> {
    // Trim query (`?`) and fragment (`#`) so they don't pollute the extension.
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let ext = path.rsplit('.').next()?.to_ascii_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "heic" => "image/heic",
        "heif" => "image/heif",
        _ => return None,
    };
    Some(mime.to_string())
}

/// Convert OpenAI messages to Gemini format
pub fn convert_messages(
    messages: &[ChatMessage],
) -> (Option<GeminiSystemInstruction>, Vec<GeminiContent>) {
    use crate::non_attested::external::content::{
        parse_content, text_from_content as extract_content, ContentPart,
    };

    let mut system_instruction = None;
    let mut contents = Vec::new();
    let mut tool_names = std::collections::HashMap::new();
    let mut tool_response_parts = Vec::new();

    let mut messages = messages.iter().peekable();
    while let Some(msg) = messages.next() {
        match msg.role {
            MessageRole::System => {
                if let Some(content) = &msg.content {
                    system_instruction = Some(GeminiSystemInstruction {
                        parts: vec![GeminiPart::text(extract_content(content))],
                    });
                }
            }
            MessageRole::User => {
                // User messages may be multimodal (text + image parts). Emit
                // native Gemini parts so images are sent as `inlineData`/
                // `fileData`, not flattened into a JSON text blob (issue #640).
                let content_parts = msg.content.as_ref().map(parse_content).unwrap_or_default();

                let mut parts = Vec::with_capacity(content_parts.len());
                for part in content_parts {
                    match part {
                        ContentPart::Text(text) => {
                            if !text.is_empty() {
                                parts.push(GeminiPart::text(text));
                            }
                        }
                        ContentPart::ImageBase64 { media_type, data } => {
                            parts.push(GeminiPart::inline_image(media_type, data));
                        }
                        ContentPart::ImageUrl { url } => {
                            // Gemini's `fileData` accepts a public HTTPS URI and
                            // fetches the bytes itself, but it *requires* a
                            // `mimeType` — an empty/omitted `fileData.mimeType`
                            // is rejected upstream with 400 "empty mimeType
                            // parameter in fileData". cloud-api does not pre-fetch
                            // remote images (Gemini is an external passthrough to
                            // Google's API with no engine in the loop, see #606),
                            // so we infer the MIME type from the URL path
                            // extension. If we cannot determine a supported image
                            // type, we skip the part rather than emit a broken
                            // `fileData` that would fail the whole request.
                            // Remote-URL image support is provider-dependent and
                            // not guaranteed; base64 data URIs (the common,
                            // advertised case) go through `inlineData` above.
                            match mime_type_from_url(&url) {
                                Some(mime_type) => {
                                    parts.push(GeminiPart::file_image(Some(mime_type), url));
                                }
                                None => {
                                    tracing::warn!(
                                        "skipping Gemini image: cannot infer mimeType from \
                                         remote URL extension (fileData requires a mimeType)"
                                    );
                                }
                            }
                        }
                    }
                }
                // Preserve prior behaviour for empty/text-only content: at least
                // one (possibly empty) text part.
                if parts.is_empty() {
                    parts.push(GeminiPart::text(String::new()));
                }

                contents.push(GeminiContent {
                    role: "user".to_string(),
                    parts,
                });
            }
            MessageRole::Assistant => {
                // Check if this message has tool calls
                if let Some(tool_calls) = &msg.tool_calls {
                    let mut parts = Vec::new();

                    // Add text content if present
                    if let Some(content) = &msg.content {
                        let text = extract_content(content);
                        if !text.is_empty() {
                            parts.push(GeminiPart::text(text));
                        }
                    }

                    // Add function calls with thought_signature for Gemini 3 models
                    for tc in tool_calls {
                        if let Some(name) = &tc.function.name {
                            if let Some(id) = tc.id.as_deref() {
                                tool_names.insert(id, name.as_str());
                            }
                            let args: serde_json::Value = tc
                                .function
                                .arguments
                                .as_ref()
                                .and_then(|a| serde_json::from_str(a).ok())
                                .unwrap_or(serde_json::Value::Object(Default::default()));

                            parts.push(GeminiPart::function_call_with_signature(
                                name.clone(),
                                args,
                                tc.thought_signature.clone(),
                            ));
                        }
                    }

                    contents.push(GeminiContent {
                        role: "model".to_string(),
                        parts,
                    });
                } else {
                    // Regular text message
                    contents.push(GeminiContent {
                        role: "model".to_string(),
                        parts: vec![GeminiPart::text(
                            msg.content
                                .as_ref()
                                .map(&extract_content)
                                .unwrap_or_default(),
                        )],
                    });
                }
            }
            MessageRole::Tool => {
                // Tool results go as function responses
                let content = msg
                    .content
                    .as_ref()
                    .map(&extract_content)
                    .unwrap_or_default();

                // Try to parse as JSON object, otherwise wrap as {"result": content}.
                // Gemini requires functionResponse.response to be a JSON object (Struct),
                // not a string or other primitive value. It interprets structured $ref
                // fields as media-part references, so preserve results containing them
                // as the original text instead (including JSON Schema references).
                let response: serde_json::Value = serde_json::from_str(&content)
                    .ok()
                    .filter(|v: &serde_json::Value| v.is_object() && !contains_ref_key(v))
                    .unwrap_or_else(|| serde_json::json!({"result": content}));

                // Chat tool results normally identify the function by its call ID.
                let call_name = msg
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| tool_names.get(id).copied());
                let name = msg.name.as_deref().or(call_name).unwrap_or("function");

                tool_response_parts.push(GeminiPart::function_response(name.to_owned(), response));
                // Gemini expects parallel function responses together in one user turn.
                if messages
                    .peek()
                    .is_none_or(|next| next.role != MessageRole::Tool)
                {
                    contents.push(GeminiContent {
                        role: "user".to_string(),
                        parts: std::mem::take(&mut tool_response_parts),
                    });
                }
            }
        }
    }

    (system_instruction, contents)
}

fn contains_ref_key(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(object) => {
            object.contains_key("$ref") || object.values().any(contains_ref_key)
        }
        serde_json::Value::Array(array) => array.iter().any(contains_ref_key),
        _ => false,
    }
}

/// JSON Schema keywords that Gemini's OpenAPI subset does not accept.
///
/// Gemini rejects requests containing these with 400 "Unknown name 'X'". The
/// list is conservative — only keywords known to produce hard rejects when
/// present in `function_declarations[*].parameters`. See:
/// https://ai.google.dev/api/caching#Schema
///
/// Notably `additionalProperties` is rejected even though it is valid OpenAPI;
/// Gemini's subset omits it entirely. Schema generators (TypeBox, zod,
/// pydantic) emit it by default, so OpenAI-compatible clients routing through
/// us would otherwise fail every tool-using request.
// Note: `not` is intentionally omitted. Gemini's schema reference suggests it
// may be accepted in some forms, and stripping it would silently change the
// caller's intended semantics (negation vs no constraint). If a request with
// `not` is rejected by Gemini in practice, add it here.
//
// TODO(follow-up): stripping `$ref` and `$defs` silently degrades
// pydantic-style schemas with nested models to untyped objects (the model loses
// all argument type signal for referenced fields). A future enhancement could
// inline `$defs`/`$ref` before stripping to preserve fidelity.
//
// TODO(follow-up): `{"const": X}` could be rewritten to `{"enum": [X]}` rather
// than stripped — Gemini accepts `enum`, preserving the original constraint.
const GEMINI_UNSUPPORTED_SCHEMA_KEYS: &[&str] = &[
    // OpenAPI / JSON Schema validation keywords Gemini does not implement
    // (alphabetized within group)
    "additionalProperties",
    "const",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "dependencies",
    "dependentRequired",
    "dependentSchemas",
    "else",
    "examples",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "if",
    "patternProperties",
    "propertyNames",
    "readOnly",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
    "writeOnly",
    // JSON Schema meta-keywords (alphabetized within group)
    "$anchor",
    "$comment",
    "$defs",
    "$dynamicAnchor",
    "$dynamicRef",
    "$id",
    "$ref",
    "$schema",
    "$vocabulary",
    "definitions",
];

/// Strip unsupported schema keywords and normalize JSON Schema type arrays.
///
/// Only descend through schema-valued keywords. Values of `default`, `example`,
/// and `enum` are instance data, even when they contain keys such as `type`.
///
/// Special case: keys inside `properties` (and equivalent maps like `$defs`,
/// `definitions`, `patternProperties`, `dependentSchemas`) are **user-defined
/// parameter names**, not schema keywords. A tool can legitimately have a
/// parameter named `const` or `examples`. We must NOT strip those keys — we
/// only descend into their *values* (which are sub-schemas). Without this,
/// `{"properties": {"const": {"type": "string"}}}` would lose the `const`
/// parameter entirely. Reported by gemini-code-assist on PR #610.
fn sanitize_schema_for_gemini(value: &mut serde_json::Value) {
    visit_gemini_schema_nodes(value, |map| {
        for key in GEMINI_UNSUPPORTED_SCHEMA_KEYS {
            map.remove(*key);
        }
        normalize_gemini_type_array(map);
    });
    // Finish every type intersection before introducing Gemini's nullable
    // representation; the intersection helpers operate on explicit types.
    visit_gemini_schema_nodes(value, compact_gemini_nullable_union);
}

fn visit_gemini_schema_nodes(
    value: &mut serde_json::Value,
    transform: fn(&mut serde_json::Map<String, serde_json::Value>),
) {
    // Maps whose keys are user-defined names (not schema keywords). For these,
    // we only sanitize the values, never the key set.
    //
    // The sanitizer removes the other four maps after visiting their children.
    // Keep their user-name protection if Gemini starts supporting them later.
    const USER_NAMED_KEY_MAPS: &[&str] = &[
        "properties",
        "$defs",
        "definitions",
        "patternProperties",
        "dependentSchemas",
    ];

    match value {
        serde_json::Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if USER_NAMED_KEY_MAPS.contains(&k.as_str()) {
                    // The map's keys are parameter names; only recurse into values.
                    if let Some(inner) = v.as_object_mut() {
                        for inner_v in inner.values_mut() {
                            visit_gemini_schema_nodes(inner_v, transform);
                        }
                    }
                } else if matches!(
                    k.as_str(),
                    "items" | "prefixItems" | "anyOf" | "oneOf" | "allOf" | "not"
                ) {
                    // Add new schema-valued keywords here, never instance data.
                    visit_gemini_schema_nodes(v, transform);
                }
            }
            transform(map);
        }
        serde_json::Value::Array(arr) => {
            for v in arr.iter_mut() {
                visit_gemini_schema_nodes(v, transform);
            }
        }
        _ => {}
    }
}

/// Keep type-specific fields such as properties and items on a typed node.
/// Only fold unconstrained T/null alternatives; richer unions stay explicit.
fn compact_gemini_nullable_union(map: &mut serde_json::Map<String, serde_json::Value>) {
    if map.contains_key("type") {
        return;
    }
    let Some(branches) = map.get("anyOf").and_then(serde_json::Value::as_array) else {
        return;
    };
    if branches.len() != 2
        || !branches.iter().all(|branch| {
            branch.as_object().is_some_and(|branch| {
                branch.len() == 1
                    && branch
                        .get("type")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|kind| JSON_SCHEMA_TYPES.contains(&kind))
            })
        })
    {
        return;
    }
    let kind = match (branches[0]["type"].as_str(), branches[1]["type"].as_str()) {
        (Some("null"), Some(kind)) | (Some(kind), Some("null")) if kind != "null" => {
            kind.to_string()
        }
        _ => return,
    };
    let nullable = if let Some(values) = map.get("enum") {
        // A string enum excluding null must not gain null as a valid value.
        // Other enum forms have separate Gemini compatibility limitations;
        // preserve them instead of dropping or coercing their values here.
        if kind != "string"
            || !values.as_array().is_some_and(|values| {
                !values.is_empty() && values.iter().all(serde_json::Value::is_string)
            })
        {
            return;
        }
        false
    } else {
        true
    };
    map.remove("anyOf");
    map.insert("type".to_string(), serde_json::Value::String(kind));
    if nullable {
        map.insert("nullable".to_string(), serde_json::Value::Bool(true));
    } else {
        map.remove("nullable");
    }
}

const JSON_SCHEMA_TYPES: &[&str] = &[
    "string", "number", "integer", "boolean", "object", "array", "null",
];

fn normalize_gemini_type_array(map: &mut serde_json::Map<String, serde_json::Value>) {
    let Some(types) = map.get("type").and_then(serde_json::Value::as_array) else {
        return;
    };
    // Leave malformed schemas for upstream validation; never turn an invalid
    // type constraint into an unconstrained schema.
    if types.is_empty()
        || types.iter().enumerate().any(|(index, value)| {
            !value
                .as_str()
                .is_some_and(|name| JSON_SCHEMA_TYPES.contains(&name))
                || types[..index].contains(value)
        })
    {
        return;
    }
    let types = types.clone();
    if types.len() == 1 {
        map.insert("type".to_string(), types[0].clone());
        return;
    }

    if let Some(any_of) = map.get_mut("anyOf") {
        let Some(branches) = any_of.as_array_mut() else {
            return;
        };
        if !branches.iter().all(can_constrain_gemini_schema_type) {
            return;
        }
        // `type` and an existing `anyOf` are an intersection. Push the type
        // constraint into its branches instead of overwriting the alternatives
        // or cloning their subtrees once per type (exponential when nested).
        branches.retain_mut(|branch| constrain_gemini_schema_type(branch, &types));
        if branches.is_empty() {
            // An empty repeated protobuf field may be treated as absent. Keep
            // the rejected type array instead of emitting an unconstrained
            // Gemini schema for an impossible intersection.
            return;
        }
    } else {
        map.insert("anyOf".to_string(), gemini_type_alternatives(&types));
    }
    map.remove("type");
}

fn gemini_type_alternatives(types: &[serde_json::Value]) -> serde_json::Value {
    serde_json::Value::Array(
        types
            .iter()
            .map(|kind| serde_json::json!({"type": kind}))
            .collect(),
    )
}

/// Only distribute over object schemas with supported scalar types. Boolean
/// schemas and malformed alternatives are already unsupported by Gemini's
/// Schema message; preserve them along with the original type array.
fn can_constrain_gemini_schema_type(schema: &serde_json::Value) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    if map.get("type").is_some_and(|value| {
        !value
            .as_str()
            .is_some_and(|name| JSON_SCHEMA_TYPES.contains(&name))
    }) {
        return false;
    }
    map.get("anyOf").is_none_or(|value| {
        value
            .as_array()
            .is_some_and(|branches| branches.iter().all(can_constrain_gemini_schema_type))
    })
}

/// Intersect an already-sanitized schema with the allowed types. False means
/// the branch accepts no values and can be removed from its parent's anyOf.
fn constrain_gemini_schema_type(
    schema: &mut serde_json::Value,
    types: &[serde_json::Value],
) -> bool {
    let map = schema.as_object_mut().expect("object schema checked above");
    if let Some(kind) = map.get("type").and_then(serde_json::Value::as_str) {
        if types.iter().any(|allowed| allowed == kind)
            || (kind == "integer" && types.iter().any(|allowed| allowed == "number"))
        {
            return true;
        }
        if kind == "number" && types.iter().any(|allowed| allowed == "integer") {
            map.insert("type".to_string(), serde_json::json!("integer"));
            return true;
        }
        return false;
    }
    if let Some(branches) = map
        .get_mut("anyOf")
        .and_then(serde_json::Value::as_array_mut)
    {
        branches.retain_mut(|branch| constrain_gemini_schema_type(branch, types));
        return !branches.is_empty();
    }
    map.insert("anyOf".to_string(), gemini_type_alternatives(types));
    true
}

/// Outcome of translating an OpenAI `response_format` into Gemini's
/// structured-output `generationConfig` fields.
///
/// `response_schema` and `response_json_schema` are mutually exclusive — at most
/// one is ever `Some`, because Gemini rejects a request that sets both.
#[derive(Debug, Default, PartialEq)]
pub struct GeminiResponseFormat {
    /// `generationConfig.responseMimeType`.
    pub mime_type: Option<String>,
    /// `generationConfig.responseSchema` (lossy OpenAPI-subset schema; used for
    /// non-strict `json_schema`).
    pub schema: Option<serde_json::Value>,
    /// `generationConfig.responseJsonSchema` (lossless standard JSON Schema;
    /// used for strict `json_schema`).
    pub json_schema: Option<serde_json::Value>,
}

/// Translate an OpenAI `response_format` value into Gemini's structured-output
/// `generationConfig` fields (nearai/cloud-api #668, #720).
///
/// - `{"type": "json_object"}` → `responseMimeType = application/json` only, so
///   Gemini emits raw JSON instead of markdown-fenced text.
/// - `{"type": "json_schema", "json_schema": {"strict": true, "schema": {...}}}`
///   → `responseMimeType = application/json` + `responseJsonSchema = <original
///   schema, unmodified>`. We use Gemini's standard-JSON-Schema field so strict
///   constraints the client asked for — `additionalProperties: false`, `$ref`,
///   `$defs`, `oneOf` — are preserved and actually enforced, rather than being
///   silently dropped (the concern Pierre raised on PR #720).
/// - `{"type": "json_schema", ...}` without `strict: true` → `responseMimeType =
///   application/json` + `responseSchema = <sanitized schema>`. This is the
///   best-effort, OpenAPI-3.0-subset path: keywords Gemini's `responseSchema`
///   rejects are stripped via `sanitize_schema_for_gemini`. Acceptable here
///   because the caller did not request strict enforcement.
/// - anything else (including `{"type": "text"}`) → all `None`.
///
/// `responseSchema` and `responseJsonSchema` are mutually exclusive in Gemini's
/// API, so this never returns both.
pub fn response_format_to_gemini(response_format: &serde_json::Value) -> GeminiResponseFormat {
    let Some(type_) = response_format.get("type").and_then(|v| v.as_str()) else {
        return GeminiResponseFormat::default();
    };

    match type_ {
        "json_object" => GeminiResponseFormat {
            mime_type: Some("application/json".to_string()),
            ..Default::default()
        },
        "json_schema" => {
            let json_schema = response_format.get("json_schema");
            let Some(schema) = json_schema.and_then(|js| js.get("schema")).cloned() else {
                // `json_schema` requested but no schema body: fall back to plain
                // JSON mode rather than emitting an empty/invalid schema.
                return GeminiResponseFormat {
                    mime_type: Some("application/json".to_string()),
                    ..Default::default()
                };
            };

            let strict = json_schema
                .and_then(|js| js.get("strict"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);

            if strict {
                // Strict: preserve the ORIGINAL schema verbatim via Gemini's
                // standard-JSON-Schema field so constraints are enforced.
                GeminiResponseFormat {
                    mime_type: Some("application/json".to_string()),
                    json_schema: Some(schema),
                    ..Default::default()
                }
            } else {
                // Non-strict: best-effort via the OpenAPI-subset field.
                let mut sanitized = schema;
                sanitize_schema_for_gemini(&mut sanitized);
                GeminiResponseFormat {
                    mime_type: Some("application/json".to_string()),
                    schema: Some(sanitized),
                    ..Default::default()
                }
            }
        }
        _ => GeminiResponseFormat::default(),
    }
}

/// Convert OpenAI tools to Gemini format.
///
/// Sanitizes each tool's `parameters` JSON Schema by stripping keywords that
/// Gemini's OpenAPI subset does not support (see `sanitize_schema_for_gemini`).
/// Without this, schemas containing `additionalProperties` and similar
/// keywords cause Gemini to reject the request with 400 "Unknown name".
pub fn convert_tools(tools: &[ToolDefinition]) -> Vec<GeminiTools> {
    let declarations: Vec<GeminiFunctionDeclaration> = tools
        .iter()
        .map(|tool| {
            let mut parameters = tool.function.parameters.clone();
            sanitize_schema_for_gemini(&mut parameters);
            GeminiFunctionDeclaration {
                name: tool.function.name.clone(),
                description: tool.function.description.clone(),
                parameters,
            }
        })
        .collect();

    if declarations.is_empty() {
        vec![]
    } else {
        vec![GeminiTools {
            function_declarations: declarations,
        }]
    }
}

/// Map Gemini's finishReason to OpenAI-compatible finish_reason
pub fn map_finish_reason(finish_reason: Option<&String>) -> Option<crate::FinishReason> {
    finish_reason.map(|r| match r.as_str() {
        "STOP" => crate::FinishReason::Stop,
        "MAX_TOKENS" => crate::FinishReason::Length,
        "SAFETY" => crate::FinishReason::ContentFilter,
        _ => crate::FinishReason::Stop,
    })
}

/// Map Gemini's finishReason to string (for non-streaming)
pub fn map_finish_reason_string(finish_reason: Option<&String>) -> Option<String> {
    finish_reason.map(|r| match r.as_str() {
        "STOP" => "stop".to_string(),
        "MAX_TOKENS" => "length".to_string(),
        "SAFETY" => "content_filter".to_string(),
        _ => "stop".to_string(),
    })
}

/// Extract text and tool calls from Gemini response parts
pub fn extract_response_content(parts: &[GeminiPart]) -> (Option<String>, Option<Vec<ToolCall>>) {
    let text: String = parts.iter().filter_map(|p| p.text.as_deref()).collect();

    let tool_calls: Vec<ToolCall> = parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            p.function_call.as_ref().map(|fc| ToolCall {
                id: Some(format!("call_{}", Uuid::new_v4())),
                type_: Some("function".to_string()),
                function: FunctionCall {
                    name: Some(fc.name.clone()),
                    arguments: Some(serde_json::to_string(&fc.args).unwrap_or_default()),
                },
                index: Some(i as i64),
                // Capture thought signature from Gemini 3 models (required for tool calls)
                thought_signature: p.thought_signature.clone(),
            })
        })
        .collect();

    let text_option = if text.is_empty() { None } else { Some(text) };
    let tool_calls_option = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };

    (text_option, tool_calls_option)
}

// =============================================================================
// Streaming Parser
// =============================================================================

/// Parser state for Gemini streaming
pub struct GeminiParserState {
    pub model: String,
    pub request_id: String,
    pub created: i64,
    pub chunk_index: i64,
    next_tool_index: i64,
    /// Usage from the latest event that reported it. Gemini restates
    /// cumulative counts, so the last report is the total for the request.
    pub usage: TokenUsage,
}

impl GeminiParserState {
    pub fn new(model: String) -> Self {
        Self {
            model,
            request_id: format!("gemini-{}", Uuid::new_v4()),
            created: jiff::Timestamp::now().as_second(),
            chunk_index: 0,
            next_tool_index: 0,
            usage: TokenUsage::default(),
        }
    }

    fn chunk_context(&self) -> ChunkContext {
        ChunkContext::new(self.request_id.clone(), self.model.clone(), self.created)
    }
}

/// Gemini event parser
pub struct GeminiEventParser;

impl SSEEventParser for GeminiEventParser {
    type State = GeminiParserState;

    fn parse_event(
        state: &mut Self::State,
        data: &str,
    ) -> Result<Option<StreamChunk>, CompletionError> {
        let response: GeminiResponse = serde_json::from_str(data)
            .map_err(|_| CompletionError::InvalidResponse("Failed to parse event".to_string()))?;

        if response.candidates.is_empty() {
            return Ok(None);
        }

        let candidate = &response.candidates[0];
        let ctx = state.chunk_context();

        // Update token counts. An event without `usageMetadata` keeps the last
        // reported counts; resetting them would bill the request as 0 tokens.
        if let Some(usage_metadata) = &response.usage_metadata {
            state.usage = usage_metadata.to_token_usage();
        }

        let is_first = state.chunk_index == 0;
        state.chunk_index += 1;

        // Extract text and function calls from parts. `content` may be absent
        // entirely (e.g. safety-blocked candidates); treat it as empty parts.
        let parts: &[GeminiPart] = candidate
            .content
            .as_ref()
            .map_or(&[], |c| c.parts.as_slice());
        let (text, mut tool_calls) = extract_response_content(parts);
        // Gemini emits complete calls, possibly in separate events of the same choice.
        for call in tool_calls.iter_mut().flatten() {
            call.index = Some(state.next_tool_index);
            state.next_tool_index += 1;
        }
        let finish_reason = match candidate.finish_reason.as_deref() {
            Some("STOP") if state.next_tool_index > 0 => Some(crate::FinishReason::ToolCalls),
            _ => map_finish_reason(candidate.finish_reason.as_ref()),
        };

        // Build the chunk using the context
        let chunk = if let Some(calls) = tool_calls {
            ctx.tool_calls_chunk(calls, finish_reason, Some(state.usage.clone()))
        } else if is_first {
            // First chunk with role and possibly text
            let mut chunk = ctx.role_chunk();
            if let Some(ref t) = text {
                if let Some(delta) = chunk.choices.get_mut(0).and_then(|c| c.delta.as_mut()) {
                    delta.content = Some(t.clone());
                }
            }
            chunk.choices[0].finish_reason = finish_reason;
            chunk.usage = Some(state.usage.clone());
            chunk
        } else if let Some(t) = text {
            // Subsequent text chunk
            let mut chunk = ctx.text_chunk(t);
            chunk.choices[0].finish_reason = finish_reason;
            chunk.usage = Some(state.usage.clone());
            chunk
        } else {
            // Empty chunk with just finish reason
            ctx.finish_chunk(finish_reason, state.usage.clone())
        };

        Ok(Some(StreamChunk::Chat(chunk)))
    }

    fn handles_raw_json() -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thought_signature_roundtrip_through_compatible_tool_calls() {
        let parts: Vec<GeminiPart> = serde_json::from_value(serde_json::json!([
            {"functionCall": {"name": "read", "args": {"path": "."}},
             "thoughtSignature": "opaque+/signature=="},
            {"functionCall": {"name": "list", "args": {"path": "src"}}}
        ]))
        .unwrap();
        let (_, calls) = extract_response_content(&parts);
        let calls = calls.unwrap();
        let complete = serde_json::to_value(&calls).unwrap();
        let chunk = ChunkContext::new("test".into(), "gemini".into(), 0).tool_calls_chunk(
            calls,
            Some(crate::FinishReason::ToolCalls),
            None,
        );
        let stream = serde_json::to_value(chunk).unwrap();
        for mut wire_calls in [
            complete,
            stream["choices"][0]["delta"]["tool_calls"].clone(),
        ] {
            assert_eq!(
                wire_calls[0]["extra_content"]["google"]["thought_signature"],
                "opaque+/signature=="
            );
            assert_eq!(wire_calls[0]["thought_signature"], "opaque+/signature==");
            assert!(wire_calls[1].get("extra_content").is_none());
            assert!(wire_calls[1].get("thought_signature").is_none());
            // The SDK only replays the nested format, not our legacy field.
            for call in wire_calls.as_array_mut().unwrap() {
                call.as_object_mut().unwrap().remove("thought_signature");
            }
            let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
                {"role":"assistant","tool_calls":wire_calls},
                {"role":"tool","tool_call_id":wire_calls[0]["id"],"content":"first result"},
                {"role":"tool","tool_call_id":wire_calls[1]["id"],"content":"second result"},
                {"role":"user","content":"Continue."}
            ]))
            .unwrap();
            let (_, contents) = convert_messages(&messages);
            let replay = serde_json::to_value(&contents).unwrap();
            assert_eq!(
                replay[0]["parts"][0]["thoughtSignature"],
                "opaque+/signature=="
            );
            assert!(replay[0]["parts"][1].get("thoughtSignature").is_none());
            assert_eq!(replay[0]["parts"][0]["functionCall"]["name"], "read");
            assert_eq!(replay[1]["parts"][0]["functionResponse"]["name"], "read");
            assert_eq!(replay[1]["parts"][1]["functionResponse"]["name"], "list");
            assert_eq!(
                replay[2],
                serde_json::json!({"role":"user","parts":[{"text":"Continue."}]})
            );
        }
    }

    #[test]
    fn test_tool_results_with_refs_preserve_original_text() {
        let cases = [
            "{\n  \"$ref\": \"#/$defs/Config\", \"$defs\": {\"Config\": {\"type\": \"object\"}}\n}",
            r##"{"schema":{"$ref":"#/$defs/Config"},"other":42}"##,
            r##"{"schemas":[{"nested":[{"$ref":"#/$defs/Config"}]}]}"##,
            r##"[{"$ref":"#/$defs/Config"}]"##,
        ];
        for content in cases {
            let response = serialized_tool_response(content);
            assert_eq!(response["name"], "get_config");
            assert_eq!(response["response"], serde_json::json!({"result": content}));
        }
    }

    #[test]
    fn test_tool_results_without_refs_keep_existing_format() {
        for content in [
            r#"{"temperature":20,"details":{"units":"C"}}"#,
            r#"{"text":"literal $ref and #/$defs/Config","$defs":{"Config":{}}}"#,
        ] {
            assert_eq!(
                serialized_tool_response(content)["response"],
                serde_json::from_str::<serde_json::Value>(content).unwrap()
            );
        }
        for content in ["plain text", "42", "null", "[1,2]", "{invalid json"] {
            assert_eq!(
                serialized_tool_response(content)["response"],
                serde_json::json!({"result": content})
            );
        }
    }

    fn serialized_tool_response(content: &str) -> serde_json::Value {
        let messages = vec![ChatMessage {
            reasoning_content: None,
            role: MessageRole::Tool,
            content: Some(serde_json::json!(content)),
            name: Some("get_config".to_string()),
            tool_call_id: Some("call_config".to_string()),
            tool_calls: None,
        }];
        let (_, contents) = convert_messages(&messages);
        let wire = serde_json::to_value(&contents).unwrap();
        wire[0]["parts"][0]["functionResponse"].clone()
    }

    #[test]
    fn test_convert_messages_with_system() {
        let messages = vec![
            ChatMessage {
                reasoning_content: None,
                role: MessageRole::System,
                content: Some(serde_json::Value::String("Be helpful".to_string())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                reasoning_content: None,
                role: MessageRole::User,
                content: Some(serde_json::Value::String("Hello".to_string())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];

        let (system, contents) = convert_messages(&messages);

        assert!(system.is_some());
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0].role, "user");
    }

    /// Real minimal 1x1 solid-red PNG, base64-encoded (issue #640 guard).
    const RED_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAD\
        UlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    #[test]
    fn test_convert_messages_image_preserves_base64_and_mime() {
        let payload: String = RED_PNG_B64.split_whitespace().collect();
        let data_uri = format!("data:image/png;base64,{payload}");

        let messages = vec![ChatMessage {
            reasoning_content: None,
            role: MessageRole::User,
            content: Some(serde_json::json!([
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": data_uri}}
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        let (_system, contents) = convert_messages(&messages);
        assert_eq!(contents.len(), 1);
        let parts = &contents[0].parts;
        assert_eq!(parts.len(), 2, "expected text + inlineData parts");

        assert_eq!(parts[0].text.as_deref(), Some("Describe this image."));
        let inline = parts[1]
            .inline_data
            .as_ref()
            .expect("expected inlineData image part, not a flattened text blob");
        assert_eq!(inline.mime_type, "image/png");
        assert_eq!(
            inline.data, payload,
            "base64 payload must be byte-identical"
        );

        // Serialize and check Gemini camelCase wire shape + exact bytes survive.
        let json = serde_json::to_string(&contents[0]).unwrap();
        assert!(
            json.contains(&payload),
            "serialized request lost the base64 payload"
        );
        assert!(json.contains("\"inlineData\""));
        assert!(json.contains("\"mimeType\":\"image/png\""));
    }

    #[test]
    fn test_convert_messages_image_url_uses_file_data_with_mime_type() {
        // Remote image URL with a recognisable extension: must emit `fileData`
        // WITH an inferred `mimeType`. Gemini rejects a `fileData` whose
        // `mimeType` is empty/omitted with 400 "empty mimeType parameter in
        // fileData", so the serialized request must always carry it (#719).
        let messages = vec![ChatMessage {
            reasoning_content: None,
            role: MessageRole::User,
            content: Some(serde_json::json!([
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        let (_system, contents) = convert_messages(&messages);
        let file = contents[0].parts[0]
            .file_data
            .as_ref()
            .expect("expected fileData for remote URL");
        assert_eq!(file.file_uri, "https://example.com/cat.jpg");
        assert_eq!(
            file.mime_type.as_deref(),
            Some("image/jpeg"),
            "fileData must carry an inferred mimeType"
        );

        // Serialization guard: the camelCase `mimeType` must be present in the
        // wire body. A regression to `file_image(None, ..)` would drop it.
        let json = serde_json::to_string(&contents[0]).unwrap();
        assert!(
            json.contains("\"fileData\""),
            "expected fileData on the wire"
        );
        assert!(
            json.contains("\"mimeType\":\"image/jpeg\""),
            "serialized fileData is missing the required mimeType; got: {json}"
        );
    }

    #[test]
    fn test_convert_messages_image_url_infers_mime_from_various_extensions() {
        // Extension → mimeType inference, including query-string stripping and
        // case-insensitivity.
        let cases = [
            ("https://example.com/a.png", "image/png"),
            ("https://example.com/a.JPEG", "image/jpeg"),
            ("https://example.com/a.webp", "image/webp"),
            ("https://example.com/a.gif", "image/gif"),
            (
                "https://cdn.example.com/img/cat.jpg?sig=abc&x=1#frag",
                "image/jpeg",
            ),
        ];
        for (url, expected) in cases {
            let messages = vec![ChatMessage {
                reasoning_content: None,
                role: MessageRole::User,
                content: Some(serde_json::json!([
                    {"type": "image_url", "image_url": {"url": url}}
                ])),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }];
            let (_system, contents) = convert_messages(&messages);
            let file = contents[0].parts[0]
                .file_data
                .as_ref()
                .unwrap_or_else(|| panic!("expected fileData for {url}"));
            assert_eq!(
                file.mime_type.as_deref(),
                Some(expected),
                "wrong mimeType inferred for {url}"
            );
        }
    }

    #[test]
    fn test_convert_messages_image_url_unknown_extension_is_skipped() {
        // No / unknown extension → we cannot infer a mimeType, so we skip the
        // image part rather than emit a `fileData` lacking `mimeType` (which
        // Gemini rejects, breaking the *entire* request). Text is preserved.
        let messages = vec![ChatMessage {
            reasoning_content: None,
            role: MessageRole::User,
            content: Some(serde_json::json!([
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/file.bin"}}
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        let (_system, contents) = convert_messages(&messages);
        assert_eq!(contents.len(), 1);
        let parts = &contents[0].parts;
        // Only the text part survives; both unknown-extension images dropped.
        assert_eq!(parts.len(), 1, "unknown-extension images must be skipped");
        assert_eq!(parts[0].text.as_deref(), Some("look at this"));
        assert!(parts.iter().all(|p| p.file_data.is_none()));

        // And crucially: the serialized request never contains a `fileData`
        // without a `mimeType`.
        let json = serde_json::to_string(&contents[0]).unwrap();
        assert!(
            !json.contains("\"fileData\""),
            "must not emit fileData when mimeType is unknown; got: {json}"
        );
    }

    #[test]
    fn test_convert_tools() {
        let tools = vec![ToolDefinition {
            type_: "function".to_string(),
            function: crate::FunctionDefinition {
                strict: None,
                name: "web_search".to_string(),
                description: Some("Search the web".to_string()),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    }
                }),
            },
        }];

        let gemini_tools = convert_tools(&tools);

        assert_eq!(gemini_tools.len(), 1);
        assert_eq!(gemini_tools[0].function_declarations.len(), 1);
        assert_eq!(gemini_tools[0].function_declarations[0].name, "web_search");
    }

    #[test]
    fn test_sanitize_schema_strips_top_level_unsupported_keys() {
        // Schema generators like TypeBox/zod emit `additionalProperties: false`
        // at the root by default. Gemini rejects this. Reproduces the original
        // bug report from pi-coding-agent's `edit` tool.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"}
            },
            "required": ["path"],
            "additionalProperties": false,
            "$schema": "http://json-schema.org/draft-07/schema#"
        });
        sanitize_schema_for_gemini(&mut schema);
        let obj = schema.as_object().unwrap();
        assert!(!obj.contains_key("additionalProperties"));
        assert!(!obj.contains_key("$schema"));
        assert!(obj.contains_key("type"));
        assert!(obj.contains_key("properties"));
        assert!(obj.contains_key("required"));
    }

    #[test]
    fn test_sanitize_schema_strips_nested_unsupported_keys() {
        // Reproduces the exact path Gemini complained about:
        //   tools[0].function_declarations[2].parameters.properties[1].value.items
        // `additionalProperties` lives both at the root AND inside an array's
        // `items` schema. Both must be removed.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"}
                        },
                        "required": ["oldText", "newText"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["edits"],
            "additionalProperties": false
        });
        sanitize_schema_for_gemini(&mut schema);
        // Recursively assert no `additionalProperties` survives anywhere
        fn assert_no_unsupported(v: &serde_json::Value) {
            match v {
                serde_json::Value::Object(map) => {
                    for key in GEMINI_UNSUPPORTED_SCHEMA_KEYS {
                        assert!(
                            !map.contains_key(*key),
                            "unsupported key '{}' survived sanitization",
                            key
                        );
                    }
                    for v in map.values() {
                        assert_no_unsupported(v);
                    }
                }
                serde_json::Value::Array(arr) => {
                    for v in arr {
                        assert_no_unsupported(v);
                    }
                }
                _ => {}
            }
        }
        assert_no_unsupported(&schema);

        // And verify the structural keys are still there
        let edits = &schema["properties"]["edits"];
        assert_eq!(edits["type"], "array");
        let items = &edits["items"];
        assert_eq!(items["type"], "object");
        assert!(items["properties"]["oldText"].is_object());
    }

    #[test]
    fn test_sanitize_schema_handles_anyof_oneof_arrays() {
        // Schema generators sometimes wrap fields in anyOf/oneOf; ensure we
        // recurse into array siblings of `properties` correctly.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [
                        {"type": "string", "const": "a"},
                        {"type": "object", "additionalProperties": false}
                    ]
                }
            }
        });
        sanitize_schema_for_gemini(&mut schema);
        let any_of = &schema["properties"]["value"]["anyOf"];
        assert!(any_of.is_array());
        // `const` removed from first variant
        assert!(!any_of[0].as_object().unwrap().contains_key("const"));
        // `additionalProperties` removed from second variant
        assert!(!any_of[1]
            .as_object()
            .unwrap()
            .contains_key("additionalProperties"));
    }

    #[test]
    fn test_sanitize_schema_does_not_strip_parameter_names_matching_keywords() {
        // Regression: if a tool's `properties` map has a key that happens to
        // match an unsupported schema keyword (e.g. a parameter literally named
        // `const` or `examples`), the sanitizer must NOT remove it — those are
        // parameter names, not schema keywords. Reported by gemini-code-assist
        // on PR #610.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "const": { "type": "string", "description": "A parameter literally named const" },
                "examples": { "type": "array", "items": {"type": "string"} },
                "if": { "type": "boolean" },
                "normal_param": { "type": "string" }
            },
            "required": ["const", "examples", "if", "normal_param"]
        });
        sanitize_schema_for_gemini(&mut schema);
        let props = schema["properties"].as_object().unwrap();
        assert!(
            props.contains_key("const"),
            "parameter named 'const' was incorrectly stripped from properties"
        );
        assert!(
            props.contains_key("examples"),
            "parameter named 'examples' was incorrectly stripped from properties"
        );
        assert!(
            props.contains_key("if"),
            "parameter named 'if' was incorrectly stripped from properties"
        );
        assert!(props.contains_key("normal_param"));
        // required[] entries are strings, never recursed into — always preserved
        let required = schema["required"].as_array().unwrap();
        assert_eq!(required.len(), 4);
    }

    #[test]
    fn test_sanitize_schema_preserves_parameter_names_nested_deeply() {
        // The user-named-key protection must apply at every level of nesting,
        // not just at the outermost `properties`. Verifies that a parameter
        // named `if` nested two levels deep inside another object parameter
        // survives sanitization.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "outer_param": {
                    "type": "object",
                    "properties": {
                        "if": { "type": "string" },
                        "const": { "type": "boolean" }
                    },
                    "required": ["if"]
                }
            }
        });
        sanitize_schema_for_gemini(&mut schema);
        let inner_props = schema["properties"]["outer_param"]["properties"]
            .as_object()
            .unwrap();
        assert!(
            inner_props.contains_key("if"),
            "deeply-nested parameter 'if' was incorrectly stripped"
        );
        assert!(
            inner_props.contains_key("const"),
            "deeply-nested parameter 'const' was incorrectly stripped"
        );
    }

    #[test]
    fn test_sanitize_schema_still_strips_unsupported_keywords_inside_property_schemas() {
        // Companion to the test above: the FIX must not over-correct. Inside
        // each property's own schema, unsupported keywords (e.g. const at the
        // value level) MUST still be stripped.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "const": "delete"  // schema keyword inside a property's value
                }
            }
        });
        sanitize_schema_for_gemini(&mut schema);
        let action = &schema["properties"]["action"];
        assert_eq!(action["type"], "string");
        assert!(
            !action.as_object().unwrap().contains_key("const"),
            "`const` inside a property's schema should still be stripped"
        );
    }

    #[test]
    fn test_sanitize_schema_preserves_supported_keys() {
        // Sanity check: keys Gemini accepts must survive verbatim.
        let mut schema = serde_json::json!({
            "type": "object",
            "description": "A point",
            "properties": {
                "x": {"type": "number", "minimum": 0, "maximum": 100},
                "label": {"type": "string", "enum": ["a", "b"]}
            },
            "required": ["x"]
        });
        let before = schema.clone();
        sanitize_schema_for_gemini(&mut schema);
        assert_eq!(before, schema, "clean schema should pass through unchanged");
    }

    #[test]
    fn test_type_arrays_preserve_existing_anyof_and_sibling_constraints() {
        let mut schema = serde_json::json!({
            "type": ["string", "number"],
            "description": "A label or a non-negative count",
            "enum": ["red", 2, -1, false],
            "anyOf": [
                {"type": ["string", "boolean"], "enum": ["red", false]},
                {"type": "integer", "minimum": 0},
                {"type": "boolean"}
            ]
        });
        sanitize_schema_for_gemini(&mut schema);
        assert_eq!(
            schema,
            serde_json::json!({
                "description": "A label or a non-negative count",
                "enum": ["red", 2, -1, false],
                "anyOf": [
                    {"anyOf": [{"type": "string"}], "enum": ["red", false]},
                    {"type": "integer", "minimum": 0}
                ]
            })
        );
    }

    #[test]
    fn test_type_array_intersections_respect_integer_as_a_subset_of_number() {
        for (outer_type, inner_type) in [("integer", "number"), ("number", "integer")] {
            let mut schema = serde_json::json!({
                "type": [outer_type, "null"],
                "anyOf": [
                    {"type": inner_type, "minimum": 0},
                    {"type": "string"},
                    {"type": "null"}
                ]
            });
            sanitize_schema_for_gemini(&mut schema);
            assert_eq!(
                schema,
                serde_json::json!({"anyOf": [
                    {"type": "integer", "minimum": 0},
                    {"type": "null"}
                ]})
            );
        }

        let mut impossible = serde_json::json!({
            "type": ["string", "null"],
            "anyOf": [{"type": "boolean"}]
        });
        sanitize_schema_for_gemini(&mut impossible);
        // Keep the rejected type array: an empty protobuf anyOf alone cannot
        // reliably represent an intersection that accepts no values.
        assert_eq!(
            impossible,
            serde_json::json!({"type": ["string", "null"], "anyOf": []})
        );
    }

    #[test]
    fn test_type_array_normalization_preserves_property_names_and_instance_data() {
        let data = serde_json::json!({
            "type": ["string", "null"],
            "const": "ordinary data",
            "properties": {"type": ["number", "null"]}
        });
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "type": {"type": ["string", "null"]},
                "anyOf": {"type": ["string"]},
                "nullable": {"type": ["boolean", "null"]}
            },
            "required": ["type", "anyOf"],
            "default": data.clone(),
            "example": data.clone(),
            "enum": [data.clone()]
        });
        sanitize_schema_for_gemini(&mut schema);
        assert_eq!(
            schema["properties"],
            serde_json::json!({
                "type": {"type": "string", "nullable": true},
                "anyOf": {"type": "string"},
                "nullable": {"type": "boolean", "nullable": true}
            })
        );
        assert_eq!(schema["required"], serde_json::json!(["type", "anyOf"]));
        assert_eq!(schema["default"], data);
        assert_eq!(schema["example"], data);
        assert_eq!(schema["enum"], serde_json::json!([data]));
    }

    #[test]
    fn test_type_array_normalization_leaves_malformed_constraints_unchanged() {
        for original in [
            serde_json::json!({"type": []}),
            serde_json::json!({"type": ["string", 1]}),
            serde_json::json!({"type": ["string", "unknown"]}),
            serde_json::json!({"type": ["string", "string"]}),
            serde_json::json!({"type": ["string", "null"], "anyOf": []}),
            serde_json::json!({"type": ["string", "null"], "anyOf": {"type": "string"}}),
            serde_json::json!({"type": ["string", "null"], "anyOf": [true]}),
            serde_json::json!({"type": ["string", "null"], "anyOf": [{"type": []}]}),
        ] {
            let mut schema = original.clone();
            sanitize_schema_for_gemini(&mut schema);
            assert_eq!(schema, original);
        }

        let mut null_only = serde_json::json!({"type": ["null"]});
        sanitize_schema_for_gemini(&mut null_only);
        assert_eq!(null_only, serde_json::json!({"type": "null"}));
    }

    #[test]
    fn test_nullable_compaction_preserves_enum_values_and_branch_constraints() {
        for original in [
            serde_json::json!({
                "anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]
            }),
            serde_json::json!({
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "enum": ["ready", null]
            }),
            serde_json::json!({
                "anyOf": [{"type": "object"}, {"type": "null"}],
                "enum": [{"type": ["string", "null"]}, null]
            }),
            serde_json::json!({
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "enum": []
            }),
        ] {
            let mut schema = original.clone();
            sanitize_schema_for_gemini(&mut schema);
            assert_eq!(schema, original);
        }
    }

    #[test]
    fn test_nested_type_array_intersections_do_not_duplicate_subtrees() {
        let mut schema = serde_json::json!({"description": "leaf"});
        for _ in 0..32 {
            schema = serde_json::json!({"type": ["string", "null"], "anyOf": [schema]});
        }
        let original_size = serde_json::to_vec(&schema).unwrap().len();
        sanitize_schema_for_gemini(&mut schema);
        let serialized = serde_json::to_string(&schema).unwrap();
        assert!(serialized.len() < original_size);
        assert_eq!(serialized.matches("leaf").count(), 1);
        assert_eq!(serialized.matches("\"type\":\"string\"").count(), 1);
        assert_eq!(serialized.matches("\"nullable\":true").count(), 1);
        let normalized = schema.clone();
        sanitize_schema_for_gemini(&mut schema);
        assert_eq!(schema, normalized);
    }

    #[test]
    fn test_convert_tools_sanitizes_parameters() {
        // End-to-end: convert_tools must produce Gemini-clean schemas. This is
        // the regression test for the pi-coding-agent bug —
        // `additionalProperties` would survive into the request body and
        // Gemini would 400.
        let tools = vec![ToolDefinition {
            type_: "function".to_string(),
            function: crate::FunctionDefinition {
                strict: None,
                name: "edit".to_string(),
                description: Some("Edit a file".to_string()),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "oldText": {"type": "string"},
                                    "newText": {"type": "string"}
                                },
                                "additionalProperties": false
                            }
                        }
                    },
                    "required": ["path", "edits"],
                    "additionalProperties": false
                }),
            },
        }];
        let gemini_tools = convert_tools(&tools);
        let params = &gemini_tools[0].function_declarations[0].parameters;
        let serialized = serde_json::to_string(params).unwrap();
        assert!(
            !serialized.contains("additionalProperties"),
            "serialized parameters must not contain `additionalProperties`; got: {}",
            serialized
        );
    }

    #[test]
    fn test_convert_tools_strips_exclusive_bounds_and_preserves_supported_constraints() {
        // #1075: OpenCode emits exclusive bounds, which Gemini's parameters
        // Schema rejects. Stripping them is best-effort: callers still need to
        // validate arguments against their original schema.
        let tools = vec![ToolDefinition {
            type_: "function".to_string(),
            function: crate::FunctionDefinition {
                strict: None,
                name: "measure".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "t": {"type": "number", "exclusiveMinimum": 0},
                        "exclusiveMinimum": {"type": "number", "exclusiveMaximum": 10},
                        "exclusiveMaximum": {"type": "string"},
                        "samples": {
                            "type": "array", "minItems": 1, "maxItems": 10,
                            "items": {"anyOf": [
                                {"type": "number", "minimum": 0, "maximum": 10,
                                 "exclusiveMinimum": 0, "exclusiveMaximum": 10},
                                {"type": "integer", "minimum": 0, "exclusiveMinimum": true}
                            ]}
                        }
                    },
                    "required": ["t", "exclusiveMinimum", "exclusiveMaximum"]
                }),
            },
        }];
        let converted = convert_tools(&tools);
        assert_eq!(
            converted[0].function_declarations[0].parameters,
            serde_json::json!({
                "type": "object",
                "properties": {
                    "t": {"type": "number"},
                    "exclusiveMinimum": {"type": "number"},
                    "exclusiveMaximum": {"type": "string"},
                    "samples": {
                        "type": "array", "minItems": 1, "maxItems": 10,
                        "items": {"anyOf": [
                            {"type": "number", "minimum": 0, "maximum": 10},
                            {"type": "integer", "minimum": 0}
                        ]}
                    }
                },
                "required": ["t", "exclusiveMinimum", "exclusiveMaximum"]
            })
        );
    }

    // ── #668: response_format → Gemini structured output ────────────────────

    #[test]
    fn test_response_format_json_object_sets_mime_type_only() {
        let rf = serde_json::json!({"type": "json_object"});
        let rf = response_format_to_gemini(&rf);
        assert_eq!(rf.mime_type.as_deref(), Some("application/json"));
        assert!(rf.schema.is_none());
        assert!(rf.json_schema.is_none());
    }

    /// #720: a strict `json_schema` must be forwarded VERBATIM through Gemini's
    /// standard-JSON-Schema field (`responseJsonSchema`) so constraints the
    /// client asked for are preserved and enforced — NOT stripped.
    #[test]
    fn test_response_format_strict_json_schema_preserves_original_via_json_schema_field() {
        let original = serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city", "temp_c"],
            "$defs": {
                "City": {"type": "string"}
            },
            "properties": {
                "city": {"$ref": "#/$defs/City"},
                "temp_c": {"type": "number"},
                "kind": {"oneOf": [{"type": "string"}, {"type": "null"}]}
            }
        });
        let rf = response_format_to_gemini(&serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "strict": true,
                "schema": original.clone()
            }
        }));
        assert_eq!(rf.mime_type.as_deref(), Some("application/json"));
        // Mutually exclusive: the lossy `responseSchema` field must be unset.
        assert!(
            rf.schema.is_none(),
            "strict schemas must NOT use the lossy responseSchema field"
        );
        let json_schema = rf.json_schema.expect("responseJsonSchema populated");
        // The original strict schema is preserved byte-for-byte: constraints
        // Gemini's OpenAPI subset would have dropped are all still present.
        assert_eq!(json_schema, original);
        assert_eq!(
            json_schema["additionalProperties"],
            serde_json::json!(false)
        );
        assert!(json_schema["$defs"]["City"].is_object());
        assert_eq!(json_schema["properties"]["city"]["$ref"], "#/$defs/City");
        assert!(json_schema["properties"]["kind"]["oneOf"].is_array());
    }

    /// Non-strict `json_schema` is best-effort: it goes through the lossy
    /// OpenAPI-subset `responseSchema` field (constraints stripped) so Gemini
    /// does not 400 on unsupported keywords.
    #[test]
    fn test_response_format_non_strict_json_schema_uses_sanitized_response_schema() {
        let rf = response_format_to_gemini(&serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["city"],
                    "properties": {"city": {"type": "string"}}
                }
            }
        }));
        assert_eq!(rf.mime_type.as_deref(), Some("application/json"));
        // Mutually exclusive: the strict JSON-Schema field must be unset.
        assert!(rf.json_schema.is_none());
        let schema = rf.schema.expect("responseSchema populated");
        // Lossy path: `additionalProperties` (rejected by Gemini) is stripped.
        assert!(schema
            .as_object()
            .unwrap()
            .get("additionalProperties")
            .is_none());
        // Structural keys survive.
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["city"].is_object());
        assert_eq!(schema["required"], serde_json::json!(["city"]));
    }

    #[test]
    fn test_response_format_text_is_noop() {
        let rf = response_format_to_gemini(&serde_json::json!({"type": "text"}));
        assert!(rf.mime_type.is_none());
        assert!(rf.schema.is_none());
        assert!(rf.json_schema.is_none());
    }

    #[test]
    fn test_parse_function_call_response() {
        let json = r#"{
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "name": "web_search",
                            "args": {"query": "weather in SF"}
                        }
                    }]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15
            }
        }"#;

        let response: GeminiResponse = serde_json::from_str(json).unwrap();
        let content = response.candidates[0].content.as_ref().unwrap();
        let (text, tool_calls) = extract_response_content(&content.parts);

        assert!(text.is_none());
        assert!(tool_calls.is_some());
        let calls = tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, Some("web_search".to_string()));
    }

    #[test]
    fn test_map_finish_reason() {
        assert_eq!(
            map_finish_reason(Some(&"STOP".to_string())),
            Some(crate::FinishReason::Stop)
        );
        assert_eq!(
            map_finish_reason(Some(&"MAX_TOKENS".to_string())),
            Some(crate::FinishReason::Length)
        );
        assert_eq!(map_finish_reason(None), None);
    }

    // Regression: Google may omit response fields when no usable output is
    // produced (typically MAX_TOKENS / SAFETY / RECITATION). The strict schema
    // previously rejected these payloads and surfaced as 502s. The four tests
    // below cover every shape we have observed or that the reviewer flagged.

    /// Payload captured from `gemini-3-flash-preview`: `content` is `{}`.
    #[test]
    fn test_parse_response_with_empty_content_on_max_tokens() {
        let json = r#"{
            "candidates": [{
                "content": {},
                "finishReason": "MAX_TOKENS",
                "index": 0
            }],
            "usageMetadata": {
                "promptTokenCount": 5,
                "totalTokenCount": 5
            }
        }"#;

        let response: GeminiResponse = serde_json::from_str(json).unwrap();
        let content = response.candidates[0].content.as_ref().unwrap();
        assert_eq!(content.role, "");
        assert!(content.parts.is_empty());
        let (text, tool_calls) = extract_response_content(&content.parts);
        assert!(text.is_none());
        assert!(tool_calls.is_none());
    }

    /// Payload captured from `gemini-2.5-flash`: `parts` omitted, `role` present.
    #[test]
    fn test_parse_response_with_role_only_content_on_max_tokens() {
        let json = r#"{
            "candidates": [{
                "content": {"role": "model"},
                "finishReason": "MAX_TOKENS",
                "index": 0
            }],
            "usageMetadata": {
                "promptTokenCount": 5,
                "totalTokenCount": 5
            }
        }"#;

        let response: GeminiResponse = serde_json::from_str(json).unwrap();
        let content = response.candidates[0].content.as_ref().unwrap();
        assert_eq!(content.role, "model");
        assert!(content.parts.is_empty());
        let (text, tool_calls) = extract_response_content(&content.parts);
        assert!(text.is_none());
        assert!(tool_calls.is_none());
    }

    /// Reviewer-flagged variant: `content` field absent entirely on the
    /// candidate (observed in safety-blocked responses).
    #[test]
    fn test_parse_response_with_missing_content_field() {
        let json = r#"{
            "candidates": [{
                "finishReason": "SAFETY",
                "index": 0
            }],
            "usageMetadata": {
                "promptTokenCount": 8,
                "totalTokenCount": 8
            }
        }"#;

        let response: GeminiResponse = serde_json::from_str(json).unwrap();
        assert!(response.candidates[0].content.is_none());
        assert_eq!(
            response.candidates[0].finish_reason.as_deref(),
            Some("SAFETY")
        );
    }

    /// `content: null` — the explicit-null form.
    #[test]
    fn test_parse_response_with_null_content() {
        let json = r#"{
            "candidates": [{
                "content": null,
                "finishReason": "SAFETY",
                "index": 0
            }],
            "usageMetadata": {
                "promptTokenCount": 8,
                "totalTokenCount": 8
            }
        }"#;

        let response: GeminiResponse = serde_json::from_str(json).unwrap();
        assert!(response.candidates[0].content.is_none());
    }

    // Usage accounting. Google reports thinking outside `candidatesTokenCount`
    // and bills it at the output rate, so `completion_tokens` has to carry
    // both or we pay Google for tokens we never charge for.

    fn token_usage(json: serde_json::Value) -> TokenUsage {
        serde_json::from_value::<GeminiUsageMetadata>(json)
            .unwrap()
            .to_token_usage()
    }

    /// Counts from a `gemini-2.5-pro` response to a short arithmetic prompt:
    /// 26 visible tokens, 2,706 thinking tokens.
    #[test]
    fn test_usage_counts_thinking_as_completion_tokens() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 71,
            "candidatesTokenCount": 26,
            "thoughtsTokenCount": 2706,
            "totalTokenCount": 2803
        }));

        assert_eq!(usage.prompt_tokens, 71);
        assert_eq!(usage.completion_tokens, 26 + 2706);
        assert_eq!(usage.total_tokens, 2803);
        assert_eq!(usage.reasoning_tokens(), Some(2706));
        assert_eq!(usage.cached_tokens(), 0);
        assert!(usage.prompt_tokens_details.is_none());
    }

    /// `promptTokenCount` already includes the cached part, so the cached
    /// count is reported as a subset and never added on top.
    #[test]
    fn test_usage_reports_cached_tokens_without_double_counting() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 5000,
            "cachedContentTokenCount": 4096,
            "candidatesTokenCount": 10,
            "totalTokenCount": 5010
        }));

        assert_eq!(usage.prompt_tokens, 5000);
        assert_eq!(usage.cached_tokens(), 4096);
        assert_eq!(usage.completion_tokens, 10);
        assert_eq!(usage.total_tokens, 5010);
        assert!(usage.completion_tokens_details.is_none());
    }

    #[test]
    fn test_usage_with_thinking_and_cache_together() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 5000,
            "cachedContentTokenCount": 4096,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 300,
            "totalTokenCount": 5310
        }));

        assert_eq!(usage.prompt_tokens, 5000);
        assert_eq!(usage.cached_tokens(), 4096);
        assert_eq!(usage.completion_tokens, 310);
        assert_eq!(usage.total_tokens, 5310);
        assert_eq!(usage.reasoning_tokens(), Some(300));
    }

    /// A model that neither thinks nor hits the cache: same numbers as
    /// before, and no detail objects on the wire.
    #[test]
    fn test_usage_without_thinking_or_cache_is_unchanged() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15
        }));

        assert_eq!(
            serde_json::to_value(&usage).unwrap(),
            serde_json::json!({
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            })
        );

        // Explicit zeros behave like absent fields.
        let zeros = token_usage(serde_json::json!({
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "thoughtsTokenCount": 0,
            "cachedContentTokenCount": 0,
            "totalTokenCount": 15
        }));
        assert!(zeros.prompt_tokens_details.is_none());
        assert!(zeros.completion_tokens_details.is_none());
    }

    /// Thinking cut off by `MAX_TOKENS` before any visible output: Google
    /// omits `candidatesTokenCount` but still bills the thoughts.
    #[test]
    fn test_usage_bills_thinking_when_no_visible_output() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 8,
            "thoughtsTokenCount": 120,
            "totalTokenCount": 128
        }));

        assert_eq!(usage.completion_tokens, 120);
        assert_eq!(usage.total_tokens, 128);
        assert_eq!(usage.reasoning_tokens(), Some(120));
    }

    #[test]
    fn test_usage_treats_negative_counts_as_zero() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": -1,
            "cachedContentTokenCount": -2,
            "candidatesTokenCount": -3,
            "thoughtsTokenCount": -4,
            "toolUsePromptTokenCount": -5
        }));

        assert_eq!(usage.prompt_tokens, 0);
        assert_eq!(usage.completion_tokens, 0);
        assert_eq!(usage.total_tokens, 0);
        assert!(usage.prompt_tokens_details.is_none());
        assert!(usage.completion_tokens_details.is_none());
    }

    /// Tool-use prompt tokens sit outside `promptTokenCount` and are billed
    /// as input. Counts from Google's URL-context example.
    #[test]
    fn test_usage_adds_tool_use_prompt_tokens_to_prompt() {
        let usage = token_usage(serde_json::json!({
            "promptTokenCount": 27,
            "toolUsePromptTokenCount": 10309,
            "candidatesTokenCount": 45,
            "thoughtsTokenCount": 31,
            "totalTokenCount": 10412
        }));

        assert_eq!(usage.prompt_tokens, 27 + 10309);
        assert_eq!(usage.completion_tokens, 45 + 31);
        assert_eq!(usage.total_tokens, 10412);
    }

    fn parse_usage(state: &mut GeminiParserState, event: serde_json::Value) -> TokenUsage {
        let chunk = GeminiEventParser::parse_event(state, &event.to_string())
            .unwrap()
            .expect("event should produce a chunk");
        let StreamChunk::Chat(chat) = chunk else {
            panic!("expected a chat chunk");
        };
        chat.usage.expect("chunk should carry usage")
    }

    /// Streaming restates cumulative usage on every event. The final chunk,
    /// which is what billing records, carries candidates + thoughts.
    #[test]
    fn test_streaming_usage_counts_thinking_and_cache() {
        let mut state = GeminiParserState::new("gemini-2.5-pro".to_string());

        let first = parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "The"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 5000,
                    "cachedContentTokenCount": 4096,
                    "candidatesTokenCount": 1,
                    "thoughtsTokenCount": 2706,
                    "totalTokenCount": 7707
                }
            }),
        );
        // An interrupted stream is billed from the last usage seen, so the
        // thinking has to be counted from the first chunk on.
        assert_eq!(first.completion_tokens, 1 + 2706);

        let last = parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": " answer is 42."}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 5000,
                    "cachedContentTokenCount": 4096,
                    "candidatesTokenCount": 26,
                    "thoughtsTokenCount": 2706,
                    "totalTokenCount": 7732
                }
            }),
        );
        assert_eq!(last.prompt_tokens, 5000);
        assert_eq!(last.cached_tokens(), 4096);
        assert_eq!(last.completion_tokens, 26 + 2706);
        assert_eq!(last.total_tokens, 7732);
        assert_eq!(last.reasoning_tokens(), Some(2706));
    }

    #[test]
    fn test_streaming_usage_without_thinking_or_cache_is_unchanged() {
        let mut state = GeminiParserState::new("gemini-2.0-flash".to_string());
        let usage = parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "Hello"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 11
                }
            }),
        );

        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 1);
        assert_eq!(usage.total_tokens, 11);
        assert!(usage.prompt_tokens_details.is_none());
        assert!(usage.completion_tokens_details.is_none());
    }

    /// Billing records the usage on the last chunk, so an event that omits
    /// `usageMetadata` must not reset the counts reported before it.
    #[test]
    fn test_streaming_event_without_usage_keeps_last_counts() {
        let mut state = GeminiParserState::new("gemini-2.5-pro".to_string());
        parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "4"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 71,
                    "candidatesTokenCount": 26,
                    "thoughtsTokenCount": 2706,
                    "totalTokenCount": 2803
                }
            }),
        );

        let last = parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "2"}]},
                    "finishReason": "STOP"
                }]
            }),
        );
        assert_eq!(last.prompt_tokens, 71);
        assert_eq!(last.completion_tokens, 2732);
        assert_eq!(last.total_tokens, 2803);
    }

    /// Tool calls go out on their own chunk type; it must carry the same usage.
    #[test]
    fn test_streaming_tool_call_chunk_counts_thinking() {
        let mut state = GeminiParserState::new("gemini-2.5-pro".to_string());
        let usage = parse_usage(
            &mut state,
            serde_json::json!({
                "candidates": [{
                    "content": {"role": "model", "parts": [{
                        "functionCall": {"name": "web_search", "args": {"query": "weather"}}
                    }]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 12,
                    "thoughtsTokenCount": 500,
                    "totalTokenCount": 552
                }
            }),
        );

        assert_eq!(usage.completion_tokens, 512);
        assert_eq!(usage.total_tokens, 552);
    }
}
