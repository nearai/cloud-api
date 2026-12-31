//! The prompt-size estimate shared by billing and routing.
//!
//! This module is the only owner of the prompt-size estimate. Routing reads
//! `ChatCompletionParams.routing` (built by [`routing_context`]). The
//! service's `estimate_input_tokens` reuses the raw estimate (without the
//! routing safety factor) for billing and hints.

use std::sync::{Arc, OnceLock};

use super::context_routing;
use super::{ChatRoutingHints, InferenceProviderPool, InferenceProviderTrait};
use inference_providers::{ChatCompletionParams, RoutingContext};

/// The `extra` key of tool definitions that typed parsing left untouched.
const EXTRA_TOOLS_KEY: &str = "tools";

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

/// Multiplier applied to the byte-based heuristic estimate before comparing
/// against provider capacities (absorbs tokenizer variance; bytes/4 can
/// underestimate code-heavy or CJK-heavy prompts by ~25%).
pub(crate) fn safety_factor() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| env_f64("CONTEXT_ROUTE_SAFETY_FACTOR", 1.2))
}

/// Flat token cost assumed per non-text content part (image/audio/data URI)
/// in the byte-based estimate. Byte-counting base64 media would wildly
/// overestimate (a single image would look like ~250k tokens).
pub(crate) fn media_part_tokens() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CONTEXT_ROUTE_MEDIA_PART_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1024)
    })
}

/// Decomposed byte-based input estimate shared by routing and service
/// billing. Only routing applies the safety factor.
pub(crate) struct InputEstimate {
    /// bytes/4 over the countable text (message contents, tool-call args,
    /// tool definitions).
    pub countable_tokens: u64,
    /// Flat `media_part_tokens()` per non-text content part plus ~4
    /// tokens/message chat-template overhead.
    pub uncounted_tokens: u64,
}

/// Byte-based input estimate over everything that occupies the context
/// window: UTF-8 **bytes**/4 for text (bytes rather than chars keeps
/// CJK-heavy prompts, ~3 bytes/char at ~1 token/char, within range),
/// serialized tool-calls/definitions as text, flat media cost, and
/// per-message template overhead.
pub(crate) fn estimate_input(params: &ChatCompletionParams) -> InputEstimate {
    estimate_input_with(params, true)
}

/// As [`estimate_input`]; `include_prior_reasoning` selects whether prior-turn
/// `reasoning_content` counts. Routing counts it (the engine renders it); a
/// billing estimate leaves it out because some adapters drop it before the
/// request is sent.
pub(crate) fn estimate_input_with(
    params: &ChatCompletionParams,
    include_prior_reasoning: bool,
) -> InputEstimate {
    let mut bytes: usize = 0;
    let mut media_parts: u64 = 0;
    for m in &params.messages {
        match &m.content {
            Some(serde_json::Value::String(s)) => bytes += s.len(),
            Some(serde_json::Value::Array(parts)) => {
                for p in parts {
                    match p.get("text").and_then(|t| t.as_str()) {
                        Some(s) => bytes += s.len(),
                        None => match text_source_len(p) {
                            Some(len) => bytes += len,
                            None => media_parts += 1,
                        },
                    }
                }
            }
            _ => {}
        }
        if let Some(tool_calls) = &m.tool_calls {
            bytes += serde_json::to_string(tool_calls).map_or(0, |s| s.len());
        }
        // Prior-turn reasoning is part of the prompt the engine renders.
        if include_prior_reasoning {
            if let Some(reasoning) = &m.reasoning_content {
                bytes += reasoning.len();
            }
        }
    }
    if let Some(tools) = &params.tools {
        bytes += serialized_len(tools);
    }
    // Tool definitions that typed parsing could not read stay in `extra` and
    // are forwarded as is: they occupy the window too.
    if let Some(tools) = params.extra.get(EXTRA_TOOLS_KEY) {
        bytes += serialized_len(tools);
    }
    if let Some(tool_choice) = &params.tool_choice {
        bytes += serialized_len(tool_choice);
    }
    // E2EE v4 carries the full encrypted JSON payload in `extra["encrypted_request"]`
    // with no plaintext `messages`; approximate payload bytes from the decoded hex
    // ciphertext length (minus framing/AEAD overhead) so size-based routing
    // still operates on opaque envelopes.
    if params.messages.is_empty() {
        if let Some(encrypted_request) = params
            .extra
            .get("encrypted_request")
            .and_then(|v| v.as_str())
        {
            bytes += (encrypted_request.len() / 2).saturating_sub(128);
        }
    }
    InputEstimate {
        countable_tokens: (bytes / 4) as u64,
        uncounted_tokens: media_parts * media_part_tokens() + params.messages.len() as u64 * 4,
    }
}

/// The one size formula, shared by the pool's capacity sort and TTFT steering:
/// `prompt_tokens = ceil(countable × safety_factor) + uncounted`. Input only:
/// the requested output length (`max_tokens`) never enters routing, and no
/// tokenizer is consulted.
pub(crate) fn requirement(estimate: &InputEstimate) -> u64 {
    ((estimate.countable_tokens as f64 * safety_factor()).ceil() as u64)
        .saturating_add(estimate.uncounted_tokens)
}

/// Counts the bytes a serializer writes, without keeping them.
struct ByteCounter(usize);

impl std::io::Write for ByteCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serialized size of `value` in bytes (0 if it cannot be serialized).
pub(super) fn serialized_len(value: &impl serde::Serialize) -> usize {
    let mut counter = ByteCounter(0);
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => counter.0,
        Err(_) => 0,
    }
}

/// The content part types that carry media, each counted at the flat media cost.
pub(super) const MEDIA_PART_TYPES: [&str; 9] = [
    "image_url",
    "image",
    "input_image",
    "input_audio",
    "audio",
    "file",
    "input_file",
    "document",
    "video_url",
];

/// The length of the text a document part carries inline: a `source` of type `text` (its
/// `data`) or of type `content` (its text blocks, or a plain string). The engine renders it
/// as prompt text, so it counts as text, not as one flat media part; base64 and URL sources,
/// and a `content` source without text, keep the flat media cost.
pub(super) fn text_source_len(part: &serde_json::Value) -> Option<usize> {
    let source = part.get("source")?;
    match source.get("type").and_then(|t| t.as_str()) {
        Some("text") => source.get("data").and_then(|d| d.as_str()).map(str::len),
        Some("content") => match source.get("content")? {
            serde_json::Value::String(s) => Some(s.len()),
            serde_json::Value::Array(blocks) => {
                let mut total = 0;
                let mut any = false;
                for text in blocks
                    .iter()
                    .filter_map(|block| block.get("text").and_then(|t| t.as_str()))
                {
                    total += text.len();
                    any = true;
                }
                any.then_some(total)
            }
            _ => None,
        },
        _ => None,
    }
}

/// The typed routing context for a chat request: its size
/// ([`requirement`]). Keeps the affinity already on `params`.
pub(crate) fn routing_context(params: &ChatCompletionParams) -> RoutingContext {
    RoutingContext {
        prompt_tokens: Some(requirement(&estimate_input(params))),
        ..params.routing.clone()
    }
}

impl InferenceProviderPool {
    /// Set `hints.estimated_tokens` to the prompt estimate the routing sort
    /// compares against provider capacities:
    /// `ceil(countable_input × factor) + media/template overhead`. Input
    /// only: `max_tokens` is never counted, and no tokenizer is called.
    ///
    /// Runs ONLY for models whose providers declare ≥2 distinct context
    /// capacities (a third-party fallback with its own window) — for every other
    /// model this is a no-op and the hint keeps its original (PR #838)
    /// semantics, so their routing is unchanged. The estimate is computed
    /// here, from the full request (text + tools + media + template
    /// overhead), NOT taken from the service-side hint — keeping the richer
    /// accounting scoped to models with differing windows only.
    pub(super) async fn refine_context_requirement(
        &self,
        model_id: &str,
        params: &ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        let Some(caps) = self.declared_capacities(model_id).await else {
            return;
        };

        let distinct: std::collections::BTreeSet<u32> =
            caps.iter().filter_map(|(_, c)| *c).collect();
        if distinct.len() < 2 {
            // Single-capacity (or undeclared) model: no tier decision to make;
            // leave the hint untouched so existing routing is unchanged.
            return;
        }

        let estimate = context_routing::estimate_input(params);
        let required = context_routing::requirement(&estimate).min(u32::MAX as u64) as u32;
        hints.estimated_tokens = Some(required);

        // Numbers only — never content (see CLAUDE.md logging rules).
        tracing::debug!(
            model_id = %model_id,
            required_tokens = required,
            "Refined context requirement"
        );
    }

    /// Each of `model_id`'s providers with its declared context capacity
    /// (`None` when undeclared), or `None` for an unknown model.
    async fn declared_capacities(
        &self,
        model_id: &str,
    ) -> Option<Vec<(Arc<InferenceProviderTrait>, Option<u32>)>> {
        let providers = self
            .provider_mappings
            .read()
            .await
            .model_to_providers
            .get(model_id)?
            .clone();
        let states = self
            .provider_load_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        Some(
            providers
                .into_iter()
                .map(|p| {
                    let ptr = Arc::as_ptr(&p) as *const () as usize;
                    let cap = states.get(&ptr).and_then(|s| s.max_context_tokens);
                    (p, cap)
                })
                .collect(),
        )
    }

    /// Refine `hints` for the capacity sort and set `params.routing`'s size
    /// from the same formula, for every model: it gates TTFT learning.
    /// Both chat paths call this.
    pub(super) async fn apply_context_routing(
        &self,
        model_id: &str,
        params: &mut ChatCompletionParams,
        hints: &mut ChatRoutingHints,
    ) {
        self.refine_context_requirement(model_id, params, hints)
            .await;
        params.routing = context_routing::routing_context(params);
    }
}

#[cfg(test)]
mod tests {
    use super::super::body_size::body_requirement;
    use super::*;

    #[test]
    fn tool_definitions_left_in_extra_count_toward_input_estimates() {
        let base: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "q"}]
        }))
        .unwrap();
        let mut with_raw_tools = base.clone();
        let raw = serde_json::json!([{"type": "custom", "description": "d".repeat(4_000)}]);
        let raw_len = serde_json::to_string(&raw).unwrap().len();
        with_raw_tools.extra.insert("tools".to_string(), raw);

        let before = estimate_input(&base);
        let after = estimate_input(&with_raw_tools);
        assert!(after.countable_tokens >= before.countable_tokens + (raw_len / 4) as u64);
    }

    #[test]
    fn prior_reasoning_counts_toward_input_estimates() {
        let base: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": null, "tool_calls": []},
                {"role": "tool", "tool_call_id": "c", "content": "r"}
            ]
        }))
        .unwrap();
        let mut with_reasoning = base.clone();
        with_reasoning.messages[1].reasoning_content = Some("x".repeat(4_000));

        let before = estimate_input(&base);
        let after = estimate_input(&with_reasoning);
        assert_eq!(after.countable_tokens, before.countable_tokens + 1_000);
        assert_eq!(after.uncounted_tokens, before.uncounted_tokens);
    }

    #[test]
    fn estimate_input_counts_tool_choice_and_bounds_media_parts() {
        let base: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        }))
        .unwrap();
        let mut with_choice = base.clone();
        with_choice.tool_choice = Some(inference_providers::models::ToolChoice::Function {
            type_: "function".to_string(),
            function: inference_providers::models::FunctionChoice {
                name: "lookup".to_string(),
            },
        });
        assert!(
            estimate_input(&with_choice).countable_tokens > estimate_input(&base).countable_tokens
        );

        let mut with_image = base.clone();
        with_image.messages[0].content = Some(serde_json::json!([
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A".repeat(100_000))}}
        ]));
        let image = estimate_input(&with_image);
        assert_eq!(
            image.countable_tokens,
            estimate_input(&base).countable_tokens
        );
        assert_eq!(
            image.uncounted_tokens,
            estimate_input(&base).uncounted_tokens + media_part_tokens()
        );
    }

    #[test]
    fn estimate_input_uses_encrypted_request_length_for_e2ee_v4() {
        // 40,128 decoded bytes (80,256 hex chars) -> minus 128 overhead = 40,000 bytes -> 10,000 tokens.
        let params: ChatCompletionParams = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [],
            "encrypted_request": "aa".repeat(40_128)
        }))
        .unwrap();
        let est = estimate_input(&params);
        assert_eq!(est.countable_tokens, 10_000);
        assert_eq!(est.uncounted_tokens, 0);
    }

    /// The body estimate counts a chat request as the typed estimate does.
    #[test]
    fn body_requirement_matches_the_typed_estimate_for_chat() {
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s".repeat(400)},
                {"role": "user", "content": [
                    {"type": "text", "text": "t".repeat(800)},
                    {"type": "image_url", "image_url": {"url": "data:x"}}
                ]},
                {"role": "assistant", "content": "a", "reasoning_content": "r".repeat(40)}
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        });
        let mut plain = body.clone();
        plain.as_object_mut().unwrap().remove("tools");
        let params: ChatCompletionParams = serde_json::from_value(plain.clone()).unwrap();
        assert_eq!(
            body_requirement(&plain),
            requirement(&estimate_input(&params))
        );
        assert!(body_requirement(&plain) > 300);
        // Tool definitions count as the client wrote them (the typed estimate counts their
        // re-serialized form, a few bytes longer).
        assert!(body_requirement(&body) > body_requirement(&plain));
    }

    /// A document whose source is inline text counts as that text; a base64 source keeps the
    /// flat media cost.
    #[test]
    fn body_requirement_counts_a_text_document_as_text() {
        let document = |source: serde_json::Value| {
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": [
                {"type": "document", "source": source}
            ]}]})
        };
        let text = document(
            serde_json::json!({"type": "text", "media_type": "text/plain", "data": "x".repeat(4_000_000)}),
        );
        assert!(body_requirement(&text) >= 1_000_000);
        let params: ChatCompletionParams = serde_json::from_value(text.clone()).unwrap();
        assert_eq!(
            body_requirement(&text),
            requirement(&estimate_input(&params))
        );
        let base64 = document(
            serde_json::json!({"type": "base64", "media_type": "application/pdf", "data": "x".repeat(4_000_000)}),
        );
        assert!(body_requirement(&base64) < 10 * media_part_tokens());
        // A `content` source counts the text of its blocks, in both estimates.
        let content = document(serde_json::json!({"type": "content", "content": [
            {"type": "text", "text": "x".repeat(2_000_000)},
            {"type": "text", "text": "y".repeat(2_000_000)}]}));
        assert!(body_requirement(&content) >= 1_000_000);
        let params: ChatCompletionParams = serde_json::from_value(content.clone()).unwrap();
        assert_eq!(
            body_requirement(&content),
            requirement(&estimate_input(&params))
        );
    }

    #[test]
    fn body_requirement_counts_the_other_request_shapes() {
        let text = |field: &str| serde_json::json!({"model": "m", field: "x".repeat(4000)});
        for field in ["prompt", "input", "system", "query", "text_1"] {
            assert!(body_requirement(&text(field)) >= 1000, "{field}");
        }
        assert_eq!(body_requirement(&serde_json::json!({"model": "m"})), 0);
    }

    /// Text inside tool results, tool calls and function outputs counts as text, not as one
    /// flat media part: a large payload there exceeds a 262,144-token window.
    #[test]
    fn body_requirement_counts_the_text_of_tool_blocks_and_function_items() {
        let big = "x".repeat(1_200_000);
        let threshold = 262_144;
        let cases = [
            serde_json::json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "content": big.clone()}]}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t",
                 "content": [{"type": "text", "text": big.clone()}]}]}]}),
            serde_json::json!({"messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "t", "name": "f", "input": {"q": big.clone()}}]}]}),
            serde_json::json!({"input": [
                {"type": "function_call_output", "call_id": "c", "output": big.clone()}]}),
            serde_json::json!({"input": [
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": big.clone()}]}),
            // A part of a shape this build does not know: its serialized length, at bytes/3.
            serde_json::json!({"messages": [{"role": "user", "content": [
                {"type": "a_future_part", "payload": big.clone()}]}]}),
        ];
        // The same text as a plain message: tool blocks and function items count as that
        // text (a few bytes of names and keys aside), an unknown part by the stricter rule.
        let reference = body_requirement(
            &serde_json::json!({"messages": [{"role": "user", "content": big.clone()}]}),
        );
        let (known, unknown) = cases.split_at(5);
        for body in known {
            let estimate = body_requirement(body);
            assert!(
                estimate > threshold,
                "{}",
                body.to_string().chars().take(60).collect::<String>()
            );
            assert!(
                estimate.abs_diff(reference) <= 10,
                "{estimate} vs {reference}"
            );
        }
        assert!(body_requirement(&unknown[0]) > reference * 13 / 10);
        // Media stays one flat part, whatever its encoded size.
        let image = serde_json::json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": big}}]}]});
        assert!(body_requirement(&image) < 2_000);
    }
}
