//! Context-length tier routing: providerConfig `long_context` expansion and
//! the request-size refinement knobs.
//!
//! A NEAR-served model can run two capacity tiers behind one canonical id
//! (e.g. `z-ai/glm-5.2`: a 262k-context 2xTP4 fleet plus a 1M-context TP8
//! host on its own `*-long` domain). The tiers are declared on the model
//! row's `provider_config`:
//!
//! ```json
//! {
//!   "long_context": {
//!     "inference_url": "https://glm-5-2-long.completions.near.ai",
//!     "max_context_tokens": 1048576,
//!     "base_max_context_tokens": 262144
//!   }
//! }
//! ```
//!
//! [`expand_inference_endpoints`] turns one catalog row into the
//! `(model_name, inference_url, max_context)` entries the pool registers —
//! the base entry keeps the row's `inference_url` with
//! `base_max_context_tokens` as its declared capacity (the catalog
//! `context_length` stays the customer-facing maximum — the long tier's
//! window), and the long entry adds a second provider under the same id. The
//! pool's routing sort (see `get_providers_with_fallback`) then keeps short
//! requests on the base fleet and sends requests that don't fit its window
//! to the long tier, with the pinned attested fallback (Chutes) behind both.
//!
//! Without a `long_context` block this is the identity expansion — every
//! other model registers exactly as before.
//!
//! Organizations at negative scheduler priority (`ChatRoutingHints.request_priority
//! < 0`) never fall back to the OTHER NEAR tier on a RETRYABLE error (5xx,
//! timeout, queue-full): [`pin_near_tier_for_low_priority`] computes the single
//! NEAR capacity the request's estimated size selects, and the retry loop in
//! `mod.rs` (`get_providers_with_fallback` / the provider-attempt loop) skips
//! NEAR candidates outside that capacity (the attested third-party fallback,
//! e.g. Chutes, is unaffected). This keeps a burst of oversized low-priority
//! requests from spilling a saturated long-context host's retryable errors
//! onto the interactive base fleet.
//!
//! The pin does NOT block the existing context-length-400 self-heal: a
//! request that context-400s on its pinned tier but has a strictly larger
//! declared NEAR sibling still falls through to it, exactly as for
//! priority >= 0 requests (see `mod.rs`'s `larger_ctx_sibling_exists` /
//! `ctx_400_falls_through`). Sizing is prompt-only (`max_tokens` is ignored),
//! so such a 400 means either the prompt estimate was too low (byte heuristic
//! error) or prompt plus the requested output exceeds the base tier. Neither
//! is a genuinely oversized request when a larger tier exists, so it
//! deserves the same self-heal as any other priority, never a hard client
//! error for a request the other tier would have served.
//!
//! This module is the only owner of the prompt-size estimate and the tier
//! boundary ([`base_capacity`]). Placement reads
//! `ChatCompletionParams.placement` (built by [`placement_context`]); it never
//! re-estimates. The service's `estimate_input_tokens` reuses the raw
//! estimate (without the tier-routing safety factor) for billing and hints.

use std::sync::OnceLock;

use inference_providers::{ChatCompletionParams, PlacementContext};

/// The `extra` key of tool definitions that typed parsing left untouched.
const EXTRA_TOOLS_KEY: &str = "tools";

/// providerConfig key holding the long-context tier declaration. Snake_case
/// like the other `provider_config` contents (`base_url`, `model_name`).
const LONG_CONTEXT_KEY: &str = "long_context";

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

/// Decomposed byte-based input estimate shared by tier routing and service
/// billing. Only tier routing applies the safety factor.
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
    // ciphertext length (minus framing/AEAD overhead) so long-context tier routing
    // and org limits still operate on opaque envelopes.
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

/// The base tier's capacity: the smallest DECLARED context capacity among a
/// model's providers, or `None` when fewer than two distinct capacities are
/// declared (a single-tier model has no tier boundary). The one tier
/// boundary: a request is heavy when its context requirement exceeds it, and
/// a provider is the long tier when its declared capacity exceeds it.
pub(crate) fn base_capacity(caps: impl IntoIterator<Item = Option<u32>>) -> Option<u32> {
    let distinct: std::collections::BTreeSet<u32> = caps.into_iter().flatten().collect();
    if distinct.len() < 2 {
        return None;
    }
    distinct.first().copied()
}

/// Whether a prompt estimate exceeds the base tier ([`base_capacity`]):
/// the request's class for placement and the tier-refinement log. Never true
/// for a single-tier model (the metric tag uses [`exceeds_declared_capacity`]).
pub(crate) fn is_heavy(prompt_tokens: u64, caps: impl IntoIterator<Item = Option<u32>>) -> bool {
    base_capacity(caps).is_some_and(|base| prompt_tokens > u64::from(base))
}

/// Whether a prompt estimate exceeds at least one declared capacity. This
/// is the `context_tier:long` metric tag's predicate: unlike [`is_heavy`] it
/// also holds for an oversized request on a single-capacity model.
pub(crate) fn exceeds_declared_capacity(
    prompt_tokens: u64,
    caps: impl IntoIterator<Item = Option<u32>>,
) -> bool {
    caps.into_iter()
        .flatten()
        .any(|cap| prompt_tokens > u64::from(cap))
}

/// The one size formula, shared by the pool's tier sort and placement:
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
fn serialized_len(value: &impl serde::Serialize) -> usize {
    let mut counter = ByteCounter(0);
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => counter.0,
        Err(_) => 0,
    }
}

/// The size estimate of a System One request, whose body is opaque to
/// routing: bytes/4 of its serialized state and questions (every byte of
/// text counts), times the safety factor, plus the flat media cost per image
/// asset. Same formula as [`requirement`].
pub(crate) fn systemone_requirement(request: &inference_providers::SystemOneRequest) -> u64 {
    let bytes = serialized_len(&request.state) + serialized_len(&request.questions);
    let assets = request.assets.as_ref().map_or(0, |assets| assets.len()) as u64;
    requirement(&InputEstimate {
        countable_tokens: (bytes / 4) as u64,
        uncounted_tokens: assets * media_part_tokens(),
    })
}

/// [`requirement`] of a request as its JSON body reads, before any route has parsed it: the
/// caller's estimate that admission compares with the organization's long-context limit.
/// It counts what [`estimate_input`] counts for a chat request (message text, tool calls,
/// prior reasoning, tool definitions and choice, a flat cost per media part, per-message
/// overhead, the encrypted payload of an E2EE v4 body) and, for the other request shapes,
/// the text fields that occupy the window: Anthropic `system`, Responses `input` and
/// `instructions`, text-completion `prompt`, System One `state` and `questions` (with a flat
/// cost per asset), and the `input`, `query`, `documents`, `text_1`, `text_2` of the
/// embedding, rerank, score and privacy routes. Nothing else of the body is read.
pub fn body_requirement(body: &serde_json::Value) -> u64 {
    let mut size = BodySize::default();
    // The arrays are read in place: the body is the caller's, and can be large.
    fn items(value: Option<&serde_json::Value>) -> &[serde_json::Value] {
        value
            .and_then(serde_json::Value::as_array)
            .map_or(&[], Vec::as_slice)
    }
    for message in items(body.get("messages")) {
        size.messages += 1;
        if let Some(value) = message.get("content") {
            size.content(value);
        }
        if let Some(tool_calls) = message.get("tool_calls") {
            size.text_bytes += serialized_len(tool_calls);
        }
        if let Some(reasoning) = message.get("reasoning_content").and_then(|r| r.as_str()) {
            size.text_bytes += reasoning.len();
        }
    }
    // Responses `input`: a string, or items that are messages or other input objects
    // (function calls and their outputs among them).
    match body.get("input") {
        Some(serde_json::Value::Array(entries)) => {
            for entry in entries {
                match entry.get("content") {
                    Some(value) => {
                        size.messages += 1;
                        size.content(value);
                    }
                    None => size.part(entry),
                }
            }
        }
        Some(other) => size.content(other),
        None => {}
    }
    for field in [
        "system",
        "instructions",
        "prompt",
        "query",
        "documents",
        "text_1",
        "text_2",
    ] {
        if let Some(value) = body.get(field) {
            size.content(value);
        }
    }
    for field in ["tools", "tool_choice", "state", "questions"] {
        if let Some(value) = body.get(field) {
            size.text_bytes += serialized_len(value);
        }
    }
    size.media_parts += items(body.get("assets")).len() as u64;
    if size.messages == 0 {
        if let Some(encrypted) = body.get("encrypted_request").and_then(|v| v.as_str()) {
            size.text_bytes += (encrypted.len() / 2).saturating_sub(128);
        }
    }
    requirement(&InputEstimate {
        // Text at bytes/4, as the typed estimate counts it; a part of unknown shape at its
        // serialized bytes/3, a conservative rule (more tokens per byte than text).
        countable_tokens: (size.text_bytes / 4 + size.opaque_bytes / 3) as u64,
        uncounted_tokens: size.media_parts * media_part_tokens() + size.messages * 4,
    })
}

/// The content part types that carry media, each counted at the flat media cost.
const MEDIA_PART_TYPES: [&str; 9] = [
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
fn text_source_len(part: &serde_json::Value) -> Option<usize> {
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

/// What [`body_requirement`] has counted so far.
#[derive(Default)]
struct BodySize {
    text_bytes: usize,
    opaque_bytes: usize,
    media_parts: u64,
    messages: u64,
}

impl BodySize {
    /// A content value: a string, or a list of parts.
    fn content(&mut self, value: &serde_json::Value) {
        match value {
            serde_json::Value::String(s) => self.text_bytes += s.len(),
            serde_json::Value::Array(parts) => parts.iter().for_each(|part| self.part(part)),
            serde_json::Value::Null => {}
            other => self.part(other),
        }
    }

    /// One part: text, media, a tool call or result (Anthropic `tool_use`/`tool_result`,
    /// Responses `function_call`/`function_call_output`) counted by the text it carries, or
    /// anything else by its serialized length.
    fn part(&mut self, part: &serde_json::Value) {
        let kind = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if let serde_json::Value::String(s) = part {
            self.text_bytes += s.len();
        } else if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
            self.text_bytes += text.len();
        } else if let Some(len) = text_source_len(part) {
            self.text_bytes += len;
        } else if MEDIA_PART_TYPES.contains(&kind) {
            self.media_parts += 1;
        } else if kind == "tool_result" {
            if let Some(content) = part.get("content") {
                self.content(content);
            }
        } else if kind == "tool_use" {
            self.text_bytes += part.get("input").map_or(0, serialized_len);
        } else if kind == "function_call" {
            for field in ["name", "arguments"] {
                if let Some(text) = part.get(field).and_then(|v| v.as_str()) {
                    self.text_bytes += text.len();
                }
            }
        } else if kind == "function_call_output" {
            if let Some(output) = part.get("output") {
                self.content(output);
            }
        } else {
            self.opaque_bytes += serialized_len(part);
        }
    }
}

/// The typed placement context for a chat request: its size
/// ([`requirement`]) and its class: `prefill_heavy` iff the prompt exceeds
/// [`base_capacity`]; never for a single-tier model. `caps` are the model's
/// providers' declared capacities. Keeps the affinity already on `params`.
pub(crate) fn placement_context(
    caps: &[Option<u32>],
    params: &ChatCompletionParams,
) -> PlacementContext {
    let prompt_tokens = requirement(&estimate_input(params));
    PlacementContext {
        prompt_tokens: Some(prompt_tokens),
        prefill_heavy: is_heavy(prompt_tokens, caps.iter().copied()),
        ..params.placement.clone()
    }
}

/// Expand one catalog row into the `(model_name, inference_url, max_context)`
/// endpoint entries to register. Identity expansion unless `provider_config`
/// carries a valid `long_context` block (see module docs).
///
/// The long entry requires ALL of: a non-empty `inference_url` different from
/// the base URL, a `base_max_context_tokens`, and a strictly larger long
/// capacity (`max_context_tokens`, defaulting to the row's `context_length` —
/// the catalog value, which for a long-context model is the full window the
/// long tier serves). An invalid block is dropped WITHOUT touching the base
/// entry: without a smaller declared base capacity the two tiers would sort
/// as equals and round-robin ~half of ALL traffic onto the (typically
/// single-host) long tier, which is exactly what this routing exists to
/// prevent. Fail toward yesterday's behavior, loudly.
pub fn expand_inference_endpoints(
    model_name: &str,
    inference_url: &str,
    context_length: Option<u32>,
    provider_config: Option<&serde_json::Value>,
) -> Vec<(String, String, Option<u32>)> {
    let long = provider_config.and_then(|cfg| cfg.get(LONG_CONTEXT_KEY));

    let get_u32 = |obj: &serde_json::Value, key: &str| -> Option<u32> {
        obj.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0)
    };

    let mut out = vec![(
        model_name.to_string(),
        inference_url.to_string(),
        context_length,
    )];

    let Some(long) = long else {
        return out;
    };

    let long_url = long
        .get("inference_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|u| !u.is_empty() && *u != inference_url);
    let base_ctx = get_u32(long, "base_max_context_tokens");
    let long_ctx = get_u32(long, "max_context_tokens").or(context_length);

    match (long_url, base_ctx, long_ctx) {
        (Some(long_url), Some(base_ctx), Some(long_ctx)) if base_ctx < long_ctx => {
            out[0].2 = Some(base_ctx);
            out.push((model_name.to_string(), long_url.to_string(), Some(long_ctx)));
        }
        _ => {
            // Numbers/model only — never customer data.
            tracing::warn!(
                model = %model_name,
                has_url = long_url.is_some(),
                base_max_context_tokens = ?base_ctx,
                max_context_tokens = ?long_ctx,
                "Ignoring invalid provider_config.long_context block \
                 (needs a distinct inference_url and base_max_context_tokens < max_context_tokens)"
            );
        }
    }

    out
}

/// Decide the single NEAR capacity a negative-priority request's estimated
/// size selects (module docs above). `candidates` is `(is_near_tier,
/// declared_max_context_tokens)` per provider, in the pool's existing
/// candidate order.
///
/// Mirrors `refine_context_requirement`'s `distinct` set: only DECLARED
/// capacities create tiers. A NEAR candidate with no declared
/// `max_context_tokens` (`None`) never counts toward the tier decision and
/// is not represented in the returned capacity — callers must keep such a
/// candidate regardless of the result (it may be the model's only usable
/// NEAR provider, or a not-yet-warmed one). A model whose DECLARED NEAR
/// capacities are all equal (or number fewer than two) has nothing to pin
/// between: returns `None`, and the caller must not filter anything.
///
/// Otherwise returns `Some` of the smallest declared capacity that is `>=
/// estimated_tokens` (the tier the request's size selects), or the largest
/// declared capacity if the estimate doesn't fit any of them — mirroring the
/// "nothing fits: closest first" rule the capacity sort already applies.
///
/// Pure and pool-free so it can be unit-tested directly. The caller (the
/// retry loop in `mod.rs`) skips NEAR candidates whose declared capacity
/// differs from the returned one, with an exception for the existing
/// context-length-400 fall-through (module docs above).
pub(crate) fn pin_near_tier_for_low_priority(
    candidates: &[(bool, Option<u32>)],
    estimated_tokens: u32,
) -> Option<u32> {
    let mut near_capacities: Vec<u32> = candidates
        .iter()
        .filter(|(is_near, _)| *is_near)
        .filter_map(|(_, cap)| *cap)
        .collect();
    near_capacities.sort_unstable();
    near_capacities.dedup();

    if near_capacities.len() < 2 {
        return None;
    }

    Some(
        near_capacities
            .iter()
            .copied()
            .find(|&cap| cap >= estimated_tokens)
            .unwrap_or_else(|| *near_capacities.last().expect("checked len >= 2 above")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(json: &str) -> serde_json::Value {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn expand_without_provider_config_is_identity() {
        let out = expand_inference_endpoints("m", "https://m.example", Some(131072), None);
        assert_eq!(
            out,
            vec![(
                "m".to_string(),
                "https://m.example".to_string(),
                Some(131072)
            )]
        );
    }

    #[test]
    fn expand_without_long_context_key_is_identity() {
        let pc = cfg(r#"{"something_else": true}"#);
        let out = expand_inference_endpoints("m", "https://m.example", Some(131072), Some(&pc));
        assert_eq!(
            out,
            vec![(
                "m".to_string(),
                "https://m.example".to_string(),
                Some(131072)
            )]
        );
    }

    #[test]
    fn expand_long_context_adds_second_endpoint_and_overrides_base_capacity() {
        let pc = cfg(r#"{"long_context": {
                "inference_url": "https://m-long.example",
                "max_context_tokens": 1048576,
                "base_max_context_tokens": 262144
            }}"#);
        // Catalog context_length stays the customer-facing 1M; the base
        // fleet's declared capacity comes from base_max_context_tokens.
        let out = expand_inference_endpoints("m", "https://m.example", Some(1048576), Some(&pc));
        assert_eq!(
            out,
            vec![
                (
                    "m".to_string(),
                    "https://m.example".to_string(),
                    Some(262144)
                ),
                (
                    "m".to_string(),
                    "https://m-long.example".to_string(),
                    Some(1048576)
                ),
            ]
        );
    }

    #[test]
    fn expand_long_capacity_defaults_to_catalog_context_length() {
        // max_context_tokens omitted → catalog context_length (the long
        // tier's window) fills in; base_max_context_tokens is still required.
        let pc = cfg(r#"{"long_context": {
                "inference_url": "https://m-long.example",
                "base_max_context_tokens": 262144
            }}"#);
        let out = expand_inference_endpoints("m", "https://m.example", Some(1048576), Some(&pc));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].2, Some(262144));
        assert_eq!(out[1].2, Some(1048576));
    }

    #[test]
    fn expand_drops_invalid_long_blocks_without_touching_the_base_entry() {
        for pc in [
            // No URL / empty URL / same URL as base.
            cfg(
                r#"{"long_context": {"max_context_tokens": 1048576, "base_max_context_tokens": 262144}}"#,
            ),
            cfg(r#"{"long_context": {"inference_url": "", "base_max_context_tokens": 262144}}"#),
            cfg(
                r#"{"long_context": {"inference_url": "https://m.example", "base_max_context_tokens": 262144}}"#,
            ),
            // Missing base capacity: both tiers would sort as equals and
            // round-robin short traffic onto the single long host.
            cfg(r#"{"long_context": {"inference_url": "https://m-long.example"}}"#),
            // base >= long: same failure mode.
            cfg(
                r#"{"long_context": {"inference_url": "https://m-long.example", "base_max_context_tokens": 1048576}}"#,
            ),
            // Invalid capacity values.
            cfg(
                r#"{"long_context": {"inference_url": "https://m-long.example", "max_context_tokens": 0, "base_max_context_tokens": -5}}"#,
            ),
        ] {
            let out =
                expand_inference_endpoints("m", "https://m.example", Some(1048576), Some(&pc));
            assert_eq!(
                out,
                vec![(
                    "m".to_string(),
                    "https://m.example".to_string(),
                    Some(1048576)
                )],
                "invalid long block must leave the identity expansion for {pc}"
            );
        }
    }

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
    fn systemone_requirement_counts_text_and_a_flat_cost_per_asset() {
        let request =
            |state: &str, assets: serde_json::Value| -> inference_providers::SystemOneRequest {
                let mut body = serde_json::json!({
                    "model": "m",
                    "state": state,
                    "questions": {"q": {"type": "noul", "instructions": "i"}}
                });
                if !assets.is_null() {
                    body["assets"] = assets;
                }
                serde_json::from_value(body).unwrap()
            };
        let small = systemone_requirement(&request("s", serde_json::Value::Null));
        let large = systemone_requirement(&request(&"a".repeat(40_000), serde_json::Value::Null));
        // 40_000 more bytes of text: about 10_000 more tokens before the
        // safety factor.
        assert!(large >= small + 10_000, "small {small}, large {large}");
        assert!(
            large >= (10_000.0 * safety_factor()) as u64,
            "text is scaled by the safety factor"
        );

        // An image asset costs the flat media amount, not its base64 bytes.
        let with_image = systemone_requirement(&request(
            "s",
            serde_json::json!({"img": {"format": "png", "data_base64": "A".repeat(400_000)}}),
        ));
        assert_eq!(with_image, small + media_part_tokens());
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
    fn pin_near_tier_keeps_smallest_fitting_near_capacity() {
        let candidates = [
            (true, Some(262_144)),
            (true, Some(1_048_576)),
            (false, Some(1_048_576)),
        ];
        assert_eq!(
            pin_near_tier_for_low_priority(&candidates, 10_000),
            Some(262_144)
        );
    }

    #[test]
    fn pin_near_tier_keeps_largest_capacity_when_nothing_fits() {
        let candidates = [
            (true, Some(262_144)),
            (true, Some(1_048_576)),
            (false, Some(1_048_576)),
        ];
        assert_eq!(
            pin_near_tier_for_low_priority(&candidates, 2_000_000),
            Some(1_048_576)
        );
    }

    #[test]
    fn pin_near_tier_is_noop_with_one_distinct_near_capacity() {
        // Two NEAR candidates at the same capacity: nothing to pin between.
        let candidates = [(true, Some(262_144)), (true, Some(262_144)), (false, None)];
        assert_eq!(pin_near_tier_for_low_priority(&candidates, 10_000), None);
    }

    #[test]
    fn pin_near_tier_is_noop_with_a_single_near_candidate() {
        let candidates = [(true, Some(262_144)), (false, Some(1_048_576))];
        assert_eq!(pin_near_tier_for_low_priority(&candidates, 10_000), None);
    }

    #[test]
    fn pin_near_tier_ignores_undeclared_capacity_phantom_tier() {
        // A NEAR candidate with NO declared capacity must never be treated as
        // a distinct (u32::MAX) tier to pin away from — only declared
        // capacities create tiers (mirrors `refine_context_requirement`'s
        // `distinct` set). With only one DECLARED NEAR capacity here, there
        // is nothing to pin between, regardless of the estimate, and the
        // caller must keep the undeclared-capacity candidate.
        let candidates = [(true, Some(262_144)), (true, None)];
        assert_eq!(pin_near_tier_for_low_priority(&candidates, 2_000_000), None);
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
    /// flat media part: a large payload there needs the long tier (above a 262,144-token
    /// base window, the largest declared base capacity in the catalog example).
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
            assert!(estimate > threshold, "{}", &body.to_string()[..60]);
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
