//! Walk `CompletionMessage` content, pull out the text fragments that need
//! to be sent to the PII detector, and write the redacted text back in.
//!
//! Message content in [`crate::completions::ports::CompletionMessage`] is a
//! `serde_json::Value`:
//! - `Value::String(s)` for simple text
//! - `Value::Array([{"type":"text","text":s}, …])` for multimodal parts
//!
//! Only text fragments are extracted; non-text parts (image_url, audio,
//! video, file) pass through unchanged. Order is preserved so the indices
//! returned to the detector match the indices we write back.

use crate::completions::ports::CompletionMessage;

/// A reference into a `CompletionMessage` that points at a single text
/// fragment. Pairs 1:1 with an entry in the texts vec we hand to the
/// detector.
#[derive(Debug, Clone)]
pub enum TextRef {
    /// `messages[msg_idx].content` is a `Value::String`.
    Whole { msg_idx: usize },
    /// `messages[msg_idx].content[part_idx]["text"]` is a text part.
    Part { msg_idx: usize, part_idx: usize },
    /// `messages[msg_idx].tool_calls[tc_idx].arguments` — a JSON-encoded
    /// string from a prior assistant turn. In agent loops the user resubmits
    /// the model's previous tool_call as part of conversation history, and
    /// it can echo PII from the original prompt. We redact the whole
    /// arguments string as opaque text; minted dummies are category-shaped
    /// realistic values (e.g. `redacted1@example.com`) that fit inside
    /// the JSON string without needing JSON-escaping.
    ToolCallArg { msg_idx: usize, tc_idx: usize },
    /// `messages[msg_idx].reasoning_content` — prior-turn reasoning echoed
    /// back by the client, which can restate PII from the original prompt.
    Reasoning { msg_idx: usize },
}

/// Pull every text fragment from `messages` along with a reference for
/// writing it back. Non-text content (images, audio, etc.) is skipped.
pub fn collect_text_fragments(messages: &[CompletionMessage]) -> (Vec<TextRef>, Vec<String>) {
    let mut refs = Vec::new();
    let mut texts = Vec::new();

    for (msg_idx, msg) in messages.iter().enumerate() {
        match &msg.content {
            serde_json::Value::String(s) => {
                if !s.is_empty() {
                    refs.push(TextRef::Whole { msg_idx });
                    texts.push(s.clone());
                }
            }
            serde_json::Value::Array(parts) => {
                for (part_idx, part) in parts.iter().enumerate() {
                    if let Some(ty) = part.get("type").and_then(|v| v.as_str()) {
                        if ty == "text" {
                            if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                                if !text.is_empty() {
                                    refs.push(TextRef::Part { msg_idx, part_idx });
                                    texts.push(text.to_string());
                                }
                            }
                        }
                    }
                }
            }
            // Null / number / bool / object: ignore.
            _ => {}
        }

        // Also walk this message's tool_calls. An assistant message
        // resubmitted as conversation history can carry PII verbatim in
        // its `arguments` string (e.g. `{"to":"alice@example.com"}` from a
        // prior turn). Without this, agent loops leak the original email
        // upstream on every follow-up.
        if let Some(tcs) = &msg.tool_calls {
            for (tc_idx, tc) in tcs.iter().enumerate() {
                if !tc.arguments.is_empty() {
                    refs.push(TextRef::ToolCallArg { msg_idx, tc_idx });
                    texts.push(tc.arguments.clone());
                }
            }
        }

        // Prior-turn reasoning is client-supplied text like any other.
        if let Some(reasoning) = &msg.reasoning_content {
            if !reasoning.is_empty() {
                refs.push(TextRef::Reasoning { msg_idx });
                texts.push(reasoning.clone());
            }
        }
    }

    (refs, texts)
}

/// Write `redacted` back to the locations pointed at by `refs`. Lengths
/// must match (one redacted string per ref). Panics on mismatch — this is a
/// caller bug, not a runtime condition.
pub fn write_back(messages: &mut [CompletionMessage], refs: &[TextRef], redacted: Vec<String>) {
    assert_eq!(
        refs.len(),
        redacted.len(),
        "refs and redacted lengths must match"
    );

    for (r, new_text) in refs.iter().zip(redacted) {
        match r {
            TextRef::Whole { msg_idx } => {
                messages[*msg_idx].content = serde_json::Value::String(new_text);
            }
            TextRef::Part { msg_idx, part_idx } => {
                if let serde_json::Value::Array(parts) = &mut messages[*msg_idx].content {
                    if let Some(part) = parts.get_mut(*part_idx) {
                        if let Some(obj) = part.as_object_mut() {
                            obj.insert("text".to_string(), serde_json::Value::String(new_text));
                        }
                    }
                }
            }
            TextRef::ToolCallArg { msg_idx, tc_idx } => {
                if let Some(tcs) = &mut messages[*msg_idx].tool_calls {
                    if let Some(tc) = tcs.get_mut(*tc_idx) {
                        tc.arguments = new_text;
                    }
                }
            }
            TextRef::Reasoning { msg_idx } => {
                messages[*msg_idx].reasoning_content = Some(new_text);
            }
        }
    }
}

/// A single PII span as returned by the privacy-filter model. Byte offsets
/// are into the original UTF-8 text.
#[derive(Debug, Clone)]
pub struct Span {
    pub category: String,
    pub start: usize,
    pub end: usize,
}

/// Fold contiguous *or overlapping* same-category spans into one.
///
/// The privacy-filter frequently returns one PII as multiple adjacent
/// spans (e.g. `alice@example.com` → `(0..16, private_email)` +
/// `(16..20, private_email, ".com")`). Without merging, the model
/// receives two placeholders for a single logical entity, which can
/// cause it to issue two parallel tool calls (one per placeholder) or
/// to strip the dummy text.
///
/// Overlap is also handled: if the detector returns `(0..10)` and
/// `(5..15)` of the same category, naïvely keeping both would drop the
/// second via the cursor-overlap check in `redact_one`, leaking the
/// `10..15` region uncovered. Merging unions them into `(0..15)`.
///
/// Different-category overlaps fall through to `redact_one`'s
/// cursor-overlap dropper (the second is silently discarded).
fn merge_overlapping_same_category(mut spans: Vec<Span>) -> Vec<Span> {
    if spans.len() < 2 {
        return spans;
    }
    spans.sort_by_key(|s| s.start);
    let mut merged: Vec<Span> = Vec::with_capacity(spans.len());
    for span in spans {
        match merged.last_mut() {
            // Same category, AND either contiguous (`prev.end == span.start`)
            // or overlapping (`prev.end > span.start`). Union the bounds.
            Some(prev) if prev.category == span.category && prev.end >= span.start => {
                prev.end = prev.end.max(span.end);
            }
            _ => merged.push(span),
        }
    }
    merged
}

/// Apply detected spans to a text fragment, replacing each PII span with
/// a placeholder minted (or reused) on `map`. Adjacent same-category
/// spans are merged into one before minting.
///
/// `haystack` is the concatenation of every input text in the request;
/// minting refuses any dummy that already appears as a substring of it.
///
/// **Fail-closed on malformed input.** If the detector returns spans
/// whose byte offsets don't land on UTF-8 char boundaries, or whose
/// bounds are outside the input, this returns
/// `Err(AutoRedactError::Internal)` rather than silently passing the
/// raw text through (which would leak PII to the upstream provider).
pub fn redact_one(
    text: &str,
    spans: &[Span],
    map: &mut super::RedactionMap,
    haystack: &str,
) -> Result<String, super::AutoRedactError> {
    use super::AutoRedactError;
    if spans.is_empty() {
        return Ok(text.to_string());
    }
    let merged = merge_overlapping_same_category(spans.to_vec());
    let bytes = text.as_bytes();

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for span in merged {
        if span.start < cursor {
            // Overlapping with the previous span: drop the offending one.
            continue;
        }
        if span.end > bytes.len() || span.start > span.end {
            return Err(AutoRedactError::Internal(format!(
                "malformed span: start={} end={} text_len={}",
                span.start,
                span.end,
                bytes.len()
            )));
        }
        let (Some(before), Some(original)) =
            (text.get(cursor..span.start), text.get(span.start..span.end))
        else {
            return Err(AutoRedactError::Internal(
                "PII span boundary is not a UTF-8 char boundary".to_string(),
            ));
        };
        out.push_str(before);
        let dummy = map.lookup_or_mint(&span.category, original, |c| haystack.contains(c));
        out.push_str(&dummy);
        cursor = span.end;
    }
    if cursor < bytes.len() {
        let Some(tail) = text.get(cursor..) else {
            return Err(AutoRedactError::Internal(
                "PII span tail boundary is not a UTF-8 char boundary".to_string(),
            ));
        };
        out.push_str(tail);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_redact::RedactionMap;
    use serde_json::json;

    fn msg(role: &str, content: serde_json::Value) -> CompletionMessage {
        CompletionMessage {
            reasoning_content: None,
            role: role.to_string(),
            content,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    fn to_spans(spans: &[(&str, usize, usize)]) -> Vec<Span> {
        spans
            .iter()
            .map(|&(category, start, end)| Span {
                category: category.into(),
                start,
                end,
            })
            .collect()
    }

    #[test]
    fn collect_string_content() {
        let messages = vec![
            msg("system", json!("be terse")),
            msg("user", json!("hello world")),
        ];
        let (refs, texts) = collect_text_fragments(&messages);
        assert_eq!(texts, vec!["be terse", "hello world"]);
        assert!(matches!(refs[0], TextRef::Whole { msg_idx: 0 }));
        assert!(matches!(refs[1], TextRef::Whole { msg_idx: 1 }));
    }

    #[test]
    fn collect_skips_non_text_parts() {
        let messages = vec![msg(
            "user",
            json!([
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
                {"type": "text", "text": "and this"}
            ]),
        )];
        let (refs, texts) = collect_text_fragments(&messages);
        assert_eq!(texts, vec!["look at this", "and this"]);
        assert!(matches!(
            refs[0],
            TextRef::Part {
                msg_idx: 0,
                part_idx: 0
            }
        ));
        assert!(matches!(
            refs[1],
            TextRef::Part {
                msg_idx: 0,
                part_idx: 2
            }
        ));
    }

    #[test]
    fn write_back_round_trip() {
        let mut messages = vec![
            msg("user", json!("alpha")),
            msg(
                "user",
                json!([
                    {"type": "text", "text": "beta"},
                    {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "text", "text": "gamma"}
                ]),
            ),
        ];
        let (refs, texts) = collect_text_fragments(&messages);
        assert_eq!(texts.len(), 3);
        let new_texts = vec!["A".to_string(), "B".to_string(), "C".to_string()];
        write_back(&mut messages, &refs, new_texts);

        assert_eq!(messages[0].content, json!("A"));
        let arr = messages[1].content.as_array().unwrap();
        assert_eq!(arr[0]["text"], json!("B"));
        assert_eq!(arr[1]["type"], json!("image_url"), "image part untouched");
        assert_eq!(arr[2]["text"], json!("C"));
    }

    #[test]
    fn redact_one_redacts_spans_merging_only_same_category_neighbours() {
        const EMAIL: &str = "private_email";
        type Spans<'a> = &'a [(&'a str, usize, usize)];
        // (name, text, spans, output, dummies minted)
        let rows: [(&str, &str, Spans, &str, usize); 8] = [
            (
                "two addresses",
                "Email alice@example.com or bob@example.com",
                &[(EMAIL, 6, 23), (EMAIL, 27, 42)],
                "Email redacted1@example.com or redacted2@example.com",
                2,
            ),
            (
                "the same address twice gets one dummy",
                "to alice@x.com or alice@x.com again",
                &[(EMAIL, 3, 14), (EMAIL, 18, 29)],
                "to redacted1@example.com or redacted1@example.com again",
                1,
            ),
            // Which category would win is ambiguous, so the second span is dropped.
            (
                "overlapping spans of different categories",
                "Hello world",
                &[("private_name", 0, 5), (EMAIL, 2, 7)],
                "Redacted001 world",
                1,
            ),
            // The filter often splits one address into local part and ".com".
            (
                "adjacent spans of one category",
                "Email alice.chen@gmail.com today",
                &[(EMAIL, 6, 22), (EMAIL, 22, 26)],
                "Email redacted1@example.com today",
                1,
            ),
            // A UK-style phone does not collide with the minted `+1-555-01XX` form.
            (
                "adjacent spans of different categories",
                "info: alice@x.com+44-20-7946-0958 stuff",
                &[(EMAIL, 6, 17), ("private_phone", 17, 33)],
                "info: redacted1@example.com+1-555-0100 stuff",
                2,
            ),
            // Without the merge the bytes only the second span covers would leak.
            (
                "overlapping spans of one category",
                "Send to alice@x.com today",
                &[(EMAIL, 8, 15), (EMAIL, 12, 19)],
                "Send to redacted1@example.com today",
                1,
            ),
            (
                "spans with a gap",
                "alice@x.com and bob@y.org",
                &[(EMAIL, 0, 11), (EMAIL, 16, 25)],
                "redacted1@example.com and redacted2@example.com",
                2,
            ),
            ("no spans", "nothing private", &[], "nothing private", 0),
        ];
        for (name, text, spans, expected, minted) in rows {
            let mut map = RedactionMap::new();
            let out = redact_one(text, &to_spans(spans), &mut map, text)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(out, expected, "{name}");
            assert_eq!(map.len(), minted, "{name}");
        }
    }

    /// A span that cannot be applied is an error, never a pass-through of the original text.
    #[test]
    fn redact_one_fails_closed_on_a_bad_span() {
        for (name, text, start, end) in [
            // `é` is 2 bytes, so byte 2 is inside it.
            ("ends inside a character", "héllo", 0, 2),
            ("ends past the text", "short", 0, 999),
        ] {
            let mut map = RedactionMap::new();
            let spans = to_spans(&[("private_name", start, end)]);
            let got = redact_one(text, &spans, &mut map, text);
            assert!(
                matches!(got, Err(super::super::AutoRedactError::Internal(_))),
                "{name}: expected an Internal error"
            );
        }
    }

    #[test]
    fn collect_walks_assistant_tool_call_arguments() {
        // Agent-loop scenario: an assistant message carries a tool_call
        // whose arguments JSON echoes the user's PII from a prior turn.
        // Without walking this, the original email re-leaks upstream on
        // every follow-up.
        let messages = vec![
            CompletionMessage {
                reasoning_content: None,
                role: "user".to_string(),
                content: json!("Send a note to alice@example.com"),
                tool_call_id: None,
                tool_calls: None,
            },
            CompletionMessage {
                reasoning_content: None,
                role: "assistant".to_string(),
                content: json!(null),
                tool_call_id: None,
                tool_calls: Some(vec![crate::completions::ports::CompletionToolCall {
                    id: "call_1".to_string(),
                    name: "send_email".to_string(),
                    arguments: r#"{"to":"alice@example.com"}"#.to_string(),
                    thought_signature: None,
                }]),
            },
        ];
        let (refs, texts) = collect_text_fragments(&messages);
        assert_eq!(texts.len(), 2);
        assert_eq!(texts[0], "Send a note to alice@example.com");
        assert_eq!(texts[1], r#"{"to":"alice@example.com"}"#);
        assert!(matches!(refs[0], TextRef::Whole { msg_idx: 0 }));
        assert!(matches!(
            refs[1],
            TextRef::ToolCallArg {
                msg_idx: 1,
                tc_idx: 0
            }
        ));
    }

    #[test]
    fn write_back_updates_tool_call_arguments() {
        let mut messages = vec![CompletionMessage {
            reasoning_content: None,
            role: "assistant".to_string(),
            content: json!(null),
            tool_call_id: None,
            tool_calls: Some(vec![crate::completions::ports::CompletionToolCall {
                id: "call_1".to_string(),
                name: "send_email".to_string(),
                arguments: r#"{"to":"alice@example.com"}"#.to_string(),
                thought_signature: None,
            }]),
        }];
        write_back(
            &mut messages,
            &[TextRef::ToolCallArg {
                msg_idx: 0,
                tc_idx: 0,
            }],
            vec![r#"{"to":"<email1>"}"#.to_string()],
        );
        let tcs = messages[0].tool_calls.as_ref().unwrap();
        assert_eq!(tcs[0].arguments, r#"{"to":"<email1>"}"#);
    }
    #[test]
    fn reasoning_content_is_collected_and_written_back() {
        let mut messages = vec![
            CompletionMessage {
                role: "user".to_string(),
                content: serde_json::Value::String("email alice@example.com".to_string()),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            CompletionMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::Null,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: Some("The user is alice@example.com".to_string()),
            },
            CompletionMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::Null,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: Some(String::new()),
            },
        ];
        let (refs, texts) = collect_text_fragments(&messages);
        assert_eq!(texts.len(), 2, "empty reasoning is skipped: {texts:?}");
        assert!(matches!(refs[1], TextRef::Reasoning { msg_idx: 1 }));

        write_back(
            &mut messages,
            &refs,
            vec![
                "email redacted1@example.com".to_string(),
                "The user is redacted1@example.com".to_string(),
            ],
        );
        assert_eq!(
            messages[1].reasoning_content.as_deref(),
            Some("The user is redacted1@example.com")
        );
        assert_eq!(messages[2].reasoning_content.as_deref(), Some(""));
    }
}
