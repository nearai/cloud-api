//! The input estimate of a request body, counted while the body is parsed: nothing of the
//! request's content is collected into a `Vec`, a `Map` or a `Value`.
//!
//! [`RequirementCounter`] reads the fields the estimate counts (see [`body_requirement`]) one
//! by one from any serde deserializer. Each value is summarized in a single pass into a few
//! counters (the bytes of text it carries, the bytes of parts of unknown shape, its media
//! parts, its compact JSON length), and the parent combines the summaries by the rules of
//! [`body_requirement`]. Memory use is a fixed-size summary per nesting level.
//!
//! A top-level field that is neither counted nor one of the [`HEAD_SCALAR_KEYS`] adds its
//! compact length to a separate count of unrecognised bytes, estimated at bytes/3 like any
//! value of unknown shape. That count enters [`RequirementCounter::requirement`] only, not the
//! billing estimate.
//!
//! Duplicate keys inside a nested object: the fields the rules look up (`content`, `text`,
//! `type`, `source`, ...) keep the last occurrence, as a parsed JSON object does. The compact
//! length of an object that repeats a key counts every occurrence, so such a body is
//! estimated at no less than its parsed form would be.

use std::fmt;

use serde::de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};

use super::context_routing::{
    media_part_tokens, requirement, serialized_len, InputEstimate, MEDIA_PART_TYPES,
};

/// The top-level body fields the estimate counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountedField {
    Messages,
    Input,
    System,
    Instructions,
    Prompt,
    Query,
    Documents,
    Text1,
    Text2,
    Tools,
    ToolChoice,
    State,
    Questions,
    Assets,
    EncryptedRequest,
}

impl CountedField {
    /// The counted field a top-level key names, if it names one.
    pub fn of(key: &str) -> Option<Self> {
        Some(match key {
            "messages" => Self::Messages,
            "input" => Self::Input,
            "system" => Self::System,
            "instructions" => Self::Instructions,
            "prompt" => Self::Prompt,
            "query" => Self::Query,
            "documents" => Self::Documents,
            "text_1" => Self::Text1,
            "text_2" => Self::Text2,
            "tools" => Self::Tools,
            "tool_choice" => Self::ToolChoice,
            "state" => Self::State,
            "questions" => Self::Questions,
            "assets" => Self::Assets,
            "encrypted_request" => Self::EncryptedRequest,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Messages => "messages",
            Self::Input => "input",
            Self::System => "system",
            Self::Instructions => "instructions",
            Self::Prompt => "prompt",
            Self::Query => "query",
            Self::Documents => "documents",
            Self::Text1 => "text_1",
            Self::Text2 => "text_2",
            Self::Tools => "tools",
            Self::ToolChoice => "tool_choice",
            Self::State => "state",
            Self::Questions => "questions",
            Self::Assets => "assets",
            Self::EncryptedRequest => "encrypted_request",
        }
    }

    fn bit(self) -> u16 {
        1 << self as u16
    }
}

/// The top-level keys that are read as scalars (the model, the output caps, the number of
/// choices, the stream flag) and so add nothing to the estimate. Every other key that is not a
/// [`CountedField`] counts by its size.
pub const HEAD_SCALAR_KEYS: [&str; 6] = [
    "model",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "n",
    "stream",
];

/// Reads the counted fields of one body and gives its [`requirement`].
#[derive(Default)]
pub struct RequirementCounter {
    seen: u16,
    counts: Counts,
    messages: u64,
    encrypted_len: Option<usize>,
    /// Compact bytes of the top-level fields that are not recognised.
    unrecognised: usize,
}

/// The document parts read whose source is not text or content carried inline: a base64 source
/// can be counted upstream, any other (a url, a file, a type not known here) cannot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemoteDocuments {
    pub base64: u64,
    pub other: u64,
}

impl RemoteDocuments {
    pub fn any(self) -> bool {
        self.base64 + self.other > 0
    }
}

impl RequirementCounter {
    /// Counts the value of `field`. A field read twice is a data error, as a repeated key of
    /// a derived struct is. A JSON `null` counts as absent.
    pub fn read<'de, D: Deserializer<'de>>(
        &mut self,
        field: CountedField,
        value: D,
    ) -> Result<(), D::Error> {
        if self.seen & field.bit() != 0 {
            return Err(D::Error::duplicate_field(field.name()));
        }
        self.seen |= field.bit();
        let summary = SummarySeed.deserialize(value)?;
        if summary.is_null {
            return Ok(());
        }
        match field {
            CountedField::Messages => {
                if summary.elements.is_some() {
                    self.add_fold(summary.as_messages);
                }
            }
            CountedField::Input => {
                if summary.elements.is_some() {
                    self.add_fold(summary.as_input);
                } else {
                    self.counts.add(summary.content);
                }
            }
            CountedField::System
            | CountedField::Instructions
            | CountedField::Prompt
            | CountedField::Query
            | CountedField::Documents
            | CountedField::Text1
            | CountedField::Text2 => self.counts.add(summary.content),
            CountedField::Tools
            | CountedField::ToolChoice
            | CountedField::State
            | CountedField::Questions => self.counts.text += summary.ser_len,
            // System One sends `assets` as an object, one entry per asset.
            CountedField::Assets => {
                self.counts.media += summary.elements.or(summary.entries).unwrap_or(0) as u64
            }
            CountedField::EncryptedRequest => {
                self.encrypted_len = summary.string.map(|(len, _)| len);
            }
        }
        Ok(())
    }

    /// The document parts read so far whose source is not inline text.
    pub fn remote_documents(&self) -> RemoteDocuments {
        RemoteDocuments {
            base64: self.counts.docs_base64,
            other: self.counts.docs_other,
        }
    }

    /// A seed that reads the value of `field` into this counter, for a map visitor that
    /// meets the field among others.
    pub fn field_seed(&mut self, field: CountedField) -> FieldSeed<'_> {
        FieldSeed {
            counter: self,
            field,
        }
    }

    /// Adds the length in bytes of the value of a top-level field that is neither counted nor a
    /// head scalar. A caller leaves out a `null` value, which counts as absent. A repeated key
    /// counts at each occurrence.
    ///
    /// The request path passes the length of the raw value as the body spells it, so
    /// whitespace inside the value counts; a parsed body passes its compact length. The two
    /// agree for a compact body only.
    pub fn add_unrecognised(&mut self, len: usize) {
        self.unrecognised += len;
    }

    fn add_fold(&mut self, fold: Fold) {
        self.counts.add(fold.counts);
        self.messages += fold.messages;
    }

    /// Whether the body read is an E2EE v4 envelope: an `encrypted_request` and no messages.
    /// The one rule that decides when [`Self::requirement`] counts the encrypted request.
    pub fn is_encrypted_envelope(&self) -> bool {
        self.encrypted_len.is_some() && self.messages == 0
    }

    /// The estimate of the fields read: text at bytes/4, a part of unknown shape at its
    /// serialized bytes/3 (a conservative rule: more tokens per byte than text), a flat cost
    /// per media part and per message.
    pub fn requirement(self) -> u64 {
        let unrecognised = (self.unrecognised / 3) as u64;
        let mut estimate = self.estimate(true);
        estimate.countable_tokens = estimate.countable_tokens.saturating_add(unrecognised);
        requirement(&estimate)
    }

    /// The same estimate as [`Self::requirement`] in raw tokens, for billing: no safety
    /// factor, and replayed `reasoning` input items do not count (as in the chat billing
    /// estimate).
    pub fn raw_tokens(self) -> u64 {
        let estimate = self.estimate(false);
        estimate
            .countable_tokens
            .saturating_add(estimate.uncounted_tokens)
    }

    fn estimate(mut self, with_replayed_reasoning: bool) -> InputEstimate {
        if let Some(len) = self.encrypted_len.filter(|_| self.messages == 0) {
            self.counts.text += (len / 2).saturating_sub(128);
        }
        let reasoning = if with_replayed_reasoning {
            self.counts.reasoning_item
        } else {
            0
        };
        InputEstimate {
            countable_tokens: (self.counts.text / 4 + (self.counts.opaque + reasoning) / 3) as u64,
            uncounted_tokens: self.counts.media * media_part_tokens() + self.messages * 4,
        }
    }
}

/// See [`RequirementCounter::field_seed`].
pub struct FieldSeed<'a> {
    counter: &'a mut RequirementCounter,
    field: CountedField,
}

impl<'de> DeserializeSeed<'de> for FieldSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.counter.read(self.field, deserializer)
    }
}

/// [`requirement`] of a request as its JSON body reads, before any route has parsed it: the
/// caller's estimate that admission compares with the organization's context limit.
/// It counts what the typed chat estimate counts for a chat request (message text, tool
/// calls, prior reasoning, tool definitions and choice, a flat cost per media part,
/// per-message overhead, the encrypted payload of an E2EE v4 body), the title, context and
/// inline images of a document part, which the typed estimate leaves out, and, for the other request
/// shapes, the text fields that occupy the window: Anthropic `system`, Responses `input` and
/// `instructions`, text-completion `prompt`, System One `state` and `questions` (with a flat
/// cost per asset), and the `input`, `query`, `documents`, `text_1`, `text_2` of the
/// embedding, rerank, score and privacy routes. Any other top-level field, except the scalar
/// [`HEAD_SCALAR_KEYS`], counts by its compact size at bytes/3. A field that is `null` counts
/// as absent.
///
/// This reads an already parsed body; the request path counts while it parses the bytes
/// ([`RequirementCounter`]), by the same rules.
pub fn body_requirement(body: &serde_json::Value) -> u64 {
    counted(body).requirement()
}

/// The input estimate of a request for billing: the counts of [`body_requirement`] in raw
/// tokens (see [`RequirementCounter::raw_tokens`]); fields that are not recognised do not
/// count.
pub fn body_input_tokens(body: &serde_json::Value) -> u64 {
    counted(body).raw_tokens()
}

fn counted(body: &serde_json::Value) -> RequirementCounter {
    let mut counter = RequirementCounter::default();
    if let serde_json::Value::Object(fields) = body {
        for (key, value) in fields {
            // Reading a parsed value cannot fail.
            if let Some(field) = CountedField::of(key) {
                let _ = counter.read(field, value);
            } else if !HEAD_SCALAR_KEYS.contains(&key.as_str()) && !value.is_null() {
                counter.add_unrecognised(serialized_len(value));
            }
        }
    }
    counter
}

#[derive(Clone, Copy, Default)]
struct Counts {
    text: usize,
    opaque: usize,
    /// Serialized bytes of replayed `reasoning` input items: counted like opaque parts for
    /// routing, left out of the billing estimate.
    reasoning_item: usize,
    media: u64,
    /// Document parts with a base64 source, and with a url or file source.
    docs_base64: u64,
    docs_other: u64,
}

impl Counts {
    fn text(len: usize) -> Self {
        Self {
            text: len,
            ..Self::default()
        }
    }

    fn opaque(len: usize) -> Self {
        Self {
            opaque: len,
            ..Self::default()
        }
    }

    fn add(&mut self, other: Counts) {
        self.text += other.text;
        self.opaque += other.opaque;
        self.reasoning_item += other.reasoning_item;
        self.media += other.media;
        self.docs_base64 += other.docs_base64;
        self.docs_other += other.docs_other;
    }
}

/// What a list reads as: its counts and the messages it holds.
#[derive(Clone, Copy, Default)]
struct Fold {
    counts: Counts,
    messages: u64,
}

/// What a string says about the part it is the `type` of (or about a document source).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Media,
    Document,
    SourceBase64,
    ToolResult,
    ToolUse,
    FunctionCall,
    CustomToolCall,
    FunctionCallOutput,
    Reasoning,
    SourceText,
    SourceContent,
    Other,
}

fn kind_of(value: &str) -> Kind {
    match value {
        "tool_result" => Kind::ToolResult,
        "tool_use" => Kind::ToolUse,
        "function_call" => Kind::FunctionCall,
        "custom_tool_call" => Kind::CustomToolCall,
        "function_call_output" | "custom_tool_call_output" => Kind::FunctionCallOutput,
        "reasoning" => Kind::Reasoning,
        "text" => Kind::SourceText,
        "content" => Kind::SourceContent,
        "base64" => Kind::SourceBase64,
        "document" => Kind::Document,
        other if MEDIA_PART_TYPES.contains(&other) => Kind::Media,
        _ => Kind::Other,
    }
}

/// Where a value read as a document `source` keeps the document. Anything not known to be
/// base64 or inline is `Elsewhere`, so its size is never taken for known.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SourcePlace {
    Base64,
    Inline,
    #[default]
    Elsewhere,
}

/// Everything a parent needs to know about one value, whatever role it turns out to play.
#[derive(Default)]
struct Summary {
    is_null: bool,
    /// The length of the value serialized compactly.
    ser_len: usize,
    /// For a string: its length in bytes and its kind.
    string: Option<(usize, Kind)>,
    /// What the value adds as a content value (a string, or a list of parts).
    content: Counts,
    /// What the value adds as one part.
    part: Counts,
    /// For an array: its length.
    elements: Option<usize>,
    /// For an object: its number of keys.
    entries: Option<usize>,
    /// For an array: what its elements add read as messages, and read as Responses `input`
    /// entries.
    as_messages: Fold,
    as_input: Fold,
    /// For an object: what its `content` adds as a content value, if it has one.
    content_field: Option<Counts>,
    /// For an object: the serialized length of its `tool_calls`, if it has them.
    tool_calls_len: Option<usize>,
    /// For an object: the length of its `reasoning_content` string.
    reasoning_len: Option<usize>,
    /// For an object read as a document `source`: what it carries inline.
    as_source: Option<Counts>,
    /// Read as a document `source`: where the document is.
    source_place: SourcePlace,
}

impl Summary {
    fn scalar(ser_len: usize) -> Self {
        Self {
            ser_len,
            content: Counts::opaque(ser_len),
            part: Counts::opaque(ser_len),
            ..Self::default()
        }
    }
}

struct SummarySeed;

impl<'de> DeserializeSeed<'de> for SummarySeed {
    type Value = Summary;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Summary, D::Error> {
        deserializer.deserialize_any(SummaryVisitor)
    }
}

struct SummaryVisitor;

impl<'de> Visitor<'de> for SummaryVisitor {
    type Value = Summary;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_unit<E>(self) -> Result<Summary, E> {
        Ok(Summary {
            is_null: true,
            part: Counts::opaque(4),
            ser_len: 4,
            ..Summary::default()
        })
    }

    fn visit_bool<E>(self, value: bool) -> Result<Summary, E> {
        Ok(Summary::scalar(if value { 4 } else { 5 }))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Summary, E> {
        Ok(Summary::scalar(serialized_len(&value)))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Summary, E> {
        Ok(Summary::scalar(serialized_len(&value)))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Summary, E> {
        Ok(Summary::scalar(serialized_len(&value)))
    }

    fn visit_str<E>(self, value: &str) -> Result<Summary, E> {
        Ok(Summary {
            ser_len: serialized_len(&value),
            string: Some((value.len(), kind_of(value))),
            content: Counts::text(value.len()),
            part: Counts::text(value.len()),
            ..Summary::default()
        })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Summary, A::Error> {
        let mut summary = Summary {
            ser_len: 2,
            elements: Some(0),
            ..Summary::default()
        };
        let mut count = 0usize;
        while let Some(element) = seq.next_element_seed(SummarySeed)? {
            summary.ser_len += element.ser_len + usize::from(count > 0);
            count += 1;
            summary.content.add(element.part);
            // As a message: its content, tool calls and prior reasoning.
            summary.as_messages.messages += 1;
            if let Some(content) = element.content_field {
                summary.as_messages.counts.add(content);
            }
            summary.as_messages.counts.text +=
                element.tool_calls_len.unwrap_or(0) + element.reasoning_len.unwrap_or(0);
            // As a Responses input entry: a message when it has `content`, else a part.
            match element.content_field {
                Some(content) => {
                    summary.as_input.messages += 1;
                    summary.as_input.counts.add(content);
                }
                None => summary.as_input.counts.add(element.part),
            }
        }
        summary.elements = Some(count);
        summary.part = Counts::opaque(summary.ser_len);
        Ok(summary)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Summary, A::Error> {
        let mut ser_len = 2usize;
        let mut count = 0usize;
        let mut type_kind = None;
        let mut text_field = None;
        let mut content_field = None;
        let mut data_len = None;
        let mut source = None;
        let mut source_place = SourcePlace::default();
        let mut labels_len = [0usize; 2];
        let mut input_len = None;
        let mut input_text = None;
        let mut name_len = None;
        let mut arguments_len = None;
        let mut output = None;
        let mut tool_calls_len = None;
        let mut reasoning_len = None;
        while let Some(key) = map.next_key_seed(KeySeed)? {
            let value = map.next_value_seed(SummarySeed)?;
            ser_len += key.ser_len + 1 + value.ser_len + usize::from(count > 0);
            count += 1;
            // A repeated key replaces the earlier value, as in a parsed object.
            let string_len = value.string.map(|(len, _)| len);
            match key.field {
                Key::Type => type_kind = value.string.map(|(_, kind)| kind),
                Key::Text => text_field = string_len,
                Key::Content => {
                    content_field = Some(value.content);
                }
                Key::Data => data_len = string_len,
                Key::Source => {
                    source = value.as_source;
                    source_place = value.source_place;
                }
                Key::Title => labels_len[0] = string_len.unwrap_or(0),
                Key::Context => labels_len[1] = string_len.unwrap_or(0),
                Key::Input => {
                    input_len = Some(value.ser_len);
                    input_text = string_len;
                }
                Key::Name => name_len = string_len,
                Key::Arguments => arguments_len = string_len,
                Key::Output => output = Some(value.content),
                Key::ToolCalls => tool_calls_len = Some(value.ser_len),
                Key::ReasoningContent => reasoning_len = string_len,
                Key::Other => {}
            }
        }
        // One part: text, media, a tool call or result (Anthropic `tool_use`/`tool_result`,
        // Responses `function_call`/`function_call_output`) counted by the text it carries, or
        // anything else by its serialized length.
        let kind = type_kind.unwrap_or(Kind::Other);
        let part = if matches!(kind, Kind::Media | Kind::Document) || source.is_some() {
            // A document or other media part: what its source holds inline, else the flat media
            // cost, plus the text beside it.
            let mut counts = source.unwrap_or(Counts {
                media: 1,
                ..Counts::default()
            });
            counts.text += text_field.unwrap_or(0) + labels_len[0] + labels_len[1];
            // A document is flagged by its source, whatever else sits beside it.
            if kind == Kind::Document {
                counts.docs_base64 += u64::from(source_place == SourcePlace::Base64);
                counts.docs_other += u64::from(source_place == SourcePlace::Elsewhere);
            }
            counts
        } else if let Some(len) = text_field {
            Counts::text(len)
        } else {
            match kind {
                Kind::ToolResult => content_field.unwrap_or_default(),
                Kind::ToolUse => Counts::text(input_len.unwrap_or(0)),
                Kind::FunctionCall => {
                    Counts::text(name_len.unwrap_or(0) + arguments_len.unwrap_or(0))
                }
                Kind::CustomToolCall => {
                    Counts::text(name_len.unwrap_or(0) + input_text.unwrap_or(0))
                }
                Kind::FunctionCallOutput => output.unwrap_or_default(),
                Kind::Reasoning => Counts {
                    reasoning_item: ser_len,
                    ..Counts::default()
                },
                _ => Counts::opaque(ser_len),
            }
        };
        Ok(Summary {
            entries: Some(count),
            ser_len,
            content: part,
            part,
            content_field,
            tool_calls_len,
            reasoning_len,
            // A `source` object carries its content inline as a `text` source (its `data`) or
            // a `content` source (a string, or a list of blocks). One without text or media
            // carries nothing inline, so its part keeps the flat media cost.
            as_source: match type_kind {
                Some(Kind::SourceText) => data_len.map(Counts::text),
                Some(Kind::SourceContent) => content_field.filter(|c| c.text > 0 || c.media > 0),
                _ => None,
            },
            source_place: match type_kind {
                Some(Kind::SourceBase64) => SourcePlace::Base64,
                Some(Kind::SourceText | Kind::SourceContent) => SourcePlace::Inline,
                _ => SourcePlace::Elsewhere,
            },
            ..Summary::default()
        })
    }
}

/// The keys of an object whose value the rules look at.
#[derive(Clone, Copy)]
enum Key {
    Type,
    Text,
    Content,
    Data,
    Source,
    Title,
    Context,
    Input,
    Name,
    Arguments,
    Output,
    ToolCalls,
    ReasoningContent,
    Other,
}

struct KeyRead {
    field: Key,
    /// The key serialized, quotes included.
    ser_len: usize,
}

struct KeySeed;

impl<'de> DeserializeSeed<'de> for KeySeed {
    type Value = KeyRead;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<KeyRead, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for KeySeed {
    type Value = KeyRead;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("an object key")
    }

    fn visit_str<E>(self, key: &str) -> Result<KeyRead, E> {
        let field = match key {
            "type" => Key::Type,
            "text" => Key::Text,
            "content" => Key::Content,
            "data" => Key::Data,
            "source" => Key::Source,
            "title" => Key::Title,
            "context" => Key::Context,
            "input" => Key::Input,
            "name" => Key::Name,
            "arguments" => Key::Arguments,
            "output" => Key::Output,
            "tool_calls" => Key::ToolCalls,
            "reasoning_content" => Key::ReasoningContent,
            _ => Key::Other,
        };
        Ok(KeyRead {
            field,
            ser_len: serialized_len(&key),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde::de::IgnoredAny;
    use serde_json::{json, Value};

    use super::*;

    /// The estimate as it was computed before the counting was streamed: the counted fields
    /// of the body (a `null` field is absent) read from a `Value`. The counts are the oracle
    /// of the equivalence tests below.
    fn reference_counts(body: &serde_json::Value) -> (usize, usize, u64, u64, usize) {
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
        size.media_parts += match body.get("assets") {
            Some(Value::Object(assets)) => assets.len(),
            assets => items(assets).len(),
        } as u64;
        if size.messages == 0 {
            if let Some(encrypted) = body.get("encrypted_request").and_then(|v| v.as_str()) {
                size.text_bytes += (encrypted.len() / 2).saturating_sub(128);
            }
        }
        // Every other key, but the scalar head keys, counts by its compact size; null is absent.
        let unrecognised = body.as_object().map_or(0, |fields| {
            fields
                .iter()
                .filter(|(key, value)| {
                    CountedField::of(key).is_none()
                        && !HEAD_SCALAR_KEYS.contains(&key.as_str())
                        && !value.is_null()
                })
                .map(|(_, value)| serialized_len(value))
                .sum()
        });
        (
            size.text_bytes,
            size.opaque_bytes,
            size.media_parts,
            size.messages,
            unrecognised,
        )
    }

    /// The content a document part's `source` carries inline, if it does.
    fn inline_source(part: &Value) -> Option<&Value> {
        let source = part.get("source")?;
        match source.get("type")?.as_str()? {
            "text" => source.get("data").filter(|data| data.is_string()),
            "content" => source.get("content").filter(|content| {
                let mut inline = BodySize::default();
                inline.content(content);
                inline.text_bytes > 0 || inline.media_parts > 0
            }),
            _ => None,
        }
    }

    /// What the reference has counted so far.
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
            } else if MEDIA_PART_TYPES.contains(&kind) || inline_source(part).is_some() {
                match inline_source(part) {
                    Some(inline) => self.content(inline),
                    None => self.media_parts += 1,
                }
                for field in ["text", "title", "context"] {
                    self.text_bytes += part.get(field).and_then(|t| t.as_str()).map_or(0, str::len);
                }
            } else if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                self.text_bytes += text.len();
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
            } else if kind == "custom_tool_call" {
                for field in ["name", "input"] {
                    if let Some(text) = part.get(field).and_then(|v| v.as_str()) {
                        self.text_bytes += text.len();
                    }
                }
            } else if kind == "function_call_output" || kind == "custom_tool_call_output" {
                if let Some(output) = part.get("output") {
                    self.content(output);
                }
            } else {
                self.opaque_bytes += serialized_len(part);
            }
        }
    }

    /// The fields of a parsed body that count, as the request path reads them: the counted and
    /// the unrecognised ones; `null` is absent.
    fn counted_fields(body: &Value) -> Value {
        let fields = body.as_object().expect("an object body");
        Value::Object(
            fields
                .iter()
                .filter(|(key, value)| {
                    !HEAD_SCALAR_KEYS.contains(&key.as_str()) && !value.is_null()
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        )
    }

    struct Top;

    impl<'de> Visitor<'de> for Top {
        type Value = RequirementCounter;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut counter = RequirementCounter::default();
            while let Some(key) = map.next_key::<String>()? {
                match CountedField::of(&key) {
                    Some(field) => map.next_value_seed(counter.field_seed(field))?,
                    None if HEAD_SCALAR_KEYS.contains(&key.as_str()) => {
                        map.next_value::<IgnoredAny>()?;
                    }
                    None => {
                        let value = map.next_value::<Value>()?;
                        if !value.is_null() {
                            counter.add_unrecognised(serialized_len(&value));
                        }
                    }
                }
            }
            Ok(counter)
        }
    }

    fn streamed(body: &str) -> Result<RequirementCounter, serde_json::Error> {
        let mut de = serde_json::Deserializer::from_str(body);
        let counter = de.deserialize_map(Top)?;
        de.end()?;
        Ok(counter)
    }

    fn counts_of(counter: &RequirementCounter) -> (usize, usize, u64, u64, usize) {
        let mut counts = counter.counts;
        if counter.messages == 0 {
            if let Some(len) = counter.encrypted_len {
                counts.text += (len / 2).saturating_sub(128);
            }
        }
        // The reference reads a replayed reasoning item as an opaque part.
        (
            counts.text,
            counts.opaque + counts.reasoning_item,
            counts.media,
            counter.messages,
            counter.unrecognised,
        )
    }

    /// The streamed counts equal the reference's, and so do the estimates, including the
    /// estimate of the same body read from a parsed value.
    fn assert_same(label: &str, body: &str) {
        let parsed: Value = serde_json::from_str(body).unwrap();
        let fields = counted_fields(&parsed);
        let expected = reference_counts(&fields);
        let counter = streamed(body).unwrap();
        assert_eq!(counts_of(&counter), expected, "{label}");
        let reference = requirement(&InputEstimate {
            countable_tokens: (expected.0 / 4 + expected.1 / 3 + expected.4 / 3) as u64,
            uncounted_tokens: expected.2 * media_part_tokens() + expected.3 * 4,
        });
        assert_eq!(counter.requirement(), reference, "{label}");
        assert_eq!(body_requirement(&parsed), reference, "{label} (parsed)");
    }

    fn text(len: usize) -> String {
        "x".repeat(len)
    }

    #[test]
    fn the_streamed_counts_equal_the_reference_on_representative_bodies() {
        let big = text(4000);
        let cases: Vec<(&str, String)> = vec![
            ("empty", "{}".into()),
            (
                "chat string content",
                json!({"messages": [{"role": "user", "content": big}]}).to_string(),
            ),
            (
                "chat parts, media, unknown part",
                json!({"messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": "data:x"}},
                        {"type": "input_audio", "input_audio": {"data": "AA"}},
                        {"type": "a_future_part", "payload": [1, 2.5, true, null, "é"]},
                        "a bare string part",
                        7, null, [1, 2], {}
                    ]}
                ]})
                .to_string(),
            ),
            (
                "chat tool calls, reasoning, null tool_calls",
                json!({"messages": [
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                    {"role": "assistant", "content": "a", "reasoning_content": text(40), "tool_calls": null},
                    {"role": "assistant", "reasoning_content": 5},
                    "not an object", 3, null
                ]})
                .to_string(),
            ),
            (
                "responses input items",
                json!({"input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "hi"}, {"type": "input_image"}]},
                    {"type": "function_call", "call_id": "c", "name": "fn", "arguments": text(30)},
                    {"type": "function_call_output", "call_id": "c", "output": text(50)},
                    {"type": "function_call_output", "output": [{"type": "text", "text": "t"}]},
                    {"type": "function_call", "name": 5},
                    {"type": "reasoning", "summary": []},
                    {"content": null}, "plain", 4
                ], "instructions": "be brief"})
                .to_string(),
            ),
            ("responses input string", json!({"input": text(100)}).to_string()),
            ("input scalar and object", json!({"input": {"type": "x"}}).to_string()),
            ("input number", json!({"input": 12}).to_string()),
            (
                "anthropic system, tools, tool_use, tool_result",
                json!({
                    "system": [{"type": "text", "text": "sys"}, {"type": "text", "text": text(20), "cache_control": {"type": "ephemeral"}}],
                    "tools": [{"name": "t", "input_schema": {"type": "object", "properties": {"a": {"type": "string"}}}}],
                    "tool_choice": {"type": "auto"},
                    "messages": [
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {"q": text(33), "n": 1.50}}]},
                        {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": "t", "content": text(44)},
                            {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "r"}, {"type": "image"}]},
                            {"type": "tool_result", "tool_use_id": "t"},
                            {"type": "tool_use", "id": "t"},
                            {"type": "tool_use", "input": null}
                        ]}
                    ]
                })
                .to_string(),
            ),
            (
                "document sources",
                json!({"messages": [{"role": "user", "content": [
                    {"type": "document", "source": {"type": "text", "data": text(70)}},
                    {"type": "document", "source": {"type": "text", "data": 5}},
                    {"type": "document", "source": {"type": "base64", "data": text(90)}},
                    {"type": "document", "source": {"type": "content", "content": "inline"}},
                    {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "bc"}, {"type": "image"}, 7]}},
                    {"type": "document", "source": {"type": "content", "content": [{"type": "image"}]}},
                    {"type": "document", "source": {"type": "content", "content": null}},
                    {"type": "document", "source": {"type": "content"}},
                    {"type": "document", "source": "text"},
                    {"type": "document", "source": {"type": "url", "url": "u"}}
                ]}]})
                .to_string(),
            ),
            (
                "embeddings, rerank, score, completion, privacy fields",
                json!({"input": [text(10), text(20)], "query": text(30), "documents": [text(40), {"text": "d"}],
                       "text_1": text(50), "text_2": [text(60)], "prompt": [text(70)]})
                .to_string(),
            ),
            (
                "system one",
                json!({"state": {"a": [1, 2, {"b": null}]}, "questions": ["q1", {"id": 1}], "assets": [1, 2, 3]})
                    .to_string(),
            ),
            (
                "system one asset map",
                json!({"state": "s", "assets": {"a": {"format": "png", "data_base64": "AAAA"}, "b": {"format": "png", "data_base64": "AAAA"}}})
                    .to_string(),
            ),
            ("assets not a collection", json!({"assets": "x", "tools": 5}).to_string()),
            ("null fields are absent", json!({"messages": null, "tools": null, "state": null, "system": null, "assets": null, "input": null}).to_string()),
            (
                "encrypted request alone",
                json!({"encrypted_request": "ab".repeat(500)}).to_string(),
            ),
            (
                "encrypted request next to messages",
                json!({"encrypted_request": "ab".repeat(500), "messages": [{"role": "user", "content": "x"}]})
                    .to_string(),
            ),
            (
                "encrypted request next to an empty messages list",
                json!({"encrypted_request": "ab".repeat(500), "messages": []}).to_string(),
            ),
            (
                "encrypted request not a string",
                json!({"encrypted_request": 5, "messages": 3}).to_string(),
            ),
            (
                "encrypted request after input entries with content",
                json!({"input": [{"content": "c"}], "encrypted_request": "ab".repeat(500)}).to_string(),
            ),
            (
                "numbers, escapes and unicode in serialized fields",
                r#"{"tools":[{"n":1.50,"e":1e2,"E":1E+2,"neg":-0,"z":0.0,"big":12345678901234567890123,"i":-9223372036854775808,"u":18446744073709551615,"small":1e-7,"pi":3.141592653589793,
                  "s":"\u00e9\ud83d\ude00\n\t\"\\\/\u0000","uni":"é😀日本","t":true,"f":false,"nul":null,"arr":[],"obj":{}, "sp" :  [ 1 , 2 ] }],
                  "tool_choice":"auto","state":"  \u2028 ","questions":[1.0,2.50,"\u00e9"]}"#
                    .to_string(),
            ),
            (
                "unknown part with numbers and escapes",
                r#"{"messages":[{"content":[{"type":"zzz","v":[1.50,1e3,-0.0,"\u00e9\n"],"w":{"k":"\ud83d\ude00"}}]}]}"#
                    .to_string(),
            ),
            (
                "nested duplicate keys in looked-up fields keep the last",
                r#"{"messages":[{"content":"aaaa","content":"b","role":"u","tool_calls":[1],"tool_calls":[1,2,3],"reasoning_content":"rrr","reasoning_content":"r"}],
                  "input":[{"type":"function_call","name":"abc","name":"a","arguments":"xy"},{"type":"text","type":"tool_use","input":5,"input":"abcdef"},{"text":3,"text":"t"}]}"#
                    .to_string(),
            ),
            (
                "whitespace and key order",
                r#" { "messages" : [ { "content" : [ { "text" : "a" , "type" : "text" } ] } ] , "tools" : [ 1 , 2 ] } "#
                    .to_string(),
            ),
            (
                "fields that are not recognised",
                json!({"model": "m", "max_tokens": 5, "n": 2, "stream": true,
                       "output_config": {"format": {"type": "json_schema", "schema": {"a": text(300)}}},
                       "response_format": {"type": "json_object"}, "made_up": text(90), "flag": false,
                       "nothing": null, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            ),
            (
                "parts whose type is not a string",
                json!({"messages": [{"content": [{"type": 5, "text": "t"}, {"type": null}, {"type": ["image"]}, {"type": "image"}]}]})
                    .to_string(),
            ),
        ];
        for (label, body) in &cases {
            assert_same(label, body);
        }
    }

    /// A key repeated inside an object that is only measured (not looked into) is counted at
    /// each occurrence, so the estimate is never below the parsed form's.
    #[test]
    fn a_repeated_key_in_a_measured_object_is_counted_at_each_occurrence() {
        let body = r#"{"tools":[{"a":1,"a":22}],"state":{"k":"v","k":"vv"}}"#;
        let parsed: Value = serde_json::from_str(body).unwrap();
        let reference = reference_counts(&counted_fields(&parsed));
        let counter = streamed(body).unwrap();
        let (text, opaque, media, messages, other) = counts_of(&counter);
        // `[{"a":22}]` is 10 bytes and `{"k":"vv"}` 10; the repeated entries add 6 and 8.
        assert_eq!(reference, (20, 0, 0, 0, 0));
        assert_eq!((text, opaque, media, messages, other), (34, 0, 0, 0, 0));
    }

    #[test]
    fn a_counted_field_repeated_at_the_top_level_is_a_data_error() {
        for field in ["messages", "tools", "assets", "encrypted_request"] {
            let body = format!(r#"{{"{field}":[],"{field}":null}}"#);
            let error = streamed(&body).err().unwrap_or_else(|| panic!("{field}"));
            assert!(error.is_data(), "{field}: {error}");
            assert!(error.to_string().contains("duplicate field"), "{field}");
        }
    }

    /// The estimate must be able to differ: a body counted by one field only moves with it.
    #[test]
    fn each_counted_field_moves_the_estimate() {
        for field in [
            "messages",
            "input",
            "system",
            "instructions",
            "prompt",
            "query",
            "documents",
            "text_1",
            "text_2",
            "tools",
            "tool_choice",
            "state",
            "questions",
            "assets",
            "encrypted_request",
        ] {
            let value = match field {
                "messages" => json!([{"role": "user", "content": text(4000)}]),
                "assets" => json!([1, 2, 3]),
                "encrypted_request" => json!(text(4000)),
                "tools" | "tool_choice" | "state" | "questions" => json!([text(4000)]),
                _ => json!(text(4000)),
            };
            let body = json!({ field: value }).to_string();
            assert!(streamed(&body).unwrap().requirement() > 0, "{field}");
            assert_same(field, &body);
        }
    }

    fn raw(body: &Value) -> u64 {
        streamed(&body.to_string()).unwrap().raw_tokens()
    }

    fn documents(body: &Value) -> RemoteDocuments {
        streamed(&body.to_string()).unwrap().remote_documents()
    }

    fn document(source: Value) -> Value {
        json!({"type": "document", "source": source})
    }

    #[test]
    fn each_system_one_asset_adds_the_flat_media_cost() {
        let asset = json!({"format": "png", "data_base64": "A".repeat(4000)});
        let none = raw(&json!({"state": "s"}));
        let two = raw(&json!({"state": "s", "assets": {"a": asset, "b": asset}}));
        assert_eq!(two - none, 2 * media_part_tokens());
    }

    #[test]
    fn a_document_with_a_text_key_is_still_flagged_by_its_source() {
        let base64 = json!({"type": "base64", "media_type": "application/pdf", "data": "AAAA"});
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "document", "text": "x".repeat(400), "source": base64}
        ]}]});
        assert_eq!(
            documents(&body),
            RemoteDocuments {
                base64: 1,
                other: 0
            }
        );
        // The text beside it still counts.
        assert_eq!(raw(&body), media_part_tokens() + 100 + 4);
    }

    #[test]
    fn a_document_is_remote_unless_its_source_is_text_carried_inline() {
        let base64 = json!({"type": "base64", "media_type": "application/pdf", "data": "AAAA"});
        let url = json!({"type": "url", "url": "https://example.test/a.pdf"});
        let file = json!({"type": "file", "file_id": "file_1"});
        let text = json!({"type": "text", "media_type": "text/plain", "data": "hello"});
        let content = json!({"type": "content", "content": [{"type": "text", "text": "hi"}]});
        let body = |parts: Vec<Value>| json!({"messages": [{"role": "user", "content": parts}]});

        let two = documents(&body(vec![
            document(base64.clone()),
            document(base64.clone()),
        ]));
        assert_eq!(
            two,
            RemoteDocuments {
                base64: 2,
                other: 0
            }
        );
        for unknown in [
            json!({"type": "later", "id": "1"}),
            json!({"id": "1"}),
            json!("s"),
            Value::Null,
        ] {
            assert_eq!(
                documents(&body(vec![document(unknown.clone())])),
                RemoteDocuments {
                    base64: 0,
                    other: 1
                },
                "{unknown}"
            );
        }
        let none = documents(&body(vec![json!({"type": "document"})]));
        assert_eq!(none.other, 1, "a document without a source");
        let others = documents(&body(vec![document(url), document(file)]));
        assert_eq!(
            others,
            RemoteDocuments {
                base64: 0,
                other: 2
            }
        );
        let inline = documents(&body(vec![document(text), document(content)]));
        assert!(!inline.any());
        // An image has a base64 source too, and is not a document.
        let image = json!({"type": "image", "source": base64.clone()});
        assert!(!documents(&body(vec![image])).any());
        // Inside a tool result, whatever the order of the keys.
        let nested = json!({"messages": [{"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "t",
            "content": [{"source": base64, "type": "document"}]
        }]}]});
        assert_eq!(
            documents(&nested),
            RemoteDocuments {
                base64: 1,
                other: 0
            }
        );
        // The flat cost is unchanged.
        assert_eq!(raw(&nested), media_part_tokens() + 4);
    }

    #[test]
    fn the_billing_estimate_is_raw_tokens_without_the_safety_factor() {
        let body = json!({"input": text(4000), "instructions": text(400)});
        // 4400 bytes of text at bytes/4, no per-message overhead for a string input.
        assert_eq!(raw(&body), 1100);
        assert_eq!(body_input_tokens(&body), 1100);
        assert!(body_requirement(&body) > 1100);
    }

    #[test]
    fn inline_media_costs_the_flat_part_price_in_a_message_and_a_custom_tool_output() {
        let image = format!("data:image/png;base64,{}", text(200_000));
        let in_message = json!({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": ""},
            {"type": "input_image", "image_url": image}
        ]}]});
        let in_custom_output = json!({"input": [
            {"type": "custom_tool_call_output", "call_id": "c", "output": [
                {"type": "input_image", "image_url": image}
            ]}
        ]});
        let in_function_output = json!({"input": [
            {"type": "function_call_output", "call_id": "c", "output": [
                {"type": "input_image", "image_url": image}
            ]}
        ]});
        assert_eq!(raw(&in_message), media_part_tokens() + 4);
        assert_eq!(raw(&in_custom_output), media_part_tokens());
        assert_eq!(raw(&in_custom_output), raw(&in_function_output));
        for body in [&in_message, &in_custom_output] {
            assert_same("media", &body.to_string());
        }
    }

    #[test]
    fn a_replayed_custom_tool_call_counts_its_name_and_input_text() {
        let custom = json!({"input": [
            {"type": "custom_tool_call", "call_id": "c", "name": "edit", "input": text(396)}
        ]});
        let function = json!({"input": [
            {"type": "function_call", "call_id": "c", "name": "edit", "arguments": text(396)}
        ]});
        assert_eq!(raw(&custom), 100);
        assert_eq!(raw(&custom), raw(&function));
        assert_same("custom tool call", &custom.to_string());
        // A repeated key keeps its last value, whatever its type.
        assert_same(
            "custom tool call, repeated input",
            r#"{"input":[{"type":"custom_tool_call","name":"n","input":"abcdefgh","input":5}]}"#,
        );
    }

    #[test]
    fn a_replayed_reasoning_item_adds_nothing_to_the_billing_estimate() {
        let user = json!({"role": "user", "content": "hello"});
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [],
            "encrypted_content": text(9000)});
        let without = json!({"input": [user.clone()]});
        let with = json!({"input": [reasoning, user]});
        assert_eq!(raw(&with), raw(&without));
        // Routing still counts it, as before.
        assert!(
            streamed(&with.to_string()).unwrap().requirement()
                > streamed(&without.to_string()).unwrap().requirement()
        );
        assert_same("reasoning", &with.to_string());
    }

    /// A field that is not recognised raises the routing estimate by its compact size at
    /// bytes/3 and leaves the billing estimate alone; null and the scalar head keys add
    /// nothing; the streamed and the parsed estimates agree.
    #[test]
    fn a_field_that_is_not_recognised_counts_by_size_for_routing_only() {
        let base = json!({"messages": [{"role": "user", "content": "hi"}]});
        let with = |key: &str, value: Value| {
            let mut body = base.clone();
            body[key] = value;
            body
        };
        let before = streamed(&base.to_string()).unwrap().requirement();
        for key in ["output_config", "response_format", "made_up_field"] {
            let value = json!({"schema": text(30_000)});
            let body = with(key, value.clone());
            let streamed_requirement = streamed(&body.to_string()).unwrap().requirement();
            // The base body is one 2-byte message (no text tokens, 4 for the message).
            let expected = requirement(&InputEstimate {
                countable_tokens: (serialized_len(&value) / 3) as u64,
                uncounted_tokens: 4,
            });
            assert_eq!(streamed_requirement, expected, "{key}");
            assert!(streamed_requirement > before, "{key}");
            assert_eq!(raw(&body), raw(&base), "{key}");
            assert_eq!(body_input_tokens(&body), body_input_tokens(&base), "{key}");
            assert_eq!(
                body_requirement(&body),
                streamed_requirement,
                "{key} (parsed)"
            );
        }
        assert_eq!(
            streamed(&with("made_up_field", Value::Null).to_string())
                .unwrap()
                .requirement(),
            before
        );
        for key in HEAD_SCALAR_KEYS {
            let body = with(key, json!(text(30_000)));
            assert_eq!(
                streamed(&body.to_string()).unwrap().requirement(),
                before,
                "{key}"
            );
            assert_eq!(body_requirement(&body), before, "{key} (parsed)");
        }
    }

    /// A repeated key that is not recognised is accepted and counted at each occurrence.
    #[test]
    fn a_repeated_unrecognised_key_counts_each_occurrence() {
        let once = streamed(r#"{"extra":"aaaaaa"}"#).unwrap();
        let twice = streamed(r#"{"extra":"aaaaaa","extra":"aaaaaa"}"#).unwrap();
        assert_eq!(counts_of(&once).4, 8);
        assert_eq!(counts_of(&twice).4, 16);
    }

    /// Everything a document or image part carries counts: the text beside its source, and each
    /// image inside a `content` source.
    #[test]
    fn a_media_part_counts_its_source_and_the_text_beside_it() {
        let user = |part: Value| json!({"messages": [{"role": "user", "content": [part]}]});
        let flat = media_part_tokens();
        let pdf = json!({"type": "base64", "data": "aa"});
        let image = json!({"type": "image", "source": {"type": "base64", "data": "aa"}});
        for (label, part, expected) in [
            (
                "context",
                json!({"type": "document", "source": pdf, "context": text(4000)}),
                flat + 1000,
            ),
            (
                "title",
                json!({"type": "document", "source": pdf, "title": text(4000)}),
                flat + 1000,
            ),
            (
                "context beside a text source",
                json!({"type": "document", "source": {"type": "text", "data": text(400)}, "context": text(4000)}),
                1100,
            ),
            (
                "images and text in a content source",
                json!({"type": "document", "source": {"type": "content", "content": [
                    image, image, {"type": "text", "text": text(400)}
                ]}}),
                2 * flat + 100,
            ),
            (
                "an empty content source",
                json!({"type": "document", "source": {"type": "content", "content": []}}),
                flat,
            ),
            (
                "a content source without text or media",
                json!({"type": "document", "source": {"type": "content", "content": [{"foo": 1}]}}),
                flat,
            ),
            (
                "a content source that is not a list",
                json!({"type": "document", "source": {"type": "content", "content": 5}}),
                flat,
            ),
            (
                "a string source",
                json!({"type": "document", "source": "s"}),
                flat,
            ),
            (
                "an image with a text key",
                json!({"type": "image_url", "text": "", "image_url": {"url": "u"}}),
                flat,
            ),
        ] {
            let body = user(part);
            // Four tokens of overhead for the one message.
            assert_eq!(raw(&body), expected + 4, "{label}");
            assert_same(label, &body.to_string());
        }
    }
}
