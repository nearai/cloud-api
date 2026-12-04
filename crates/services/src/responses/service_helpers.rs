//! Helper structures and functions for the response service
//!
//! This module contains helper types that make the main service code more readable
//! by grouping related state and providing focused utility functions.

use crate::conversations::models::ConversationId;
use crate::responses::{errors, models};
use futures::channel::mpsc::UnboundedSender;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use uuid::Uuid;

/// Atomically-updated mirror of `ResponseStreamContext`'s token counters.
///
/// Both completed and failed terminal events use the accumulated usage, even
/// when an upstream stream ends after producing only part of its output.
#[derive(Default)]
pub struct UsageTracker {
    input_tokens: AtomicI32,
    output_tokens: AtomicI32,
    cached_tokens: AtomicI32,
    reasoning_tokens: AtomicI32,
}

impl UsageTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn set_chunk_usage(&self, input: i32, output: i32, cached: i32) {
        self.input_tokens.store(input, Ordering::Relaxed);
        self.output_tokens.store(output, Ordering::Relaxed);
        self.cached_tokens.store(cached, Ordering::Relaxed);
    }

    pub fn add_reasoning(&self, tokens: i32) {
        self.reasoning_tokens.fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> models::Usage {
        models::Usage::new_with_reasoning_and_cache(
            self.input_tokens.load(Ordering::Relaxed),
            self.output_tokens.load(Ordering::Relaxed),
            self.reasoning_tokens.load(Ordering::Relaxed),
            self.cached_tokens.load(Ordering::Relaxed),
        )
    }

    pub fn has_data(&self) -> bool {
        self.input_tokens.load(Ordering::Relaxed) > 0
            || self.output_tokens.load(Ordering::Relaxed) > 0
            || self.reasoning_tokens.load(Ordering::Relaxed) > 0
    }
}

/// Context for processing a response stream
///
/// This struct holds all the state needed during response processing,
/// reducing the number of parameters passed between functions.
pub struct ResponseStreamContext {
    pub response_id: models::ResponseId,
    pub api_key_id: Uuid,
    pub conversation_id: Option<ConversationId>,
    pub sequence_number: u64,
    pub output_item_index: usize,
    /// Cumulative usage across completed and current inference rounds.
    pub total_input_tokens: i32,
    pub total_output_tokens: i32,
    pub total_cached_tokens: i32,
    completed_input_tokens: i32,
    completed_output_tokens: i32,
    completed_cached_tokens: i32,
    /// Accumulated reasoning tokens from reasoning content
    pub reasoning_tokens: i32,
    /// Response metadata for enriching output items
    pub response_id_str: String,
    pub previous_response_id: Option<String>,
    pub created_at: i64,
    pub model: String,
    /// Shared mirror of token counters so the outer error handler can read
    /// accumulated usage even after `ctx` is dropped.
    pub usage_tracker: Arc<UsageTracker>,
    /// Per-round billing correlation shared with the HTTP adapter.
    pub billing: crate::responses::billing::ResponseBilling,
}

impl ResponseStreamContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        response_id: models::ResponseId,
        api_key_id: Uuid,
        conversation_id: Option<ConversationId>,
        response_id_str: String,
        previous_response_id: Option<String>,
        created_at: i64,
        model: String,
        usage_tracker: Arc<UsageTracker>,
    ) -> Self {
        Self {
            response_id,
            api_key_id,
            conversation_id,
            sequence_number: 0,
            output_item_index: 0,
            total_input_tokens: 0,
            total_output_tokens: 0,
            total_cached_tokens: 0,
            completed_input_tokens: 0,
            completed_output_tokens: 0,
            completed_cached_tokens: 0,
            reasoning_tokens: 0,
            response_id_str,
            previous_response_id,
            model,
            created_at,
            usage_tracker,
            billing: Default::default(),
        }
    }

    /// Increment and return the current sequence number
    pub fn next_sequence(&mut self) -> u64 {
        let current = self.sequence_number;
        self.sequence_number += 1;
        current
    }

    /// Increment output item index
    pub fn next_output_index(&mut self) {
        self.output_item_index += 1;
    }

    /// Start a new inference while retaining usage from earlier rounds. Usage
    /// chunks are cumulative within one provider stream, not across rounds.
    pub fn begin_completion(&mut self) {
        self.begin_completion_minted(None);
    }

    /// [`Self::begin_completion`] for a round whose usage record was minted for the queue
    /// sink under `minted`.
    pub fn begin_completion_minted(&mut self, minted: Option<uuid::Uuid>) {
        self.completed_input_tokens = self.total_input_tokens;
        self.completed_output_tokens = self.total_output_tokens;
        self.completed_cached_tokens = self.total_cached_tokens;
        self.billing.begin_round_minted(minted);
    }

    /// Replace the current round's usage without counting repeated chunks twice.
    pub fn update_usage(&mut self, input_tokens: i32, output_tokens: i32, cached_tokens: i32) {
        self.billing.record_usage(input_tokens, output_tokens);
        self.total_input_tokens = self.completed_input_tokens.saturating_add(input_tokens);
        self.total_output_tokens = self.completed_output_tokens.saturating_add(output_tokens);
        self.total_cached_tokens = self.completed_cached_tokens.saturating_add(cached_tokens);
        self.usage_tracker.set_chunk_usage(
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_cached_tokens,
        );
    }

    /// Add reasoning tokens from detected reasoning content
    pub fn add_reasoning_tokens(&mut self, tokens: i32) {
        self.reasoning_tokens += tokens;
        self.usage_tracker.add_reasoning(tokens);
    }

    /// Estimate token count from text (rough approximation: chars / 4)
    pub fn estimate_tokens(text: &str) -> i32 {
        (text.len() / 4).max(1) as i32
    }
}

/// Helper for emitting stream events
pub struct EventEmitter {
    pub(crate) tx: UnboundedSender<models::ResponseStreamEvent>,
}

impl EventEmitter {
    pub fn new(tx: UnboundedSender<models::ResponseStreamEvent>) -> Self {
        Self { tx }
    }

    /// Emit response.created event
    pub async fn emit_created(
        &mut self,
        ctx: &mut ResponseStreamContext,
        response: models::ResponseObject,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.created".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: Some(response),
            output_index: None,
            content_index: None,
            item: None,
            item_id: None,
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit response.in_progress event
    pub async fn emit_in_progress(
        &mut self,
        ctx: &mut ResponseStreamContext,
        response: models::ResponseObject,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.in_progress".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: Some(response),
            output_index: None,
            content_index: None,
            item: None,
            item_id: None,
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit response.completed event
    pub async fn emit_completed(
        &mut self,
        ctx: &mut ResponseStreamContext,
        response: models::ResponseObject,
    ) -> Result<(), errors::ResponseError> {
        let usage = response.usage.clone();
        let event = models::ResponseStreamEvent {
            event_type: "response.completed".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: Some(response),
            output_index: None,
            content_index: None,
            item: None,
            item_id: None,
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: Some(usage),
        };
        self.send(event).await
    }

    /// Emit the failed Response object clients expect, retaining legacy
    /// top-level error/status/usage for consumers of the existing adapter.
    pub async fn emit_failed(
        &mut self,
        ctx: &mut ResponseStreamContext,
        mut response: models::ResponseObject,
        error: &errors::ResponseError,
    ) -> Result<(), errors::ResponseError> {
        let status_code = error.http_status_code();
        let legacy_error = error.response_error();
        let mut response_error = legacy_error.clone();
        if response_error.code.is_none() {
            response_error.code = Some(
                match status_code {
                    429 => "rate_limit_exceeded",
                    400..=499 => "invalid_prompt",
                    _ => "server_error",
                }
                .to_string(),
            );
        }
        response.status = models::ResponseStatus::Failed;
        response.error = Some(response_error);
        response.incomplete_details = None;
        response.usage = ctx.usage_tracker.snapshot();
        let usage = ctx.usage_tracker.has_data().then(|| response.usage.clone());

        self.send(models::ResponseStreamEvent {
            event_type: "response.failed".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: Some(response),
            output_index: None,
            content_index: None,
            item: None,
            item_id: None,
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: Some(legacy_error),
            status_code: Some(status_code),
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage,
        })
        .await
    }

    /// Emit output_item.added event
    pub async fn emit_item_added(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item: models::ResponseOutputItem,
        item_id: String,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.output_item.added".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: None,
            item: Some(item),
            item_id: Some(item_id),
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit output_item.done event
    pub async fn emit_item_done(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item: models::ResponseOutputItem,
        item_id: String,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.output_item.done".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: None,
            item: Some(item),
            item_id: Some(item_id),
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit already-accumulated function arguments without rewriting their bytes.
    pub async fn emit_function_call_arguments(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        arguments: String,
    ) -> Result<(), errors::ResponseError> {
        let mut event = models::ResponseStreamEvent {
            event_type: "response.function_call_arguments.delta".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: None,
            item: None,
            item_id: Some(item_id),
            part: None,
            delta: Some(arguments),
            arguments: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event.clone()).await?;
        event.event_type = "response.function_call_arguments.done".to_string();
        event.sequence_number = Some(ctx.next_sequence());
        event.arguments = event.delta.take();
        self.send(event).await
    }

    /// Emit content_part.added event
    pub async fn emit_content_part_added(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        part: models::ResponseOutputContent,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.content_part.added".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(item_id),
            part: Some(part),
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit content_part.done event
    pub async fn emit_content_part_done(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        part: models::ResponseOutputContent,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.content_part.done".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(item_id),
            part: Some(part),
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit output_text.delta event
    pub async fn emit_text_delta(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        delta: String,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.output_text.delta".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(item_id),
            part: None,
            arguments: None,
            delta: Some(delta),
            text: None,
            error: None,
            status_code: None,
            logprobs: Some(vec![]),
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit output_text.done event
    pub async fn emit_text_done(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        text: String,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.output_text.done".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(item_id),
            part: None,
            arguments: None,
            delta: None,
            text: Some(text),
            error: None,
            status_code: None,
            logprobs: Some(vec![]),
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit output_text.annotation.added event for a citation
    pub async fn emit_citation_annotation(
        &mut self,
        ctx: &mut ResponseStreamContext,
        item_id: String,
        annotation: models::TextAnnotation,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.output_text.annotation.added".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(item_id),
            part: None,
            arguments: None,
            delta: None,
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: Some(0), // Start with index 0 for first annotation
            annotation: Some(annotation),
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit reasoning item.added event
    pub async fn emit_reasoning_started(
        &mut self,
        ctx: &mut ResponseStreamContext,
        reasoning_id: &str,
    ) -> Result<(), errors::ResponseError> {
        let item = models::ResponseOutputItem::Reasoning {
            id: reasoning_id.to_string(),
            response_id: ctx.response_id_str.clone(),
            previous_response_id: ctx.previous_response_id.clone(),
            next_response_ids: vec![],
            created_at: ctx.created_at,
            status: models::ResponseItemStatus::InProgress,
            summary: String::new(),
            content: String::new(),
            model: ctx.model.clone(),
        };
        self.emit_item_added(ctx, item, reasoning_id.to_string())
            .await
    }

    /// Emit reasoning delta event
    pub async fn emit_reasoning_delta(
        &mut self,
        ctx: &mut ResponseStreamContext,
        reasoning_id: String,
        delta: String,
    ) -> Result<(), errors::ResponseError> {
        let event = models::ResponseStreamEvent {
            event_type: "response.reasoning_text.delta".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(reasoning_id),
            part: None,
            arguments: None,
            delta: Some(delta),
            text: None,
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        };
        self.send(event).await
    }

    /// Emit reasoning item.done event
    pub async fn emit_reasoning_completed(
        &mut self,
        ctx: &mut ResponseStreamContext,
        reasoning_id: &str,
        content: &str,
        response_items_repository: &std::sync::Arc<
            dyn crate::responses::ports::ResponseItemRepositoryTrait,
        >,
    ) -> Result<(), errors::ResponseError> {
        let item = models::ResponseOutputItem::Reasoning {
            id: reasoning_id.to_string(),
            response_id: ctx.response_id_str.clone(),
            previous_response_id: ctx.previous_response_id.clone(),
            next_response_ids: vec![],
            created_at: ctx.created_at,
            status: models::ResponseItemStatus::Completed,
            summary: String::new(), // Summary can be populated later if needed
            content: content.to_string(),
            model: ctx.model.clone(),
        };

        // Use the decorated item in both the stream and final response.
        let item = match response_items_repository
            .create(
                ctx.response_id.clone(),
                ctx.api_key_id,
                ctx.conversation_id,
                item.clone(),
            )
            .await
        {
            Ok(stored) => stored,
            Err(e) => {
                tracing::error!("Failed to store reasoning item in database: {}", e);
                item
            }
        };

        self.send(models::ResponseStreamEvent {
            event_type: "response.reasoning_text.done".to_string(),
            sequence_number: Some(ctx.next_sequence()),
            response: None,
            output_index: Some(ctx.output_item_index),
            content_index: Some(0),
            item: None,
            item_id: Some(reasoning_id.to_string()),
            part: None,
            arguments: None,
            delta: None,
            text: Some(content.to_string()),
            error: None,
            status_code: None,
            logprobs: None,
            obfuscation: None,
            annotation_index: None,
            annotation: None,
            conversation_title: None,
            usage: None,
        })
        .await?;
        self.emit_item_done(ctx, item, reasoning_id.to_string())
            .await?;

        Ok(())
    }

    /// Send an event to the stream
    async fn send(
        &mut self,
        event: models::ResponseStreamEvent,
    ) -> Result<(), errors::ResponseError> {
        use futures::SinkExt;
        self.tx
            .send(event)
            .await
            .map_err(|_e| errors::ResponseError::InternalError("Failed to send event".to_string()))
    }

    /// Send a raw event - useful for custom event types
    pub async fn send_raw(
        &mut self,
        event: models::ResponseStreamEvent,
    ) -> Result<(), errors::ResponseError> {
        self.send(event).await
    }
}

/// Information about a detected tool call from the LLM
#[derive(Debug, Clone)]
pub struct ToolCallInfo {
    /// The tool call ID from the LLM (e.g., "toolu_xxx" for Anthropic, "call_xxx" for OpenAI)
    /// Used to match tool results back to the original tool call
    pub id: Option<String>,
    pub tool_type: String,
    pub query: String,
    /// Additional parameters parsed from the tool call arguments
    pub params: Option<serde_json::Value>,
    /// Thought signature for Gemini 3 models (required for tool calls to work correctly)
    pub thought_signature: Option<String>,
}

/// A custom function call that Cloud returns verbatim for the client to run.
///
/// Unlike the legacy server-executed tool representation, `arguments` is not
/// parsed, repaired, or reserialized. A client may replay it exactly alongside
/// its `function_call_output` in a subsequent stateless request.
#[derive(Debug, Clone)]
pub struct ClientManagedFunctionCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub thought_signature: Option<String>,
}

/// A declared hosted search call plus the parsed model arguments used in the
/// in-memory Chat transcript. Client-managed tool arguments never enter this parser.
#[derive(Debug, Clone)]
pub struct HostedSearchCall {
    pub call: ToolCallInfo,
    pub name: String,
    pub arguments: String,
}

/// Result of processing a completion stream
///
/// Contains the accumulated text, detected tool calls, and stream status.
#[derive(Debug)]
pub struct ProcessStreamResult {
    /// The accumulated text content from the stream
    pub text: String,
    /// Model reasoning required when continuing this inference with tool results.
    pub reasoning: Option<String>,
    /// Tool calls detected in the stream
    pub tool_calls: Vec<ClientManagedFunctionCall>,
    /// Cloud-managed search calls, kept separate from client-executed functions.
    pub search_calls: Vec<HostedSearchCall>,
    /// Whether the stream terminated with an error (client disconnect, network error, etc.)
    /// When true, the response may be incomplete and the agent loop should stop.
    pub stream_error: bool,
    /// Typed error cause when the provider stream failed.
    ///
    /// Client disconnects and local event-emitter failures do not carry a cause
    /// and should continue to surface as `StreamInterrupted`.
    pub stream_error_cause: Option<errors::ResponseError>,
}

/// Entry for accumulated tool call data from streaming chunks
#[derive(Debug, Clone, Default)]
pub struct ToolCallAccumulatorEntry {
    /// The tool call ID from the LLM (e.g., "call_xxx" for OpenAI, "toolu_xxx" for Anthropic)
    pub id: Option<String>,
    /// The function name
    pub name: Option<String>,
    /// Accumulated arguments JSON string
    pub arguments: String,
    /// Thought signature for Gemini 3 models
    pub thought_signature: Option<String>,
}

/// Accumulator for streaming tool calls
/// Maps tool call index -> accumulated entry data
pub type ToolCallAccumulator = std::collections::HashMap<i64, ToolCallAccumulatorEntry>;

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctx(tracker: Arc<UsageTracker>) -> ResponseStreamContext {
        ResponseStreamContext::new(
            models::ResponseId(uuid::Uuid::new_v4()),
            uuid::Uuid::new_v4(),
            None,
            "resp_abc".to_string(),
            None,
            0,
            "test-model".to_string(),
            tracker,
        )
    }

    #[test]
    fn usage_tracker_starts_empty() {
        let tracker = UsageTracker::new();
        assert!(!tracker.has_data());
        let snap = tracker.snapshot();
        assert_eq!(snap.input_tokens, 0);
        assert_eq!(snap.output_tokens, 0);
        assert_eq!(snap.total_tokens, 0);
    }

    #[test]
    fn ctx_update_usage_mirrors_to_tracker() {
        let tracker = UsageTracker::new();
        let mut ctx = make_ctx(tracker.clone());

        ctx.update_usage(11, 22, 3);
        ctx.add_reasoning_tokens(7);

        let snap = tracker.snapshot();
        assert_eq!(snap.input_tokens, 11);
        assert_eq!(snap.output_tokens, 22);
        assert_eq!(snap.total_tokens, 33);
        assert_eq!(
            snap.output_tokens_details
                .as_ref()
                .unwrap()
                .reasoning_tokens,
            7
        );
        assert_eq!(snap.input_tokens_details.as_ref().unwrap().cached_tokens, 3);
        assert!(tracker.has_data());
    }

    #[test]
    fn ctx_update_usage_overwrites_per_chunk_in_tracker() {
        let tracker = UsageTracker::new();
        let mut ctx = make_ctx(tracker.clone());

        ctx.update_usage(5, 5, 0);
        ctx.update_usage(50, 100, 10); // last chunk wins, matching ctx semantics

        let snap = tracker.snapshot();
        assert_eq!(snap.input_tokens, 50);
        assert_eq!(snap.output_tokens, 100);
    }

    #[test]
    fn usage_accumulates_rounds_without_counting_repeated_chunks_twice() {
        let tracker = UsageTracker::new();
        let mut ctx = make_ctx(tracker.clone());
        ctx.begin_completion();
        ctx.update_usage(5, 2, 1);
        ctx.update_usage(10, 4, 2);
        ctx.begin_completion();
        ctx.update_usage(20, 3, 5);
        ctx.update_usage(20, 8, 5);
        assert_eq!(ctx.total_input_tokens, 30);
        assert_eq!(ctx.total_output_tokens, 12);
        assert_eq!(ctx.total_cached_tokens, 7);
        let snapshot = tracker.snapshot();
        assert_eq!(snapshot.input_tokens, 30);
        assert_eq!(snapshot.output_tokens, 12);
        // A later provider failure before its first usage chunk must not erase
        // any usage already captured from successful or partial rounds.
        ctx.begin_completion();
        assert_eq!(tracker.snapshot().total_tokens, 42);
    }

    #[test]
    fn ctx_add_reasoning_tokens_accumulates_in_tracker() {
        let tracker = UsageTracker::new();
        let mut ctx = make_ctx(tracker.clone());

        ctx.add_reasoning_tokens(3);
        ctx.add_reasoning_tokens(4);

        let snap = tracker.snapshot();
        assert_eq!(
            snap.output_tokens_details
                .as_ref()
                .unwrap()
                .reasoning_tokens,
            7
        );
        assert!(tracker.has_data());
    }
}
