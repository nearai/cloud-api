//! Zero-retention canary. A unique marker is placed in every content field of the
//! inference request bodies and in the provider's response, then every place the service
//! can leak it is searched: all tracing output (every level and target), and everything
//! each outbound mock received (cloud-platform requests with headers, query and body, and
//! the usage queue messages). The marker may reach the inference provider and the client
//! response, and nothing else.
//!
//! Positive controls keep the test honest: the provider did receive the marker, the client
//! did get it back, and the log capture holds the known per-request line of the request.
//!
//! Paths exercised: chat completions (plain, streamed, provider failure before the stream,
//! provider failure in the middle of a stream), text completions and the Anthropic
//! `/v1/messages` envelope. Not exercised: `/v1/responses` and the other routes that read or
//! write conversations, which need the database and stay in the database tier; embeddings,
//! images, audio, rerank and score. A new route that carries request content needs a case here.
//!
//! Metrics are searched through the capturing metrics service: names, tags and values.

use crate::cp::MockCp;
use crate::stack::{Stack, StackOptions};
use inference_providers::mock::{ResponseTemplate, ToolCall};
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};
use tracing_subscriber::fmt::MakeWriter;

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Capture {
        self.clone()
    }
}

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

/// Every byte cloud-platform received, as one searchable string.
async fn cp_traffic(cp: &MockCp) -> String {
    let mut all = String::new();
    for request in cp.requests().await {
        all.push_str(&format!(
            "{} {}\n{:?}\n{}\n",
            request.method,
            request.url,
            request.headers,
            String::from_utf8_lossy(&request.body)
        ));
    }
    all
}

fn content_fields(marker: &str) -> Value {
    json!({
        "model": crate::common::E2E_QWEN_MODEL_NAME,
        "messages": [
            {"role": "system", "content": format!("system {marker}")},
            {"role": "user", "name": format!("name{marker}"), "content": [
                {"type": "text", "text": format!("text part {marker}")},
                {"type": "image_url", "image_url": {"url": format!("https://example.invalid/{marker}.png")}},
            ]},
            {"role": "assistant", "content": format!("prior {marker}"), "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": format!("{{\"q\":\"{marker}\"}}")}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": format!("result {marker}")},
            {"role": "user", "content": format!("question {marker}")},
        ],
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": format!("desc {marker}"),
            "parameters": {"type": "object", "properties": {format!("p{marker}"): {"type": "string"}}}
        }}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "out", "schema": {"type": "object", "properties": {format!("s{marker}"): {"type": "string"}}}
        }},
        "stop": [format!("stop{marker}")],
        "user": format!("user{marker}"),
        "logit_bias": {"1": 1},
    })
}

#[tokio::test]
async fn request_and_response_content_never_leaves_through_logs_or_outbound_calls() {
    let logs = Capture::default();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    )
    .expect("one process per test: run with cargo nextest");

    let marker = format!("ZDRCANARY{}", uuid::Uuid::new_v4().simple());
    let stack = Stack::start_with(StackOptions {
        enable_anthropic_messages: true,
        ..StackOptions::default()
    })
    .await;
    let (key, grant) = stack.tenant("canary").await;
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new(format!("answer {marker}")).with_tool_calls(vec![ToolCall::new(
                "lookup",
                format!("{{\"r\":\"{marker}\"}}"),
            )]),
        )
        .await;

    // Plain and streamed chat with the marker in every content field.
    let response = stack.chat(&key, content_fields(&marker)).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(
        response.text().contains(&marker),
        "positive control: client sees the answer"
    );
    let mut streamed = content_fields(&marker);
    streamed["stream"] = json!(true);
    streamed["stream_options"] = json!({"include_usage": true});
    let response = stack.chat(&key, streamed).await;
    assert_eq!(response.status_code(), 200);
    assert!(response.text().contains(&marker));

    // Text completions.
    let response = stack
        .server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
        .json(&json!({"model": crate::common::E2E_QWEN_MODEL_NAME, "prompt": format!("prompt {marker}"), "stop": [marker]}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // The Anthropic envelope, plain and streamed, with the marker in the system prompt, the
    // messages and the tool definitions.
    for stream in [false, true] {
        let response = stack
            .server
            .post("/v1/messages")
            .add_header("x-api-key", &key)
            .add_header("Authorization", format!("Bearer {key}"))
            .add_header("anthropic-version", "2023-06-01")
            .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
            .json(&json!({
                "model": crate::common::E2E_QWEN_MODEL_NAME, "stream": stream, "max_tokens": 64,
                "system": format!("system {marker}"),
                "messages": [{"role": "user", "content": format!("question {marker}")}],
                "tools": [{"name": "lookup", "description": format!("desc {marker}"),
                    "input_schema": {"type": "object", "properties": {format!("p{marker}"): {"type": "string"}}}}],
            }))
            .await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
    }

    // The provider failing in the middle of a stream, with the marker in its error text.
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new(format!("answer {marker}")).with_stream_error_after(
                1,
                CompletionError::CompletionError(format!("upstream echoed {marker}")),
            ),
        )
        .await;
    let mut streamed = content_fields(&marker);
    streamed["stream"] = json!(true);
    let response = stack.chat(&key, streamed).await;
    assert_eq!(
        response.status_code(),
        200,
        "the stream starts before it fails"
    );

    // The provider failing on a request that carries the marker is logged by kind only.
    stack
        .provider
        .set_default_response(ResponseTemplate::new("fine"))
        .await;
    stack
        .provider
        .set_error_override(Some(CompletionError::CompletionError(format!(
            "upstream echoed {marker}"
        ))))
        .await;
    let response = stack.chat(&key, content_fields(&marker)).await;
    assert!(response.status_code().is_server_error() || response.status_code().is_client_error());

    // Only the allow-listed calls were made, whatever the content.
    stack
        .cp
        .assert_only_calls(0, crate::cp::TODAY_PER_REQUEST_CALLS)
        .await;

    // Positive controls: the provider saw the content, and the log capture holds the known
    // per-request line of this tenant, so an empty or unrelated capture cannot pass.
    let seen = format!("{:?}", stack.provider.last_chat_params().await);
    assert!(seen.contains(&marker), "provider receives the content");
    let logged = logs.text();
    let org = grant.organization_id.to_string();
    assert!(
        logged
            .lines()
            .any(|l| l.contains("inference request finished") && l.contains(&org)),
        "log capture holds the request-finished line of this organization"
    );

    stack.published(4).await;
    let sink = stack.usage.offered.lock().unwrap().join("\n");
    assert!(!sink.is_empty());
    assert!(
        !sink.contains(&marker),
        "usage queue messages carry no content"
    );
    assert!(
        !cp_traffic(&stack.cp).await.contains(&marker),
        "cloud-platform calls carry no content"
    );
    assert!(
        !logged.contains(&marker),
        "tracing output carries no content"
    );
    let metrics = stack.metrics.get_metrics();
    assert!(
        !metrics.is_empty(),
        "positive control: metrics were recorded"
    );
    assert!(
        !format!("{metrics:?}").contains(&marker),
        "metric names, tags and values carry no content"
    );
}
