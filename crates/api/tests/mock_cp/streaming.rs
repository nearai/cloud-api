//! What a streamed chat completion looks like to the client and what it publishes: the usage
//! chunks follow the OpenAI contract, the first upstream chunk and error pass through, a
//! failed stream reports no clean usage, and the event carries the tokens the stream billed.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::CatalogModelFixture;
use crate::records::qty;
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::mock::{RequestMatcher, ResponseTemplate};
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::sync::Arc;

const NON_ATTESTED: &str = "nearai/non-attested-test-model";

fn stream_body(model: &str, extra: Value) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// The JSON of every `data:` line up to `[DONE]`.
fn chunks(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .take_while(|data| data.trim() != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("stream data is JSON"))
        .collect()
}

async fn stack_with_both_attestation_kinds() -> Stack {
    let mut non_attested = CatalogModelFixture::listed(NON_ATTESTED, 1_000_000, 2_000_000);
    non_attested.attestation_supported = false;
    non_attested.verifiable = false;
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            non_attested,
        ],
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_provider(
            NON_ATTESTED.to_string(),
            stack.provider.clone() as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )
        .await;
    stack
}

/// A client that did not ask for usage never sees any: every chunk says `usage: null` and the
/// upstream's trailing usage-only chunk is dropped, for attested and non-attested models alike.
/// The provider emits per-chunk usage and that trailing chunk for billing.
#[tokio::test]
async fn a_stream_that_did_not_ask_for_usage_carries_none_and_no_usage_only_chunk() {
    let stack = stack_with_both_attestation_kinds().await;
    let (key, _) = stack.tenant("nousage").await;

    let mut sent = 0;
    for model in [MODEL, NON_ATTESTED] {
        for extra in [
            json!({}),
            json!({"stream_options": {"include_usage": false}}),
        ] {
            let response = stack
                .chat_once(&key, stream_body(model, extra.clone()))
                .await;
            assert_eq!(response.status_code(), 200, "{}", response.text());
            let text = response.text();
            assert!(text.contains("data: [DONE]"), "{model} {extra}: {text}");
            let parsed = chunks(&text);
            assert!(!parsed.is_empty(), "{model} {extra}");
            for chunk in &parsed {
                assert!(
                    chunk.get("usage").is_some_and(Value::is_null),
                    "{model} {extra}: every chunk carries usage:null, got {chunk}"
                );
                let choices = chunk["choices"].as_array().expect("choices");
                assert!(
                    !choices.is_empty(),
                    "{model} {extra}: no usage-only chunk may be forwarded, got {chunk}"
                );
            }
            sent += 1;
            // Billing reads the provider's usage upstream of this rewrite.
            let events = stack.published(sent).await;
            assert!(qty(&events[sent - 1], "input_tokens").unwrap() > 0);
            assert!(qty(&events[sent - 1], "output_tokens").unwrap() > 0);
        }
    }
}

#[tokio::test]
async fn include_usage_adds_one_final_usage_chunk_with_the_reasoning_count() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("usage").await;
    let reasoning = "First add the numbers, then check the sum.";
    stack
        .provider
        .set_default_response(ResponseTemplate::new("hello back").with_reasoning(reasoning))
        .await;

    let response = stack
        .chat_once(
            &key,
            stream_body(MODEL, json!({"stream_options": {"include_usage": true}})),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    let mut finals = Vec::new();
    let mut content_chunks = 0;
    for chunk in chunks(&response.text()) {
        let choices = chunk["choices"].as_array().expect("choices");
        let terminal = choices.is_empty()
            || choices
                .iter()
                .any(|choice| choice.get("finish_reason").is_some_and(|f| !f.is_null()));
        if terminal && chunk.get("usage").is_some_and(Value::is_object) {
            finals.push(chunk["usage"].clone());
        } else {
            content_chunks += 1;
            assert!(
                chunk.get("usage").is_some_and(Value::is_null),
                "intermediate chunks carry usage:null, got {chunk}"
            );
        }
    }
    assert!(content_chunks > 0);
    assert_eq!(finals.len(), 1, "exactly one final usage chunk");
    // The engine reports the count at the top level; clients read it from the details.
    let reasoning_tokens = reasoning.split_whitespace().count() as i64;
    assert_eq!(
        finals[0]["completion_tokens_details"]["reasoning_tokens"], reasoning_tokens,
        "{}",
        finals[0]
    );
    assert_eq!(finals[0]["reasoning_tokens"], reasoning_tokens);
}

#[tokio::test]
async fn a_stream_that_fails_midway_sends_an_error_frame_and_no_clean_usage() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("midfail").await;
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new("partial usage then error").with_stream_error_after(
                2,
                CompletionError::HttpError {
                    status_code: 503,
                    message: "upstream stream failed".to_string(),
                    is_external: false,
                },
            ),
        )
        .await;

    let response = stack
        .chat_once(
            &key,
            stream_body(MODEL, json!({"stream_options": {"include_usage": true}})),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let text = response.text();
    let parsed = chunks(&text);
    assert!(
        parsed.iter().any(|chunk| chunk.get("error").is_some()),
        "the stream carries an error frame: {text}"
    );
    assert!(
        parsed
            .iter()
            .all(|chunk| !chunk.get("usage").is_some_and(Value::is_object)),
        "a failed stream must not append a clean final usage chunk: {text}"
    );
    // The provider had started: its input is billed (an estimate, as it reported no usage)
    // as one final, and the error is the stream's end.
    let record = &stack.published_exactly(1).await[0];
    assert_eq!(
        record["payload"]["status"], "upstream_error_billed",
        "{record}"
    );
    assert!(qty(record, "input_tokens").unwrap() > 0, "{record}");
    assert_eq!(record["payload"]["admission"]["final"], true, "{record}");
}

#[tokio::test]
async fn a_stream_without_provider_usage_bills_an_estimate_marked_incomplete() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("estimate").await;
    stack
        .provider
        .set_default_response(ResponseTemplate::new("hello world from mock").with_usage_omitted())
        .await;

    let response = stack.chat_once(&key, stream_body(MODEL, json!({}))).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let text = response.text();
    assert!(text.contains("hello") && text.contains("[DONE]"));

    let record = &stack.published_exactly(1).await[0];
    assert_eq!(
        qty(record, "input_tokens"),
        Some(5),
        "5 prompt bytes / 4 plus 4 per message"
    );
    assert_eq!(
        qty(record, "output_tokens"),
        Some(5),
        "21 streamed bytes / 4"
    );
    assert_eq!(record["payload"]["stop_reason"], "incomplete");
}

#[tokio::test]
async fn with_estimates_off_a_stream_without_provider_usage_bills_nothing() {
    let stack = Stack::start_with(StackOptions {
        estimate_incomplete_streams: Some(false),
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("noestimate").await;
    stack
        .provider
        .set_default_response(ResponseTemplate::new("hello world from mock").with_usage_omitted())
        .await;

    let response = stack.chat_once(&key, stream_body(MODEL, json!({}))).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(response.text().contains("[DONE]"));
    // The admitted request ends with nothing billed: its one final is `not_billed`.
    // `published_exactly` waits for a late record and fails on one.
    let record = &stack.published_exactly(1).await[0];
    assert_eq!(record["payload"]["status"], "not_billed");
    assert_eq!(record["payload"]["meters"], json!([]));
}

/// The cached prompt tokens the provider reports are in the response and in the event.
#[tokio::test]
async fn cached_prompt_tokens_reach_the_response_and_the_event_for_chat_and_streams() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("cache").await;
    let cache_tokens = 1;
    stack
        .provider
        .set_default_response(ResponseTemplate::new("cached reply").with_cache_tokens(cache_tokens))
        .await;
    let messages = json!([{"role": "user", "content": "hello world"}]);

    let response = stack
        .chat_once(&key, json!({"model": MODEL, "messages": messages}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["cached_tokens"],
        cache_tokens
    );
    // The plain request's record is written by a detached task: wait for it, so the streamed
    // record is the second message.
    stack.published(1).await;

    let response = stack
        .chat_once(
            &key,
            json!({"model": MODEL, "messages": messages, "stream": true,
                "stream_options": {"include_usage": true}}),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let last_usage = chunks(&response.text())
        .into_iter()
        .filter_map(|chunk| chunk.get("usage").filter(|u| u.is_object()).cloned())
        .next_back()
        .expect("a chunk with usage");
    assert_eq!(
        last_usage["prompt_tokens_details"]["cached_tokens"],
        cache_tokens
    );

    let events = stack.published_exactly(2).await;
    for event in &events {
        assert_eq!(
            qty(event, "cached_input_tokens"),
            Some(u64::try_from(cache_tokens).unwrap())
        );
    }
    // The input line is the prompt less its cached part, which has a line of its own.
    assert_eq!(
        qty(&events[1], "input_tokens"),
        Some(last_usage["prompt_tokens"].as_u64().unwrap() - u64::try_from(cache_tokens).unwrap()),
        "the streamed record bills what the final chunk reported"
    );
    assert_eq!(
        qty(&events[1], "output_tokens"),
        last_usage["completion_tokens"].as_u64()
    );
}

/// The Responses API: the cached count is in the response object and in the event, for the
/// plain and the streamed form.
#[tokio::test]
async fn responses_report_cached_tokens_in_the_object_and_in_the_event() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("rcache").await;
    let cache_tokens = 2;
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new("cached reply (responses)").with_cache_tokens(cache_tokens),
        )
        .await;
    let request = |stream: bool| {
        json!({"input": "hello world from responses api", "max_output_tokens": 64,
            "stream": stream, "store": false, "model": MODEL})
    };

    let response = stack.post_once(&key, "/v1/responses", request(false)).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let object: Value = response.json();
    assert_eq!(object["status"], "completed");
    assert_eq!(
        object["usage"]["input_tokens_details"]["cached_tokens"],
        cache_tokens
    );

    let response = stack.post_once(&key, "/v1/responses", request(true)).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let text = response.text();
    assert!(text.contains("response.completed"), "{text}");

    let events = stack.published_exactly(2).await;
    for event in &events {
        assert_eq!(
            qty(event, "cached_input_tokens"),
            Some(u64::try_from(cache_tokens).unwrap())
        );
        assert!(qty(event, "input_tokens").unwrap() > 0);
    }
}

/// A first upstream error is an HTTP error before any SSE frame, with the upstream's reason.
#[tokio::test]
async fn a_first_upstream_error_is_an_http_error_before_the_stream_starts() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("first").await;
    stack
        .provider
        .set_stream_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "Grammar error: Unimplemented keys: [\"uniqueItems\"]".to_string(),
            is_external: false,
        }))
        .await;

    let response = stack.chat_once(&key, stream_body(MODEL, json!({}))).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/json")
    );
    let body: Value = response.json();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("uniqueItems")));
}

/// The first upstream chunk is forwarded as it arrived, not re-serialized from the typed form.
#[tokio::test]
async fn the_first_upstream_chunk_is_forwarded_unmodified() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("firstchunk").await;
    stack
        .provider
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("first second"))
        .await;

    let response = stack
        .chat_once(
            &key,
            stream_body(
                MODEL,
                json!({"stream_options": {"continuous_usage_stats": true}}),
            ),
        )
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let text = response.text();
    let first = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a first data event");
    let chunk: Value = serde_json::from_str(first).expect("a valid first chunk");
    assert_eq!(chunk["choices"][0]["delta"]["content"], "first");
    assert_eq!(
        chunk["mock_upstream_only_field"], "dropped-by-typed-parse",
        "the provider's raw first chunk bypasses typed re-serialization"
    );
    assert!(chunk.get("error").is_none());
}

#[tokio::test]
async fn legacy_responses_rejects_encrypted_input_in_both_modes() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("responses-e2ee").await;
    for stream in [false, true] {
        let request = stack
            .post(
                &key,
                "/v1/responses",
                json!({"model": MODEL, "input": "Hello", "stream": stream}),
            )
            .add_header("X-Signing-Algo", "ed25519")
            .add_header("X-Client-Pub-Key", "ab".repeat(32))
            .add_header("X-Encryption-Version", "3");
        let response = stack.admitted_once(request).await;
        assert_eq!(response.status_code(), 400);
        assert_eq!(
            response.json::<Value>()["error"]["type"],
            "unsupported_encryption_version"
        );
    }
}
