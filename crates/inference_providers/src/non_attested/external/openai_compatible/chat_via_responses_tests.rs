use super::*;
use bytes::Bytes;
use futures_util::StreamExt;
use wiremock::{
    matchers::{body_partial_json, method, path},
    Mock, MockServer, ResponseTemplate,
};

fn params(value: Value) -> ChatCompletionParams {
    serde_json::from_value(value).unwrap()
}

fn tool_params() -> Value {
    json!({
        "model": "gpt-6.2-astra",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {
            "name": "weather", "description": "get weather",
            "parameters": {"type": "object", "properties": {}}}}],
    })
}

fn status_of(err: CompletionError) -> u16 {
    match err {
        CompletionError::HttpError { status_code, .. } => status_code,
        other => panic!("unexpected error: {other:?}"),
    }
}

fn config(base_url: &str) -> BackendConfig {
    BackendConfig {
        base_url: base_url.to_string(),
        ..Default::default()
    }
}

/// Every request to an OpenAI host takes the Responses path, whatever the
/// model and whether or not it has tools; other hosts keep chat completions.
#[test]
fn routing_predicate() {
    for base_url in [
        "https://api.openai.com/v1",
        "https://API.OpenAI.com/v1",
        "https://res.openai.azure.com/openai/v1",
    ] {
        assert!(routes(&config(base_url)), "{base_url}");
    }
    for base_url in [
        "https://api.together.xyz/v1",
        "https://openrouter.ai/api/v1",
        "https://api.openai.com.evil.example/v1",
        "not a url",
    ] {
        assert!(!routes(&config(base_url)), "{base_url}");
    }
}

fn usage_json() -> Value {
    json!({"input_tokens": 12, "output_tokens": 7, "total_tokens": 19,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens_details": {"reasoning_tokens": 3}})
}

#[test]
fn converts_text_response() {
    let resp = json!({"id": "resp_1", "created_at": 1700, "model": "gpt-6.2-astra", "status": "completed",
        "service_tier": "default",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hel"},
            {"type": "output_text", "text": "lo"}]}],
        "usage": usage_json()});
    let out = convert_response(&resp).unwrap();
    assert_eq!(out.id, "resp_1");
    assert_eq!(out.created, 1700);
    assert_eq!(out.service_tier.as_deref(), Some("default"));
    let choice = &out.choices[0];
    assert_eq!(choice.message.content.as_deref(), Some("Hello"));
    assert!(choice.message.tool_calls.is_none());
    assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
    assert_eq!(out.usage.prompt_tokens, 12);
    assert_eq!(out.usage.completion_tokens, 7);
    assert_eq!(out.usage.total_tokens, 19);
    assert_eq!(out.usage.cached_tokens(), 4);
    assert_eq!(
        out.usage
            .completion_tokens_details
            .as_ref()
            .unwrap()
            .reasoning_tokens,
        Some(3)
    );
}

/// Text of separate message items is joined with a blank line; parts of one
/// item stay together, and items with no text add no separator.
#[test]
fn separates_message_items() {
    let message = |parts: Value| json!({"type": "message", "role": "assistant", "content": parts});
    let resp = json!({"id": "r", "status": "completed", "usage": usage_json(),
    "output": [
        message(json!([{"type": "refusal", "refusal": "no"}])),
        message(json!([])),
        message(json!([{"type": "output_text", "text": "Let me "},
            {"type": "output_text", "text": "check."}])),
        {"type": "function_call", "call_id": "c", "name": "weather", "arguments": "{}"},
        message(json!([{"type": "output_text", "text": "Sunny."}])),
    ]});
    let out = convert_response(&resp).unwrap();
    assert_eq!(
        out.choices[0].message.content.as_deref(),
        Some("Let me check.\n\nSunny.")
    );
}

/// Cache writes are billed at their own rate, so the whole
/// `input_tokens_details` object is kept.
#[test]
fn keeps_cache_write_tokens() {
    let usage = json!({"input_tokens": 100, "output_tokens": 5, "total_tokens": 105,
        "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 60,
            "cache_write_tokens_details": {"ttl_30m_tokens": 60, "ttl_12h_tokens": 0}}});
    let out = convert_usage(&usage).unwrap();
    assert_eq!(out.cached_tokens(), 20);
    assert_eq!(out.cache_write_tokens(), 60);
    let bad = json!({"input_tokens": 1, "output_tokens": 1,
        "input_tokens_details": {"cache_write_tokens": "x"}});
    assert!(convert_usage(&bad).is_err());
}

#[test]
fn reasoning_deadline_reports_length() {
    let resp = json!({"id": "r", "status": "incomplete",
        "incomplete_details": {"reason": "reasoning_deadline_exceeded"},
        "output": [], "usage": usage_json()});
    assert_eq!(
        convert_response(&resp).unwrap().choices[0]
            .finish_reason
            .as_deref(),
        Some("length")
    );
}

#[test]
fn converts_tool_call_response_and_error_cases() {
    let resp = json!({"id": "resp_2", "status": "completed",
        "output": [{"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "function_call", "call_id": "call_9", "name": "weather", "arguments": "{\"a\":1}"}],
        "usage": usage_json()});
    let out = convert_response(&resp).unwrap();
    let choice = &out.choices[0];
    assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    assert!(choice.message.content.is_none());
    let calls = choice.message.tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id.as_deref(), Some("call_9"));
    assert_eq!(calls[0].function.arguments.as_deref(), Some("{\"a\":1}"));

    let incomplete = json!({"id": "r", "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [], "usage": usage_json()});
    assert_eq!(
        convert_response(&incomplete).unwrap().choices[0]
            .finish_reason
            .as_deref(),
        Some("length")
    );
    // A tool call cut off by a limit or a filter reports the truncation.
    for (reason, expected) in [
        ("max_output_tokens", "length"),
        ("content_filter", "content_filter"),
    ] {
        let truncated = json!({"id": "r", "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [{"type": "function_call", "call_id": "c", "name": "weather", "arguments": "{\"a\""}],
            "usage": usage_json()});
        assert_eq!(
            convert_response(&truncated).unwrap().choices[0]
                .finish_reason
                .as_deref(),
            Some(expected),
            "{reason}"
        );
    }

    let failed = json!({"id": "r", "status": "failed", "error": {"message": "boom"}});
    assert_eq!(status_of(convert_response(&failed).unwrap_err()), 502);

    let no_usage = json!({"id": "r", "status": "completed", "output": []});
    assert!(convert_response(&no_usage).is_err());
    let bad_usage = json!({"id": "r", "status": "completed", "output": [],
        "usage": {"input_tokens": -1, "output_tokens": 1}});
    assert!(convert_response(&bad_usage).is_err());
}

fn sse(events: &[(&str, Value)]) -> String {
    events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
        .collect()
}

async fn run_parser(text: String) -> Vec<Result<ChatCompletionChunkView, CompletionError>> {
    // Split mid-line to exercise buffering.
    let mid = text.len() / 2;
    let (a, b) = text.as_bytes().split_at(mid);
    let stream = futures_util::stream::iter(vec![
        Ok::<_, CompletionError>(Bytes::copy_from_slice(a)),
        Ok(Bytes::copy_from_slice(b)),
    ]);
    let parser: ResponsesChatSseParser<_> =
        BufferedSSEParser::new(stream, ResponsesChatState::default());
    parser
        .map(|r| {
            r.map(|e| match e.chunk {
                Some(StreamChunk::Chat(c)) => view(&c),
                other => panic!("unexpected chunk: {other:?}"),
            })
        })
        .collect()
        .await
}

type ChatCompletionChunkView = String;

fn view(chunk: &crate::ChatCompletionChunk) -> String {
    let choice = &chunk.choices[0];
    let delta = choice.delta.as_ref().unwrap();
    if let Some(reason) = &choice.finish_reason {
        let usage = chunk.usage.as_ref().unwrap();
        return format!(
            "finish({},{},{})",
            finish_reason_str(reason),
            usage.prompt_tokens,
            usage.completion_tokens
        );
    }
    if delta.role.is_some() {
        return "role".to_string();
    }
    if let Some(text) = &delta.content {
        return format!("text({text})");
    }
    if let Some(call) = delta.tool_calls.as_ref().and_then(|c| c.first()) {
        let f = call.function.as_ref().unwrap();
        return match (&call.id, &f.name, &f.arguments) {
            (Some(id), Some(name), _) => format!("start({},{id},{name})", call.index.unwrap()),
            (_, _, Some(args)) => format!("args({},{args})", call.index.unwrap()),
            _ => "tool?".to_string(),
        };
    }
    "other".to_string()
}

#[tokio::test]
async fn streams_tool_calls() {
    let created = json!({"type": "response.created", "response": {"id": "resp_s", "model": "gpt-6.2-astra", "created_at": 5}});
    let text = sse(&[
        ("response.created", created),
        (
            "response.in_progress",
            json!({"type": "response.in_progress"}),
        ),
        (
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs"}}),
        ),
        (
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": ""}}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{\"a\""}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": ":1}"}),
        ),
        (
            "response.output_item.done",
            json!({"type": "response.output_item.done", "output_index": 1}),
        ),
        (
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": 2, "item": {"type": "function_call", "call_id": "c2", "name": "time", "arguments": ""}}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{}"}),
        ),
        (
            "response.completed",
            json!({"type": "response.completed", "response": {"status": "completed", "usage": usage_json()}}),
        ),
    ]);
    let got: Vec<String> = run_parser(text)
        .await
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(
        got,
        vec![
            "role",
            "start(0,c1,weather)",
            "args(0,{\"a\")",
            "args(0,:1})",
            "start(1,c2,time)",
            "args(1,{})",
            "finish(tool_calls,12,7)",
        ]
    );
}

#[tokio::test]
async fn streams_text_and_failures() {
    let created =
        json!({"type": "response.created", "response": {"id": "r", "model": "m", "created_at": 1}});
    let text = sse(&[
        ("response.created", created.clone()),
        (
            "response.output_text.delta",
            json!({"type": "response.output_text.delta", "delta": "Hi"}),
        ),
        (
            "response.output_text.delta",
            json!({"type": "response.output_text.delta", "delta": " there"}),
        ),
        (
            "response.completed",
            json!({"type": "response.completed", "response": {"status": "completed", "usage": usage_json()}}),
        ),
    ]);
    let got: Vec<String> = run_parser(text)
        .await
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(
        got,
        vec!["role", "text(Hi)", "text( there)", "finish(stop,12,7)"]
    );

    let failed = sse(&[
        ("response.created", created.clone()),
        (
            "response.failed",
            json!({"type": "response.failed", "response": {"error": {"message": "nope"}}}),
        ),
    ]);
    let got = run_parser(failed).await;
    assert_eq!(got.len(), 2);
    assert!(got[0].is_ok());
    assert_eq!(status_of(got[1].clone().unwrap_err()), 502);

    let truncated_call = sse(&[
        ("response.created", created.clone()),
        (
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "call_id": "c", "name": "weather"}}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{\"a"}),
        ),
        (
            "response.incomplete",
            json!({"type": "response.incomplete", "response": {"status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"}, "usage": usage_json()}}),
        ),
    ]);
    let got: Vec<String> = run_parser(truncated_call)
        .await
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(
        got,
        vec![
            "role",
            "start(0,c,weather)",
            "args(0,{\"a)",
            "finish(length,12,7)"
        ]
    );

    let early = sse(&[(
        "response.output_text.delta",
        json!({"type": "response.output_text.delta", "delta": "x"}),
    )]);
    assert!(run_parser(early).await[0].is_err());
}

/// A second message item's first delta starts with a blank line; deltas of
/// the same item, and the first item, get none.
#[tokio::test]
async fn streams_blank_line_between_message_items() {
    let delta = |index: u64, text: &str| {
        (
            "response.output_text.delta",
            json!({"type": "response.output_text.delta", "output_index": index, "delta": text}),
        )
    };
    let text = sse(&[
        (
            "response.created",
            json!({"type": "response.created", "response": {"id": "r", "model": "m", "created_at": 1}}),
        ),
        delta(0, "Let me "),
        delta(0, "check."),
        delta(2, "Sunny"),
        delta(2, "."),
        (
            "response.completed",
            json!({"type": "response.completed", "response": {"status": "completed", "usage": usage_json()}}),
        ),
    ]);
    let got: Vec<String> = run_parser(text)
        .await
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(
        got,
        vec![
            "role",
            "text(Let me )",
            "text(check.)",
            "text(\n\nSunny)",
            "text(.)",
            "finish(stop,12,7)"
        ]
    );
}

/// The finish chunk carries the tier that served the request, which billing
/// reads, not the one requested.
#[tokio::test]
async fn stream_reports_served_service_tier() {
    for tier in ["flex", "priority", "default"] {
        let text = sse(&[
            (
                "response.created",
                json!({"type": "response.created", "response": {"id": "r", "model": "m",
                    "created_at": 1, "service_tier": "auto"}}),
            ),
            (
                "response.output_text.delta",
                json!({"type": "response.output_text.delta", "delta": "ok"}),
            ),
            (
                "response.completed",
                json!({"type": "response.completed", "response": {"status": "completed",
                    "service_tier": tier, "usage": usage_json()}}),
            ),
        ]);
        let stream = futures_util::stream::iter(vec![Ok::<_, CompletionError>(Bytes::from(text))]);
        let parser: ResponsesChatSseParser<_> =
            BufferedSSEParser::new(stream, ResponsesChatState::default());
        let chunks: Vec<crate::ChatCompletionChunk> = parser
            .map(|r| match r.unwrap().chunk {
                Some(StreamChunk::Chat(c)) => c,
                other => panic!("unexpected chunk: {other:?}"),
            })
            .collect()
            .await;
        let (last, rest) = chunks.split_last().unwrap();
        assert_eq!(last.service_tier.as_deref(), Some(tier));
        assert!(last.choices[0].finish_reason.is_some());
        assert!(rest.iter().all(|c| c.service_tier.is_none()));
    }
}

// ---- end to end against a mock upstream ----

/// Backend whose `host` resolves to the mock server, so the OpenAI-source
/// check passes.
async fn backend_for(
    host: &str,
    path_prefix: &str,
) -> (MockServer, OpenAiCompatibleBackend, BackendConfig) {
    let server = MockServer::start().await;
    let backend = OpenAiCompatibleBackend {
        client: reqwest::Client::builder()
            .no_proxy()
            .resolve(host, *server.address())
            .build()
            .unwrap(),
    };
    let config = BackendConfig {
        base_url: format!("http://{host}:{}{path_prefix}", server.address().port()),
        api_key: "test".into(),
        timeout_seconds: 30,
        ..Default::default()
    };
    (server, backend, config)
}

async fn openai_backend() -> (MockServer, OpenAiCompatibleBackend, BackendConfig) {
    backend_for("api.openai.com", "/v1").await
}

async fn forbid_chat_completions(server: &MockServer, prefix: &str) {
    Mock::given(method("POST"))
        .and(path(format!("{prefix}/chat/completions")))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(server)
        .await;
}

fn response_json() -> Value {
    json!({"id": "resp_e2e", "created_at": 9, "model": "gpt-6.2-astra", "status": "completed",
        "output": [{"type": "function_call", "call_id": "call_e", "name": "weather", "arguments": "{}"}],
        "usage": usage_json()})
}

fn text_response_json(model: &str, tier: &str) -> Value {
    json!({"id": "resp_t", "created_at": 9, "model": model, "status": "completed",
        "service_tier": tier,
        "output": [{"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "hello"}]}],
        "usage": usage_json()})
}

/// Plain chat (no tools) on gpt-4.1 goes to `/responses`, never
/// `/chat/completions`, and the default `n = 1` is not sent.
#[tokio::test]
async fn backend_sends_plain_chat_to_responses() {
    let (server, backend, config) = openai_backend().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({
            "model": "gpt-4.1", "store": false, "stream": false,
            "input": [{"role": "user", "content": "hi"}]})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(text_response_json("gpt-4.1", "default")),
        )
        .expect(1)
        .mount(&server)
        .await;
    forbid_chat_completions(&server, "/v1").await;
    let p = params(json!({"model": "gpt-4.1", "n": 1,
        "messages": [{"role": "user", "content": "hi"}]}));
    let out = backend
        .chat_completion(&config, "gpt-4.1", p)
        .await
        .unwrap();
    assert_eq!(
        out.response.choices[0].message.content.as_deref(),
        Some("hello")
    );
    assert_eq!(
        out.response.choices[0].finish_reason.as_deref(),
        Some("stop")
    );
    let requests = server.received_requests().await.unwrap();
    let sent: Value = serde_json::from_slice(&requests[0].body).unwrap();
    for key in ["n", "tools", "tool_choice", "messages"] {
        assert!(sent.get(key).is_none(), "{key}");
    }
    let wire: Value = serde_json::from_slice(&out.raw_bytes).unwrap();
    assert_eq!(wire["choices"][0]["message"]["content"], "hello");
}

/// gpt-5.x with `reasoning_effort` and no tools: the effort reaches
/// `reasoning.effort`.
#[tokio::test]
async fn backend_forwards_reasoning_effort_for_gpt_5() {
    let (server, backend, config) = openai_backend().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({
            "model": "gpt-5.4", "store": false, "reasoning": {"effort": "high"}})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(text_response_json("gpt-5.4", "default")),
        )
        .expect(1)
        .mount(&server)
        .await;
    forbid_chat_completions(&server, "/v1").await;
    let p = params(json!({"model": "gpt-5.4", "reasoning_effort": "high",
        "messages": [{"role": "user", "content": "think"}]}));
    backend
        .chat_completion(&config, "gpt-5.4", p)
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let sent: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert!(sent.get("reasoning_effort").is_none());
}

/// Tool requests on GPT-6 Sol, Terra and Astra go to `/responses` with the
/// client's effort (or none) unchanged.
#[tokio::test]
async fn backend_routes_gpt_6_tools_to_responses() {
    for (model, effort) in [
        ("gpt-6.1-sol", None),
        ("gpt-6.2-sol", Some("medium")),
        ("gpt-6.1-terra", None),
        ("gpt-6.3-astra", Some("high")),
    ] {
        let (server, backend, config) = openai_backend().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({
                "model": model, "store": false, "stream": false,
                "tools": [{"type": "function", "name": "weather", "strict": false}]})))
            .respond_with(ResponseTemplate::new(200).set_body_json(response_json()))
            .expect(1)
            .mount(&server)
            .await;
        forbid_chat_completions(&server, "/v1").await;
        let mut value = tool_params();
        value["model"] = json!(model);
        if let Some(effort) = effort {
            value["reasoning_effort"] = json!(effort);
        }
        let out = backend
            .chat_completion(&config, model, params(value))
            .await
            .unwrap();
        let calls = out.response.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(
            calls[0].function.name.as_deref(),
            Some("weather"),
            "{model}"
        );
        assert_eq!(
            out.response.choices[0].finish_reason.as_deref(),
            Some("tool_calls"),
            "{model}"
        );
        let requests = server.received_requests().await.unwrap();
        let sent: Value = serde_json::from_slice(&requests[0].body).unwrap();
        match effort {
            Some(effort) => assert_eq!(sent["reasoning"], json!({"effort": effort}), "{model}"),
            None => assert!(sent.get("reasoning").is_none(), "{model}"),
        }
    }
}

/// Azure OpenAI: the deployment name is sent as `model` to
/// `{base_url}/responses`, whatever the catalog name.
#[tokio::test]
async fn backend_routes_azure_deployment_to_responses() {
    let (server, backend, config) = backend_for("res.openai.azure.com", "/openai/v1").await;
    Mock::given(method("POST"))
        .and(path("/openai/v1/responses"))
        .and(body_partial_json(
            json!({"model": "sol-prod", "store": false}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(response_json()))
        .expect(1)
        .mount(&server)
        .await;
    forbid_chat_completions(&server, "/openai/v1").await;
    let mut value = tool_params();
    value["model"] = json!("openai/gpt-6.2-sol");
    backend
        .chat_completion(&config, "sol-prod", params(value))
        .await
        .unwrap();
}

/// The served tier is reported back on non-streaming responses.
#[tokio::test]
async fn backend_echoes_served_service_tier() {
    for (requested, served) in [("flex", "flex"), ("priority", "default")] {
        let (server, backend, config) = openai_backend().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({"service_tier": requested})))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(text_response_json("gpt-5.5", served)),
            )
            .expect(1)
            .mount(&server)
            .await;
        let p = params(json!({"model": "gpt-5.5", "service_tier": requested,
            "messages": [{"role": "user", "content": "hi"}]}));
        let out = backend
            .chat_completion(&config, "gpt-5.5", p)
            .await
            .unwrap();
        assert_eq!(out.response.service_tier.as_deref(), Some(served));
    }
}

#[tokio::test]
async fn backend_streams_via_responses() {
    let (server, backend, config) = openai_backend().await;
    let body = sse(&[
        (
            "response.created",
            json!({"type": "response.created", "response": {"id": "r", "model": "m", "created_at": 1}}),
        ),
        (
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "call_id": "c", "name": "weather"}}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{}"}),
        ),
        (
            "response.completed",
            json!({"type": "response.completed", "response": {"service_tier": "flex", "usage": usage_json()}}),
        ),
    ]);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(
            json!({"store": false, "stream": true, "service_tier": "flex"}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    forbid_chat_completions(&server, "/v1").await;
    let mut value = tool_params();
    value["service_tier"] = json!("flex");
    let stream = backend
        .chat_completion_stream(&config, "gpt-6.2-sol", params(value))
        .await
        .unwrap();
    let items: Vec<_> = stream.collect().await;
    assert_eq!(items.len(), 4);
    let last = match items.last().unwrap().as_ref().unwrap().chunk.as_ref() {
        Some(StreamChunk::Chat(c)) => c.clone(),
        other => panic!("unexpected chunk: {other:?}"),
    };
    assert_eq!(last.service_tier.as_deref(), Some("flex"));
}

/// Other OpenAI-compatible hosts keep `/chat/completions` with the request
/// as sent: `reasoning_effort`, open-model sampling knobs, `n` and tools.
#[tokio::test]
async fn backend_keeps_non_openai_hosts_on_chat_completions() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({
            "model": "gpt-6.2-sol", "reasoning_effort": "low", "top_k": 5, "n": 1,
            "tools": [{"type": "function", "function": {"name": "weather"}}]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-6.2-sol",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&server)
        .await;
    let backend = OpenAiCompatibleBackend::new();
    let config = BackendConfig {
        base_url: format!("{}/v1", server.uri()),
        api_key: "test".into(),
        timeout_seconds: 30,
        ..Default::default()
    };
    let mut value = tool_params();
    value["model"] = json!("gpt-6.2-sol");
    value["reasoning_effort"] = json!("low");
    value["top_k"] = json!(5);
    value["n"] = json!(1);
    let out = backend
        .chat_completion(&config, "gpt-6.2-sol", params(value))
        .await
        .unwrap();
    assert_eq!(
        out.response.choices[0].message.content.as_deref(),
        Some("ok")
    );
}
