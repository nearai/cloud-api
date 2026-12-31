use super::*;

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

#[test]
fn translates_conversation_and_tools() {
    let mut value = tool_params();
    value["messages"] = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
            {"type": "image_url", "image_url": {"url": "https://x/z.png", "detail": "high"}}
        ]},
        {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{\"c\":1}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
    ]);
    value["tool_choice"] = json!("required");
    value["parallel_tool_calls"] = json!(false);
    value["max_tokens"] = json!(50);
    value["reasoning_effort"] = json!("high");
    value["response_format"] = json!({"type": "json_schema", "json_schema": {
        "name": "out", "schema": {"type": "object"}, "strict": true}});
    value["frequency_penalty"] = json!(0.5);
    value["top_k"] = json!(5);
    value["seed"] = json!(3);
    value["future_knob"] = json!({"a": 1});
    value["prediction"] = json!({"type": "content", "content": "x"});
    value["prompt_cache_key"] = json!("k1");
    let mut p = params(value);
    // The service sets the typed `user` to an internal id that the provider
    // strips; a client's `user` arrives in `extra`.
    p.extra.insert("user".to_string(), json!("end-user-1"));
    let body = build_request(&p, true).unwrap();
    assert_eq!(
        body["input"],
        json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "https://x/y.png", "detail": "auto"},
                {"type": "input_image", "image_url": "https://x/z.png", "detail": "high"}
            ]},
            {"role": "assistant", "content": "checking"},
            {"type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"c\":1}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}
        ])
    );
    assert_eq!(
        body["tools"],
        json!([{"type": "function", "name": "weather", "description": "get weather",
            "parameters": {"type": "object", "properties": {}}, "strict": false}])
    );
    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["max_output_tokens"], 50);
    assert_eq!(body["reasoning"], json!({"effort": "high"}));
    assert_eq!(
        body["text"]["format"],
        json!({"type": "json_schema", "name": "out", "schema": {"type": "object"}, "strict": true})
    );
    assert_eq!(body["store"], false);
    assert_eq!(body["stream"], true);
    assert_eq!(body["user"], "end-user-1");
    assert_eq!(body["prompt_cache_key"], "k1");
    for key in [
        "future_knob",
        "prediction",
        "frequency_penalty",
        "top_k",
        "seed",
        "reasoning_effort",
        "response_format",
        "max_tokens",
    ] {
        assert!(body.get(key).is_none(), "{key}");
    }
    assert_eq!(build_request(&p, false).unwrap()["stream"], false);
}

#[test]
fn strict_and_function_tool_choice() {
    let mut value = tool_params();
    value["tools"][0]["function"]["strict"] = json!(true);
    value["tool_choice"] = json!({"type": "function", "function": {"name": "weather"}});
    // No `original_request`, as after auto-redaction: `strict` comes from the
    // parsed tool definition.
    let p = params(value);
    assert!(p.original_request.is_none());
    let body = build_request(&p, false).unwrap();
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(
        body["tool_choice"],
        json!({"type": "function", "name": "weather"})
    );
}

#[test]
fn rejects_unsupported_inputs() {
    let cases = [
        ("stop", json!(["x"])),
        ("n", json!(2)),
        ("logprobs", json!(true)),
        ("top_logprobs", json!(2)),
        ("modalities", json!(["text", "audio"])),
        ("logit_bias", json!({"50256": -100})),
        ("audio", json!({"voice": "alloy", "format": "wav"})),
        ("web_search_options", json!({})),
        ("functions", json!([{"name": "f", "parameters": {}}])),
        ("function_call", json!("auto")),
        ("prompt_cache_options", json!({"ttl": "12h"})),
        ("previous_response_id", json!("resp_1")),
        ("conversation", json!("conv_1")),
        ("background", json!(true)),
    ];
    for (key, val) in cases {
        let mut v = tool_params();
        v[key] = val;
        match build_request(&params(v), false).unwrap_err() {
            CompletionError::HttpError {
                status_code,
                message,
                is_external,
            } => {
                assert_eq!(status_code, 400, "{key}");
                assert!(!is_external, "{key}");
                let field = match key {
                    "top_logprobs" => "logprobs",
                    "n" => "n other than 1",
                    _ => key,
                };
                assert_eq!(
                    message,
                    format!("{field} is not supported for this model"),
                    "{key}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    let mut v = tool_params();
    v["messages"] = json!([{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]);
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
    let mut v = tool_params();
    v["tools"][0]["type"] = json!("retrieval");
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
    let mut v = tool_params();
    v["messages"] = json!([{"role": "tool", "content": "x"}]);
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
    // Responses-only keys never reach the body.
    for (key, val) in [
        ("store", json!(true)),
        ("instructions", json!("x")),
        ("truncation", json!("auto")),
    ] {
        let mut v = tool_params();
        v[key] = val;
        let body = build_request(&params(v), false).unwrap();
        assert!(crate::responses_raw::is_stateless(&body), "{key}: {body}");
        if key != "store" {
            assert!(body.get(key).is_none(), "{key}");
        }
        assert_eq!(body["store"], false);
    }
    let mut ok = tool_params();
    ok["n"] = json!(1);
    ok["logit_bias"] = json!({});
    ok["stop"] = json!([]);
    assert!(build_request(&params(ok), false).is_ok());
}

/// The chat route leaves these options in `extra`, with the typed fields unset.
#[test]
fn validates_options_held_in_extra() {
    for (key, val) in [
        ("logprobs", json!(true)),
        ("top_logprobs", json!(2)),
        ("modalities", json!(["text", "audio"])),
        ("modalities", json!("text")),
    ] {
        let mut p = params(tool_params());
        p.extra.insert(key.to_string(), val);
        assert_eq!(
            status_of(build_request(&p, false).unwrap_err()),
            400,
            "{key}"
        );
    }
    let mut p = params(tool_params());
    for (key, val) in [
        ("logprobs", json!(false)),
        ("top_logprobs", Value::Null),
        ("modalities", json!(["text"])),
    ] {
        p.extra.insert(key.to_string(), val);
    }
    p.extra
        .insert("parallel_tool_calls".to_string(), json!(false));
    let body = build_request(&p, false).unwrap();
    for key in ["logprobs", "top_logprobs", "modalities"] {
        assert!(body.get(key).is_none(), "{key} must not reach Responses");
    }
    assert_eq!(body["parallel_tool_calls"], false);
}

/// Parts as the API layer serializes them: `detail` beside `image_url`, and a
/// flat `file_id`.
#[test]
fn converts_api_layer_image_and_file_parts() {
    let mut v = tool_params();
    v["messages"] = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://x/a.png"}, "detail": "low"},
        {"type": "file", "file_id": "file_1"},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA", "filename": "a.pdf"}}
    ]}]);
    let body = build_request(&params(v), false).unwrap();
    assert_eq!(
        body["input"][0]["content"],
        json!([
            {"type": "input_image", "image_url": "https://x/a.png", "detail": "low"},
            {"type": "input_file", "file_id": "file_1"},
            {"type": "input_file", "file_data": "data:application/pdf;base64,AA", "filename": "a.pdf"}
        ])
    );
    let mut v = tool_params();
    v["messages"] = json!([{"role": "user", "content": [{"type": "file"}]}]);
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
}

/// A request without tools sends no `tools`, `tool_choice` or
/// `parallel_tool_calls`.
#[test]
fn plain_chat_omits_tool_fields() {
    let mut p = params(json!({
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "none",
        "temperature": 0.5,
    }));
    p.extra
        .insert("parallel_tool_calls".to_string(), json!(true));
    let body = build_request(&p, false).unwrap();
    for key in ["tools", "tool_choice", "parallel_tool_calls"] {
        assert!(body.get(key).is_none(), "{key}");
    }
    assert_eq!(body["input"], json!([{"role": "user", "content": "hi"}]));
    assert_eq!(body["temperature"], json!(0.5));
    assert_eq!(body["store"], false);
}

/// Function tools the service left unparsed in `extra` (here: no
/// `parameters`) are translated; other tool types (custom or hosted) and
/// chat-shaped `allowed_tools` are rejected, never dropped.
#[test]
fn handles_unparsed_tools_in_extra() {
    let mut p = params(
        json!({"model": "gpt-5.5", "messages": [{"role": "user", "content": "x"}],
        "tool_choice": "auto"}),
    );
    p.extra.insert(
        "tools".to_string(),
        json!([{"type": "function", "function": {"name": "now", "description": "time"}},
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}, "strict": true}}]),
    );
    let body = build_request(&p, false).unwrap();
    assert_eq!(
        body["tools"],
        json!([
            {"type": "function", "name": "now", "description": "time",
                "parameters": {"type": "object", "properties": {}}, "strict": false},
            {"type": "function", "name": "f", "parameters": {"type": "object"}, "strict": true}
        ])
    );
    assert_eq!(body["tool_choice"], "auto");

    let mut p = params(json!({"model": "gpt-5.5", "messages": [{"role": "user", "content": "x"}]}));
    p.extra.insert(
        "tools".to_string(),
        json!([{"type": "custom", "custom": {"name": "exec"}}]),
    );
    assert_eq!(status_of(build_request(&p, false).unwrap_err()), 400);

    let mut p = params(tool_params());
    p.extra.insert(
        "tool_choice".to_string(),
        json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}),
    );
    assert_eq!(status_of(build_request(&p, false).unwrap_err()), 400);
}

/// `reasoning_effort` is forwarded unchanged, `none` included, for every
/// model; only `effort` of a `reasoning` object is kept.
#[test]
fn forwards_reasoning_effort_unchanged() {
    for (model, effort) in [
        ("gpt-5.1", "low"),
        ("gpt-5.6-sol", "none"),
        ("gpt-6.2-sol", "xhigh"),
        ("gpt-6.1-terra", "medium"),
    ] {
        let mut v = tool_params();
        v["model"] = json!(model);
        v["reasoning_effort"] = json!(effort);
        let body = build_request(&params(v), false).unwrap();
        assert_eq!(body["reasoning"], json!({"effort": effort}), "{model}");
    }
    let mut v = tool_params();
    v["reasoning"] = json!({"effort": "high", "max_tokens": 100, "exclude": true});
    v["reasoning_effort"] = json!("low");
    let body = build_request(&params(v), false).unwrap();
    assert_eq!(body["reasoning"], json!({"effort": "high"}));

    let body = build_request(&params(tool_params()), false).unwrap();
    assert!(body.get("reasoning").is_none());

    let mut v = tool_params();
    v["reasoning_effort"] = json!(3);
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
}

/// Responses rejects `max_output_tokens` below 16, so smaller limits are
/// raised to 16; `max_completion_tokens` wins over `max_tokens`.
#[test]
fn output_limit_has_responses_minimum() {
    for (max_tokens, max_completion_tokens, expected) in [
        (Some(1), None, 16),
        (Some(16), None, 16),
        (Some(500), None, 500),
        (Some(500), Some(40), 40),
    ] {
        let mut p = params(tool_params());
        p.max_tokens = max_tokens;
        p.max_completion_tokens = max_completion_tokens;
        let body = build_request(&p, false).unwrap();
        assert_eq!(body["max_output_tokens"], json!(expected));
    }
    let body = build_request(&params(tool_params()), false).unwrap();
    assert!(body.get("max_output_tokens").is_none());
}

#[test]
fn json_schema_and_json_object_response_formats() {
    let mut v = json!({"model": "gpt-4.1", "messages": [{"role": "user", "content": "x"}]});
    v["response_format"] = json!({"type": "json_schema", "json_schema": {
        "name": "person", "description": "a person",
        "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}});
    v["verbosity"] = json!("low");
    let body = build_request(&params(v), false).unwrap();
    assert_eq!(
        body["text"],
        json!({
            "verbosity": "low",
            "format": {"type": "json_schema", "name": "person", "description": "a person",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}}}
        })
    );
    let mut v = json!({"model": "gpt-4.1", "messages": [{"role": "user", "content": "x"}]});
    v["response_format"] = json!({"type": "json_object"});
    let body = build_request(&params(v), false).unwrap();
    assert_eq!(body["text"]["format"], json!({"type": "json_object"}));
    let mut v = json!({"model": "gpt-4.1", "messages": [{"role": "user", "content": "x"}]});
    v["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "x"}});
    assert_eq!(
        status_of(build_request(&params(v), false).unwrap_err()),
        400
    );
}

#[test]
fn forwards_service_tier() {
    for (tier, expected) in [
        ("flex", "flex"),
        ("priority", "priority"),
        ("fast", "priority"),
        ("default", "default"),
    ] {
        let mut v = tool_params();
        v["service_tier"] = json!(tier);
        let body = build_request(&params(v), false).unwrap();
        assert_eq!(body["service_tier"], expected, "{tier}");
    }
}
