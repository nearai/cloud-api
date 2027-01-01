//! Inference through the mock cloud-platform: the happy paths and the error codes a client
//! sees, with the catalog served by the platform.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::CatalogModelFixture;
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::sync::Arc;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, ResponseTemplate};

fn hello() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]})
}

#[tokio::test]
async fn chat_completion_returns_the_answer_and_one_usage_event() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("chat").await;

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body: Value = response.json();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL);
    assert!(body["usage"]["total_tokens"].as_i64().unwrap() > 0);

    crate::request_id::assert_request_id_headers(&response);
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["product"], "chat");
    assert_eq!(
        usage[0]["payload"]["request_id"],
        response.header("inference-id").to_str().unwrap()
    );
    assert_eq!(
        crate::records::qty(&usage[0], "input_tokens"),
        body["usage"]["prompt_tokens"].as_u64()
    );
    assert_eq!(
        crate::records::qty(&usage[0], "output_tokens"),
        body["usage"]["completion_tokens"].as_u64()
    );
}

#[tokio::test]
async fn a_streamed_completion_ends_with_done_and_records_usage_after_the_stream() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("stream").await;
    let mut body = hello();
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 200);
    let text = response.text();
    assert!(text.contains("data: [DONE]"), "{text}");
    assert!(text.contains("\"usage\""), "include_usage is honored");

    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["product"], "chat");
    assert_eq!(usage[0]["payload"]["admission"]["final"], true);
    assert!(crate::records::qty(&usage[0], "output_tokens").unwrap() > 0);
}

#[tokio::test]
async fn a_text_completion_is_metered_like_a_chat_completion() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("text").await;
    let response = stack
        .server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
        .json(&json!({"model": MODEL, "prompt": "Hello"}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["model_id"], MODEL);
    // Admitted as a text completion.
    assert_eq!(usage[0]["payload"]["product"], "completion");

    // Streamed, the client gets text chunks only, and the provider's usage is billed.
    let response = stack
        .server
        .post("/v1/completions")
        .add_header("Authorization", format!("Bearer {key}"))
        .add_header("User-Agent", crate::stack::MOCK_USER_AGENT)
        .json(&json!({"model": MODEL, "prompt": "Hello", "stream": true}))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let body = response.text();
    let mut text = String::new();
    for data in body.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if data.trim() == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("stream data is JSON");
        assert_eq!(chunk["object"], "text_completion", "{chunk}");
        text.push_str(chunk["choices"][0]["text"].as_str().unwrap_or_default());
    }
    assert!(!text.is_empty(), "{body}");
    let usage = stack.published_exactly(2).await;
    assert!(crate::records::qty(&usage[1], "input_tokens").unwrap() > 0);
    assert!(crate::records::qty(&usage[1], "output_tokens").unwrap() > 0);
}

#[tokio::test]
async fn embeddings_check_video_support_before_dispatch() {
    use crate::usage_routes::EMBEDDING;

    let mut text = CatalogModelFixture::listed(EMBEDDING, 1_000, 0);
    text.input_modalities = Some(vec!["text".into(), "image".into()]);
    let mut video = CatalogModelFixture::listed(MODEL, 1_000, 0);
    video.input_modalities = Some(vec!["video".into()]);
    let stack = Stack::start_with(StackOptions {
        models: vec![text, video],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("embedding-input").await;
    let post = |model: &str, input: &Value| {
        stack.post_once(
            &key,
            "/v1/embeddings",
            json!({"model": model, "input": input}),
        )
    };
    let inputs = [
        json!([{"text": "caption", "video": "clip"}]),
        json!([{"content": [{"type": "video_url", "video_url": {"url": "clip"}}]}]),
    ];
    let messages = json!([{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "clip"}}
    ]}]);
    let rejected = [
        (json!({"model": EMBEDDING, "input": inputs[0]}), "input"),
        (json!({"model": EMBEDDING, "input": inputs[1]}), "input"),
        (
            json!({"model": EMBEDDING, "messages": messages}),
            "messages",
        ),
        (
            json!({"model": EMBEDDING, "input": "hi", "messages": messages}),
            "messages",
        ),
    ];
    for (body, param) in &rejected {
        let response = stack.post_once(&key, "/v1/embeddings", body.clone()).await;
        assert_eq!(response.status_code(), 400);
        let error = &response.json::<Value>()["error"];
        assert_eq!(error["type"], "invalid_request_error");
        assert_eq!(error["param"], *param);
        assert_eq!(
            error["message"],
            format!("Model '{EMBEDDING}' does not support video input. Supported input modalities: text, image.")
        );
    }
    let deep = (0..17).fold(json!("text"), |v, _| json!([v]));
    let response = post(EMBEDDING, &deep).await;
    assert_eq!(response.status_code(), 400);
    let error = &response.json::<Value>()["error"];
    assert_eq!(error["type"], "invalid_request_error");
    assert_eq!(error["param"], "input");
    assert!(stack.provider.last_request_body("embeddings_raw").is_none());
    let records = stack.published_exactly(rejected.len() + 1).await;
    crate::records::assert_not_billed(&records);
    for record in records {
        assert_eq!(record["payload"]["admission"]["billed_attempts"], json!([]));
    }

    for (model, input) in [
        (EMBEDDING, json!("text")),
        (EMBEDDING, json!(["one", "two"])),
        (EMBEDDING, json!([1, 2])),
        (EMBEDDING, json!([{"text": "caption", "image": "image"}])),
        (EMBEDDING, json!([{"text": "hi", "video": null}])),
    ]
    .into_iter()
    .chain(inputs.into_iter().map(|input| (MODEL, input)))
    {
        post(model, &input).await.assert_status_ok();
        assert_eq!(
            stack.provider.last_request_body("embeddings_raw").unwrap()["input"],
            input
        );
    }
}

#[tokio::test]
async fn a_model_the_catalog_does_not_list_is_400_on_the_model_param_and_costs_nothing() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("nomodel").await;
    let mut body = hello();
    body["model"] = json!("nobody/serves-this");

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(response.json::<Value>()["error"]["param"], "model");
    assert_eq!(stack.provider.chat_completion_call_count(), 0);
    // The admitted request ends with nothing billed: one `not_billed` final, no meters.
    let usage = stack.published_exactly(1).await;
    assert_eq!(usage[0]["payload"]["status"], "not_billed");
    assert_eq!(usage[0]["payload"]["meters"], json!([]));
    assert_eq!(
        usage[0]["payload"]["admission"]["billed_attempts"],
        json!([])
    );

    // The rerank and score routes answer a miss with 404 and a failed lookup with 500.
    stack
        .cp
        .mount(
            Mock::given(method("GET"))
                .and(path("/v1/internal/catalog/model-lookup"))
                .and(query_param("identifier", "lookup-fails"))
                .respond_with(ResponseTemplate::new(500))
                .with_priority(1),
        )
        .await;
    let rows = [
        (
            "nobody/serves-this",
            404,
            "not_found_error",
            "Model 'nobody/serves-this' not found",
        ),
        (
            "lookup-fails",
            500,
            "server_error",
            "Failed to resolve model",
        ),
    ];
    for (model, status, kind, message) in rows {
        for (route, body) in ranking_requests(model) {
            let response = stack.post(&key, route, body).await;
            assert_eq!(response.status_code(), status, "{route} {model}");
            let error = &response.json::<Value>()["error"];
            assert_eq!(error["type"], kind, "{route} {model}");
            assert_eq!(error["message"], message, "{route} {model}");
        }
    }
}

fn ranking_requests(model: &str) -> [(&'static str, Value); 2] {
    [
        (
            "/v1/rerank",
            json!({"model": model, "query": "q", "documents": ["a"]}),
        ),
        (
            "/v1/score",
            json!({"model": model, "text_1": "a", "text_2": "b"}),
        ),
    ]
}

#[tokio::test]
async fn an_alias_resolves_to_the_canonical_model_and_usage_names_the_canonical_one() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST)
                .alias("fast-qwen"),
        ],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("alias").await;
    let mut body = hello();
    body["model"] = json!("fast-qwen");

    let response = stack.chat(&key, body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(stack.published(1).await[0]["payload"]["model_id"], MODEL);
}

#[tokio::test]
async fn the_model_list_is_the_platforms_catalog() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed("zai-org/GLM-4.6", 5, 6),
            CatalogModelFixture::listed("hidden/model", 1, 1).unlisted(),
        ],
        ..StackOptions::default()
    })
    .await;
    let (key, _) = stack.tenant("list").await;
    let response = stack
        .server
        .get("/v1/models")
        .add_header("Authorization", format!("Bearer {key}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let ids: Vec<String> = response.json::<Value>()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(ids.contains(&MODEL.to_string()) && ids.contains(&"zai-org/GLM-4.6".to_string()));
    assert!(
        !ids.contains(&"hidden/model".to_string()),
        "unlisted models stay out of the list"
    );
}

#[tokio::test]
async fn provider_overload_is_429_and_records_no_usage() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("overload").await;
    stack
        .pool
        .set_retry_initial_delay(std::time::Duration::from_millis(1));
    stack
        .provider
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "busy".into(),
            is_external: false,
        }))
        .await;

    let response = stack.chat(&key, hello()).await;
    assert_eq!(response.status_code(), 429);
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "service_overloaded"
    );
    assert!(
        stack.usage.sent().is_empty(),
        "a failed request is not billed"
    );
}

struct PqBackend {
    stack: Stack,
    backend: wiremock::MockServer,
    model: String,
    key: String,
    pins: Vec<(&'static str, String)>,
}

async fn pq_backend(metered: bool) -> PqBackend {
    use crate::cp::{key, GrantFixture};
    use inference_providers::attested::nearai::{Config, Provider};
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[derive(serde::Deserialize)]
    struct Profile {
        algorithm: String,
        model: String,
        pin: String,
        signing_size: usize,
        tls: bool,
    }

    let profiles: Vec<Profile> =
        serde_json::from_str(include_str!("../../../../test-fixtures/pq-v4.json")).unwrap();
    // The metering contract requires an ASCII catalog identifier.
    let billing_model = String::from("test-model");
    let model = if metered {
        &billing_model
    } else {
        &profiles[0].model
    };
    let stack = Stack::start_with(StackOptions {
        models: vec![CatalogModelFixture::listed(
            model,
            QWEN_INPUT_COST,
            QWEN_OUTPUT_COST,
        )],
        ..Default::default()
    })
    .await;

    let backend = MockServer::start().await;
    let provider = Provider::new(Config::new(backend.uri(), None, None));
    stack
        .pool
        .register_provider(model.clone(), Arc::new(provider))
        .await;

    let key = key("pq");
    let grant = GrantFixture::tenant();
    let mut admitted = grant.admitted();
    admitted.route.truncate(1);
    let candidate = &mut admitted.route[0];
    candidate.provider_type = cp_client::admit::ServedProviderType::Vllm;
    candidate.attested = true;
    candidate.upstream_model = model.clone();
    stack.cp.grant_admitted(&key, &grant, admitted).await;

    let mut pins = Vec::new();
    for algorithm in ["ml-dsa-65", "ml-dsa-87"] {
        let profile = profiles
            .iter()
            .find(|p| !p.tls && p.algorithm == algorithm)
            .expect("a v4 fixture for each signing algorithm");
        let report = json!({
            "model_name": model,
            "key_mode": "ephemeral",
            "signing_algo": algorithm,
            "encryption_public_key": "11".repeat(1216),
            "signing_public_key": "22".repeat(profile.signing_size),
        });
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .and(query_param("signing_algo", algorithm))
            .respond_with(ResponseTemplate::new(200).set_body_json(report))
            .mount(&backend)
            .await;

        let pin = if metered {
            use sha2::{Digest, Sha512};

            let mut hash = Sha512::new_with_prefix(b"nearai-e2ee-bundle-v1\0");
            hash.update(format!("nearai-ephemeral-xwing-{algorithm}-model-key-v1\0"));
            hash.update([0x11; 1216]);
            hash.update(vec![0x22; profile.signing_size]);
            hash.update((model.len() as u32).to_be_bytes());
            hash.update(model.as_bytes());
            format!("{:.2}{}", profile.pin, hex::encode(hash.finalize()))
        } else {
            profile.pin.clone()
        };
        pins.push((algorithm, pin));
    }

    PqBackend {
        stack,
        backend,
        model: model.clone(),
        key,
        pins,
    }
}

#[tokio::test]
async fn pq_overload_preserves_the_replica_status_without_replaying_inference() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, ResponseTemplate};

    let PqBackend {
        stack,
        backend,
        model,
        key,
        pins,
    } = pq_backend(false).await;

    for (algorithm, pin) in pins {
        for route in ["/v1/embeddings", "/v1/rerank", "/v1/score"] {
            for status in [429, 503] {
                let _one_dispatch = Mock::given(method("POST"))
                    .and(path(route))
                    .respond_with(ResponseTemplate::new(status))
                    .expect(1)
                    .mount_as_scoped(&backend)
                    .await;

                let body = json!({
                    "model": model,
                    "encrypted_request": hex::encode([0u8; 16]),
                });

                let response = stack
                    .post(&key, route, body)
                    .add_header("x-encryption-version", "4")
                    .add_header("x-key-mode", "ephemeral")
                    .add_header("x-signing-algo", algorithm)
                    .add_header("x-model-pub-key", pin.as_str())
                    .await;

                assert_eq!(response.status_code(), status, "{route} {algorithm}");
                assert_eq!(response.header("x-should-retry"), "false");
                assert_eq!(
                    response.json::<Value>()["error"]["code"],
                    "ephemeral_replica_unavailable"
                );
            }
        }
    }
}

#[tokio::test]
async fn pq_embeddings_without_a_receipt_id_are_returned_and_billed_once() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, ResponseTemplate};

    let PqBackend {
        stack,
        backend,
        model,
        key,
        pins,
    } = pq_backend(true).await;

    let oversized = "x".repeat(256);
    let ids = [
        None,
        Some(""),
        Some("   "),
        Some("emb one"),
        Some(oversized.as_str()),
    ];
    let expected_records = pins.len() * ids.len();
    Mock::given(method("GET"))
        .and(wiremock::matchers::path_regex("^/v1/signature/"))
        .respond_with(ResponseTemplate::new(404))
        .expect(0)
        .mount(&backend)
        .await;
    for (algorithm, pin) in pins {
        for id in ids {
            let mut envelope = json!({
                "encrypted_response": "00",
                "usage": { "prompt_tokens": 3, "total_tokens": 3 },
            });
            if let Some(id) = id {
                envelope["id"] = json!(id);
            }
            let bytes = serde_json::to_vec_pretty(&envelope).unwrap();
            let _one_dispatch = Mock::given(method("POST"))
                .and(path("/v1/embeddings"))
                .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes.clone()))
                .expect(1)
                .mount_as_scoped(&backend)
                .await;
            let body = json!({
                "model": model,
                "encrypted_request": hex::encode([0u8; 16]),
            });

            let response = stack
                .post(&key, "/v1/embeddings", body)
                .add_header("x-encryption-version", "4")
                .add_header("x-key-mode", "ephemeral")
                .add_header("x-signing-algo", algorithm)
                .add_header("x-model-pub-key", pin.as_str())
                .await;

            assert_eq!(response.status_code(), 200, "{}", response.text());
            assert_eq!(response.header("x-receipt-status"), "unavailable");
            assert_eq!(response.as_bytes().as_ref(), bytes.as_slice());
            assert!(stack
                .pool
                .get_provider_by_chat_id(id.unwrap_or_default())
                .await
                .is_none());
        }
    }

    let events = stack.published_exactly(expected_records).await;
    for record in events {
        assert_eq!(crate::records::qty(&record, "input_tokens"), Some(3));
    }
}

fn stream_receipt(algorithm: &str, model: &str) -> Value {
    let size = match algorithm {
        "ml-dsa-65" => 3309,
        "ml-dsa-87" => 4627,
        _ => panic!("unexpected signing algorithm"),
    };
    let address = "a".repeat(128);
    let text = serde_json::to_string(&(
        "nearai-e2ee-receipt-v1",
        algorithm,
        &address,
        "b".repeat(128),
        "c".repeat(32),
        "/v1/chat/completions",
        model,
        true,
        "success",
        "d".repeat(128),
        "e".repeat(128),
    ))
    .unwrap();

    json!({
        "text": text,
        "signature": "ab".repeat(size),
        "signing_address": address,
        "signing_algo": algorithm,
        "signature_kind": "provider_tee",
    })
}

#[tokio::test]
async fn pq_stream_promotes_the_first_nonblank_id_without_changing_bytes() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, ResponseTemplate};

    let PqBackend {
        stack,
        backend,
        model,
        key,
        pins,
    } = pq_backend(true).await;

    let mut count = 0;
    for (algorithm, pin) in pins {
        for (index, placeholder) in [None, Some(""), Some("   ")].into_iter().enumerate() {
            let id = format!("chat-{algorithm}-{index}");
            let mut first = json!({"encrypted_event": "aa"});
            if let Some(value) = placeholder {
                first["id"] = json!(value);
            }
            let next = json!({
                "id": id,
                "encrypted_event": "bb",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            });
            let end = json!({"id": id, "encrypted_end": "cc"});
            let wire = format!("data: {first}\n\ndata: {next}\n\ndata: {end}\n\ndata: [DONE]\n\n");
            let _dispatch = Mock::given(method("POST"))
                .and(path("/v1/chat/completions"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_bytes(wire.clone()),
                )
                .expect(1)
                .mount_as_scoped(&backend)
                .await;
            let receipt = stream_receipt(algorithm, &model);
            let _lookup = Mock::given(method("GET"))
                .and(path(format!("/v1/signature/{id}")))
                .and(wiremock::matchers::query_param("signing_algo", algorithm))
                .respond_with(ResponseTemplate::new(200).set_body_json(receipt))
                .expect(1)
                .mount_as_scoped(&backend)
                .await;
            let body = json!({
                "model": model,
                "stream": true,
                "encrypted_request": hex::encode([0u8; 16]),
            });

            let response = stack
                .chat(&key, body)
                .add_header("x-encryption-version", "4")
                .add_header("x-key-mode", "ephemeral")
                .add_header("x-signing-algo", algorithm)
                .add_header("x-model-pub-key", pin.as_str())
                .await;

            assert_eq!(response.status_code(), 200, "{}", response.text());
            assert_eq!(response.text(), wire);

            count += 1;
            let events = stack.published_exactly(count).await;
            let usage = &events.last().unwrap()["payload"];
            let stored = stack
                .cp
                .stored_signatures()
                .get(&id, algorithm)
                .expect("the stream receipt was stored");

            assert!(usage["request_id"].is_string());
            assert!(usage["attempt"].is_u64());
            assert_eq!(stored["request_id"], usage["request_id"]);
            assert_eq!(stored["attempt"], usage["attempt"]);
        }
    }
}

#[tokio::test]
async fn a_malformed_body_is_400_after_admission_and_before_the_provider() {
    let stack = Stack::start().await;
    let (key, _) = stack.tenant("badbody").await;
    let response = stack.chat(&key, json!({"model": MODEL})).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    // Rerank and score check the encryption headers, then the body the version calls for.
    let pub_key = "ab".repeat(32);
    let v4 = [
        ("x-signing-algo", "ed25519"),
        ("x-client-pub-key", pub_key.as_str()),
        ("x-model-pub-key", pub_key.as_str()),
        ("x-encryption-version", "4"),
    ];
    let mut v4_auto_redact = v4.to_vec();
    v4_auto_redact.push(("x-auto-redact", "true"));
    let rows = [
        (
            vec![("x-encryption-version", "9")],
            "invalid_parameter",
            "Invalid X-Encryption-Version",
        ),
        (
            v4_auto_redact,
            "unsupported_parameter",
            "Auto-redact is not supported with E2EE v4",
        ),
        (
            v4.to_vec(),
            "invalid_request_error",
            "E2EE v4 does not allow outer request field",
        ),
        (vec![], "invalid_request_error", "is required"),
    ];
    for (headers, kind, message) in rows {
        let bodies = [
            (
                "/v1/rerank",
                json!({"model": MODEL, "query": "", "documents": ["a"]}),
            ),
            (
                "/v1/score",
                json!({"model": MODEL, "text_1": "", "text_2": "b"}),
            ),
        ];
        for (route, body) in bodies {
            let mut request = stack.post(&key, route, body);
            for (name, value) in &headers {
                request = request.add_header(*name, *value);
            }
            let response = request.await;
            assert_eq!(response.status_code(), 400, "{route} {message}");
            let error = &response.json::<Value>()["error"];
            assert_eq!(error["type"], kind, "{route}");
            let got = error["message"].as_str().unwrap();
            assert!(got.contains(message), "{route}: {got}");
        }
    }
}

#[tokio::test]
async fn an_unlisted_model_needs_the_platforms_grant_read_with_the_callers_key() {
    let hidden = "private/unlisted-model";
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(hidden, 1, 2).unlisted(),
        ],
        ..StackOptions::default()
    })
    .await;
    stack
        .pool
        .register_providers(vec![(
            hidden.to_string(),
            stack.provider.clone() as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
        )])
        .await;
    let (granted, _) = stack.tenant("granted").await;
    let (denied, _) = stack.tenant("denied").await;
    let body = json!({"model": hidden, "messages": [{"role": "user", "content": "Hello"}]});

    stack.cp.model_access(&denied, false).await;
    let response = stack.chat(&denied, body.clone()).await;
    assert!(
        response.status_code().is_client_error(),
        "{}",
        response.text()
    );
    assert_eq!(stack.provider.chat_completion_call_count(), 0);

    stack.cp.model_access(&granted, true).await;
    let response = stack.chat(&granted, body).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let asked = stack
        .cp
        .bearers("GET", "/v1/internal/catalog/model-access")
        .await;
    assert_eq!(
        asked,
        vec![denied, granted],
        "each grant is read with the caller's own key"
    );
}
