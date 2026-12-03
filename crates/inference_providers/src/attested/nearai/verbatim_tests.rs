use super::*;
use bytes::Bytes;
use futures_util::TryStreamExt;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn verbatim_params(raw: &'static [u8], stream: bool) -> ChatCompletionParams {
    let mut params: ChatCompletionParams = serde_json::from_slice(raw).unwrap();
    params.stream = Some(stream);
    params.request_priority = -1;
    params.upstream_cache_salt = Some(UpstreamCacheSalt::new("org-derived-salt-0123".to_string()));
    params.raw_body = Some(Bytes::from_static(raw));
    params
}

#[tokio::test]
async fn verbatim_capable_backend_receives_exact_raw_bytes_and_trusted_headers() {
    let upstream = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(VERBATIM_REQUEST_HEADER, "1")
                .set_body_json(json!({
                    "object": "list",
                    "data": [{
                        "id": "synthetic-model",
                        "object": "model",
                        "created": 0,
                        "owned_by": "nearai"
                    }]
                })),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            if body["stream"] == true {
                let chunk = json!({
                    "id": "chatcmpl-v-stream",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "synthetic-model",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                });
                ResponseTemplate::new(200)
                    .insert_header(VERBATIM_REQUEST_HEADER, "1")
                    .set_body_raw(format!("data: {chunk}\n\ndata: [DONE]\n\n"), "text/event-stream")
            } else {
                ResponseTemplate::new(200)
                    .insert_header(VERBATIM_REQUEST_HEADER, "1")
                    .set_body_json(json!({
                        "id": "chatcmpl-v-json",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "synthetic-model",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                    }))
            }
        })
        .expect(3)
        .mount(&upstream)
        .await;

    let provider = Provider::new(Config {
        base_url: upstream.uri(),
        api_key: Some("synthetic-backend-token".into()),
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });

    // Probe /v1/models so single-backend fallback learns X-NearAI-Verbatim-Request: 1.
    provider.models().await.unwrap();

    // Non-streaming verbatim request (intentionally non-canonical spacing/key order).
    let raw_non_stream =
        br#"{  "temperature": 0.25 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hello"}] }"#;
    let non_stream = provider
        .chat_completion(
            verbatim_params(raw_non_stream, false),
            "client-body-hash-1".into(),
        )
        .await
        .unwrap();
    assert_eq!(non_stream.response.id, "chatcmpl-v-json");

    // Streaming verbatim request.
    let raw_stream =
        br#"{ "stream" : true , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;
    let stream = provider
        .chat_completion_stream(
            verbatim_params(raw_stream, true),
            "client-body-hash-2".into(),
        )
        .await
        .unwrap();
    let events: Vec<_> = stream.try_collect().await.unwrap();
    assert!(!events.is_empty());

    // Gateway-mutated request (raw_body = None) still omits X-Request-Hash on upgraded backend.
    let mut mutated = verbatim_params(raw_non_stream, false);
    mutated.raw_body = None;
    mutated.model = "canonical-model".to_string();
    provider
        .chat_completion(mutated, "client-body-hash-3".into())
        .await
        .unwrap();

    let requests: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(requests.len(), 3);

    // 1. Non-streaming verbatim
    assert_eq!(requests[0].body.as_slice(), raw_non_stream);
    assert!(!requests[0].headers.contains_key("x-request-hash"));
    assert_eq!(
        requests[0].headers[CACHE_SALT_HEADER],
        "org-derived-salt-0123"
    );
    assert_eq!(requests[0].headers["x-nearai-priority"], "-1");
    assert!(!requests[0].headers.contains_key(INCLUDE_USAGE_HEADER));

    // 2. Streaming verbatim
    assert_eq!(requests[1].body.as_slice(), raw_stream);
    assert!(!requests[1].headers.contains_key("x-request-hash"));
    assert_eq!(
        requests[1].headers[CACHE_SALT_HEADER],
        "org-derived-salt-0123"
    );
    assert_eq!(requests[1].headers[INCLUDE_USAGE_HEADER], "true");

    // 3. Gateway-mutated serialized body to upgraded backend
    assert!(!requests[2].headers.contains_key("x-request-hash"));
    let mutated_body: serde_json::Value = serde_json::from_slice(&requests[2].body).unwrap();
    assert_eq!(mutated_body["model"], "canonical-model");
    assert_eq!(mutated_body["cache_salt"], "org-derived-salt-0123");
}

#[tokio::test]
async fn mixed_fleet_sends_verbatim_to_upgraded_index_and_legacy_to_old_index() {
    let upstream = MockServer::start().await;
    let port = upstream.address().port();

    // Primary index returns 503 (upgraded backend), fallback index returns 200 (legacy backend).
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &wiremock::Request| {
            let host = request
                .headers
                .get("host")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if host.contains("-i0.") {
                ResponseTemplate::new(503).set_body_string("overloaded")
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "chatcmpl-legacy-fallback",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "synthetic-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                }))
            }
        })
        .expect(2)
        .mount(&upstream)
        .await;

    struct MixedVerifier {
        addr: std::net::SocketAddr,
    }

    #[async_trait]
    impl crate::BackendVerifier for MixedVerifier {
        async fn create_verified_client(
            &self,
            _base_url: &str,
        ) -> Result<Client, crate::BackendVerifyError> {
            unreachable!("Fleet calls create_verified_client_with_capabilities")
        }

        async fn create_verified_client_with_capabilities(
            &self,
            base_url: &str,
        ) -> Result<crate::VerifiedBackendClient, crate::BackendVerifyError> {
            let host = reqwest::Url::parse(base_url)
                .unwrap()
                .host_str()
                .unwrap()
                .to_string();
            let client = Client::builder().resolve(&host, self.addr).build().unwrap();
            let supports_verbatim_request = host.contains("-i0.");
            Ok(crate::VerifiedBackendClient {
                client,
                verbatim_request: crate::VerbatimRequestSupport::from_header(
                    supports_verbatim_request,
                ),
            })
        }
    }

    let fingerprint_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
    let provider = Provider::new_with_verifier(
        Config {
            base_url: format!("http://model.fleet.test:{port}"),
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        fingerprint_state,
        Arc::new(MixedVerifier {
            addr: *upstream.address(),
        }),
    );
    provider.set_backend_count(2);

    // Pin index 0 via prefix affinity (or check whichever index ran first).
    let raw =
        br#"{ "model": "synthetic-model", "messages": [{"role": "user", "content": "hello"}] }"#;
    let mut params = verbatim_params(raw, false);
    // Ensure index 0 is selected first by picking a backend key mapped to index 0,
    // or test both indices directly via PreparedChatPayload + Fleet.
    provider.fleet.set_backend_keys(HashMap::from([
        ("key-i0".to_string(), vec![0]),
        ("key-i1".to_string(), vec![1]),
    ]));
    // Verify index 0 fails with 503 and we manually verify both index 0 (verbatim) and index 1 (legacy).
    params
        .extra
        .insert("x_model_pub_key".to_string(), json!("key-i0"));
    let err = provider
        .chat_completion(params, "hash-i0".into())
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        CompletionError::HttpError {
            status_code: 503,
            ..
        }
    ));

    let mut params_i1 = verbatim_params(raw, false);
    params_i1
        .extra
        .insert("x_model_pub_key".to_string(), json!("key-i1"));
    let ok = provider
        .chat_completion(params_i1, "hash-i1".into())
        .await
        .unwrap();
    assert_eq!(ok.response.id, "chatcmpl-legacy-fallback");

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);

    // Index 0 (upgraded): raw verbatim body, X-NearAI-Cache-Salt, no X-Request-Hash.
    assert_eq!(requests[0].body.as_slice(), raw);
    assert!(!requests[0].headers.contains_key("x-request-hash"));
    assert_eq!(
        requests[0].headers[CACHE_SALT_HEADER],
        "org-derived-salt-0123"
    );

    // Index 1 (legacy): serialized body with cache_salt inside JSON, X-Request-Hash present, no X-NearAI-Cache-Salt.
    assert_ne!(requests[1].body.as_slice(), raw);
    assert_eq!(requests[1].headers["x-request-hash"], "hash-i1");
    assert!(!requests[1].headers.contains_key(CACHE_SALT_HEADER));
    let body_i1: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(body_i1["cache_salt"], "org-derived-salt-0123");
}

#[tokio::test]
async fn e2ee_v4_cold_backend_receives_exact_raw_bytes_and_parses_v4_responses() {
    let upstream = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(|request: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            if body["stream"] == true {
                let c0 = json!({
                    "id": "chatcmpl-v4-sse",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "synthetic-model",
                    "encrypted_event": "aabb"
                });
                let usage = json!({
                    "id": "chatcmpl-v4-sse",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "synthetic-model",
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                    "encrypted_event": "bbcc"
                });
                let end = json!({
                    "id": "chatcmpl-v4-sse",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "synthetic-model",
                    "encrypted_end": "ccdd"
                });
                ResponseTemplate::new(200).set_body_raw(
                    format!("data: {c0}\n\ndata: {usage}\n\ndata: {end}\n\ndata: [DONE]\n\n"),
                    "text/event-stream",
                )
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "chatcmpl-v4-json",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "synthetic-model",
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                    "encrypted_response": "aabb"
                }))
            }
        })
        .expect(2)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "rerank-v4",
            "model": "synthetic-model",
            "usage": {"total_tokens": 11},
            "encrypted_response": "eeff"
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/score"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "score-v4",
            "model": "synthetic-model",
            "usage": {"total_tokens": 7},
            "encrypted_response": "0011"
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "img-v4",
            "created": 1700000000,
            "usage": {"images": 2},
            "encrypted_response": "2233"
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    // Cold backend: intentionally NOT probed via /v1/models and does NOT send X-NearAI-Verbatim-Request.
    let provider = Provider::new(Config {
        base_url: upstream.uri(),
        api_key: Some("synthetic-backend-token".into()),
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });

    let v4_headers = || {
        HashMap::from([
            (
                encryption_headers::ENCRYPTION_VERSION.to_string(),
                json!("4"),
            ),
            (
                encryption_headers::SIGNING_ALGO.to_string(),
                json!("ed25519"),
            ),
            (
                encryption_headers::CLIENT_PUB_KEY.to_string(),
                json!("11".repeat(32)),
            ),
        ])
    };

    // 1. Non-streaming v4 chat completion.
    let raw_chat_json =
        br#"{"model":"synthetic-model","stream":false,"encrypted_request":"deadbeef"}"#;
    let mut chat_params = ChatCompletionParams {
        model: "synthetic-model".to_string(),
        messages: vec![],
        temperature: None,
        top_p: None,
        max_tokens: None,
        max_completion_tokens: None,
        stream: Some(false),
        stop: None,
        n: None,
        request_priority: 0,
        placement: PlacementContext::default(),
        frequency_penalty: None,
        presence_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        user: None,
        seed: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        metadata: None,
        store: None,
        stream_options: None,
        service_tier: None,
        modalities: None,
        original_request: None,
        upstream_cache_salt: Some(UpstreamCacheSalt::new("org-salt".to_string())),
        raw_body: Some(Bytes::from_static(raw_chat_json)),
        extra: v4_headers(),
    };
    let chat_resp = provider
        .chat_completion(chat_params.clone(), "v4-hash-1".into())
        .await
        .unwrap();
    assert_eq!(chat_resp.response.id, "chatcmpl-v4-json");
    assert_eq!(chat_resp.response.usage.total_tokens, 6);
    assert_eq!(
        chat_resp.response.extra.get("encrypted_response"),
        Some(&json!("aabb"))
    );

    // 2. Streaming v4 chat completion.
    let raw_chat_sse =
        br#"{"model":"synthetic-model","stream":true,"encrypted_request":"cafebabe"}"#;
    chat_params.stream = Some(true);
    chat_params.raw_body = Some(Bytes::from_static(raw_chat_sse));
    chat_params.extra = v4_headers();
    let stream = provider
        .chat_completion_stream(chat_params, "v4-hash-2".into())
        .await
        .unwrap();
    let events: Vec<_> = stream.try_collect().await.unwrap();
    assert!(events.iter().any(|ev| {
        matches!(
            &ev.chunk,
            Some(StreamChunk::Chat(c)) if c.extra.get("encrypted_end") == Some(&json!("ccdd"))
        )
    }));

    // 3. Rerank v4 passthrough.
    let raw_rerank = br#"{"model":"synthetic-model","encrypted_request":"11223344"}"#;
    let rerank_resp = provider
        .rerank(RerankParams {
            model: "synthetic-model".to_string(),
            query: String::new(),
            documents: vec![],
            extra: v4_headers(),
            raw_body: Some(Bytes::from_static(raw_rerank)),
        })
        .await
        .unwrap();
    assert_eq!(rerank_resp.encrypted_response.as_deref(), Some("eeff"));
    assert_eq!(rerank_resp.usage.as_ref().unwrap().total_tokens, Some(11));
    assert!(rerank_resp.raw_bytes.is_some());

    // 4. Score v4 passthrough.
    let raw_score = br#"{"model":"synthetic-model","encrypted_request":"55667788"}"#;
    let score_resp = provider
        .score(
            ScoreParams {
                model: "synthetic-model".to_string(),
                text_1: String::new(),
                text_2: String::new(),
                extra: v4_headers(),
                raw_body: Some(Bytes::from_static(raw_score)),
            },
            "score-hash".to_string(),
        )
        .await
        .unwrap();
    assert_eq!(score_resp.encrypted_response.as_deref(), Some("0011"));
    assert_eq!(score_resp.usage.as_ref().unwrap().total_tokens, Some(7));
    assert!(score_resp.raw_bytes.is_some());

    // 5. Image generation v4 passthrough.
    let raw_img = br#"{"model":"synthetic-model","encrypted_request":"99aabbcc"}"#;
    let img_resp = provider
        .image_generation(
            ImageGenerationParams {
                model: "synthetic-model".to_string(),
                prompt: String::new(),
                n: None,
                size: None,
                response_format: None,
                quality: None,
                style: None,
                extra: v4_headers(),
                raw_body: Some(Bytes::from_static(raw_img)),
            },
            "img-hash".to_string(),
        )
        .await
        .unwrap();
    assert_eq!(
        img_resp.response.encrypted_response.as_deref(),
        Some("2233")
    );
    assert_eq!(img_resp.response.usage.as_ref().unwrap().images, Some(2));

    let received = upstream.received_requests().await.unwrap();
    assert_eq!(received.len(), 5);
    assert_eq!(received[0].body.as_slice(), raw_chat_json);
    assert_eq!(received[0].headers["x-encryption-version"], "4");
    assert_eq!(received[0].headers[CACHE_SALT_HEADER], "org-salt");
    assert_eq!(received[1].body.as_slice(), raw_chat_sse);
    assert_eq!(received[1].headers[INCLUDE_USAGE_HEADER], "true");
    assert_eq!(received[2].body.as_slice(), raw_rerank);
    assert_eq!(received[3].body.as_slice(), raw_score);
    assert!(!received[3].headers.contains_key("x-request-hash"));
    assert_eq!(received[4].body.as_slice(), raw_img);
    assert!(!received[4].headers.contains_key("x-request-hash"));
}

#[tokio::test]
async fn image_and_score_retain_request_hash_for_v3_and_omit_for_v4() {
    let upstream = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .respond_with(|request: &wiremock::Request| {
            if request
                .headers
                .get("x-encryption-version")
                .and_then(|v| v.to_str().ok())
                == Some("4")
            {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "img-v4-1",
                    "encrypted_response": "aabb",
                    "usage": {"images": 1}
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "img-v3-1",
                    "created": 1,
                    "data": [{"b64_json": "AA=="}]
                }))
            }
        })
        .expect(2)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/score"))
        .respond_with(|request: &wiremock::Request| {
            if request
                .headers
                .get("x-encryption-version")
                .and_then(|v| v.to_str().ok())
                == Some("4")
            {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "score-v4-1",
                    "encrypted_response": "ccdd",
                    "usage": {"prompt_tokens": 3, "total_tokens": 3}
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "score-v3-1",
                    "object": "list",
                    "created": 1,
                    "model": "synthetic-model",
                    "data": [{"index": 0, "object": "score", "score": 0.9}],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3}
                }))
            }
        })
        .expect(2)
        .mount(&upstream)
        .await;

    let provider = Provider::new(Config {
        base_url: upstream.uri(),
        api_key: Some("synthetic-backend-token".into()),
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });

    let headers_with_version = |ver: &str| {
        let mut m = HashMap::new();
        m.insert("x_signing_algo".to_string(), json!("ed25519"));
        m.insert("x_client_pub_key".to_string(), json!("00".repeat(32)));
        m.insert("x_encryption_version".to_string(), json!(ver));
        m
    };

    // Image v3 retains X-Request-Hash; Image v4 omits it.
    provider
        .image_generation(
            ImageGenerationParams {
                model: "synthetic-model".to_string(),
                prompt: "cipher".to_string(),
                n: Some(1),
                size: None,
                response_format: None,
                quality: None,
                style: None,
                extra: headers_with_version("3"),
                raw_body: None,
            },
            "img-v3-hash".to_string(),
        )
        .await
        .unwrap();
    provider
        .image_generation(
            ImageGenerationParams {
                model: "synthetic-model".to_string(),
                prompt: String::new(),
                n: None,
                size: None,
                response_format: None,
                quality: None,
                style: None,
                extra: headers_with_version("4"),
                raw_body: Some(Bytes::from_static(
                    br#"{"model":"synthetic-model","encrypted_request":"1122"}"#,
                )),
            },
            "img-v4-hash".to_string(),
        )
        .await
        .unwrap();

    // Score v3 retains X-Request-Hash; Score v4 omits it.
    provider
        .score(
            ScoreParams {
                model: "synthetic-model".to_string(),
                text_1: "a".to_string(),
                text_2: "b".to_string(),
                extra: headers_with_version("3"),
                raw_body: None,
            },
            "score-v3-hash".to_string(),
        )
        .await
        .unwrap();
    provider
        .score(
            ScoreParams {
                model: "synthetic-model".to_string(),
                text_1: String::new(),
                text_2: String::new(),
                extra: headers_with_version("4"),
                raw_body: Some(Bytes::from_static(
                    br#"{"model":"synthetic-model","encrypted_request":"3344"}"#,
                )),
            },
            "score-v4-hash".to_string(),
        )
        .await
        .unwrap();

    let received = upstream.received_requests().await.unwrap();
    assert_eq!(received.len(), 4);
    assert_eq!(received[0].headers["x-request-hash"], "img-v3-hash");
    assert!(!received[1].headers.contains_key("x-request-hash"));
    assert_eq!(received[2].headers["x-request-hash"], "score-v3-hash");
    assert!(!received[3].headers.contains_key("x-request-hash"));
}

#[tokio::test]
async fn v4_first_frame_encrypted_abort_returns_original_stream_without_sibling_failover() {
    let upstream = MockServer::start().await;
    let port = upstream.address().port();

    let abort_frame = json!({
        "id": "chatcmpl-v4-abort-0",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "synthetic-model",
        "encrypted_abort": "deadbeef"
    });
    let abort_sse = format!("data: {abort_frame}\n\ndata: [DONE]\n\n");

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(VERBATIM_REQUEST_HEADER, "1")
                .set_body_raw(abort_sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    struct DualVerifier {
        addr: std::net::SocketAddr,
    }

    #[async_trait]
    impl crate::BackendVerifier for DualVerifier {
        async fn create_verified_client(
            &self,
            _base_url: &str,
        ) -> Result<Client, crate::BackendVerifyError> {
            unreachable!("Fleet calls create_verified_client_with_capabilities")
        }

        async fn create_verified_client_with_capabilities(
            &self,
            base_url: &str,
        ) -> Result<crate::VerifiedBackendClient, crate::BackendVerifyError> {
            let host = reqwest::Url::parse(base_url)
                .unwrap()
                .host_str()
                .unwrap()
                .to_string();
            let client = Client::builder().resolve(&host, self.addr).build().unwrap();
            Ok(crate::VerifiedBackendClient {
                client,
                verbatim_request: crate::VerbatimRequestSupport::Supported,
            })
        }
    }

    let fingerprint_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
    let provider = Provider::new_with_verifier(
        Config {
            base_url: format!("http://model.fleet.test:{port}"),
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        fingerprint_state,
        Arc::new(DualVerifier {
            addr: *upstream.address(),
        }),
    );
    provider.set_backend_count(2);
    provider
        .fleet
        .set_backend_keys(HashMap::from([("shared-key".to_string(), vec![0, 1])]));

    let raw_v4 = br#"{"model":"synthetic-model","stream":true,"encrypted_request":"aabbccdd"}"#;
    let mut extra = HashMap::new();
    extra.insert("x_signing_algo".to_string(), json!("ed25519"));
    extra.insert("x_client_pub_key".to_string(), json!("11".repeat(32)));
    extra.insert("x_model_pub_key".to_string(), json!("shared-key"));
    extra.insert("x_encryption_version".to_string(), json!("4"));
    let params = ChatCompletionParams {
        model: "synthetic-model".to_string(),
        messages: vec![],
        temperature: None,
        top_p: None,
        max_tokens: None,
        max_completion_tokens: None,
        stream: Some(true),
        stop: None,
        n: None,
        request_priority: 0,
        placement: PlacementContext::default(),
        frequency_penalty: None,
        presence_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        user: None,
        seed: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        metadata: None,
        store: None,
        stream_options: None,
        service_tier: None,
        modalities: None,
        original_request: None,
        upstream_cache_salt: Some(UpstreamCacheSalt::new("org-salt".to_string())),
        raw_body: Some(Bytes::from_static(raw_v4)),
        extra,
    };

    let stream = provider
        .chat_completion_stream(params, "v4-abort-hash".into())
        .await
        .expect("first-frame encrypted_abort should be returned to caller");
    let events: Vec<_> = stream.try_collect().await.unwrap();
    assert!(
        events
            .iter()
            .any(|ev| ev.v4_frame_kind() == Some(crate::V4SseFrameKind::Abort)),
        "caller must receive the original encrypted_abort frame"
    );

    // Crucially, only ONE backend must have received the request (no sibling failover).
    let received = upstream.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
}

#[tokio::test]
async fn fallback_and_backoff_keep_unknown_capability_distinct_and_discover_verbatim() {
    let upstream = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(VERBATIM_REQUEST_HEADER, "1")
                .set_body_json(json!({
                    "object": "list",
                    "data": [{
                        "id": "synthetic-model",
                        "object": "model",
                        "created": 0,
                        "owned_by": "nearai"
                    }]
                })),
        )
        .expect(2)
        .mount(&upstream)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(VERBATIM_REQUEST_HEADER, "1")
                .set_body_json(json!({
                    "id": "chatcmpl-cold-verbatim",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "synthetic-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                })),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    struct ChannelBindingFailVerifier;

    #[async_trait]
    impl crate::BackendVerifier for ChannelBindingFailVerifier {
        async fn create_verified_client(
            &self,
            _base_url: &str,
        ) -> Result<Client, crate::BackendVerifyError> {
            Err(crate::BackendVerifyError::ChannelBinding(
                "simulated channel binding mismatch".to_string(),
            ))
        }
    }

    let provider = Provider::new_with_verifier(
        Config {
            base_url: upstream.uri(),
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        Arc::new(ChannelBindingFailVerifier),
    );
    provider.add_verified_fingerprint("deadbeef".to_string());

    // Initial channel-binding failure returns fallback client with Unknown (not Legacy).
    let fallback_first = provider.fleet.get_or_verify_index_client(0).await.unwrap();
    assert_eq!(
        fallback_first.verbatim_request,
        crate::VerbatimRequestSupport::Unknown
    );
    // Subsequent call during channel-binding backoff also keeps Unknown until discovered.
    let fallback_backoff = provider.fleet.get_or_verify_index_client(0).await.unwrap();
    assert_eq!(
        fallback_backoff.verbatim_request,
        crate::VerbatimRequestSupport::Unknown
    );

    // Resolving capability on the attempt probes /v1/models once and caches Supported on index 0.
    assert!(
        provider
            .fleet
            .resolve_verbatim_for_attempt(Some(0), &fallback_backoff, true)
            .await
    );
    let fallback_cached = provider.fleet.get_or_verify_index_client(0).await.unwrap();
    assert_eq!(
        fallback_cached.verbatim_request,
        crate::VerbatimRequestSupport::Supported
    );

    // Cold single-backend chat_completion (without prior models()) discovers verbatim before POST.
    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;
    let res = provider
        .chat_completion(verbatim_params(raw, false), "client-hash-cold".into())
        .await
        .unwrap();
    assert_eq!(res.response.id, "chatcmpl-cold-verbatim");

    let chat_reqs: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(chat_reqs.len(), 1);
    assert_eq!(chat_reqs[0].body.as_slice(), raw);
    assert!(!chat_reqs[0].headers.contains_key("x-request-hash"));
    assert_eq!(
        chat_reqs[0].headers[CACHE_SALT_HEADER],
        "org-derived-salt-0123"
    );
}
