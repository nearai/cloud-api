use super::*;
use crate::{RoutingContext, StreamChunk, UpstreamCacheSalt};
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
        routing: RoutingContext::default(),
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
        routing: RoutingContext::default(),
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

struct PlainVerifier;

#[async_trait]
impl crate::BackendVerifier for PlainVerifier {
    async fn create_verified_client(
        &self,
        _base_url: &str,
    ) -> Result<Client, crate::BackendVerifyError> {
        Ok(Client::new())
    }
}

fn snapshot_provider(base_url: String) -> Provider {
    Provider::new_with_verifier(
        Config {
            base_url,
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        Arc::new(PlainVerifier),
    )
}

fn snapshot_target(snapshot: crate::VerbatimRequestSupport) -> crate::VerifiedBackendClient {
    crate::VerifiedBackendClient {
        client: Client::new(),
        verbatim_request: snapshot,
    }
}

#[tokio::test]
async fn observed_supported_overrides_legacy_snapshot() {
    let provider = snapshot_provider("https://model.snapshot.test".to_string());
    provider.set_backend_count(2);
    let target = snapshot_target(crate::VerbatimRequestSupport::Legacy);
    provider.fleet.observe_index_verbatim(0, true);
    assert!(
        provider
            .fleet
            .resolve_verbatim_for_attempt(Some(0), &target, true)
            .await
    );
}

#[tokio::test]
async fn observed_legacy_overrides_supported_snapshot() {
    let provider = snapshot_provider("https://model.snapshot.test".to_string());
    provider.set_backend_count(2);
    let target = snapshot_target(crate::VerbatimRequestSupport::Supported);
    provider.fleet.observe_index_verbatim(0, false);
    assert!(
        !provider
            .fleet
            .resolve_verbatim_for_attempt(Some(0), &target, true)
            .await
    );
}

#[tokio::test]
async fn unknown_observation_keeps_legacy_snapshot() {
    let provider = snapshot_provider("https://model.snapshot.test".to_string());
    provider.set_backend_count(2);
    let target = snapshot_target(crate::VerbatimRequestSupport::Legacy);
    assert_eq!(
        provider.fleet.index_verbatim(0),
        crate::VerbatimRequestSupport::Unknown
    );
    assert!(
        !provider
            .fleet
            .resolve_verbatim_for_attempt(Some(0), &target, true)
            .await
    );
}

#[tokio::test]
async fn fallback_support_prefers_observed_legacy_over_supported_snapshots() {
    let provider = snapshot_provider("https://model.snapshot.test".to_string());
    provider.set_backend_count(2);
    for index in 0..2 {
        *provider.fleet.index_clients[index].lock().unwrap() =
            Some(snapshot_target(crate::VerbatimRequestSupport::Supported));
    }
    assert_eq!(
        provider.fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );
    // Backend 1 is rolled back to an old proxy: the observation must win.
    provider.fleet.observe_index_verbatim(1, false);
    assert_ne!(
        provider.fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );
}

#[tokio::test]
async fn in_place_upgraded_backend_switches_to_verbatim_after_first_response() {
    let upstream = MockServer::start().await;
    let port = upstream.address().port();

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(VERBATIM_REQUEST_HEADER, "1")
                .set_body_json(json!({
                    "id": "chatcmpl-upgraded-in-place",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "synthetic-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                })),
        )
        .expect(2)
        .mount(&upstream)
        .await;

    // Verified while the backend still ran an old proxy: Legacy snapshot.
    struct LegacyAtVerifyVerifier {
        addr: std::net::SocketAddr,
    }

    #[async_trait]
    impl crate::BackendVerifier for LegacyAtVerifyVerifier {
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
                verbatim_request: crate::VerbatimRequestSupport::Legacy,
            })
        }
    }

    let provider = Provider::new_with_verifier(
        Config {
            base_url: format!("http://model.fleet.test:{port}"),
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        Arc::new(LegacyAtVerifyVerifier {
            addr: *upstream.address(),
        }),
    );
    provider.set_backend_count(2);
    provider
        .fleet
        .set_backend_keys(HashMap::from([("key-i0".to_string(), vec![0])]));

    let raw =
        br#"{  "temperature": 0.25 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hello"}] }"#;
    for hash in ["hash-1", "hash-2"] {
        let mut params = verbatim_params(raw, false);
        params
            .extra
            .insert("x_model_pub_key".to_string(), json!("key-i0"));
        provider.chat_completion(params, hash.into()).await.unwrap();
    }

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);

    // Request 1: stale Legacy snapshot, re-serialized JSON plus X-Request-Hash.
    assert_ne!(requests[0].body.as_slice(), raw);
    assert_eq!(requests[0].headers["x-request-hash"], "hash-1");
    assert!(!requests[0].headers.contains_key(CACHE_SALT_HEADER));

    // Request 2: the first response advertised verbatim support.
    assert_eq!(requests[1].body.as_slice(), raw);
    assert!(!requests[1].headers.contains_key("x-request-hash"));
    assert_eq!(
        requests[1].headers[CACHE_SALT_HEADER],
        "org-derived-salt-0123"
    );
}

fn chat_ok_template(with_header: bool) -> ResponseTemplate {
    let template = ResponseTemplate::new(200).set_body_json(json!({
        "id": "chatcmpl-hint",
        "object": "chat.completion",
        "created": 1,
        "model": "synthetic-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    }));
    if with_header {
        template.insert_header(VERBATIM_REQUEST_HEADER, "1")
    } else {
        template
    }
}

fn models_template_without_header() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "object": "list",
        "data": [{"id": "synthetic-model", "object": "model", "created": 0, "owned_by": "nearai"}]
    }))
}

#[tokio::test]
async fn models_listing_without_header_does_not_downgrade_observed_verbatim() {
    let upstream = MockServer::start().await;
    // A front proxy answers /v1/models statically, without the header.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_template_without_header())
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(true))
        .mount(&upstream)
        .await;

    let provider = snapshot_provider(upstream.uri());
    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;

    // The first request is sent before anything is known; its response
    // advertises verbatim support.
    provider
        .chat_completion(verbatim_params(raw, false), "hash-1".into())
        .await
        .unwrap();
    provider
        .chat_completion(verbatim_params(raw, false), "hash-2".into())
        .await
        .unwrap();
    // A models listing without the header runs in between.
    provider.models().await.unwrap();
    provider
        .chat_completion(verbatim_params(raw, false), "hash-3".into())
        .await
        .unwrap();

    let chat_reqs: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(chat_reqs.len(), 3);
    for request in &chat_reqs[1..] {
        assert_eq!(request.body.as_slice(), raw);
        assert!(!request.headers.contains_key("x-request-hash"));
    }
}

#[tokio::test]
async fn verbatim_hint_never_downgrades_an_observation() {
    let provider = snapshot_provider("https://model.snapshot.test".to_string());
    provider.set_backend_count(2);
    let fleet = &provider.fleet;

    // Unknown + absent header: Legacy.
    fleet.observe_index_verbatim_hint(0, false);
    assert_eq!(
        fleet.index_verbatim(0),
        crate::VerbatimRequestSupport::Legacy
    );
    // Header present: Supported, and a later hint without it keeps Supported.
    fleet.observe_index_verbatim_hint(0, true);
    assert_eq!(
        fleet.index_verbatim(0),
        crate::VerbatimRequestSupport::Supported
    );
    fleet.observe_index_verbatim_hint(0, false);
    assert_eq!(
        fleet.index_verbatim(0),
        crate::VerbatimRequestSupport::Supported
    );

    // A supported observation from a response survives a hint as well.
    fleet.observe_index_verbatim(1, true);
    fleet.observe_index_verbatim_hint(1, false);
    assert_eq!(
        fleet.index_verbatim(1),
        crate::VerbatimRequestSupport::Supported
    );

    // Resetting to Unknown makes the hint effective again.
    fleet.clear_index_verbatim(1);
    fleet.observe_index_verbatim_hint(1, false);
    assert_eq!(
        fleet.index_verbatim(1),
        crate::VerbatimRequestSupport::Legacy
    );

    // A Legacy observed from an inference response is not upgraded by a hint.
    fleet.observe_index_verbatim(1, false);
    fleet.observe_index_verbatim_hint(1, true);
    assert_eq!(
        fleet.index_verbatim(1),
        crate::VerbatimRequestSupport::Legacy
    );
}

#[tokio::test]
async fn error_page_without_header_does_not_downgrade_observed_verbatim() {
    let upstream = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_template_without_header())
        .mount(&upstream)
        .await;
    // Chat 1 succeeds with the header, chat 2 gets a front-proxy 502 without
    // it, chat 3 succeeds again.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(true))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(502).set_body_string("bad gateway"))
        .up_to_n_times(1)
        .with_priority(2)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(true))
        .with_priority(3)
        .mount(&upstream)
        .await;

    let provider = snapshot_provider(upstream.uri());
    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;

    provider
        .chat_completion(verbatim_params(raw, false), "hash-1".into())
        .await
        .unwrap();
    assert!(provider
        .chat_completion(verbatim_params(raw, false), "hash-2".into())
        .await
        .is_err());
    assert_eq!(
        provider.fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );
    provider
        .chat_completion(verbatim_params(raw, false), "hash-3".into())
        .await
        .unwrap();

    let chat_reqs: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(chat_reqs.len(), 3);
    for request in &chat_reqs[1..] {
        assert_eq!(request.body.as_slice(), raw);
        assert!(!request.headers.contains_key("x-request-hash"));
    }
}

#[tokio::test]
async fn models_header_does_not_override_legacy_inference_response() {
    let upstream = MockServer::start().await;
    // The front proxy advertises the header on /v1/models; the inference
    // proxy behind it does not.
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_template_without_header().insert_header(VERBATIM_REQUEST_HEADER, "1"))
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(false))
        .mount(&upstream)
        .await;

    let provider = snapshot_provider(upstream.uri());
    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;

    provider
        .chat_completion(verbatim_params(raw, false), "hash-1".into())
        .await
        .unwrap();
    provider.models().await.unwrap();
    provider
        .chat_completion(verbatim_params(raw, false), "hash-2".into())
        .await
        .unwrap();

    let chat_reqs: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(chat_reqs.len(), 2);
    // The probe's header made request 1 verbatim; its response said Legacy,
    // and the models listing afterwards does not undo that.
    assert_eq!(chat_reqs[0].body.as_slice(), raw);
    assert_ne!(chat_reqs[1].body.as_slice(), raw);
    assert_eq!(chat_reqs[1].headers["x-request-hash"], "hash-2");
}

#[tokio::test]
async fn fallback_verbatim_hint_never_downgrades_an_observation() {
    let provider = snapshot_provider("http://127.0.0.1:1".to_string());
    let fleet = &provider.fleet;
    assert_eq!(
        fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Unknown
    );
    fleet.observe_fallback_verbatim_hint(false);
    assert_eq!(
        fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Legacy
    );
    fleet.observe_fallback_verbatim_hint(true);
    assert_eq!(
        fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );
    fleet.observe_fallback_verbatim_hint(false);
    assert_eq!(
        fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );
}

#[tokio::test]
async fn chat_response_without_header_downgrades_observed_verbatim() {
    let upstream = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_template_without_header())
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(false))
        .mount(&upstream)
        .await;

    let provider = snapshot_provider(upstream.uri());
    // Previously observed as supported; the proxy was then rolled back.
    provider.fleet.observe_fallback_verbatim(true);
    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;

    provider
        .chat_completion(verbatim_params(raw, false), "hash-1".into())
        .await
        .unwrap();
    assert_eq!(
        provider.fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Legacy
    );
    provider
        .chat_completion(verbatim_params(raw, false), "hash-2".into())
        .await
        .unwrap();

    let chat_reqs: Vec<_> = upstream
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(chat_reqs.len(), 2);
    assert_eq!(chat_reqs[0].body.as_slice(), raw);
    assert_ne!(chat_reqs[1].body.as_slice(), raw);
    assert_eq!(chat_reqs[1].headers["x-request-hash"], "hash-2");
}

#[tokio::test]
async fn headerless_error_does_not_downgrade_supported_indexed_backend() {
    let upstream = MockServer::start().await;
    let port = upstream.address().port();

    // First non-streaming call hits a headerless 503 (e.g. front proxy error),
    // second call succeeds with the verbatim capability header.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503).set_body_string("service unavailable"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(true))
        .expect(1)
        .mount(&upstream)
        .await;

    struct SupportedAtVerifyVerifier {
        addr: std::net::SocketAddr,
    }

    #[async_trait]
    impl crate::BackendVerifier for SupportedAtVerifyVerifier {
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

    let provider = Provider::new_with_verifier(
        Config {
            base_url: format!("{}://model.fleet.test:{port}", "http"),
            api_key: Some("synthetic-backend-token".into()),
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        },
        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        Arc::new(SupportedAtVerifyVerifier {
            addr: *upstream.address(),
        }),
    );
    provider.set_backend_count(2);
    provider
        .fleet
        .set_backend_keys(HashMap::from([("key-i0".to_string(), vec![0])]));

    let raw =
        br#"{  "temperature": 0.25 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hello"}] }"#;

    let mut p1 = verbatim_params(raw, false);
    p1.extra
        .insert("x_model_pub_key".to_string(), json!("key-i0"));
    assert!(provider.chat_completion(p1, "hash-1".into()).await.is_err());
    assert_eq!(
        provider.fleet.index_verbatim(0),
        crate::VerbatimRequestSupport::Supported
    );

    let mut p2 = verbatim_params(raw, false);
    p2.extra
        .insert("x_model_pub_key".to_string(), json!("key-i0"));
    provider.chat_completion(p2, "hash-2".into()).await.unwrap();

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request.body.as_slice(), raw);
        assert!(!request.headers.contains_key("x-request-hash"));
        assert_eq!(request.headers[CACHE_SALT_HEADER], "org-derived-salt-0123");
    }
}

#[tokio::test]
async fn headerless_error_does_not_downgrade_supported_fallback_backend() {
    let upstream = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok_template(true))
        .expect(1)
        .mount(&upstream)
        .await;

    let provider = snapshot_provider(upstream.uri());
    provider.fleet.observe_fallback_verbatim(true);

    let raw = br#"{  "temperature": 0.1 , "model": "synthetic-model", "messages": [{"role": "user", "content": "hi"}] }"#;
    assert!(provider
        .chat_completion(verbatim_params(raw, false), "hash-1".into())
        .await
        .is_err());
    assert_eq!(
        provider.fleet.fallback_verbatim_support(),
        crate::VerbatimRequestSupport::Supported
    );

    provider
        .chat_completion(verbatim_params(raw, false), "hash-2".into())
        .await
        .unwrap();

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request.body.as_slice(), raw);
        assert!(!request.headers.contains_key("x-request-hash"));
    }
}
