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
