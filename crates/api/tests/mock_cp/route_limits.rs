//! The limits of the route candidate a request is sent to (`RouteCandidate.limits`): a provider
//! attempt that runs past the candidate's `timeout_ms` ends as the provider's own timeout error
//! does. The candidate's `max_tokens` is not applied by the gateway (the platform refuses a
//! request that exceeds it at admit): the request is sent as the caller made it.

use crate::admit::route;
use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, CatalogModelFixture, GrantFixture};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use cloud_platform_events::admit::RouteLimits;
use inference_providers::mock::{MockProvider, ResponseTemplate};
use inference_providers::CompletionError;
use serde_json::{json, Value};
use std::future::IntoFuture;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

/// Mounts a key whose route candidates all carry `limits`.
async fn tenant_with_limits(stack: &Stack, label: &str, limits: RouteLimits) -> String {
    let api_key = key(label);
    let grant = GrantFixture::tenant();
    let mut admitted = grant.admitted();
    admitted.route = route(admitted.route.len() as u32)
        .into_iter()
        .map(|mut candidate| {
            candidate.limits = limits;
            candidate
        })
        .collect();
    stack.cp.grant_admitted(&api_key, &grant, admitted).await;
    api_key
}

fn body(stream: bool, requested: Option<i64>) -> Value {
    let mut body = json!({"model": MODEL, "stream": stream,
        "messages": [{"role": "user", "content": "synthetic test"}]});
    if let Some(requested) = requested {
        body["max_tokens"] = json!(requested);
    }
    body
}

/// A candidate's `max_tokens` does not change the request: the provider receives the caller's
/// output cap (or none) and the caller's bytes, so its signature covers them.
#[tokio::test]
async fn a_candidate_cap_does_not_change_the_request() {
    let stack = Stack::start().await;
    let api_key = tenant_with_limits(
        &stack,
        "uncapped",
        RouteLimits {
            max_tokens: Some(10),
            timeout_ms: None,
        },
    )
    .await;
    for stream in [false, true] {
        for requested in [Some(100), None] {
            let response = stack.chat(&api_key, body(stream, requested)).await;
            assert_eq!(response.status_code(), 200, "{}", response.text());
            let params = stack.provider.last_chat_params().await.expect("a call");
            assert_eq!(
                params.max_tokens, requested,
                "stream {stream}, asked {requested:?}"
            );
            assert_eq!(params.max_completion_tokens, None);
            assert!(
                params.raw_body.is_some(),
                "stream {stream}, asked {requested:?}: the caller's bytes are kept"
            );
        }
    }
}

/// A route's timeout of 0 would fail every attempt: it is no limit.
#[tokio::test]
async fn a_route_timeout_of_zero_is_no_limit() {
    let stack = Stack::start().await;
    let api_key = tenant_with_limits(
        &stack,
        "zero",
        RouteLimits {
            max_tokens: Some(0),
            timeout_ms: Some(0),
        },
    )
    .await;
    for stream in [false, true] {
        let response = stack.chat(&api_key, body(stream, Some(100))).await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
    }
}

/// An attempt past the candidate's timeout ends as the provider's own timeout does, whole or
/// streamed (a stream is bound up to its first chunk), and a streamed one the pool abandoned
/// gives back what the provider kept for it.
#[tokio::test]
async fn an_attempt_past_the_candidates_timeout_ends_like_a_provider_timeout() {
    let stack = Stack::start().await;
    for stream in [false, true] {
        // What the provider's own timeout answers, and how many calls it takes.
        let (plain_key, _) = stack.tenant(&format!("provider-timeout-{stream}")).await;
        let timeout = CompletionError::Timeout {
            operation: "chat_completion".to_string(),
            timeout_seconds: 1,
        };
        if stream {
            stack
                .provider
                .set_stream_error_override(Some(timeout))
                .await;
        } else {
            stack.provider.set_error_override(Some(timeout)).await;
        }
        let calls = stack.provider.chat_completion_call_count();
        let expected = stack.chat(&plain_key, body(stream, None)).await;
        let expected_calls = stack.provider.chat_completion_call_count() - calls;
        assert_ne!(expected.status_code(), 200);
        stack.provider.set_error_override(None).await;
        stack.provider.set_stream_error_override(None).await;

        // The provider holds every call (a stream, before its first chunk) and nothing
        // releases it; the candidate's timeout ends it.
        let slow_key = tenant_with_limits(
            &stack,
            &format!("slow-{stream}"),
            RouteLimits {
                max_tokens: None,
                timeout_ms: Some(100),
            },
        )
        .await;
        let gate = Arc::new(Semaphore::new(0));
        let held = if stream {
            ResponseTemplate::new("never sent").with_stream_pause_after(0, gate)
        } else {
            ResponseTemplate::new("never sent").with_completion_gate(gate)
        };
        stack.provider.set_default_response(held).await;
        let calls = stack.provider.chat_completion_call_count();
        let pins = stack.provider.pinned_chat_ids().len();
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            stack.chat(&slow_key, body(stream, None)).into_future(),
        )
        .await
        .expect("the candidate's timeout ends the attempt");
        assert_eq!(
            response.status_code(),
            expected.status_code(),
            "stream {stream}"
        );
        assert_eq!(
            response.json::<Value>(),
            expected.json::<Value>(),
            "stream {stream}"
        );
        assert_eq!(
            stack.provider.chat_completion_call_count() - calls,
            expected_calls,
            "stream {stream}"
        );
        if stream {
            assert!(
                stack.provider.pinned_chat_ids().len() > pins,
                "the abandoned stream's per-request entries were released"
            );
        }
        stack
            .provider
            .set_default_response(ResponseTemplate::new("ok"))
            .await;
    }
}

const RERANKER: &str = "Qwen/Qwen3-Reranker-0.6B";
const EMBEDDING: &str = "Qwen/Qwen3-Embedding-0.6B";
const IMAGE: &str = "Qwen/Qwen-Image-2512";
const PRIVACY: &str = "openai/privacy-filter";

fn png() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ]
}

/// The routes that are not chat, as one request each, with the status a route timeout ends
/// them with.
fn timed_routes(stack: &Stack, key: &str) -> Vec<(&'static str, axum_test::TestRequest, u16)> {
    let json_post = |path: &str, body: Value| stack.post(key, path, body);
    vec![
        (
            "embeddings",
            json_post("/v1/embeddings", json!({"model": EMBEDDING, "input": "hi"})),
            500,
        ),
        (
            "rerank",
            json_post(
                "/v1/rerank",
                json!({"model": RERANKER, "query": "q", "documents": ["a", "b"]}),
            ),
            502,
        ),
        (
            "score",
            json_post(
                "/v1/score",
                json!({"model": RERANKER, "text_1": "a", "text_2": "b"}),
            ),
            502,
        ),
        (
            "privacy classify",
            json_post(
                "/v1/privacy/classify",
                json!({"model": PRIVACY, "input": "hello", "threshold": 0.5}),
            ),
            504,
        ),
        (
            "image generation",
            json_post(
                "/v1/images/generations",
                json!({"model": IMAGE, "prompt": "a sunset", "n": 1,
                    "response_format": "b64_json"}),
            ),
            504,
        ),
        (
            "image edit",
            stack
                .server
                .post("/v1/images/edits")
                .add_header("Authorization", format!("Bearer {key}"))
                .add_header("User-Agent", crate::common::MOCK_USER_AGENT)
                .multipart(
                    axum_test::multipart::MultipartForm::new()
                        .add_part(
                            "image",
                            axum_test::multipart::Part::bytes(png())
                                .file_name("image.png")
                                .mime_type("image/png"),
                        )
                        .add_text("model", IMAGE)
                        .add_text("prompt", "Make the sky clear"),
                ),
            504,
        ),
    ]
}

/// Every route that is not chat bounds its provider attempt by the candidate's timeout: a
/// provider that holds the call is answered with the route's timeout, never waited for.
#[tokio::test]
async fn a_held_attempt_of_every_other_route_ends_at_the_candidates_timeout() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(MODEL, QWEN_INPUT_COST, QWEN_OUTPUT_COST),
            CatalogModelFixture::listed(RERANKER, 1_000, 0),
            CatalogModelFixture::listed(EMBEDDING, 1_000, 0),
            CatalogModelFixture::listed(IMAGE, 0, 0),
            CatalogModelFixture::listed(PRIVACY, 1_000, 0),
        ],
        ..StackOptions::default()
    })
    .await;
    let key = tenant_with_limits(
        &stack,
        "held",
        RouteLimits {
            max_tokens: None,
            timeout_ms: Some(100),
        },
    )
    .await;
    stack
        .provider
        .set_operation_gate(Some(Arc::new(Semaphore::new(0))))
        .await;
    for (name, request, expected) in timed_routes(&stack, &key) {
        let response = tokio::time::timeout(Duration::from_secs(5), request.into_future())
            .await
            .unwrap_or_else(|_| panic!("{name}: the candidate's timeout ends the attempt"));
        assert_eq!(
            response.status_code(),
            expected,
            "{name}: {}",
            response.text()
        );
        if name == "image edit" {
            assert_eq!(
                response.json::<Value>()["error"],
                json!({"message": "Image edit failed", "type": "server_error",
                    "param": null, "code": null})
            );
        }
    }
}

const NATIVE_RESPONSES: &str = "openai/route-limits";
const NATIVE_ANTHROPIC: &str = "anthropic/route-limits";

/// The native Responses and Anthropic routes: a provider that holds the call is answered with
/// the route's timeout.
#[tokio::test]
async fn the_native_routes_end_at_the_candidates_timeout() {
    let stack = Stack::start_with(StackOptions {
        models: vec![
            CatalogModelFixture::listed(NATIVE_RESPONSES, 1_000, 1_000),
            CatalogModelFixture::listed(NATIVE_ANTHROPIC, 1_000, 1_000).anthropic_backend(),
        ],
        enable_anthropic_messages: true,
        ..StackOptions::default()
    })
    .await;
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_responses_handler(
                |_| inference_providers::responses_raw::ResponsesRawResponse {
                    status: axum::http::StatusCode::OK,
                    headers: Default::default(),
                    body: Box::pin(futures::stream::empty()),
                },
            )
            .with_anthropic_raw_handler(|_| inference_providers::AnthropicRawResponse {
                status: axum::http::StatusCode::OK,
                headers: Default::default(),
                body: Box::pin(futures::stream::empty()),
            }),
    );
    for model in [NATIVE_RESPONSES, NATIVE_ANTHROPIC] {
        stack
            .pool
            .register_provider(
                model.to_string(),
                provider.clone() as Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
            )
            .await;
    }
    let key = tenant_with_limits(
        &stack,
        "native",
        RouteLimits {
            max_tokens: None,
            timeout_ms: Some(100),
        },
    )
    .await;
    let responses = json!({"model": NATIVE_RESPONSES, "input": "hi", "store": false,
        "max_output_tokens": 100_000});
    let anthropic = json!({"model": NATIVE_ANTHROPIC, "max_tokens": 64_000,
        "messages": [{"role": "user", "content": "hi"}]});
    let requests = |stack: &Stack| {
        [
            stack.post(&key, "/v1/responses", responses.clone()),
            stack
                .post(&key, "/v1/messages", anthropic.clone())
                .add_header("x-api-key", &key)
                .add_header("anthropic-version", "2023-06-01"),
        ]
    };
    provider
        .set_operation_gate(Some(Arc::new(Semaphore::new(0))))
        .await;
    for (name, request) in ["responses", "anthropic"].into_iter().zip(requests(&stack)) {
        let response = tokio::time::timeout(Duration::from_secs(5), request.into_future())
            .await
            .unwrap_or_else(|_| panic!("{name}: the candidate's timeout ends the attempt"));
        assert_eq!(response.status_code(), 502, "{name}: {}", response.text());
    }
}
