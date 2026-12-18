use super::super::InferenceProviderPool;
use super::*;
use crate::usage_sink::test_support::{facts, install_sink};
use crate::usage_sink::{request_usage, with_request_usage};
use inference_providers::mock::MockProvider;
use inference_providers::responses_raw::ResponsesRawResponse;
use inference_providers::ProviderTier;
use serde_json::json;
use std::sync::Arc;

/// The bound ends an attempt of any call with that call's own timeout error.
#[tokio::test(start_paused = true)]
async fn a_bound_ends_an_attempt_with_the_error_of_its_call() {
    let ended = bound_attempt(
        Some(1_500),
        |seconds| format!("timed out after {seconds}s"),
        std::future::pending::<Result<(), String>>(),
    )
    .await;
    assert_eq!(ended, Err("timed out after 2s".to_string()));
    let unbound = bound_attempt(None, |_| String::new(), async { Ok::<_, String>(1) }).await;
    assert_eq!(unbound, Ok(1));
}

/// A native request of the admitted route: its candidate (the fourth, the mock being an
/// external provider) carries `limits`.
fn route_with(
    limits: cloud_platform_events::admit::RouteLimits,
) -> std::sync::Arc<crate::usage_sink::RequestUsage> {
    let mut admission = facts(4, 0, cloud_platform_events::registry::Tier::Headroom);
    admission.allowed.route[3].limits = limits;
    request_usage(admission).expect("a destination is installed")
}

fn empty_anthropic_response() -> inference_providers::AnthropicRawResponse {
    inference_providers::AnthropicRawResponse {
        status: reqwest::StatusCode::OK,
        headers: Default::default(),
        body: Box::pin(futures::stream::empty()),
    }
}

fn anthropic_request(max_tokens: i64) -> inference_providers::AnthropicRawRequest {
    inference_providers::AnthropicRawRequest {
        endpoint: inference_providers::AnthropicRawEndpoint::Messages,
        beta: false,
        body: json!({"max_tokens": max_tokens, "messages": []}),
        headers: Default::default(),
    }
}

/// A native Responses or Anthropic attempt that a provider holds ends at the candidate's
/// timeout with the call's own timeout error.
#[tokio::test]
async fn a_native_attempt_past_the_candidates_timeout_ends() {
    let installed = install_sink(1);
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::NonAttested)
            .with_responses_handler(|_| ResponsesRawResponse {
                status: reqwest::StatusCode::OK,
                headers: Default::default(),
                body: Box::pin(futures::stream::empty()),
            })
            .with_anthropic_raw_handler(|_| empty_anthropic_response()),
    );
    provider
        .set_operation_gate(Some(Arc::new(tokio::sync::Semaphore::new(0))))
        .await;
    let pool = InferenceProviderPool::new(None, Default::default());
    pool.register_provider("native/held".into(), provider).await;
    let usage = route_with(cloud_platform_events::admit::RouteLimits {
        max_tokens: None,
        timeout_ms: Some(50),
    });

    let responses = with_request_usage(
        Some(usage.clone()),
        pool.responses_raw("native/held", json!({"store": false})),
    )
    .await;
    assert!(
        matches!(
            responses,
            Err(CompletionError::Timeout {
                timeout_seconds: 1,
                ..
            })
        ),
        "{:?}",
        responses.err()
    );
    let anthropic = with_request_usage(
        Some(usage),
        pool.anthropic_raw("native/held", anthropic_request(5)),
    )
    .await;
    assert!(
        matches!(anthropic, Err(inference_providers::AnthropicRawError::Transport(ref message))
            if *message == timeout_message(1)),
        "{:?}",
        anthropic.err()
    );
    drop(installed);
}

#[tokio::test]
async fn delayed_stream_id_promotes_once_and_keeps_the_wire_bytes() {
    use futures::StreamExt;
    use inference_providers::{SSEEvent, StreamChunk};

    for ids in [vec!["", "  ", "first", "later"], vec!["", "  "]] {
        let pool = InferenceProviderPool::new(None, Default::default());
        let provider = Arc::new(MockProvider::new());
        let pending = UnclaimedStream::new(provider.clone(), "hash".to_owned());
        let events = ids
            .iter()
            .map(|id| {
                let chunk = json!({
                    "id": id,
                    "model": "model",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "created": 0,
                });

                Ok(SSEEvent {
                    raw_bytes: format!("data: {chunk}\n\n").into(),
                    raw_passthrough: true,
                    chunk: Some(StreamChunk::Chat(serde_json::from_value(chunk).unwrap())),
                })
            })
            .collect::<Vec<_>>();
        let mut stream = pending.track(
            Box::pin(futures::stream::iter(events.clone())),
            pool.clone(),
        );

        for event in events {
            let next = stream.next().await.unwrap().unwrap();
            assert_eq!(next.raw_bytes, event.unwrap().raw_bytes);
            assert!(pool.get_provider_by_chat_id("").await.is_none());
            assert!(pool.get_provider_by_chat_id("  ").await.is_none());
        }

        assert!(stream.next().await.is_none());
        if ids.contains(&"first") {
            assert_eq!(provider.pinned_chat_ids(), vec!["first"]);
            assert!(pool.get_provider_by_chat_id("first").await.is_some());
            assert!(pool.get_provider_by_chat_id("later").await.is_none());
        } else {
            assert_eq!(provider.pinned_chat_ids(), vec![""]);
        }
    }
}

#[test]
fn dropping_a_stream_before_an_id_releases_the_pending_request() {
    let pool = InferenceProviderPool::new(None, Default::default());
    let provider = Arc::new(MockProvider::new());
    let pending = UnclaimedStream::new(provider.clone(), "hash".to_owned());

    let stream = pending.track(Box::pin(futures::stream::pending()), pool);
    drop(stream);

    assert_eq!(provider.pinned_chat_ids(), vec![""]);
}
