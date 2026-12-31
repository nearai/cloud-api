use super::intercept_stream::{spawn_usage_write, METRIC_ESTIMATED_STREAM_USAGE};
use super::*;
use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
use crate::metrics::consts::{
    METRIC_LATENCY_DECODING_TIME, METRIC_LATENCY_STREAMING_TTFT_BY_INPUT,
    METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT, METRIC_LATENCY_TTFT,
};
use crate::test_utils::MockAttestationService;
use crate::usage_sink::test_support::{install_sink, qty, total_input, Installed};
use bytes::Bytes;
use cloud_platform_events::registry::Meter;
use futures::{stream, StreamExt};
use futures_util::Stream;
use inference_providers::models::{
    ChatChoice, ChatCompletionChunk, ChatDelta, FinishReason, TokenUsage,
};
use inference_providers::{SSEEvent, StreamChunk};
use std::time::Duration;

#[tokio::test]
async fn background_usage_write_survives_wait_timeout() {
    let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
    let write = async move {
        // sleep: the write has to outlast the wait below.
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = finished_tx.send(());
        Ok(())
    };
    let task = spawn_usage_write(
        &tokio::runtime::Handle::current(),
        write,
        Uuid::new_v4(),
        Duration::from_secs(1),
        || {},
    );

    assert!(tokio::time::timeout(Duration::from_millis(10), task)
        .await
        .is_err());
    assert!(
        tokio::time::timeout(Duration::from_millis(300), finished_rx)
            .await
            .expect("background write should finish")
            .is_ok()
    );
}

#[tokio::test]
async fn background_usage_write_has_hard_cap() {
    let (held_tx, held_rx) = tokio::sync::oneshot::channel::<()>();
    let write = async move {
        let _held_tx = held_tx;
        std::future::pending::<()>().await;
        Ok(())
    };
    let task = spawn_usage_write(
        &tokio::runtime::Handle::current(),
        write,
        Uuid::new_v4(),
        Duration::from_millis(30),
        || {},
    );

    assert!(tokio::time::timeout(Duration::from_millis(300), task)
        .await
        .expect("hard cap should finish the task")
        .is_ok());
    assert!(held_rx.await.is_err(), "hard cap should cancel the write");
}

fn terminal_test_stream(
    events: Vec<Result<SSEEvent, inference_providers::CompletionError>>,
) -> InterceptStream<
    impl Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
> {
    let now = Instant::now();
    InterceptStream {
        inner: stream::iter(events),
        attestation_service: Arc::new(MockAttestationService),
        metrics_service: Arc::new(CapturingMetricsService::new()),
        request_id: Uuid::new_v4(),
        organization_id: Uuid::new_v4(),
        workspace_id: Uuid::new_v4(),
        api_key_id: Uuid::new_v4(),
        model_id: Uuid::new_v4(),
        inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
        service_start_time: now,
        provider_start_time: now,
        first_token_received: false,
        first_token_time: None,
        ttft_ms: None,
        token_count: 0,
        observed_chunk_count: 0,
        last_token_time: None,
        total_itl_ms: 0.0,
        metric_tags: CompletionServiceImpl::create_metric_tags("test-model"),
        last_usage_stats: None,
        estimated_input_tokens: 7,
        streamed_output_bytes: 0,
        output_bytes_at_last_usage: 0,
        usage_estimate_incomplete_streams: true,
        last_chat_id: None,
        stream_completed: false,
        saw_upstream_done_marker: false,
        is_e2ee_v4: false,
        v4_saw_end: false,
        v4_saw_abort: false,
        usage_ticket: crate::usage_sink::test_support::unattached_ticket(),
        model_name: "test-model".to_string(),
        last_finish_reason: None,
        last_error: None,
        state: StreamState::Streaming,
        attestation_supported: false,
        store_provider_chat_signature: true,
        provider_attribution: crate::usage::ProviderAttribution::default(),
        cache_write_cost_per_token: None,
        requested_service_tier: None,
        provider_service_tier: None,
        latency_reporter: None,
        tracing_context: None,
        caller_credential: None,
    }
}

fn terminal_control_event(raw_bytes: &'static [u8]) -> SSEEvent {
    SSEEvent {
        raw_bytes: Bytes::from_static(raw_bytes),
        chunk: None,
        raw_passthrough: true,
    }
}

fn usage_test_chunk(
    content: Option<&str>,
    reasoning_content: Option<&str>,
    usage: Option<TokenUsage>,
    finish_reason: Option<FinishReason>,
) -> SSEEvent {
    SSEEvent {
        raw_bytes: Bytes::from_static(b"data: test\n\n"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-usage-test".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: "test-model".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                delta: Some(ChatDelta {
                    content: content.map(str::to_string),
                    reasoning_content: reasoning_content.map(str::to_string),
                    ..Default::default()
                }),
                logprobs: None,
                finish_reason,
                stop_reason: None,
                token_ids: None,
            }],
            usage,
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    }
}

/// Points `stream` at the destination `installed`, as a request of the test organization
/// admitted with one route candidate.
fn attach<S>(stream: &mut InterceptStream<S>, installed: &Installed)
where
    S: Stream<Item = Result<SSEEvent, inference_providers::CompletionError>> + Unpin,
{
    stream.organization_id = crate::usage_sink::test_support::ORG;
    stream.usage_ticket = crate::usage_sink::test_support::test_ticket(installed);
}

#[tokio::test]
async fn streamed_usage_without_provider_id_is_recorded_once() {
    for usage in [None, Some(TokenUsage::new(42, 11))] {
        let installed = install_sink(3);
        let mut event = usage_test_chunk(Some("hello world"), None, usage.clone(), None);
        if let Some(StreamChunk::Chat(chunk)) = event.chunk.as_mut() {
            chunk.id.clear();
        }
        let mut stream = terminal_test_stream(vec![Ok(event)]);
        attach(&mut stream, &installed);
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        let requests = installed.published().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(
            total_input(&requests[0]),
            if usage.is_some() { 42 } else { 7 }
        );
        assert_eq!(
            qty(&requests[0], Meter::OutputTokens),
            if usage.is_some() { 11 } else { 2 }
        );
        assert_eq!(
            requests[0].payload.stop_reason,
            Some(cloud_platform_events::StopReason::ClientDisconnect)
        );
    }
}

#[tokio::test]
async fn a_dropped_stream_counts_as_in_flight_before_its_write_runs() {
    let installed = install_sink(3);
    installed
        .sink
        .delay_ms
        .store(60_000, std::sync::atomic::Ordering::SeqCst);
    let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
        Some("hello"),
        None,
        Some(TokenUsage::new(42, 11)),
        None,
    ))]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    // Counted synchronously by the drop itself, so a shutdown drain cannot miss it
    // while the blocking task has not started.
    assert!(crate::detached::live() >= 1);
}

#[tokio::test]
async fn a_stream_record_is_published_as_its_requests_final() {
    let installed = crate::usage_sink::test_support::install_sink(3);
    let ticket = crate::usage_sink::test_support::test_ticket(&installed);
    let request_id = ticket.request_id();
    let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(
        Some("hello"),
        None,
        Some(TokenUsage::new(42, 11)),
        None,
    ))]);
    stream.organization_id = crate::usage_sink::test_support::ORG;
    stream.usage_ticket = ticket;
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    let sent = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let sent = installed
                .sink
                .sent_to(crate::usage_sink::Destination::Usage);
            if !sent.is_empty() {
                return sent;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the record is published");
    assert_eq!(sent.len(), 1);
    let record = crate::usage_sink::test_support::usage_of(&sent[0]);
    // Keyed by the request, not by the provider's id.
    assert_eq!(record.payload.request_id.0, request_id);
    assert!(record.payload.admission.is_final);
    assert_eq!(record.payload.meters[0].qty, 42);
    assert_eq!(record.payload.meters[1].qty, 11);
}

/// A client that drops a stream before the provider sent anything is billed what its
/// provider charges for the input: the stream's own input estimate.
#[tokio::test]
async fn a_stream_dropped_before_any_chunk_is_billed_the_stream_estimate() {
    use cloud_platform_events::registry::{BillingBasis, UsageStatus};

    let installed = crate::usage_sink::test_support::install_sink(3);
    let ticket = crate::usage_sink::test_support::test_ticket(&installed);
    let mut stream = terminal_test_stream(vec![]);
    stream.organization_id = crate::usage_sink::test_support::ORG;
    stream.usage_ticket = ticket;
    stream.estimated_input_tokens = crate::usage_sink::test_support::ESTIMATE as u32;
    drop(stream);
    let _published = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let sent = installed
                .sink
                .sent_to(crate::usage_sink::Destination::Usage);
            if !sent.is_empty() {
                return sent;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the final is published");
    crate::detached::join().await;
    let sent = installed
        .sink
        .sent_to(crate::usage_sink::Destination::Usage);
    assert_eq!(sent.len(), 1, "exactly one final");
    let record = crate::usage_sink::test_support::usage_of(&sent[0]);
    assert_eq!(record.payload.status, UsageStatus::ClientCancelled);
    assert_eq!(record.payload.billing_basis, BillingBasis::InputOnly);
    assert_eq!(
        record.payload.meters[0].qty,
        crate::usage_sink::test_support::ESTIMATE
    );
    assert_eq!(record.payload.meters.len(), 1, "no output is billed");
    assert!(record.payload.admission.is_final);
}

/// Switching the output estimate off does not make a dropped stream free: the provider
/// had answered, so the stream's own input estimate is billed, with no output.
#[tokio::test]
async fn a_dropped_stream_with_output_estimates_off_is_billed_the_input_estimate() {
    let installed = crate::usage_sink::test_support::install_sink(3);
    let ticket = crate::usage_sink::test_support::test_ticket(&installed);
    let mut stream =
        terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
    stream.organization_id = crate::usage_sink::test_support::ORG;
    stream.usage_ticket = ticket;
    stream.estimated_input_tokens = crate::usage_sink::test_support::ESTIMATE as u32;
    stream.usage_estimate_incomplete_streams = false;
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    let _published = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let sent = installed
                .sink
                .sent_to(crate::usage_sink::Destination::Usage);
            if !sent.is_empty() {
                return sent;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the final is published");
    crate::detached::join().await;
    let sent = installed
        .sink
        .sent_to(crate::usage_sink::Destination::Usage);
    assert_eq!(sent.len(), 1, "exactly one final");
    let record = crate::usage_sink::test_support::usage_of(&sent[0]);
    assert_eq!(
        record.payload.meters[0].qty,
        crate::usage_sink::test_support::ESTIMATE
    );
    assert_eq!(record.payload.meters[1].qty, 0, "no output estimate");
    assert!(record.payload.admission.is_final);
}

/// The one final a dropped stream publishes, built from `events` and `stream_estimate`.
async fn final_of_dropped_stream(
    events: Vec<Result<SSEEvent, inference_providers::CompletionError>>,
    stream_estimate: u32,
    output_estimates: bool,
    model_name: &str,
) -> cloud_platform_events::v3::UsageRecord {
    let installed = crate::usage_sink::test_support::install_sink(3);
    let ticket = crate::usage_sink::test_support::test_ticket(&installed);
    let chunks = events.len();
    let mut stream = terminal_test_stream(events);
    stream.organization_id = crate::usage_sink::test_support::ORG;
    stream.usage_ticket = ticket;
    stream.estimated_input_tokens = stream_estimate;
    stream.usage_estimate_incomplete_streams = output_estimates;
    stream.model_name = model_name.to_string();
    // The client reads the chunks there are, then leaves before the stream ends.
    for _ in 0..chunks {
        assert!(stream.next().await.unwrap().is_ok());
    }
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        while installed
            .sink
            .sent_to(crate::usage_sink::Destination::Usage)
            .is_empty()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the final is published");
    crate::detached::join().await;
    let sent = installed
        .sink
        .sent_to(crate::usage_sink::Destination::Usage);
    assert_eq!(sent.len(), 1, "exactly one final");
    crate::usage_sink::test_support::usage_of(&sent[0])
}

/// A stream that withholds its estimate (client-encrypted body: byte counts over
/// ciphertext are not a prompt size) and is cut after chunks that carry an id but no usage
/// is not billed an estimate: neither its own nor the admission's.
#[tokio::test]
async fn an_encrypted_stream_cut_after_id_only_chunks_is_not_billed_an_estimate() {
    use cloud_platform_events::registry::UsageStatus;
    let record = final_of_dropped_stream(
        vec![Ok(usage_test_chunk(None, None, None, None))],
        0,
        false,
        "test-model",
    )
    .await;
    assert_eq!(record.payload.status, UsageStatus::NotBilled);
    assert!(record.payload.admission.is_final);
}

/// The input estimate of a cut stream is the same number whether it is cut before or after
/// its first data chunk, and is recorded under the catalog name: a 40,000-byte user
/// message is 10,004 tokens both ways (no safety factor).
#[tokio::test]
async fn a_cut_stream_bills_the_same_input_before_and_after_its_first_chunk() {
    let params: inference_providers::ChatCompletionParams =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "a".repeat(40_000)}]
        }))
        .unwrap();
    let tokens = estimate_input_tokens(&params);
    assert_eq!(tokens, 10_004);
    let before = final_of_dropped_stream(vec![], tokens, false, "catalog-model").await;
    let after = final_of_dropped_stream(
        vec![Ok(usage_test_chunk(Some("hi"), None, None, None))],
        tokens,
        false,
        "catalog-model",
    )
    .await;
    for record in [&before, &after] {
        assert_eq!(record.payload.meters[0].qty, 10_004);
        assert_eq!(record.payload.model_id, "catalog-model");
    }
}

#[tokio::test]
async fn partial_nonzero_usage_is_supplemented_after_more_output() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            Some("abcd"),
            None,
            Some(TokenUsage::new_with_cache(42, 1, 30)),
            None,
        )),
        Ok(usage_test_chunk(Some("efghijklmnop"), None, None, None)),
    ]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.unwrap().is_ok());
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    let requests = installed.published().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 42);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 4);
    assert_eq!(qty(&requests[0], Meter::CachedInputTokens), 30);
    assert!(requests[0].payload.itl_ms.is_none());
}

#[tokio::test]
async fn final_usage_survives_disconnect_before_done_without_estimation() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(Some("abcdefghijklmnop"), None, None, None)),
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(42, 1)),
            Some(FinishReason::Stop),
        )),
        Ok(terminal_control_event(b"data: [DONE]\n\n")),
    ]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.unwrap().is_ok());
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    let requests = installed.published().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 1);
}

#[tokio::test]
async fn incomplete_stream_records_estimated_usage() {
    let installed = install_sink(3);
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(Some("hello"), None, None, None)),
        Ok(usage_test_chunk(Some("world"), Some("abc"), None, None)),
    ]);
    attach(&mut stream, &installed);
    stream.metrics_service = metrics_service.clone();
    assert!(stream.next().await.is_some());
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 3);
    assert_eq!(qty(&requests[0], Meter::CachedInputTokens), 0);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::ClientDisconnect)
    );
    let metrics = metrics_service.get_metrics();
    let estimate_metrics: Vec<_> = metrics
        .iter()
        .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
        .collect();
    assert_eq!(estimate_metrics.len(), 1);
    let estimate_tags = &estimate_metrics[0].tags;
    assert!(estimate_tags.iter().any(|tag| tag == "model:test-model"));
    assert!(estimate_tags
        .iter()
        .any(|tag| tag.starts_with("environment:")));
    assert!(estimate_tags
        .iter()
        .any(|tag| tag.starts_with("input_bucket:")));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_TOKENS_PER_SECOND));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT));
    for (name, count) in [
        (METRIC_TOKENS_INPUT, 7),
        (METRIC_TOKENS_OUTPUT, 3),
        (METRIC_TOKENS_CACHED, 0),
    ] {
        assert!(metrics.iter().any(|metric| {
            metric.name == name && matches!(metric.value, MetricValue::Count(v) if v == count)
        }));
    }
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_CACHE_HIT_RATE));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_DECODING_TIME));
    assert!(requests[0].payload.itl_ms.is_none());
}

#[tokio::test]
async fn stream_with_provider_usage_records_exact_usage() {
    let installed = install_sink(3);
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(Some("hello"), None, None, None)),
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(37, 11)),
            Some(FinishReason::Stop),
        )),
    ]);
    attach(&mut stream, &installed);
    stream.metrics_service = metrics_service.clone();
    let _ = stream.by_ref().collect::<Vec<_>>().await;
    assert_eq!(stream.observed_chunk_count, 2);
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 37);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 11);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::Stop)
    );
    assert!(metrics_service.get_metrics().iter().any(|metric| {
        metric.name == METRIC_TOKENS_INPUT && matches!(metric.value, MetricValue::Count(37))
    }));
    assert!(metrics_service.get_metrics().iter().any(|metric| {
        metric.name == METRIC_TOKENS_OUTPUT && matches!(metric.value, MetricValue::Count(11))
    }));
    assert!(!metrics_service
        .get_metrics()
        .iter()
        .any(|metric| metric.name == "cloud_api.usage.estimated_stream"));
    assert!(metrics_service
        .get_metrics()
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
}

#[tokio::test]
async fn stream_usage_after_terminal_choice_records_exact_usage() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            Some("done"),
            None,
            None,
            Some(FinishReason::Stop),
        )),
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(37, 11)),
            None,
        )),
    ]);
    attach(&mut stream, &installed);
    let _ = stream.collect::<Vec<_>>().await;
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 37);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 11);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::Stop)
    );
}

#[tokio::test]
async fn incomplete_stream_multibyte_output_uses_utf8_bytes() {
    let installed = install_sink(3);
    let content = "你好世界";
    let mut stream =
        terminal_test_stream(vec![Ok(usage_test_chunk(Some(content), None, None, None))]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(
        qty(&requests[0], Meter::OutputTokens),
        estimate_tokens_from_bytes(content.len()) as u64
    );
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::ClientDisconnect)
    );
}

/// The provider had answered: the input estimate is billed whatever cut the stream.
#[tokio::test]
async fn stream_provider_error_bills_the_input_estimate() {
    for (name, content) in [
        ("after content", Some("partial output")),
        ("after a role-only chunk", None),
    ] {
        let installed = install_sink(3);
        let mut stream = terminal_test_stream(vec![
            Ok(usage_test_chunk(content, None, None, None)),
            Err(inference_providers::CompletionError::CompletionError(
                "provider failed".to_string(),
            )),
        ]);
        attach(&mut stream, &installed);
        assert!(stream.next().await.is_some(), "{name}");
        assert!(stream.next().await.unwrap().is_err(), "{name}");
        drop(stream);
        crate::detached::join().await;

        let requests = installed.usage_records();
        assert_eq!(requests.len(), 1, "{name}");
        assert_eq!(total_input(&requests[0]), 7, "{name}");
        assert_eq!(
            requests[0].payload.stop_reason,
            Some(cloud_platform_events::StopReason::ProviderError),
            "{name}"
        );
    }
}

#[tokio::test]
async fn incomplete_stream_estimate_kill_switch_keeps_the_input_estimate() {
    let installed = install_sink(3);
    let mut stream =
        terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
    attach(&mut stream, &installed);
    stream.usage_estimate_incomplete_streams = false;
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;
    // Only the output estimate is switched off: the input the provider took is billed.
    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 0);
}

#[tokio::test]
async fn incomplete_stream_role_only_chunk_records_zero_output() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![Ok(usage_test_chunk(None, None, None, None))]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 0);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::ClientDisconnect)
    );
}

#[tokio::test]
async fn incomplete_stream_estimate_emits_token_volume_metrics() {
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream =
        terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
    stream.metrics_service = metrics_service.clone();
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let metrics = metrics_service.get_metrics();
    assert!(metrics.iter().any(|metric| {
        metric.name == METRIC_TOKENS_INPUT && matches!(metric.value, MetricValue::Count(7))
    }));
    assert!(metrics.iter().any(|metric| {
        metric.name == METRIC_TOKENS_OUTPUT && matches!(metric.value, MetricValue::Count(1))
    }));
    assert!(metrics
        .iter()
        .any(|metric| metric.name == METRIC_TOKENS_CACHED));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_CACHE_HIT_RATE));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_TOTAL));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_TOKENS_PER_SECOND));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_DECODING_TIME));
    assert!(!metrics
        .iter()
        .any(|metric| metric.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT));
}

#[tokio::test]
async fn completed_stream_with_partial_start_usage_records_incomplete() {
    let installed = install_sink(3);
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(42, 0)),
            None,
        )),
        Ok(usage_test_chunk(Some("hello world"), None, None, None)),
    ]);
    attach(&mut stream, &installed);
    stream.metrics_service = metrics_service.clone();
    let _ = stream.collect::<Vec<_>>().await;
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 42);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 2);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::Incomplete)
    );
    assert_eq!(
        metrics_service
            .get_metrics()
            .iter()
            .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
            .count(),
        1
    );
}

#[tokio::test]
async fn incomplete_stream_completed_without_usage_records_incomplete() {
    let installed = install_sink(3);
    let mut stream =
        terminal_test_stream(vec![Ok(usage_test_chunk(Some("hello"), None, None, None))]);
    attach(&mut stream, &installed);
    let _ = stream.collect::<Vec<_>>().await;
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 1);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::Incomplete)
    );
}

#[tokio::test]
async fn stream_tool_call_only_chunk_counts_output() {
    let installed = install_sink(3);
    let mut event = usage_test_chunk(None, None, None, None);
    if let Some(StreamChunk::Chat(chunk)) = &mut event.chunk {
        chunk.choices[0].delta.as_mut().unwrap().tool_calls =
            Some(vec![inference_providers::models::ToolCallDelta {
                id: None,
                type_: None,
                index: Some(0),
                function: Some(inference_providers::models::FunctionCallDelta {
                    name: Some("lookup".to_string()),
                    arguments: Some("{\"city\":\"Paris\"}".to_string()),
                }),
                thought_signature: None,
            }]);
    }
    let mut stream = terminal_test_stream(vec![Ok(event)]);
    attach(&mut stream, &installed);
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 7);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 5);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::ClientDisconnect)
    );
}

#[test]
fn estimate_text_input_tokens_ignores_tools() {
    let base: inference_providers::ChatCompletionParams =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
    let mut with_tools = base.clone();
    with_tools.tools = Some(vec![inference_providers::models::ToolDefinition {
        type_: "function".to_string(),
        function: inference_providers::models::FunctionDefinition {
            strict: None,
            name: "lookup".to_string(),
            description: Some("Find a place".to_string()),
            parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        },
    }]);
    assert_eq!(estimate_text_input_tokens(&base), 1);
    assert_eq!(
        estimate_text_input_tokens(&with_tools),
        estimate_text_input_tokens(&base)
    );
    assert!(estimate_input_tokens(&with_tools) > estimate_input_tokens(&base));
}

#[test]
fn client_encryption_markers_exclude_the_routing_pin() {
    for key in [
        crate::common::encryption_headers::SIGNING_ALGO,
        crate::common::encryption_headers::CLIENT_PUB_KEY,
        crate::common::encryption_headers::ENCRYPTION_VERSION,
        crate::common::encryption_headers::ENCRYPT_ALL_FIELDS,
    ] {
        let mut extra = std::collections::HashMap::new();
        extra.insert(key.to_string(), serde_json::json!("value"));
        assert!(
            CompletionServiceImpl::extra_has_client_encryption(&extra),
            "{key} alone must count as client encryption"
        );
    }

    let mut pin_only = std::collections::HashMap::new();
    pin_only.insert(
        crate::common::encryption_headers::MODEL_PUB_KEY.to_string(),
        serde_json::json!("value"),
    );
    assert!(!CompletionServiceImpl::extra_has_client_encryption(
        &pin_only
    ));
    assert!(!CompletionServiceImpl::extra_has_client_encryption(
        &std::collections::HashMap::new()
    ));
}

#[test]
fn usage_estimate_is_skipped_for_encrypted_requests_unless_served_outside_the_near_fleet() {
    use crate::usage::{ProviderAttribution, ServedProviderType};

    let served = |served_provider_type| ProviderAttribution {
        served_provider_type,
        ..Default::default()
    };
    assert!(!CompletionServiceImpl::usage_estimate_allowed(
        true,
        &served(Some(ServedProviderType::Vllm))
    ));
    assert!(
        !CompletionServiceImpl::usage_estimate_allowed(true, &served(None)),
        "encrypted request with unknown provider must not be estimated"
    );
    for served_type in [
        Some(ServedProviderType::Vllm),
        Some(ServedProviderType::External),
        Some(ServedProviderType::Chutes),
        Some(ServedProviderType::Tinfoil),
        None,
    ] {
        assert!(
            CompletionServiceImpl::usage_estimate_allowed(false, &served(served_type)),
            "plaintext requests are always estimated"
        );
    }
    for served_type in [
        Some(ServedProviderType::External),
        Some(ServedProviderType::Chutes),
        Some(ServedProviderType::Tinfoil),
    ] {
        assert!(
            CompletionServiceImpl::usage_estimate_allowed(true, &served(served_type)),
            "encryption headers must not switch estimates off on other providers"
        );
    }
}

#[test]
fn estimate_input_tokens_ignores_prior_reasoning() {
    let base: inference_providers::ChatCompletionParams =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"}
            ]
        }))
        .unwrap();
    let mut with_reasoning = base.clone();
    with_reasoning.messages[1].reasoning_content = Some("x".repeat(4_000));

    assert_eq!(
        estimate_input_tokens(&with_reasoning),
        estimate_input_tokens(&base)
    );
}

#[tokio::test]
async fn stream_without_chat_chunks_records_no_usage() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![]);
    attach(&mut stream, &installed);
    let _ = stream.collect::<Vec<_>>().await;
    crate::detached::join().await;
    // Nothing was billed: the request closes without a charge.
    assert!(installed
        .usage_records()
        .iter()
        .all(|record| record.payload.status
            == cloud_platform_events::registry::UsageStatus::NotBilled));
}

#[test]
fn estimate_tokens_from_bytes_boundaries() {
    assert_eq!(estimate_tokens_from_bytes(0), 1);
    assert_eq!(estimate_tokens_from_bytes(4), 1);
    assert_eq!(estimate_tokens_from_bytes(9), 2);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        estimate_tokens_from_bytes((u32::MAX as usize + 1) * 4),
        u32::MAX
    );
}

#[tokio::test]
async fn stream_with_partial_start_usage_estimates_output() {
    let installed = install_sink(3);
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new_with_cache(42, 0, 30)),
            None,
        )),
        Ok(usage_test_chunk(Some("hello world"), None, None, None)),
    ]);
    attach(&mut stream, &installed);
    stream.metrics_service = metrics_service.clone();
    assert!(stream.next().await.is_some());
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 42);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 2);
    assert_eq!(qty(&requests[0], Meter::CachedInputTokens), 30);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::ClientDisconnect)
    );
    assert!(requests[0].payload.itl_ms.is_none());
    assert_eq!(
        metrics_service
            .get_metrics()
            .iter()
            .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
            .count(),
        1
    );
}

#[tokio::test]
async fn stream_with_partial_start_usage_and_final_usage_records_exact_usage() {
    let installed = install_sink(3);
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(42, 0)),
            None,
        )),
        Ok(usage_test_chunk(Some("hello world"), None, None, None)),
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(42, 11)),
            Some(FinishReason::Stop),
        )),
    ]);
    attach(&mut stream, &installed);
    stream.metrics_service = metrics_service.clone();
    let _ = stream.by_ref().collect::<Vec<_>>().await;
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 42);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 11);
    assert_eq!(
        requests[0].payload.stop_reason,
        Some(cloud_platform_events::StopReason::Stop)
    );
    assert!(!metrics_service
        .get_metrics()
        .iter()
        .any(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE));
}

#[tokio::test]
async fn stream_with_partial_start_usage_kill_switch_keeps_provider_usage() {
    let installed = install_sink(3);
    let mut stream = terminal_test_stream(vec![
        Ok(usage_test_chunk(
            None,
            None,
            Some(TokenUsage::new(42, 0)),
            None,
        )),
        Ok(usage_test_chunk(Some("hello world"), None, None, None)),
    ]);
    attach(&mut stream, &installed);
    stream.usage_estimate_incomplete_streams = false;
    assert!(stream.next().await.is_some());
    assert!(stream.next().await.is_some());
    drop(stream);
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(total_input(&requests[0]), 42);
    assert_eq!(qty(&requests[0], Meter::OutputTokens), 0);
}

#[tokio::test]
async fn interrupted_stream_bills_observed_usage_against_its_reservation() {
    use crate::usage::StopReason;

    for reason in [
        StopReason::Incomplete,
        StopReason::ProviderError,
        StopReason::ClientDisconnect,
    ] {
        let installed = install_sink(3);
        let chunk = serde_json::from_value(serde_json::json!({
            "id":"chat_partial", "object":"chat.completion.chunk", "created":0,
            "model":"test-model", "choices":[],
            "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,
                "prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":3}}
        }))
        .unwrap();
        let mut events = vec![Ok(SSEEvent {
            raw_bytes: Bytes::new(),
            chunk: Some(StreamChunk::Chat(chunk)),
            raw_passthrough: false,
        })];
        if reason == StopReason::ProviderError {
            events.push(Err(inference_providers::CompletionError::CompletionError(
                "upstream interrupted".into(),
            )));
        }
        let mut stream = terminal_test_stream(events);
        attach(&mut stream, &installed);
        assert!(stream.next().await.unwrap().is_ok());
        if reason != StopReason::ClientDisconnect {
            while stream.next().await.is_some() {}
        }
        drop(stream);

        tokio::time::timeout(Duration::from_secs(2), async {
            while installed.usage_records().is_empty() {
                // sleep: poll interval of a timeout-bounded wait.
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("observed usage must be billed even without a terminal event");
        let records = installed.usage_records();
        assert_eq!(records.len(), 1);
        let recorded = &records[0];
        assert_eq!(total_input(recorded), 10);
        assert_eq!(qty(recorded, Meter::OutputTokens), 5);
        assert_eq!(qty(recorded, Meter::CachedInputTokens), 2);
        let expected = match reason {
            StopReason::Incomplete => cloud_platform_events::StopReason::Incomplete,
            StopReason::ProviderError => cloud_platform_events::StopReason::ProviderError,
            _ => cloud_platform_events::StopReason::ClientDisconnect,
        };
        assert_eq!(recorded.payload.stop_reason, Some(expected));
    }
}

#[tokio::test]
async fn complete_done_marker_stops_polling_the_upstream() {
    let trailing_error = inference_providers::CompletionError::CompletionError(
        "must not be observed after [DONE]".to_string(),
    );
    let mut stream = terminal_test_stream(vec![
        Ok(terminal_control_event(b"data: [DONE]\n")),
        Ok(terminal_control_event(b"\n")),
        Err(trailing_error),
    ]);

    let events = stream.by_ref().collect::<Vec<_>>().await;
    let forwarded = events
        .into_iter()
        .map(|event| event.expect("terminal events should be forwarded"))
        .map(|event| event.raw_bytes.to_vec())
        .collect::<Vec<_>>();

    assert_eq!(forwarded, vec![b"data: [DONE]\n".to_vec(), b"\n".to_vec()]);
    assert!(stream.stream_completed);
    assert!(stream.last_error.is_none());
    assert!(matches!(&stream.state, StreamState::Done));
}

#[tokio::test]
async fn incomplete_done_marker_releases_without_publishing_a_signature() {
    let expected_error = "upstream disconnected before the terminal separator";
    let mut stream = terminal_test_stream(vec![
        Ok(terminal_control_event(b"data: [DONE]\n")),
        Err(inference_providers::CompletionError::CompletionError(
            expected_error.to_string(),
        )),
    ]);

    let events = stream.by_ref().collect::<Vec<_>>().await;
    assert_eq!(events.len(), 2);
    assert_eq!(
        events[0]
            .as_ref()
            .expect("marker should be forwarded")
            .raw_bytes,
        Bytes::from_static(b"data: [DONE]\n")
    );
    assert!(matches!(
        &events[1],
        Err(inference_providers::CompletionError::CompletionError(message))
            if message == expected_error
    ));
    assert!(stream.stream_completed);
    assert!(stream.last_error.is_some());
    assert!(matches!(&stream.state, StreamState::Done));
}

#[tokio::test]
async fn oversized_done_marker_is_rejected_before_signature_finalization() {
    let padding = " ".repeat(MAX_PROVIDER_DONE_EVENT_BYTES);
    let mut stream = terminal_test_stream(vec![Ok(SSEEvent {
        raw_bytes: Bytes::from(format!("data: [DONE]{padding}\n")),
        chunk: None,
        raw_passthrough: true,
    })]);

    let events = stream.by_ref().collect::<Vec<_>>().await;

    assert!(matches!(
        &events[..],
        [Err(inference_providers::CompletionError::CompletionError(message))]
            if message == "Malformed SSE stream: [DONE] marker is too large"
    ));
    assert!(!stream.saw_upstream_done_marker);
    assert!(stream.last_error.is_some());
    assert!(matches!(&stream.state, StreamState::Done));
}

#[tokio::test]
async fn oversized_done_marker_with_separate_separator_is_rejected() {
    let marker_prefix = b"data: [DONE]\n";
    let padding = " ".repeat(MAX_PROVIDER_DONE_EVENT_BYTES - marker_prefix.len());
    let marker = Bytes::from(format!("data: [DONE]{padding}\n"));
    assert_eq!(marker.len(), MAX_PROVIDER_DONE_EVENT_BYTES);

    let mut stream = terminal_test_stream(vec![
        Ok(SSEEvent {
            raw_bytes: marker,
            chunk: None,
            raw_passthrough: true,
        }),
        Ok(terminal_control_event(b"\n")),
    ]);

    let events = stream.by_ref().collect::<Vec<_>>().await;

    assert!(matches!(
        &events[..],
        [Ok(_), Err(inference_providers::CompletionError::CompletionError(message))]
            if message == "Malformed SSE stream: [DONE] marker is too large"
    ));
    assert!(stream.saw_upstream_done_marker);
    assert!(stream.last_error.is_some());
    assert!(matches!(&stream.state, StreamState::Done));
}

#[tokio::test]
async fn test_intercept_stream_metrics() {
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let attestation_service = Arc::new(MockAttestationService);

    let organization_id = Uuid::new_v4();
    let workspace_id = Uuid::new_v4();
    let api_key_id = Uuid::new_v4();
    let model_id = Uuid::new_v4();

    // Create a stream with a content chunk and a usage chunk
    let content_chunk = SSEEvent {
        raw_bytes: Bytes::from("data: ..."),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![],
            usage: None,
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    };

    let usage_chunk = SSEEvent {
        raw_bytes: Bytes::from("data: ..."),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                delta: None,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
                stop_reason: None,
                token_ids: None,
            }],
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                prompt_tokens_details: Some(serde_json::json!({
                    "cached_tokens": 3,
                    "cache_write_tokens": 4,
                })),
                ..Default::default()
            }),
            service_tier: Some("priority".to_string()),
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    };

    let stream = stream::iter(vec![Ok(content_chunk), Ok(usage_chunk)]);

    let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

    let now = Instant::now();
    let mut intercept_stream = InterceptStream {
        inner: stream,
        attestation_service,
        metrics_service: metrics_service.clone(),
        request_id: Uuid::new_v4(),
        organization_id,
        workspace_id,
        api_key_id,
        model_id,
        inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
        service_start_time: now,
        provider_start_time: now,
        first_token_received: false,
        first_token_time: None,
        ttft_ms: None,
        token_count: 0,
        observed_chunk_count: 0,
        last_token_time: None,
        total_itl_ms: 0.0,
        metric_tags,
        last_usage_stats: None,
        estimated_input_tokens: 1,
        streamed_output_bytes: 0,
        output_bytes_at_last_usage: 0,
        usage_estimate_incomplete_streams: true,
        last_chat_id: None,
        stream_completed: false,
        saw_upstream_done_marker: false,
        is_e2ee_v4: false,
        v4_saw_end: false,
        v4_saw_abort: false,
        usage_ticket: crate::usage_sink::test_support::unattached_ticket(),
        model_name: "test-model".to_string(),
        last_finish_reason: None,
        last_error: None,
        state: StreamState::Streaming,
        attestation_supported: true,
        store_provider_chat_signature: true,
        provider_attribution: crate::usage::ProviderAttribution::default(),
        cache_write_cost_per_token: None,
        requested_service_tier: None,
        provider_service_tier: None,
        latency_reporter: None,
        tracing_context: None,
        caller_credential: None,
    };

    // Consume both provider chunks, then verify the usage dimensions captured
    // by the streaming interceptor before it finalizes and records billing.
    assert!(intercept_stream.next().await.is_some());
    assert!(intercept_stream.next().await.is_some());
    assert_eq!(
        intercept_stream.provider_service_tier.as_deref(),
        Some("priority")
    );
    let captured_usage = intercept_stream
        .last_usage_stats
        .as_ref()
        .expect("stream usage should be captured");
    assert_eq!(captured_usage.cached_tokens(), 3);
    assert_eq!(captured_usage.cache_write_tokens(), 4);
    assert!(intercept_stream.next().await.is_none());
    drop(intercept_stream);

    crate::detached::join().await;

    // Verify metrics
    let metrics = metrics_service.get_metrics();

    // Should have:
    // 1. latency.time_to_first_token (Backend TTFT from first chunk)
    // 2. latency.time_to_first_token_total (E2E TTFT from first chunk)
    // 3. latency.total (from Drop handler)
    // 4. tokens_per_second (from Drop handler)
    assert!(
        metrics.len() >= 4,
        "Expected at least 4 metrics, got {}",
        metrics.len()
    );

    let ttft = metrics
        .iter()
        .find(|m| m.name == METRIC_LATENCY_TTFT)
        .expect("TTFT metric missing");
    assert!(matches!(ttft.value, MetricValue::Latency(_)));
    assert!(ttft
        .tags
        .contains(&format!("{}:{}", TAG_MODEL, "test-model")));

    let bucketed_ttft = metrics
        .iter()
        .find(|m| m.name == METRIC_LATENCY_STREAMING_TTFT_BY_INPUT)
        .expect("bucketed streaming TTFT metric missing");
    assert!(matches!(bucketed_ttft.value, MetricValue::Latency(_)));
    assert!(bucketed_ttft
        .tags
        .contains(&format!("{}:{}", TAG_INPUT_BUCKET, "0-1k")));

    let bucketed_e2e_ttft = metrics
        .iter()
        .find(|m| m.name == METRIC_LATENCY_STREAMING_TTFT_TOTAL_BY_INPUT)
        .expect("bucketed streaming E2E TTFT metric missing");
    assert!(matches!(bucketed_e2e_ttft.value, MetricValue::Latency(_)));
    assert!(bucketed_e2e_ttft
        .tags
        .contains(&format!("{}:{}", TAG_INPUT_BUCKET, "0-1k")));

    let total_latency = metrics
        .iter()
        .find(|m| m.name == METRIC_LATENCY_TOTAL)
        .expect("Total latency metric missing");
    assert!(matches!(total_latency.value, MetricValue::Latency(_)));

    let tps = metrics
        .iter()
        .find(|m| m.name == METRIC_TOKENS_PER_SECOND)
        .expect("TPS metric missing");
    if let MetricValue::Histogram(val) = tps.value {
        assert!(val > 0.0);
    } else {
        panic!("TPS should be a histogram");
    }
}

#[test]
fn cache_hit_rate_percent_computes_and_guards_zero_prompt() {
    // No prompt tokens -> excluded from the distribution (no div-by-zero).
    assert_eq!(cache_hit_rate_percent(0, 0), None);
    assert_eq!(cache_hit_rate_percent(5, 0), None);
    // cached/prompt as a percentage.
    assert_eq!(cache_hit_rate_percent(0, 100), Some(0.0));
    assert_eq!(cache_hit_rate_percent(50, 100), Some(50.0));
    assert_eq!(cache_hit_rate_percent(100, 100), Some(100.0));
    // Defensive: a negative cached count clamps to 0 (cached_tokens() never
    // returns negative, but the helper must not emit a negative rate).
    assert_eq!(cache_hit_rate_percent(-5, 100), Some(0.0));
    // Defensive: cached > prompt clamps to prompt -> capped at 100%.
    assert_eq!(cache_hit_rate_percent(150, 100), Some(100.0));
}

#[tokio::test]
async fn test_intercept_stream_emits_cache_hit_metrics() {
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let installed = install_sink(3);
    let now = Instant::now();
    // prompt=10, of which 7 were prefix-cache hits -> 70% hit rate.
    let usage_chunk = SSEEvent {
        raw_bytes: Bytes::from("data: ..."),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                delta: None,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
                stop_reason: None,
                token_ids: None,
            }],
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                prompt_tokens_details: Some(serde_json::json!({
                    "cached_tokens": 7,
                    "cache_creation_tokens": 2,
                })),
                ..Default::default()
            }),
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    };
    let stream = stream::iter(vec![Ok(usage_chunk)]);
    let intercept_stream = InterceptStream {
        inner: stream,
        attestation_service: Arc::new(MockAttestationService),
        metrics_service: metrics_service.clone(),
        request_id: Uuid::new_v4(),
        organization_id: crate::usage_sink::test_support::ORG,
        workspace_id: Uuid::new_v4(),
        api_key_id: Uuid::new_v4(),
        model_id: Uuid::new_v4(),
        inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
        service_start_time: now,
        provider_start_time: now,
        first_token_received: false,
        first_token_time: None,
        ttft_ms: None,
        token_count: 0,
        observed_chunk_count: 0,
        last_token_time: None,
        total_itl_ms: 0.0,
        metric_tags: CompletionServiceImpl::create_metric_tags("test-model"),
        last_usage_stats: None,
        estimated_input_tokens: 1,
        streamed_output_bytes: 0,
        output_bytes_at_last_usage: 0,
        usage_estimate_incomplete_streams: true,
        last_chat_id: None,
        stream_completed: false,
        saw_upstream_done_marker: false,
        is_e2ee_v4: false,
        v4_saw_end: false,
        v4_saw_abort: false,
        usage_ticket: crate::usage_sink::test_support::test_ticket(&installed),
        model_name: "test-model".to_string(),
        last_finish_reason: None,
        last_error: None,
        state: StreamState::Streaming,
        attestation_supported: true,
        store_provider_chat_signature: true,
        provider_attribution: crate::usage::ProviderAttribution::default(),
        cache_write_cost_per_token: Some(125),
        requested_service_tier: None,
        provider_service_tier: None,
        latency_reporter: None,
        tracing_context: None,
        caller_credential: None,
    };
    let _ = intercept_stream.collect::<Vec<_>>().await;
    crate::detached::join().await;
    let metrics = metrics_service.get_metrics();

    let cached = metrics
        .iter()
        .find(|m| m.name == METRIC_TOKENS_CACHED)
        .expect("tokens.cached metric missing");
    assert!(matches!(cached.value, MetricValue::Count(7)));

    let rate = metrics
        .iter()
        .find(|m| m.name == METRIC_CACHE_HIT_RATE)
        .expect("cache.hit_rate metric missing");
    match rate.value {
        MetricValue::Histogram(v) => assert!((v - 70.0).abs() < 1e-9, "hit rate = {v}"),
        _ => panic!("cache.hit_rate should be a histogram"),
    }
    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);
    assert_eq!(qty(&requests[0], Meter::CacheWriteTokens), 2);
}

#[tokio::test]
async fn test_intercept_stream_captures_ttft_and_itl() {
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let attestation_service = Arc::new(MockAttestationService);
    let installed = install_sink(3);

    let workspace_id = Uuid::new_v4();
    let api_key_id = Uuid::new_v4();
    let model_id = Uuid::new_v4();

    // Create multiple content chunks to test ITL calculation
    let chunk1 = SSEEvent {
        raw_bytes: Bytes::from("data: chunk1"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![],
            usage: None,
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    };

    let chunk2 = SSEEvent {
        raw_bytes: Bytes::from("data: chunk2"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![],
            usage: None,
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: None,
            extra: Default::default(),
        })),
    };

    let usage_chunk = SSEEvent {
        raw_bytes: Bytes::from("data: usage"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                delta: None,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
                stop_reason: None,
                token_ids: None,
            }],
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                prompt_tokens_details: None,
                ..Default::default()
            }),
            service_tier: None,
            prompt_token_ids: None,
            modality: None,
            v4_frame_kind: None,
            system_fingerprint: None,
            extra: Default::default(),
        })),
    };

    // Simulate a stream with delays between chunks
    let stream = stream::iter(vec![Ok(chunk1), Ok(chunk2), Ok(usage_chunk)]);

    let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

    // Use a start time from "before" to simulate real TTFT
    let service_start_time = Instant::now() - Duration::from_millis(50);
    let provider_start_time = Instant::now() - Duration::from_millis(25);

    let intercept_stream = InterceptStream {
        inner: stream,
        attestation_service,
        metrics_service: metrics_service.clone(),
        request_id: Uuid::new_v4(),
        organization_id: crate::usage_sink::test_support::ORG,
        workspace_id,
        api_key_id,
        model_id,
        inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
        service_start_time,
        provider_start_time,
        first_token_received: false,
        first_token_time: None,
        ttft_ms: None,
        token_count: 0,
        observed_chunk_count: 0,
        last_token_time: None,
        total_itl_ms: 0.0,
        metric_tags,
        last_usage_stats: None,
        estimated_input_tokens: 1,
        streamed_output_bytes: 0,
        output_bytes_at_last_usage: 0,
        usage_estimate_incomplete_streams: true,
        last_chat_id: None,
        stream_completed: false,
        saw_upstream_done_marker: false,
        is_e2ee_v4: false,
        v4_saw_end: false,
        v4_saw_abort: false,
        usage_ticket: crate::usage_sink::test_support::test_ticket(&installed),
        model_name: "test-model".to_string(),
        last_finish_reason: None,
        last_error: None,
        state: StreamState::Streaming,
        attestation_supported: true,
        store_provider_chat_signature: true,
        provider_attribution: crate::usage::ProviderAttribution::default(),
        cache_write_cost_per_token: None,
        requested_service_tier: None,
        provider_service_tier: None,
        latency_reporter: None,
        tracing_context: None,
        caller_credential: None,
    };

    // Consume the stream
    let _ = intercept_stream.collect::<Vec<_>>().await;

    crate::detached::join().await;

    // Verify usage was recorded with latency metrics
    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1, "Expected exactly one usage request");

    let req = &requests[0];
    assert_eq!(total_input(req), 10);
    assert_eq!(qty(req, Meter::OutputTokens), 20);

    // TTFT should be captured (>= 50ms since we set start_time 50ms in the past)
    assert!(
        req.payload.ttft_ms.is_some(),
        "TTFT should be captured for streaming"
    );
    assert!(
        req.payload.ttft_ms.unwrap() >= 50,
        "TTFT should be at least 50ms, got {:?}",
        req.payload.ttft_ms
    );

    // ITL should be captured (we had 2 chunks after first token)
    assert!(
        req.payload.itl_ms.is_some(),
        "avg_itl_ms should be captured for streaming with multiple chunks"
    );
}

#[tokio::test]
async fn test_create_metric_tags_includes_model_and_environment() {
    let tags = CompletionServiceImpl::create_metric_tags("gpt-4");

    assert_eq!(tags.len(), 2);
    assert!(tags.iter().any(|t| t.starts_with("model:")));
    assert!(tags.iter().any(|t| t.starts_with("environment:")));
    assert!(tags.iter().any(|t| t == "model:gpt-4"));
}

#[tokio::test]
async fn test_intercept_stream_single_chunk_no_itl() {
    let metrics_service = Arc::new(CapturingMetricsService::new());
    let attestation_service = Arc::new(MockAttestationService);
    let installed = install_sink(3);

    let workspace_id = Uuid::new_v4();
    let api_key_id = Uuid::new_v4();
    let model_id = Uuid::new_v4();

    // Single chunk with usage (no inter-token latency to measure)
    let usage_chunk = SSEEvent {
        raw_bytes: Bytes::from("data: usage"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: "chat-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "test-model".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                delta: None,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
                stop_reason: None,
                token_ids: None,
            }],
            usage: Some(TokenUsage {
                prompt_tokens: 5,
                completion_tokens: 1,
                total_tokens: 6,
                prompt_tokens_details: None,
                ..Default::default()
            }),
            service_tier: None,
            prompt_token_ids: None,
            modality: None,
            v4_frame_kind: None,
            system_fingerprint: None,
            extra: Default::default(),
        })),
    };

    let stream = stream::iter(vec![Ok(usage_chunk)]);
    let metric_tags = CompletionServiceImpl::create_metric_tags("test-model");

    let now = Instant::now();
    let intercept_stream = InterceptStream {
        inner: stream,
        attestation_service,
        metrics_service: metrics_service.clone(),
        request_id: Uuid::new_v4(),
        organization_id: crate::usage_sink::test_support::ORG,
        workspace_id,
        api_key_id,
        model_id,
        inference_type: crate::usage::ports::InferenceType::ChatCompletionStream,
        service_start_time: now,
        provider_start_time: now,
        first_token_received: false,
        first_token_time: None,
        ttft_ms: None,
        token_count: 0,
        observed_chunk_count: 0,
        last_token_time: None,
        total_itl_ms: 0.0,
        metric_tags,
        last_usage_stats: None,
        estimated_input_tokens: 1,
        streamed_output_bytes: 0,
        output_bytes_at_last_usage: 0,
        usage_estimate_incomplete_streams: true,
        last_chat_id: None,
        stream_completed: false,
        saw_upstream_done_marker: false,
        is_e2ee_v4: false,
        v4_saw_end: false,
        v4_saw_abort: false,
        usage_ticket: crate::usage_sink::test_support::test_ticket(&installed),
        model_name: "test-model".to_string(),
        last_finish_reason: None,
        last_error: None,
        state: StreamState::Streaming,
        attestation_supported: true,
        store_provider_chat_signature: true,
        provider_attribution: crate::usage::ProviderAttribution::default(),
        cache_write_cost_per_token: None,
        requested_service_tier: None,
        provider_service_tier: None,
        latency_reporter: None,
        tracing_context: None,
        caller_credential: None,
    };

    let _ = intercept_stream.collect::<Vec<_>>().await;
    crate::detached::join().await;

    let requests = installed.usage_records();
    assert_eq!(requests.len(), 1);

    let req = &requests[0];
    // TTFT should still be captured
    assert!(req.payload.ttft_ms.is_some(), "TTFT should be captured");
    // ITL should be None since there's only one chunk (no inter-token gaps)
    assert!(
        req.payload.itl_ms.is_none(),
        "avg_itl_ms should be None for single chunk, got {:?}",
        req.payload.itl_ms
    );
}

#[test]
fn test_map_provider_error_logs_exclude_upstream_content() {
    use crate::test_utils::CapturedLogs;
    use inference_providers::CompletionError as ProviderError;

    let message = "PROVIDER_BODY_SENTINEL";
    let http_error = |status_code, is_external| ProviderError::HttpError {
        status_code,
        message: message.to_owned(),
        is_external,
    };
    for (error, diagnostic) in [
        (http_error(401, false), "Auth error"),
        (http_error(404, true), "External provider not found"),
        (http_error(408, false), "Provider timeout"),
        (http_error(418, true), "External provider error"),
        (
            ProviderError::NoPubKeyProvider(message.to_owned()),
            "E2EE pubkey routing failed",
        ),
        (
            ProviderError::CompletionError(message.to_owned()),
            "Provider error",
        ),
        (
            ProviderError::InvalidResponse(message.to_owned()),
            "Invalid response",
        ),
        (ProviderError::Unknown(message.to_owned()), "Unknown error"),
    ] {
        let logs = CapturedLogs::default();
        tracing::subscriber::with_default(logs.subscriber(), || {
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil())
        });

        let captured = logs.contents();
        assert!(captured.contains(diagnostic), "{captured}");
        assert!(captured.contains("test-model"), "{captured}");
        assert!(!captured.contains(message), "{captured}");
    }
}

// ============================================
// vLLM error mapping tests (is_external: false)
// ============================================

#[test]
fn ephemeral_replica_unavailable_survives_service_error_mapping() {
    for status_code in [429, 503] {
        let error = inference_providers::CompletionError::HttpError {
            status_code,
            message:
                inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE
                    .into(),
            is_external: false,
        };
        let mapped =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        assert!(
            matches!(mapped, ports::CompletionError::ProviderError {status_code: actual, message}
                if actual == status_code && message == "ephemeral_replica_unavailable")
        );
    }
}

#[test]
fn provider_error_mapping_replaces_python_object_reprs() {
    for status_code in [400, 404, 413, 415, 422] {
        let error = inference_providers::CompletionError::HttpError {
            status_code,
            message: "Invalid data <Buffer object at 0x7f1234567890>".into(),
            is_external: false,
        };
        let result =
            CompletionServiceImpl::map_provider_error("test-model", &error, "test", Uuid::nil());
        assert!(result.to_string().ends_with("Invalid data <object>"));
    }
}

/// Provider errors become the client's error kind, status and message. Infrastructure
/// details are replaced by a generic message.
#[test]
fn provider_errors_map_to_client_errors() {
    use inference_providers::CompletionError as ProviderError;
    const UNAVAILABLE: &str = "The model is currently unavailable. Please try again later.";
    let http = |status_code, message: &str, is_external| ProviderError::HttpError {
        status_code,
        message: message.to_string(),
        is_external,
    };
    struct Row<'a> {
        name: &'a str,
        error: inference_providers::CompletionError,
        kind: &'a str,
        status: Option<u16>,
        contains: &'a [&'a str],
        excludes: &'a [&'a str],
        /// The whole message, where the wording itself is the contract.
        exact: Option<&'a str>,
    }
    let row = |name, error, kind, status, contains, excludes| Row {
        name,
        error,
        kind,
        status,
        contains,
        excludes,
        exact: None,
    };
    let rows = [
        row(
            "400 keeps the message",
            http(400, "max_tokens must be positive", false),
            "InvalidParams",
            None,
            &["max_tokens must be positive"],
            &[],
        ),
        row(
            "external 400 keeps the message",
            http(
                400,
                "This model's maximum context length is 131072 tokens",
                true,
            ),
            "InvalidParams",
            None,
            &["context length"],
            &[],
        ),
        row(
            "413 keeps the message",
            http(413, "Request body too large", false),
            "InvalidParams",
            None,
            &["too large"],
            &[],
        ),
        row(
            "422 keeps the message",
            http(
                422,
                "Invalid parameter: temperature must be between 0 and 2",
                true,
            ),
            "InvalidParams",
            None,
            &["temperature"],
            &[],
        ),
        row(
            "404 from our backend is an unknown model",
            http(404, "Model 'deepseek-ai/DeepSeek-V3.1' not found", false),
            "InvalidModel",
            None,
            &["DeepSeek-V3.1"],
            &[],
        ),
        row(
            "external 404 is our fault",
            http(404, "Model not found on external provider", true),
            "ProviderError",
            Some(502),
            &[UNAVAILABLE],
            &["external provider"],
        ),
        row(
            "429",
            http(429, "Too many requests", false),
            "RateLimitExceeded",
            None,
            &[],
            &[],
        ),
        row(
            "external 429",
            http(429, "Rate limit exceeded", true),
            "RateLimitExceeded",
            None,
            &[],
            &[],
        ),
        row(
            "401 hides the auth details",
            http(401, "Invalid API key for vLLM server at 10.0.0.1", false),
            "ProviderError",
            Some(500),
            &[],
            &["API key", "10.0.0.1"],
        ),
        Row {
            exact: Some(UNAVAILABLE),
            ..row(
                "407 hides the auth details",
                http(407, "Proxy authentication required for 10.0.0.1", false),
                "ProviderError",
                Some(500),
                &[],
                &["10.0.0.1"],
            )
        },
        row(
            "408",
            http(408, "Request timeout", true),
            "ProviderError",
            Some(504),
            &["timed out"],
            &[],
        ),
        row(
            "503",
            http(503, "Service temporarily overloaded", false),
            "ServiceOverloaded",
            None,
            &["overloaded"],
            &[],
        ),
        row(
            "500 is masked",
            http(500, "Internal server error from provider", false),
            "ProviderError",
            Some(502),
            &["unavailable"],
            &["Internal server error from provider"],
        ),
        row(
            "external 500",
            http(500, "External provider internal error", true),
            "ProviderError",
            Some(502),
            &[],
            &[],
        ),
        row(
            "model not found without a status",
            ProviderError::CompletionError(
                "Model 'test-model' not found in any configured provider".to_string(),
            ),
            "InvalidModel",
            None,
            &["not found"],
            &[],
        ),
        row(
            "connection error is masked",
            ProviderError::CompletionError(
                "error sending request for url: connection refused".to_string(),
            ),
            "ProviderError",
            Some(502),
            &["unavailable"],
            &["connection refused"],
        ),
        // The pool classifies the raw body, so a URL-bearing body is still a 400 and
        // none of it is echoed.
        row(
            "client media error",
            ProviderError::ClientMediaError(
                "HTTP error 500: 404, message='Not Found', url='https://x/y.jpg': \
                     cannot identify image file <Buffer>"
                    .to_string(),
            ),
            "InvalidParams",
            None,
            &[],
            &["Buffer", "http", "y.jpg"],
        ),
        row(
            "no provider for the public key",
            ProviderError::NoPubKeyProvider(
                "No provider found for model test-model with public key '59e5d3f7...'".to_string(),
            ),
            "ProviderError",
            Some(421),
            &["encryption key"],
            &[],
        ),
        row(
            "per-call timeout",
            ProviderError::Timeout {
                operation: "chat_completion".to_string(),
                timeout_seconds: 600,
            },
            "ProviderError",
            Some(504),
            &["timed out"],
            &[],
        ),
    ];

    let mut failures = Vec::new();
    for row in rows {
        let mapped = CompletionServiceImpl::map_provider_error(
            "test-model",
            &row.error,
            "test",
            Uuid::nil(),
        );
        let (kind, status, message) = match mapped {
            ports::CompletionError::InvalidParams(m) => ("InvalidParams", None, m),
            ports::CompletionError::InvalidModel(m) => ("InvalidModel", None, m),
            ports::CompletionError::RateLimitExceeded(m) => ("RateLimitExceeded", None, m),
            ports::CompletionError::ServiceOverloaded(m) => ("ServiceOverloaded", None, m),
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => ("ProviderError", Some(status_code), message),
            other => ("other", None, format!("{other:?}")),
        };
        if (kind, status) != (row.kind, row.status)
            || !row.contains.iter().all(|part| message.contains(part))
            || row.excludes.iter().any(|part| message.contains(part))
            || row.exact.is_some_and(|exact| message != exact)
        {
            failures.push(format!("{}: {kind} {status:?} {message:?}", row.name));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ============================================
// External provider error mapping tests (is_external: true)
// ============================================

#[test]
fn local_admission_status_and_message_survive_chat_mapping() {
    for status_code in [400, 402, 403, 429, 503] {
        let error = inference_providers::CompletionError::Admission {
            status_code,
            message: "local admission".into(),
        };
        let mapped =
            CompletionServiceImpl::map_provider_error("model", &error, "chat", Uuid::nil());
        assert!(
            matches!(mapped, ports::CompletionError::Admission {status_code: actual, message} if actual == status_code && message == "local admission")
        );
    }
}

fn chat_params_for_compat_tests(model: &str) -> inference_providers::ChatCompletionParams {
    inference_providers::ChatCompletionParams {
        routing: Default::default(),
        request_priority: 0,
        model: model.to_string(),
        messages: vec![inference_providers::ChatMessage {
            reasoning_content: None,
            role: inference_providers::MessageRole::User,
            content: Some(serde_json::json!("hi")),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        n: None,
        stream: Some(false),
        stop: None,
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
        upstream_cache_salt: None,
        raw_body: None,
        extra: std::collections::HashMap::new(),
    }
}

fn profiled_gpt56_model() -> crate::models::ModelWithPricing {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../config/openai_text_pricing.v1.json"
    ))
    .unwrap();
    let profile = manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["modelId"] == "openai/gpt-5.6-sol")
        .unwrap()["textPricing"]
        .clone();
    crate::models::ModelWithPricing {
        upcoming_pricing: None,
        id: Uuid::new_v4(),
        model_name: "openai/gpt-5.6-sol".to_string(),
        model_display_name: "GPT-5.6 Sol".to_string(),
        model_description: String::new(),
        model_icon: None,
        input_cost_per_token: 5_000,
        output_cost_per_token: 30_000,
        cost_per_image: 0,
        cache_read_cost_per_token: Some(500),
        text_pricing: Some(crate::usage::TextPricingProfile::from_json(profile).unwrap()),
        context_length: 1_050_000,
        verifiable: false,
        aliases: vec!["openai/gpt-5.6".to_string()],
        owned_by: "openai".to_string(),
        provider_type: "external".to_string(),
        provider_config: None,
        attestation_supported: false,
        input_modalities: Some(vec!["text".to_string(), "image".to_string()]),
        output_modalities: Some(vec!["text".to_string()]),
        inference_url: None,
        hugging_face_id: None,
        quantization: None,
        max_output_length: Some(128_000),
        supported_sampling_parameters: vec![],
        supported_features: vec![],
        datacenters: None,
        is_ready: None,
        deprecation_date: None,
        successor_model_name: None,
        openrouter_slug: None,
        is_listed: true,
        created_at: jiff::Timestamp::now(),
    }
}

#[test]
fn only_complete_unambiguous_tool_results_follow_call_order() {
    use serde_json::json;
    let assistant = |ids: &[&str]| {
        json!({"role":"assistant","tool_calls":ids.iter().map(|id|
            json!({"id":id,"type":"function","function":{"name":"read","arguments":"{}"}})
        ).collect::<Vec<_>>()})
    };
    let result = |id| json!({"role":"tool","tool_call_id":id,"content":id});
    let user = json!({"role":"user","content":"continue"});
    let history = json!([
        assistant(&["a", "b"]),
        result("b"),
        result("a"),
        assistant(&["a", "b"]),
        result("b"),
        result("b"),
        assistant(&["a", "b"]),
        result("b"),
        result("unknown"),
        assistant(&["a", "a"]),
        result("a"),
        result("b"),
        assistant(&["", "b"]),
        result("b"),
        result(""),
        assistant(&["a", "b"]),
        result("b"),
        user,
        result("a"),
        assistant(&["b", "a"]),
        result("a"),
        result("b")
    ]);
    let mut messages: Vec<ChatMessage> = serde_json::from_value(history.clone()).unwrap();
    let completion_messages: Vec<ports::CompletionMessage> = messages
        .iter()
        .map(|msg| ports::CompletionMessage {
            role: match msg.role {
                inference_providers::MessageRole::System => "system",
                inference_providers::MessageRole::User => "user",
                inference_providers::MessageRole::Assistant => "assistant",
                inference_providers::MessageRole::Tool => "tool",
            }
            .to_string(),
            content: msg.content.clone().unwrap_or(serde_json::Value::Null),
            tool_call_id: msg.tool_call_id.clone(),
            tool_calls: msg.tool_calls.as_ref().map(|calls| {
                calls
                    .iter()
                    .map(|tc| ports::CompletionToolCall {
                        id: tc.id.clone().unwrap_or_default(),
                        name: tc.function.name.clone().unwrap_or_default(),
                        arguments: tc.function.arguments.clone().unwrap_or_default(),
                        thought_signature: tc.thought_signature.clone(),
                    })
                    .collect()
            }),
            reasoning_content: msg.reasoning_content.clone(),
        })
        .collect();
    assert!(CompletionServiceImpl::will_reorder_tool_results(
        &completion_messages
    ));
    assert!(tool_results::match_call_order(&mut messages));
    let mut expected = history.as_array().unwrap().clone();
    expected.swap(1, 2);
    let last = expected.len() - 1;
    expected.swap(last - 1, last);
    assert_eq!(serde_json::to_value(&messages).unwrap(), json!(expected));
    assert!(!tool_results::match_call_order(&mut messages));
    let ordered_completion_messages: Vec<ports::CompletionMessage> = messages
        .iter()
        .map(|msg| ports::CompletionMessage {
            role: match msg.role {
                inference_providers::MessageRole::System => "system",
                inference_providers::MessageRole::User => "user",
                inference_providers::MessageRole::Assistant => "assistant",
                inference_providers::MessageRole::Tool => "tool",
            }
            .to_string(),
            content: msg.content.clone().unwrap_or(serde_json::Value::Null),
            tool_call_id: msg.tool_call_id.clone(),
            tool_calls: msg.tool_calls.as_ref().map(|calls| {
                calls
                    .iter()
                    .map(|tc| ports::CompletionToolCall {
                        id: tc.id.clone().unwrap_or_default(),
                        name: tc.function.name.clone().unwrap_or_default(),
                        arguments: tc.function.arguments.clone().unwrap_or_default(),
                        thought_signature: tc.thought_signature.clone(),
                    })
                    .collect()
            }),
            reasoning_content: msg.reasoning_content.clone(),
        })
        .collect();
    assert!(!CompletionServiceImpl::will_reorder_tool_results(
        &ordered_completion_messages
    ));
}

#[test]
fn profiled_model_normalizes_omitted_and_auto_tier_to_explicit_default() {
    let model = profiled_gpt56_model();
    for input in [None, Some(inference_providers::ChatServiceTier::Auto)] {
        let mut params = chat_params_for_compat_tests("openai/gpt-5.6");
        params.service_tier = input;
        let tier =
            CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params).unwrap();
        assert_eq!(tier, Some(TextServiceTier::Default));
        assert_eq!(
            params.service_tier,
            Some(inference_providers::ChatServiceTier::Default)
        );
    }
}

#[test]
fn profiled_model_rejects_unadvertised_tier() {
    let mut model = profiled_gpt56_model();
    model.text_pricing.as_mut().unwrap().tiers.flex = None;
    let mut params = chat_params_for_compat_tests("openai/gpt-5.6");
    params.service_tier = Some(inference_providers::ChatServiceTier::Flex);
    assert!(matches!(
        CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params),
        Err(ports::CompletionError::InvalidParams(_))
    ));
}

#[test]
fn unprofiled_model_strips_internal_default_tier() {
    let mut model = profiled_gpt56_model();
    model.text_pricing = None;
    let mut params = chat_params_for_compat_tests("legacy/self-hosted-model");
    params.service_tier = Some(inference_providers::ChatServiceTier::Default);

    let tier = CompletionServiceImpl::normalize_profiled_service_tier(&model, &mut params).unwrap();
    assert_eq!(tier, None);
    assert_eq!(params.service_tier, None);
}

fn thinking_kwargs(params: &inference_providers::ChatCompletionParams) -> &serde_json::Value {
    params
        .extra
        .get("chat_template_kwargs")
        .expect("chat_template_kwargs should be present")
}

/// DeepSeek V4 Flash cannot think while forced into JSON or a tool call.
#[test]
fn deepseek_thinking_is_disabled_only_for_forced_output_on_that_model() {
    type Params = inference_providers::ChatCompletionParams;
    type SetUp = fn(&mut Params);
    fn json_object(params: &mut Params) {
        params.extra.insert(
            "response_format".to_string(),
            serde_json::json!({"type": "json_object"}),
        );
    }
    fn forced_tool(params: &mut Params) {
        params.tool_choice = Some(inference_providers::ToolChoice::Function {
            type_: "function".to_string(),
            function: inference_providers::FunctionChoice {
                name: "calculate".to_string(),
            },
        });
    }
    fn high_effort(params: &mut Params) {
        params
            .extra
            .insert("reasoning_effort".to_string(), serde_json::json!("high"));
    }
    const QWEN: &str = "Qwen/Qwen3.6-35B-A3B-FP8";
    const FLASH: &str = DEEPSEEK_V4_FLASH_MODEL;
    // (name, model, request setup, thinking left on)
    let rows: [(&str, &str, SetUp, bool); 4] = [
        ("json_object", FLASH, json_object, false),
        ("forced tool choice", FLASH, forced_tool, false),
        ("plain reasoning", FLASH, high_effort, true),
        ("another model", QWEN, json_object, true),
    ];
    for (name, model, set_up, thinking) in rows {
        let mut params = chat_params_for_compat_tests(model);
        set_up(&mut params);
        params.extra.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking": true, "enable_thinking": true}),
        );

        CompletionServiceImpl::apply_deepseek_v4_flash_thinking_compat(model, &mut params);

        let kwargs = thinking_kwargs(&params);
        assert_eq!(kwargs["thinking"], serde_json::json!(thinking), "{name}");
        assert_eq!(
            kwargs["enable_thinking"],
            serde_json::json!(thinking),
            "{name}"
        );
    }
}

// ── extract_tools_from_extra ───────────────────────────────────

#[test]
fn extract_tools_consumes_function_shaped_tools() {
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tools".to_string(),
        serde_json::json!([{
            "type": "function",
            "function": {
                "name": "calc",
                "description": "add",
                "parameters": {"type": "object", "properties": {}}
            }
        }]),
    );
    extra.insert("tool_choice".to_string(), serde_json::json!("auto"));

    let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(tools.is_some(), "function tool should parse");
    assert_eq!(tools.unwrap().len(), 1);
    assert!(tool_choice.is_some(), "tool_choice 'auto' should parse");
    // Successfully-parsed keys are consumed from extra so they aren't
    // also serialized via the flatten — would otherwise produce
    // duplicate keys in the upstream JSON.
    assert!(!extra.contains_key("tools"));
    assert!(!extra.contains_key("tool_choice"));
}

#[test]
fn extract_tools_passes_through_unknown_tool_types() {
    // NEAR's `web_context_search` is a namespaced tool type handled
    // natively by the inference-proxy inside the CVM. It has no
    // `function` field, so it doesn't fit our typed `ToolDefinition`.
    // The helper must NOT silently drop it — leaving it in `extra`
    // lets it flow through to the upstream request body verbatim
    // via the flattened serialization.
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tools".to_string(),
        serde_json::json!([{"type": "web_context_search"}]),
    );

    let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(
        tools.is_none(),
        "non-function-shaped tools shouldn't bind the typed field"
    );
    assert!(tool_choice.is_none());
    // The raw value MUST still be in extra so it survives serialization
    // through to the upstream request body.
    let preserved = extra.get("tools").expect("tools must remain in extra");
    assert_eq!(
        preserved,
        &serde_json::json!([{"type": "web_context_search"}])
    );
}

#[test]
fn extract_tools_passes_through_mixed_unknown_in_array() {
    // If one of the tools in the array can't be parsed as a function
    // tool, we conservatively leave the whole array in `extra` rather
    // than silently dropping some entries — cloud-api isn't the right
    // layer to decide which tools the upstream can handle.
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tools".to_string(),
        serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "add",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {"type": "web_context_search"}
        ]),
    );

    let (tools, _) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(tools.is_none());
    assert!(extra.contains_key("tools"));
}

#[test]
fn extract_tools_strips_function_tools_when_choice_none() {
    // nearai/cloud-api #619: tool_choice="none" must remove the tools so a
    // backend that ignores tool_choice (vLLM) cannot emit a tool call.
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tools".to_string(),
        serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather.",
                "parameters": {"type": "object", "properties": {}}
            }
        }]),
    );
    extra.insert("tool_choice".to_string(), serde_json::json!("none"));

    let (tools, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(
        tools.is_none(),
        "tools must be stripped when choice is none"
    );
    assert!(
        matches!(tool_choice, Some(inference_providers::ToolChoice::String(ref s)) if s == "none"),
        "tool_choice=none should still be returned"
    );
    assert!(!extra.contains_key("tools"));
}

#[test]
fn extract_tools_strips_unparsed_extra_tools_when_choice_none() {
    // Even tools that didn't parse into the typed field (and would normally
    // flow through via `extra`) must be removed when choice is "none".
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tools".to_string(),
        serde_json::json!([{"type": "web_context_search"}]),
    );
    extra.insert("tool_choice".to_string(), serde_json::json!("none"));

    let (tools, _) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(tools.is_none());
    assert!(
        !extra.contains_key("tools"),
        "tool_choice=none must also strip unparsed `tools` from extra"
    );
}

#[test]
fn extract_tools_passes_through_unknown_tool_choice() {
    // Symmetric to tools: a non-standard tool_choice string survives
    // for upstream interpretation.
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "tool_choice".to_string(),
        serde_json::json!({"weird": "shape"}),
    );

    let (_, tool_choice) = CompletionServiceImpl::extract_tools_from_extra(&mut extra);

    assert!(tool_choice.is_none());
    assert!(extra.contains_key("tool_choice"));
}

#[test]
fn extract_stream_options_consumes_typed_options() {
    let mut extra = std::collections::HashMap::new();
    extra.insert(
        "stream_options".to_string(),
        serde_json::json!({
            "include_usage": true,
            "continuous_usage_stats": false,
            "future_vendor_option": "preserved"
        }),
    );

    let stream_options = CompletionServiceImpl::extract_stream_options_from_extra(&mut extra)
        .expect("stream_options should parse");

    assert_eq!(stream_options.include_usage, Some(true));
    assert_eq!(stream_options.continuous_usage_stats, Some(false));
    assert_eq!(
        stream_options.extra.get("future_vendor_option"),
        Some(&serde_json::json!("preserved"))
    );
    assert!(
        !extra.contains_key("stream_options"),
        "typed stream_options should not also serialize through extra"
    );
}

#[test]
fn extract_stream_options_drops_values_that_do_not_parse() {
    for value in [
        serde_json::Value::Null,
        serde_json::json!("not-an-object"),
        serde_json::json!([]),
        serde_json::json!(true),
        serde_json::json!(0),
    ] {
        let mut extra = std::collections::HashMap::new();
        extra.insert("stream_options".to_string(), value);

        let stream_options = CompletionServiceImpl::extract_stream_options_from_extra(&mut extra);

        assert!(stream_options.is_none());
        assert!(!extra.contains_key("stream_options"));
    }
}

// ── reject_n_gt_1_if_unsupported ──────────────────────────────────────

#[test]
fn reject_n_gt_1_external_provider_n_is_2() {
    // External providers (attestation_supported = false) must reject n > 1.
    let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
        false,
        Some(2),
        "anthropic/claude-haiku-4-5",
    );
    assert!(result.is_err(), "n=2 on external provider must be rejected");
    match result.unwrap_err() {
        ports::CompletionError::InvalidParams(msg) => {
            assert!(
                msg.contains("n>1"),
                "Error message must mention n>1, got: {msg}"
            );
            assert!(
                msg.contains("anthropic/claude-haiku-4-5"),
                "Error message must include model name, got: {msg}"
            );
        }
        other => panic!("Expected InvalidParams, got {:?}", other),
    }
}

#[test]
fn reject_n_gt_1_external_provider_n_is_1_allowed() {
    // n=1 is fine even for external providers.
    let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
        false,
        Some(1),
        "anthropic/claude-haiku-4-5",
    );
    assert!(result.is_ok(), "n=1 on external provider must be allowed");
}

#[test]
fn reject_n_gt_1_external_provider_n_none_allowed() {
    // n not set is fine even for external providers.
    let result = CompletionServiceImpl::reject_n_gt_1_if_unsupported(
        false,
        None,
        "anthropic/claude-haiku-4-5",
    );
    assert!(
        result.is_ok(),
        "n=None on external provider must be allowed"
    );
}

#[test]
fn reject_n_gt_1_self_hosted_n_is_large_allowed() {
    // Self-hosted models (attestation_supported = true) support n > 1.
    let result =
        CompletionServiceImpl::reject_n_gt_1_if_unsupported(true, Some(5), "openai/gpt-oss-120b");
    assert!(
        result.is_ok(),
        "n=5 on self-hosted model must be allowed, self-hosted supports n>1"
    );
}

fn minimal_chat_params() -> inference_providers::ChatCompletionParams {
    serde_json::from_value(serde_json::json!({
        "model": "z-ai/glm-5.3-flash",
        "messages": [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hello"},
        ],
    }))
    .unwrap()
}

const LEGACY_KEYS: [&str; 2] =
    inference_providers::attested::nearai::placement_headers::LEGACY_DENIED_EXTRA_KEYS;

fn insert_legacy_keys(params: &mut inference_providers::ChatCompletionParams) {
    for key in LEGACY_KEYS {
        params.extra.insert(
            key.to_string(),
            serde_json::json!("ffffffffffffffffffffffffffffffff"),
        );
    }
}

fn assert_no_legacy_keys(params: &inference_providers::ChatCompletionParams) {
    for key in LEGACY_KEYS {
        assert!(!params.extra.contains_key(key), "{key} must be stripped");
    }
}

#[test]
fn client_legacy_affinity_extra_is_stripped() {
    let secret = affinity::legacy_session_secret_from(b"test-key-material");
    for secret in [None, Some(secret)] {
        let mut params = minimal_chat_params();
        insert_legacy_keys(&mut params);

        CompletionServiceImpl::apply_chat_affinity(&mut params, Uuid::new_v4(), None, secret);

        assert_no_legacy_keys(&params);
    }
}

#[test]
fn affinity_travels_typed_not_in_extra() {
    let mut params = minimal_chat_params();
    insert_legacy_keys(&mut params);
    params.extra.insert(
        crate::common::encryption_headers::CLIENT_PUB_KEY.to_string(),
        serde_json::json!("test-client-key"),
    );

    CompletionServiceImpl::apply_chat_affinity(
        &mut params,
        Uuid::new_v4(),
        Some("test-session"),
        Some(affinity::legacy_session_secret_from(b"test-key-material")),
    );

    assert!(params.routing.legacy_session_affinity.is_some());
    assert_no_legacy_keys(&params);
    let body = serde_json::to_value(&params).unwrap();
    let body_text = body.to_string();
    assert!(body.get("routing").is_none());
    assert!(!body_text.contains("x_placement_affinity"));
}

#[test]
fn apply_chat_affinity_without_secret_leaves_params_otherwise_unchanged() {
    let mut params = minimal_chat_params();
    params
        .extra
        .insert("some_other_field".to_string(), serde_json::json!("kept"));

    CompletionServiceImpl::apply_chat_affinity(&mut params, Uuid::new_v4(), None, None);

    assert_eq!(
        params.extra.get("some_other_field"),
        Some(&serde_json::json!("kept"))
    );
    assert!(params.routing.legacy_session_affinity.is_none());
}

#[test]
fn encrypted_chat_derives_legacy_session_affinity() {
    use crate::common::encryption_headers::{CLIENT_PUB_KEY, ENCRYPTION_VERSION, MODEL_PUB_KEY};

    let organization_id = Uuid::from_u128(1);
    let legacy_secret = affinity::legacy_session_secret_from(b"test-key-material");
    let mut expected_route_key = None;
    for version in [None, Some("1"), Some("2"), Some("3"), Some("4")] {
        let mut params = minimal_chat_params();
        if let Some(version) = version {
            params
                .extra
                .insert(ENCRYPTION_VERSION.into(), version.into());
        } else {
            params
                .extra
                .insert(CLIENT_PUB_KEY.into(), "test-client-key".into());
        }

        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            organization_id,
            Some("test-session"),
            Some(legacy_secret),
        );

        let route_key = params
            .routing
            .legacy_session_affinity
            .unwrap()
            .legacy_route_key();
        assert_eq!(route_key, *expected_route_key.get_or_insert(route_key));
    }

    let mut plaintext = minimal_chat_params();
    plaintext
        .extra
        .insert(MODEL_PUB_KEY.into(), "test-model-key".into());
    let mut encrypted_without_hint = minimal_chat_params();
    encrypted_without_hint
        .extra
        .insert(ENCRYPTION_VERSION.into(), "4".into());

    for (mut params, hint) in [
        (plaintext, Some("test-session")),
        (encrypted_without_hint, None),
    ] {
        CompletionServiceImpl::apply_chat_affinity(
            &mut params,
            organization_id,
            hint,
            Some(legacy_secret),
        );

        assert!(params.routing.legacy_session_affinity.is_none());
    }
}

struct SpyAttestationService {
    stored_stream_ids: std::sync::Mutex<Vec<String>>,
    released_pin_ids: std::sync::Mutex<Vec<String>>,
}

impl SpyAttestationService {
    fn new() -> Self {
        Self {
            stored_stream_ids: std::sync::Mutex::new(Vec::new()),
            released_pin_ids: std::sync::Mutex::new(Vec::new()),
        }
    }
}

#[async_trait::async_trait]
impl crate::attestation::ports::AttestationServiceTrait for SpyAttestationService {
    async fn get_chat_signature(
        &self,
        _chat_id: &str,
        _signing_algo: Option<String>,
    ) -> Result<crate::attestation::SignatureLookupResult, crate::attestation::AttestationError>
    {
        Err(crate::attestation::AttestationError::InternalError(
            "unused".to_string(),
        ))
    }

    async fn store_chat_signature_from_provider(
        &self,
        _owner: crate::attestation::SignatureOwner,
        chat_id: &str,
    ) -> Result<(), crate::attestation::AttestationError> {
        self.stored_stream_ids
            .lock()
            .unwrap()
            .push(chat_id.to_string());
        Ok(())
    }

    async fn release_chat_signature_pin(&self, chat_id: &str) {
        self.released_pin_ids
            .lock()
            .unwrap()
            .push(chat_id.to_string());
    }

    async fn store_chat_signature(
        &self,
        _owner: crate::attestation::SignatureOwner,
        _chat_id: &str,
        _request_hash: String,
        _response_hash: String,
    ) -> Result<(), crate::attestation::AttestationError> {
        Ok(())
    }

    async fn store_response_signature(
        &self,
        _owner: crate::attestation::SignatureOwner,
        _response_id: &str,
        _request_hash: String,
        _response_hash: String,
    ) -> Result<(), crate::attestation::AttestationError> {
        Ok(())
    }

    async fn get_attestation_report(
        &self,
        _model: Option<String>,
        _signing_algo: Option<String>,
        _nonce: Option<String>,
        _signing_address: Option<String>,
        _include_tls_fingerprint: bool,
        _provider_filter: Option<inference_providers::ProviderFilter>,
        _caller: crate::models::ModelCaller,
    ) -> Result<crate::attestation::models::AttestationReport, crate::attestation::AttestationError>
    {
        Err(crate::attestation::AttestationError::InternalError(
            "unused".to_string(),
        ))
    }

    async fn get_ita_attestation_token(
        &self,
        _query: crate::attestation::ita::ItaTokenQuery,
    ) -> Result<crate::attestation::ita::ItaTokenResponse, crate::attestation::AttestationError>
    {
        Err(crate::attestation::AttestationError::InternalError(
            "unused".to_string(),
        ))
    }
}

fn v4_sse_chunk(
    id: &str,
    kind: inference_providers::V4SseFrameKind,
    usage: Option<TokenUsage>,
) -> SSEEvent {
    let mut extra = std::collections::HashMap::new();
    let field = match kind {
        inference_providers::V4SseFrameKind::Event => "encrypted_event",
        inference_providers::V4SseFrameKind::End => "encrypted_end",
        inference_providers::V4SseFrameKind::Abort => "encrypted_abort",
    };
    extra.insert(field.to_string(), serde_json::json!("aabb"));
    SSEEvent {
        raw_bytes: Bytes::from_static(b"data: {}\n"),
        raw_passthrough: true,
        chunk: Some(StreamChunk::Chat(ChatCompletionChunk {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "test-model".to_string(),
            choices: vec![],
            usage,
            service_tier: None,
            prompt_token_ids: None,
            system_fingerprint: None,
            modality: None,
            v4_frame_kind: Some(kind),
            extra,
        })),
    }
}

/// Only an `encrypted_end` fetches the provider signature; any other ending releases the
/// routing pin. The id is the first non-blank one the stream carried.
#[tokio::test]
async fn v4_stream_ending_decides_signature_pin_and_stop_reason() {
    use cloud_platform_events::StopReason;
    use inference_providers::V4SseFrameKind::{Abort, End, Event};
    type Frame = (
        &'static str,
        inference_providers::V4SseFrameKind,
        Option<(i32, i32)>,
    );
    struct Row<'a> {
        name: &'a str,
        frames: Vec<Frame>,
        stop_reason: StopReason,
        tokens: (u64, u64),
        stored: &'a [&'a str],
        released: &'a [&'a str],
    }
    let rows = [
        Row {
            name: "encrypted_end",
            frames: vec![
                ("  ", Event, None),
                ("chat-v4-ok", Event, None),
                ("later-id", End, Some((5, 3))),
            ],
            stop_reason: StopReason::Stop,
            tokens: (5, 3),
            stored: &["chat-v4-ok"],
            released: &[],
        },
        Row {
            name: "encrypted_abort",
            frames: vec![
                ("chat-v4-abort", Event, None),
                ("chat-v4-abort", Abort, Some((5, 1))),
            ],
            stop_reason: StopReason::ProviderError,
            tokens: (5, 1),
            stored: &[],
            released: &["chat-v4-abort"],
        },
        Row {
            name: "bare [DONE] without encrypted_end",
            frames: vec![("chat-v4-missing-end", Event, Some((11, 4)))],
            stop_reason: StopReason::Incomplete,
            tokens: (11, 4),
            stored: &[],
            released: &["chat-v4-missing-end"],
        },
    ];
    for row in rows {
        let name = row.name;
        let installed = install_sink(3);
        let attestation = Arc::new(SpyAttestationService::new());
        let mut events: Vec<_> = row
            .frames
            .into_iter()
            .map(|(id, kind, usage)| {
                let usage = usage.map(|(input, output)| TokenUsage::new(input, output));
                Ok(v4_sse_chunk(id, kind, usage))
            })
            .collect();
        events.push(Ok(terminal_control_event(b"data: [DONE]\n")));
        events.push(Ok(terminal_control_event(b"\n")));
        let mut stream = terminal_test_stream(events);
        attach(&mut stream, &installed);
        stream.attestation_service = attestation.clone();
        stream.attestation_supported = true;
        stream.is_e2ee_v4 = true;

        let items: Vec<_> = stream.collect().await;
        assert!(items.iter().all(Result::is_ok), "{name}");

        let recorded = installed.published().await;
        assert_eq!(recorded.len(), 1, "{name}");
        assert_eq!(
            (
                total_input(&recorded[0]),
                qty(&recorded[0], Meter::OutputTokens)
            ),
            row.tokens,
            "{name}"
        );
        assert_eq!(
            recorded[0].payload.stop_reason,
            Some(row.stop_reason),
            "{name}"
        );
        assert_eq!(
            *attestation.stored_stream_ids.lock().unwrap(),
            row.stored,
            "{name}: stored signature ids"
        );
        assert_eq!(
            *attestation.released_pin_ids.lock().unwrap(),
            row.released,
            "{name}: released routing pins"
        );
    }
}
