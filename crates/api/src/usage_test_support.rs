//! A recording usage destination for tests that bill through the process-wide router.

use std::sync::Arc;

static SINK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A usage destination installed for one test (tests that bill share the process-wide
/// destination, so they run one at a time).
pub(crate) struct RecordingUsageService {
    pub(crate) sink: Arc<services::usage_sink::MemorySink>,
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl Drop for RecordingUsageService {
    fn drop(&mut self) {
        services::usage_sink::uninstall();
    }
}

impl RecordingUsageService {
    pub(crate) fn new() -> Self {
        let serial = SINK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let sink = Arc::new(services::usage_sink::MemorySink::default());
        services::usage_sink::install_from_config(
            services::usage_sink::UsageSinkConfig {
                max_attempts: 1,
                topics: services::usage_sink::TopicArns {
                    usage: "usage-topic".into(),
                    usage_priority: "usage-priority-topic".into(),
                    telemetry: "telemetry-topic".into(),
                },
                spill_queue_url: "spill-location".into(),
                credentials_url: "http://127.0.0.1:9912".into(),
                region: "us-east-1".into(),
                test_endpoint_url: None,
                producer: services::usage_sink::Producer::new(
                    "dev",
                    "api-test",
                    "api-test",
                    &"0".repeat(40),
                )
                .unwrap(),
                drain: std::time::Duration::from_secs(60),
            },
            sink.clone(),
            sink.clone(),
            Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
        );
        Self {
            sink,
            _serial: serial,
        }
    }

    /// A destination that refuses every record.
    pub(crate) fn failing() -> Self {
        let usage = Self::new();
        usage
            .sink
            .down
            .store(true, std::sync::atomic::Ordering::SeqCst);
        usage
            .sink
            .spill_down
            .store(true, std::sync::atomic::Ordering::SeqCst);
        usage
    }

    /// The usage records published so far.
    pub(crate) fn published(&self) -> Vec<serde_json::Value> {
        self.sink
            .sent_to(services::usage_sink::Destination::Usage)
            .iter()
            .map(|body| serde_json::from_str(body).unwrap())
            .collect()
    }
}

/// Mints the usage ticket of one admitted request, as admission does, with the organization
/// it was admitted for.
pub(crate) async fn admitted_ticket() -> (services::usage_sink::UsageTicket, uuid::Uuid) {
    let request_id = uuid::Uuid::now_v7();
    let organization_id = uuid::Uuid::new_v4();
    let allowed: cp_client::admit::AdmitAllowed = serde_json::from_value(serde_json::json!({
        "decision": "allow", "status": "ok", "tier": "headroom",
        "org_id": organization_id.to_string(),
        "api_key_id": uuid::Uuid::new_v4().to_string(),
        "identity": {"workspace_id": uuid::Uuid::new_v4().to_string(),
            "created_by_user_id": uuid::Uuid::nil().to_string()},
        "admission": {"est_micro": 10, "est_tokens": 10, "dp": "dp1", "scopes": [],
            "prices": [[{"meter": "input_tokens", "price_per_m_nano": 1000},
                        {"meter": "output_tokens", "price_per_m_nano": 2000},
                        {"meter": "cached_input_tokens", "price_per_m_nano": 100},
                        {"meter": "cache_write_tokens", "price_per_m_nano": 1250}]]},
        "route": [{"provider_id": "p", "provider_type": "vllm", "upstream_model": "m",
            "endpoint_ref": "f", "price_idx": 0}],
        "catalog_version": 1, "request_id": request_id.to_string(),
    }))
    .unwrap();
    let admitted = services::usage_sink::request_usage(services::usage_sink::AdmissionFacts {
        started: std::time::Instant::now(),
        request_id,
        first_attempt: 0,
        product: cp_client::admit::Product::Chat,
        allowed,
    });
    let ticket = services::usage_sink::with_request_usage(admitted, async {
        services::usage_sink::ticket()
    })
    .await
    .expect("a usage destination is installed");
    (ticket, organization_id)
}
