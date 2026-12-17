//! Fixtures shared by tests that install the process-wide destination.

use std::sync::Arc;

use uuid::Uuid;

use super::*;
use crate::metrics::capturing::CapturingMetricsService;

pub struct Installed {
    pub sink: Arc<MemorySink>,
    pub metrics: Arc<CapturingMetricsService>,
    pub router: Arc<UsageSinkRouter>,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Installed {
    /// The usage records published so far.
    pub(crate) fn usage_records(&self) -> Vec<cloud_platform_events::v3::UsageRecord> {
        self.sink
            .sent_to(Destination::Usage)
            .iter()
            .map(|body| usage_of(body))
            .collect()
    }

    /// The usage records published, once at least one has been (bounded wait).
    pub(crate) async fn published(&self) -> Vec<cloud_platform_events::v3::UsageRecord> {
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while self.sink.sent_to(Destination::Usage).is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("a usage record is published");
        crate::detached::join().await;
        self.usage_records()
    }
}

/// The quantity `record` bills for `meter`; zero when it has no such line.
pub(crate) fn qty(
    record: &cloud_platform_events::v3::UsageRecord,
    meter: cloud_platform_events::registry::Meter,
) -> u64 {
    record
        .payload
        .meters
        .iter()
        .find(|line| line.meter == meter)
        .map_or(0, |line| line.qty)
}

/// The input tokens `record` bills in all: plain, cached and cache-written lines together.
pub(crate) fn total_input(record: &cloud_platform_events::v3::UsageRecord) -> u64 {
    use cloud_platform_events::registry::Meter;
    qty(record, Meter::InputTokens)
        + qty(record, Meter::CachedInputTokens)
        + qty(record, Meter::CacheWriteTokens)
}

impl Drop for Installed {
    fn drop(&mut self) {
        uninstall();
    }
}

/// The producer every test record carries.
pub(crate) fn test_producer() -> Producer {
    Producer::new(
        "staging",
        "api-1.internal",
        "api-1",
        "0123456789abcdef0123456789abcdef01234567",
    )
    .expect("a valid test producer")
}

pub(crate) fn test_config(max_attempts: u32) -> UsageSinkConfig {
    UsageSinkConfig {
        max_attempts,
        topics: TopicArns {
            usage: "usage-topic".into(),
            usage_priority: "usage-priority-topic".into(),
            telemetry: "telemetry-topic".into(),
        },
        spill_queue_url: "spill-location".into(),
        credentials_url: "http://127.0.0.1:9912".into(),
        region: "us-east-1".into(),
        test_endpoint_url: None,
        producer: test_producer(),
        drain: std::time::Duration::from_secs(60),
    }
}

/// Holds the install lock with no destination installed, for a test of the process with
/// none.
pub(crate) fn no_destination() -> NoDestination {
    let guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    uninstall();
    NoDestination { _guard: guard }
}

pub struct NoDestination {
    _guard: std::sync::MutexGuard<'static, ()>,
}

/// Installs a [`MemorySink`] as both the topics and the spill queue.
pub(crate) fn install_sink(max_attempts: u32) -> Installed {
    let guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let sink = Arc::new(MemorySink::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    let router = install_from_config(
        test_config(max_attempts),
        sink.clone(),
        sink.clone(),
        metrics.clone(),
    );
    Installed {
        sink,
        metrics,
        router,
        _guard: guard,
    }
}

pub(crate) const ORG: Uuid = Uuid::from_u128(0x1111_2222_3333_4444_8555_6666_7777_8888);
pub(crate) const KEY: Uuid = Uuid::from_u128(0xaaaa_bbbb_cccc_4ddd_8eee_ffff_0000_1111);
pub(crate) const WORKSPACE: Uuid = Uuid::from_u128(0x2222_3333_4444_4555_8666_7777_8888_9999);
/// The input-token estimate [`facts`] admits with.
pub(crate) const ESTIMATE: u64 = 1_234;
pub(crate) const REQUEST: Uuid = Uuid::from_u128(0x0197_a3b2_5c4d_7e8f_9a0b_1c2d_3e4f_5a6b);

/// The provider type of route candidate `k` in [`facts`]: each candidate has its own.
pub(crate) fn candidate_type(k: u32) -> cloud_platform_events::ServedProviderType {
    use cloud_platform_events::ServedProviderType as Ty;
    [Ty::Vllm, Ty::Chutes, Ty::Tinfoil, Ty::External][k as usize % 4]
}

/// The admission of a chat request at attempt `first`, with `candidates` route candidates.
/// Candidate `k` names price list `k`, whose prices differ per candidate (and are not whole
/// nano-USD per unit, so the line rounding shows), and has provider type
/// [`candidate_type`]`(k)`.
pub(crate) fn facts(
    candidates: u32,
    first: u16,
    tier: cloud_platform_events::registry::Tier,
) -> AdmissionFacts {
    use cloud_platform_events::admit::{
        AdmissionGrant, AdmitAllowed, Decision, Dispatch, MeterPrice, RouteCandidate, RouteLimits,
        Status,
    };
    use cloud_platform_events::registry::{Meter, Product, ScopeKind};
    use cloud_platform_events::v3::ScopeRef;
    let route: Vec<RouteCandidate> = (0..candidates)
        .map(|k| RouteCandidate {
            provider_id: format!("prov-{k}"),
            provider_type: candidate_type(k),
            upstream_model: "upstream-model".into(),
            endpoint_ref: format!("fleet-{k}"),
            limits: RouteLimits::default(),
            price_idx: k,
            attested: false,
        })
        .collect();
    let prices = (0..u64::from(candidates))
        .map(|k| {
            vec![
                MeterPrice {
                    meter: Meter::InputTokens,
                    price_per_m_nano: 100_000_001 + k * 1_000,
                },
                MeterPrice {
                    meter: Meter::OutputTokens,
                    price_per_m_nano: 400_000_003 + k * 1_000,
                },
                MeterPrice {
                    meter: Meter::CachedInputTokens,
                    price_per_m_nano: 10_000_007,
                },
            ]
        })
        .collect();
    AdmissionFacts {
        started: std::time::Instant::now(),
        request_id: REQUEST,
        first_attempt: first,
        product: Product::Chat,
        allowed: AdmitAllowed {
            decision: Decision::Allow,
            status: Status::Ok,
            tier,
            org_id: ORG.into(),
            api_key_id: KEY.into(),
            identity: cloud_platform_events::admit::Identity {
                workspace_id: WORKSPACE.into(),
                created_by_user_id: Uuid::nil().into(),
            },
            dispatch: Dispatch::default(),
            admission: AdmissionGrant {
                est_micro: 2_000,
                est_tokens: 900,
                prices,
                dp: "dp1".into(),
                scopes: vec![
                    ScopeRef {
                        kind: ScopeKind::ORG,
                        id: ORG.into(),
                        window_id: 0,
                    },
                    ScopeRef {
                        kind: ScopeKind::KEY,
                        id: KEY.into(),
                        window_id: 20_261_205,
                    },
                ],
                holder: None,
            },
            route,
            catalog_version: 7,
            receipt: None,
            request_id: REQUEST.into(),
            route_unknown_provider: 0,
        },
    }
}

/// A chat usage of `input` and `output` tokens, measured now.
pub(crate) fn chat_usage(input: u64, output: u64) -> AttemptUsage {
    use cloud_platform_events::registry::{Meter, MeterUnit, Outcome, UsageStatus};
    use cloud_platform_events::v3::MeterLine;
    AttemptUsage {
        model_id: "org/canonical-model".into(),
        meters: vec![
            MeterLine {
                meter: Meter::InputTokens,
                qty: input,
                unit: MeterUnit::Token,
            },
            MeterLine {
                meter: Meter::OutputTokens,
                qty: output,
                unit: MeterUnit::Token,
            },
        ],
        provider_service_tier: None,
        requested_service_tier: None,
        stop_reason: Some(cloud_platform_events::StopReason::Stop),
        status: UsageStatus::Ok,
        outcome: Outcome::Completed,
        billing_basis: cloud_platform_events::registry::BillingBasis::Actual,
        ttft_ms: Some(120),
        itl_ms: None,
        occurred_at: record::now(),
        candidate: None,
    }
}

/// Checks `body` against the JSON Schema the events crate generates (the committed
/// `schema/events-v3.schema.json`) and decodes it with the crate's strict decoder.
pub(crate) fn validate(body: &str) -> cloud_platform_events::manifest::Record {
    let value: serde_json::Value = serde_json::from_str(body).expect("a JSON record");
    let schema = cloud_platform_events::manifest::schema();
    let validator = jsonschema::validator_for(&schema).expect("the generated schema compiles");
    let errors: Vec<String> = validator
        .iter_errors(&value)
        .map(|error| error.to_string())
        .collect();
    assert!(errors.is_empty(), "record breaks the schema: {errors:?}");
    cloud_platform_events::manifest::decode(body.as_bytes()).expect("the crate decodes it")
}

/// The usage record `body` holds.
pub(crate) fn usage_of(body: &str) -> cloud_platform_events::v3::UsageRecord {
    match validate(body) {
        cloud_platform_events::manifest::Record::Usage(record) => *record,
        _ => panic!("not a usage record"),
    }
}

/// The telemetry record `body` holds.
pub(crate) fn telemetry_of(body: &str) -> cloud_platform_events::v3::TelemetryRecord {
    match validate(body) {
        cloud_platform_events::manifest::Record::Telemetry(record) => *record,
        _ => panic!("not a telemetry record"),
    }
}

/// The `bi_request` record `body` holds.
pub(crate) fn bi_request_of(body: &str) -> cloud_platform_events::v3::BiRequest {
    match validate(body) {
        cloud_platform_events::manifest::Record::BiRequest(record) => *record,
        _ => panic!("not a bi_request record"),
    }
}

/// The ticket of a fresh admitted chat request of [`ORG`] (request id [`REQUEST`]), recording
/// to `installed`.
pub(crate) fn test_ticket(installed: &Installed) -> UsageTicket {
    let usage = RequestUsage::new(
        installed.router.clone(),
        facts(1, 0, cloud_platform_events::registry::Tier::Headroom),
    );
    // The request reached its provider, as every stream under test did.
    usage.mark_dispatched();
    UsageTicket(usage)
}
