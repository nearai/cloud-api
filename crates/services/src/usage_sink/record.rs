//! The version 3 records cloud-api produces: one usage record per billed attempt, the one
//! `final` record of a request, and its telemetry record.
//!
//! Every wire type, the topic, the partition key and the cost come from the events crate;
//! nothing here prices or rounds on its own. A record's facts come from two places only: the
//! platform's admit answer (identities, tier, estimate, scopes, holder, route, prices, catalog
//! version) and what the attempt measured (meters, tiers, stop reason, timings). The bytes of
//! a record are built once and every send carries the same bytes. A record that does not
//! conform to the crate's manifest is never sent.

use std::sync::Arc;

use cloud_platform_events as ev;
use ev::admit::{AdmitAllowed, Decision, Status as AdmitAnswerStatus};
use ev::manifest::{self, RecordKind};
use ev::money;
use ev::registry::{
    AdmissionPath, AdmitStatus, BillingBasis, CacheState, Env, ErrorType, EventType, Meter,
    MeterUnit, Outcome, Product, Service, UsageStatus,
};
use ev::v3::{
    topic_for, usage_partition_key, Admission, BiRequest, FlatProducer, Header, MeterLine,
    ProducerInfo, TelemetryPayload, TelemetryRecord, Ts, UsagePayload, UsageRecord,
    MAX_RECORD_BYTES,
};
use uuid::Uuid;

use super::sink::Destination;
use crate::usage::{InferenceType, RecordUsageServiceRequest, StopReason, TextServiceTier};

/// Leases are off: the only effect of this value here is the header's `partition_key`, which
/// SNS ignores. A set `holder` is still copied verbatim into the admission object.
const LEASES_ENABLED: bool = false;

/// Who produces the records: fixed for the life of the process.
#[derive(Clone)]
pub struct Producer {
    env: Env,
    host_id: String,
    info: ProducerInfo,
    /// The home dp stamped on records that carry no admit answer (usage reports).
    report_dp: Option<String>,
}

impl std::fmt::Debug for Producer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Producer")
            .field("instance_id", &self.info.instance_id)
            .finish_non_exhaustive()
    }
}

impl Producer {
    /// The producer `instance_id` on `host_id`, running `build` (40 lowercase hex) in `env`
    /// (`prod`, `staging` or `dev`). The incarnation is `<instance_id>:<boot uuid>`, new for
    /// every process. Each value is checked against the crate's manifest; errors name the
    /// setting, never its value.
    pub fn new(env: &str, host_id: &str, instance_id: &str, build: &str) -> Result<Self, String> {
        let env: Env = serde_json::from_value(serde_json::Value::String(env.to_string()))
            .map_err(|_| "USAGE_EVENTS_ENV must be prod, staging or dev".to_string())?;
        let producer = Self {
            env,
            host_id: host_id.to_string(),
            info: ProducerInfo {
                service: Service::CloudApi,
                instance_id: instance_id.to_string(),
                incarnation: format!("{instance_id}:{}", Uuid::new_v4()),
                build: build.to_string(),
            },
            report_dp: None,
        };
        // A telemetry record with these values must conform; the error path names the field.
        let probe = producer.header(EventType::Telemetry, Uuid::nil(), String::new(), now());
        let mut value = serde_json::to_value(&probe).map_err(|_| "producer".to_string())?;
        if let Some(header) = value.as_object_mut() {
            header.insert("partition_key".into(), Uuid::nil().to_string().into());
        }
        let record = serde_json::json!({"header": value, "payload": {
            "request_id": Uuid::nil().to_string(), "dp": "dp", "admit_status": "ok",
            "http_status": 200, "error_type": "none", "cache": "none"}});
        manifest::conforms(RecordKind::Telemetry, &record).map_err(|path| {
            let setting = match path.as_str() {
                p if p.starts_with("header.producer_host_id") => "USAGE_EVENTS_HOST_ID",
                p if p.starts_with("header.producer.instance_id")
                    || p.starts_with("header.producer.incarnation") =>
                {
                    "USAGE_EVENTS_INSTANCE_ID"
                }
                p if p.starts_with("header.producer.build") => "USAGE_EVENTS_BUILD",
                _ => "USAGE_EVENTS_*",
            };
            format!("{setting} is not a valid producer value")
        })?;
        Ok(producer)
    }

    /// Sets the dp that records with no admit answer (usage reports) carry:
    /// `^[a-z][a-z0-9-]{0,15}$`. The error names the setting, never its value.
    pub fn with_report_dp(mut self, dp: &str) -> Result<Self, String> {
        let valid = dp.len() <= 16
            && dp.starts_with(|c: char| c.is_ascii_lowercase())
            && dp
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
        if !valid {
            return Err("USAGE_EVENTS_DP is not a valid dp".to_string());
        }
        self.report_dp = Some(dp.to_string());
        Ok(self)
    }

    /// The incarnation this process writes into every record.
    pub fn incarnation(&self) -> &str {
        &self.info.incarnation
    }

    fn header(&self, kind: EventType, org_id: Uuid, partition_key: String, at: Ts) -> Header {
        Header {
            event_type: kind,
            schema_version: kind.schema_version(),
            env: self.env,
            org_id: org_id.into(),
            partition_key,
            producer_host_id: self.host_id.clone(),
            producer: self.info.clone(),
            occurred_at: at,
            emitted_at: at,
            trace_id: None,
            residency: None,
        }
    }
}

/// Milliseconds since `started`, saturating at `u32::MAX`.
fn duration_ms(started: std::time::Instant) -> u32 {
    u32::try_from(started.elapsed().as_millis()).unwrap_or(u32::MAX)
}

/// The producer clock. A record carries it to the microsecond (the crate truncates).
pub fn now() -> Ts {
    Ts(jiff::Timestamp::now())
}

/// What the admission of one request fixed: the platform's admit 200, as decoded, and what the
/// request was admitted for. Nothing in it is request content.
pub struct AdmissionFacts {
    pub request_id: Uuid,
    /// The attempt the admission was made at (`a0`). Route candidate `k` is `a0 + k`.
    pub first_attempt: u16,
    /// The product the request was admitted as.
    pub product: Product,
    pub allowed: AdmitAllowed,
    /// When the request was admitted: its records' `duration_ms` is measured from here.
    pub started: std::time::Instant,
}

impl std::fmt::Debug for AdmissionFacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmissionFacts")
            .field("request_id", &self.request_id)
            .field("org_id", &self.allowed.org_id.0)
            .field("first_attempt", &self.first_attempt)
            .finish_non_exhaustive()
    }
}

/// What one attempt measured. Ids, enums, counts and durations only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptUsage {
    /// The catalog name of the model the attempt served.
    pub model_id: String,
    pub meters: Vec<MeterLine>,
    pub provider_service_tier: Option<ev::ProviderServiceTier>,
    pub requested_service_tier: Option<ev::RequestedServiceTier>,
    pub stop_reason: Option<ev::StopReason>,
    pub status: UsageStatus,
    pub outcome: Outcome,
    pub billing_basis: BillingBasis,
    pub ttft_ms: Option<u32>,
    pub itl_ms: Option<u32>,
    /// Billing time: the producer clock when the attempt ended, set once.
    pub occurred_at: Ts,
    /// The index of the route candidate that served the attempt, when its attempt number does
    /// not say: a request no dispatch loop reports is attempt `a0` whichever candidate served
    /// it ([`served_candidate`]). `None` means candidate `attempt - a0`.
    pub candidate: Option<u16>,
}

/// Why a request no dispatch loop reports was priced at route candidate 0 rather than at the
/// candidate that served it. A metric label; never carries an id or content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateFallback {
    /// The route reported no served provider type, and the candidates are priced differently.
    NoServedType,
    /// The route names no candidate of the served provider type.
    NoMatch,
    /// Several candidates of the served provider type are priced differently.
    Ambiguous,
}

impl CandidateFallback {
    /// A metric label value.
    pub fn label(self) -> &'static str {
        match self {
            Self::NoServedType => "no_served_type",
            Self::NoMatch => "no_match",
            Self::Ambiguous => "ambiguous",
        }
    }
}

/// The route candidate a request no dispatch loop reports is priced at, by the provider type
/// the provider pool says served it (`None` when the route did not report one). Candidates of
/// the served type (every candidate, with no served type) that share one price list are
/// equivalent, and the first is taken. Otherwise which candidate served is unknown: the
/// request is still billed, at candidate 0, and the reason is returned for a counter, so a
/// mismatch between the route and the pool never fails a request or drops its billing.
pub fn served_candidate(
    allowed: &AdmitAllowed,
    served: Option<ev::ServedProviderType>,
) -> (u16, Option<CandidateFallback>) {
    let prices = |candidate: &ev::admit::RouteCandidate| {
        allowed.admission.prices.get(candidate.price_idx as usize)
    };
    let mut matching = allowed
        .route
        .iter()
        .enumerate()
        .filter(|(_, candidate)| served.is_none_or(|ty| candidate.provider_type == ty));
    let Some((k, first)) = matching.next() else {
        return (0, Some(CandidateFallback::NoMatch));
    };
    let list = prices(first);
    if matching.any(|(_, other)| prices(other) != list) {
        let reason = match served {
            Some(_) => CandidateFallback::Ambiguous,
            None => CandidateFallback::NoServedType,
        };
        return (0, Some(reason));
    }
    match u16::try_from(k) {
        Ok(k) => (k, None),
        Err(_) => (0, Some(CandidateFallback::Ambiguous)),
    }
}

/// The events crate's name for a provider type the pool reports.
pub fn served_provider_type(ty: crate::usage::ServedProviderType) -> ev::ServedProviderType {
    use crate::usage::ServedProviderType as Served;
    match ty {
        Served::Vllm => ev::ServedProviderType::Vllm,
        Served::External => ev::ServedProviderType::External,
        Served::Chutes => ev::ServedProviderType::Chutes,
        Served::Tinfoil => ev::ServedProviderType::Tinfoil,
    }
}

/// The route candidate `usage` of `attempt` is priced at: the one it names, otherwise
/// candidate `attempt - a0`.
fn candidate_of<'a>(
    facts: &'a AdmissionFacts,
    attempt: u16,
    usage: Option<&AttemptUsage>,
) -> Option<&'a ev::admit::RouteCandidate> {
    let k = match usage.and_then(|usage| usage.candidate) {
        Some(k) => k,
        None => attempt.checked_sub(facts.first_attempt)?,
    };
    facts.allowed.route.get(usize::from(k))
}

/// Whether the `not_billed` final of a request admitted with `allowed` at attempt 0 can be
/// built: its first route candidate exists and its price index resolves.
pub fn not_billed_final_is_buildable(allowed: &ev::admit::AdmitAllowed) -> bool {
    allowed.route.first().is_some_and(|candidate| {
        allowed
            .admission
            .prices
            .get(candidate.price_idx as usize)
            .is_some()
    })
}

fn count(value: i32) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

/// The meters of what was measured, by kind of work, as the platform's ledger reads them:
/// a text attempt books plain input (input less its cache-read and cache-write subsets),
/// output, and the cache lines when present; an embedding-priced kind (embeddings, rerank,
/// score, privacy classification) books its input count; an image kind its image count; an
/// audio transcription its seconds.
pub(super) fn meters(request: &RecordUsageServiceRequest) -> Vec<MeterLine> {
    let line = |meter, qty, unit| MeterLine { meter, qty, unit };
    match request.inference_type {
        InferenceType::ImageGeneration | InferenceType::ImageEdit => vec![line(
            Meter::Images,
            count(request.image_count.unwrap_or(0)),
            MeterUnit::Image,
        )],
        InferenceType::AudioTranscription => vec![line(
            Meter::AudioSeconds,
            count(request.input_tokens),
            MeterUnit::Second,
        )],
        InferenceType::Embedding
        | InferenceType::Rerank
        | InferenceType::Score
        | InferenceType::PrivacyClassify => vec![line(
            Meter::InputTokens,
            count(request.input_tokens),
            MeterUnit::Token,
        )],
        InferenceType::ChatCompletion
        | InferenceType::ChatCompletionStream
        | InferenceType::Decisions => {
            let input = count(request.input_tokens);
            let cached = count(request.cache_read_tokens).min(input);
            let write = request
                .cache_write
                .map_or(0, |write| count(write.tokens))
                .saturating_add(count(request.profiled_cache_write_tokens))
                .min(input - cached);
            let mut lines = vec![
                line(Meter::InputTokens, input - cached - write, MeterUnit::Token),
                line(
                    Meter::OutputTokens,
                    count(request.output_tokens),
                    MeterUnit::Token,
                ),
            ];
            if cached > 0 {
                lines.push(line(Meter::CachedInputTokens, cached, MeterUnit::Token));
            }
            if write > 0 {
                lines.push(line(Meter::CacheWriteTokens, write, MeterUnit::Token));
            }
            lines
        }
    }
}

fn stop_reason(reason: &StopReason) -> ev::StopReason {
    match reason {
        StopReason::Completed => ev::StopReason::Completed,
        StopReason::Incomplete => ev::StopReason::Incomplete,
        StopReason::Length => ev::StopReason::Length,
        StopReason::ContentFilter => ev::StopReason::ContentFilter,
        StopReason::ClientDisconnect => ev::StopReason::ClientDisconnect,
        StopReason::ProviderError => ev::StopReason::ProviderError,
        StopReason::Timeout => ev::StopReason::Timeout,
        StopReason::ToolCalls => ev::StopReason::ToolCalls,
        StopReason::Stop => ev::StopReason::Stop,
        StopReason::RateLimited => ev::StopReason::RateLimited,
        StopReason::Other(_) => ev::StopReason::Other,
    }
}

/// The tier the provider reported, read the way pricing reads it: `fast` is `priority`, and
/// anything unrecognised is `unknown`.
fn provider_tier(value: &str) -> ev::ProviderServiceTier {
    match value {
        "default" => ev::ProviderServiceTier::Default,
        "flex" => ev::ProviderServiceTier::Flex,
        "fast" | "priority" => ev::ProviderServiceTier::Priority,
        _ => ev::ProviderServiceTier::Unknown,
    }
}

impl AttemptUsage {
    /// The usage of a finished attempt, as a route measured it, ending at `occurred_at`.
    pub fn from_request(
        request: &RecordUsageServiceRequest,
        model_id: &str,
        occurred_at: Ts,
    ) -> Self {
        // A billed attempt that ended early is still billed: by the client, or upstream.
        let (status, outcome) = match request.stop_reason {
            Some(StopReason::ClientDisconnect) => {
                (UsageStatus::ClientCancelled, Outcome::AbortedClient)
            }
            Some(StopReason::ProviderError | StopReason::Timeout) => {
                (UsageStatus::UpstreamErrorBilled, Outcome::AbortedUpstream)
            }
            _ => (UsageStatus::Ok, Outcome::Completed),
        };
        Self {
            model_id: model_id.to_string(),
            meters: meters(request),
            provider_service_tier: request.provider_service_tier.as_deref().map(provider_tier),
            requested_service_tier: request.requested_service_tier.map(|tier| match tier {
                TextServiceTier::Default => ev::RequestedServiceTier::Default,
                TextServiceTier::Flex => ev::RequestedServiceTier::Flex,
                TextServiceTier::Priority => ev::RequestedServiceTier::Priority,
            }),
            stop_reason: request.stop_reason.as_ref().map(stop_reason),
            status,
            outcome,
            billing_basis: BillingBasis::Actual,
            ttft_ms: request.ttft_ms.and_then(|ms| u32::try_from(ms).ok()),
            itl_ms: request
                .avg_itl_ms
                .filter(|ms| ms.is_finite() && *ms >= 0.0 && *ms <= f64::from(u32::MAX))
                .map(|ms| ms.round() as u32),
            occurred_at,
            candidate: None,
        }
    }
}

impl AttemptUsage {
    /// The usage of a request that was cancelled before any usage was measured: the input
    /// tokens its admission estimated, no output, billed as a client abort.
    pub fn cancelled_estimate(model_id: &str, input_tokens: u64, occurred_at: Ts) -> Self {
        Self {
            model_id: model_id.to_string(),
            meters: vec![MeterLine {
                meter: Meter::InputTokens,
                qty: input_tokens,
                unit: MeterUnit::Token,
            }],
            provider_service_tier: None,
            requested_service_tier: None,
            stop_reason: Some(ev::StopReason::ClientDisconnect),
            status: UsageStatus::ClientCancelled,
            outcome: Outcome::AbortedClient,
            billing_basis: BillingBasis::InputOnly,
            ttft_ms: None,
            itl_ms: None,
            occurred_at,
            candidate: None,
        }
    }
}

/// Why a record was not built. Never carries record content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildError {
    /// The attempt is not one of the admission's route candidates.
    Attempt,
    /// A price does not fit, or the gross overflows.
    Overflow,
    /// The record could not be encoded.
    Encode,
    /// Longer than the crate's `MAX_RECORD_BYTES`.
    TooLarge,
    /// The admission object breaks a cross-field rule of the crate.
    Inconsistent,
    /// Outside the manifest; the string is the first offending path (a field name).
    Manifest(String),
    /// A meter with a quantity has no admitted price (the unpriced-meter rule).
    UnpricedMeter(Vec<Meter>),
    /// The producer has no dp for a record that carries no admit answer.
    NoDp,
}

impl BuildError {
    /// A metric label value.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Attempt => "attempt",
            Self::Overflow => "overflow",
            Self::Encode => "encode",
            Self::TooLarge => "too_large",
            Self::Inconsistent => "inconsistent",
            Self::Manifest(_) => "manifest",
            Self::UnpricedMeter(_) => "unpriced_meter",
            Self::NoDp => "no_dp",
        }
    }
}

/// One record ready to send: its bytes, built once, and where they go.
#[derive(Clone, Debug)]
pub struct Built {
    pub destination: Destination,
    pub body: Arc<str>,
    pub request_id: Uuid,
    pub attempt: Option<u16>,
    pub org_id: Uuid,
    /// Whether this is a usage record (money) rather than telemetry.
    pub usage: bool,
    /// Whether this is the request's `final` usage record.
    pub is_final: bool,
    /// Whether this record bills something (a usage record whose status is not `not_billed`).
    /// A final that bills nothing does not confirm that the request was billed.
    pub bills: bool,
}

/// A usage record, built and decoded.
#[derive(Debug)]
pub struct BuiltUsage {
    pub built: Built,
    pub record: UsageRecord,
    /// The meters sent with a quantity and no admitted price (left out of the priced sum).
    pub unpriced: Vec<Meter>,
}

fn encode<T: serde::Serialize>(kind: RecordKind, record: &T) -> Result<Arc<str>, BuildError> {
    let body = serde_json::to_string(record).map_err(|_| BuildError::Encode)?;
    if body.len() > MAX_RECORD_BYTES {
        return Err(BuildError::TooLarge);
    }
    let value: serde_json::Value = serde_json::from_str(&body).map_err(|_| BuildError::Encode)?;
    manifest::conforms(kind, &value).map_err(BuildError::Manifest)?;
    Ok(Arc::from(body))
}

/// What the producer does with a line whose meter has a quantity but no admitted price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnpricedMeterPolicy {
    /// Send the record with the line and its quantity, leave the line out of the priced sum,
    /// and count it; one attempt of the request reports at least the admitted estimate as its
    /// gross when the line is an extra dimension (`floored_at_estimate`) (spec v1.5.4 producer pricing: the producer's gross is advisory, the ledger prices
    /// every line from its catalog and parks a record it cannot price).
    Publish,
    /// Build no record for the attempt (`BuildError::UnpricedMeter`).
    Refuse,
}

/// The unpriced-meter rule in force. One switch: the only place the policy is read.
pub const UNPRICED_METER_POLICY: UnpricedMeterPolicy = UnpricedMeterPolicy::Publish;

/// The unpriced-meter rule: the meters of `meters` that have a quantity and no price in the
/// candidate's admitted list. Under [`UnpricedMeterPolicy::Publish`] they are returned (sent,
/// left out of the priced sum, counted by the caller); under `Refuse` the record is not built. A
/// meter with no price and no quantity adds nothing to any gross and is never reported.
fn unpriced_meter(
    meters: &[MeterLine],
    prices: &[ev::admit::MeterPrice],
    policy: UnpricedMeterPolicy,
) -> Result<Vec<Meter>, BuildError> {
    let unpriced: Vec<Meter> = meters
        .iter()
        .filter(|line| line.qty > 0 && !prices.iter().any(|price| price.meter == line.meter))
        .map(|line| line.meter)
        .collect();
    match policy {
        UnpricedMeterPolicy::Refuse if !unpriced.is_empty() => {
            Err(BuildError::UnpricedMeter(unpriced))
        }
        _ => Ok(unpriced),
    }
}

/// The priced sum of `meters`: the events crate's line rounding and sum over the lines the
/// candidate's admitted list prices, and the meters it did not price ([`unpriced_meter`]).
fn gross_nano(
    meters: &[MeterLine],
    prices: &[ev::admit::MeterPrice],
    policy: UnpricedMeterPolicy,
) -> Result<(i64, Vec<Meter>), BuildError> {
    let unpriced = unpriced_meter(meters, prices, policy)?;
    let mut lines = Vec::with_capacity(meters.len());
    for line in meters {
        if let Some(price) = prices.iter().find(|price| price.meter == line.meter) {
            let per_m = i64::try_from(price.price_per_m_nano).map_err(|_| BuildError::Overflow)?;
            lines.push(money::line_gross_nano(line.qty, per_m).ok_or(BuildError::Overflow)?);
        }
    }
    let gross = money::gross_nano(&lines).ok_or(BuildError::Overflow)?;
    if !money::is_json_safe(gross) {
        return Err(BuildError::Overflow);
    }
    Ok((gross, unpriced))
}

/// Whether a meter is an extra dimension with no token price (images, audio seconds, calls):
/// a quantity of it the admit answer has no price for is spend the admission never saw. The
/// token meters (input, output, cache, reasoning) are not: their absence from a price list is
/// a catalog gap the ledger parks, and flooring them would book the whole reservation on every
/// request that hit the cache.
fn is_extra_dimension(meter: Meter) -> bool {
    matches!(
        meter,
        Meter::Images | Meter::AudioSeconds | Meter::SearchCalls | Meter::ToolCalls
    )
}

/// Whether the attempt carries a quantity of an extra-dimension meter the candidate's admitted
/// list has no price for: the attempt the request's floor can attach to
/// ([`usage_record_floored`]).
pub fn has_unpriced_extra(
    facts: &AdmissionFacts,
    attempt: u16,
    usage: Option<&AttemptUsage>,
) -> bool {
    let allowed = &facts.allowed;
    let prices = candidate_of(facts, attempt, usage)
        .and_then(|candidate| allowed.admission.prices.get(candidate.price_idx as usize));
    match (usage, prices) {
        (Some(usage), Some(prices)) => {
            unpriced_meter(&usage.meters, prices, UnpricedMeterPolicy::Publish)
                .is_ok_and(|unpriced| unpriced.iter().copied().any(is_extra_dimension))
        }
        _ => false,
    }
}

/// The gross of the one attempt of a request that carries the floor: at least the admitted
/// estimate. The reservation is the request's, and the release books each record's
/// `admission.cost_micro` as sent, so an unpriced extra-dimension line must not leave the
/// request cheaper than what was reserved; the ledger prices every line itself and its rebase
/// corrects the difference. No price is computed here: the estimate is a number the admit
/// answer carries.
fn floored_at_estimate(gross: i64, est_micro: u64) -> Result<i64, BuildError> {
    let est_nano = i64::try_from(est_micro)
        .ok()
        .and_then(|micro| micro.checked_mul(1000))
        .ok_or(BuildError::Overflow)?;
    let floored = gross.max(est_nano);
    if !money::is_json_safe(floored) {
        return Err(BuildError::Overflow);
    }
    Ok(floored)
}

/// The usage record of `attempt` of a request that bills one attempt: it carries the floor
/// when it has an unpriced extra-dimension line ([`usage_record_floored`]).
pub fn usage_record(
    producer: &Producer,
    facts: &AdmissionFacts,
    attempt: u16,
    usage: Option<&AttemptUsage>,
    is_final: bool,
    billed: &[u16],
) -> Result<BuiltUsage, BuildError> {
    let floor = has_unpriced_extra(facts, attempt, usage);
    usage_record_floored(producer, facts, attempt, usage, is_final, billed, floor)
}

/// The usage record of `attempt`. `usage` is what the attempt measured; `None` builds the
/// request's `not_billed` final. A final lists `billed` (every billed attempt of the request,
/// ascending). The cost is the crate's `cost_micro` of the gross at the price list of the
/// route candidate that served the attempt (`admission.prices[route[k].price_idx]`, `k` from
/// [`AttemptUsage::candidate`] or else `attempt - a0`). `floor` is set on
/// one attempt of the request at most (the first with [`has_unpriced_extra`]): the reservation
/// is the request's, so a failover with several such attempts is floored once.
pub fn usage_record_floored(
    producer: &Producer,
    facts: &AdmissionFacts,
    attempt: u16,
    usage: Option<&AttemptUsage>,
    is_final: bool,
    billed: &[u16],
    floor: bool,
) -> Result<BuiltUsage, BuildError> {
    let allowed = &facts.allowed;
    let candidate = candidate_of(facts, attempt, usage).ok_or(BuildError::Attempt)?;
    let prices = allowed
        .admission
        .prices
        .get(candidate.price_idx as usize)
        .ok_or(BuildError::Attempt)?;
    let first = attempt == facts.first_attempt;
    let (gross, unpriced) = match usage {
        Some(usage) => {
            let (gross, unpriced) = gross_nano(&usage.meters, prices, UNPRICED_METER_POLICY)?;
            let gross = if floor {
                floored_at_estimate(gross, allowed.admission.est_micro)?
            } else {
                gross
            };
            (gross, unpriced)
        }
        None => (0, Vec::new()),
    };
    let occurred_at = usage.map_or_else(now, |usage| usage.occurred_at);
    let org_id = allowed.org_id.0;
    let admission = Admission {
        path: AdmissionPath::Admitted,
        tier: allowed.tier,
        is_final,
        billed_attempts: is_final.then(|| billed.to_vec()),
        est_micro: if first {
            allowed.admission.est_micro
        } else {
            0
        },
        cost_micro: 0,
        scopes: allowed.admission.scopes.clone(),
        holder: allowed.admission.holder.clone(),
        reserved_attempt: (!first).then_some(facts.first_attempt),
    };
    let mut payload = UsagePayload {
        request_id: facts.request_id.into(),
        attempt,
        dp: allowed.admission.dp.clone(),
        api_key_id: Some(allowed.api_key_id),
        workspace_id: Some(allowed.identity.workspace_id),
        product: facts.product,
        // With no measured usage (a `not_billed` final) the model is the candidate's upstream
        // name, which the platform chose: the name the caller wrote never leaves in a record.
        model_id: usage.map_or_else(
            || candidate.upstream_model.clone(),
            |usage| usage.model_id.clone(),
        ),
        provider_id: Some(candidate.provider_id.clone()),
        provider_service_tier: usage.and_then(|usage| usage.provider_service_tier),
        requested_service_tier: usage.and_then(|usage| usage.requested_service_tier),
        stop_reason: usage.and_then(|usage| usage.stop_reason),
        status: usage.map_or(UsageStatus::NotBilled, |usage| usage.status),
        outcome: usage.map_or(Outcome::ErrorUnbilled, |usage| usage.outcome),
        billing_basis: usage.map_or(BillingBasis::Actual, |usage| usage.billing_basis),
        parts: 1,
        meters: usage.map_or_else(Vec::new, |usage| usage.meters.clone()),
        catalog_version: allowed.catalog_version,
        gross_nano: gross,
        // Only the legacy worker's records carry a provider discount.
        provider_discount_bp: None,
        admission,
        receipt: allowed.receipt.clone(),
        ttft_ms: usage.and_then(|usage| usage.ttft_ms),
        duration_ms: Some(duration_ms(facts.started)),
        itl_ms: usage.and_then(|usage| usage.itl_ms),
    };
    payload.admission.cost_micro = payload.cost_micro().ok_or(BuildError::Overflow)?;
    if !payload.admission.is_consistent() || !payload.admission_cost_matches() {
        return Err(BuildError::Inconsistent);
    }
    let partition_key =
        usage_partition_key(&org_id, payload.admission.holder.as_deref(), LEASES_ENABLED);
    let mut header = producer.header(EventType::Usage, org_id, partition_key, occurred_at);
    header.emitted_at = now();
    let destination = Destination::of_topic(topic_for(&payload.admission));
    let payload_bills = payload.status != UsageStatus::NotBilled;
    let record = UsageRecord::new(header, payload);
    let body = encode(RecordKind::Usage, &record)?;
    Ok(BuiltUsage {
        built: Built {
            destination,
            body,
            request_id: facts.request_id,
            attempt: Some(attempt),
            org_id,
            usage: true,
            is_final,
            bills: payload_bills,
        },
        record,
        unpriced,
    })
}

/// Namespace of a companion record's `request_id` (spec v1.5.4 producer pricing, §2.1
/// `NS_COMPANION`). Defined here until the events crate carries it; this is the only copy.
pub const NS_COMPANION: Uuid = Uuid::from_u128(0x3f7c1e86_5a2d_4b90_9c3e_6d1a8b4f2e07);

/// A charge of a request billed at another model than the one it was admitted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompanionKind {
    /// The privacy classify pass auto-redact runs before a completion.
    AutoRedactClassify,
}

impl CompanionKind {
    fn name(self) -> &'static str {
        match self {
            Self::AutoRedactClassify => "auto_redact_classify",
        }
    }
}

/// `request_id` of a companion record:
/// `UUIDv5(NS_COMPANION, lower(request_id) ":" kind)`.
pub fn companion_request_id(request_id: Uuid, kind: CompanionKind) -> Uuid {
    Uuid::new_v5(
        &NS_COMPANION,
        format!("{}:{}", request_id.hyphenated(), kind.name()).as_bytes(),
    )
}

/// The companion record of a request: its own key at the admitted attempt, billed at
/// `model_id` for `meters`, unadmitted (release never touches the request's reservation),
/// final, with no producer price (the ledger prices it from its catalog).
pub fn companion_record(
    producer: &Producer,
    facts: &AdmissionFacts,
    kind: CompanionKind,
    model_id: &str,
    meters: Vec<MeterLine>,
) -> Result<Built, BuildError> {
    let allowed = &facts.allowed;
    let org_id = allowed.org_id.0;
    let request_id = companion_request_id(facts.request_id, kind);
    let occurred_at = now();
    let mut payload = UsagePayload {
        request_id: request_id.into(),
        attempt: facts.first_attempt,
        dp: allowed.admission.dp.clone(),
        api_key_id: Some(allowed.api_key_id),
        workspace_id: Some(allowed.identity.workspace_id),
        product: facts.product,
        model_id: model_id.to_string(),
        provider_id: None,
        provider_service_tier: None,
        requested_service_tier: None,
        stop_reason: Some(ev::StopReason::Completed),
        status: UsageStatus::Ok,
        outcome: Outcome::Completed,
        billing_basis: BillingBasis::Actual,
        parts: 1,
        meters,
        catalog_version: allowed.catalog_version,
        gross_nano: 0,
        provider_discount_bp: None,
        admission: Admission {
            path: AdmissionPath::Unadmitted,
            tier: allowed.tier,
            is_final: true,
            billed_attempts: Some(vec![facts.first_attempt]),
            est_micro: 0,
            cost_micro: 0,
            scopes: Vec::new(),
            holder: None,
            reserved_attempt: None,
        },
        receipt: None,
        ttft_ms: None,
        duration_ms: None,
        itl_ms: None,
    };
    payload.admission.cost_micro = payload.cost_micro().ok_or(BuildError::Overflow)?;
    if !payload.admission.is_consistent() || !payload.admission_cost_matches() {
        return Err(BuildError::Inconsistent);
    }
    let partition_key = usage_partition_key(&org_id, None, LEASES_ENABLED);
    let mut header = producer.header(EventType::Usage, org_id, partition_key, occurred_at);
    header.emitted_at = now();
    let destination = Destination::of_topic(topic_for(&payload.admission));
    let body = encode(RecordKind::Usage, &UsageRecord::new(header, payload))?;
    Ok(Built {
        destination,
        body,
        request_id,
        attempt: Some(facts.first_attempt),
        org_id,
        usage: true,
        is_final: true,
        bills: true,
    })
}

/// A usage report from trusted infrastructure: who it bills and what was measured. Nothing in
/// it is request content.
pub struct ExternalReport {
    pub org_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    /// `UUIDv5(EXTERNAL_USAGE_ID_NAMESPACE, report id)`: the same report always has the same one.
    pub request_id: Uuid,
    pub product: Product,
    pub model_id: String,
    pub meters: Vec<MeterLine>,
    pub provider_discount_bp: Option<u16>,
}

/// The one usage record of a report: unadmitted (the path the ledger reads as an external
/// report, which keeps the provider discount), attempt 0, final, ok/completed at actual
/// billing, headroom tier, catalog version 0 and no producer price (the ledger prices it from
/// its catalog). No admit answer exists for a report, so nothing here comes from one.
pub fn external_report_record(
    producer: &Producer,
    report: ExternalReport,
) -> Result<Built, BuildError> {
    let dp = producer.report_dp.clone().ok_or(BuildError::NoDp)?;
    let occurred_at = now();
    let mut payload = UsagePayload {
        request_id: report.request_id.into(),
        attempt: 0,
        dp,
        api_key_id: Some(report.api_key_id.into()),
        workspace_id: Some(report.workspace_id.into()),
        product: report.product,
        model_id: report.model_id,
        provider_id: None,
        provider_service_tier: None,
        requested_service_tier: None,
        stop_reason: None,
        status: UsageStatus::Ok,
        outcome: Outcome::Completed,
        billing_basis: BillingBasis::Actual,
        parts: 1,
        meters: report.meters,
        catalog_version: 0,
        gross_nano: 0,
        provider_discount_bp: report.provider_discount_bp,
        admission: Admission {
            path: AdmissionPath::Unadmitted,
            tier: ev::registry::Tier::Headroom,
            is_final: true,
            billed_attempts: Some(vec![0]),
            est_micro: 0,
            cost_micro: 0,
            scopes: Vec::new(),
            holder: None,
            reserved_attempt: None,
        },
        receipt: None,
        ttft_ms: None,
        duration_ms: None,
        itl_ms: None,
    };
    payload.admission.cost_micro = payload.cost_micro().ok_or(BuildError::Overflow)?;
    if !payload.admission.is_consistent() || !payload.admission_cost_matches() {
        return Err(BuildError::Inconsistent);
    }
    let partition_key = usage_partition_key(&report.org_id, None, LEASES_ENABLED);
    let mut header = producer.header(EventType::Usage, report.org_id, partition_key, occurred_at);
    header.emitted_at = now();
    let destination = Destination::of_topic(topic_for(&payload.admission));
    let body = encode(RecordKind::Usage, &UsageRecord::new(header, payload))?;
    Ok(Built {
        destination,
        body,
        request_id: report.request_id,
        attempt: Some(0),
        org_id: report.org_id,
        usage: true,
        is_final: true,
        bills: true,
    })
}

/// The error class of a request's answer, from its status and the final's status. Never
/// upstream text.
fn error_type(http_status: u16, final_status: UsageStatus) -> ErrorType {
    if final_status == UsageStatus::ClientCancelled {
        return ErrorType::ClientCancelled;
    }
    match http_status {
        100..=399 => ErrorType::None,
        401 | 403 => ErrorType::Auth,
        402 => ErrorType::Budget,
        429 => ErrorType::RateLimited,
        504 => ErrorType::UpstreamTimeout,
        502 | 503 => ErrorType::UpstreamError,
        400..=499 => ErrorType::InvalidRequest,
        500..=599 => ErrorType::Internal,
        _ => ErrorType::Other,
    }
}

/// The request fields shared by the telemetry record and the `bi_request` record of an
/// admitted request: its last attempt, the answer's status and the final's meters and timings.
fn request_fields(
    facts: &AdmissionFacts,
    last_attempt: u16,
    http_status: u16,
    last: &UsageRecord,
) -> TelemetryPayload {
    let allowed = &facts.allowed;
    let admit_status = match (allowed.decision, allowed.status) {
        (Decision::DegradedAllow, _) => AdmitStatus::Degraded,
        (_, AdmitAnswerStatus::Dup) => AdmitStatus::Dup,
        _ => AdmitStatus::Ok,
    };
    let http_status = if (100..=599).contains(&http_status) {
        http_status
    } else {
        500
    };
    TelemetryPayload {
        request_id: facts.request_id.into(),
        attempt: Some(last_attempt),
        dp: allowed.admission.dp.clone(),
        api_key_id: Some(allowed.api_key_id),
        workspace_id: Some(allowed.identity.workspace_id),
        product: Some(facts.product),
        model_id: Some(last.payload.model_id.clone()),
        admit_status,
        http_status,
        error_type: error_type(http_status, last.payload.status),
        tier: Some(allowed.tier),
        ttft_ms: last.payload.ttft_ms,
        duration_ms: last.payload.duration_ms,
        queue_ms: None,
        meters: (!last.payload.meters.is_empty()).then(|| last.payload.meters.clone()),
        cache: CacheState::None,
    }
}

/// The telemetry record of an admitted request: its last attempt, the answer's status and
/// the final's meters and timings.
pub fn telemetry_record(
    producer: &Producer,
    facts: &AdmissionFacts,
    last_attempt: u16,
    http_status: u16,
    last: &UsageRecord,
) -> Result<Built, BuildError> {
    let payload = request_fields(facts, last_attempt, http_status, last);
    let org_id = facts.allowed.org_id.0;
    let header = producer.header(
        EventType::Telemetry,
        org_id,
        facts.request_id.to_string(),
        now(),
    );
    let body = encode(RecordKind::Telemetry, &TelemetryRecord { header, payload })?;
    Ok(Built {
        destination: Destination::Telemetry,
        body,
        request_id: facts.request_id,
        attempt: Some(last_attempt),
        org_id,
        usage: false,
        is_final: false,
        bills: false,
    })
}

/// Namespace of a `bi_request` record's `event_id`: the same request and attempt always give
/// the same id, so a redelivered record is recognisable.
const NS_BI_REQUEST: Uuid = Uuid::from_u128(0x6b1d_52a4_93c7_4e08_8f2a_c5d7_19e3_40b6);

/// The flat `bi_request` record of an admitted request: the same values as its telemetry
/// record, as top-level fields.
pub fn bi_request_record(
    producer: &Producer,
    facts: &AdmissionFacts,
    last_attempt: u16,
    http_status: u16,
    last: &UsageRecord,
) -> Result<Built, BuildError> {
    let fields = request_fields(facts, last_attempt, http_status, last);
    let org_id = facts.allowed.org_id.0;
    let record = BiRequest {
        event_type: EventType::BiRequest,
        schema_version: EventType::BiRequest.schema_version(),
        event_id: Uuid::new_v5(
            &NS_BI_REQUEST,
            format!("{}:{last_attempt}", facts.request_id.hyphenated()).as_bytes(),
        )
        .into(),
        occurred_at: now(),
        org_id: org_id.into(),
        env: producer.env,
        producer: FlatProducer {
            service: producer.info.service,
            build: producer.info.build.clone(),
        },
        request_id: fields.request_id,
        attempt: fields.attempt,
        dp: fields.dp,
        api_key_id: fields.api_key_id,
        workspace_id: fields.workspace_id,
        product: fields.product,
        model_id: fields.model_id,
        admit_status: fields.admit_status,
        http_status: fields.http_status,
        error_type: fields.error_type,
        tier: fields.tier,
        ttft_ms: fields.ttft_ms,
        duration_ms: fields.duration_ms,
        queue_ms: fields.queue_ms,
        meters: fields.meters,
        cache: fields.cache,
    };
    let body = encode(RecordKind::BiRequest, &record)?;
    Ok(Built {
        destination: Destination::Telemetry,
        body,
        request_id: facts.request_id,
        attempt: Some(last_attempt),
        org_id,
        usage: false,
        is_final: false,
        bills: false,
    })
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
