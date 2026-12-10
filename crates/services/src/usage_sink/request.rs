//! The usage of one admitted request: its attempts, its one `final` record and its telemetry.
//!
//! The API layer creates a [`RequestUsage`] from the platform's admit answer and keeps it in
//! scope for the request ([`with_request_usage`]); work that records usage takes a
//! [`UsageTicket`] while it starts ([`ticket`]) and records through it, so a stream tail or a
//! spawned finalizer that outlives the request scope still records against its request.
//!
//! Attempts follow the spec's "one admit, attempts per candidate": route candidate `k` is
//! attempt `a0 + k`. A dispatch loop reports each attempt through [`AttemptSink`]; the usage a
//! route measures is recorded against the attempt in progress. An attempt is billed when its
//! usage was recorded. When the request ends ([`AttemptSink::request_finished`], or the last
//! handle being dropped), every billed attempt but the last is published as a plain record
//! and the request's one `final` record lists every billed attempt: the last attempt's usage,
//! or a `not_billed` record of the last attempt when it billed nothing (an orphan: the
//! request failed before any upstream billed it). An unbilled attempt that is not the last
//! emits nothing.
//!
//! A request that no dispatch loop reports (every route today: the provider pool fails over
//! on its own, without reporting attempts) is one attempt, `a0`: the first usage it records is
//! its final, priced at the route candidate whose provider type served it (candidate 0, counted,
//! when that is unknown). The type comes from the usage itself when the route reports it, and
//! otherwise from the provider pool, which notes on the request in scope the source of each
//! provider it sends the request to ([`sent_to`]): the last one sent to is the one that
//! answered.
//!
//! The telemetry record of the request is published when its last handle is dropped, after
//! the response status is known.
//!
//! A cancelled request (the client went away: [`CancelKind`]) is billed for what its provider
//! charges. Usage the route measured is its final as always; a cancelled request that ends
//! with none is billed the input-token estimate its admission carried, as a client abort with
//! no output (`billing_basis: input_only`). The one final is built under the request's lock,
//! so a cancel and a completion that race cannot both bill: whichever builds the final first
//! wins and the other is refused.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use cloud_platform_events::registry::{Product, UsageStatus};
use cloud_platform_events::v3::UsageRecord;
use uuid::Uuid;

use super::record::{self, AdmissionFacts, AttemptUsage, BuildError, Built};
use super::{UsageSinkRouter, METRIC_CANCELLED_BILLED, METRIC_SERVED_CANDIDATE_FALLBACK};

/// Where a request was when its client went away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelKind {
    /// Before any response byte reached the client, on a request that streams.
    PreFirstByte,
    /// Before the response of a request that does not stream.
    NonStreaming,
    /// After the response started.
    MidStream,
}

impl CancelKind {
    /// A metric label value.
    pub fn label(self) -> &'static str {
        match self {
            Self::PreFirstByte => "pre_first_byte",
            Self::NonStreaming => "non_streaming",
            Self::MidStream => "mid_stream",
        }
    }
}

/// What one dispatch attempt ended with, as the dispatch loop reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptOutcome {
    /// The attempt number: the admitted first attempt plus the route candidate's index.
    pub attempt: u16,
    /// Whether the upstream billed the attempt.
    pub billed: bool,
}

/// Receives the attempts of a request from its dispatch loop. The usage producer implements
/// it; the default does nothing.
pub trait AttemptSink: Send + Sync {
    /// Attempt `attempt` is being dispatched: usage recorded from now on belongs to it, and
    /// the request ends only with [`Self::request_finished`] (or when its usage is dropped).
    fn attempt_started(&self, _attempt: u16) {}
    /// An attempt that reached an upstream ended.
    fn attempt_finished(&self, _outcome: AttemptOutcome) {}
    /// No further attempt will be made: the request's records are published.
    fn request_finished(&self) {}
}

/// The sink of a request that records nothing.
pub struct NoAttemptSink;

impl AttemptSink for NoAttemptSink {}

/// Why a usage record was not taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// The request's final was already built: a usage that arrives after it is not billed.
    Closed,
    /// The attempt already has its usage.
    Duplicate,
    /// A record could not be built.
    Build(BuildError),
}

impl RecordError {
    /// A metric label value.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Duplicate => "duplicate",
            Self::Build(error) => error.kind(),
        }
    }
}

#[derive(Default)]
struct State {
    /// The attempt a dispatch loop started last; `None` while no loop reports attempts.
    started: Option<u16>,
    usage: BTreeMap<u16, AttemptUsage>,
    /// Attempts the dispatch loop reported finished, with its billed flag.
    finished: BTreeMap<u16, bool>,
    /// The final has been built.
    closed: bool,
    /// The final record and its attempt, for the telemetry record.
    last: Option<(u16, UsageRecord)>,
    http_status: Option<u16>,
    /// The client went away, and where. The first mark wins.
    cancel: Option<CancelKind>,
    /// The cancel was counted (`cancelled_billed`): once per request.
    cancel_counted: bool,
    /// The request to the provider was sent (see [`RequestUsage::mark_dispatched`]).
    dispatched: bool,
    /// The provider type the request was last sent to ([`RequestUsage::sent_to`]).
    sent_to: Option<cloud_platform_events::ServedProviderType>,
    /// The provider had answered when the client left, so its input is owed: the catalog
    /// model name and the input tokens the stream estimated. Never set for zero tokens.
    estimate_owed: Option<(String, u64)>,
}

/// The usage of one admitted request.
pub struct RequestUsage {
    router: Arc<UsageSinkRouter>,
    facts: AdmissionFacts,
    state: Mutex<State>,
}

impl std::fmt::Debug for RequestUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestUsage")
            .field("facts", &self.facts)
            .finish_non_exhaustive()
    }
}

impl RequestUsage {
    pub(super) fn new(router: Arc<UsageSinkRouter>, facts: AdmissionFacts) -> Arc<Self> {
        Arc::new(Self {
            router,
            facts,
            state: Mutex::new(State::default()),
        })
    }

    pub fn request_id(&self) -> Uuid {
        self.facts.request_id
    }

    pub(super) fn facts(&self) -> &AdmissionFacts {
        &self.facts
    }

    pub fn organization_id(&self) -> Uuid {
        self.facts.allowed.org_id.0
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        // The guarded data is plain bookkeeping that stays valid after a panic.
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The status the request was answered with, for its telemetry record.
    pub fn set_http_status(&self, status: u16) {
        self.state().http_status = Some(status);
    }

    /// The attempt usage recorded now belongs to: the one a dispatch loop started last, else
    /// the admitted first attempt. The only place that decides it.
    fn attempt_in_progress(state: &State, first_attempt: u16) -> u16 {
        state.started.unwrap_or(first_attempt)
    }

    /// The request and attempt a response that has just come back from the provider is
    /// billed under: the `request_id` and `attempt` of its usage record.
    pub fn response_request(&self) -> crate::attestation::SignatureRequest {
        crate::attestation::SignatureRequest {
            request_id: self.facts.request_id,
            attempt: Self::attempt_in_progress(&self.state(), self.facts.first_attempt),
        }
    }

    /// Records the usage of the attempt in progress. Returns the records to publish now: the
    /// request's records when this usage ends it (no dispatch loop reports its attempts),
    /// otherwise none.
    ///
    /// `served` is the provider type the route reports served the request; when it reports
    /// none, the type the pool last sent the request to ([`Self::sent_to`]) is used. With no
    /// dispatch loop reporting attempts, the request is attempt `a0` and is priced at the
    /// route candidate of that type ([`record::served_candidate`]); when that candidate is
    /// unknown it is billed at candidate 0 and counted.
    pub fn record(
        &self,
        mut usage: AttemptUsage,
        served: Option<cloud_platform_events::ServedProviderType>,
    ) -> Result<Vec<Built>, RecordError> {
        let mut state = self.state();
        if state.closed {
            return Err(RecordError::Closed);
        }
        let attempt = Self::attempt_in_progress(&state, self.facts.first_attempt);
        if state.usage.contains_key(&attempt) {
            return Err(RecordError::Duplicate);
        }
        if state.started.is_none() {
            usage.candidate = Some(self.served_candidate(served.or(state.sent_to)));
        }
        state.usage.insert(attempt, usage);
        if state.started.is_some() {
            return Ok(Vec::new());
        }
        self.close(&mut state)
    }

    /// Builds every record still owed and the final, and marks the request closed. A record
    /// that cannot be built is counted and left out; the error of the final is returned.
    fn close(&self, state: &mut State) -> Result<Vec<Built>, RecordError> {
        state.closed = true;
        let last = [
            Some(self.facts.first_attempt),
            state.started,
            state.usage.keys().next_back().copied(),
            state.finished.keys().next_back().copied(),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(self.facts.first_attempt);
        // Compared before any estimate is added: it checks what the routes recorded.
        for (attempt, billed_flag) in &state.finished {
            if *billed_flag != state.usage.contains_key(attempt) {
                self.router.count_attempt_mismatch(*billed_flag);
            }
        }
        let estimated = self.bill_cancel_estimate(state, last);
        let billed: Vec<u16> = state.usage.keys().copied().collect();
        let producer = &self.router.producer;
        let mut out = Vec::with_capacity(billed.len().max(1));
        // The reservation is the request's: the floor for an unpriced extra-dimension line
        // goes on the first billed attempt that has one, never on each.
        let floor_attempt = billed
            .iter()
            .copied()
            .find(|a| record::has_unpriced_extra(&self.facts, *a, state.usage.get(a)));
        for attempt in billed.iter().filter(|a| **a != last) {
            match record::usage_record_floored(
                producer,
                &self.facts,
                *attempt,
                state.usage.get(attempt),
                false,
                &[],
                floor_attempt == Some(*attempt),
            ) {
                Ok(built) => {
                    self.router.count_unpriced(&built);
                    out.push(built.built);
                }
                Err(error) => {
                    self.router
                        .count_build_failure(&self.facts, *attempt, "usage", &error)
                }
            }
        }
        match record::usage_record_floored(
            producer,
            &self.facts,
            last,
            state.usage.get(&last),
            true,
            &billed,
            floor_attempt == Some(last),
        ) {
            Ok(built) => {
                self.router.count_unpriced(&built);
                out.push(built.built);
                state.last = Some((last, built.record));
                if state.usage.contains_key(&last) {
                    self.count_cancelled(state, if estimated { "estimate" } else { "provider" });
                }
                Ok(out)
            }
            Err(error) => {
                // Pages: a request without a final keeps its reservation until it is reaped.
                self.router
                    .count_build_failure(&self.facts, last, "usage_final", &error);
                // The request still ends with a final, so its reservation is released: a
                // `not_billed` one for the same attempt, listing the other billed attempts.
                // The usage of the attempt whose record could not be built is not billed.
                if state.usage.contains_key(&last) {
                    let others: Vec<u16> = billed.iter().copied().filter(|a| *a != last).collect();
                    match record::usage_record(producer, &self.facts, last, None, true, &others) {
                        Ok(built) => {
                            out.push(built.built);
                            state.last = Some((last, built.record));
                        }
                        Err(fallback) => self.router.count_build_failure(
                            &self.facts,
                            last,
                            "usage_final",
                            &fallback,
                        ),
                    }
                }
                // The plain records and the fallback final still go out.
                if !out.is_empty() {
                    self.router.spawn_publish(out);
                }
                Err(RecordError::Build(error))
            }
        }
    }

    /// Bills a cancelled request that measured nothing for `last` at the estimate its
    /// admission carried. Returns whether it did. Only a request whose provider request was
    /// sent and whose provider had answered (a stream existed) owes it: a cancel before
    /// dispatch, or a provider that failed without a byte, charged nothing and ends
    /// `not_billed`. A request with no token meter (images, audio) has no input-token
    /// estimate to bill and is left to its measured usage.
    fn bill_cancel_estimate(&self, state: &mut State, last: u16) -> bool {
        if state.cancel.is_none() {
            // A stream the client dropped records its usage as a client abort.
            if state
                .usage
                .get(&last)
                .is_some_and(|usage| usage.status == UsageStatus::ClientCancelled)
            {
                state.cancel = Some(CancelKind::MidStream);
            }
            return false;
        }
        let Some((model, input_tokens)) = state.estimate_owed.clone() else {
            return false;
        };
        if !state.dispatched {
            return false;
        }
        let tokens_billed = matches!(
            self.facts.product,
            Product::Chat | Product::Completion | Product::Embedding
        );
        if state.usage.contains_key(&last) || !tokens_billed {
            return false;
        }
        // With a dispatch loop the attempt names its candidate. Without one, the estimate is
        // priced at the candidate of the provider type the request was last sent to.
        let k = match state.started {
            Some(_) => last.checked_sub(self.facts.first_attempt),
            None => Some(self.served_candidate(state.sent_to)),
        };
        if k.and_then(|k| self.facts.allowed.route.get(usize::from(k)))
            .is_none()
        {
            return false;
        }
        let mut usage = AttemptUsage::cancelled_estimate(&model, input_tokens, record::now());
        if state.started.is_none() {
            usage.candidate = k;
        }
        state.usage.insert(last, usage);
        true
    }

    /// The route candidate a request no dispatch loop reports is priced at
    /// ([`record::served_candidate`]), counting a fallback to candidate 0 by its reason.
    fn served_candidate(&self, served: Option<cloud_platform_events::ServedProviderType>) -> u16 {
        let (k, fallback) = record::served_candidate(&self.facts.allowed, served);
        if let Some(reason) = fallback {
            self.router.metrics.record_count(
                METRIC_SERVED_CANDIDATE_FALLBACK,
                1,
                &[&format!("reason:{}", reason.label())],
            );
        }
        k
    }

    /// Counts the cancelled request once, when its final is built.
    fn count_cancelled(&self, state: &mut State, basis: &str) {
        let Some(kind) = state.cancel else { return };
        if state.cancel_counted {
            return;
        }
        state.cancel_counted = true;
        self.router.metrics.record_count(
            METRIC_CANCELLED_BILLED,
            1,
            &[&format!("kind:{}", kind.label()), &format!("basis:{basis}")],
        );
    }

    /// The request to the provider is being sent. Set by the dispatch code just before the
    /// request goes out; a cancel that lands before it costs the provider nothing.
    pub fn mark_dispatched(&self) {
        self.state().dispatched = true;
    }

    /// The request is being sent to a provider of type `ty`. Set by the provider pool before
    /// each provider call, so after a failover the last one noted is the one that answered.
    pub fn sent_to(&self, ty: cloud_platform_events::ServedProviderType) {
        let mut state = self.state();
        if !state.closed {
            state.sent_to = Some(ty);
        }
    }

    /// The route the request was admitted with, as dispatch reads it.
    pub fn admitted_route(&self) -> AdmittedRoute {
        let route = &self.facts.allowed.route;
        AdmittedRoute {
            candidates: route.iter().map(|c| (c.provider_type, c.limits)).collect(),
            fallback: self.facts.allowed.dispatch.fallback_enabled,
        }
    }

    /// Whether the request to the provider was sent.
    pub fn dispatched(&self) -> bool {
        self.state().dispatched
    }

    /// The client went away after the provider had answered (a stream existed, cut before it
    /// ended): the request owes `input_tokens` under the catalog name `model` if it ends with
    /// no usage. The stream's own input estimate is what is owed; a stream that has none (0)
    /// owes nothing. Callable from a drop.
    pub fn owe_estimate(&self, kind: CancelKind, model: &str, input_tokens: u64) {
        {
            let mut state = self.state();
            if !state.closed && input_tokens > 0 {
                state.estimate_owed = Some((model.to_owned(), input_tokens));
            }
        }
        self.mark_cancelled(kind);
    }

    /// The client went away. It is counted, by kind, when the request's final is built from
    /// usage the route measured; it bills nothing by itself ([`Self::owe_estimate`] does).
    /// The first mark of a request wins. Callable from a drop.
    pub fn mark_cancelled(&self, kind: CancelKind) {
        let mut state = self.state();
        if !state.closed {
            state.cancel.get_or_insert(kind);
            return;
        }
        // The final was built before the cancel was seen: it holds what the route measured.
        let billed = state
            .last
            .as_ref()
            .is_some_and(|(_, last)| last.payload.status != UsageStatus::NotBilled);
        if billed {
            state.cancel.get_or_insert(kind);
            self.count_cancelled(&mut state, "provider");
        }
    }

    /// Closes the request now, if it is still open, and publishes its records in the
    /// background.
    fn close_and_publish(&self) {
        let mut state = self.state();
        if state.closed {
            return;
        }
        if let Ok(records) = self.close(&mut state) {
            drop(state);
            self.router.spawn_publish(records);
        }
    }
}

impl AttemptSink for RequestUsage {
    fn attempt_started(&self, attempt: u16) {
        let mut state = self.state();
        if !state.closed {
            state.started = Some(attempt);
        }
    }

    fn attempt_finished(&self, outcome: AttemptOutcome) {
        let mut state = self.state();
        if !state.closed {
            state.finished.insert(outcome.attempt, outcome.billed);
        }
    }

    fn request_finished(&self) {
        self.close_and_publish();
    }
}

impl Drop for RequestUsage {
    fn drop(&mut self) {
        self.close_and_publish();
        let state = self.state();
        let Some((attempt, last)) = state.last.as_ref() else {
            return;
        };
        let status = state.http_status.unwrap_or(500);
        match record::telemetry_record(&self.router.producer, &self.facts, *attempt, status, last) {
            Ok(built) => self.router.spawn_publish(vec![built]),
            Err(error) => {
                self.router
                    .count_build_failure(&self.facts, *attempt, "telemetry", &error)
            }
        }
    }
}

/// A request's usage, taken by the work that records it while that work starts. Cloning it
/// keeps the request open.
#[derive(Clone)]
pub struct UsageTicket(pub(super) Arc<RequestUsage>);

impl UsageTicket {
    /// The id of the request: the `request_id` of its usage records.
    pub fn request_id(&self) -> Uuid {
        self.0.request_id()
    }

    /// The route the request was admitted with.
    pub fn admitted_route(&self) -> AdmittedRoute {
        self.0.admitted_route()
    }

    pub(super) fn usage(&self) -> &RequestUsage {
        &self.0
    }

    /// The client went away after the provider had answered; see
    /// [`RequestUsage::owe_estimate`].
    pub fn mark_cancelled(&self, kind: CancelKind, model: &str, input_tokens: u64) {
        self.0.owe_estimate(kind, model, input_tokens);
    }
}

impl std::fmt::Debug for UsageTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("UsageTicket")
            .field(&self.0.request_id())
            .finish()
    }
}

tokio::task_local! {
    static CURRENT: Arc<RequestUsage>;
}

/// Runs `fut` with `usage` as the request's usage, when there is one.
pub async fn with_request_usage<F: Future>(usage: Option<Arc<RequestUsage>>, fut: F) -> F::Output {
    match usage {
        Some(usage) => CURRENT.scope(usage, fut).await,
        None => fut.await,
    }
}

/// The usage of the request in scope, to carry into work spawned off it.
pub fn current_request_usage() -> Option<Arc<RequestUsage>> {
    CURRENT.try_with(Arc::clone).ok()
}

/// The provider answered the request in scope with `chat_id` (the response id a signature is
/// stored under): remembers the request and attempt that answer is billed under, for the
/// signature write. Does nothing outside an admitted request.
pub fn note_served_chat(chat_id: &str) {
    if let Some(usage) = current_request_usage() {
        note_served_chat_of(&usage, chat_id);
    }
}

/// [`note_served_chat`] for a route that holds the request's usage itself, outside its scope.
pub fn note_served_chat_of(usage: &RequestUsage, chat_id: &str) {
    if let Some(router) = super::installed() {
        router
            .signatures
            .note_served(usage.organization_id(), chat_id, usage.response_request());
    }
}

/// The request in scope is about to be sent to its provider: a cancel after this point is
/// owed to the provider. Does nothing outside an admitted request.
pub fn mark_dispatched() {
    if let Some(usage) = current_request_usage() {
        usage.mark_dispatched();
    }
}

/// What dispatch reads from the route a request was admitted with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedRoute {
    /// The route's candidates in order: the provider type each names and its caps.
    candidates: Vec<(
        cloud_platform_events::ServedProviderType,
        cloud_platform_events::admit::RouteLimits,
    )>,
    /// The admit answer's dispatch fields allow a fallback to the model's registered
    /// fallback providers (the organization's setting).
    pub fallback: bool,
}

impl AdmittedRoute {
    /// Whether a candidate of the route has the provider type of `source`.
    pub fn names(&self, source: inference_providers::ProviderSource) -> bool {
        self.limits(source).is_some()
    }

    /// Whether the output cap of any candidate of the route changes a request carrying these
    /// output caps, so that its attempt sends the capped parameters instead of the caller's
    /// bytes. The route signs such a request itself. E2EE v4 is never changed (its body is
    /// encrypted to the model key); it is exempt from the cap.
    pub fn changes_output_cap(
        &self,
        max_completion_tokens: Option<i64>,
        max_tokens: Option<i64>,
        extra: &std::collections::HashMap<String, serde_json::Value>,
    ) -> bool {
        self.candidates.iter().any(|(_, limits)| {
            crate::inference_provider_pool::route_limits::output_cap_changes(
                limits.max_tokens.filter(|cap| *cap > 0),
                max_completion_tokens,
                max_tokens,
                extra,
            )
        })
    }

    /// The caps of the first candidate whose provider type is that of `source`.
    pub fn limits(
        &self,
        source: inference_providers::ProviderSource,
    ) -> Option<cloud_platform_events::admit::RouteLimits> {
        let ty = record::served_provider_type(source.into());
        self.candidates
            .iter()
            .find(|(candidate, _)| *candidate == ty)
            .map(|(_, limits)| *limits)
    }
}

tokio::task_local! {
    static OTHER_MODEL: ();
}

/// Runs `fut`, a call the request makes to a model other than the one it was admitted for
/// (the auto-redact classify pass). Its dispatch is not bound to the admitted route, and the
/// provider it reaches is not the one that serves the request.
pub async fn for_other_model<F: Future>(fut: F) -> F::Output {
    OTHER_MODEL.scope((), fut).await
}

/// The admitted request in scope, for a dispatch of the model it was admitted for.
fn admitted_dispatch() -> Option<Arc<RequestUsage>> {
    if OTHER_MODEL.try_with(|_| ()).is_ok() {
        return None;
    }
    current_request_usage()
}

/// The route of the admitted request in scope. `None` outside an admitted request, in a
/// process with no usage destination installed, and under [`for_other_model`].
pub fn admitted_route() -> Option<AdmittedRoute> {
    admitted_dispatch().map(|usage| usage.admitted_route())
}

/// The request in scope is being sent to a provider of `source` (see
/// [`RequestUsage::sent_to`]). Does nothing outside an admitted request, nor under
/// [`for_other_model`].
pub fn sent_to(source: inference_providers::ProviderSource) {
    if let Some(usage) = admitted_dispatch() {
        usage.sent_to(record::served_provider_type(source.into()));
    }
}

/// The caps of the route candidate the request in scope is sent to when it goes to a provider
/// of `source`. No caps outside an admitted request, nor under [`for_other_model`]. A cap of 0
/// is no cap: it would fail every attempt.
pub fn attempt_limits(
    source: inference_providers::ProviderSource,
) -> cloud_platform_events::admit::RouteLimits {
    let limits = admitted_route()
        .and_then(|route| route.limits(source))
        .unwrap_or_default();
    cloud_platform_events::admit::RouteLimits {
        max_tokens: limits.max_tokens.filter(|cap| *cap > 0),
        timeout_ms: limits.timeout_ms.filter(|cap| *cap > 0),
    }
}

/// The ticket of the request in scope. `None` outside an admitted request, and in a process
/// with no usage destination installed.
pub fn ticket() -> Option<UsageTicket> {
    current_request_usage().map(UsageTicket)
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
