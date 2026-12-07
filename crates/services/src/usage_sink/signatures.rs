//! Chat signatures: written to the platform before the response ends, or carried in the
//! usage message of their request.
//!
//! The attestation repository stores a signature for a chat id. With a usage queue
//! installed, [`SignatureQueueRepository`] first writes it through that repository (the
//! platform's signature API) under a short deadline, so that a client that fetches the
//! signature as soon as the response ends finds it. The write is idempotent: the platform
//! keeps the first signature of a chat id and algorithm and answers a repeat with success.
//! When the write fails or runs out of time, the signature is held instead, keyed by
//! (organization, chat id), and the usage record with that chat id as its upstream request
//! id takes it into its message. A route that is still producing a signature when its
//! record is planned holds a ticket ([`expect_signature`]); the record waits for the
//! tickets of its chat to end (the work holding a ticket is itself bounded, and ending or
//! dropping it ends the wait), and goes without a signature that did not arrive, counting
//! it unless the write went through. A signature that can be neither written nor held (it
//! arrives after its record was planned, or the outbox is full) is dropped and counted as
//! a failed write; one that no record claims within [`PENDING_AGE`] is dropped the next time
//! the outbox is used. A signature is never written to the database from these paths. Only
//! identifiers and hashes are held or counted.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cloud_platform_events as ev;
use uuid::Uuid;

use super::installed;
use crate::attestation::ports::AttestationRepository;
use crate::attestation::{AttestationError, ChatSignature, SignatureKind, SignatureOwner};

pub const METRIC_SIGNATURE_QUEUED: &str = "cloud_api.usage_sink.signature_queued";
pub const METRIC_SIGNATURE_STORED_DIRECTLY: &str = "cloud_api.usage_sink.signature_stored_directly";
pub const METRIC_SIGNATURE_DROPPED: &str = "cloud_api.usage_sink.signature_dropped";

pub const METRIC_SIGNATURE_MISSING: &str = "cloud_api.usage_sink.signature_missing";
/// Seconds spent writing a signature to the platform, labelled by `outcome`.
pub const METRIC_SIGNATURE_WRITE_SECONDS: &str = "cloud_api.usage_sink.signature_write_seconds";
/// One count per signature write: `outcome:ok` (stored by the platform),
/// `outcome:fallback_queue` (held for the usage message, with the `kind` of the failed
/// write) or `outcome:failed` (neither written nor held: alert on this one).
pub const METRIC_SIGNATURE_WRITE_OUTCOME: &str = "cloud_api.usage_sink.signature_write_outcome";

/// How long a queued signature waits for its record.
const PENDING_AGE: Duration = Duration::from_secs(120);
const MAX_PENDING: usize = 2_048;
const MAX_PLANNED: usize = 8_192;

type Key = (Uuid, String);

struct Pending {
    signatures: Vec<ChatSignature>,
    at: Instant,
}

#[derive(Default)]
struct State {
    pending: HashMap<Key, Pending>,
    /// Chats whose record was planned, oldest first.
    planned: HashSet<Key>,
    planned_order: VecDeque<Key>,
    /// Signatures a route is still producing, per chat.
    expected: HashMap<Key, u32>,
    /// Chats a route has said it would sign, until their record claims.
    awaited: HashSet<Key>,
    /// Awaited chats whose signature was written to the platform, so their record does not
    /// count it missing.
    written: HashSet<Key>,
}

#[derive(Default)]
pub(super) struct SignatureOutbox {
    state: std::sync::Mutex<State>,
    changed: tokio::sync::Notify,
}

pub(super) enum Queued {
    Held,
    /// The record was planned already: the signature cannot join it.
    Late,
    /// The outbox is full.
    Full,
}

impl SignatureOutbox {
    /// Holds `signatures` for the record of (`organization_id`, `chat_id`). Returns how
    /// many unclaimed signatures were dropped as too old.
    pub(super) fn queue(
        &self,
        organization_id: Uuid,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
    ) -> (Queued, usize) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        if state.planned.contains(&key) {
            return (Queued::Late, 0);
        }
        let before = state
            .pending
            .values()
            .map(|p| p.signatures.len())
            .sum::<usize>();
        state
            .pending
            .retain(|_, pending| pending.at.elapsed() < PENDING_AGE);
        let after = state
            .pending
            .values()
            .map(|p| p.signatures.len())
            .sum::<usize>();
        let expired = before - after;
        if state.pending.len() >= MAX_PENDING && !state.pending.contains_key(&key) {
            return (Queued::Full, expired);
        }
        let entry = state.pending.entry(key).or_insert_with(|| Pending {
            signatures: Vec::new(),
            at: Instant::now(),
        });
        for signature in signatures {
            // A later signature of the same algorithm replaces the earlier one.
            entry
                .signatures
                .retain(|held| held.signing_algo != signature.signing_algo);
            entry.signatures.push(signature);
        }
        drop(state);
        self.changed.notify_waiters();
        (Queued::Held, expired)
    }

    /// Notes that a route is producing a signature for `chat_id`.
    pub(super) fn expect(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        state.awaited.insert(key.clone());
        *state.expected.entry(key).or_insert(0) += 1;
    }

    /// Notes that the signature of `chat_id` was written to the platform, so the record
    /// does not count it missing. The expectation itself ends when its ticket does.
    pub(super) fn written(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        if state.awaited.contains(&key) {
            state.written.insert(key);
        }
    }

    /// Notes that a signature for `chat_id` is stored or will not come. Nothing happens for
    /// a chat whose record already took its signatures.
    pub(super) fn settle(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        if let Some(count) = state.expected.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                state.expected.remove(&key);
            }
        }
        drop(state);
        self.changed.notify_waiters();
    }

    /// Whether a route has announced a signature for `chat_id` and its record has not
    /// claimed it yet: the signature is being produced, or was and the record is still to
    /// leave. A route does not wait for the record in either case.
    pub(super) fn is_signing(&self, organization_id: Uuid, chat_id: &str) -> bool {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        state.expected.contains_key(&key) || state.awaited.contains(&key)
    }

    /// Waits until no signature is expected for `chat_id`.
    pub(super) async fn wait_ready(&self, organization_id: Uuid, chat_id: &str) {
        let key = (organization_id, chat_id.to_string());
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let waiting = self
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .expected
                .contains_key(&key);
            if !waiting {
                return;
            }
            notified.await;
        }
    }

    /// The signatures waiting for the record of (`organization_id`, `chat_id`); later ones
    /// are stored directly.
    pub(super) fn claim(&self, organization_id: Uuid, chat_id: &str) -> (Vec<ChatSignature>, bool) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        state.expected.remove(&key);
        let written = state.written.remove(&key);
        let awaited = state.awaited.remove(&key) && !written;
        let taken = state
            .pending
            .remove(&key)
            .map(|pending| pending.signatures)
            .unwrap_or_default();
        if state.planned.insert(key.clone()) {
            state.planned_order.push_back(key);
            if state.planned_order.len() > MAX_PLANNED {
                if let Some(oldest) = state.planned_order.pop_front() {
                    state.planned.remove(&oldest);
                }
            }
        }
        (taken, awaited)
    }
}

tokio::task_local! {
    static STORE_DIRECTLY: ();
}

/// Runs `fut` with chat signatures stored through the attestation repository (the platform's
/// signature API) instead of queued. For a signature whose
/// id no usage record carries (a response signature under an id of its own, or the signature
/// of a response that has no usage to bill).
pub async fn store_signatures_directly<F: std::future::Future>(fut: F) -> F::Output {
    STORE_DIRECTLY.scope((), fut).await
}

/// A signature a route is still producing. The usage record of its chat waits for it
/// until the ticket is dropped.
pub struct SignatureTicket {
    organization_id: Uuid,
    chat_id: String,
    armed: bool,
}

impl SignatureTicket {
    /// Ends the wait of the record without waiting for a drop.
    pub fn settle(self) {}

    /// Keeps the expectation open after the ticket goes: for a signature that another part
    /// of the route settles by chat id ([`settle_signature`]).
    pub fn leave_open(mut self) {
        self.armed = false;
    }
}

impl Drop for SignatureTicket {
    fn drop(&mut self) {
        if self.armed {
            settle_signature(self.organization_id, &self.chat_id);
        }
    }
}

/// Tells the usage record of `chat_id` that a signature is on its way. `None` in a process
/// with no usage queue. Take the ticket before the work that produces the signature starts.
pub fn expect_signature(organization_id: Uuid, chat_id: &str) -> Option<SignatureTicket> {
    let router = installed()?;
    router.signatures.expect(organization_id, chat_id);
    Some(SignatureTicket {
        organization_id,
        chat_id: chat_id.to_string(),
        armed: true,
    })
}

/// Ends an expectation left open by [`SignatureTicket::leave_open`].
pub fn settle_signature(organization_id: Uuid, chat_id: &str) {
    if let Some(router) = installed() {
        router.signatures.settle(organization_id, chat_id);
    }
}

/// The attestation repository with signatures queued for the usage message.
pub struct SignatureQueueRepository {
    inner: Arc<dyn AttestationRepository>,
}

impl SignatureQueueRepository {
    pub fn new(inner: Arc<dyn AttestationRepository>) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl AttestationRepository for SignatureQueueRepository {
    async fn add_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signature: ChatSignature,
    ) -> Result<(), AttestationError> {
        self.add_chat_signatures(owner, chat_id, vec![signature])
            .await
    }

    async fn add_chat_signatures(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
    ) -> Result<(), AttestationError> {
        let Some(router) = installed() else {
            // No usage queue (tests): the signature is stored as before.
            return self
                .inner
                .add_chat_signatures(owner, chat_id, signatures)
                .await;
        };
        // The platform stores what it is given and the lookups lowercase the algorithm, so
        // a signature is sent only in the form the usage message would carry it.
        let (kept, dropped) = select(chat_id, &signatures);
        report_dropped(&router, owner.organization_id, &dropped);
        let signatures: Vec<ChatSignature> = kept.into_iter().map(|(held, _)| held).collect();
        if signatures.is_empty() {
            return Ok(());
        }
        let count = signatures.len() as i64;
        if STORE_DIRECTLY.try_with(|_| ()).is_ok() {
            router
                .metrics
                .record_count(METRIC_SIGNATURE_STORED_DIRECTLY, count, &[]);
            // No usage record carries this signature: the write is its only way in.
            let started = Instant::now();
            let result = self
                .inner
                .add_chat_signatures(owner, chat_id, signatures)
                .await;
            let outcome = match &result {
                Ok(()) => "ok",
                Err(_) => "failed",
            };
            record_write(&router, started.elapsed(), outcome, failure_kind(&result));
            return result;
        }
        // The write comes first, so the signature exists when the response ends. The queue
        // is the fallback: the usage message carries it.
        let started = Instant::now();
        let kind = match self
            .inner
            .add_chat_signatures_bounded(owner, chat_id, signatures.clone())
            .await
        {
            Ok(()) => {
                router.signatures.written(owner.organization_id, chat_id);
                record_write(&router, started.elapsed(), "ok", None);
                return Ok(());
            }
            Err(error) => failure_kind_of(&error),
        };
        let write_elapsed = started.elapsed();
        let (queued, expired) = router
            .signatures
            .queue(owner.organization_id, chat_id, signatures);
        if expired > 0 {
            router.metrics.record_count(
                METRIC_SIGNATURE_DROPPED,
                expired as i64,
                &["kind:unclaimed"],
            );
        }
        match queued {
            Queued::Held => {
                router
                    .metrics
                    .record_count(METRIC_SIGNATURE_QUEUED, count, &[]);
                // One count per write, never a log line: an open breaker would repeat it
                // for every request.
                record_write(&router, write_elapsed, "fallback_queue", Some(kind));
            }
            Queued::Late | Queued::Full => {
                let queue_kind = if matches!(queued, Queued::Late) {
                    "kind:late"
                } else {
                    "kind:full"
                };
                router
                    .metrics
                    .record_count(METRIC_SIGNATURE_DROPPED, count, &[queue_kind]);
                record_write(&router, write_elapsed, "failed", Some(kind));
                tracing::error!(
                    organization_id = %owner.organization_id,
                    error_kind = queue_kind,
                    write_error_kind = kind,
                    "A chat signature was neither written nor queued"
                );
            }
        }
        Ok(())
    }

    async fn get_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        self.inner
            .get_chat_signature(owner, chat_id, signing_algo)
            .await
    }
}

/// The reason a signature write failed, as a metric label from a fixed set:
/// `no_credential`, `timeout`, `breaker_open`, `refused` (the platform answered 4xx: a
/// revoked key, another owner's signature) or `server_error` for anything else (a 5xx or
/// a transport failure). The platform client reports these as the error kinds of its
/// `CpError`, with a 4xx answer as `refused`.
pub(super) fn failure_kind_of(error: &AttestationError) -> &'static str {
    match error {
        AttestationError::InternalError(kind) => match kind.as_str() {
            "no_caller_credential" | "no_credential" => "no_credential",
            "timeout" => "timeout",
            "breaker_open" => "breaker_open",
            "refused" => "refused",
            _ => "server_error",
        },
        AttestationError::OwnerConflict => "refused",
        _ => "server_error",
    }
}

fn failure_kind(result: &Result<(), AttestationError>) -> Option<&'static str> {
    result.as_ref().err().map(failure_kind_of)
}

/// Counts one signature write and its duration. `kind` is the reason the write failed,
/// when it did. No id, key or signature goes into a label.
fn record_write(
    router: &super::UsageSinkRouter,
    elapsed: Duration,
    outcome: &str,
    kind: Option<&str>,
) {
    let outcome_tag = format!("outcome:{outcome}");
    router.metrics.record_histogram(
        METRIC_SIGNATURE_WRITE_SECONDS,
        elapsed.as_secs_f64(),
        &[&outcome_tag],
    );
    match kind {
        Some(kind) => router.metrics.record_count(
            METRIC_SIGNATURE_WRITE_OUTCOME,
            1,
            &[&outcome_tag, &format!("kind:{kind}")],
        ),
        None => router
            .metrics
            .record_count(METRIC_SIGNATURE_WRITE_OUTCOME, 1, &[&outcome_tag]),
    }
}

/// The wire form of `signature` for `chat_id`, or the reason it cannot be sent.
fn to_wire(chat_id: &str, signature: &ChatSignature) -> Result<ev::ChatSignatureV2, &'static str> {
    let signing_algo = match signature.signing_algo.to_ascii_lowercase().as_str() {
        "ecdsa" => ev::SigningAlgo::Ecdsa,
        "ed25519" => ev::SigningAlgo::Ed25519,
        _ => return Err("algorithm"),
    };
    let wire = ev::ChatSignatureV2 {
        chat_id: chat_id.to_string(),
        signing_algo,
        signing_address: signature.signing_address.clone(),
        text: signature.text.clone(),
        signature: signature.signature.clone(),
        signature_kind: signature.signature_kind.map(|kind| match kind {
            SignatureKind::ProviderTee => ev::SignatureKind::ProviderTee,
            SignatureKind::Gateway => ev::SignatureKind::Gateway,
        }),
    };
    if wire.is_well_formed() {
        Ok(wire)
    } else {
        Err("malformed")
    }
}

/// The signatures of `chat_id` that may be sent, in the wire form: the well-formed ones, at
/// most [`ev::MAX_SIGNATURES`], the first of each algorithm. Each is paired with the
/// original it came from. Every other one is dropped, and its reason is returned.
fn select(
    chat_id: &str,
    signatures: &[ChatSignature],
) -> (Vec<(ChatSignature, ev::ChatSignatureV2)>, Vec<&'static str>) {
    let mut kept: Vec<(ChatSignature, ev::ChatSignatureV2)> = Vec::new();
    let mut dropped = Vec::new();
    for signature in signatures {
        let reason = match to_wire(chat_id, signature) {
            Ok(entry)
                if kept
                    .iter()
                    .any(|(_, held)| held.signing_algo == entry.signing_algo) =>
            {
                "duplicate"
            }
            Ok(_) if kept.len() >= ev::MAX_SIGNATURES => "limit",
            Ok(entry) => {
                // The algorithm is stored in the form the lookups use.
                let mut normalized = signature.clone();
                normalized.signing_algo = signature.signing_algo.to_ascii_lowercase();
                kept.push((normalized, entry));
                continue;
            }
            Err(reason) => reason,
        };
        dropped.push(reason);
    }
    (kept, dropped)
}

/// Counts each dropped signature by reason. No value goes into a label or a log line.
fn report_dropped(router: &super::UsageSinkRouter, organization_id: Uuid, dropped: &[&str]) {
    for reason in dropped {
        router
            .metrics
            .record_count(METRIC_SIGNATURE_DROPPED, 1, &[&format!("kind:{reason}")]);
        tracing::warn!(
            %organization_id,
            error_kind = *reason,
            "A chat signature was not sent with its usage"
        );
    }
}

/// The signatures to send with the record of `chat_id`: the well-formed ones, at most
/// [`ev::MAX_SIGNATURES`], one per algorithm. An invalid one is dropped and counted by
/// reason; the usage is always sent.
pub(super) fn wire_signatures(
    router: &super::UsageSinkRouter,
    organization_id: Uuid,
    chat_id: &str,
) -> Vec<ev::ChatSignatureV2> {
    let (claimed, awaited) = router.signatures.claim(organization_id, chat_id);
    if awaited && claimed.is_empty() {
        router
            .metrics
            .record_count(METRIC_SIGNATURE_MISSING, 1, &[]);
        tracing::warn!(%organization_id, "A chat signature did not arrive before its usage was sent");
    }
    let (kept, dropped) = select(chat_id, &claimed);
    report_dropped(router, organization_id, &dropped);
    kept.into_iter().map(|(_, wire)| wire).collect()
}
