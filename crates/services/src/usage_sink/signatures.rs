//! Chat signatures that travel in the usage message of their request.
//!
//! The attestation repository stores a signature for a chat id. With a usage queue
//! installed, [`SignatureQueueRepository`] holds it instead, keyed by (organization, chat
//! id), and the usage record with that chat id as its upstream request id takes it into its
//! message. A route that is still producing a signature when its record is planned holds a
//! ticket ([`expect_signature`]); the record waits for the tickets of its chat, at most
//! [`SIGNATURE_WAIT`], and goes without a signature that is not there by then. A signature
//! that arrives after its record was planned cannot join it and is dropped and counted; one
//! that no record claims within [`PENDING_AGE`] is dropped the next time the outbox is used.
//! A signature is never written to the database from these paths. Only identifiers and
//! hashes are held or counted.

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

/// How long a record waits for the signatures its route is still producing. Below the
/// five-second bound of the routes that record before they respond.
pub const SIGNATURE_WAIT: Duration = Duration::from_secs(4);
pub const METRIC_SIGNATURE_WAIT_TIMEOUT: &str = "cloud_api.usage_sink.signature_wait_timeout";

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
        *state
            .expected
            .entry((organization_id, chat_id.to_string()))
            .or_insert(0) += 1;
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

    /// Waits until no signature is expected for `chat_id`, at most `cap`. `true` when the cap
    /// ended the wait.
    pub(super) async fn wait_ready(
        &self,
        organization_id: Uuid,
        chat_id: &str,
        cap: Duration,
    ) -> bool {
        let key = (organization_id, chat_id.to_string());
        let deadline = tokio::time::Instant::now() + cap;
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
                return false;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return true;
            }
        }
    }

    /// The signatures waiting for the record of (`organization_id`, `chat_id`); later ones
    /// are stored directly.
    pub(super) fn claim(&self, organization_id: Uuid, chat_id: &str) -> Vec<ChatSignature> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
        state.expected.remove(&key);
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
        taken
    }
}

tokio::task_local! {
    static STORE_DIRECTLY: ();
}

/// Runs `fut` with chat signatures stored directly instead of queued. For a signature whose
/// id no usage record carries (a response signature under an id of its own, or the signature
/// of a response that has no usage to bill).
pub async fn store_signatures_directly<F: std::future::Future>(fut: F) -> F::Output {
    STORE_DIRECTLY.scope((), fut).await
}

/// A signature a route is still producing. The usage record of its chat waits for it
/// (at most [`SIGNATURE_WAIT`]) until the ticket is dropped.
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
        let count = signatures.len() as i64;
        if STORE_DIRECTLY.try_with(|_| ()).is_ok() {
            router
                .metrics
                .record_count(METRIC_SIGNATURE_STORED_DIRECTLY, count, &[]);
            return self
                .inner
                .add_chat_signatures(owner, chat_id, signatures)
                .await;
        }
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
            }
            Queued::Late | Queued::Full => {
                let kind = if matches!(queued, Queued::Late) {
                    "kind:late"
                } else {
                    "kind:full"
                };
                router
                    .metrics
                    .record_count(METRIC_SIGNATURE_DROPPED, count, &[kind]);
                tracing::warn!(
                    organization_id = %owner.organization_id,
                    error_kind = kind,
                    "A chat signature missed its usage message"
                );
            }
        }
        Ok(())
    }

    async fn get_chat_signature(
        &self,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        self.inner.get_chat_signature(chat_id, signing_algo).await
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

/// The signatures to send with the record of `chat_id`: the well-formed ones, at most
/// [`ev::MAX_SIGNATURES`], one per algorithm. An invalid one is dropped and counted by
/// reason; the usage is always sent.
pub(super) fn wire_signatures(
    router: &super::UsageSinkRouter,
    organization_id: Uuid,
    chat_id: &str,
) -> Vec<ev::ChatSignatureV2> {
    let claimed = router.signatures.claim(organization_id, chat_id);
    let mut wire: Vec<ev::ChatSignatureV2> = Vec::new();
    for signature in &claimed {
        let reason = match to_wire(chat_id, signature) {
            Ok(entry)
                if wire
                    .iter()
                    .any(|held| held.signing_algo == entry.signing_algo) =>
            {
                "duplicate"
            }
            Ok(_) if wire.len() >= ev::MAX_SIGNATURES => "limit",
            Ok(entry) => {
                wire.push(entry);
                continue;
            }
            Err(reason) => reason,
        };
        router
            .metrics
            .record_count(METRIC_SIGNATURE_DROPPED, 1, &[&format!("kind:{reason}")]);
        tracing::warn!(
            %organization_id,
            error_kind = reason,
            "A chat signature was not sent with its usage"
        );
    }
    wire
}
