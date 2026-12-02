//! Chat signatures that travel in the usage message of their request.
//!
//! The attestation repository stores a signature for a chat id. With a usage queue
//! installed, [`SignatureQueueRepository`] holds it instead, keyed by (organization, chat
//! id), and the usage record with that chat id as its upstream request id takes it into its
//! message. A signature that arrives after its record was planned cannot join it and is
//! stored directly, as before; one that no record claims within [`PENDING_AGE`] is dropped
//! the next time the outbox is used. Only identifiers and hashes are held or counted.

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
}

#[derive(Default)]
pub(super) struct SignatureOutbox {
    state: std::sync::Mutex<State>,
}

pub(super) enum Queued {
    Queued,
    /// The record was planned already, or the outbox is full: store it directly.
    Direct,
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
            return (Queued::Direct, 0);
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
            return (Queued::Direct, expired);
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
        (Queued::Queued, expired)
    }

    /// The signatures waiting for the record of (`organization_id`, `chat_id`); later ones
    /// are stored directly.
    pub(super) fn claim(&self, organization_id: Uuid, chat_id: &str) -> Vec<ChatSignature> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let key = (organization_id, chat_id.to_string());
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
/// id no usage record carries (a response signature under an id of its own).
pub async fn store_signatures_directly<F: std::future::Future>(fut: F) -> F::Output {
    STORE_DIRECTLY.scope((), fut).await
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
        let Some(router) = installed().filter(|_| STORE_DIRECTLY.try_with(|_| ()).is_err()) else {
            return self
                .inner
                .add_chat_signatures(owner, chat_id, signatures)
                .await;
        };
        let count = signatures.len() as i64;
        let (queued, expired) =
            router
                .signatures
                .queue(owner.organization_id, chat_id, signatures.clone());
        if expired > 0 {
            router.metrics.record_count(
                METRIC_SIGNATURE_DROPPED,
                expired as i64,
                &["kind:unclaimed"],
            );
        }
        match queued {
            Queued::Queued => {
                router
                    .metrics
                    .record_count(METRIC_SIGNATURE_QUEUED, count, &[]);
                Ok(())
            }
            Queued::Direct => {
                router
                    .metrics
                    .record_count(METRIC_SIGNATURE_STORED_DIRECTLY, count, &[]);
                self.inner
                    .add_chat_signatures(owner, chat_id, signatures)
                    .await
            }
        }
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
