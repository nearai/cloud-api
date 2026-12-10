//! Chat signatures: written to the platform before the response ends.
//!
//! The attestation repository stores a signature for a chat id. With a usage destination
//! installed, [`SignatureQueueRepository`] writes it through that repository (the platform's
//! signature API) under a short deadline, so that a client that fetches the signature as soon
//! as the response ends finds it. The write is idempotent: the platform keeps the first
//! signature of a chat id and algorithm and answers a repeat with success.
//!
//! A version 3 usage record carries no signature, so a failed write has no message to ride
//! in: it is counted as a failed write (`outcome:failed`, with the `kind` of the failure) and
//! never fails the request. The signatures-topic fallback replaces this.
//!
//! A route that signs its response announces it with a ticket ([`expect_signature`]). From
//! then until the usage of that chat is recorded, the route's deferred usage leaves in the
//! background rather than holding the response
//! ([`super::UsageDeferral::send_unless_signing`]), as it did when the signature rode in the
//! usage message. Only identifiers are held or counted.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cloud_platform_events as ev;
use uuid::Uuid;

use super::installed;
use crate::attestation::ports::AttestationRepository;
use crate::attestation::{
    AttestationError, ChatSignature, SignatureKind, SignatureOwner, SignatureRequest,
};

pub const METRIC_SIGNATURE_STORED_DIRECTLY: &str = "cloud_api.usage_sink.signature_stored_directly";
pub const METRIC_SIGNATURE_DROPPED: &str = "cloud_api.usage_sink.signature_dropped";
/// Seconds spent writing a signature to the platform, labelled by `outcome`.
pub const METRIC_SIGNATURE_WRITE_SECONDS: &str = "cloud_api.usage_sink.signature_write_seconds";
/// One count per signature write: `outcome:ok` (stored by the platform) or `outcome:failed`
/// (not stored, with the `kind` of the failed write: alert on this one).
pub const METRIC_SIGNATURE_WRITE_OUTCOME: &str = "cloud_api.usage_sink.signature_write_outcome";

type Key = (Uuid, String);

/// Most chats announced and not yet recorded that are remembered; the oldest is forgotten.
const MAX_ANNOUNCED: usize = 8_192;

/// Most answered chats whose request and attempt are remembered for their signature write;
/// the oldest is forgotten.
const MAX_SERVED: usize = 65_536;

#[derive(Default)]
struct State {
    /// Signatures routes are still producing, per (organization, chat id).
    expected: HashMap<Key, u32>,
    /// Chats a route announced it would sign, until their usage is recorded.
    announced: HashSet<Key>,
    announced_order: VecDeque<Key>,
    /// The request and attempt each answered chat is billed under, per (organization, chat id).
    served: HashMap<Key, SignatureRequest>,
    served_order: VecDeque<Key>,
}

#[derive(Default)]
pub(super) struct SignatureOutbox {
    state: std::sync::Mutex<State>,
}

impl SignatureOutbox {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Notes that a route is producing a signature for `chat_id`.
    fn expect(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state();
        let key = (organization_id, chat_id.to_string());
        *state.expected.entry(key.clone()).or_insert(0) += 1;
        if state.announced.insert(key.clone()) {
            state.announced_order.push_back(key);
            if state.announced_order.len() > MAX_ANNOUNCED {
                if let Some(oldest) = state.announced_order.pop_front() {
                    state.announced.remove(&oldest);
                }
            }
        }
    }

    /// Notes the request and attempt the provider's answer `chat_id` is billed under.
    pub(super) fn note_served(
        &self,
        organization_id: Uuid,
        chat_id: &str,
        request: SignatureRequest,
    ) {
        let mut state = self.state();
        let key = (organization_id, chat_id.to_string());
        if state.served.insert(key.clone(), request).is_none() {
            state.served_order.push_back(key);
            if state.served_order.len() > MAX_SERVED {
                if let Some(oldest) = state.served_order.pop_front() {
                    state.served.remove(&oldest);
                }
            }
        }
    }

    /// The request and attempt `chat_id` is billed under, when its answer was noted.
    fn served_request(&self, organization_id: Uuid, chat_id: &str) -> Option<SignatureRequest> {
        let state = self.state();
        state
            .served
            .get(&(organization_id, chat_id.to_string()))
            .copied()
    }

    /// Notes that a signature for `chat_id` is stored or will not come.
    fn settle(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state();
        let key = (organization_id, chat_id.to_string());
        if let Some(count) = state.expected.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                state.expected.remove(&key);
            }
        }
    }

    /// Whether a route announced a signature for `chat_id` whose usage is not recorded yet.
    pub(super) fn is_signing(&self, organization_id: Uuid, chat_id: &str) -> bool {
        let state = self.state();
        let key = (organization_id, chat_id.to_string());
        state.expected.contains_key(&key) || state.announced.contains(&key)
    }

    /// The usage of `chat_id` is being recorded: its announcement ends.
    pub(super) fn recorded(&self, organization_id: Uuid, chat_id: &str) {
        let mut state = self.state();
        let key = (organization_id, chat_id.to_string());
        // Its place in the order stays until it is the oldest; forgetting it then is a no-op.
        state.announced.remove(&key);
    }
}

tokio::task_local! {
    static STORE_DIRECTLY: ();
}

/// Runs `fut` with chat signatures stored through the attestation repository with no
/// deadline. For a signature under an id of its own (a response signature), or the signature
/// of a response that has no usage to bill.
pub async fn store_signatures_directly<F: std::future::Future>(fut: F) -> F::Output {
    STORE_DIRECTLY.scope((), fut).await
}

/// A signature a route is still producing. The route's deferred usage does not hold the
/// response for it until the ticket is dropped.
pub struct SignatureTicket {
    organization_id: Uuid,
    chat_id: String,
    armed: bool,
}

impl SignatureTicket {
    /// Ends the expectation without waiting for a drop.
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

/// Notes that a signature for `chat_id` is on its way. `None` in a process with no usage
/// destination. Take the ticket before the work that produces the signature starts.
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

/// The attestation repository with signature writes bounded and counted.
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
            // No usage destination (tests): the signature is stored as before.
            return self
                .inner
                .add_chat_signatures(owner, chat_id, signatures)
                .await;
        };
        // The platform stores what it is given and the lookups lowercase the algorithm, so
        // a signature is sent only well-formed, lowercased, and the first of its algorithm.
        let (kept, dropped) = select(chat_id, &signatures);
        report_dropped(&router, owner.organization_id, &dropped);
        let signatures: Vec<ChatSignature> = kept.into_iter().map(|(held, _)| held).collect();
        if signatures.is_empty() {
            return Ok(());
        }
        let count = signatures.len() as i64;
        let started = Instant::now();
        if STORE_DIRECTLY.try_with(|_| ()).is_ok() {
            router
                .metrics
                .record_count(METRIC_SIGNATURE_STORED_DIRECTLY, count, &[]);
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
        // The write names the request and attempt of the usage event that bills this chat, so
        // the platform can join them. A chat with none noted (a route that is not metered)
        // names neither.
        let request = router
            .signatures
            .served_request(owner.organization_id, chat_id);
        // The write comes first, so the signature exists when the response ends.
        let mut result = self
            .inner
            .add_chat_signatures_bounded(owner, chat_id, signatures.clone(), request)
            .await;
        // One more attempt after a short, jittered pause, for a failure another attempt can
        // cure: not an open breaker, a refusal or a missing credential.
        if matches!(&result, Err(error) if is_retryable(failure_kind_of(error))) {
            let jitter = u64::from(rand::random::<u8>());
            tokio::time::sleep(Duration::from_millis(SIGNATURE_RETRY_PAUSE_MS + jitter)).await;
            result = self
                .inner
                .add_chat_signatures_bounded(owner, chat_id, signatures, request)
                .await;
        }
        let kind = match result {
            Ok(()) => {
                record_write(&router, started.elapsed(), "ok", None);
                return Ok(());
            }
            Err(error) => failure_kind_of(&error),
        };
        // No usage record carries a signature any more: the write was its only way in.
        router
            .metrics
            .record_count(METRIC_SIGNATURE_DROPPED, count, &["kind:no_carry"]);
        record_write(&router, started.elapsed(), "failed", Some(kind));
        tracing::error!(
            organization_id = %owner.organization_id,
            error_kind = "signature_not_written",
            write_error_kind = kind,
            "A chat signature was not written"
        );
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

/// The pause before the one retry of a failed signature write, before up to 255 ms of jitter.
const SIGNATURE_RETRY_PAUSE_MS: u64 = 50;

/// Whether a failed write is worth one more attempt.
fn is_retryable(kind: &str) -> bool {
    !matches!(kind, "breaker_open" | "refused" | "no_credential")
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
