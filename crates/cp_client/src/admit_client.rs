//! The per-request admission call (`POST /v1/admission/admit`, spec 2.12 "Client rules").
//!
//! One request makes one admit call, which may take several attempts: each attempt has its
//! own deadline, all attempts share one total budget, and every attempt carries the same
//! `request_id` and `attempt` (0). The three numbers come from the runtime configuration's
//! `client` section, so a change takes effect on the next request without a restart; before
//! the first load the bootstrap defaults apply.
//!
//! Only a fault is retried: a connect or TLS error, a timeout, a 5xx whose body carries no
//! contract code, or the coded fault `admission_unavailable` ([`ErrorCode::is_fault`]). Every
//! other coded answer is a decision and is returned at once. The call's breaker counts faults
//! only, so denials never open it. A retry goes out on the pooled client again; whether it
//! reaches another platform replica is decided by the platform's balancer (cloud-api has one
//! admit endpoint).
//!
//! Call budget: one admit call per request, plus at most one extra call when every attempt
//! faulted. The extra call is [`AdmitClient::admit_again`]: a single attempt with its own
//! deadline (`admit_repeat_timeout`; it runs after the caller has been answered, so the
//! request's admission budget does not bound it), made with the same request id, incarnation and key, so the platform
//! answers a reservation it already holds as a duplicate with its grant; the request then
//! ends without usage, which frees the hold. It is not retried and the breaker does not
//! count its outcome.
//!
//! The body is built from the events crate's [`AdmitRequest`]: ids, the caller's credential,
//! the product, the model name as written, byte and token counts. Never any request content
//! beyond the model name. The credential travels only in the body; the call itself carries
//! cloud-api's service credential. Neither is logged: logs and metrics carry only error kinds.

use std::sync::Arc;
use std::time::Duration;

use reqwest::StatusCode;
use tokio::time::Instant;
use uuid::Uuid;

use crate::admit::{
    is_incarnation, AdmitAllowed, AdmitDenied, AdmitRequest, Capabilities, Id, Product, ADMIT_PATH,
};
use crate::client::{CallType, CpClient, CpError, CpResponse, Credential};
use crate::runtime_config::ClientTunables;

/// What one request asks admission for.
pub struct AdmitCall<'a> {
    /// The server-minted id of the request.
    pub request_id: Uuid,
    /// The caller's own key, as presented.
    pub key_credential: &'a str,
    pub product: Product,
    /// The model as the caller named it.
    pub model: &'a str,
    /// The request body's length in bytes.
    pub input_bytes: u64,
    /// The output cap the caller asked for.
    pub max_tokens: Option<u32>,
    /// The tokens the request needs from the model's context window, estimated from the body;
    /// admission decides the long-context limit with it.
    pub input_tokens_est: Option<u64>,
}

/// A decision the platform made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// 200: `allow` or `degraded_allow`, with a usable route.
    Allowed {
        allowed: Box<AdmitAllowed>,
        contract_version: Option<u32>,
        /// Whether the request may be served from a long-context tier ([`AdmitExtras`]).
        long_context_allowed: bool,
    },
    /// A coded denial other than `admission_unavailable`, with the status it came with.
    Denied {
        denial: Box<AdmitDenied>,
        status: StatusCode,
    },
}

/// Fields of the 200 body that cloud-api reads next to [`AdmitAllowed`] and that the events
/// crate does not define. They are decoded from the same body by a second, separate pass,
/// so `AdmitAllowed` (with its own route decoding) is not wrapped or flattened.
#[derive(serde::Deserialize)]
struct AdmitExtras {
    /// Whether the platform lets this request be served from a long-context tier of the
    /// model: `false` when the organization's long-context limit rules it out. It decides
    /// the request's policy, so the pool drops the long-context tier before routing. Absent
    /// or `null` means `true` (no restriction): a platform that does not send the field, before
    /// a rollout or after a rollback, must not shut every organization out of that tier.
    #[serde(default)]
    long_context_allowed: Option<bool>,
}

/// Why no decision is available. Never carries anything from the request or the answer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdmitError {
    /// The request breaks the contract's limits; nothing was sent.
    #[error("admit request is outside the contract")]
    InvalidRequest,
    /// Every attempt faulted, or the budget ran out. `last_fault` is the last fault of a call
    /// that was sent, or `breaker_open` when the breaker refused every attempt.
    #[error("admission unavailable")]
    Unavailable { last_fault: &'static str },
    /// An answer that is not a fault but cannot be used (an undecodable 200 or denial, an
    /// echo of another request id, an inconsistent route). Not retried. `grant` is the 200
    /// body when it decoded for this request but its route is unusable: the platform may hold
    /// a reservation for it.
    #[error("admission answer unusable")]
    Unusable {
        kind: &'static str,
        grant: Option<Box<AdmitAllowed>>,
    },
}

impl AdmitError {
    /// A fixed label for logs and metrics.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::Unavailable { last_fault } => last_fault,
            Self::Unusable { kind, .. } => kind,
        }
    }
}

/// Where the attempt tunables are read from on every call.
pub type TunablesSource = Arc<dyn Fn() -> ClientTunables + Send + Sync>;

pub struct AdmitClient {
    client: Arc<CpClient>,
    tunables: TunablesSource,
    incarnation: String,
}

/// The result of one attempt.
enum Attempt {
    Decided(AdmitOutcome),
    Fault(&'static str),
    Unusable(&'static str, Option<Box<AdmitAllowed>>),
}

impl AdmitClient {
    /// `incarnation` identifies this process start; it is the same on every call.
    pub fn new(client: Arc<CpClient>, tunables: TunablesSource, incarnation: String) -> Self {
        Self {
            client,
            tunables,
            incarnation,
        }
    }

    /// The incarnation of this process start, `<instance_id>:<boot_uuid>`: the instance id
    /// when one is configured and has the contract's shape, else `cloud-api`.
    pub fn new_incarnation(instance_id: Option<&str>) -> String {
        let boot = Uuid::new_v4();
        instance_id
            .map(|id| format!("{}:{boot}", id.trim()))
            .filter(|incarnation| is_incarnation(incarnation))
            .unwrap_or_else(|| format!("cloud-api:{boot}"))
    }

    /// Asks admission once for `call`, retrying faults within the budget.
    pub async fn admit(&self, call: &AdmitCall<'_>) -> Result<AdmitOutcome, AdmitError> {
        self.admit_within(call, false).await
    }

    /// One more call for a request whose answer was lost: a single attempt with the repeat
    /// deadline, no retry, outside the breaker (its outcome is not counted).
    pub async fn admit_again(&self, call: &AdmitCall<'_>) -> Result<AdmitOutcome, AdmitError> {
        self.admit_within(call, true).await
    }

    async fn admit_within(
        &self,
        call: &AdmitCall<'_>,
        again: bool,
    ) -> Result<AdmitOutcome, AdmitError> {
        let request = AdmitRequest {
            request_id: Id(call.request_id),
            attempt: 0,
            incarnation: self.incarnation.clone(),
            key_credential: call.key_credential.to_owned(),
            product: call.product,
            model: call.model.to_owned(),
            input_bytes: call.input_bytes,
            max_tokens: call.max_tokens,
            holder_hint: None,
            input_tokens_est: call.input_tokens_est,
            capabilities: Capabilities::default(),
        };
        // The contract's own limits (model and credential length, incarnation, body size):
        // a request the platform would refuse is refused here, without a call.
        if !request.is_valid() {
            return Err(AdmitError::InvalidRequest);
        }
        let body = serde_json::to_value(&request).map_err(|_| AdmitError::InvalidRequest)?;

        let tunables = (self.tunables)();
        if again {
            let deadline = tunables.admit_repeat_timeout;
            return match self.attempt(&body, call.request_id, deadline, true).await {
                Attempt::Decided(outcome) => Ok(outcome),
                Attempt::Unusable(kind, grant) => Err(AdmitError::Unusable { kind, grant }),
                Attempt::Fault(last_fault) => Err(AdmitError::Unavailable { last_fault }),
            };
        }
        let budget_end = Instant::now() + tunables.admit_total_budget;
        let mut last_fault = "budget";
        for _ in 0..tunables.admit_attempts.max(1) {
            let remaining = budget_end.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let deadline = tunables.admit_attempt_timeout.min(remaining);
            match self.attempt(&body, call.request_id, deadline, false).await {
                Attempt::Decided(outcome) => return Ok(outcome),
                Attempt::Unusable(kind, grant) => return Err(AdmitError::Unusable { kind, grant }),
                // An attempt the open breaker refused sent nothing: it must not hide the
                // fault of an earlier one that did go out.
                Attempt::Fault("breaker_open") if last_fault != "budget" => {}
                Attempt::Fault(kind) => last_fault = kind,
            }
        }
        Err(AdmitError::Unavailable { last_fault })
    }

    async fn attempt(
        &self,
        body: &serde_json::Value,
        request_id: Uuid,
        deadline: Duration,
        outside_breaker: bool,
    ) -> Attempt {
        let segments: Vec<&str> = ADMIT_PATH.trim_start_matches('/').split('/').collect();
        let call = async {
            if outside_breaker {
                self.client
                    .send_contract_outside_breaker(
                        CallType::Admit,
                        &segments,
                        Credential::Service,
                        body,
                        deadline,
                        &is_fault,
                    )
                    .await
            } else {
                self.client
                    .send_contract(
                        CallType::Admit,
                        &segments,
                        Credential::Service,
                        body,
                        deadline,
                        &is_fault,
                    )
                    .await
            }
        };
        let response = match tokio::time::timeout(deadline, call).await {
            Err(_) => return Attempt::Fault(CpError::Timeout.kind()),
            Ok(Err(error)) => return Attempt::Fault(error.kind()),
            Ok(Ok(response)) => response,
        };
        classify(&response, request_id)
    }
}

/// Whether an answer is a fault: a coded `admission_unavailable`, or a 5xx without a contract
/// code.
fn is_fault(response: &CpResponse) -> bool {
    match response.json::<AdmitDenied>() {
        Ok(denial) if response.status != StatusCode::OK => denial.code.is_fault(),
        _ => response.status.is_server_error(),
    }
}

fn classify(response: &CpResponse, request_id: Uuid) -> Attempt {
    if response.status == StatusCode::OK {
        let Ok(allowed) = response.json::<AdmitAllowed>() else {
            return Attempt::Unusable("decode", None);
        };
        if allowed.request_id != Id(request_id) {
            return Attempt::Unusable("request_id_mismatch", None);
        }
        // The body is valid only with a non-empty route whose prices exist and that does not
        // mix attested and non-attested candidates (spec 2.12).
        if !allowed.route_is_consistent() {
            return Attempt::Unusable("inconsistent_route", Some(Box::new(allowed)));
        }
        // A field of the wrong type is not read as absent: the answer is unusable and its
        // grant is released.
        let Ok(extras) = response.json::<AdmitExtras>() else {
            return Attempt::Unusable("decode", Some(Box::new(allowed)));
        };
        return Attempt::Decided(AdmitOutcome::Allowed {
            allowed: Box::new(allowed),
            contract_version: response.contract_version,
            long_context_allowed: extras.long_context_allowed.unwrap_or(true),
        });
    }
    match response.json::<AdmitDenied>() {
        Ok(denial) if denial.code.is_fault() => Attempt::Fault("admission_unavailable"),
        Ok(denial) => Attempt::Decided(AdmitOutcome::Denied {
            denial: Box::new(denial),
            status: response.status,
        }),
        Err(_) if response.status.is_server_error() => Attempt::Fault("status"),
        // A 4xx this build cannot read (for example a code it does not know) is never
        // retried: only faults are.
        Err(_) => Attempt::Unusable("decode", None),
    }
}

/// The denial's own retry hint, in whole seconds rounded up.
pub fn retry_after_secs(denial: &AdmitDenied) -> Option<u64> {
    denial.retry_after_ms.map(|ms| ms.div_ceil(1000).max(1))
}

#[cfg(test)]
#[path = "admit_client_tests.rs"]
mod tests;
