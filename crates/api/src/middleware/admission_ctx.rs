//! The admission of one metered request: the platform's 200 answer to
//! `POST /v1/admission/admit`, kept for the rest of the request.
//!
//! The key middleware builds it from the one admit call it makes and puts it in the request's
//! extensions. Everything the request does after that reads it from here: the identities, the
//! dispatch fields, the estimate, prices, scopes and holder the usage events copy, the route
//! and its catalog version, and the receipt. Nothing in it is request content, and its
//! `Debug` output prints ids only.

use std::fmt;
use std::sync::Arc;

use cp_client::admit::AdmitAllowed;
use uuid::Uuid;

/// What one dispatch attempt ended with, as the dispatch loop reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptOutcome {
    /// The attempt number: the admitted first attempt plus the route candidate's index.
    pub attempt: u16,
    /// Whether the upstream billed the attempt.
    pub billed: bool,
}

/// Receives each finished dispatch attempt of a request. The dispatch loop calls it once per
/// attempt that reached an upstream; the usage producer implements it. The default does
/// nothing.
pub trait AttemptSink: Send + Sync {
    fn attempt_finished(&self, _outcome: AttemptOutcome) {}
}

/// The sink of a request that records nothing.
pub struct NoAttemptSink;

impl AttemptSink for NoAttemptSink {}

/// The admission of the current request.
pub struct RequestAdmission {
    /// The platform's 200 body, as decoded (its route is consistent).
    pub allowed: AdmitAllowed,
    /// The attempt number the admission was made at (`a0`); route candidate `k` is attempt
    /// `a0 + k`.
    pub first_attempt: u16,
    /// The server-minted id of the request.
    pub request_id: Uuid,
    /// Where finished attempts are reported.
    pub sink: Arc<dyn AttemptSink>,
}

impl RequestAdmission {
    /// The admission of a request admitted at attempt `first_attempt`, reporting to no sink.
    pub fn new(allowed: AdmitAllowed, first_attempt: u16, request_id: Uuid) -> Self {
        Self {
            allowed,
            first_attempt,
            request_id,
            sink: Arc::new(NoAttemptSink),
        }
    }
}

impl fmt::Debug for RequestAdmission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestAdmission")
            .field("request_id", &self.request_id)
            .field("org_id", &self.allowed.org_id.0)
            .field("api_key_id", &self.allowed.api_key_id.0)
            .field("first_attempt", &self.first_attempt)
            .field("candidates", &self.allowed.route.len())
            .finish_non_exhaustive()
    }
}
