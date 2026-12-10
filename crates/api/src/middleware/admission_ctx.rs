//! The admission of one metered request: the platform's 200 answer to
//! `POST /v1/admission/admit`, kept for the rest of the request.
//!
//! The key middleware builds it from the one admit call it makes and puts it in the request's
//! extensions. Everything the request does after that reads it from here: the identities, the
//! dispatch fields, the estimate, prices, scopes and holder the usage records copy, the route
//! and its catalog version, and the receipt. Nothing in it is request content, and its
//! `Debug` output prints ids only.

use std::fmt;
use std::sync::Arc;

use cp_client::admit::{AdmitAllowed, Product};
use uuid::Uuid;

pub use services::usage_sink::{AttemptOutcome, AttemptSink, NoAttemptSink};

/// The admission of the current request.
pub struct RequestAdmission {
    /// The platform's 200 body, as decoded (its route is consistent).
    pub allowed: AdmitAllowed,
    /// The attempt number the admission was made at (`a0`); route candidate `k` is attempt
    /// `a0 + k`.
    pub first_attempt: u16,
    /// The server-minted id of the request.
    pub request_id: Uuid,
    /// Where finished attempts are reported: the request's usage, when a usage destination
    /// is installed.
    pub sink: Arc<dyn AttemptSink>,
    /// The request's usage, which builds and publishes its records; `None` in a process with
    /// no usage destination.
    pub usage: Option<Arc<services::usage_sink::RequestUsage>>,
    /// Whether the request asked for a streamed response.
    pub streams: bool,
    /// Whether the route's dispatch reports when its provider request goes out (chat, text,
    /// image generation, image edit, audio transcription and System One; embeddings, rerank
    /// and score never mark dispatch). A client that leaves one of these before that point stops the
    /// request: the provider has charged nothing.
    pub reports_dispatch: bool,
}

impl RequestAdmission {
    /// The admission of a request admitted at attempt `first_attempt` as `product`, with the
    /// input-token estimate it was admitted with (what a cancelled request that measured
    /// nothing is billed). Its attempts report to the request's usage.
    pub fn new(
        allowed: AdmitAllowed,
        first_attempt: u16,
        request_id: Uuid,
        product: Product,
        input_tokens_est: u64,
        streams: bool,
        reports_dispatch: bool,
    ) -> Self {
        let usage = services::usage_sink::request_usage(services::usage_sink::AdmissionFacts {
            request_id,
            first_attempt,
            product,
            input_tokens_est,
            allowed: allowed.clone(),
        });
        let sink: Arc<dyn AttemptSink> = match &usage {
            Some(usage) => usage.clone(),
            None => Arc::new(NoAttemptSink),
        };
        Self {
            allowed,
            first_attempt,
            request_id,
            sink,
            usage,
            streams,
            reports_dispatch,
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
