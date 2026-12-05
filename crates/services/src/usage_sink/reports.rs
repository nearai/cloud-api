//! Usage reports from trusted infrastructure (`POST /v1/internal/usage`): the platform prices
//! and records them at ingest, so cloud-api forwards each one as it was received and relays
//! the platform's answer. cloud-api holds no price, namespace or discount logic for them.

use async_trait::async_trait;

/// The platform's answer to a forwarded report: its status and body, unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardedAnswer {
    pub status: u16,
    pub body: bytes::Bytes,
}

/// The platform could not be reached (transport error, timeout, or an answer past the size
/// bound). Carries no detail: the caller answers 503 `usage_unavailable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unreachable;

#[async_trait]
pub trait UsageReportForwarder: Send + Sync {
    /// Sends `body` with the caller's `authorization` header value and `content_type` as they
    /// were received. The credential is never logged.
    async fn forward(
        &self,
        authorization: &str,
        content_type: Option<&str>,
        body: bytes::Bytes,
    ) -> Result<ForwardedAnswer, Unreachable>;
}
