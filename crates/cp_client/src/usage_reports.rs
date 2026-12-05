//! Forwards a usage report to the platform's `POST /v1/internal/usage` as it was received.

use std::sync::Arc;

use async_trait::async_trait;
use services::usage_sink::{ForwardedAnswer, Unreachable, UsageReportForwarder};

use crate::client::CpClient;

/// The largest answer relayed.
const ANSWER_LIMIT: usize = 64 * 1024;

pub struct UsageReports {
    client: Arc<CpClient>,
}

impl UsageReports {
    pub fn new(client: Arc<CpClient>) -> Self {
        Self { client }
    }
}

#[async_trait]
impl UsageReportForwarder for UsageReports {
    async fn forward(
        &self,
        authorization: &str,
        content_type: Option<&str>,
        body: bytes::Bytes,
    ) -> Result<ForwardedAnswer, Unreachable> {
        self.client
            .forward_raw(
                &["v1", "internal", "usage"],
                authorization,
                content_type,
                body,
                ANSWER_LIMIT,
            )
            .await
            .map(|(status, body)| ForwardedAnswer { status, body })
            .map_err(|_| Unreachable)
    }
}
