//! Per-index client verification, verbatim-capability resolution and pre-warm.

use super::fleet::Fleet;
use super::headers_errors::completion_error_kind;
use super::response_supports_verbatim_request;
use crate::{BackendVerifyError, CompletionError};
use reqwest::{header::HeaderValue, Client};
use std::sync::Arc;
use std::time::Duration;

/// Client-construction + attestation helpers, owned by Fleet (it holds
/// the config, clients, TLS roots, fingerprint state, and verifier). Moved off
/// Provider in step 4b; the provider's remaining methods call these via
/// `self.fleet.*` until they move in 4c.
impl Fleet {
    /// Block all TLS connections (attestation failed). Only blocks from
    /// Bootstrap — doesn't override an existing Pinned set.
    pub(super) fn block_connections(&self) {
        self.fingerprint_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .block();
    }

    /// Number of verified fingerprints currently pinned.
    pub(super) fn pinned_fingerprint_count(&self) -> usize {
        self.fingerprint_state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pinned_count()
    }

    /// Whether a CompletionError is a connection/transport failure (vs an
    /// HTTP-level error from the backend).
    pub(super) fn is_connection_error(err: &CompletionError) -> bool {
        match err {
            CompletionError::CompletionError(msg) => {
                msg.contains("error sending request")
                    || msg.contains("connection closed")
                    || msg.contains("connection reset")
                    || msg.contains("broken pipe")
                    || msg.contains("does not match any attested fingerprint")
                    || msg.contains("TLS connections blocked")
            }
            _ => false,
        }
    }

    /// True for errors that guarantee the upstream never received the HTTP
    /// request (connect failure or SPKI-fingerprint mismatch before TLS
    /// handshake completed). Safe to clear and retry once for E2EE v4.
    pub(super) fn is_v4_pre_execution_connect_error(err: &CompletionError) -> bool {
        match err {
            CompletionError::CompletionError(msg) => {
                msg.contains("does not match any attested fingerprint")
                    || msg.contains("TLS connections blocked")
                    || msg.contains("tcp connect error")
                    || msg.contains("Connection refused")
            }
            _ => false,
        }
    }

    /// Clear an index's client so it is re-verified on next use (called on a
    /// connection error — a stale H2 connection must not be reused unverified).
    pub(super) fn clear_index(&self, index: usize) {
        *self.index_clients[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.clear_index_verbatim(index);
    }

    fn models_url_for(&self, index: Option<usize>) -> String {
        index
            .and_then(|i| self.rotation_url(i as u64, "/v1/models"))
            .unwrap_or_else(|| format!("{}/v1/models", self.config.base_url))
    }

    /// Record verbatim-forwarding capability observed on an inference response.
    ///
    /// A response carrying `X-NearAI-Verbatim-Request: 1` always records
    /// `Supported`. Absent headers only record `Legacy` on successful (`2xx`)
    /// responses so headerless errors from a front proxy (such as `429` or
    /// `503`) cannot downgrade a verified `Supported` backend.
    pub(super) fn observe_index_inference_response(
        &self,
        index: usize,
        response: &reqwest::Response,
    ) {
        if response_supports_verbatim_request(response) {
            self.observe_index_verbatim(index, true);
        } else if response.status().is_success() {
            self.observe_index_verbatim(index, false);
        }
    }

    pub(super) fn observe_fallback_inference_response(&self, response: &reqwest::Response) {
        if response_supports_verbatim_request(response) {
            self.observe_fallback_verbatim(true);
        } else if response.status().is_success() {
            self.observe_fallback_verbatim(false);
        }
    }

    /// Resolve whether `target` supports verbatim request forwarding before
    /// sending a chat request. The per-response observation (refreshed by every
    /// chat response) takes precedence over the snapshot taken at verification
    /// time, so a backend whose proxy was upgraded or rolled back in place is
    /// followed without clearing its client. The snapshot is used only while the
    /// observed state is `Unknown`. When capability is `Unknown` (for example on the
    /// fallback client after an inline verification failure or during
    /// channel-binding backoff) and `has_raw_body` is true, probe `GET /v1/models`
    /// once on `target.client` so an upgraded backend receives verbatim bytes
    /// rather than serialized JSON + `X-Request-Hash`.
    pub(super) async fn resolve_verbatim_for_attempt(
        &self,
        index: Option<usize>,
        target: &crate::VerifiedBackendClient,
        has_raw_body: bool,
    ) -> bool {
        let observed = match index {
            Some(i) => self.index_verbatim(i),
            None => self.fallback_verbatim_support(),
        };
        let state = match observed {
            crate::VerbatimRequestSupport::Unknown => target.verbatim_request,
            known => known,
        };
        match state {
            crate::VerbatimRequestSupport::Supported => return true,
            crate::VerbatimRequestSupport::Legacy => return false,
            crate::VerbatimRequestSupport::Unknown => {}
        }
        if !has_raw_body {
            return false;
        }
        // Only probe a concrete backend (specific rotation index or single
        // non-rotation backend), never a multi-backend canonical URL.
        if index.is_none() && self.rotation_url(0, "").is_some() {
            return false;
        }
        let Ok(headers) = self.build_headers() else {
            return false;
        };
        let probe_url = self.models_url_for(index);
        let probe_timeout = Duration::from_secs(2).min(self.config.control_timeout());
        if let Ok(resp) = target
            .client
            .get(&probe_url)
            .headers(headers)
            .timeout(probe_timeout)
            .send()
            .await
        {
            if resp.status().is_success() {
                let supported = response_supports_verbatim_request(&resp);
                // `/v1/models` may be answered by a front proxy that never sets
                // the header, so it is only a hint. Return the resulting
                // observed state: an inference response observed concurrently
                // must not be contradicted by the probe.
                let observed = match index {
                    Some(i) => {
                        self.observe_index_verbatim_hint(i, supported);
                        self.index_verbatim(i)
                    }
                    None => {
                        self.observe_fallback_verbatim_hint(supported);
                        self.fallback_verbatim_support()
                    }
                };
                return observed.is_supported();
            }
        }
        false
    }

    /// Build base HTTP request headers (Content-Type + bearer auth).
    pub(super) fn build_headers(&self) -> Result<reqwest::header::HeaderMap, String> {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("Content-Type", HeaderValue::from_static("application/json"));

        if let Some(ref api_key) = self.config.api_key {
            let auth_value = format!("Bearer {api_key}");
            let header_value = HeaderValue::from_str(&auth_value)
                .map_err(|e| format!("Invalid API key format: {e}"))?;
            headers.insert("Authorization", header_value);
        }

        Ok(headers)
    }

    /// Maximum inline-verification retries when creating a verified index client.
    pub(super) const INLINE_VERIFY_RETRIES: usize = 2;

    /// How long an index is not verified again after inline verification
    /// failed the TLS channel-binding check (a non-retryable failure). Bounds
    /// the attestation load during a certificate-renewal skew, when every
    /// request to the index would otherwise trigger a new attestation.
    pub(super) const CHANNEL_BINDING_BACKOFF: Duration = Duration::from_secs(30);

    /// Time left before `index` may be verified again after a channel-binding
    /// failure, if any.
    fn channel_binding_backoff_remaining(&self, index: usize) -> Option<Duration> {
        let failed_at = (*self.channel_binding_failed_at[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner()))?;
        Self::CHANNEL_BINDING_BACKOFF
            .checked_sub(failed_at.elapsed())
            .filter(|remaining| !remaining.is_zero())
    }

    /// Spawn background tasks to pre-warm the per-index clients for the live
    /// backend indices (`0..rotation_count()`). No-op without a verifier or
    /// before any fingerprint is pinned (Bootstrap/Blocked) — every task would
    /// otherwise fail the security guard and log noise.
    pub(super) fn pre_warm(self: Arc<Self>) {
        if self.backend_verifier.is_none() {
            return;
        }
        if self.pinned_fingerprint_count() == 0 {
            tracing::debug!(
                "Pre-warm skipped: no fingerprints pinned (Bootstrap or Blocked state)"
            );
            return;
        }
        let count = self.rotation_count();
        if count == 0 {
            tracing::debug!("Pre-warm skipped: rotation count is 0 (no backend count yet)");
            return;
        }
        tracing::info!(num_indices = count, "Pre-warming per-index clients");
        for index in 0..count {
            let fleet = self.clone();
            tokio::spawn(async move {
                match fleet.get_or_verify_index_client(index).await {
                    Ok(_) => tracing::debug!(index, "Index pre-warm complete"),
                    Err(e) => tracing::warn!(
                        index,
                        error_kind = completion_error_kind(&e),
                        "Index pre-warm failed; will retry inline on first use"
                    ),
                }
            });
        }
    }

    /// The URL an index client is verified against: the index's rotation SNI,
    /// or the canonical base URL when rotation parts are missing.
    fn index_verify_url(&self, index: usize) -> String {
        match self.rotation_url(index as u64, "") {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => self.config.base_url.clone(),
        }
    }

    /// Open and verify a new connection to backend `index`, through the same
    /// verifier as the pooled index client. The client is returned to the
    /// caller only: it is never stored in `index_clients`. It takes no
    /// `verification_semaphore` permit (live requests need them) and does not
    /// start a channel-binding backoff, but it respects one that is active.
    pub(super) async fn verify_new_index_client(
        &self,
        index: usize,
    ) -> Result<Client, CompletionError> {
        if index >= self.index_clients.len() {
            return Err(CompletionError::InvalidResponse(
                "backend index out of range".to_string(),
            ));
        }
        if self.channel_binding_backoff_remaining(index).is_some() {
            return Err(CompletionError::CompletionError(
                "backend index is in channel-binding backoff".to_string(),
            ));
        }
        let verifier = self.backend_verifier.as_ref().ok_or_else(|| {
            CompletionError::InvalidResponse("no backend verifier configured".to_string())
        })?;
        verifier
            .create_verified_client_with_capabilities(&self.index_verify_url(index))
            .await
            .map(|verified| verified.client)
            .map_err(|e| CompletionError::CompletionError(e.to_string()))
    }

    /// Get the client for a backend index, creating + verifying it inline if
    /// needed. Verification targets the index's rotation SNI
    /// (`<canonical>-i<index>.<base>`) so the pinned H2 connection lands on
    /// backend `index`. Bounded by `verification_semaphore`; on exhausted
    /// retries falls back to `fallback_client` only once a fingerprint is
    /// pinned (else fails closed). A TLS channel-binding failure is not
    /// retried, and the index is not verified again for
    /// `CHANNEL_BINDING_BACKOFF`.
    pub(super) async fn get_or_verify_index_client(
        &self,
        index: usize,
    ) -> Result<crate::VerifiedBackendClient, CompletionError> {
        // Defensive bound. By construction every caller derives `index` from
        // `select_index`/`fallback_indices_for` (both bounded by `rotation_count()`
        // ≤ `MAX_FANOUT` = `index_clients.len()`) or from a `signature_rotation`
        // pin that was recorded under the same bound — so this never trips
        // today. Guard anyway rather than index-panic: this is attestation
        // hot-path code and a future caller mustn't be able to crash the worker.
        if index >= self.index_clients.len() {
            return Err(CompletionError::CompletionError(format!(
                "backend index {index} out of range (max {})",
                self.index_clients.len()
            )));
        }
        // Fast path: index already has a verified client + capability snapshot.
        {
            let guard = self.index_clients[index]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref verified) = *guard {
                return Ok(verified.clone());
            }
        }

        // Slow path: inline verification.
        let verifier = match self.backend_verifier.as_ref() {
            Some(v) => v,
            None => {
                return Err(CompletionError::CompletionError(
                    "No backend verifier configured for lazy index creation".to_string(),
                ));
            }
        };

        if let Some(remaining) = self.channel_binding_backoff_remaining(index) {
            return self.channel_binding_backoff(index, remaining);
        }

        // Bound concurrent inline verifications (thundering-herd guard). The
        // permit is held for the whole retry loop; the first success fills the
        // index slot and subsequent waiters take the fast path after re-checking.
        let _permit = self
            .verification_semaphore
            .acquire()
            .await
            .expect("verification semaphore should never be closed");

        // Re-check after acquiring the permit.
        {
            let guard = self.index_clients[index]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref verified) = *guard {
                return Ok(verified.clone());
            }
        }
        // A concurrent verification of this index may have just failed the
        // channel-binding check while this task waited for the permit.
        if let Some(remaining) = self.channel_binding_backoff_remaining(index) {
            return self.channel_binding_backoff(index, remaining);
        }

        // Verify against the index's rotation SNI so the pinned connection lands
        // on backend `index`. If rotation parts are missing (non-rotation URL),
        // fall back to the canonical base_url — but in that mode callers reach
        // the canonical path and don't request index clients on the hot path.
        //
        // Trim the trailing slash: `rotation_url(index, "")` yields
        // `https://<canonical>-i<index>.<base>/`, and `create_verified_client`
        // appends the probe path as `{base_url}/v1/...`. Without the trim that
        // becomes `//v1/models`, which model-proxy's nginx sidecar does not
        // match — every index client would fail verification in production
        // (localhost tests can't catch this, as they disable rotation). The
        // canonical base_url has no trailing slash by convention.
        let verify_url = self.index_verify_url(index);

        let mut last_err = None;
        let mut attempts = 0;
        for _attempt in 0..=Self::INLINE_VERIFY_RETRIES {
            attempts += 1;
            match verifier
                .create_verified_client_with_capabilities(&verify_url)
                .await
            {
                Ok(verified) => {
                    if verified.verbatim_request != crate::VerbatimRequestSupport::Unknown {
                        // The snapshot may come from a `/v1/models` probe (fast
                        // path), so it is treated as a hint.
                        self.observe_index_verbatim_hint(
                            index,
                            verified.supports_verbatim_request(),
                        );
                    }
                    let mut guard = self.index_clients[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(ref existing) = *guard {
                        return Ok(existing.clone());
                    }
                    *guard = Some(verified.clone());
                    *self.channel_binding_failed_at[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = None;
                    return Ok(verified);
                }
                Err(e) => {
                    let guard = self.index_clients[index]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(ref existing) = *guard {
                        return Ok(existing.clone());
                    }
                    drop(guard);
                    if matches!(e, BackendVerifyError::ChannelBinding(_)) {
                        // The report and the certificate came from the same
                        // connection: another attempt reaches the same backend
                        // and fails the same way, at the cost of a new
                        // attestation.
                        *self.channel_binding_failed_at[index]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(tokio::time::Instant::now());
                        tracing::warn!(
                            index,
                            error_kind = "channel_binding",
                            backoff_secs = Self::CHANNEL_BINDING_BACKOFF.as_secs(),
                            "Inline backend verification failed the TLS channel binding check; not retrying"
                        );
                        last_err = Some(e);
                        break;
                    }
                    tracing::warn!(
                        index,
                        error_kind = "backend_verification_failed",
                        "Inline backend verification failed, retrying"
                    );
                    last_err = Some(e);
                }
            }
        }

        // Retries exhausted, or a non-retryable failure. Fall back to the
        // non-pinned client ONLY if a fingerprint is already pinned (its
        // verifier still rejects unknown SPKIs); in Bootstrap, fail closed to
        // avoid unauthenticated connections.
        let error_kind = match &last_err {
            Some(BackendVerifyError::ChannelBinding(_)) => "channel_binding",
            Some(BackendVerifyError::Other(_)) => "backend_verification_failed",
            None => "unknown",
        };
        let err_msg = format!(
            "Inline backend verification failed after {attempts} attempt(s): {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        );
        if self.pinned_fingerprint_count() > 0 {
            tracing::warn!(
                index,
                attempts,
                error_kind,
                "Inline backend verification failed; serving with fallback client"
            );
            Ok(crate::VerifiedBackendClient {
                client: self.fallback_client.clone(),
                verbatim_request: self.index_verbatim(index),
            })
        } else {
            tracing::warn!(
                index,
                attempts,
                error_kind,
                "Inline backend verification failed in Bootstrap state; \
                 refusing fallback to prevent unauthenticated connections"
            );
            Err(CompletionError::CompletionError(err_msg))
        }
    }

    /// `get_or_verify_index_client` for an index that is backing off after a
    /// channel-binding failure: no verification, straight to the same fallback
    /// decision. Logged at debug level; the failure itself was logged once.
    fn channel_binding_backoff(
        &self,
        index: usize,
        remaining: Duration,
    ) -> Result<crate::VerifiedBackendClient, CompletionError> {
        let err_msg = format!(
            "Inline backend verification of index {index} failed the TLS channel binding check; \
             not verifying it again for {}s",
            remaining.as_secs().max(1)
        );
        if self.pinned_fingerprint_count() > 0 {
            tracing::debug!(
                index,
                error_kind = "channel_binding_backoff",
                "Serving with fallback client"
            );
            Ok(crate::VerifiedBackendClient {
                client: self.fallback_client.clone(),
                verbatim_request: self.index_verbatim(index),
            })
        } else {
            tracing::debug!(
                index,
                error_kind = "channel_binding_backoff",
                "Refusing fallback in Bootstrap state"
            );
            Err(CompletionError::CompletionError(err_msg))
        }
    }
}
