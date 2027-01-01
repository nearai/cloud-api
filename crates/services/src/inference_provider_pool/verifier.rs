//! Verified backend clients and channel binding.

use super::*;
use crate::attestation::BackendAttestationVerifier;
use inference_providers::nearai;
use inference_providers::spki_verifier::{canonical_spki_fingerprint, peer_spki_fingerprint};

/// Result of comparing the certificate a backend presented on the connection
/// that carried its attestation report with the TLS fingerprint that the
/// verified report attests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChannelBinding {
    /// The connection presented the attested key.
    Match,
    /// The connection presented a different key than the attested one.
    Mismatch,
    /// The verified report attests no TLS fingerprint.
    Unattested,
    /// The connection's peer certificate could not be read.
    Missing,
}

impl ChannelBinding {
    pub(super) fn check(observed: &Result<String, String>, attested: Option<&str>) -> Self {
        match (observed, attested) {
            (Err(_), _) => Self::Missing,
            (Ok(_), None) => Self::Unattested,
            (Ok(observed), Some(attested)) if *observed == canonical_spki_fingerprint(attested) => {
                Self::Match
            }
            (Ok(_), Some(_)) => Self::Mismatch,
        }
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Mismatch => "mismatch",
            Self::Unattested => "unattested",
            Self::Missing => "missing",
        }
    }
}

/// `path` tag values of [`record_channel_binding`].
const CHANNEL_BINDING_PATH_INLINE_VERIFY: &str = "inline_verify";

pub(super) const CHANNEL_BINDING_PATH_DISCOVERY: &str = "discovery";

pub(super) fn record_channel_binding(
    metrics: Option<&dyn crate::metrics::MetricsServiceTrait>,
    model_name: &str,
    path: &'static str,
    result: ChannelBinding,
) {
    if let Some(metrics) = metrics {
        let model_tag = format!("model:{model_name}");
        let path_tag = format!("path:{path}");
        let result_tag = format!("result:{}", result.as_str());
        metrics.record_count(
            crate::metrics::consts::METRIC_BACKEND_CHANNEL_BINDING,
            1,
            &[&model_tag, &path_tag, &result_tag],
        );
    }
}

/// Observed and attested fingerprints shortened for log lines and errors.
pub(super) fn channel_binding_log_fields(
    observed: &Result<String, String>,
    attested: Option<&str>,
) -> (String, String) {
    let prefix = |fp: &str| fp.chars().take(16).collect::<String>();
    let observed = match observed {
        Ok(fp) => prefix(fp),
        Err(e) => format!("unavailable ({e})"),
    };
    let attested = attested.map(prefix).unwrap_or_else(|| "none".to_string());
    (observed, attested)
}

/// Budget of the pinned fast-path probe, from sending it to the end of its body.
pub(super) const PINNED_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Backend verifier that creates verified reqwest clients by connecting to a backend,
/// fetching its attestation report, and verifying the TDX quote + GPU evidence.
/// Used by `nearai::Provider` for lazy bucket client creation.
pub(super) struct PoolBackendVerifier {
    pub(super) api_key: Option<String>,
    pub(super) model_name: String,
    pub(super) tls_roots: SharedTlsRoots,
    pub(super) attestation_verifier: Arc<dyn BackendAttestationVerifier>,
    /// Shared fingerprint state — newly discovered fingerprints are pinned here
    /// so other providers and discovery cycles benefit.
    pub(super) fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
    /// The pool's metrics sink, read when a counter is emitted (it can be
    /// attached after this verifier is created).
    pub(super) metrics_service:
        Arc<std::sync::OnceLock<Arc<dyn crate::metrics::MetricsServiceTrait>>>,
}

#[async_trait::async_trait]
impl inference_providers::BackendVerifier for PoolBackendVerifier {
    async fn create_verified_client(
        &self,
        base_url: &str,
    ) -> Result<reqwest::Client, inference_providers::BackendVerifyError> {
        self.create_verified_client_with_capabilities(base_url)
            .await
            .map(|verified| verified.client)
    }

    async fn create_verified_client_with_capabilities(
        &self,
        base_url: &str,
    ) -> Result<inference_providers::VerifiedBackendClient, inference_providers::BackendVerifyError>
    {
        // Fast path: if discovery has already pinned fingerprints for this
        // model's backends, skip the per-bucket attestation round-trip. The
        // shared `fingerprint_state` is updated every discovery cycle (~5 min)
        // with fresh GPU evidence; that cadence is the right freshness signal
        // for the attestation chain. Per-bucket re-attestation is redundant
        // work that adds ~1-3s of cold-bucket tail latency for no security
        // benefit — TLS SPKI pinning already proves backend identity continuity.
        //
        // The probe uses `GET /v1/models` (cheap static response) rather than
        // `/v1/attestation/report` (triggers backend-side GPU evidence
        // collection and signing).
        let pinned_snapshot = {
            let guard = self
                .fingerprint_state
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let pinned_count = pinned_snapshot.pinned_count();
        if pinned_count > 0 {
            match self
                .try_pinned_fast_path(base_url, pinned_snapshot, PINNED_PROBE_TIMEOUT)
                .await
            {
                Ok(verified) => {
                    tracing::debug!(
                        pinned_count,
                        verbatim_request = ?verified.verbatim_request,
                        "Fast-path TLS probe succeeded, skipping attestation"
                    );
                    return Ok(verified);
                }
                Err(reason) => {
                    tracing::debug!(
                        reason = %reason,
                        "Fast-path TLS probe failed, falling back to full attestation"
                    );
                }
            }
        }

        // Slow path: no pinned fingerprints yet, or the fast-path probe failed
        // (unknown backend, TLS rejection, or HTTP error). Run the full
        // attestation chain.
        //
        // 1. Build a client with isolated Bootstrap state (accepts any WebPKI cert
        //    for the initial connection to discover the backend's fingerprint).
        let client_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        let client = self
            .build_bucket_client(client_state.clone())
            .map_err(|e| format!("Failed to build HTTP client: {e}"))?;

        // 2. Fetch attestation report — this establishes the H2 connection.
        //    Nonce must be 32-byte hex (same format as discover_model). No
        //    bearer token: the attestation endpoint is unauthenticated, and
        //    this connection has not been checked yet.
        let nonce_bytes: [u8; 32] = rand::random();
        let nonce = hex::encode(nonce_bytes);

        let qs = serde_urlencoded::to_string([
            ("model", self.model_name.as_str()),
            ("signing_algo", "ecdsa"),
            ("nonce", &nonce),
            ("include_tls_fingerprint", "true"),
        ])
        .map_err(|e| format!("Failed to build query string: {e}"))?;

        let url = format!("{base_url}/v1/attestation/report?{qs}");
        let response = tokio::time::timeout(Duration::from_secs(10), client.get(&url).send())
            .await
            .map_err(|_| "Attestation request timed out".to_string())?
            .map_err(|e| format!("Attestation request failed: {e}"))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown".to_string());
            return Err(format!("Attestation HTTP {status}: {body}").into());
        }

        // Read peer certificate and proxy capability header before `.json()`
        // consumes the response.
        let observed_fingerprint = peer_spki_fingerprint(&response);
        let supports_verbatim_request =
            inference_providers::attested::nearai::response_supports_verbatim_request(&response);

        let report: serde_json::Map<String, serde_json::Value> = response
            .json()
            .await
            .map_err(|e| format!("Failed to parse attestation response: {e}"))?;

        // 3. Verify the attestation report (TDX quote, GPU evidence, image hash).
        let verified = self
            .attestation_verifier
            .verify_attestation_report(&report, &nonce)
            .await
            .map_err(|e| format!("Attestation verification failed: {e}"))?;

        // 4. Channel binding: the report must attest the key of the certificate
        //    presented on this connection. The connection was accepted under
        //    Bootstrap (any WebPKI-valid certificate) and stays in the returned
        //    client's pool to carry inference, so the attested fingerprint is
        //    only meaningful for it if the two match. Otherwise (a different
        //    key, no attested fingerprint, or no readable peer certificate)
        //    nothing is pinned and the client is dropped.
        let binding = ChannelBinding::check(
            &observed_fingerprint,
            verified.tls_cert_fingerprint.as_deref(),
        );
        record_channel_binding(
            self.metrics_service.get().map(Arc::as_ref),
            &self.model_name,
            CHANNEL_BINDING_PATH_INLINE_VERIFY,
            binding,
        );
        if binding != ChannelBinding::Match {
            let (observed, attested) = channel_binding_log_fields(
                &observed_fingerprint,
                verified.tls_cert_fingerprint.as_deref(),
            );
            tracing::error!(
                model = %self.model_name,
                url = %base_url,
                result = binding.as_str(),
                observed_fingerprint = %observed,
                attested_fingerprint = %attested,
                "TLS channel binding check failed on the attestation connection; backend not pinned"
            );
            // Typed as non-retryable: the report and the certificate came from
            // the same connection, so another attempt fails the same way.
            return Err(inference_providers::BackendVerifyError::ChannelBinding(
                format!(
                    "TLS channel binding {}: peer SPKI {observed}, attested SPKI {attested}",
                    binding.as_str()
                ),
            ));
        }

        // 5. Pin the verified fingerprint in BOTH the shared state (so other
        //    providers benefit) AND the client's own state (so reconnections
        //    to a different backend are rejected — forces re-verification).
        //    Pinned in canonical form, which is what the TLS verifier compares.
        if let Some(ref fp) = verified
            .tls_cert_fingerprint
            .as_deref()
            .map(canonical_spki_fingerprint)
        {
            // Shared state
            {
                let mut shared = self
                    .fingerprint_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let before = shared.pinned_count();
                shared.add_fingerprint(fp.clone());
                if shared.pinned_count() > before {
                    info!(
                        fingerprint = %fp,
                        "Inline verification pinned new TLS fingerprint"
                    );
                }
            }
            // Client's own state: Bootstrap → Pinned({fp}).
            // If the H2 connection drops and reqwest silently reconnects,
            // the new handshake must match this specific fingerprint.
            // A reconnection to a different backend will fail, triggering
            // clear_bucket → re-verification.
            client_state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .add_fingerprint(fp.clone());
        }

        // 6. Return the client and observed capabilities. Its pooled connection
        //    is the one that carried the report, and step 4 checked that it
        //    presented the attested key. A reconnect must present that same key
        //    (client state is now Pinned({fp}) and TLS session resumption is
        //    disabled).
        Ok(inference_providers::VerifiedBackendClient {
            client,
            verbatim_request: inference_providers::VerbatimRequestSupport::from_header(
                supports_verbatim_request,
            ),
        })
    }
}

impl PoolBackendVerifier {
    /// Build a bucket-flavored `reqwest::Client` with TLS verification driven
    /// by the supplied `FingerprintState`. Centralizing this here means the
    /// fast and slow paths can't drift on pool/timeout/keepalive settings.
    ///
    /// `read_timeout` is the per-chunk idle timeout; for non-streaming chat
    /// completion the connection sits silent the entire inference time, so it
    /// must match the configured completion budget — otherwise a long
    /// reasoning request fires `read_timeout` (~300s) before our `.timeout()`
    /// (default 600s). `VLLM_PROVIDER_COMPLETION_TIMEOUT` env override applies
    /// here too. `bucket_keepalive::apply` keeps the H2 connection sticky to
    /// a single backend across long idle gaps.
    fn build_bucket_client(
        &self,
        state: Arc<std::sync::RwLock<FingerprintState>>,
    ) -> Result<reqwest::Client, reqwest::Error> {
        let read_timeout =
            Duration::from_secs(nearai::Config::completion_timeout_from_env().max(0) as u64);
        let builder = reqwest::Client::builder()
            .use_preconfigured_tls(self.tls_roots.build_config(state))
            // Exposes the peer certificate on each response; the slow path
            // compares it with the attested fingerprint.
            .tls_info(true)
            // Never follow redirects. A followed redirect would make the
            // attestation response (and its certificate) come from another
            // connection than the one to `base_url` that stays in the pool.
            // Backends do not redirect these requests.
            .redirect(reqwest::redirect::Policy::none())
            // Always connect directly. Through an HTTP proxy tunnel reqwest
            // exposes no TLS session information, so the check above would
            // fail for every backend.
            .no_proxy()
            .pool_max_idle_per_host(1)
            .http2_adaptive_window(true)
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(read_timeout);
        inference_providers::bucket_keepalive::apply(builder).build()
    }

    /// Fast path for `create_verified_client` when discovery has already pinned
    /// fingerprints for this model's backends.
    ///
    /// Builds a client seeded with the snapshot of known-good fingerprints,
    /// then sends a cheap `GET /v1/models` request to validate via TLS handshake
    /// that the backend's cert SPKI is in the pinned set. On success, returns
    /// the established client without fetching attestation. On TLS rejection
    /// (unknown backend) or HTTP error, returns Err so the caller can fall
    /// back to the full attestation path.
    ///
    /// The H2 connection sits inside the returned client's pool. Subsequent
    /// requests on the same `reqwest::Client` reuse it. If the H2 connection
    /// drops and reqwest reconnects, the TLS verifier accepts any cert whose
    /// SPKI is in the snapshot — meaning a reconnect *can* land on a different
    /// attested backend. This is a deliberate relaxation of the prior
    /// "narrowed to one fingerprint per bucket" behavior: both backends are
    /// attested, so a cross-backend reconnect is secure even if it costs a
    /// prefix-cache miss on that one request. Avoiding the attestation chain
    /// on every cold-bucket-fill is worth that tradeoff.
    pub(super) async fn try_pinned_fast_path(
        &self,
        base_url: &str,
        pinned_snapshot: FingerprintState,
        probe_timeout: Duration,
    ) -> Result<inference_providers::VerifiedBackendClient, String> {
        let client_state = Arc::new(std::sync::RwLock::new(pinned_snapshot));
        let client = self
            .build_bucket_client(client_state)
            .map_err(|e| format!("Failed to build HTTP client: {e}"))?;

        // `/v1/models` is assumed to accept the same bearer token used for
        // inference (or to be unauthenticated). If a backend ever required a
        // different key here, the probe would 401 and we'd fall back to the
        // slow path — same outcome, just slower. The probe's value comes from
        // the TLS handshake, not the response body.
        let url = format!("{base_url}/v1/models");
        let mut request = client.get(&url);
        if let Some(ref key) = self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        // Wrap the entire probe — request send, status check, and body drain —
        // in a single timeout (`PINNED_PROBE_TIMEOUT`). A single budget is simpler and more
        // correct than two separate timeouts: any stall anywhere in the probe
        // should abort and fall through to the slow path within 5 s total.
        //
        // Body drain is required so reqwest can return the H2 stream to the
        // connection pool for the subsequent inference request. /v1/models
        // returns a tiny static payload (~1 KB) so this completes instantly
        // in practice.
        let supports_verbatim_request = tokio::time::timeout(probe_timeout, async {
            let response = request
                .send()
                .await
                .map_err(|e| format!("Fast-path probe failed: {e}"))?;
            if !response.status().is_success() {
                let status = response.status();
                return Err(format!("Fast-path probe HTTP {status}"));
            }
            let verbatim =
                inference_providers::attested::nearai::response_supports_verbatim_request(
                    &response,
                );
            response
                .bytes()
                .await
                .map_err(|e| format!("Failed to drain probe body: {e}"))?;
            Ok(verbatim)
        })
        .await
        .map_err(|_| "Fast-path probe timed out".to_string())??;

        // No fingerprint is added to the shared `fingerprint_state` here —
        // the snapshot was already derived from it, so there is nothing new
        // to pin. Discovery (every ~5 min) remains the sole writer of the
        // shared state; contrast with the slow path's lines above that call
        // `shared.add_fingerprint` after a fresh attestation.
        Ok(inference_providers::VerifiedBackendClient {
            client,
            verbatim_request: inference_providers::VerbatimRequestSupport::from_header(
                supports_verbatim_request,
            ),
        })
    }
}
