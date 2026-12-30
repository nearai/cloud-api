//! Attestation verification for inference provider backends.
//!
//! Verifies TDX quotes, report_data bindings (signing address + TLS fingerprint),
//! image hashes, and GPU evidence from attestation reports returned by inference-proxy.

use ed25519_dalek::VerifyingKey;
use futures_util::StreamExt;
use jsonwebtoken::{decode, decode_header, jwk::JwkSet, Algorithm, DecodingKey, Validation};
use sha2::Digest;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::dstack_snp::{DstackSnpContext, DstackSnpVerifier};
use super::measurement::MeasurementPolicy;
use super::report_data::{ReportDataVerifier, StrictBoundReportDataVerifier};

const NVIDIA_NRAS_URL: &str = "https://nras.attestation.nvidia.com/v3/attest/gpu";
const NVIDIA_NRAS_ISSUER: &str = "https://nras.attestation.nvidia.com";
const NVIDIA_NRAS_JWKS_URL: &str = "https://nras.attestation.nvidia.com/.well-known/jwks.json";
const MAX_NRAS_RESPONSE_BYTES: usize = 1024 * 1024;
// The public key set includes certificate chains for retained signing keys.
const MAX_NRAS_JWKS_BYTES: usize = 1024 * 1024;

/// Result of verifying an attestation report from an inference backend.
#[derive(Debug, Clone)]
pub struct VerifiedAttestation {
    /// The verified SPKI fingerprint of the backend's TLS certificate.
    pub tls_cert_fingerprint: Option<String>,
    /// The verified signing address from the attestation.
    pub signing_address: String,
    /// TDX TCB status (e.g., "UpToDate", "OutOfDate").
    pub tcb_status: String,
    /// Intel advisory IDs.
    pub advisory_ids: Vec<String>,
    /// OS image hash extracted from the RTMR3-verified event log.
    pub os_image_hash: Option<String>,
    /// Compose hash extracted from the RTMR3-verified event log.
    pub compose_hash: Option<String>,
    /// GPU verification verdict (e.g., "PASS"), if GPU evidence was present.
    pub gpu_verdict: Option<String>,
    /// The host's per-boot replica-report signing key, extracted from the
    /// `nearai-replica-report-key-v1` RTMR3 runtime event, if present and
    /// well-formed. See [`ReplicaReportKey`] for what is and isn't checked.
    pub replica_report_key: Option<ReplicaReportKey>,
}

/// The host's per-boot ed25519 replica-report signing key, bound into RTMR3
/// via the `nearai-replica-report-key-v1` dstack event. Mirrors the fields of
/// the proxy's signed JSON payload for that event.
///
/// Trust boundary: the whole payload is bound into RTMR3, so it is exactly
/// what the attested workload emitted. Attestation itself validates only the
/// key: a valid, non-weak ed25519 point whose hash equals `key_id`.
/// `boot_id` and `host_id` are the workload's own claims and are not checked
/// against any request or discovery context here. Placement associates the
/// key with this `host_id` and checks the signed frame's host against the
/// Valkey key. It tracks the signed frame's `boot_id` for replay protection
/// and cache invalidation; it does not compare it with this event's `boot_id`.
///
/// `Debug` is safe here: every field is an ID or a public key, never customer
/// content.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct ReplicaReportKey {
    pub key_id: String,
    pub public_key_hex: String,
    pub boot_id: String,
    pub host_id: String,
}

/// Data extracted from the RTMR3-verified event log.
struct EventLogData {
    os_image_hash: Option<String>,
    compose_hash: Option<String>,
    replica_report_key: Option<ReplicaReportKey>,
}

/// dstack runtime event type constant (0x08000001).
const DSTACK_RUNTIME_EVENT_TYPE: u32 = 0x08000001;
/// Runtime event dstack emits once the OS finished booting, before any workload runs.
const DSTACK_SYSTEM_READY_EVENT: &str = "system-ready";

/// An RTMR3 event whose name and payload are cryptographically bound by the
/// replay (a runtime event whose digest was recomputed from them). Only
/// `verify_rtmr3_and_extract`'s replay constructs these, so anything that
/// consumes `BoundEvent`s cannot read unbound (relabellable) log fields.
struct BoundEvent {
    name: String,
    payload_hex: String,
}

/// An entry from the TDX event log.
#[derive(Debug, Clone, serde::Deserialize)]
struct EventLogEntry {
    /// SHA-384 digest of the event (hex-encoded).
    digest: String,
    /// Event type (0x08000001 for dstack runtime events).
    #[serde(default)]
    event_type: u32,
    /// Event name (e.g., "os-image-hash", "compose-hash", "app-id").
    #[serde(default)]
    event: String,
    /// Event payload (hex-encoded raw bytes).
    #[serde(default)]
    event_payload: String,
    /// Which RTMR this event extends (0-3).
    imr: u32,
}

/// Verification of a backend attestation report, as used by the inference
/// provider pool. Implemented by [`AttestationVerifier`]; the trait lets the
/// pool's connection handling be tested without real TDX quotes.
#[async_trait::async_trait]
pub trait BackendAttestationVerifier: Send + Sync {
    async fn verify_attestation_report(
        &self,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        request_nonce: &str,
    ) -> Result<VerifiedAttestation, AttestationVerificationError>;
}

/// Configuration for attestation verification.
#[derive(Clone)]
pub struct AttestationVerifier {
    /// HTTP client for NVIDIA NRAS calls.
    http_client: reqwest::Client,
    /// NVIDIA's published verification keys; refreshed on expiry or a new key ID.
    nras_jwks: moka::future::Cache<(), JwkSet>,
    nras_jwks_refresh: Arc<tokio::sync::Mutex<()>>,
    /// Per-provider measurement policy (OS-image-hash allowlist, TCB floor).
    /// Selected by provider tier at construction; NEAR's own fleet reproduces
    /// the previous env-driven, fail-open-on-empty behavior exactly.
    policy: MeasurementPolicy,
    /// Per-tier `report_data` binding verifier. NEAR keeps the historical
    /// behavior (TLS-fingerprint binding with a padded-address fallback); an
    /// attested third party gets the strict verifier (fingerprint binding
    /// required, no fallback). Selected from `policy.tier()` at construction.
    report_data_verifier: Arc<dyn ReportDataVerifier>,
    /// Optional PCCS URL override for Intel collateral fetching.
    pccs_url: Option<String>,
    /// Time at which TDX quotes and collateral must be valid: the system clock,
    /// except in tests that verify a captured quote.
    clock: fn() -> SystemTime,
    /// AMD SEV-SNP v5 verifier for NEAR's own dstack model backends (`None` for
    /// third-party providers so they never allocate a KDS client/cache).
    dstack_snp: Option<DstackSnpVerifier>,
}

impl AttestationVerifier {
    /// Construct a NEAR-fleet verifier from explicit allowlist + TCB flag.
    ///
    /// Preserved for existing callers/tests: builds a `Near`-tier
    /// [`MeasurementPolicy`] with the historical semantics (empty allowlist =
    /// skip the image-hash check).
    pub fn new(
        allowed_image_hashes: HashSet<String>,
        pccs_url: Option<String>,
        require_tcb_up_to_date: bool,
    ) -> Self {
        Self::with_policy(
            MeasurementPolicy::near(allowed_image_hashes, require_tcb_up_to_date),
            pccs_url,
        )
    }

    /// Construct a verifier with an explicit per-provider [`MeasurementPolicy`].
    /// Used to give an attested third-party provider (e.g. Chutes) its own
    /// fail-closed policy without affecting NEAR's verifier.
    pub fn with_policy(policy: MeasurementPolicy, pccs_url: Option<String>) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("failed to create HTTP client for attestation verification");
        // Strict report_data binding for EVERY attested provider — NEAR's own
        // fleet is held to the same bar as third parties (TLS fingerprint
        // required; no padded-`signing_address` fallback). The `Arc<dyn>` seam
        // is kept so a provider with a different report_data layout can plug its
        // own verifier in a later PR.
        let report_data_verifier: Arc<dyn ReportDataVerifier> =
            Arc::new(StrictBoundReportDataVerifier);
        let dstack_snp = matches!(policy.tier(), inference_providers::ProviderTier::Near)
            .then(DstackSnpVerifier::new);
        Self {
            http_client,
            nras_jwks: moka::future::Cache::builder()
                .max_capacity(1)
                .time_to_live(std::time::Duration::from_secs(300))
                .build(),
            nras_jwks_refresh: Arc::new(tokio::sync::Mutex::new(())),
            policy,
            report_data_verifier,
            pccs_url,
            clock: SystemTime::now,
            dstack_snp,
        }
    }

    /// Build an `AttestationVerifier` for NEAR's own fleet from environment variables.
    ///
    /// - `ALLOWED_IMAGE_HASHES`: comma-separated list of allowed OS image hashes (hex).
    ///   If unset or empty, image hash verification is skipped (NEAR fleet only).
    /// - `PCCS_URL`: optional Intel PCCS URL for TDX collateral fetching.
    /// - `REQUIRE_TCB_UP_TO_DATE`: reject non-`UpToDate` TCB when set.
    pub fn from_env() -> Self {
        let pccs_url = std::env::var("PCCS_URL").ok().filter(|s| !s.is_empty());
        Self::with_policy(MeasurementPolicy::near_from_env(), pccs_url)
    }

    /// Same as [`Self::from_env`] but takes `pccs_url` from the already-parsed
    /// config instead of re-reading `PCCS_URL` from the environment. This keeps a
    /// single source of truth for the PCCS endpoint: the pool's NEAR verifier and
    /// the Chutes verifier (which is constructed from `config.pccs_url`) can no
    /// longer disagree if the env is mutated after config parse.
    pub fn near_with_pccs(pccs_url: Option<String>) -> Self {
        Self::with_policy(MeasurementPolicy::near_from_env(), pccs_url)
    }

    /// Verify an attestation report from an inference backend.
    ///
    /// Performs:
    /// 1. TDX quote verification via dcap-qvl (Intel signature chain)
    /// 2. Report data binding verification (signing address + TLS fingerprint + nonce)
    /// 3. OS image hash check against allowlist (if configured)
    /// 4. GPU evidence verification via NVIDIA NRAS (if present)
    ///
    /// The `attestation_report` is the JSON map returned by the backend's
    /// `/v1/attestation/report` endpoint.
    pub async fn verify_attestation_report(
        &self,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        request_nonce: &str,
    ) -> Result<VerifiedAttestation, AttestationVerificationError> {
        // 0. Fail-closed policy guard: an attested third-party provider must
        //    carry an enforceable measurement allowlist before we trust any
        //    measurement. No-op for NEAR's own fleet (empty allowlist = skip).
        self.policy.assert_enforceable()?;

        // 0b. Dispatch non-null `dstack_attestation` to the AMD SEV-SNP v5 path
        //     only when `intel_quote` is absent or empty. If a non-empty
        //     `intel_quote` is present (e.g. a future dual-format TDX proxy
        //     release), the live Intel TDX path below runs unchanged.
        let has_intel_quote = attestation_report
            .get("intel_quote")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty());
        if !has_intel_quote {
            if let Some(dstack_val) = attestation_report
                .get("dstack_attestation")
                .filter(|v| !v.is_null())
            {
                return self
                    .verify_dstack_snp_attestation_report_with(
                        dstack_val,
                        attestation_report,
                        request_nonce,
                        None,
                    )
                    .await;
            }
        }

        // 1. Verify the TDX quote: DCAP signature chain, TCB floor, debug bit.
        let intel_quote_hex = attestation_report
            .get("intel_quote")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AttestationVerificationError::MissingField("intel_quote".to_string()))?;
        let verified_report = self.verify_tdx_quote(intel_quote_hex).await?;
        let tcb_status = verified_report.status.clone();
        let advisory_ids = verified_report.advisory_ids.clone();
        let td_report = verified_report.report.as_td10().ok_or_else(|| {
            AttestationVerificationError::TdxVerificationFailed(
                "no TD10 report in verified quote".to_string(),
            )
        })?;

        // 2. Verify report_data binding
        let report_data = &td_report.report_data;
        let signing_address = attestation_report
            .get("signing_address")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                AttestationVerificationError::MissingField("signing_address".to_string())
            })?;

        let tls_cert_fingerprint = attestation_report
            .get("tls_cert_fingerprint")
            .and_then(|v| v.as_str());

        self.report_data_verifier.verify(
            report_data,
            signing_address,
            tls_cert_fingerprint,
            request_nonce,
        )?;

        // 3. Replay RTMR3 from event log and verify against the TDX quote.
        //    If successful, extract os_image_hash and compose_hash from the verified log.
        let event_log_data =
            self.verify_rtmr3_and_extract(attestation_report, &td_report.rt_mr3)?;

        // 4. Check OS image hash from verified event log against the policy's
        //    allowlist. For NEAR an empty allowlist skips the check (historical
        //    behavior); for an attested third party the empty case was already
        //    rejected by `assert_enforceable()` above, so the check is enforced.
        self.check_os_image_hash(event_log_data.os_image_hash.as_deref())?;

        // 5. Verify GPU evidence (best-effort — skip if not present)
        let gpu_verdict = self
            .verify_gpu_evidence(attestation_report, request_nonce)
            .await?;

        Ok(VerifiedAttestation {
            tls_cert_fingerprint: tls_cert_fingerprint.map(|s| s.to_string()),
            signing_address: signing_address.to_string(),
            tcb_status,
            advisory_ids,
            os_image_hash: event_log_data.os_image_hash,
            compose_hash: event_log_data.compose_hash,
            gpu_verdict,
            replica_report_key: event_log_data.replica_report_key,
        })
    }

    /// Verify a dstack AMD SEV-SNP v5 attestation report from an inference backend.
    ///
    /// Keeps NEAR's admission model aligned with Intel TDX: verifies the hardware
    /// SEV-SNP v5 report + exact CPU TCB floor + `HOST_DATA` (`mr_config` with
    /// `key_provider == "kms"`), strict `report_data` SPKI/signing-address/nonce
    /// binding, fail-closed `ALLOWED_IMAGE_HASHES` check if configured, and
    /// NVIDIA NRAS GPU evidence.
    async fn verify_dstack_snp_attestation_report_with(
        &self,
        dstack_val: &serde_json::Value,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        request_nonce: &str,
        ctx: Option<DstackSnpContext<'_>>,
    ) -> Result<VerifiedAttestation, AttestationVerificationError> {
        let Some(snp_verifier) = &self.dstack_snp else {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                "dstack SEV-SNP attestation is not enabled for this provider tier".to_string(),
            ));
        };
        let dstack_att_hex = dstack_val.as_str().ok_or_else(|| {
            AttestationVerificationError::InvalidFormat(
                "dstack_attestation must be a hex string".to_string(),
            )
        })?;

        let verified_snp = match ctx {
            Some(c) => snp_verifier.verify_hex_with(dstack_att_hex, c).await?,
            None => snp_verifier.verify_hex(dstack_att_hex).await?,
        };
        tracing::debug!(
            product = ?verified_snp.product,
            reported_tcb = ?verified_snp.reported_tcb,
            "verified dstack AMD SEV-SNP v5 attestation"
        );

        let signing_address = attestation_report
            .get("signing_address")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                AttestationVerificationError::MissingField("signing_address".to_string())
            })?;
        let tls_cert_fingerprint = attestation_report
            .get("tls_cert_fingerprint")
            .and_then(|v| v.as_str());

        self.report_data_verifier.verify(
            &verified_snp.report_data,
            signing_address,
            tls_cert_fingerprint,
            request_nonce,
        )?;

        // If an operator/third-party policy requires an OS image allowlist, fail
        // closed rather than bypassing it (NEAR's fleet leaves it empty).
        self.check_os_image_hash(None)?;

        let gpu_verdict = self
            .verify_gpu_evidence(attestation_report, request_nonce)
            .await?;

        Ok(VerifiedAttestation {
            tls_cert_fingerprint: tls_cert_fingerprint.map(str::to_string),
            signing_address: signing_address.to_string(),
            tcb_status: "UpToDate".to_string(),
            advisory_ids: Vec::new(),
            os_image_hash: None,
            compose_hash: Some(verified_snp.compose_hash),
            gpu_verdict,
            replica_report_key: None,
        })
    }

    /// Verify a raw TDX quote's Intel DCAP signature chain and its baseline,
    /// provider-agnostic invariants: the policy's TCB floor and that the debug
    /// bit is clear. Returns the verified report — call `.report.as_td10()` for
    /// the measurements (`report_data`, `mr_td`, `rt_mr0..3`).
    ///
    /// This is pure quote validation: no `report_data` binding and no
    /// measurement/image checks, so it is shared **unchanged** between NEAR's
    /// `verify_attestation_report` and the Chutes verifier (whose bindings and
    /// register-pin measurement differ). Extracting it changes no NEAR behavior.
    pub(crate) async fn verify_tdx_quote(
        &self,
        intel_quote_hex: &str,
    ) -> Result<dcap_qvl::verify::VerifiedReport, AttestationVerificationError> {
        let quote_hex = intel_quote_hex
            .strip_prefix("0x")
            .unwrap_or(intel_quote_hex);
        let quote_bytes = hex::decode(quote_hex).map_err(|e| {
            AttestationVerificationError::InvalidFormat(format!("intel_quote hex decode: {e}"))
        })?;

        let pccs_url = self
            .pccs_url
            .clone()
            .unwrap_or_else(|| dcap_qvl::collateral::PHALA_PCCS_URL.to_string());
        let collateral_client = dcap_qvl::collateral::CollateralClient::with_default_http(pccs_url)
            .map_err(|e| {
                AttestationVerificationError::TdxVerificationFailed(format!(
                    "failed to build collateral client: {e:#}"
                ))
            })?;
        let collateral = collateral_client
            .fetch(&quote_bytes)
            .await
            .map_err(|e| AttestationVerificationError::TdxVerificationFailed(format!("{e:#}")))?;
        let now = (self.clock)()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| {
                AttestationVerificationError::TdxVerificationFailed(format!(
                    "failed to get current time: {e}"
                ))
            })?
            .as_secs();
        let verified_report = dcap_qvl::verify::verify(&quote_bytes, &collateral, now)
            .map_err(|e| AttestationVerificationError::TdxVerificationFailed(format!("{e:#}")))?;

        // TCB floor: reject when the policy requires UpToDate; otherwise warn
        // only (NEAR's historical behavior).
        let tcb_status = &verified_report.status;
        if self.policy.require_tcb_up_to_date() && tcb_status != "UpToDate" {
            return Err(AttestationVerificationError::TdxVerificationFailed(
                format!(
                    "TCB status is '{tcb_status}' but REQUIRE_TCB_UP_TO_DATE is set (advisory_ids: {:?})",
                    verified_report.advisory_ids
                ),
            ));
        }
        if tcb_status != "UpToDate" {
            tracing::warn!(
                tcb_status = %tcb_status,
                advisory_ids = ?verified_report.advisory_ids,
                "TDX TCB status is not UpToDate — microcode may need updating"
            );
        }

        // Debug bit must be clear.
        let td_report = verified_report.report.as_td10().ok_or_else(|| {
            AttestationVerificationError::TdxVerificationFailed(
                "no TD10 report in verified quote".to_string(),
            )
        })?;
        if td_report.td_attributes[0] & 0x01 != 0 {
            return Err(AttestationVerificationError::TdxVerificationFailed(
                "TDX debug mode is enabled — rejecting".to_string(),
            ));
        }

        Ok(verified_report)
    }

    /// Replay RTMR3 from the event log and verify it matches the TDX quote.
    ///
    /// RTMR3 contains runtime measurements: app_id, compose_hash, os-image-hash,
    /// instance_id, key-provider, etc. By replaying the SHA-384 hash chain from
    /// the event log and comparing against the quote's `rt_mr3`, we cryptographically
    /// verify the event log is authentic. Then we extract os_image_hash and compose_hash
    /// from the verified events.
    fn verify_rtmr3_and_extract(
        &self,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        quoted_rtmr3: &[u8; 48],
    ) -> Result<EventLogData, AttestationVerificationError> {
        // Parse event log from attestation response
        let event_log = attestation_report
            .get("event_log")
            .ok_or_else(|| AttestationVerificationError::MissingField("event_log".to_string()))?;

        // Event log may be a JSON array directly or a JSON string containing the array
        let events: Vec<EventLogEntry> = if let Some(s) = event_log.as_str() {
            serde_json::from_str(s).map_err(|e| {
                AttestationVerificationError::InvalidFormat(format!(
                    "failed to parse event_log string: {e}"
                ))
            })?
        } else {
            serde_json::from_value(event_log.clone()).map_err(|e| {
                AttestationVerificationError::InvalidFormat(format!(
                    "failed to parse event_log value: {e}"
                ))
            })?
        };

        // Replay RTMR3: SHA-384 chain of ALL events with imr == 3.
        // For runtime events (event_type == 0x08000001), we first validate that the
        // digest matches SHA384(event_type_le || ":" || event_name || ":" || payload_bytes).
        // This prevents an attacker from keeping valid digests while swapping payloads.
        use sha2::Sha384;
        let mut rtmr3 = [0u8; 48];
        let mut rtmr3_event_count = 0u32;
        let mut bound_events: Vec<BoundEvent> = Vec::new();
        for event in &events {
            if event.imr != 3 {
                continue;
            }
            rtmr3_event_count += 1;

            // For runtime events, validate digest matches payload
            let digest_bytes = if event.event_type == DSTACK_RUNTIME_EVENT_TYPE {
                let payload_bytes = hex::decode(&event.event_payload).map_err(|e| {
                    AttestationVerificationError::InvalidFormat(format!(
                        "runtime event '{}' payload hex decode: {e}",
                        event.event
                    ))
                })?;
                let mut hasher = Sha384::new();
                sha2::Digest::update(&mut hasher, DSTACK_RUNTIME_EVENT_TYPE.to_ne_bytes());
                sha2::Digest::update(&mut hasher, b":");
                sha2::Digest::update(&mut hasher, event.event.as_bytes());
                sha2::Digest::update(&mut hasher, b":");
                sha2::Digest::update(&mut hasher, &payload_bytes);
                let computed: [u8; 48] = sha2::Digest::finalize(hasher).into();

                // If the event has a stored digest, verify it matches
                if !event.digest.is_empty() {
                    let stored = hex::decode(&event.digest).map_err(|e| {
                        AttestationVerificationError::InvalidFormat(format!(
                            "event '{}' digest hex decode: {e}",
                            event.event
                        ))
                    })?;
                    if computed[..] != stored[..] {
                        return Err(AttestationVerificationError::RtmrMismatch(format!(
                            "runtime event '{}' digest does not match payload: computed={}, stored={}",
                            event.event,
                            hex::encode(computed),
                            hex::encode(&stored)
                        )));
                    }
                }
                bound_events.push(BoundEvent {
                    name: event.event.clone(),
                    payload_hex: event.event_payload.clone(),
                });
                computed.to_vec()
            } else {
                // A non-runtime digest is chained as-is and its name/payload
                // are unbound, so it could be a demoted copy of a genuine
                // runtime event. Prod logs contain only runtime events in
                // RTMR3; reject anything else.
                return Err(AttestationVerificationError::InvalidFormat(
                    "non-runtime event in RTMR3".to_string(),
                ));
            };

            // RTMR extension: RTMR = SHA-384(RTMR || digest)
            let mut hasher = Sha384::new();
            sha2::Digest::update(&mut hasher, rtmr3);
            sha2::Digest::update(&mut hasher, &digest_bytes);
            let result = sha2::Digest::finalize(hasher);
            rtmr3.copy_from_slice(&result);
        }

        // Reject if no RTMR3 events found
        let has_rtmr3_events = rtmr3_event_count > 0;
        if !has_rtmr3_events {
            return Err(AttestationVerificationError::RtmrMismatch(
                "no RTMR3 events in event log — cannot verify runtime measurements".to_string(),
            ));
        }

        if rtmr3 != *quoted_rtmr3 {
            return Err(AttestationVerificationError::RtmrMismatch(format!(
                "RTMR3 replay mismatch: replayed={}, quoted={}",
                hex::encode(rtmr3),
                hex::encode(quoted_rtmr3)
            )));
        }

        // Event log is verified. Every RTMR3 event is a runtime event, so
        // name and payload are bound by the replay (`bound_events`).
        //
        // Boot window: bound events before the FIRST `system-ready`. dstack
        // emits the boot measurements (os-image-hash, compose-hash) from the
        // OS before any workload container starts. They are extracted only
        // from that window, exactly once each: a duplicate inside it is an
        // error, while same-named events after `system-ready` are ignored so
        // a post-boot workload can neither inject nor suppress measurements.
        // A missing measurement stays `None` (the image check then fails when
        // an allowlist is enforced).
        //
        // The replica report key is emitted post-boot by inference-proxy, so
        // it is taken only from events AFTER `system-ready` (last VALID event
        // wins; an invalid later event does not clear an earlier valid one).
        // This relies on only inference-proxy mounting dstack.sock; revisit
        // if that changes.
        //
        // Note: the extracted os-image-hash only gates verification when
        // ALLOWED_IMAGE_HASHES is set (see `check_os_image_hash`).
        let ready_idx = bound_events
            .iter()
            .position(|e| e.name == DSTACK_SYSTEM_READY_EVENT)
            .ok_or_else(|| {
                AttestationVerificationError::InvalidFormat(
                    "no system-ready event in RTMR3".to_string(),
                )
            })?;
        let mut os_image_hash = None;
        let mut compose_hash = None;
        let mut replica_report_key = None;
        for (idx, event) in bound_events.iter().enumerate() {
            let post_boot = idx > ready_idx;
            match event.name.as_str() {
                "os-image-hash" | "compose-hash" if post_boot => {
                    tracing::debug!(event = %event.name, "ignoring post-boot measurement event");
                }
                "os-image-hash" => {
                    if os_image_hash.replace(event.payload_hex.clone()).is_some() {
                        return Err(AttestationVerificationError::InvalidFormat(
                            "duplicate os-image-hash runtime event in RTMR3".to_string(),
                        ));
                    }
                }
                "compose-hash" => {
                    if compose_hash.replace(event.payload_hex.clone()).is_some() {
                        return Err(AttestationVerificationError::InvalidFormat(
                            "duplicate compose-hash runtime event in RTMR3".to_string(),
                        ));
                    }
                }
                placement::consts::KEY_EVENT if !post_boot => {
                    tracing::debug!("replica report key event before system-ready: ignored");
                }
                placement::consts::KEY_EVENT => {
                    if let Some(key) = parse_replica_report_key(&event.payload_hex) {
                        replica_report_key = Some(key);
                    }
                }
                _ => {}
            }
        }

        Ok(EventLogData {
            os_image_hash,
            compose_hash,
            replica_report_key,
        })
    }

    /// Check the RTMR3-verified `os-image-hash` against the policy allowlist.
    /// Only takes effect when an allowlist is configured (ALLOWED_IMAGE_HASHES
    /// for NEAR); with an empty allowlist this check is skipped.
    fn check_os_image_hash(
        &self,
        os_image_hash: Option<&str>,
    ) -> Result<(), AttestationVerificationError> {
        if let Some(hash) = os_image_hash {
            if self.policy.enforces_image_hash() && !self.policy.allows_image_hash(hash) {
                return Err(AttestationVerificationError::ImageHashMismatch(format!(
                    "os_image_hash '{}' from RTMR3-verified event log not in allowed list",
                    hash
                )));
            }
        } else if self.policy.enforces_image_hash() {
            return Err(AttestationVerificationError::ImageHashMismatch(
                "ALLOWED_IMAGE_HASHES configured but no os-image-hash in event log".to_string(),
            ));
        }
        Ok(())
    }

    async fn nras_jwks(&self, kid: &str) -> Result<JwkSet, AttestationVerificationError> {
        if let Some(cached) = self.nras_jwks.get(&()).await {
            if cached.find(kid).is_some() {
                return Ok(cached);
            }
        }
        let _guard = self.nras_jwks_refresh.lock().await;
        if let Some(cached) = self.nras_jwks.get(&()).await {
            if cached.find(kid).is_some() {
                return Ok(cached);
            }
        }

        let response = self
            .http_client
            .get(NVIDIA_NRAS_JWKS_URL)
            .send()
            .await
            .map_err(|_| gpu_verification_error("NVIDIA NRAS key fetch failed"))?;
        if !response.status().is_success() || response.url().as_str() != NVIDIA_NRAS_JWKS_URL {
            return Err(gpu_verification_error("NVIDIA NRAS key fetch failed"));
        }
        let bytes = read_nras_response(response, MAX_NRAS_JWKS_BYTES).await?;
        let jwks: JwkSet = serde_json::from_slice(&bytes)
            .map_err(|_| gpu_verification_error("invalid NVIDIA NRAS key set"))?;
        if jwks.find(kid).is_none() {
            return Err(gpu_verification_error("NVIDIA NRAS signing key not found"));
        }
        self.nras_jwks.insert((), jwks.clone()).await;
        Ok(jwks)
    }

    /// Verify GPU evidence via NVIDIA NRAS.
    ///
    /// Returns `Some(verdict)` if GPU evidence was present and verified,
    /// `None` if no GPU evidence was included (e.g., gateway without GPU).
    pub(crate) async fn verify_gpu_evidence(
        &self,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        request_nonce: &str,
    ) -> Result<Option<String>, AttestationVerificationError> {
        // Distinguish three cases explicitly, so a present-but-malformed payload
        // can never be mistaken for "absent" and silently skip GPU verification
        // (type-confusion bypass):
        //   - absent / null / empty string  -> no GPU evidence offered
        //   - non-empty string              -> the evidence to verify
        //   - present but not a string      -> MALFORMED, always rejected
        let nvidia_payload_str = match attestation_report.get("nvidia_payload") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) if s.is_empty() => None,
            Some(serde_json::Value::String(s)) => Some(s.as_str()),
            Some(_) => {
                return Err(AttestationVerificationError::GpuVerificationFailed(
                    "nvidia_payload is present but is not a string (malformed report); \
                     refusing to skip GPU verification"
                        .to_string(),
                ));
            }
        };

        let nvidia_payload_str = match nvidia_payload_str {
            Some(s) => s,
            None => {
                // No GPU evidence. Acceptable for NEAR's non-GPU CVMs, but an
                // attested provider that must prove confidential GPU compute
                // (policy.require_gpu_evidence) is rejected rather than passing
                // with no GPU verdict.
                if self.policy.require_gpu_evidence() {
                    return Err(AttestationVerificationError::GpuVerificationFailed(
                        "GPU evidence (nvidia_payload) required by policy but absent from the \
                         attestation report"
                            .to_string(),
                    ));
                }
                return Ok(None);
            }
        };

        let payload: serde_json::Value = serde_json::from_str(nvidia_payload_str)
            .map_err(|_| gpu_verification_error("invalid GPU evidence JSON"))?;

        // Verify nonce matches
        let payload_nonce = payload
            .get("nonce")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if !payload_nonce.eq_ignore_ascii_case(request_nonce) {
            return Err(gpu_verification_error("GPU payload nonce mismatch"));
        }

        // Submit to NVIDIA NRAS
        let response = self
            .http_client
            .post(NVIDIA_NRAS_URL)
            .json(&payload)
            .send()
            .await
            .map_err(|_| gpu_verification_error("NVIDIA NRAS request failed"))?;

        if !response.status().is_success() {
            let status = response.status();
            return Err(AttestationVerificationError::GpuVerificationFailed(
                format!("NVIDIA NRAS returned HTTP {status}"),
            ));
        }

        // NRAS response shape (verified against a real production response):
        //   [
        //     ["JWT", "<overall_eat>"],            // index 0: overall verdict
        //     {"GPU-0": "<jwt>", ..., "GPU-N": "<jwt>"}  // index 1: per-GPU detail
        //   ]
        // The overall EAT carries the verdict and submodule digests; the
        // detached per-GPU EATs carry the device claims.
        let response_bytes = read_nras_response(response, MAX_NRAS_RESPONSE_BYTES).await?;
        let body: serde_json::Value = serde_json::from_slice(&response_bytes)
            .map_err(|_| gpu_verification_error("invalid NVIDIA NRAS response"))?;

        let overall_jwt = body
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|entry| entry.as_array())
            .and_then(|pair| pair.get(1))
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                AttestationVerificationError::GpuVerificationFailed(
                    "unexpected NRAS response format".to_string(),
                )
            })?;
        let kid = nras_token_kid(overall_jwt)?;
        let jwks = self.nras_jwks(&kid).await?;
        let (verdict, gpus) = verify_nras_eat(&body, &jwks, request_nonce)?;

        if verdict != "PASS" {
            let agg = aggregate_gpu_diagnostics(&gpus);

            tracing::warn!(
                verdict_passed = false,
                total_gpus = agg.total_gpus,
                failed_gpus = agg.failed_gpus,
                failed_check_count = agg.failed_checks.len(),
                gpu_error_count = agg.gpu_errors.len(),
                "NVIDIA NRAS attestation failed"
            );

            let summary = format_failure_summary(&agg);
            return Err(AttestationVerificationError::GpuVerificationFailed(summary));
        }

        Ok(Some(verdict))
    }
}

/// Parse and validate a `nearai-replica-report-key-v1` event payload.
///
/// `event_payload` is the hex encoding of the proxy's signed JSON
/// `{key_id, public_key_hex, boot_id, host_id}`. Returns
/// `None` on any malformed input (bad hex, bad JSON, bad public key length,
/// blank host/boot IDs, invalid curve point, or a `key_id` that doesn't hash
/// back to the public key) — never fatal to attestation. Only the error *kind* is logged, never
/// the payload.
fn parse_replica_report_key(event_payload: &str) -> Option<ReplicaReportKey> {
    let json_bytes = match hex::decode(event_payload) {
        Ok(b) => b,
        Err(_) => {
            tracing::debug!("replica report key event: bad hex");
            return None;
        }
    };

    let payload: ReplicaReportKey = match serde_json::from_slice(&json_bytes) {
        Ok(p) => p,
        Err(_) => {
            tracing::debug!("replica report key event: bad json");
            return None;
        }
    };

    if payload.host_id.trim().is_empty() || payload.boot_id.trim().is_empty() {
        tracing::debug!("replica report key event: blank host or boot id");
        return None;
    }

    let pk_bytes = match hex::decode(&payload.public_key_hex) {
        Ok(b) => b,
        Err(_) => {
            tracing::debug!("replica report key event: bad public key hex");
            return None;
        }
    };
    let pk_array: [u8; 32] = match pk_bytes.try_into() {
        Ok(a) => a,
        Err(_) => {
            tracing::debug!("replica report key event: invalid public key length");
            return None;
        }
    };
    let verifying_key = match VerifyingKey::from_bytes(&pk_array) {
        Ok(vk) => vk,
        Err(_) => {
            tracing::debug!("replica report key event: invalid public key point");
            return None;
        }
    };
    // A low-order (weak) key decodes fine but lets a forged signature verify
    // arbitrary bytes; never accept one as a report signing key.
    if verifying_key.is_weak() {
        tracing::debug!("replica report key event: weak public key");
        return None;
    }

    if placement::frame::key_id(&verifying_key) != payload.key_id {
        tracing::debug!("replica report key event: key_id mismatch");
        return None;
    }

    Some(payload)
}

#[async_trait::async_trait]
impl BackendAttestationVerifier for AttestationVerifier {
    async fn verify_attestation_report(
        &self,
        attestation_report: &serde_json::Map<String, serde_json::Value>,
        request_nonce: &str,
    ) -> Result<VerifiedAttestation, AttestationVerificationError> {
        // Inherent method (inherent methods take precedence over trait methods).
        AttestationVerifier::verify_attestation_report(self, attestation_report, request_nonce)
            .await
    }
}

fn gpu_verification_error(kind: &'static str) -> AttestationVerificationError {
    AttestationVerificationError::GpuVerificationFailed(kind.to_string())
}

async fn read_nras_response(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, AttestationVerificationError> {
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes as u64)
    {
        return Err(gpu_verification_error("NVIDIA NRAS response too large"));
    }
    let mut bytes = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|_| gpu_verification_error("NVIDIA NRAS response read failed"))?;
        if chunk.len() > max_bytes.saturating_sub(bytes.len()) {
            return Err(gpu_verification_error("NVIDIA NRAS response too large"));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn nras_token_kid(jwt: &str) -> Result<String, AttestationVerificationError> {
    let header = decode_header(jwt)
        .map_err(|_| gpu_verification_error("invalid NVIDIA NRAS token header"))?;
    if header.alg != Algorithm::ES384 {
        return Err(gpu_verification_error(
            "unexpected NVIDIA NRAS token algorithm",
        ));
    }
    header
        .kid
        .filter(|kid| !kid.is_empty())
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS token key ID missing"))
}

fn verify_nras_token(
    jwt: &str,
    jwks: &JwkSet,
) -> Result<serde_json::Map<String, serde_json::Value>, AttestationVerificationError> {
    let kid = nras_token_kid(jwt)?;
    let jwk = jwks
        .find(&kid)
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS signing key not found"))?;
    let key = DecodingKey::from_jwk(jwk)
        .map_err(|_| gpu_verification_error("invalid NVIDIA NRAS signing key"))?;

    let mut validation = Validation::new(Algorithm::ES384);
    validation.set_issuer(&[NVIDIA_NRAS_ISSUER]);
    validation.set_required_spec_claims(&["iss", "exp", "nbf"]);
    validation.validate_nbf = true;
    validation.validate_aud = false;
    let claims = decode::<serde_json::Value>(jwt, &key, &validation)
        .map_err(|_| gpu_verification_error("NVIDIA NRAS token verification failed"))?
        .claims;
    let claims = claims
        .as_object()
        .ok_or_else(|| gpu_verification_error("invalid NVIDIA NRAS token claims"))?;
    let iat = claims
        .get("iat")
        .and_then(|value| value.as_u64())
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS token issued-at missing"))?;
    if iat > jsonwebtoken::get_current_timestamp().saturating_add(validation.leeway) {
        return Err(gpu_verification_error(
            "NVIDIA NRAS token issued in the future",
        ));
    }
    Ok(claims.clone())
}

fn verify_nras_eat(
    body: &serde_json::Value,
    jwks: &JwkSet,
    request_nonce: &str,
) -> Result<(String, Vec<GpuDiagnostic>), AttestationVerificationError> {
    let entries = body
        .as_array()
        .ok_or_else(|| gpu_verification_error("invalid NVIDIA NRAS response"))?;
    if entries.len() != 2 {
        return Err(gpu_verification_error("invalid NVIDIA NRAS response"));
    }
    let overall_jwt = entries
        .first()
        .and_then(|entry| entry.as_array())
        .filter(|pair| pair.len() == 2 && pair.first().and_then(|v| v.as_str()) == Some("JWT"))
        .and_then(|pair| pair.get(1).and_then(|v| v.as_str()))
        .ok_or_else(|| gpu_verification_error("invalid NVIDIA NRAS overall token"))?;
    let overall = verify_nras_token(overall_jwt, jwks)?;
    let eat_nonce = overall
        .get("eat_nonce")
        .and_then(|value| value.as_str())
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS token nonce missing"))?;
    if !eat_nonce.eq_ignore_ascii_case(request_nonce) {
        return Err(gpu_verification_error("NVIDIA NRAS token nonce mismatch"));
    }
    let verdict = parse_nras_overall_claims(&overall)?;
    let submods = overall
        .get("submods")
        .and_then(|value| value.as_object())
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS submodules missing"))?;
    let gpu_tokens = entries
        .get(1)
        .and_then(|entry| entry.as_object())
        .ok_or_else(|| gpu_verification_error("NVIDIA NRAS GPU tokens missing"))?;
    if gpu_tokens.is_empty() || submods.len() != gpu_tokens.len() {
        return Err(gpu_verification_error(
            "NVIDIA NRAS GPU token count mismatch",
        ));
    }

    let mut gpus = Vec::with_capacity(gpu_tokens.len());
    for (gpu_id, token) in gpu_tokens {
        let jwt = token
            .as_str()
            .ok_or_else(|| gpu_verification_error("invalid NVIDIA NRAS GPU token"))?;
        let digest = submods
            .get(gpu_id)
            .and_then(|value| value.as_array())
            .filter(|entry| {
                entry.len() == 2 && entry.first().and_then(|v| v.as_str()) == Some("DIGEST")
            })
            .and_then(|entry| entry.get(1).and_then(|v| v.as_array()))
            .filter(|entry| {
                entry.len() == 2 && entry.first().and_then(|v| v.as_str()) == Some("SHA-256")
            })
            .and_then(|entry| entry.get(1).and_then(|v| v.as_str()))
            .ok_or_else(|| gpu_verification_error("invalid NVIDIA NRAS submodule digest"))?;
        let actual_digest = sha2::Sha256::digest(jwt.as_bytes());
        if !digest.eq_ignore_ascii_case(&hex::encode(actual_digest)) {
            return Err(gpu_verification_error(
                "NVIDIA NRAS submodule digest mismatch",
            ));
        }
        let claims = verify_nras_token(jwt, jwks)?;
        if claims
            .get("eat_nonce")
            .and_then(|value| value.as_str())
            .is_some_and(|nonce| !nonce.eq_ignore_ascii_case(request_nonce))
        {
            return Err(gpu_verification_error(
                "NVIDIA NRAS GPU token nonce mismatch",
            ));
        }
        gpus.push(gpu_diagnostic_from_claims(gpu_id.clone(), &claims));
    }
    Ok((verdict, gpus))
}

/// Decode a NRAS JWT payload into its claims map.
///
/// The overall and per-GPU EATs have different claim schemas; this parser
/// stays schema-agnostic for synthetic fixture tests.
///
/// Used only by diagnostic parser tests. Production verification uses
/// `verify_nras_token` before consuming any claims.
#[cfg(test)]
fn decode_nras_jwt_claims(
    jwt: &str,
) -> Result<serde_json::Map<String, serde_json::Value>, AttestationVerificationError> {
    let parts: Vec<&str> = jwt.split('.').collect();
    if parts.len() < 2 {
        return Err(AttestationVerificationError::GpuVerificationFailed(
            "invalid JWT format from NRAS".to_string(),
        ));
    }

    use base64::Engine;
    let payload_bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(parts[1])
        .map_err(|e| {
            AttestationVerificationError::GpuVerificationFailed(format!(
                "failed to decode JWT payload: {e}"
            ))
        })?;

    let payload: serde_json::Value = serde_json::from_slice(&payload_bytes).map_err(|e| {
        AttestationVerificationError::GpuVerificationFailed(format!(
            "failed to parse JWT payload JSON: {e}"
        ))
    })?;

    // Pattern-match to take ownership of the inner Map without cloning, and
    // enumerate the other variants explicitly so a future serde_json change
    // forces us to reconsider the classification.
    match payload {
        serde_json::Value::Object(map) => Ok(map),
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_)
        | serde_json::Value::Array(_) => Err(AttestationVerificationError::GpuVerificationFailed(
            "NRAS JWT payload is not a JSON object".to_string(),
        )),
    }
}

/// Decode the overall NRAS EAT and return the verdict string.
///
/// Only valid for `body[0][1]` — per-GPU EATs do *not* contain
/// `x-nvidia-overall-att-result` (they have the per-check booleans instead),
/// so calling this on a per-GPU JWT will return a "verdict not found" error.
#[cfg(test)]
fn parse_nras_overall(jwt: &str) -> Result<String, AttestationVerificationError> {
    parse_nras_overall_claims(&decode_nras_jwt_claims(jwt)?)
}

fn parse_nras_overall_claims(
    claims: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, AttestationVerificationError> {
    let result = claims.get("x-nvidia-overall-att-result").ok_or_else(|| {
        AttestationVerificationError::GpuVerificationFailed(
            "x-nvidia-overall-att-result not found in NRAS JWT".to_string(),
        )
    })?;

    // NRAS returns either boolean true/false or string "PASS"/"FAIL"
    let verdict = match result {
        serde_json::Value::Bool(b) => if *b { "PASS" } else { "FAIL" }.to_string(),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null
        | serde_json::Value::Number(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => result.to_string(),
    };

    Ok(verdict)
}

/// Collect the names of `x-nvidia-gpu-*` boolean checks that returned `false`
/// in a single per-GPU claims map. Sorted for stable log output.
///
/// We only consider keys with the `x-nvidia-gpu-` prefix because NRAS also
/// emits non-check booleans (e.g. `secboot`) whose `false` value is a piece
/// of state, not a check failure.
fn nras_failed_checks(claims: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    let mut out: Vec<String> = claims
        .iter()
        .filter_map(|(key, value)| match value {
            serde_json::Value::Bool(false) if key.starts_with("x-nvidia-gpu-") => Some(key.clone()),
            // Listed explicitly so a future serde_json variant addition forces
            // a compile-time decision rather than silently slipping through.
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::String(_)
            | serde_json::Value::Array(_)
            | serde_json::Value::Object(_) => None,
        })
        .collect();
    out.sort();
    out
}

/// Read a string-typed NRAS claim, if present. Returns a borrow into the
/// caller-owned claims map — no allocation on the failure path.
fn nras_str_claim<'a>(
    claims: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a str> {
    claims.get(key).and_then(|v| v.as_str())
}

/// `x-nvidia-error-details` payload that appears on per-GPU JWTs when
/// NRAS rejected that GPU's evidence (e.g. signature mismatch, nonce
/// mismatch). Only emitted when there's a hard rejection — happy-path
/// JWTs use the boolean `x-nvidia-gpu-*` claims instead.
#[derive(Debug, Default, Clone)]
struct NrasGpuError {
    /// Numeric code (e.g. 4010 for `NONCE_NOT_MATCHING`, 4013 for
    /// `INVALID_EVIDENCE_SIGNATURE`).
    code: Option<i64>,
    /// Short machine-readable identifier (e.g. `NONCE_NOT_MATCHING`).
    message: Option<String>,
    /// Long human-readable description.
    description: Option<String>,
}

impl NrasGpuError {
    /// One-line label for log lists: prefer the short message, fall back to
    /// description, fall back to the code.
    fn short_label(&self) -> String {
        if let Some(m) = &self.message {
            return m.clone();
        }
        if let Some(d) = &self.description {
            return d.clone();
        }
        if let Some(c) = self.code {
            return format!("code:{c}");
        }
        "unknown_error".to_string()
    }

    fn is_present(&self) -> bool {
        self.code.is_some() || self.message.is_some() || self.description.is_some()
    }
}

fn parse_nras_gpu_error(claims: &serde_json::Map<String, serde_json::Value>) -> NrasGpuError {
    let Some(obj) = claims
        .get("x-nvidia-error-details")
        .and_then(|v| v.as_object())
    else {
        return NrasGpuError::default();
    };
    NrasGpuError {
        code: obj.get("code").and_then(|v| v.as_i64()),
        message: obj
            .get("message")
            .and_then(|v| v.as_str())
            .map(String::from),
        description: obj
            .get("description")
            .and_then(|v| v.as_str())
            .map(String::from),
    }
}

/// Diagnostic claims extracted from one GPU's EAT JWT.
///
/// NRAS uses one of two per-GPU JWT shapes depending on whether the GPU's
/// evidence verified successfully:
///
/// - **Pass shape:** `hwmodel`, `x-nvidia-gpu-driver-version`,
///   `x-nvidia-gpu-vbios-version`, and the 17 `x-nvidia-gpu-*` boolean
///   checks (some of which may be `false` even on an overall-PASS verdict).
/// - **Fail shape:** none of the above — just the JWT envelope plus an
///   `x-nvidia-error-details` object carrying a code, short message, and
///   description (e.g. `4013 / INVALID_EVIDENCE_SIGNATURE`).
///
/// We extract whichever is present; both are valuable for triage.
#[derive(Debug, Default, Clone)]
struct GpuDiagnostic {
    #[allow(dead_code, reason = "Used by GPU diagnostic fixture assertions")]
    gpu_id: String,
    hwmodel: Option<String>,
    driver_version: Option<String>,
    vbios_version: Option<String>,
    warning: Option<String>,
    failed_checks: Vec<String>,
    error: NrasGpuError,
}

impl GpuDiagnostic {
    /// A GPU "failed" if it has either a hard error from NRAS or any
    /// `x-nvidia-gpu-*: false` boolean check.
    fn is_failed(&self) -> bool {
        self.error.is_present() || !self.failed_checks.is_empty()
    }
}

fn gpu_diagnostic_from_claims(
    gpu_id: String,
    claims: &serde_json::Map<String, serde_json::Value>,
) -> GpuDiagnostic {
    GpuDiagnostic {
        gpu_id,
        hwmodel: nras_str_claim(claims, "hwmodel").map(String::from),
        driver_version: nras_str_claim(claims, "x-nvidia-gpu-driver-version").map(String::from),
        vbios_version: nras_str_claim(claims, "x-nvidia-gpu-vbios-version").map(String::from),
        warning: nras_str_claim(claims, "x-nvidia-attestation-warning").map(String::from),
        failed_checks: nras_failed_checks(claims),
        error: parse_nras_gpu_error(claims),
    }
}

/// Parse unsigned synthetic fixtures for diagnostic extraction tests.
#[cfg(test)]
fn parse_per_gpu_diagnostics(body: &serde_json::Value) -> Vec<GpuDiagnostic> {
    let Some(arr) = body.as_array() else {
        return Vec::new();
    };
    let Some(map) = arr.get(1).and_then(|v| v.as_object()) else {
        return Vec::new();
    };

    let mut out: Vec<GpuDiagnostic> = map
        .iter()
        .filter_map(|(gpu_id, jwt_value)| {
            let jwt = jwt_value.as_str()?;
            let claims = decode_nras_jwt_claims(jwt).ok()?;
            Some(gpu_diagnostic_from_claims(gpu_id.clone(), &claims))
        })
        .collect();
    out.sort_by(|a, b| a.gpu_id.cmp(&b.gpu_id));
    out
}

/// Aggregated view across every GPU in an NRAS response, formatted for
/// inclusion in a single log line. Distinct sets are used for metadata so
/// heterogeneous-GPU hosts surface the variance instead of hiding it behind
/// "the first GPU's value".
#[derive(Debug, Default)]
#[allow(
    dead_code,
    reason = "Detailed GPU diagnostics are asserted in verification tests"
)]
struct AggregatedGpuDiagnostics {
    total_gpus: usize,
    failed_gpus: usize,
    hwmodels: Vec<String>,
    driver_versions: Vec<String>,
    vbios_versions: Vec<String>,
    warnings: Vec<String>,
    /// Union of `x-nvidia-gpu-*: false` check names across all GPUs.
    failed_checks: Vec<String>,
    /// Union of NRAS error labels (e.g. `NONCE_NOT_MATCHING`,
    /// `INVALID_EVIDENCE_SIGNATURE`) extracted from per-GPU
    /// `x-nvidia-error-details` objects. Distinct from `failed_checks`
    /// because the two come from different (mutually exclusive) JWT shapes.
    gpu_errors: Vec<String>,
}

fn aggregate_gpu_diagnostics(gpus: &[GpuDiagnostic]) -> AggregatedGpuDiagnostics {
    use std::collections::BTreeSet;
    let mut hwmodels = BTreeSet::new();
    let mut drivers = BTreeSet::new();
    let mut vbios = BTreeSet::new();
    let mut warnings = BTreeSet::new();
    let mut checks = BTreeSet::new();
    let mut errors = BTreeSet::new();
    let mut failed_gpu_count = 0;

    for g in gpus {
        if g.is_failed() {
            failed_gpu_count += 1;
        }
        if let Some(s) = &g.hwmodel {
            hwmodels.insert(s.clone());
        }
        if let Some(s) = &g.driver_version {
            drivers.insert(s.clone());
        }
        if let Some(s) = &g.vbios_version {
            vbios.insert(s.clone());
        }
        if let Some(s) = &g.warning {
            warnings.insert(s.clone());
        }
        for c in &g.failed_checks {
            checks.insert(c.clone());
        }
        if g.error.is_present() {
            errors.insert(g.error.short_label());
        }
    }

    AggregatedGpuDiagnostics {
        total_gpus: gpus.len(),
        failed_gpus: failed_gpu_count,
        hwmodels: hwmodels.into_iter().collect(),
        driver_versions: drivers.into_iter().collect(),
        vbios_versions: vbios.into_iter().collect(),
        warnings: warnings.into_iter().collect(),
        failed_checks: checks.into_iter().collect(),
        gpu_errors: errors.into_iter().collect(),
    }
}

fn format_failure_summary(agg: &AggregatedGpuDiagnostics) -> String {
    let base = "NVIDIA attestation verdict failed";
    if agg.total_gpus == 0 {
        // No per-GPU detail to add.
        return base.to_string();
    }
    let mut s = format!(
        "{base}; {}/{} GPU(s) failed",
        agg.failed_gpus, agg.total_gpus
    );
    if !agg.failed_checks.is_empty() {
        s.push_str(&format!(
            "; failed check kinds: {}",
            agg.failed_checks.len()
        ));
    }
    if !agg.gpu_errors.is_empty() {
        s.push_str(&format!("; gpu error kinds: {}", agg.gpu_errors.len()));
    }
    s
}

#[derive(Debug, thiserror::Error)]
pub enum AttestationVerificationError {
    #[error("missing field in attestation report: {0}")]
    MissingField(String),

    #[error("invalid format: {0}")]
    InvalidFormat(String),

    #[error("TDX quote verification failed: {0}")]
    TdxVerificationFailed(String),

    #[error("SEV-SNP verification failed: {0}")]
    SnpVerificationFailed(String),

    #[error("AMD KDS unavailable for SEV-SNP verification: {0}")]
    SnpKdsUnavailable(String),

    #[error("report data binding mismatch: {0}")]
    ReportDataMismatch(String),

    #[error("RTMR3 replay mismatch: {0}")]
    RtmrMismatch(String),

    #[error("OS image hash mismatch: {0}")]
    ImageHashMismatch(String),

    #[error("GPU evidence verification failed: {0}")]
    GpuVerificationFailed(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use ed25519_dalek::SigningKey;
    use serde_json::json;

    // --- Replica report key event ----------------------------------------

    /// Deterministic test keypair for replica report events.
    fn test_signing_key(seed: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed; 32])
    }

    fn replica_report_key_payload(vk: &VerifyingKey, boot_id: &str) -> ReplicaReportKey {
        ReplicaReportKey {
            key_id: placement::frame::key_id(vk),
            public_key_hex: hex::encode(vk.as_bytes()),
            boot_id: boot_id.to_string(),
            host_id: "host-1".to_string(),
        }
    }

    /// `ReplicaReportKey` derives only `Deserialize` (matching the brief), so
    /// tests build the wire JSON by hand rather than serializing the struct.
    fn hex_payload(key: &ReplicaReportKey) -> String {
        let value = json!({
            "key_id": key.key_id,
            "public_key_hex": key.public_key_hex,
            "boot_id": key.boot_id,
            "host_id": key.host_id,
        });
        hex::encode(serde_json::to_vec(&value).unwrap())
    }

    /// The exact shape inference-proxy #274's `event_payload` emits.
    #[test]
    fn payload_from_proxy_274_parses() {
        let vk = test_signing_key(7).verifying_key();
        let json = json!({
            "key_id": placement::frame::key_id(&vk),
            "public_key_hex": hex::encode(vk.as_bytes()),
            "boot_id": "boot-1",
            "host_id": "host-a",
        });
        let parsed = parse_replica_report_key(&hex::encode(serde_json::to_vec(&json).unwrap()))
            .expect("proxy payload parses");
        assert_eq!(parsed.host_id, "host-a");
        assert_eq!(parsed.boot_id, "boot-1");
        assert_eq!(parsed.key_id, placement::frame::key_id(&vk));
    }

    #[test]
    fn old_payload_with_model_still_parses_ignoring_extras() {
        let vk = test_signing_key(8).verifying_key();
        let json = json!({
            "key_id": placement::frame::key_id(&vk),
            "public_key_hex": hex::encode(vk.as_bytes()),
            "boot_id": "boot-1",
            "host_id": "host-a",
            "model": "some/model",
            "replica_ids": ["r1", "r2"],
        });
        let parsed = parse_replica_report_key(&hex::encode(serde_json::to_vec(&json).unwrap()))
            .expect("old payload parses, extras ignored");
        assert_eq!(parsed.host_id, "host-a");
    }

    /// Compute the digest production uses for a runtime event:
    /// `SHA384(event_type_le || ":" || event_name || ":" || payload_bytes)`.
    fn compute_runtime_digest(event_type: u32, name: &str, payload_hex: &str) -> [u8; 48] {
        use sha2::Sha384;
        let payload_bytes = hex::decode(payload_hex).unwrap();
        let mut hasher = Sha384::new();
        sha2::Digest::update(&mut hasher, event_type.to_ne_bytes());
        sha2::Digest::update(&mut hasher, b":");
        sha2::Digest::update(&mut hasher, name.as_bytes());
        sha2::Digest::update(&mut hasher, b":");
        sha2::Digest::update(&mut hasher, &payload_bytes);
        sha2::Digest::finalize(hasher).into()
    }

    /// Build a runtime (dstack) event: digest omitted (empty), so the
    /// production code's optional stored-digest check is skipped and only
    /// the computed digest is chained into RTMR3, matching how the other
    /// tests in this module build fixtures.
    fn runtime_event(name: &str, payload_hex: &str) -> EventLogEntry {
        EventLogEntry {
            digest: String::new(),
            event_type: DSTACK_RUNTIME_EVENT_TYPE,
            event: name.to_string(),
            event_payload: payload_hex.to_string(),
            imr: 3,
        }
    }

    /// Like [`runtime_event`], but with `digest` set to the correctly
    /// computed value, so production's optional stored-digest-matches-payload
    /// check actually runs (rather than being skipped on an empty digest).
    fn runtime_event_with_digest(name: &str, payload_hex: &str) -> EventLogEntry {
        let digest = compute_runtime_digest(DSTACK_RUNTIME_EVENT_TYPE, name, payload_hex);
        EventLogEntry {
            digest: hex::encode(digest),
            event_type: DSTACK_RUNTIME_EVENT_TYPE,
            event: name.to_string(),
            event_payload: payload_hex.to_string(),
            imr: 3,
        }
    }

    /// Build a non-runtime imr==3 event (`event_type != DSTACK_RUNTIME_EVENT_TYPE`)
    /// whose digest is chained into RTMR3 as-is, with no binding to
    /// `event`/`event_payload` — the shape a malicious log author could reuse
    /// (keeping a genuine digest) while relabeling name/payload.
    fn non_runtime_event(name: &str, payload_hex: &str, digest_hex: &str) -> EventLogEntry {
        EventLogEntry {
            digest: digest_hex.to_string(),
            event_type: 0,
            event: name.to_string(),
            event_payload: payload_hex.to_string(),
            imr: 3,
        }
    }

    /// Replay RTMR3 exactly as `verify_rtmr3_and_extract` does (both the
    /// runtime-event computed-digest branch and the non-runtime
    /// stored-digest-as-is branch), to produce a `quoted_rtmr3` that a set of
    /// imr==3 events will verify against.
    fn replay_rtmr3(events: &[EventLogEntry]) -> [u8; 48] {
        use sha2::Sha384;
        let mut rtmr3 = [0u8; 48];
        for event in events {
            if event.imr != 3 {
                continue;
            }
            let digest_bytes: Vec<u8> = if event.event_type == DSTACK_RUNTIME_EVENT_TYPE {
                compute_runtime_digest(event.event_type, &event.event, &event.event_payload)
                    .to_vec()
            } else {
                hex::decode(&event.digest).unwrap()
            };

            let mut hasher = Sha384::new();
            sha2::Digest::update(&mut hasher, rtmr3);
            sha2::Digest::update(&mut hasher, digest_bytes);
            rtmr3.copy_from_slice(&sha2::Digest::finalize(hasher));
        }
        rtmr3
    }

    fn verifier() -> AttestationVerifier {
        AttestationVerifier::new(HashSet::new(), None, false)
    }

    fn event_log_report(events: &[EventLogEntry]) -> serde_json::Map<String, serde_json::Value> {
        let entries: Vec<serde_json::Value> = events
            .iter()
            .map(|e| {
                json!({
                    "digest": e.digest,
                    "event_type": e.event_type,
                    "event": e.event,
                    "event_payload": e.event_payload,
                    "imr": e.imr,
                })
            })
            .collect();
        let mut report = serde_json::Map::new();
        report.insert("event_log".to_string(), json!(entries));
        report
    }

    #[test]
    fn replica_key_event_is_parsed_and_last_wins() {
        let vk_stale = test_signing_key(7).verifying_key();
        let vk_current = test_signing_key(9).verifying_key();
        let stale = replica_report_key_payload(&vk_stale, "boot-stale");
        let current = replica_report_key_payload(&vk_current, "boot-current");

        let events = vec![
            runtime_event("os-image-hash", &hex::encode(b"image-hash-value")),
            runtime_event("compose-hash", &hex::encode(b"compose-hash-value")),
            ready(),
            // Digest set to the computed value, so the stored-digest-matches
            // check runs alongside the key event, not just the computed one.
            runtime_event_with_digest(placement::consts::KEY_EVENT, &hex_payload(&stale)),
            runtime_event_with_digest(placement::consts::KEY_EVENT, &hex_payload(&current)),
        ];
        let rtmr3 = replay_rtmr3(&events);
        let report = event_log_report(&events);

        let result = verifier()
            .verify_rtmr3_and_extract(&report, &rtmr3)
            .unwrap();
        assert_eq!(result.replica_report_key, Some(current));
    }

    fn ready() -> EventLogEntry {
        runtime_event("system-ready", "")
    }

    fn extract_err(events: &[EventLogEntry]) -> AttestationVerificationError {
        verifier()
            .verify_rtmr3_and_extract(&event_log_report(events), &replay_rtmr3(events))
            .err()
            .expect("expected rejection")
    }

    fn extract_ok(events: &[EventLogEntry]) -> EventLogData {
        verifier()
            .verify_rtmr3_and_extract(&event_log_report(events), &replay_rtmr3(events))
            .unwrap()
    }

    fn hexb(b: &[u8]) -> String {
        hex::encode(b)
    }

    #[test]
    fn non_runtime_rtmr3_event_is_rejected() {
        let events = vec![
            runtime_event("os-image-hash", &hexb(b"image")),
            non_runtime_event("anything", &hexb(b"x"), &hexb(b"digest")),
            ready(),
        ];
        let err = extract_err(&events);
        assert!(
            matches!(&err, AttestationVerificationError::InvalidFormat(m)
            if m.contains("non-runtime event in RTMR3")),
            "{err:?}"
        );
    }

    #[test]
    fn demoted_boot_event_plus_injected_event_is_rejected() {
        // Genuine boot event demoted to non-runtime (digest kept) while a
        // runtime event with an allowlisted value is appended.
        let genuine = compute_runtime_digest(
            DSTACK_RUNTIME_EVENT_TYPE,
            "os-image-hash",
            &hexb(b"real-image"),
        );
        let events = vec![
            non_runtime_event("os-image-hash", &hexb(b"real-image"), &hex::encode(genuine)),
            ready(),
            runtime_event("os-image-hash", &hexb(b"allowlisted-image")),
        ];
        let err = extract_err(&events);
        assert!(
            matches!(&err, AttestationVerificationError::InvalidFormat(m)
            if m.contains("non-runtime event in RTMR3")),
            "{err:?}"
        );
    }

    #[test]
    fn post_ready_measurement_events_are_ignored() {
        let events = vec![
            runtime_event("os-image-hash", &hexb(b"image-hash-value")),
            runtime_event("compose-hash", &hexb(b"compose-hash-value")),
            ready(),
            runtime_event("os-image-hash", &hexb(b"attacker-image")),
            runtime_event("compose-hash", &hexb(b"attacker-compose")),
        ];
        let r = extract_ok(&events);
        assert_eq!(r.os_image_hash, Some(hexb(b"image-hash-value")));
        assert_eq!(r.compose_hash, Some(hexb(b"compose-hash-value")));
    }

    #[test]
    fn post_ready_measurement_without_boot_value_stays_none() {
        // A post-boot workload cannot supply a missing boot measurement.
        let r = extract_ok(&[ready(), runtime_event("os-image-hash", &hexb(b"x"))]);
        assert_eq!(r.os_image_hash, None);
    }

    #[test]
    fn duplicate_os_image_hash_in_boot_window_is_rejected() {
        let err = extract_err(&[
            runtime_event("os-image-hash", &hexb(b"a")),
            runtime_event("os-image-hash", &hexb(b"b")),
            ready(),
        ]);
        assert!(
            matches!(&err, AttestationVerificationError::InvalidFormat(m)
            if m.contains("duplicate os-image-hash")),
            "{err:?}"
        );
    }

    #[test]
    fn duplicate_compose_hash_in_boot_window_is_rejected() {
        let err = extract_err(&[
            runtime_event("compose-hash", &hexb(b"a")),
            runtime_event("compose-hash", &hexb(b"b")),
            ready(),
        ]);
        assert!(
            matches!(&err, AttestationVerificationError::InvalidFormat(m)
            if m.contains("duplicate compose-hash")),
            "{err:?}"
        );
    }

    #[test]
    fn identical_duplicate_boot_measurements_are_rejected() {
        // Strict at-most-once: even byte-identical payloads are rejected.
        for name in ["os-image-hash", "compose-hash"] {
            let err = extract_err(&[
                runtime_event(name, &hexb(b"same")),
                runtime_event(name, &hexb(b"same")),
                ready(),
            ]);
            assert!(
                matches!(&err, AttestationVerificationError::InvalidFormat(m)
                if m.contains(&format!("duplicate {name}"))),
                "{name}: {err:?}"
            );
        }
    }

    #[test]
    fn missing_system_ready_is_rejected() {
        let err = extract_err(&[runtime_event("os-image-hash", &hexb(b"a"))]);
        assert!(
            matches!(&err, AttestationVerificationError::InvalidFormat(m)
            if m.contains("no system-ready event in RTMR3")),
            "{err:?}"
        );
    }

    #[test]
    fn key_event_before_system_ready_is_ignored() {
        let key = replica_report_key_payload(&test_signing_key(7).verifying_key(), "boot-1");
        let r = extract_ok(&[
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&key)),
            ready(),
        ]);
        assert_eq!(r.replica_report_key, None);
    }

    #[test]
    fn missing_boot_image_hash_fails_enforced_allowlist() {
        let allowed = hexb(b"allowlisted-image-hash");
        let v = AttestationVerifier::new(HashSet::from([allowed.clone()]), None, false);
        // Only a post-boot (ignored) event carries the allowlisted value.
        let events = vec![ready(), runtime_event("os-image-hash", &allowed)];
        let data = v
            .verify_rtmr3_and_extract(&event_log_report(&events), &replay_rtmr3(&events))
            .unwrap();
        let err = v
            .check_os_image_hash(data.os_image_hash.as_deref())
            .unwrap_err();
        assert!(
            matches!(&err, AttestationVerificationError::ImageHashMismatch(m)
                if m.contains("no os-image-hash in event log")),
            "unexpected error: {err:?}"
        );

        // A genuine boot-window event with the same payload passes.
        let events = vec![runtime_event("os-image-hash", &allowed), ready()];
        let data = v
            .verify_rtmr3_and_extract(&event_log_report(&events), &replay_rtmr3(&events))
            .unwrap();
        v.check_os_image_hash(data.os_image_hash.as_deref())
            .unwrap();
    }

    #[test]
    fn image_hash_outside_enforced_allowlist_is_rejected() {
        let v = AttestationVerifier::new(HashSet::from([hexb(b"allowlisted-image")]), None, false);
        let events = vec![
            runtime_event("os-image-hash", &hexb(b"other-image")),
            ready(),
        ];
        let data = v
            .verify_rtmr3_and_extract(&event_log_report(&events), &replay_rtmr3(&events))
            .unwrap();
        let err = v
            .check_os_image_hash(data.os_image_hash.as_deref())
            .unwrap_err();
        assert!(
            matches!(&err, AttestationVerificationError::ImageHashMismatch(m)
                if m.contains("not in allowed list")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn realistic_prod_ordered_log_passes() {
        let key = replica_report_key_payload(&test_signing_key(7).verifying_key(), "boot-1");
        let events = vec![
            runtime_event("system-preparing", ""),
            runtime_event("app-id", &hexb(b"app")),
            runtime_event("compose-hash", &hexb(b"compose-hash-value")),
            runtime_event("instance-id", &hexb(b"inst")),
            runtime_event("boot-mr-done", ""),
            runtime_event("mr-kms", &hexb(b"kms")),
            runtime_event("os-image-hash", &hexb(b"image-hash-value")),
            runtime_event("key-provider", &hexb(b"kp")),
            runtime_event("storage-fs", &hexb(b"zfs")),
            ready(),
            runtime_event_with_digest(placement::consts::KEY_EVENT, &hex_payload(&key)),
        ];
        let r = extract_ok(&events);
        assert_eq!(r.os_image_hash, Some(hexb(b"image-hash-value")));
        assert_eq!(r.compose_hash, Some(hexb(b"compose-hash-value")));
        assert_eq!(r.replica_report_key, Some(key));
    }

    #[test]
    fn key_event_outside_rtmr3_is_ignored() {
        let vk = test_signing_key(7).verifying_key();
        let key = replica_report_key_payload(&vk, "boot-1");
        let mut imr2_key_event = runtime_event(placement::consts::KEY_EVENT, &hex_payload(&key));
        imr2_key_event.imr = 2;
        // At least one imr==3 event is required for replay to succeed.
        let os_event = runtime_event("os-image-hash", &hex::encode(b"image-hash-value"));

        let events = vec![imr2_key_event, os_event, ready()];
        let rtmr3 = replay_rtmr3(&events);
        let report = event_log_report(&events);

        let result = verifier()
            .verify_rtmr3_and_extract(&report, &rtmr3)
            .unwrap();
        assert_eq!(result.replica_report_key, None);
    }

    #[test]
    fn unknown_event_still_verifies() {
        let vk = test_signing_key(7).verifying_key();
        let key = replica_report_key_payload(&vk, "boot-1");

        let events = vec![
            runtime_event("os-image-hash", &hex::encode(b"image-hash-value")),
            runtime_event("compose-hash", &hex::encode(b"compose-hash-value")),
            runtime_event("some-unrecognized-future-event", &hex::encode(b"anything")),
            ready(),
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&key)),
        ];
        let rtmr3 = replay_rtmr3(&events);
        let report = event_log_report(&events);

        // RTMR3 replay must still succeed with an extra, unknown event
        // mixed into the log, and known extraction still works.
        let result = verifier()
            .verify_rtmr3_and_extract(&report, &rtmr3)
            .unwrap();
        assert_eq!(
            result.os_image_hash.as_deref(),
            Some(hex::encode(b"image-hash-value")).as_deref()
        );
        assert_eq!(result.replica_report_key, Some(key));
    }

    #[test]
    fn malformed_key_payload_is_ignored_not_fatal() {
        let vk = test_signing_key(7).verifying_key();
        let valid = replica_report_key_payload(&vk, "boot-valid");

        let mut blank_host = valid.clone();
        blank_host.host_id = " ".to_string();
        let mut blank_boot = valid.clone();
        blank_boot.boot_id.clear();

        let events = vec![
            ready(),
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&valid)),
            // Later event: valid hex, but not valid JSON for ReplicaReportKey.
            runtime_event(placement::consts::KEY_EVENT, &hex::encode(b"not json")),
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&blank_host)),
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&blank_boot)),
        ];
        let rtmr3 = replay_rtmr3(&events);
        let report = event_log_report(&events);

        // Malformed payload must not be fatal to verification, and must not
        // clear the earlier valid key (last VALID event wins).
        let result = verifier()
            .verify_rtmr3_and_extract(&report, &rtmr3)
            .unwrap();
        assert_eq!(result.replica_report_key, Some(valid));
    }

    #[test]
    fn malformed_key_encodings_are_ignored_not_fatal() {
        let vk = test_signing_key(7).verifying_key();
        let valid = replica_report_key_payload(&vk, "boot-valid");

        // A 32-byte value that is not a valid curve point.
        let off_curve = (0u8..=255)
            .map(|b| {
                let mut a = [0u8; 32];
                a[0] = b;
                a[31] = 0x7f;
                a
            })
            .find(|a| VerifyingKey::from_bytes(a).is_err())
            .expect("some 32-byte value must fail point decompression");
        // The identity point decodes but is a weak (low-order) key.
        let mut identity = [0u8; 32];
        identity[0] = 1;

        let with_pk = |pk_hex: String| ReplicaReportKey {
            public_key_hex: pk_hex,
            ..valid.clone()
        };
        let malformed = vec![
            with_pk("zz".repeat(32)),                   // invalid public-key hex
            with_pk(hex::encode(&vk.as_bytes()[..31])), // too short
            with_pk(hex::encode([vk.as_bytes().as_slice(), &[0u8]].concat())), // too long
            with_pk(hex::encode(off_curve)),            // invalid curve point
            with_pk(hex::encode(identity)),             // weak key
            ReplicaReportKey {
                key_id: "0000000000000000".to_string(), // key_id mismatch
                ..valid.clone()
            },
        ];

        let mut events = vec![
            ready(),
            runtime_event(placement::consts::KEY_EVENT, &hex_payload(&valid)),
        ];
        for m in &malformed {
            assert_eq!(parse_replica_report_key(&hex_payload(m)), None);
            events.push(runtime_event(placement::consts::KEY_EVENT, &hex_payload(m)));
        }
        // A payload that is not valid hex parses to no key.
        assert_eq!(parse_replica_report_key("zz"), None);

        let rtmr3 = replay_rtmr3(&events);
        let report = event_log_report(&events);
        let result = verifier()
            .verify_rtmr3_and_extract(&report, &rtmr3)
            .unwrap();
        assert_eq!(result.replica_report_key, Some(valid));
    }

    #[test]
    fn blank_report_key_claims_are_rejected() {
        let vk = test_signing_key(7).verifying_key();
        let valid = replica_report_key_payload(&vk, "boot-valid");
        for blank in ["", " \t\n"] {
            for (field, payload) in [
                (
                    "host_id",
                    ReplicaReportKey {
                        host_id: blank.to_string(),
                        ..valid.clone()
                    },
                ),
                (
                    "boot_id",
                    ReplicaReportKey {
                        boot_id: blank.to_string(),
                        ..valid.clone()
                    },
                ),
            ] {
                assert_eq!(
                    parse_replica_report_key(&hex_payload(&payload)),
                    None,
                    "blank {field} must not produce a trusted report key"
                );
            }
        }
    }

    #[test]
    fn public_key_hashes_to_key_id() {
        let vk = test_signing_key(7).verifying_key();
        let valid = replica_report_key_payload(&vk, "boot-1");
        assert_eq!(
            parse_replica_report_key(&hex_payload(&valid)),
            Some(valid.clone())
        );

        // A key_id that doesn't hash back to the public key is a mismatch,
        // and must be ignored (-> None), not trusted.
        let mut mismatched = valid;
        mismatched.key_id = "0000000000000000".to_string();
        assert_eq!(parse_replica_report_key(&hex_payload(&mismatched)), None);
    }

    #[test]
    fn weak_public_key_is_rejected() {
        // The compressed identity point decodes as a VerifyingKey but is
        // low-order: a forged signature under it verifies arbitrary bytes.
        let mut identity = [0u8; 32];
        identity[0] = 1;
        let weak = VerifyingKey::from_bytes(&identity).expect("identity decodes");
        assert!(weak.is_weak());
        // key_id is consistent with the key, so only the weak-key check can
        // reject it.
        let payload = replica_report_key_payload(&weak, "boot-1");
        assert_eq!(parse_replica_report_key(&hex_payload(&payload)), None);
    }

    fn make_jwt(payload: serde_json::Value) -> String {
        let header = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(br#"{"alg":"none","typ":"JWT"}"#);
        let body = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&payload).unwrap());
        format!("{header}.{body}.")
    }

    struct SignedNrasFixture {
        key: ring::signature::EcdsaKeyPair,
        jwks: JwkSet,
    }

    impl SignedNrasFixture {
        fn new() -> Self {
            use ring::signature::{KeyPair, ECDSA_P384_SHA384_FIXED_SIGNING};

            let rng = ring::rand::SystemRandom::new();
            let pkcs8 = ring::signature::EcdsaKeyPair::generate_pkcs8(
                &ECDSA_P384_SHA384_FIXED_SIGNING,
                &rng,
            )
            .expect("test key generation");
            let key = ring::signature::EcdsaKeyPair::from_pkcs8(
                &ECDSA_P384_SHA384_FIXED_SIGNING,
                pkcs8.as_ref(),
                &rng,
            )
            .expect("test key parse");
            let public = key.public_key().as_ref();
            assert_eq!(public.len(), 97);
            let x = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&public[1..49]);
            let y = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&public[49..97]);
            let jwks = serde_json::from_value(json!({
                "keys": [{"kty": "EC", "crv": "P-384", "kid": "synthetic-key", "x": x, "y": y}]
            }))
            .expect("test JWKS");
            Self { key, jwks }
        }

        fn sign(&self, claims: serde_json::Value) -> String {
            let header = base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(br#"{"alg":"ES384","typ":"JWT","kid":"synthetic-key"}"#);
            let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
                .encode(serde_json::to_vec(&claims).expect("test claims"));
            let message = format!("{header}.{payload}");
            let signature = self
                .key
                .sign(&ring::rand::SystemRandom::new(), message.as_bytes())
                .expect("test signature");
            format!(
                "{message}.{}",
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(signature.as_ref())
            )
        }

        fn claims() -> serde_json::Value {
            let now = jsonwebtoken::get_current_timestamp();
            json!({
                "iss": NVIDIA_NRAS_ISSUER,
                "iat": now,
                "nbf": now.saturating_sub(10),
                "exp": now + 300,
                "eat_nonce": "deadbeef",
            })
        }

        fn bundle(&self, mut overall: serde_json::Value) -> serde_json::Value {
            let gpu_jwt = self.sign(Self::claims());
            let digest = hex::encode(sha2::Sha256::digest(gpu_jwt.as_bytes()));
            overall["submods"] = json!({"GPU-0": ["DIGEST", ["SHA-256", digest]]});
            let overall_jwt = self.sign(overall);
            json!([["JWT", overall_jwt], {"GPU-0": gpu_jwt}])
        }
    }

    #[test]
    fn nras_signed_eat_accepts_bound_gpu_token() {
        let fixture = SignedNrasFixture::new();
        let mut overall = SignedNrasFixture::claims();
        overall["x-nvidia-overall-att-result"] = json!(true);
        let body = fixture.bundle(overall);
        let (verdict, gpus) = verify_nras_eat(&body, &fixture.jwks, "DEADBEEF").unwrap();
        assert_eq!(verdict, "PASS");
        assert_eq!(gpus.len(), 1);
    }

    #[tokio::test]
    async fn nras_accepts_large_jwks_and_verifies_signed_evidence() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let fixture = SignedNrasFixture::new();
        let mut jwks = serde_json::to_value(&fixture.jwks).expect("serialize test JWKS");
        let keys = jwks["keys"].as_array_mut().expect("test JWKS keys");
        let mut retained_key = keys[0].clone();
        retained_key["x5c"] = json!(["A".repeat(2200)]);
        for index in 0..200 {
            retained_key["kid"] = json!(format!("retained-{index}"));
            keys.push(retained_key.clone());
        }
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/.well-known/jwks.json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(jwks))
            .mount(&server)
            .await;

        let response = reqwest::get(format!("{}/.well-known/jwks.json", server.uri()))
            .await
            .expect("fetch test JWKS");
        let bytes = read_nras_response(response, MAX_NRAS_JWKS_BYTES)
            .await
            .expect("accept a JWKS with retained certificate chains");
        let jwks = serde_json::from_slice(&bytes).expect("parse test JWKS");
        let mut overall = SignedNrasFixture::claims();
        overall["x-nvidia-overall-att-result"] = json!(true);
        let body = fixture.bundle(overall);
        let (verdict, _) =
            verify_nras_eat(&body, &jwks, "deadbeef").expect("verify signed GPU evidence");
        assert_eq!(verdict, "PASS");
    }

    #[test]
    fn nras_signed_eat_rejects_tampered_overall_and_gpu_tokens() {
        let fixture = SignedNrasFixture::new();
        let mut overall = SignedNrasFixture::claims();
        overall["x-nvidia-overall-att-result"] = json!(true);
        let body = fixture.bundle(overall);

        let mut tampered_overall = body.clone();
        let original = body[0][1].as_str().unwrap();
        let mut parts = original.split('.');
        let header = parts.next().unwrap();
        let payload = parts.next().unwrap();
        let signature = parts.next().unwrap();
        let mut claims: serde_json::Value = serde_json::from_slice(
            &base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(payload)
                .unwrap(),
        )
        .unwrap();
        claims["x-nvidia-overall-att-result"] = json!(false);
        let changed = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&claims).unwrap());
        tampered_overall[0][1] = json!(format!("{header}.{changed}.{signature}"));
        assert!(verify_nras_eat(&tampered_overall, &fixture.jwks, "deadbeef").is_err());

        let mut tampered_gpu = body.clone();
        tampered_gpu[1]["GPU-0"] = json!(fixture.sign(SignedNrasFixture::claims()));
        assert!(verify_nras_eat(&tampered_gpu, &fixture.jwks, "deadbeef").is_err());

        let original_gpu = body[1]["GPU-0"].as_str().unwrap();
        let mut gpu_parts = original_gpu.split('.');
        let gpu_header = gpu_parts.next().unwrap();
        let gpu_payload = gpu_parts.next().unwrap();
        let gpu_signature = gpu_parts.next().unwrap();
        let mut gpu_claims: serde_json::Value = serde_json::from_slice(
            &base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(gpu_payload)
                .unwrap(),
        )
        .unwrap();
        gpu_claims["eat_nonce"] = json!("other-nonce");
        let changed_gpu_payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&gpu_claims).unwrap());
        let changed_gpu = format!("{gpu_header}.{changed_gpu_payload}.{gpu_signature}");
        let mut overall_claims = SignedNrasFixture::claims();
        overall_claims["x-nvidia-overall-att-result"] = json!(true);
        overall_claims["submods"] = json!({
            "GPU-0": ["DIGEST", ["SHA-256", hex::encode(sha2::Sha256::digest(changed_gpu.as_bytes()))]]
        });
        let mut tampered_gpu_signature = body;
        tampered_gpu_signature[0][1] = json!(fixture.sign(overall_claims));
        tampered_gpu_signature[1]["GPU-0"] = json!(changed_gpu);
        assert!(verify_nras_eat(&tampered_gpu_signature, &fixture.jwks, "deadbeef").is_err());
    }

    #[test]
    fn nras_signed_eat_rejects_nonce_issuer_expiry_and_unknown_key() {
        let fixture = SignedNrasFixture::new();
        let mut overall = SignedNrasFixture::claims();
        overall["x-nvidia-overall-att-result"] = json!(true);
        let good = fixture.bundle(overall.clone());
        assert!(verify_nras_eat(&good, &fixture.jwks, "other-nonce").is_err());

        overall["iss"] = json!("https://other.example");
        assert!(
            verify_nras_eat(&fixture.bundle(overall.clone()), &fixture.jwks, "deadbeef").is_err()
        );

        overall["iss"] = json!(NVIDIA_NRAS_ISSUER);
        overall["exp"] = json!(1);
        assert!(verify_nras_eat(&fixture.bundle(overall), &fixture.jwks, "deadbeef").is_err());

        assert!(verify_nras_eat(&good, &JwkSet::default(), "deadbeef").is_err());
        assert!(nras_token_kid(&make_jwt(json!({"iss": NVIDIA_NRAS_ISSUER}))).is_err());
    }

    /// PR4: absent GPU evidence is best-effort for NEAR (`Ok(None)`) but rejected
    /// for an attested third party whose policy requires it. Deterministic — the
    /// absent branch returns before any NRAS call.
    #[tokio::test]
    async fn gpu_evidence_absent_ok_for_near_but_rejected_for_attested3p() {
        use crate::attestation::MeasurementPolicy;
        use std::collections::HashSet;

        let report = serde_json::Map::new(); // no nvidia_payload

        let near = AttestationVerifier::new(HashSet::new(), None, false);
        assert!(
            matches!(near.verify_gpu_evidence(&report, "00").await, Ok(None)),
            "NEAR best-effort: absent GPU evidence -> Ok(None)"
        );

        let a3p = AttestationVerifier::with_policy(
            MeasurementPolicy::attested3p(["abc".to_string()].into_iter().collect::<HashSet<_>>()),
            None,
        );
        let err = a3p
            .verify_gpu_evidence(&report, "00")
            .await
            .expect_err("attested 3p requires GPU evidence");
        assert!(format!("{err}").contains("GPU evidence"));

        // Type-confusion guard: a present-but-non-string nvidia_payload is
        // malformed and MUST error for both tiers — never silently skipped.
        let mut malformed = serde_json::Map::new();
        malformed.insert("nvidia_payload".to_string(), json!({"not": "a string"}));
        for v in [&near, &a3p] {
            let err = v
                .verify_gpu_evidence(&malformed, "00")
                .await
                .expect_err("malformed nvidia_payload must not be treated as absent");
            assert!(format!("{err}").contains("not a string"));
        }
    }

    /// Build a fake NRAS response in the wire format observed in production:
    ///   [["JWT", overall_eat], {"GPU-0": jwt, ...}]
    fn make_nras_response(
        overall: serde_json::Value,
        per_gpu: Vec<(&str, serde_json::Value)>,
    ) -> serde_json::Value {
        let gpus: serde_json::Map<String, serde_json::Value> = per_gpu
            .into_iter()
            .map(|(id, claims)| (id.to_string(), serde_json::Value::String(make_jwt(claims))))
            .collect();
        json!([["JWT", make_jwt(overall)], serde_json::Value::Object(gpus),])
    }

    /// Realistic per-GPU claims, modeled on a captured production NRAS
    /// response. `failed` flips a subset of the boolean checks to `false`.
    ///
    /// Important: real per-GPU EATs do **not** contain
    /// `x-nvidia-overall-att-result` — that claim only appears in the
    /// overall EAT at `body[0][1]`. Including it here would mask the bug
    /// class where code accidentally reuses an "overall verdict"-style
    /// parser on per-GPU JWTs (which is exactly the miss this PR fixes).
    fn realistic_gpu_claims(
        driver: &str,
        vbios: &str,
        hwmodel: &str,
        failed: &[&str],
    ) -> serde_json::Value {
        let mut obj = json!({
            "iss": "https://nras.attestation.nvidia.com",
            "eat_nonce": "deadbeef",
            "iat": 1_777_893_228_i64,
            "exp": 1_777_896_828_i64,
            "nbf": 1_777_893_228_i64,
            "ueid": "1",
            "jti": "2144daf6-da5e-454c-a7ee-ae7694d07bf4",
            "hwmodel": hwmodel,
            "oemid": "5703",
            "dbgstat": "disabled",
            "secboot": true,
            "measres": "success",
            "x-nvidia-gpu-driver-version": driver,
            "x-nvidia-gpu-vbios-version": vbios,
            "x-nvidia-attestation-warning": null,
            // The 17 boolean checks observed in the captured response,
            // all PASS by default.
            "x-nvidia-gpu-arch-check": true,
            "x-nvidia-gpu-attestation-report-cert-chain-validated": true,
            "x-nvidia-gpu-attestation-report-nonce-match": true,
            "x-nvidia-gpu-attestation-report-parsed": true,
            "x-nvidia-gpu-attestation-report-signature-verified": true,
            "x-nvidia-gpu-driver-rim-cert-validated": true,
            "x-nvidia-gpu-driver-rim-fetched": true,
            "x-nvidia-gpu-driver-rim-measurements-available": true,
            "x-nvidia-gpu-driver-rim-schema-validated": true,
            "x-nvidia-gpu-driver-rim-signature-verified": true,
            "x-nvidia-gpu-vbios-index-no-conflict": true,
            "x-nvidia-gpu-vbios-rim-cert-validated": true,
            "x-nvidia-gpu-vbios-rim-fetched": true,
            "x-nvidia-gpu-vbios-rim-measurements-available": true,
            "x-nvidia-gpu-vbios-rim-schema-validated": true,
            "x-nvidia-gpu-vbios-rim-signature-verified": true,
        });
        let map = obj.as_object_mut().expect("object");
        for f in failed {
            map.insert((*f).to_string(), json!(false));
        }
        obj
    }

    #[test]
    fn parse_nras_overall_pass_boolean() {
        let jwt = make_jwt(json!({"x-nvidia-overall-att-result": true}));
        assert_eq!(parse_nras_overall(&jwt).unwrap(), "PASS");
    }

    #[test]
    fn parse_nras_overall_fail_string() {
        let jwt = make_jwt(json!({"x-nvidia-overall-att-result": "FAIL"}));
        assert_eq!(parse_nras_overall(&jwt).unwrap(), "FAIL");
    }

    #[test]
    fn parse_nras_overall_fail_boolean() {
        let jwt = make_jwt(json!({"x-nvidia-overall-att-result": false}));
        assert_eq!(parse_nras_overall(&jwt).unwrap(), "FAIL");
    }

    #[test]
    fn parse_nras_overall_missing_verdict_errors() {
        // A per-GPU EAT lacks `x-nvidia-overall-att-result` — feeding one
        // to the overall parser must fail loudly so callers don't silently
        // dispatch the wrong parser. (The previous version of this PR did
        // exactly that for per-GPU JWTs.)
        let jwt = make_jwt(realistic_gpu_claims(
            "570.172.08",
            "96.00.CF.00.02",
            "GH100",
            &[],
        ));
        let err = parse_nras_overall(&jwt).unwrap_err();
        assert!(
            err.to_string()
                .contains("x-nvidia-overall-att-result not found"),
            "{err}"
        );
    }

    #[test]
    fn decode_nras_jwt_claims_works_for_per_gpu_eat() {
        // Per-GPU EAT — no `x-nvidia-overall-att-result`. The claims
        // decoder must accept it.
        let jwt = make_jwt(realistic_gpu_claims(
            "570.172.08",
            "96.00.CF.00.02",
            "GH100",
            &["x-nvidia-gpu-driver-rim-fetched"],
        ));
        let claims = decode_nras_jwt_claims(&jwt).expect("decode");
        assert_eq!(
            claims
                .get("x-nvidia-gpu-driver-rim-fetched")
                .and_then(|v| v.as_bool()),
            Some(false)
        );
        assert_eq!(
            claims.get("hwmodel").and_then(|v| v.as_str()),
            Some("GH100")
        );
    }

    #[test]
    fn nras_failed_checks_only_collects_x_nvidia_gpu_booleans() {
        // Mix of real-shape claims: x-nvidia-gpu-* booleans (the only ones
        // we should pick up), other booleans like `secboot`, string
        // metadata, and a non-x-nvidia-gpu boolean like `measres` (which
        // is actually a string in real NRAS but the test pins behavior
        // even if the schema drifts).
        let claims = json!({
            "x-nvidia-overall-att-result": false,
            "x-nvidia-gpu-driver-rim-fetched": false,
            "x-nvidia-gpu-vbios-rim-cert-validated": false,
            "x-nvidia-gpu-arch-check": true,
            "secboot": false,
            "x-nvidia-gpu-driver-version": "570.172.08",
            "x-nvidia-attestation-warning": null,
        })
        .as_object()
        .unwrap()
        .clone();
        assert_eq!(
            nras_failed_checks(&claims),
            vec![
                "x-nvidia-gpu-driver-rim-fetched".to_string(),
                "x-nvidia-gpu-vbios-rim-cert-validated".to_string(),
            ]
        );
    }

    #[test]
    fn nras_failed_checks_empty_when_all_pass() {
        let claims = realistic_gpu_claims("570.172.08", "96.00.CF.00.02", "GH100", &[])
            .as_object()
            .unwrap()
            .clone();
        assert!(nras_failed_checks(&claims).is_empty());
    }

    #[test]
    fn parse_per_gpu_diagnostics_extracts_versions_and_failed_checks() {
        // Two GPUs: one healthy, one with two failed checks. Same driver
        // and hwmodel, different VBIOS to exercise the distinct-set
        // aggregation path.
        let body = make_nras_response(
            json!({"x-nvidia-overall-att-result": false}),
            vec![
                (
                    "GPU-0",
                    realistic_gpu_claims("570.172.08", "96.00.CF.00.02", "GH100", &[]),
                ),
                (
                    "GPU-1",
                    realistic_gpu_claims(
                        "570.172.08",
                        "96.00.CF.00.99",
                        "GH100",
                        &[
                            "x-nvidia-gpu-driver-rim-fetched",
                            "x-nvidia-gpu-vbios-rim-fetched",
                        ],
                    ),
                ),
            ],
        );
        let gpus = parse_per_gpu_diagnostics(&body);
        assert_eq!(gpus.len(), 2);
        // Sorted by gpu_id.
        assert_eq!(gpus[0].gpu_id, "GPU-0");
        assert_eq!(gpus[1].gpu_id, "GPU-1");
        assert_eq!(gpus[0].failed_checks.len(), 0);
        assert_eq!(
            gpus[1].failed_checks,
            vec![
                "x-nvidia-gpu-driver-rim-fetched".to_string(),
                "x-nvidia-gpu-vbios-rim-fetched".to_string(),
            ]
        );
        assert_eq!(gpus[0].driver_version.as_deref(), Some("570.172.08"));
        assert_eq!(gpus[1].vbios_version.as_deref(), Some("96.00.CF.00.99"));
        assert_eq!(gpus[0].hwmodel.as_deref(), Some("GH100"));
    }

    #[test]
    fn parse_per_gpu_diagnostics_returns_empty_when_body_shape_unexpected() {
        // body missing index 1
        assert!(parse_per_gpu_diagnostics(&json!([["JWT", "x.y.z"]])).is_empty());
        // body[1] not an object
        assert!(parse_per_gpu_diagnostics(&json!([["JWT", "x.y.z"], "wat"])).is_empty());
        // body not an array
        assert!(parse_per_gpu_diagnostics(&json!({"foo": "bar"})).is_empty());
    }

    #[test]
    fn parse_per_gpu_diagnostics_skips_unparseable_jwt_entries() {
        // GPU-0's JWT is malformed; GPU-1 is valid. We should still get
        // GPU-1 back (best-effort diagnostic).
        let body = json!([
            ["JWT", "x.y.z"],
            {
                "GPU-0": "not-a-jwt",
                "GPU-1": make_jwt(realistic_gpu_claims("570.172.08", "96.00.CF.00.02", "GH100", &["x-nvidia-gpu-driver-rim-fetched"])),
            }
        ]);
        let gpus = parse_per_gpu_diagnostics(&body);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].gpu_id, "GPU-1");
        assert_eq!(gpus[0].failed_checks.len(), 1);
    }

    #[test]
    fn aggregate_gpu_diagnostics_dedupes_metadata_and_unions_failed_checks() {
        let gpus = vec![
            GpuDiagnostic {
                gpu_id: "GPU-0".into(),
                hwmodel: Some("GH100".into()),
                driver_version: Some("570.172.08".into()),
                vbios_version: Some("96.00.CF.00.02".into()),
                warning: None,
                failed_checks: vec!["x-nvidia-gpu-driver-rim-fetched".into()],
                error: NrasGpuError::default(),
            },
            GpuDiagnostic {
                gpu_id: "GPU-1".into(),
                hwmodel: Some("GH100".into()), // same hwmodel — should dedupe
                driver_version: Some("570.172.08".into()), // same driver
                vbios_version: Some("96.00.CF.00.99".into()), // distinct vbios
                warning: Some("clock skew".into()),
                failed_checks: vec![
                    "x-nvidia-gpu-driver-rim-fetched".into(), // overlap with GPU-0
                    "x-nvidia-gpu-vbios-rim-fetched".into(),
                ],
                error: NrasGpuError::default(),
            },
            GpuDiagnostic {
                gpu_id: "GPU-2".into(),
                hwmodel: Some("GH100".into()),
                driver_version: Some("570.172.08".into()),
                vbios_version: Some("96.00.CF.00.02".into()),
                warning: None,
                failed_checks: vec![], // not failed
                error: NrasGpuError::default(),
            },
        ];
        let agg = aggregate_gpu_diagnostics(&gpus);
        assert_eq!(agg.total_gpus, 3);
        assert_eq!(agg.failed_gpus, 2);
        assert_eq!(agg.hwmodels, vec!["GH100".to_string()]);
        assert_eq!(agg.driver_versions, vec!["570.172.08".to_string()]);
        assert_eq!(
            agg.vbios_versions,
            vec!["96.00.CF.00.02".to_string(), "96.00.CF.00.99".to_string()]
        );
        assert_eq!(agg.warnings, vec!["clock skew".to_string()]);
        assert_eq!(
            agg.failed_checks,
            vec![
                "x-nvidia-gpu-driver-rim-fetched".to_string(),
                "x-nvidia-gpu-vbios-rim-fetched".to_string(),
            ]
        );
        assert!(agg.gpu_errors.is_empty());
    }

    #[test]
    fn aggregate_gpu_diagnostics_counts_error_only_gpus_as_failed_and_dedupes_errors() {
        // Mirrors the real-world FAIL shape: failing GPUs have ONLY the
        // x-nvidia-error-details payload — no version metadata, no
        // boolean checks. Same error code on multiple GPUs (e.g. the
        // captured nonce-mismatch case where every GPU got 4010) should
        // collapse to one entry in `gpu_errors`.
        let make_err = |id: &str, msg: &str| GpuDiagnostic {
            gpu_id: id.into(),
            error: NrasGpuError {
                code: Some(4010),
                message: Some(msg.into()),
                description: None,
            },
            ..GpuDiagnostic::default()
        };
        let gpus = vec![
            make_err("GPU-0", "NONCE_NOT_MATCHING"),
            make_err("GPU-1", "NONCE_NOT_MATCHING"),
            make_err("GPU-2", "NONCE_NOT_MATCHING"),
        ];
        let agg = aggregate_gpu_diagnostics(&gpus);
        assert_eq!(agg.total_gpus, 3);
        assert_eq!(agg.failed_gpus, 3);
        assert!(agg.failed_checks.is_empty());
        assert_eq!(agg.gpu_errors, vec!["NONCE_NOT_MATCHING".to_string()]);
        // No version metadata extracted from error-only GPUs — that's
        // expected and documented.
        assert!(agg.hwmodels.is_empty());
        assert!(agg.driver_versions.is_empty());
    }

    #[test]
    fn format_failure_summary_includes_gpu_count_and_checks() {
        let agg = AggregatedGpuDiagnostics {
            total_gpus: 8,
            failed_gpus: 2,
            failed_checks: vec![
                "x-nvidia-gpu-driver-rim-fetched".into(),
                "x-nvidia-gpu-vbios-rim-fetched".into(),
            ],
            ..Default::default()
        };
        let s = format_failure_summary(&agg);
        assert_eq!(
            s,
            "NVIDIA attestation verdict failed; 2/8 GPU(s) failed; failed check kinds: 2"
        );
    }

    #[test]
    fn format_failure_summary_handles_no_per_gpu_detail() {
        // body[1] missing entirely → no per-GPU diagnostic available.
        let agg = AggregatedGpuDiagnostics::default();
        assert_eq!(
            format_failure_summary(&agg),
            "NVIDIA attestation verdict failed"
        );
    }

    /// Realistic per-GPU FAIL claims, modeled on a captured production
    /// NRAS response from a tampered-evidence rejection. NRAS strips
    /// every diagnostic claim and replaces them with a single
    /// `x-nvidia-error-details` object — no `hwmodel`, no driver/vbios
    /// version, no per-check booleans.
    fn realistic_failed_gpu_claims(
        code: i64,
        message: &str,
        description: &str,
    ) -> serde_json::Value {
        json!({
            "iss": "https://nras.attestation.nvidia.com",
            "iat": 1_777_896_875_i64,
            "exp": 1_777_900_475_i64,
            "nbf": 1_777_896_875_i64,
            "jti": "deadbeef",
            "x-nvidia-error-details": {
                "code": code,
                "fieldName": null,
                "httpStatus": "400 BAD_REQUEST",
                "description": description,
                "message": message,
            }
        })
    }

    #[test]
    fn parse_per_gpu_diagnostics_extracts_error_details() {
        // 8 GPUs, all rejected with NONCE_NOT_MATCHING — the captured
        // shape from the production-style nonce mismatch case.
        let per_gpu: Vec<(&str, serde_json::Value)> = (0..8)
            .map(|i| {
                let id = [
                    "GPU-0", "GPU-1", "GPU-2", "GPU-3", "GPU-4", "GPU-5", "GPU-6", "GPU-7",
                ][i];
                (
                    id,
                    realistic_failed_gpu_claims(
                        4010,
                        "NONCE_NOT_MATCHING",
                        "Nonce from request is not matching with evidence nonce ",
                    ),
                )
            })
            .collect();
        let body = make_nras_response(json!({"x-nvidia-overall-att-result": false}), per_gpu);
        let gpus = parse_per_gpu_diagnostics(&body);
        assert_eq!(gpus.len(), 8);
        for g in &gpus {
            assert!(g.is_failed(), "{}", g.gpu_id);
            assert_eq!(g.error.code, Some(4010));
            assert_eq!(g.error.message.as_deref(), Some("NONCE_NOT_MATCHING"));
            assert!(g.failed_checks.is_empty());
            assert!(g.hwmodel.is_none());
        }
        let agg = aggregate_gpu_diagnostics(&gpus);
        assert_eq!(agg.failed_gpus, 8);
        assert_eq!(agg.gpu_errors, vec!["NONCE_NOT_MATCHING".to_string()]);
    }

    #[test]
    fn parse_per_gpu_diagnostics_handles_mixed_pass_and_fail_gpus() {
        // The captured tampered-evidence case: GPU-0 fails with a
        // signature error, GPU-1 through GPU-7 pass. Aggregate should
        // report 1/8 failed plus the error label, while still picking up
        // metadata from the passing GPUs.
        let mut per_gpu: Vec<(&str, serde_json::Value)> = vec![(
            "GPU-0",
            realistic_failed_gpu_claims(
                4013,
                "INVALID_EVIDENCE_SIGNATURE",
                "Attestation Report Signature is Invalid",
            ),
        )];
        for id in [
            "GPU-1", "GPU-2", "GPU-3", "GPU-4", "GPU-5", "GPU-6", "GPU-7",
        ] {
            per_gpu.push((
                id,
                realistic_gpu_claims("570.172.08", "96.00.CF.00.02", "GH100", &[]),
            ));
        }
        let body = make_nras_response(json!({"x-nvidia-overall-att-result": false}), per_gpu);
        let agg = aggregate_gpu_diagnostics(&parse_per_gpu_diagnostics(&body));
        assert_eq!(agg.total_gpus, 8);
        assert_eq!(agg.failed_gpus, 1);
        assert_eq!(
            agg.gpu_errors,
            vec!["INVALID_EVIDENCE_SIGNATURE".to_string()]
        );
        assert_eq!(agg.hwmodels, vec!["GH100".to_string()]);
        assert_eq!(agg.driver_versions, vec!["570.172.08".to_string()]);
    }

    #[test]
    fn nras_gpu_error_short_label_prefers_message_then_description_then_code() {
        let with_msg = NrasGpuError {
            code: Some(4010),
            message: Some("NONCE_NOT_MATCHING".into()),
            description: Some("Nonce mismatch".into()),
        };
        assert_eq!(with_msg.short_label(), "NONCE_NOT_MATCHING");

        let without_msg = NrasGpuError {
            code: Some(9999),
            message: None,
            description: Some("Some new error NRAS hasn't given us a short name for".into()),
        };
        assert_eq!(
            without_msg.short_label(),
            "Some new error NRAS hasn't given us a short name for"
        );

        let bare = NrasGpuError {
            code: Some(1234),
            message: None,
            description: None,
        };
        assert_eq!(bare.short_label(), "code:1234");

        let empty = NrasGpuError::default();
        assert_eq!(empty.short_label(), "unknown_error");
        assert!(!empty.is_present());
    }

    #[test]
    fn format_failure_summary_includes_gpu_errors() {
        let agg = AggregatedGpuDiagnostics {
            total_gpus: 8,
            failed_gpus: 8,
            gpu_errors: vec!["NONCE_NOT_MATCHING".into()],
            ..Default::default()
        };
        let s = format_failure_summary(&agg);
        assert_eq!(
            s,
            "NVIDIA attestation verdict failed; 8/8 GPU(s) failed; gpu error kinds: 1"
        );
    }

    #[test]
    fn end_to_end_fail_pipeline_produces_actionable_summary() {
        // Mimic a realistic FAIL scenario: 8 GPUs, 2 of them with the same
        // RIM-fetch failure (the most common production pattern when NVIDIA
        // hasn't published a RIM for a new driver version yet).
        let mut per_gpu = Vec::new();
        for i in 0..8 {
            let id = format!("GPU-{i}");
            let claims = if i < 2 {
                realistic_gpu_claims(
                    "570.999.00",
                    "96.00.CF.00.02",
                    "GH100",
                    &["x-nvidia-gpu-driver-rim-fetched"],
                )
            } else {
                realistic_gpu_claims("570.999.00", "96.00.CF.00.02", "GH100", &[])
            };
            per_gpu.push((id, claims));
        }
        let body = make_nras_response(
            json!({"x-nvidia-overall-att-result": false}),
            per_gpu
                .iter()
                .map(|(s, c)| (s.as_str(), c.clone()))
                .collect(),
        );
        let gpus = parse_per_gpu_diagnostics(&body);
        let agg = aggregate_gpu_diagnostics(&gpus);
        assert_eq!(agg.total_gpus, 8);
        assert_eq!(agg.failed_gpus, 2);
        assert_eq!(agg.driver_versions, vec!["570.999.00".to_string()]);
        assert_eq!(agg.hwmodels, vec!["GH100".to_string()]);
        let summary = format_failure_summary(&agg);
        assert_eq!(
            summary,
            "NVIDIA attestation verdict failed; 2/8 GPU(s) failed; failed check kinds: 1"
        );
    }

    /// Local-only sanity check against a captured production NRAS response.
    /// Skipped in CI — set `NRAS_FIXTURE` to a JSON file containing the raw
    /// NRAS response body to run.
    ///
    /// Catches the bug class where the parser compiles, runs, but silently
    /// drops every real field (the empty-fields outcome that #561 and #569
    /// each produced before reaching staging). Asserts that *something*
    /// from each useful claim type is extracted: either pass-shape metadata
    /// or fail-shape error details, depending on what the real response
    /// contains. An empty result for both is the bug.
    #[test]
    #[ignore]
    fn parse_per_gpu_diagnostics_against_captured_response() {
        let path = match std::env::var("NRAS_FIXTURE") {
            Ok(v) => v,
            Err(_) => {
                eprintln!("skipped: NRAS_FIXTURE env var not set");
                return;
            }
        };
        let body: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let gpus = parse_per_gpu_diagnostics(&body);
        let agg = aggregate_gpu_diagnostics(&gpus);
        eprintln!("captured: total_gpus={}", agg.total_gpus);
        eprintln!("captured: failed_gpus={}", agg.failed_gpus);
        eprintln!("captured: hwmodels={:?}", agg.hwmodels);
        eprintln!("captured: driver_versions={:?}", agg.driver_versions);
        eprintln!("captured: vbios_versions={:?}", agg.vbios_versions);
        eprintln!("captured: failed_checks={:?}", agg.failed_checks);
        eprintln!("captured: gpu_errors={:?}", agg.gpu_errors);

        assert!(agg.total_gpus > 0, "expected ≥1 GPU in real response");

        // At least one diagnostic surface must be populated. Pass-shape
        // GPUs give us metadata; fail-shape GPUs give us errors. Both
        // empty is the silent-drop bug we're guarding against.
        let has_pass_metadata = !agg.hwmodels.is_empty()
            && !agg.driver_versions.is_empty()
            && !agg.vbios_versions.is_empty();
        let has_fail_errors = !agg.gpu_errors.is_empty();
        assert!(
            has_pass_metadata || has_fail_errors,
            "captured response yielded neither pass-shape metadata nor fail-shape errors — \
             parser is silently dropping real fields"
        );

        // Cross-checks based on what's present.
        if agg.failed_gpus > 0 && !has_fail_errors {
            // Some failures use the boolean-check shape instead of
            // error-details. That's fine — failed_checks should be
            // non-empty in that case.
            assert!(
                !agg.failed_checks.is_empty(),
                "failed_gpus={} but neither gpu_errors nor failed_checks populated",
                agg.failed_gpus
            );
        }
    }

    #[test]
    fn format_failure_summary_omits_check_list_when_unknown_but_keeps_count() {
        // Some failure modes (e.g. missing claims) yield 0 failed checks
        // but we still know the GPU count from body[1].
        let agg = AggregatedGpuDiagnostics {
            total_gpus: 8,
            failed_gpus: 0,
            ..Default::default()
        };
        assert_eq!(
            format_failure_summary(&agg),
            "NVIDIA attestation verdict failed; 0/8 GPU(s) failed"
        );
    }

    fn strict_report_data(signing_address: &str, tls_fp_hex: &str, nonce_hex: &str) -> [u8; 64] {
        let addr_bytes = hex::decode(
            signing_address
                .strip_prefix("0x")
                .unwrap_or(signing_address),
        )
        .expect("addr hex");
        let fp_bytes = hex::decode(tls_fp_hex).expect("fp hex");
        let nonce_bytes = hex::decode(nonce_hex).expect("nonce hex");
        let mut hasher = sha2::Sha256::new();
        hasher.update(&addr_bytes);
        hasher.update(&fp_bytes);
        let digest = hasher.finalize();
        let mut rd = [0u8; 64];
        rd[..32].copy_from_slice(&digest);
        rd[32..64].copy_from_slice(&nonce_bytes);
        rd
    }

    #[tokio::test]
    async fn both_intel_quote_and_dstack_attestation_routes_to_tdx_path() {
        // Non-empty intel_quote must win over dstack_attestation so a future
        // dual-format TDX proxy release cannot break live TDX backends.
        let verifier = AttestationVerifier::new(HashSet::new(), None, false);
        let mut report = serde_json::Map::new();
        report.insert("intel_quote".into(), serde_json::json!("zzzz-not-hex"));
        report.insert("dstack_attestation".into(), serde_json::json!("000004aa"));
        let err = verifier
            .verify_attestation_report(&report, &"00".repeat(32))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AttestationVerificationError::InvalidFormat(ref m) if m.contains("intel_quote")),
            "expected TDX intel_quote path, got {err:?}"
        );
    }

    #[tokio::test]
    async fn dstack_attestation_null_falls_through_to_tdx_path() {
        let verifier = AttestationVerifier::new(HashSet::new(), None, false);
        let mut report = serde_json::Map::new();
        report.insert("dstack_attestation".into(), serde_json::Value::Null);
        let err = verifier
            .verify_attestation_report(&report, &"00".repeat(32))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AttestationVerificationError::MissingField(ref f) if f == "intel_quote"),
            "expected MissingField(intel_quote), got {err:?}"
        );
    }

    #[tokio::test]
    async fn dstack_attestation_invalid_or_tdx_fails_closed_without_fallback() {
        let verifier = AttestationVerifier::new(HashSet::new(), None, false);
        let nonce = "00".repeat(32);

        for bad in [
            serde_json::json!(12345),
            serde_json::json!(""),
            serde_json::json!("zzzz"),
            serde_json::json!("000004aa"), // SCALE kind 0 (TDX)
        ] {
            let mut report = serde_json::Map::new();
            report.insert("intel_quote".into(), serde_json::json!(""));
            report.insert("dstack_attestation".into(), bad);
            assert!(matches!(
                verifier
                    .verify_attestation_report(&report, &nonce)
                    .await
                    .unwrap_err(),
                AttestationVerificationError::InvalidFormat(_)
            ));
        }
    }

    #[tokio::test]
    async fn third_party_verifier_rejects_dstack_attestation() {
        let mut allow = HashSet::new();
        allow.insert("ab".repeat(32));
        let verifier = AttestationVerifier::with_policy(MeasurementPolicy::attested3p(allow), None);
        assert!(verifier.dstack_snp.is_none());

        let mut report = serde_json::Map::new();
        report.insert("intel_quote".into(), serde_json::json!(""));
        report.insert("dstack_attestation".into(), serde_json::json!("0003"));
        let err = verifier
            .verify_attestation_report(&report, &"00".repeat(32))
            .await
            .unwrap_err();
        assert!(
            matches!(err, AttestationVerificationError::SnpVerificationFailed(ref m) if m.contains("not enabled")),
            "expected third-party rejection, got {err:?}"
        );
    }

    #[tokio::test]
    async fn dstack_snp_end_to_end_enforces_strict_report_data_binding_and_allowlist() {
        use super::super::dstack_snp::tests::{
            synth_turin_chain, synth_turin_v5_scale_hex, SynthTurinSpec,
        };
        use std::time::{Duration, UNIX_EPOCH};

        let chain = synth_turin_chain();
        let signing_address = "0x1111111111111111111111111111111111111111";
        let tls_fp = "22".repeat(32);
        let nonce = "33".repeat(32);
        let spec = SynthTurinSpec {
            report_data: strict_report_data(signing_address, &tls_fp, &nonce),
            ..Default::default()
        };
        let att_hex = synth_turin_v5_scale_hex(&chain, &spec);
        let ctx = DstackSnpContext {
            anchors: &chain.anchors,
            now: UNIX_EPOCH + Duration::from_secs(1_796_860_800),
        };

        let mut report = serde_json::Map::new();
        report.insert("intel_quote".into(), serde_json::json!(""));
        report.insert("dstack_attestation".into(), serde_json::json!(att_hex));
        report.insert("signing_address".into(), serde_json::json!(signing_address));
        report.insert("tls_cert_fingerprint".into(), serde_json::json!(tls_fp));

        let dstack_val = report.get("dstack_attestation").unwrap().clone();

        // 1. Real StrictBoundReportDataVerifier passes end-to-end when binding matches.
        let near_verifier = AttestationVerifier::new(HashSet::new(), None, false);
        let verified = near_verifier
            .verify_dstack_snp_attestation_report_with(&dstack_val, &report, &nonce, Some(ctx))
            .await
            .expect("matching strict report_data must succeed end-to-end");
        assert_eq!(verified.tcb_status, "UpToDate");
        assert_eq!(verified.os_image_hash, None);
        assert_eq!(verified.replica_report_key, None);
        assert_eq!(
            verified.compose_hash.as_deref(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );

        // 2. Wrong request nonce fails with ReportDataMismatch.
        let wrong_nonce = "44".repeat(32);
        let err = near_verifier
            .verify_dstack_snp_attestation_report_with(
                &dstack_val,
                &report,
                &wrong_nonce,
                Some(ctx),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            AttestationVerificationError::ReportDataMismatch(_)
        ));

        // 3. Missing tls_cert_fingerprint fails with ReportDataMismatch (strict binding).
        let mut no_fp = report.clone();
        no_fp.remove("tls_cert_fingerprint");
        let err = near_verifier
            .verify_dstack_snp_attestation_report_with(&dstack_val, &no_fp, &nonce, Some(ctx))
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            AttestationVerificationError::ReportDataMismatch(_)
        ));

        // 4. Non-empty ALLOWED_IMAGE_HASHES fails closed with ImageHashMismatch.
        let mut allow = HashSet::new();
        allow.insert("ab".repeat(32));
        let strict_allow = AttestationVerifier::new(allow, None, false);
        let err = strict_allow
            .verify_dstack_snp_attestation_report_with(&dstack_val, &report, &nonce, Some(ctx))
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            AttestationVerificationError::ImageHashMismatch(_)
        ));
    }

    /// Serve captured Intel collateral the way a PCCS does.
    async fn mock_pccs(collateral: &serde_json::Value) -> wiremock::MockServer {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let field = |name: &str| collateral[name].as_str().expect(name);
        let chain = |name: &str| field(name).replace('\n', "%0A");
        // Intel signs the exact JSON text, so insert it unparsed.
        let signed = |key: &str, name: &str| {
            format!(
                r#"{{"{key}":{},"signature":"{}"}}"#,
                field(name),
                field(&format!("{name}_signature"))
            )
        };
        let pck_crl = hex::decode(field("pck_crl")).expect("pck_crl hex");

        let server = MockServer::start().await;
        for (endpoint, response) in [
            (
                "/sgx/certification/v4/pckcrl",
                ResponseTemplate::new(200)
                    .insert_header(
                        "SGX-PCK-CRL-Issuer-Chain",
                        chain("pck_crl_issuer_chain").as_str(),
                    )
                    .set_body_bytes(pck_crl),
            ),
            (
                "/sgx/certification/v4/rootcacrl",
                ResponseTemplate::new(200).set_body_string(field("root_ca_crl")),
            ),
            (
                "/tdx/certification/v4/tcb",
                ResponseTemplate::new(200)
                    .insert_header(
                        "TCB-Info-Issuer-Chain",
                        chain("tcb_info_issuer_chain").as_str(),
                    )
                    .set_body_string(signed("tcbInfo", "tcb_info")),
            ),
            (
                "/tdx/certification/v4/qe/identity",
                ResponseTemplate::new(200)
                    .insert_header(
                        "SGX-Enclave-Identity-Issuer-Chain",
                        chain("qe_identity_issuer_chain").as_str(),
                    )
                    .set_body_string(signed("enclaveIdentity", "qe_identity")),
            ),
        ] {
            Mock::given(method("GET"))
                .and(path(endpoint))
                .respond_with(response)
                .expect(1..)
                .mount(&server)
                .await;
        }
        server
    }

    /// A real TDX quote passes every check offline, and the OS image allowlist
    /// decides the outcome. The clock is fixed because collateral expires.
    #[tokio::test]
    async fn captured_tdx_quote_enforces_os_image_allowlist() {
        const CAPTURED_AT: u64 = 1_798_671_958; // 2026-12-30T23:05:58Z
        const OS_IMAGE_HASH: &str =
            "4597735f1a38ad8ec9f781356b88737fc052062deb7c9aaa4be89bf1b35643ca";

        let report: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(include_str!("fixtures/tdx_report.json")).unwrap();
        let nonce = report["request_nonce"].as_str().unwrap();
        let collateral =
            serde_json::from_str(include_str!("fixtures/tdx_collateral.json")).unwrap();
        let pccs = mock_pccs(&collateral).await;
        let verifier = |allowed: &str| {
            let mut verifier =
                AttestationVerifier::new(HashSet::from([allowed.into()]), Some(pccs.uri()), true);
            verifier.clock = || UNIX_EPOCH + std::time::Duration::from_secs(CAPTURED_AT);
            verifier
        };

        let verified = verifier(OS_IMAGE_HASH)
            .verify_attestation_report(&report, nonce)
            .await
            .expect("a listed OS image must be accepted");
        assert_eq!(verified.os_image_hash.as_deref(), Some(OS_IMAGE_HASH));

        let err = verifier(&"00".repeat(32))
            .verify_attestation_report(&report, nonce)
            .await
            .expect_err("an unlisted OS image must be rejected");
        assert!(
            matches!(err, AttestationVerificationError::ImageHashMismatch(_)),
            "expected ImageHashMismatch, got {err:?}"
        );
    }
}
