//! Dstack AMD SEV-SNP v5 backend attestation verifier for NEAR's own fleet.
//!
//! Decodes `dstack_attestation` (SCALE V0 from `/Attest` or MessagePack V1 from
//! `/v1/Attest`), extracts guest-supplied certificates (or fetches and caches
//! the immutable VCEK from AMD KDS when omitted), authenticates the hardware
//! report through [`super::snp::verify_evidence`], and enforces dstack v5
//! admission invariants:
//!
//! - Report version 5 with an exact CPUID `(family, model, stepping)` listed in
//!   the compiled [`CPU_MIN_TCBS`] floor table.
//! - VMPL 0 signed by an unmasked VCEK.
//! - Platform capability flags consistent with guest policy (`smt`, `rapl`,
//!   `ciphertext_hiding`).
//! - TCB floor met across `reported_tcb`, `committed_tcb`, and `launch_tcb`.
//! - Non-zero launch measurement.
//! - `HOST_DATA == SHA256("dstack-mr-config-v3:\0" || mr_config)`, with
//!   `version == 3`, `key_provider == "kms"`, and a 32-byte `compose_hash`.
//! - Stack `report_data` equal to the hardware-signed `report_data`.

pub(crate) mod decode;
pub(crate) mod kds;
#[cfg(test)]
pub(crate) mod tests;

use std::time::SystemTime;

use sha2::{Digest, Sha256};

use super::snp::{
    self, embedded_anchors, le_u32, le_u64, Anchor, FullTcb, Product, SnpError, SnpEvidence,
    OFF_CHIP_ID, OFF_CPUID, OFF_MEASUREMENT, OFF_REPORTED_TCB, OFF_SIG_ALGO, OFF_VERSION,
    REPORT_LEN, SIG_ALGO_ECDSA_P384_SHA384,
};
use super::verification::AttestationVerificationError;
use decode::{decode_dstack_attestation, extract_guest_certs, DecodedDstackAttestation};
use kds::{KdsClient, DEFAULT_AMD_KDS_URL};

const POLICY_SMT_BIT: u64 = 1 << 16;
const POLICY_RAPL_DIS_BIT: u64 = 1 << 23;
const POLICY_CTH_EN_BIT: u64 = 1 << 24;

const PLAT_SMT_EN_BIT: u64 = 1 << 0;
const PLAT_RAPL_DIS_BIT: u64 = 1 << 3;
const PLAT_CTH_EN_BIT: u64 = 1 << 4;

const MR_CONFIG_V3_HOST_DATA_DOMAIN: &[u8] = b"dstack-mr-config-v3:\x00";

/// Compiled minimum TCB floor for an exact AMD CPUID `(family, model, stepping)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpuMinTcb {
    pub(crate) family: u8,
    pub(crate) model: u8,
    pub(crate) stepping: u8,
    pub(crate) product: Product,
    pub(crate) min_tcb: FullTcb,
}

/// Exact CPUIDs admitted on NEAR's dstack SEV-SNP fleet.
///
/// AMD sets minimum SVNs per exact CPU stepping. Unlisted CPUs (including
/// Milan/Genoa parts and unlisted steppings) are rejected fail-closed.
///
/// - EPYC Turin (`family=0x1A, model=0x02, stepping=0x01`): AMD SEV-SNP
///   firmware >= 1.58.10 / microcode `0x0B002176` (`fmc=1, bl=3, tee=3,
///   snp=8, microcode=118`), addressing AMD-SB-3019 / AMD-SB-3025 / AMD-SB-3027.
const CPU_MIN_TCBS: &[CpuMinTcb] = &[CpuMinTcb {
    family: 0x1A,
    model: 0x02,
    stepping: 0x01,
    product: Product::Turin,
    min_tcb: FullTcb {
        fmc: Some(1),
        bootloader: 3,
        tee: 3,
        snp: 8,
        microcode: 118,
    },
}];

fn lookup_cpu_floor(family: u8, model: u8, stepping: u8) -> Option<&'static CpuMinTcb> {
    CPU_MIN_TCBS
        .iter()
        .find(|c| c.family == family && c.model == model && c.stepping == stepping)
}

/// Parsed identifying header of a structurally valid dstack SEV-SNP v5 report,
/// validated before any AMD KDS lookup occurs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SnpReportHeader {
    pub(super) product: Product,
    pub(super) cpu_floor: &'static CpuMinTcb,
    pub(super) chip_id: [u8; 64],
    pub(super) reported_tcb_raw: u64,
    pub(super) reported_tcb: FullTcb,
}

/// Verified dstack AMD SEV-SNP v5 attestation claims returned to `verification.rs`.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedDstackSnpReport {
    pub(crate) product: Product,
    pub(crate) report_data: [u8; 64],
    pub(crate) reported_tcb: FullTcb,
    pub(crate) compose_hash: String,
}

/// Trust-root and clock context for [`DstackSnpVerifier::verify_hex_with`].
#[derive(Clone, Copy)]
pub(crate) struct DstackSnpContext<'a> {
    pub(crate) anchors: &'a [Anchor],
    pub(crate) now: SystemTime,
}

#[derive(Clone)]
pub(crate) struct DstackSnpVerifier {
    kds: KdsClient,
}

impl DstackSnpVerifier {
    pub(crate) fn new() -> Self {
        Self::with_kds_url(DEFAULT_AMD_KDS_URL)
    }

    pub(crate) fn with_kds_url(kds_base_url: impl Into<String>) -> Self {
        Self {
            kds: KdsClient::new(kds_base_url),
        }
    }

    /// Verify a hex-encoded `dstack_attestation` payload against embedded AMD
    /// roots at the current system time.
    pub(crate) async fn verify_hex(
        &self,
        dstack_attestation_hex: &str,
    ) -> Result<VerifiedDstackSnpReport, AttestationVerificationError> {
        let anchors = embedded_anchors()
            .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.to_string()))?;
        self.verify_hex_with(
            dstack_attestation_hex,
            DstackSnpContext {
                anchors,
                now: SystemTime::now(),
            },
        )
        .await
    }

    pub(crate) async fn verify_hex_with(
        &self,
        dstack_attestation_hex: &str,
        ctx: DstackSnpContext<'_>,
    ) -> Result<VerifiedDstackSnpReport, AttestationVerificationError> {
        let evidence = match decode_dstack_attestation(dstack_attestation_hex)? {
            DecodedDstackAttestation::SevSnp(ev) => ev,
            DecodedDstackAttestation::UnsupportedPlatform(p) => {
                return Err(AttestationVerificationError::InvalidFormat(format!(
                    "unsupported dstack_attestation platform '{p}'"
                )));
            }
        };

        let header = parse_v5_header(&evidence.report)?;

        let pinned = ctx
            .anchors
            .iter()
            .find(|a| a.product == header.product)
            .ok_or_else(|| {
                AttestationVerificationError::SnpVerificationFailed(format!(
                    "missing embedded AMD root anchor for {:?}",
                    header.product
                ))
            })?;

        let (guest_ask, vcek_der) = match extract_guest_certs(&evidence.cert_chain)? {
            Some((ask, vcek)) => (Some(ask), vcek),
            None => (None, self.kds.fetch_vcek(&header).await?),
        };

        // Support ASK rotation when the guest supplies an ASK signed by our pinned ARK.
        let rotated_anchor;
        let anchor = match guest_ask {
            Some(ask_der) if ask_der != pinned.ask_der => {
                rotated_anchor = Anchor::new(header.product, ask_der, pinned.ark_der.clone())
                    .map_err(|e| {
                        AttestationVerificationError::SnpVerificationFailed(format!(
                            "guest-supplied ASK failed validation against pinned ARK: {e}"
                        ))
                    })?;
                &rotated_anchor
            }
            _ => pinned,
        };

        let verified = snp::verify_evidence(
            &SnpEvidence {
                report: &evidence.report,
                vcek_der: &vcek_der,
            },
            std::slice::from_ref(anchor),
            ctx.now,
            &[header.product],
        )
        .map_err(|e| {
            AttestationVerificationError::SnpVerificationFailed(format!(
                "hardware report verification failed: {e}"
            ))
        })?;

        enforce_dstack_v5_policy(&verified, header.cpu_floor, &evidence)
    }
}

fn parse_v5_header(report: &[u8]) -> Result<SnpReportHeader, AttestationVerificationError> {
    if report.len() != REPORT_LEN {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            format!(
                "invalid SNP report length: expected {REPORT_LEN}, got {}",
                report.len()
            ),
        ));
    }
    let version = le_u32(report, OFF_VERSION)
        .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.to_string()))?;
    if version != 5 {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            SnpError::UnsupportedReportVersion(version).to_string(),
        ));
    }
    let sig_algo = le_u32(report, OFF_SIG_ALGO)
        .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.to_string()))?;
    if sig_algo != SIG_ALGO_ECDSA_P384_SHA384 {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            format!("unsupported SNP signature algorithm {sig_algo}"),
        ));
    }
    let family = report[OFF_CPUID];
    let model = report[OFF_CPUID + 1];
    let stepping = report[OFF_CPUID + 2];
    let cpu_floor = lookup_cpu_floor(family, model, stepping).ok_or_else(|| {
        AttestationVerificationError::SnpVerificationFailed(format!(
            "unsupported SNP CPU (family=0x{family:02x}, model=0x{model:02x}, stepping=0x{stepping:02x})"
        ))
    })?;
    let mut chip_id = [0u8; 64];
    chip_id.copy_from_slice(&report[OFF_CHIP_ID..OFF_CHIP_ID + 64]);
    if chip_id == [0u8; 64] {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP report has all-zero chip_id".into(),
        ));
    }
    if report[OFF_MEASUREMENT..OFF_MEASUREMENT + 48]
        .iter()
        .all(|&b| b == 0)
    {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP report has all-zero launch measurement".into(),
        ));
    }
    let reported_tcb_raw = le_u64(report, OFF_REPORTED_TCB)
        .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.to_string()))?;
    let reported_tcb = FullTcb::parse(reported_tcb_raw, cpu_floor.product);
    Ok(SnpReportHeader {
        product: cpu_floor.product,
        cpu_floor,
        chip_id,
        reported_tcb_raw,
        reported_tcb,
    })
}

fn enforce_dstack_v5_policy(
    verified: &snp::VerifiedEvidence,
    cpu: &CpuMinTcb,
    evidence: &decode::DstackSnpEvidence,
) -> Result<VerifiedDstackSnpReport, AttestationVerificationError> {
    // 1. VMPL 0 and unmasked VCEK signing key.
    if verified.vmpl != 0 {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            format!("dstack SNP requires VMPL 0, got {}", verified.vmpl),
        ));
    }
    let signing_key = (verified.key_info >> 2) & 0x7;
    let chip_key_masked = (verified.key_info >> 1) & 1 != 0;
    if signing_key != 0 || chip_key_masked {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "dstack SNP requires an unmasked VCEK signing key".into(),
        ));
    }

    // 2. Platform capability flags consistent with guest policy.
    let smt_allowed = verified.policy & POLICY_SMT_BIT != 0;
    let rapl_required = verified.policy & POLICY_RAPL_DIS_BIT != 0;
    let cth_required = verified.policy & POLICY_CTH_EN_BIT != 0;
    let smt_enabled = verified.plat_info & PLAT_SMT_EN_BIT != 0;
    let rapl_disabled = verified.plat_info & PLAT_RAPL_DIS_BIT != 0;
    let cth_enabled = verified.plat_info & PLAT_CTH_EN_BIT != 0;
    if (smt_enabled && !smt_allowed)
        || (rapl_required && !rapl_disabled)
        || (cth_required && !cth_enabled)
    {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP platform_info does not satisfy guest policy".into(),
        ));
    }

    // 3. TCB floor across reported, committed, and launch TCBs (matching dstack's
    // sev-snp-qvl). `current_tcb` is intentionally omitted because AMD SEV-SNP
    // firmware enforces `current_tcb >= reported_tcb` and `current_tcb >= committed_tcb`
    // (where `reported_tcb` is the VCEK-certified TCB and `committed_tcb` is the
    // anti-rollback floor), so checking `reported_tcb`, `committed_tcb`, and
    // `launch_tcb` already bounds `current_tcb` while ensuring the guest neither
    // launched nor attested under an outdated or rollback-eligible TCB.
    for (label, tcb) in [
        ("reported_tcb", verified.reported_tcb),
        ("committed_tcb", verified.committed_tcb),
        ("launch_tcb", verified.launch_tcb),
    ] {
        if !tcb.meets(&cpu.min_tcb) {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                format!(
                    "SNP {label} below minimum for CPU (0x{:02x}/0x{:02x}/0x{:02x})",
                    cpu.family, cpu.model, cpu.stepping
                ),
            ));
        }
    }

    // 4. HOST_DATA binds the exact dstack MrConfigV3 JSON document.
    let expected_host_data: [u8; 32] = Sha256::new()
        .chain_update(MR_CONFIG_V3_HOST_DATA_DOMAIN)
        .chain_update(evidence.mr_config.as_bytes())
        .finalize()
        .into();
    if verified.host_data != expected_host_data {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP HOST_DATA does not match mr_config document".into(),
        ));
    }
    let doc: serde_json::Value = serde_json::from_str(&evidence.mr_config).map_err(|_| {
        AttestationVerificationError::SnpVerificationFailed("invalid SNP mr_config JSON".into())
    })?;
    if doc.get("version").and_then(serde_json::Value::as_u64) != Some(3) {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP mr_config must be version 3".into(),
        ));
    }
    if doc.get("key_provider").and_then(serde_json::Value::as_str) != Some("kms") {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "dstack SNP requires key_provider=\"kms\" in mr_config".into(),
        ));
    }
    let compose_hash_str = doc
        .get("compose_hash")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            AttestationVerificationError::SnpVerificationFailed(
                "SNP mr_config missing compose_hash".into(),
            )
        })?;
    let compose_hash_bytes = hex::decode(compose_hash_str).map_err(|_| {
        AttestationVerificationError::SnpVerificationFailed(
            "SNP mr_config compose_hash is not valid hex".into(),
        )
    })?;
    if compose_hash_bytes.len() != 32 {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP mr_config compose_hash must be 32 bytes".into(),
        ));
    }

    // 5. Stack report_data must match hardware report_data.
    if verified.report_data != evidence.report_data {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP stack report_data does not match hardware report_data".into(),
        ));
    }

    Ok(VerifiedDstackSnpReport {
        product: verified.product,
        report_data: verified.report_data,
        reported_tcb: verified.reported_tcb,
        compose_hash: hex::encode(compose_hash_bytes),
    })
}
