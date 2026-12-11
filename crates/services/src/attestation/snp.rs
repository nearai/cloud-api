//! Provider-neutral AMD SEV-SNP attestation report verifier.
//!
//! Verifies an `ATTESTATION_REPORT` (AMD SEV-SNP ABI spec, doc 56860) against
//! its VCEK certificate and the AMD ARK/ASK chain embedded in this binary.
//!
//! AMD root chains (`amd_roots/*_cert_chain.pem`, ASK followed by ARK) were
//! fetched once on 2026-10-07 from
//! `https://kdsintf.amd.com/vcek/v1/{Milan,Genoa,Turin}/cert_chain`. They are
//! parsed and signature-checked once per process.
//!
//! Order of checks: length, version & signature algorithm, VCEK chain (issuer
//! match, pinned signature algorithms, CA constraints, validity periods of
//! VCEK/ASK/ARK), report signature, VCEK<->report binding (chip id and TCB,
//! including Turin FMC), guest policy (debug, migration agent), and caller TCB
//! policy.
//!
//! Out of scope: certificate revocation. AMD publishes a CRL per product on
//! the KDS; consulting it is intentionally omitted from the admission hot path,
//! so a revoked-but-unexpired VCEK is not detected here.
//!
//! Entry points:
//! - [`verify_snp_report`]: offline Milan/Genoa verifier for caller-supplied
//!   VCEKs (refuses Turin until callers specify Turin FMC floors).
//! - [`verify_evidence`]: shared hardware-authentication core used by both
//!   [`verify_snp_report`] and the dstack SEV-SNP v5 verifier in
//!   [`super::dstack_snp`].

use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use ring::signature::{UnparsedPublicKey, ECDSA_P384_SHA384_FIXED};
use x509_parser::certificate::X509Certificate;
use x509_parser::oid_registry::{
    OID_NIST_HASH_SHA384, OID_PKCS1_RSASSAPSS, OID_SIG_ECDSA_WITH_SHA384,
};
use x509_parser::prelude::FromDer;
use x509_parser::signature_algorithm::SignatureAlgorithm;
use x509_parser::time::ASN1Time;

pub(crate) const REPORT_LEN: usize = 0x4A0;
const SIGNED_LEN: usize = 0x2A0;
pub(crate) const OFF_VERSION: usize = 0x000;
const OFF_POLICY: usize = 0x008;
const OFF_VMPL: usize = 0x030;
pub(crate) const OFF_SIG_ALGO: usize = 0x034;
// 0x038 is CURRENT_TCB (unused); the VCEK is bound to REPORTED_TCB at 0x180.
const OFF_PLAT_INFO: usize = 0x040;
const OFF_KEY_INFO: usize = 0x048;
const OFF_REPORT_DATA: usize = 0x050;
pub(crate) const OFF_MEASUREMENT: usize = 0x090;
const OFF_HOST_DATA: usize = 0x0C0;
pub(crate) const OFF_REPORTED_TCB: usize = 0x180;
pub(crate) const OFF_CPUID: usize = 0x188;
pub(crate) const OFF_CHIP_ID: usize = 0x1A0;
const OFF_COMMITTED_TCB: usize = 0x1E0;
const OFF_LAUNCH_TCB: usize = 0x1F0;
pub(crate) const SIG_ALGO_ECDSA_P384_SHA384: u32 = 1;

const POLICY_MIGRATE_MA_BIT: u64 = 1 << 18;
const POLICY_DEBUG_BIT: u64 = 1 << 19;

// VCEK X.509 extension OIDs (AMD KDS interface spec 57230).
const OID_BOOTLOADER: &str = "1.3.6.1.4.1.3704.1.3.1";
const OID_TEE: &str = "1.3.6.1.4.1.3704.1.3.2";
const OID_SNP: &str = "1.3.6.1.4.1.3704.1.3.3";
const OID_HWID: &str = "1.3.6.1.4.1.3704.1.4";
const OID_UCODE: &str = "1.3.6.1.4.1.3704.1.3.8";
const OID_FMC: &str = "1.3.6.1.4.1.3704.1.3.9";

const MILAN_CHAIN: &[u8] = include_bytes!("amd_roots/milan_cert_chain.pem");
const GENOA_CHAIN: &[u8] = include_bytes!("amd_roots/genoa_cert_chain.pem");
const TURIN_CHAIN: &[u8] = include_bytes!("amd_roots/turin_cert_chain.pem");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Product {
    Milan,
    Genoa,
    Turin,
}

impl Product {
    pub(crate) fn kds_name(self) -> &'static str {
        match self {
            Self::Milan => "Milan",
            Self::Genoa => "Genoa",
            Self::Turin => "Turin",
        }
    }
}

/// Product-aware AMD SEV-SNP TCB version (adds `fmc` for Turin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FullTcb {
    pub(crate) fmc: Option<u8>,
    pub(crate) bootloader: u8,
    pub(crate) tee: u8,
    pub(crate) snp: u8,
    pub(crate) microcode: u8,
}

impl FullTcb {
    pub(crate) fn parse(raw: u64, product: Product) -> Self {
        let b = raw.to_le_bytes();
        match product {
            Product::Turin => Self {
                fmc: Some(b[0]),
                bootloader: b[1],
                tee: b[2],
                snp: b[3],
                microcode: b[7],
            },
            Product::Milan | Product::Genoa => Self {
                fmc: None,
                bootloader: b[0],
                tee: b[1],
                snp: b[6],
                microcode: b[7],
            },
        }
    }

    pub(crate) fn meets(&self, min: &Self) -> bool {
        let fmc_ok = match min.fmc {
            Some(min_fmc) => self.fmc.is_some_and(|v| v >= min_fmc),
            None => true,
        };
        fmc_ok
            && self.bootloader >= min.bootloader
            && self.tee >= min.tee
            && self.snp >= min.snp
            && self.microcode >= min.microcode
    }
}

impl From<FullTcb> for Tcb {
    fn from(tcb: FullTcb) -> Self {
        Self {
            bootloader: tcb.bootloader,
            tee: tcb.tee,
            snp: tcb.snp,
            microcode: tcb.microcode,
        }
    }
}

/// Hardware-authenticated fields extracted by [`verify_evidence`].
#[derive(Debug, Clone)]
pub(crate) struct VerifiedEvidence {
    pub(crate) product: Product,
    pub(crate) policy: u64,
    pub(crate) vmpl: u32,
    pub(crate) key_info: u32,
    pub(crate) plat_info: u64,
    pub(crate) measurement: [u8; 48],
    pub(crate) host_data: [u8; 32],
    pub(crate) report_data: [u8; 64],
    pub(crate) chip_id: [u8; 64],
    pub(crate) reported_tcb: FullTcb,
    pub(crate) committed_tcb: FullTcb,
    pub(crate) launch_tcb: FullTcb,
}

pub struct SnpEvidence<'a> {
    pub report: &'a [u8],
    pub vcek_der: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tcb {
    pub bootloader: u8,
    pub tee: u8,
    pub snp: u8,
    pub microcode: u8,
}

impl Tcb {
    /// True when every component is at least the corresponding component of `min`.
    pub fn meets(&self, min: &Tcb) -> bool {
        self.bootloader >= min.bootloader
            && self.tee >= min.tee
            && self.snp >= min.snp
            && self.microcode >= min.microcode
    }
}

pub struct SnpPolicy {
    pub min_tcb: Tcb,
}

#[derive(Debug, Clone)]
pub struct VerifiedSnpReport {
    pub measurement: [u8; 48],
    pub report_data: [u8; 64],
    pub reported_tcb: Tcb,
    pub chip_id: [u8; 64],
}

#[derive(Debug, Clone, Copy, thiserror::Error, PartialEq, Eq)]
pub enum SnpError {
    #[error("malformed report")]
    Malformed,
    #[error("unsupported SNP report version {0}")]
    UnsupportedReportVersion(u32),
    #[error("bad vcek chain")]
    Chain,
    #[error("bad signature")]
    Signature,
    #[error("debug policy")]
    Debug,
    #[error("migration agent allowed")]
    MigrateMa,
    #[error("tcb too low")]
    Tcb,
    #[error("unknown product")]
    Product,
}

/// Rejects reports whose guest policy permits debugging or a migration agent.
fn check_policy(policy: u64) -> Result<(), SnpError> {
    if policy & POLICY_DEBUG_BIT != 0 {
        return Err(SnpError::Debug);
    }
    if policy & POLICY_MIGRATE_MA_BIT != 0 {
        return Err(SnpError::MigrateMa);
    }
    Ok(())
}

pub(crate) fn le_u32(b: &[u8], off: usize) -> Result<u32, SnpError> {
    let s = b.get(off..off + 4).ok_or(SnpError::Malformed)?;
    Ok(u32::from_le_bytes(
        s.try_into().map_err(|_| SnpError::Malformed)?,
    ))
}

pub(crate) fn le_u64(b: &[u8], off: usize) -> Result<u64, SnpError> {
    let s = b.get(off..off + 8).ok_or(SnpError::Malformed)?;
    Ok(u64::from_le_bytes(
        s.try_into().map_err(|_| SnpError::Malformed)?,
    ))
}

/// Parses one DER certificate, rejecting trailing bytes.
pub(crate) fn parse_cert(der: &[u8]) -> Result<X509Certificate<'_>, SnpError> {
    let (rest, cert) = X509Certificate::from_der(der).map_err(|_| SnpError::Chain)?;
    if !rest.is_empty() {
        return Err(SnpError::Chain);
    }
    Ok(cert)
}

/// Allows only AMD's pinned RSASSA-PSS (SHA-384 / MGF1-SHA384 / salt=48 /
/// trailer=1) and parameter-less ECDSA-SHA384 signature algorithms.
fn check_signature_algorithm(
    alg: &x509_parser::x509::AlgorithmIdentifier<'_>,
) -> Result<(), SnpError> {
    if alg.algorithm == OID_SIG_ECDSA_WITH_SHA384 && alg.parameters.is_none() {
        return Ok(());
    }
    if alg.algorithm == OID_PKCS1_RSASSAPSS {
        if let Ok(SignatureAlgorithm::RSASSA_PSS(params)) = SignatureAlgorithm::try_from(alg) {
            let mask = params.mask_gen_algorithm().map_err(|_| SnpError::Chain)?;
            if *params.hash_algorithm_oid() == OID_NIST_HASH_SHA384
                && mask.mgf.to_id_string() == "1.2.840.113549.1.1.8"
                && mask.hash == OID_NIST_HASH_SHA384
                && params.salt_length() == 48
                && params.trailer_field() == 1
            {
                return Ok(());
            }
        }
    }
    Err(SnpError::Chain)
}

/// Verifies `cert`'s signature under `issuer`'s key (`None`: self-signed).
/// Outer and signed algorithm identifiers must agree and satisfy
/// [`check_signature_algorithm`].
fn verify_cert_sig(
    cert: &X509Certificate<'_>,
    issuer: Option<&X509Certificate<'_>>,
) -> Result<(), SnpError> {
    let alg = &cert.signature_algorithm;
    if *alg != cert.tbs_certificate.signature {
        return Err(SnpError::Chain);
    }
    check_signature_algorithm(alg)?;
    let key = issuer.map(|i| &i.tbs_certificate.subject_pki);
    cert.verify_signature(key).map_err(|_| SnpError::Chain)
}

fn check_valid_at(cert: &X509Certificate<'_>, now: ASN1Time) -> Result<(), SnpError> {
    if cert.validity().is_valid_at(now) {
        Ok(())
    } else {
        Err(SnpError::Chain)
    }
}

/// Reads a unique VCEK extension value (rejects absent or duplicate OIDs).
fn ext_value<'a>(cert: &'a X509Certificate<'_>, oid: &str) -> Result<&'a [u8], SnpError> {
    let mut values = cert
        .extensions()
        .iter()
        .filter(|e| e.oid.to_id_string() == oid);
    match (values.next(), values.next()) {
        (Some(ext), None) => Ok(ext.value),
        _ => Err(SnpError::Chain),
    }
}

/// DER INTEGER holding a small non-negative value (TCB component).
fn der_u8(value: &[u8]) -> Result<u8, SnpError> {
    match value {
        [0x02, 0x01, v] if *v < 0x80 => Ok(*v),
        [0x02, 0x02, 0x00, v] => Ok(*v),
        _ => Err(SnpError::Chain),
    }
}

fn ext_u8(cert: &X509Certificate<'_>, oid: &str) -> Result<u8, SnpError> {
    der_u8(ext_value(cert, oid)?)
}

/// Checks whether the VCEK's HWID extension matches `chip_id` for `product`.
/// Checks raw lengths first (8 bytes on Turin, 64 bytes on any product), then
/// accepts a single inner DER OCTET STRING wrapper of those exact lengths.
/// For Turin's 8-byte HWID, requires `chip_id[8..]` to be all zero.
fn check_vcek_hwid(
    vcek: &X509Certificate<'_>,
    product: Product,
    chip_id: &[u8; 64],
) -> Result<(), SnpError> {
    if *chip_id == [0u8; 64] {
        return Err(SnpError::Chain);
    }
    let raw = ext_value(vcek, OID_HWID)?;
    let hwid = match (product, raw) {
        (Product::Turin, r) if r.len() == 8 => r,
        (_, r) if r.len() == 64 => r,
        (Product::Turin, [0x04, 0x08, rest @ ..]) if rest.len() == 8 => rest,
        (_, [0x04, 0x40, rest @ ..]) if rest.len() == 64 => rest,
        _ => return Err(SnpError::Chain),
    };
    let matches = match (product, hwid.len()) {
        (Product::Turin, 8) => chip_id[..8] == *hwid && chip_id[8..].iter().all(|&b| b == 0),
        (_, 64) => chip_id[..] == *hwid,
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(SnpError::Chain)
    }
}

/// A verified ARK/ASK pair for one product. The pair is checked for internal
/// consistency (both CAs, ARK self-issued & self-signed, ASK issued & signed
/// by ARK) when constructed.
pub(crate) struct Anchor {
    pub(crate) product: Product,
    pub(crate) ask_der: Vec<u8>,
    pub(crate) ark_der: Vec<u8>,
}

impl Anchor {
    pub(crate) fn new(
        product: Product,
        ask_der: Vec<u8>,
        ark_der: Vec<u8>,
    ) -> Result<Self, SnpError> {
        {
            let ark = parse_cert(&ark_der)?;
            let ask = parse_cert(&ask_der)?;
            if !ark.is_ca()
                || !ask.is_ca()
                || ark.subject() != ark.issuer()
                || ask.issuer() != ark.subject()
            {
                return Err(SnpError::Chain);
            }
            verify_cert_sig(&ark, None)?;
            verify_cert_sig(&ask, Some(&ark))?;
        }
        Ok(Self {
            product,
            ask_der,
            ark_der,
        })
    }

    /// Builds an anchor from a PEM bundle holding the ASK followed by the ARK.
    fn from_pem_chain(product: Product, pem: &[u8]) -> Result<Self, SnpError> {
        let mut ders = Vec::new();
        for p in x509_parser::pem::Pem::iter_from_buffer(pem) {
            ders.push(p.map_err(|_| SnpError::Chain)?.contents);
        }
        let [ask, ark]: [Vec<u8>; 2] = ders.try_into().map_err(|_| SnpError::Chain)?;
        Self::new(product, ask, ark)
    }
}

/// The AMD chains embedded in this binary, verified once per process.
static EMBEDDED_ANCHORS: LazyLock<Result<Vec<Anchor>, SnpError>> = LazyLock::new(|| {
    [
        (Product::Milan, MILAN_CHAIN),
        (Product::Genoa, GENOA_CHAIN),
        (Product::Turin, TURIN_CHAIN),
    ]
    .into_iter()
    .map(|(p, pem)| Anchor::from_pem_chain(p, pem))
    .collect()
});

pub(crate) fn embedded_anchors() -> Result<&'static [Anchor], SnpError> {
    EMBEDDED_ANCHORS
        .as_ref()
        .map(|v| v.as_slice())
        .map_err(|e| *e)
}

/// Verifies the VCEK against `anchors` (selecting the ASK by issuer name before
/// any signature work) and returns the product whose ASK signed it.
fn verify_vcek_chain(
    vcek: &X509Certificate<'_>,
    anchors: &[Anchor],
    now: ASN1Time,
) -> Result<Product, SnpError> {
    for anchor in anchors {
        let ask = parse_cert(&anchor.ask_der)?;
        if vcek.tbs_certificate.issuer.as_raw() != ask.tbs_certificate.subject.as_raw() {
            continue;
        }
        if verify_cert_sig(vcek, Some(&ask)).is_err() {
            continue;
        }
        let ark = parse_cert(&anchor.ark_der)?;
        check_valid_at(vcek, now)?;
        check_valid_at(&ask, now)?;
        check_valid_at(&ark, now)?;
        return Ok(anchor.product);
    }
    Err(SnpError::Chain)
}

/// Verifies `ev.report` end to end against the embedded AMD roots at the
/// current time (Milan and Genoa only). See the module docs for the order of
/// checks.
pub fn verify_snp_report(
    ev: &SnpEvidence<'_>,
    policy: &SnpPolicy,
) -> Result<VerifiedSnpReport, SnpError> {
    verify_with_roots(ev, policy, embedded_anchors()?, SystemTime::now())
}

/// Offline verifier core for Milan/Genoa callers. Production callers reach it
/// only through [`verify_snp_report`]; tests inject a synthetic chain and a
/// fixed clock.
fn verify_with_roots(
    ev: &SnpEvidence<'_>,
    policy: &SnpPolicy,
    anchors: &[Anchor],
    now: SystemTime,
) -> Result<VerifiedSnpReport, SnpError> {
    let verified = verify_evidence(ev, anchors, now, &[Product::Milan, Product::Genoa])?;
    let reported_tcb = Tcb::from(verified.reported_tcb);
    if !reported_tcb.meets(&policy.min_tcb) {
        return Err(SnpError::Tcb);
    }
    Ok(VerifiedSnpReport {
        measurement: verified.measurement,
        report_data: verified.report_data,
        reported_tcb,
        chip_id: verified.chip_id,
    })
}

/// Authenticates an AMD SEV-SNP report against `anchors` at `now` for any of
/// `allowed_products`, binding the signing VCEK's HWID and TCB (including Turin
/// FMC) to the report and enforcing `!debug` and `!migrate_ma`.
pub(crate) fn verify_evidence(
    ev: &SnpEvidence<'_>,
    anchors: &[Anchor],
    now: SystemTime,
    allowed_products: &[Product],
) -> Result<VerifiedEvidence, SnpError> {
    // 1. Length and header.
    let r = ev.report;
    if r.len() != REPORT_LEN {
        return Err(SnpError::Malformed);
    }
    let version = le_u32(r, OFF_VERSION)?;
    if !(2..=5).contains(&version) {
        return Err(SnpError::UnsupportedReportVersion(version));
    }
    if le_u32(r, OFF_SIG_ALGO)? != SIG_ALGO_ECDSA_P384_SHA384 {
        return Err(SnpError::Malformed);
    }

    // 2. Parse the VCEK and timestamp.
    let vcek = parse_cert(ev.vcek_der)?;
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map_err(|_| SnpError::Chain)?
        .as_secs();
    let now_asn1 = i64::try_from(secs)
        .ok()
        .and_then(|s| ASN1Time::from_timestamp(s).ok())
        .ok_or(SnpError::Chain)?;

    // 3. VCEK -> ASK -> ARK (trust anchors) and validity periods.
    let product = verify_vcek_chain(&vcek, anchors, now_asn1)?;
    if !allowed_products.contains(&product) {
        return Err(SnpError::Product);
    }

    // 4. Report signature: ECDSA P-384 / SHA-384 over [0, 0x2A0), R and S little-endian.
    let point = vcek.tbs_certificate.subject_pki.subject_public_key.as_ref();
    if point.len() != 97 || point[0] != 0x04 {
        return Err(SnpError::Chain);
    }
    let sig = &r[SIGNED_LEN..SIGNED_LEN + 144];
    // Each 72-byte component is zero-padded LE; only the low 48 bytes may be non-zero.
    if sig[48..72].iter().any(|b| *b != 0) || sig[72 + 48..144].iter().any(|b| *b != 0) {
        return Err(SnpError::Signature);
    }
    let mut rs = [0u8; 96];
    for i in 0..48 {
        rs[i] = sig[47 - i];
        rs[48 + i] = sig[72 + 47 - i];
    }
    UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, point)
        .verify(&r[..SIGNED_LEN], &rs)
        .map_err(|_| SnpError::Signature)?;

    // 5. Bind the authentic report to the VCEK that signed it: chip HWID + TCB.
    let reported_tcb = FullTcb::parse(le_u64(r, OFF_REPORTED_TCB)?, product);
    let mut chip_id = [0u8; 64];
    chip_id.copy_from_slice(&r[OFF_CHIP_ID..OFF_CHIP_ID + 64]);
    check_vcek_hwid(&vcek, product, &chip_id)?;
    let cert_tcb = FullTcb {
        fmc: match product {
            Product::Turin => Some(ext_u8(&vcek, OID_FMC)?),
            Product::Milan | Product::Genoa => None,
        },
        bootloader: ext_u8(&vcek, OID_BOOTLOADER)?,
        tee: ext_u8(&vcek, OID_TEE)?,
        snp: ext_u8(&vcek, OID_SNP)?,
        microcode: ext_u8(&vcek, OID_UCODE)?,
    };
    if cert_tcb != reported_tcb {
        return Err(SnpError::Chain);
    }

    // 6. Guest policy (!debug, !migrate_ma).
    let policy = le_u64(r, OFF_POLICY)?;
    check_policy(policy)?;

    let mut measurement = [0u8; 48];
    measurement.copy_from_slice(&r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48]);
    let mut host_data = [0u8; 32];
    host_data.copy_from_slice(&r[OFF_HOST_DATA..OFF_HOST_DATA + 32]);
    let mut report_data = [0u8; 64];
    report_data.copy_from_slice(&r[OFF_REPORT_DATA..OFF_REPORT_DATA + 64]);

    Ok(VerifiedEvidence {
        product,
        policy,
        vmpl: le_u32(r, OFF_VMPL)?,
        key_info: le_u32(r, OFF_KEY_INFO)?,
        plat_info: le_u64(r, OFF_PLAT_INFO)?,
        measurement,
        host_data,
        report_data,
        chip_id,
        reported_tcb,
        committed_tcb: FullTcb::parse(le_u64(r, OFF_COMMITTED_TCB)?, product),
        launch_tcb: FullTcb::parse(le_u64(r, OFF_LAUNCH_TCB)?, product),
    })
}

#[cfg(test)]
mod tests;
