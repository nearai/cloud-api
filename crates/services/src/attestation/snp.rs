//! Provider-neutral AMD SEV-SNP attestation report verifier.
//!
//! Verifies an `ATTESTATION_REPORT` (AMD SEV-SNP ABI spec, doc 56860) against
//! its VCEK certificate and the AMD ARK/ASK chain embedded in this binary.
//! No network access: the VCEK is supplied by the caller as evidence.
//!
//! AMD root chains (`amd_roots/*_cert_chain.pem`, ASK followed by ARK) were
//! fetched once on 2026-10-07 from
//! `https://kdsintf.amd.com/vcek/v1/{Milan,Genoa,Turin}/cert_chain`. They are
//! parsed and signature-checked once per process.
//!
//! Order of checks: length, parse, VCEK chain (issuer match, signatures,
//! validity periods of VCEK/ASK/ARK), report signature, VCEK<->report binding
//! (chip id and TCB), policy (debug, migration agent), TCB floor.
//!
//! Out of scope: certificate revocation. AMD publishes a CRL per product on
//! the KDS; consulting it needs network access, which this verifier never
//! performs, so a revoked-but-unexpired VCEK is not detected here.
//!
//! Products: Milan and Genoa are supported. Turin chains are embedded so a
//! Turin VCEK is recognised, but it is rejected with [`SnpError::Product`]
//! because its `reported_tcb` encoding has not been validated against a real
//! report; we refuse rather than guess.

use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use ring::signature::{UnparsedPublicKey, ECDSA_P384_SHA384_FIXED};
use x509_parser::certificate::X509Certificate;
use x509_parser::oid_registry::{OID_PKCS1_RSASSAPSS, OID_SIG_ECDSA_WITH_SHA384};
use x509_parser::prelude::FromDer;
use x509_parser::time::ASN1Time;

const REPORT_LEN: usize = 0x4A0;
const SIGNED_LEN: usize = 0x2A0;
const OFF_VERSION: usize = 0x000;
const OFF_POLICY: usize = 0x008;
const OFF_VMPL: usize = 0x030;
const OFF_SIG_ALGO: usize = 0x034;
// 0x038 is CURRENT_TCB (unused); the VCEK is bound to REPORTED_TCB at 0x180.
const OFF_PLAT_INFO: usize = 0x040;
const OFF_KEY_INFO: usize = 0x048;
const OFF_REPORT_DATA: usize = 0x050;
const OFF_MEASUREMENT: usize = 0x090;
const OFF_HOST_DATA: usize = 0x0C0;
const OFF_REPORTED_TCB: usize = 0x180;
const OFF_CPUID: usize = 0x188;
const OFF_CHIP_ID: usize = 0x1A0;
const OFF_COMMITTED_TCB: usize = 0x1E0;
const OFF_LAUNCH_TCB: usize = 0x1F0;
const SIG_ALGO_ECDSA_P384_SHA384: u32 = 1;

const POLICY_SMT_BIT: u64 = 1 << 16;
const POLICY_MIGRATE_MA_BIT: u64 = 1 << 18;
const POLICY_DEBUG_BIT: u64 = 1 << 19;
const POLICY_RAPL_DIS_BIT: u64 = 1 << 23;
const POLICY_CTH_EN_BIT: u64 = 1 << 24;

const PLAT_SMT_EN_BIT: u64 = 1 << 0;
const PLAT_RAPL_DIS_BIT: u64 = 1 << 3;
const PLAT_CTH_EN_BIT: u64 = 1 << 4;

const MR_CONFIG_V3_HOST_DATA_DOMAIN: &[u8] = b"dstack-mr-config-v3:\x00";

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

    pub(crate) fn from_cpuid(family: u8, model: u8) -> Result<Self, SnpError> {
        match (family, model) {
            (0x19, 0x00..=0x0F) => Ok(Self::Milan),
            (0x19, 0x10..=0x1F | 0xA0..=0xAF) => Ok(Self::Genoa),
            (0x1A, 0x00..=0x11) => Ok(Self::Turin),
            _ => Err(SnpError::Product),
        }
    }
}

/// Product-aware AMD SEV-SNP TCB version (adds `fmc` for Turin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DstackTcb {
    pub(crate) fmc: Option<u8>,
    pub(crate) bootloader: u8,
    pub(crate) tee: u8,
    pub(crate) snp: u8,
    pub(crate) microcode: u8,
}

impl DstackTcb {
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

/// Parsed fields needed to locate/cache a VCEK on KDS before full verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DstackSnpReportHeader {
    pub(crate) product: Product,
    pub(crate) chip_id: [u8; 64],
    pub(crate) reported_tcb_raw: u64,
    pub(crate) reported_tcb: DstackTcb,
}

/// Verified dstack AMD SEV-SNP v5 attestation report.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedDstackSnpReport {
    pub(crate) product: Product,
    pub(crate) report_data: [u8; 64],
    pub(crate) reported_tcb: DstackTcb,
    pub(crate) compose_hash: String,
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

fn le_u32(b: &[u8], off: usize) -> Result<u32, SnpError> {
    let s = b.get(off..off + 4).ok_or(SnpError::Malformed)?;
    Ok(u32::from_le_bytes(
        s.try_into().map_err(|_| SnpError::Malformed)?,
    ))
}

fn le_u64(b: &[u8], off: usize) -> Result<u64, SnpError> {
    let s = b.get(off..off + 8).ok_or(SnpError::Malformed)?;
    Ok(u64::from_le_bytes(
        s.try_into().map_err(|_| SnpError::Malformed)?,
    ))
}

/// Milan/Genoa `TCB_VERSION` layout: byte 0 boot loader, 1 TEE, 6 SNP, 7 microcode.
fn parse_tcb(raw: u64) -> Tcb {
    let b = raw.to_le_bytes();
    Tcb {
        bootloader: b[0],
        tee: b[1],
        snp: b[6],
        microcode: b[7],
    }
}

/// Turin's reported_tcb / VCEK TCB encoding is not validated here, so refuse it.
fn check_product_supported(product: Product) -> Result<(), SnpError> {
    match product {
        Product::Milan | Product::Genoa => Ok(()),
        Product::Turin => Err(SnpError::Product),
    }
}

/// REPORTED_TCB (0x180) of a full-length report, Milan/Genoa layout.
fn reported_tcb(report: &[u8]) -> Result<Tcb, SnpError> {
    Ok(parse_tcb(le_u64(report, OFF_REPORTED_TCB)?))
}

/// Parses one DER certificate, rejecting trailing bytes.
fn parse_cert(der: &[u8]) -> Result<X509Certificate<'_>, SnpError> {
    let (rest, cert) = X509Certificate::from_der(der).map_err(|_| SnpError::Chain)?;
    if !rest.is_empty() {
        return Err(SnpError::Chain);
    }
    Ok(cert)
}

/// Verifies `cert`'s signature under `issuer`'s key (`None`: self-signed).
/// Only RSASSA-PSS (AMD chains) and ECDSA-SHA384 are accepted; the outer and
/// signed algorithm identifiers must agree.
fn verify_cert_sig(
    cert: &X509Certificate<'_>,
    issuer: Option<&X509Certificate<'_>>,
) -> Result<(), SnpError> {
    let alg = &cert.signature_algorithm;
    if *alg != cert.tbs_certificate.signature {
        return Err(SnpError::Chain);
    }
    if alg.algorithm != OID_PKCS1_RSASSAPSS && alg.algorithm != OID_SIG_ECDSA_WITH_SHA384 {
        return Err(SnpError::Chain);
    }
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

/// Reads a VCEK extension value (the content of its extnValue OCTET STRING).
fn ext_value<'a>(cert: &'a X509Certificate<'_>, oid: &str) -> Result<&'a [u8], SnpError> {
    cert.extensions()
        .iter()
        .find(|e| e.oid.to_id_string() == oid)
        .map(|e| e.value)
        .ok_or(SnpError::Chain)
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

/// The HWID extension's extnValue is the raw 64-byte chip id (no inner DER wrapper).
fn ext_hwid(cert: &X509Certificate<'_>) -> Result<[u8; 64], SnpError> {
    ext_value(cert, OID_HWID)?
        .try_into()
        .map_err(|_| SnpError::Chain)
}

/// A verified ARK/ASK pair for one product. The pair is checked for internal
/// consistency (ARK self-signed, ASK signed by ARK) when constructed.
pub(crate) struct Anchor {
    pub(crate) product: Product,
    pub(crate) ask_der: Vec<u8>,
    pub(crate) ark_der: Vec<u8>,
}

impl Anchor {
    fn new(product: Product, ask_der: Vec<u8>, ark_der: Vec<u8>) -> Result<Self, SnpError> {
        {
            let ark = parse_cert(&ark_der)?;
            let ask = parse_cert(&ask_der)?;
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
/// current time. See the module docs for the order of checks.
pub fn verify_snp_report(
    ev: &SnpEvidence<'_>,
    policy: &SnpPolicy,
) -> Result<VerifiedSnpReport, SnpError> {
    verify_with_roots(ev, policy, embedded_anchors()?, SystemTime::now())
}

/// The verifier core. Production callers reach it only through
/// [`verify_snp_report`], which supplies the embedded AMD roots; tests inject a
/// synthetic chain and a fixed clock.
fn verify_with_roots(
    ev: &SnpEvidence<'_>,
    policy: &SnpPolicy,
    anchors: &[Anchor],
    now: SystemTime,
) -> Result<VerifiedSnpReport, SnpError> {
    // 1. Length and header.
    let r = ev.report;
    if r.len() != REPORT_LEN {
        return Err(SnpError::Malformed);
    }
    if !(2..=5).contains(&le_u32(r, OFF_VERSION)?) {
        return Err(SnpError::Malformed);
    }
    if le_u32(r, OFF_SIG_ALGO)? != SIG_ALGO_ECDSA_P384_SHA384 {
        return Err(SnpError::Malformed);
    }

    // 2. Parse the VCEK.
    let vcek = parse_cert(ev.vcek_der)?;
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map_err(|_| SnpError::Chain)?
        .as_secs();
    let now = i64::try_from(secs)
        .ok()
        .and_then(|s| ASN1Time::from_timestamp(s).ok())
        .ok_or(SnpError::Chain)?;

    // 3. VCEK -> ASK -> ARK (trust anchors) and validity periods.
    let product = verify_vcek_chain(&vcek, anchors, now)?;
    check_product_supported(product)?;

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

    // The report is now authentic. Bind it to the VCEK that signed it: the
    // certificate is issued for one chip at one TCB.
    let reported_tcb = reported_tcb(r)?;
    let mut chip_id = [0u8; 64];
    chip_id.copy_from_slice(&r[OFF_CHIP_ID..OFF_CHIP_ID + 64]);
    let cert_tcb = Tcb {
        bootloader: ext_u8(&vcek, OID_BOOTLOADER)?,
        tee: ext_u8(&vcek, OID_TEE)?,
        snp: ext_u8(&vcek, OID_SNP)?,
        microcode: ext_u8(&vcek, OID_UCODE)?,
    };
    if ext_hwid(&vcek)? != chip_id || cert_tcb != reported_tcb {
        return Err(SnpError::Chain);
    }

    // 5. Guest policy.
    check_policy(le_u64(r, OFF_POLICY)?)?;

    // 6. TCB floor: every component must meet the minimum.
    if !reported_tcb.meets(&policy.min_tcb) {
        return Err(SnpError::Tcb);
    }

    let mut measurement = [0u8; 48];
    measurement.copy_from_slice(&r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48]);
    let mut report_data = [0u8; 64];
    report_data.copy_from_slice(&r[OFF_REPORT_DATA..OFF_REPORT_DATA + 64]);
    Ok(VerifiedSnpReport {
        measurement,
        report_data,
        reported_tcb,
        chip_id,
    })
}

/// Extracts basic identifying fields from a dstack SEV-SNP v5 report after
/// checking length, version == 5, signature algorithm, non-zero chip_id, and
/// CPUID product so KDS VCEK lookups only happen for structurally valid reports.
pub(crate) fn parse_dstack_report_header(report: &[u8]) -> Result<DstackSnpReportHeader, SnpError> {
    if report.len() != REPORT_LEN {
        return Err(SnpError::Malformed);
    }
    if le_u32(report, OFF_VERSION)? != 5 {
        return Err(SnpError::Malformed);
    }
    if le_u32(report, OFF_SIG_ALGO)? != SIG_ALGO_ECDSA_P384_SHA384 {
        return Err(SnpError::Malformed);
    }
    let product = Product::from_cpuid(report[OFF_CPUID], report[OFF_CPUID + 1])?;
    let mut chip_id = [0u8; 64];
    chip_id.copy_from_slice(&report[OFF_CHIP_ID..OFF_CHIP_ID + 64]);
    if chip_id == [0u8; 64] {
        return Err(SnpError::Chain);
    }
    let reported_tcb_raw = le_u64(report, OFF_REPORTED_TCB)?;
    let reported_tcb = DstackTcb::parse(reported_tcb_raw, product);
    Ok(DstackSnpReportHeader {
        product,
        chip_id,
        reported_tcb_raw,
        reported_tcb,
    })
}

/// Checks whether the VCEK's HWID extension matches `chip_id` for `product`.
/// Accepts raw bytes or a single inner DER OCTET STRING wrapper whose length
/// matches a supported HWID size (8 bytes on Turin, 64 bytes on any product).
/// For Turin's 8-byte HWID, requires the remaining 56 bytes of `chip_id` to be zero.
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

fn check_is_ca(cert: &X509Certificate<'_>) -> Result<(), SnpError> {
    let is_ca = cert
        .basic_constraints()
        .map_err(|_| SnpError::Chain)?
        .is_some_and(|bc| bc.value.ca);
    if is_ca {
        Ok(())
    } else {
        Err(SnpError::Chain)
    }
}

/// Verifies a dstack AMD SEV-SNP v5 attestation report end to end against
/// the supplied AMD root anchors at `now`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_dstack_snp_with_roots(
    r: &[u8],
    ask_der: Option<&[u8]>,
    vcek_der: &[u8],
    mr_config: &str,
    stack_report_data: &[u8; 64],
    min_tcb: &DstackTcb,
    anchors: &[Anchor],
    now: SystemTime,
) -> Result<VerifiedDstackSnpReport, SnpError> {
    use sha2::{Digest, Sha256};

    // 1. Structure, version == 5, sig_algo, CPUID product, non-zero chip_id.
    let header = parse_dstack_report_header(r)?;
    let product = header.product;

    // 2. Trust chain: VCEK -> ASK -> pinned ARK (supports ASK rotation if signed by pinned ARK).
    let pinned = anchors
        .iter()
        .find(|a| a.product == product)
        .ok_or(SnpError::Product)?;
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map_err(|_| SnpError::Chain)?
        .as_secs();
    let now_asn1 = i64::try_from(secs)
        .ok()
        .and_then(|s| ASN1Time::from_timestamp(s).ok())
        .ok_or(SnpError::Chain)?;

    let ark = parse_cert(&pinned.ark_der)?;
    let ask_bytes = ask_der.unwrap_or(&pinned.ask_der);
    let ask = parse_cert(ask_bytes)?;
    if ask_bytes != pinned.ask_der.as_slice() {
        check_is_ca(&ask)?;
        if ask.tbs_certificate.issuer.as_raw() != ark.tbs_certificate.subject.as_raw() {
            return Err(SnpError::Chain);
        }
        verify_cert_sig(&ask, Some(&ark))?;
    }

    let vcek = parse_cert(vcek_der)?;
    if vcek.tbs_certificate.issuer.as_raw() != ask.tbs_certificate.subject.as_raw() {
        return Err(SnpError::Chain);
    }
    verify_cert_sig(&vcek, Some(&ask))?;
    check_valid_at(&vcek, now_asn1)?;
    check_valid_at(&ask, now_asn1)?;
    check_valid_at(&ark, now_asn1)?;

    // 3. Report signature: ECDSA P-384 / SHA-384 over [0, 0x2A0), R and S little-endian.
    let point = vcek.tbs_certificate.subject_pki.subject_public_key.as_ref();
    if point.len() != 97 || point[0] != 0x04 {
        return Err(SnpError::Chain);
    }
    let sig = &r[SIGNED_LEN..SIGNED_LEN + 144];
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

    // 4. Bind VCEK to this chip and reported TCB (including FMC on Turin).
    check_vcek_hwid(&vcek, product, &header.chip_id)?;
    let cert_tcb = DstackTcb {
        fmc: match product {
            Product::Turin => Some(ext_u8(&vcek, OID_FMC)?),
            Product::Milan | Product::Genoa => None,
        },
        bootloader: ext_u8(&vcek, OID_BOOTLOADER)?,
        tee: ext_u8(&vcek, OID_TEE)?,
        snp: ext_u8(&vcek, OID_SNP)?,
        microcode: ext_u8(&vcek, OID_UCODE)?,
    };
    if cert_tcb != header.reported_tcb {
        return Err(SnpError::Chain);
    }

    // 5. Guest policy, VMPL 0, unmasked VCEK signing key, and platform policy flags.
    let policy = le_u64(r, OFF_POLICY)?;
    check_policy(policy)?;
    let vmpl = le_u32(r, OFF_VMPL)?;
    let key_info = le_u32(r, OFF_KEY_INFO)?;
    let signing_key = (key_info >> 2) & 0x7;
    let chip_key_masked = (key_info >> 1) & 1 != 0;
    if vmpl != 0 || signing_key != 0 || chip_key_masked {
        return Err(SnpError::Chain);
    }
    let plat_info = le_u64(r, OFF_PLAT_INFO)?;
    let smt_allowed = policy & POLICY_SMT_BIT != 0;
    let rapl_required = policy & POLICY_RAPL_DIS_BIT != 0;
    let cth_required = policy & POLICY_CTH_EN_BIT != 0;
    let smt_enabled = plat_info & PLAT_SMT_EN_BIT != 0;
    let rapl_disabled = plat_info & PLAT_RAPL_DIS_BIT != 0;
    let cth_enabled = plat_info & PLAT_CTH_EN_BIT != 0;
    if (smt_enabled && !smt_allowed)
        || (rapl_required && !rapl_disabled)
        || (cth_required && !cth_enabled)
    {
        return Err(SnpError::Malformed);
    }

    // 6. TCB floor across reported, committed, and launch TCBs (not current_tcb).
    for off in [OFF_REPORTED_TCB, OFF_COMMITTED_TCB, OFF_LAUNCH_TCB] {
        let tcb = DstackTcb::parse(le_u64(r, off)?, product);
        if !tcb.meets(min_tcb) {
            return Err(SnpError::Tcb);
        }
    }

    // 7. HOST_DATA binds the exact dstack mr_config v3 document and compose_hash.
    let expected_host_data: [u8; 32] = Sha256::new()
        .chain_update(MR_CONFIG_V3_HOST_DATA_DOMAIN)
        .chain_update(mr_config.as_bytes())
        .finalize()
        .into();
    if r[OFF_HOST_DATA..OFF_HOST_DATA + 32] != expected_host_data {
        return Err(SnpError::Malformed);
    }
    let doc: serde_json::Value =
        serde_json::from_str(mr_config).map_err(|_| SnpError::Malformed)?;
    if doc.get("version").and_then(serde_json::Value::as_u64) != Some(3) {
        return Err(SnpError::Malformed);
    }
    let compose_hash_str = doc
        .get("compose_hash")
        .and_then(serde_json::Value::as_str)
        .ok_or(SnpError::Malformed)?;
    let compose_hash_bytes = hex::decode(compose_hash_str).map_err(|_| SnpError::Malformed)?;
    if compose_hash_bytes.len() != 32 {
        return Err(SnpError::Malformed);
    }

    // 8. Stack report_data must match hardware report_data.
    let mut report_data = [0u8; 64];
    report_data.copy_from_slice(&r[OFF_REPORT_DATA..OFF_REPORT_DATA + 64]);
    if &report_data != stack_report_data {
        return Err(SnpError::Malformed);
    }

    let measurement = &r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48];
    if measurement.iter().all(|&b| b == 0) {
        return Err(SnpError::Malformed);
    }
    Ok(VerifiedDstackSnpReport {
        product,
        report_data,
        reported_tcb: header.reported_tcb,
        compose_hash: hex::encode(compose_hash_bytes),
    })
}

#[cfg(test)]
mod tests;
