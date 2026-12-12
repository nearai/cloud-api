use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rcgen::{
    BasicConstraints, CertificateParams, CustomExtension, DistinguishedName, DnType, IsCa, Issuer,
    KeyPair, KeyUsagePurpose, PKCS_ECDSA_P384_SHA384,
};
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, ECDSA_P384_SHA384_FIXED_SIGNING};

use super::decode::{
    cert_bytes_to_der, decode_dstack_attestation, parse_certificate_table,
    DecodedDstackAttestation, GUID_ASK, GUID_VCEK, GUID_VLEK,
};
use super::kds::vcek_url;
use super::*;

const TURIN_ATT_BIN: &[u8] =
    include_bytes!("../testdata/dstack_snp/sev_snp_turin_v5_attestation.bin");
const TURIN_ASK_PEM: &[u8] = include_bytes!("../testdata/dstack_snp/sev_snp_turin_v5_ask.pem");
const TURIN_VCEK_PEM: &[u8] = include_bytes!("../testdata/dstack_snp/sev_snp_turin_v5_vcek.pem");

const OID_BOOTLOADER: &str = "1.3.6.1.4.1.3704.1.3.1";
const OID_TEE: &str = "1.3.6.1.4.1.3704.1.3.2";
const OID_SNP: &str = "1.3.6.1.4.1.3704.1.3.3";
const OID_HWID: &str = "1.3.6.1.4.1.3704.1.4";
const OID_UCODE: &str = "1.3.6.1.4.1.3704.1.3.8";
const OID_FMC: &str = "1.3.6.1.4.1.3704.1.3.9";

// 2026-12-10T00:00:00Z — within the Turin ASK/VCEK/ARK validity window.
fn fixed_now_2026() -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(1_796_860_800)
}

fn encode_scale_compact(n: usize, out: &mut Vec<u8>) {
    if n < 1 << 6 {
        out.push((n as u8) << 2);
    } else if n < 1 << 14 {
        out.extend_from_slice(&(((n as u16) << 2) | 1).to_le_bytes());
    } else {
        out.extend_from_slice(&(((n as u32) << 2) | 2).to_le_bytes());
    }
}

fn encode_scale_bytes(b: &[u8], out: &mut Vec<u8>) {
    encode_scale_compact(b.len(), out);
    out.extend_from_slice(b);
}

pub(crate) fn encode_scale_v0(
    report: &[u8],
    cert_chain: &[Vec<u8>],
    mr_config: &str,
    report_data: &[u8; 64],
) -> Vec<u8> {
    let mut out = vec![0x00, 0x03];
    encode_scale_bytes(report, &mut out);
    encode_scale_compact(cert_chain.len(), &mut out);
    for c in cert_chain {
        encode_scale_bytes(c, &mut out);
    }
    encode_scale_bytes(mr_config.as_bytes(), &mut out);
    encode_scale_compact(0, &mut out); // events
    out.extend_from_slice(report_data);
    encode_scale_bytes(b"{}", &mut out); // config
    out
}

fn build_cert_table(ask: &[u8], vcek: &[u8]) -> Vec<u8> {
    let header_len = 24 * 3;
    let ask_off = header_len as u32;
    let vcek_off = ask_off + ask.len() as u32;
    let mut out = Vec::with_capacity(header_len + ask.len() + vcek.len());
    out.extend_from_slice(&GUID_ASK);
    out.extend_from_slice(&ask_off.to_le_bytes());
    out.extend_from_slice(&(ask.len() as u32).to_le_bytes());
    out.extend_from_slice(&GUID_VCEK);
    out.extend_from_slice(&vcek_off.to_le_bytes());
    out.extend_from_slice(&(vcek.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 24]); // terminator
    out.extend_from_slice(ask);
    out.extend_from_slice(vcek);
    out
}

pub(crate) struct SynthTurinChain {
    pub(crate) anchors: Vec<Anchor>,
    ark_issuer: Issuer<'static, KeyPair>,
    ask_issuer: Issuer<'static, KeyPair>,
    ask_der: Vec<u8>,
}

fn ca_params(cn: &str) -> CertificateParams {
    let mut p = CertificateParams::new(Vec::<String>::new()).unwrap();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, cn);
    p.distinguished_name = dn;
    p.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    p.key_usages = vec![KeyUsagePurpose::KeyCertSign];
    p.not_before = rcgen::date_time_ymd(2020, 1, 1);
    p.not_after = rcgen::date_time_ymd(2050, 1, 1);
    p
}

pub(crate) fn synth_turin_chain() -> SynthTurinChain {
    let ark_key = KeyPair::generate_for(&PKCS_ECDSA_P384_SHA384).unwrap();
    let ark_params = ca_params("SYNTH-TURIN-ARK");
    let ark = ark_params.self_signed(&ark_key).unwrap();
    let ark_issuer = Issuer::new(ark_params, ark_key);

    let ask_key = KeyPair::generate_for(&PKCS_ECDSA_P384_SHA384).unwrap();
    let ask_params = ca_params("SYNTH-TURIN-ASK");
    let ask = ask_params.signed_by(&ask_key, &ark_issuer).unwrap();
    let ask_der = ask.der().to_vec();
    let anchor = Anchor::new(Product::Turin, ask_der.clone(), ark.der().to_vec()).unwrap();
    SynthTurinChain {
        anchors: vec![anchor],
        ark_issuer,
        ask_issuer: Issuer::new(ask_params, ask_key),
        ask_der,
    }
}

pub(crate) struct SynthTurinSpec {
    pub(crate) cpuid: [u8; 3],
    pub(crate) chip_id: [u8; 64],
    pub(crate) vcek_hwid: Vec<u8>,
    pub(crate) reported: FullTcb,
    pub(crate) committed: FullTcb,
    pub(crate) launch: FullTcb,
    pub(crate) vmpl: u32,
    pub(crate) key_info: u32,
    pub(crate) policy: u64,
    pub(crate) plat_info: u64,
    pub(crate) mr_config: String,
    pub(crate) report_data: [u8; 64],
}

impl Default for SynthTurinSpec {
    fn default() -> Self {
        let mut chip_id = [0u8; 64];
        chip_id[..8].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        let tcb = FullTcb {
            fmc: Some(1),
            bootloader: 3,
            tee: 3,
            snp: 8,
            microcode: 118,
        };
        Self {
            cpuid: [0x1A, 0x02, 0x01],
            chip_id,
            vcek_hwid: chip_id[..8].to_vec(),
            reported: tcb,
            committed: tcb,
            launch: tcb,
            vmpl: 0,
            key_info: 0,
            policy: POLICY_SMT_BIT,
            plat_info: PLAT_SMT_EN_BIT,
            mr_config: r#"{"version":3,"key_provider":"kms","compose_hash":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}"#.to_string(),
            report_data: [0x5A; 64],
        }
    }
}

fn int_ext(v: u8) -> Vec<u8> {
    if v < 0x80 {
        vec![0x02, 0x01, v]
    } else {
        vec![0x02, 0x02, 0x00, v]
    }
}

fn oid_arcs(s: &str) -> Vec<u64> {
    s.split('.').map(|x| x.parse().unwrap()).collect()
}

pub(crate) fn synth_turin_v5(
    issuer: &Issuer<'static, KeyPair>,
    spec: &SynthTurinSpec,
) -> (Vec<u8>, Vec<u8>) {
    let encode_tcb = |t: FullTcb| -> u64 {
        u64::from_le_bytes([
            t.fmc.unwrap_or(0),
            t.bootloader,
            t.tee,
            t.snp,
            0,
            0,
            0,
            t.microcode,
        ])
    };

    let vcek_key = KeyPair::generate_for(&PKCS_ECDSA_P384_SHA384).unwrap();
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "SYNTH-TURIN-VCEK");
    params.distinguished_name = dn;
    params.not_before = rcgen::date_time_ymd(2025, 1, 1);
    params.not_after = rcgen::date_time_ymd(2040, 1, 1);
    for (oid, v) in [
        (OID_FMC, spec.reported.fmc.unwrap_or(0)),
        (OID_BOOTLOADER, spec.reported.bootloader),
        (OID_TEE, spec.reported.tee),
        (OID_SNP, spec.reported.snp),
        (OID_UCODE, spec.reported.microcode),
    ] {
        params
            .custom_extensions
            .push(CustomExtension::from_oid_content(
                &oid_arcs(oid),
                int_ext(v),
            ));
    }
    params
        .custom_extensions
        .push(CustomExtension::from_oid_content(
            &oid_arcs(OID_HWID),
            spec.vcek_hwid.clone(),
        ));
    let vcek = params.signed_by(&vcek_key, issuer).unwrap();

    let host_data: [u8; 32] = Sha256::new()
        .chain_update(MR_CONFIG_V3_HOST_DATA_DOMAIN)
        .chain_update(spec.mr_config.as_bytes())
        .finalize()
        .into();

    let mut r = vec![0u8; REPORT_LEN];
    r[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&5u32.to_le_bytes());
    r[0x008..0x010].copy_from_slice(&spec.policy.to_le_bytes());
    r[0x030..0x034].copy_from_slice(&spec.vmpl.to_le_bytes());
    r[OFF_SIG_ALGO..OFF_SIG_ALGO + 4].copy_from_slice(&SIG_ALGO_ECDSA_P384_SHA384.to_le_bytes());
    r[0x040..0x048].copy_from_slice(&spec.plat_info.to_le_bytes());
    r[0x048..0x04C].copy_from_slice(&spec.key_info.to_le_bytes());
    r[0x050..0x090].copy_from_slice(&spec.report_data);
    r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48].fill(0x33);
    r[0x0C0..0x0E0].copy_from_slice(&host_data);
    r[OFF_REPORTED_TCB..OFF_REPORTED_TCB + 8]
        .copy_from_slice(&encode_tcb(spec.reported).to_le_bytes());
    r[OFF_CPUID..OFF_CPUID + 3].copy_from_slice(&spec.cpuid);
    r[OFF_CHIP_ID..OFF_CHIP_ID + 64].copy_from_slice(&spec.chip_id);
    r[0x1E0..0x1E8].copy_from_slice(&encode_tcb(spec.committed).to_le_bytes());
    r[0x1F0..0x1F8].copy_from_slice(&encode_tcb(spec.launch).to_le_bytes());

    let signer = EcdsaKeyPair::from_pkcs8(
        &ECDSA_P384_SHA384_FIXED_SIGNING,
        &vcek_key.serialize_der(),
        &SystemRandom::new(),
    )
    .unwrap();
    let sig = signer.sign(&SystemRandom::new(), &r[..0x2A0]).unwrap();
    let sig_bytes = sig.as_ref();
    for i in 0..48 {
        r[0x2A0 + i] = sig_bytes[47 - i];
        r[0x2A0 + 72 + i] = sig_bytes[48 + 47 - i];
    }

    (r, vcek.der().to_vec())
}

pub(crate) fn synth_turin_v5_scale_hex(chain: &SynthTurinChain, spec: &SynthTurinSpec) -> String {
    let (report, vcek_der) = synth_turin_v5(&chain.ask_issuer, spec);
    hex::encode(encode_scale_v0(
        &report,
        &[chain.ask_der.clone(), vcek_der],
        &spec.mr_config,
        &spec.report_data,
    ))
}

#[test]
fn real_turin_v5_hardware_verifies_and_key_provider_none_is_rejected_by_policy() {
    let DecodedDstackAttestation::SevSnp(ev) =
        decode_dstack_attestation(&hex::encode(TURIN_ATT_BIN)).unwrap()
    else {
        panic!("expected SevSnp");
    };
    let vcek_der = cert_bytes_to_der(TURIN_VCEK_PEM).unwrap();
    let anchors = embedded_anchors().unwrap();
    let header = parse_v5_header(&ev.report).unwrap();
    assert_eq!(header.product, Product::Turin);

    // Hardware signature + real AMD Turin ARK/ASK/VCEK chain + TCB binding must succeed.
    let verified = snp::verify_evidence(
        &SnpEvidence {
            report: &ev.report,
            vcek_der: &vcek_der,
        },
        anchors,
        fixed_now_2026(),
        &[Product::Turin],
    )
    .expect("real Turin v5 fixture must verify against embedded AMD Turin ARK");
    assert_eq!(
        verified.reported_tcb,
        FullTcb {
            fmc: Some(1),
            bootloader: 3,
            tee: 3,
            snp: 8,
            microcode: 118,
        }
    );

    // Because the upstream fixture was launched with key_provider="none",
    // dstack admission policy must fail closed on it.
    let err = enforce_dstack_v5_policy(&verified, header.cpu_floor, &ev).unwrap_err();
    assert!(
        matches!(err, AttestationVerificationError::SnpVerificationFailed(ref m) if m.contains("key_provider")),
        "expected key_provider rejection, got {err:?}"
    );
}

#[tokio::test]
async fn verifies_kms_turin_v5_with_pair_cert_table_and_rotated_ask_offline() {
    let chain = synth_turin_chain();
    let spec = SynthTurinSpec::default();
    let (report, vcek_der) = synth_turin_v5(&chain.ask_issuer, &spec);
    let verifier = DstackSnpVerifier::with_kds_url("http://127.0.0.1:1");
    let ctx = DstackSnpContext {
        anchors: &chain.anchors,
        now: fixed_now_2026(),
    };

    // 2-entry [ask, vcek] DER pair
    let pair_hex = hex::encode(encode_scale_v0(
        &report,
        &[chain.ask_der.clone(), vcek_der.clone()],
        &spec.mr_config,
        &spec.report_data,
    ));
    let verified = verifier.verify_hex_with(&pair_hex, ctx).await.unwrap();
    assert_eq!(verified.product, Product::Turin);
    assert_eq!(
        verified.compose_hash,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    );

    // 1-entry Linux kernel certificate table
    let table_hex = hex::encode(encode_scale_v0(
        &report,
        &[build_cert_table(&chain.ask_der, &vcek_der)],
        &spec.mr_config,
        &spec.report_data,
    ));
    let verified2 = verifier.verify_hex_with(&table_hex, ctx).await.unwrap();
    assert_eq!(verified2.compose_hash, verified.compose_hash);

    // Rotated ASK signed by the same pinned ARK is accepted
    let rot_ask_key = KeyPair::generate_for(&PKCS_ECDSA_P384_SHA384).unwrap();
    let rot_ask_params = ca_params("SYNTH-TURIN-ROTATED-ASK");
    let rot_ask = rot_ask_params
        .signed_by(&rot_ask_key, &chain.ark_issuer)
        .unwrap();
    let rot_issuer = Issuer::new(rot_ask_params, rot_ask_key);
    let (rot_report, rot_vcek) = synth_turin_v5(&rot_issuer, &spec);
    let rot_hex = hex::encode(encode_scale_v0(
        &rot_report,
        &[rot_ask.der().to_vec(), rot_vcek],
        &spec.mr_config,
        &spec.report_data,
    ));
    assert!(verifier.verify_hex_with(&rot_hex, ctx).await.is_ok());
}

#[tokio::test]
async fn rejects_unlisted_cpu_stepping_non_v5_and_dstack_policy_violations() {
    let chain = synth_turin_chain();
    let verifier = DstackSnpVerifier::with_kds_url("http://127.0.0.1:1");
    let ctx = DstackSnpContext {
        anchors: &chain.anchors,
        now: fixed_now_2026(),
    };

    // Unlisted Turin stepping (0x1A, 0x02, 0x02) and Genoa (0x19, 0x11, 0x01) rejected
    for cpuid in [[0x1A, 0x02, 0x02], [0x19, 0x11, 0x01], [0x19, 0x01, 0x01]] {
        let spec = SynthTurinSpec {
            cpuid,
            ..Default::default()
        };
        let err = verifier
            .verify_hex_with(&synth_turin_v5_scale_hex(&chain, &spec), ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(err, AttestationVerificationError::SnpVerificationFailed(ref m) if m.contains("unsupported SNP CPU")),
            "expected unsupported CPU error for {cpuid:?}, got {err:?}"
        );
    }

    // Non-v5 version rejected with UnsupportedReportVersion message
    let spec = SynthTurinSpec::default();
    let (mut v3_report, vcek_der) = synth_turin_v5(&chain.ask_issuer, &spec);
    v3_report[0..4].copy_from_slice(&3u32.to_le_bytes());
    let v3_hex = hex::encode(encode_scale_v0(
        &v3_report,
        &[chain.ask_der.clone(), vcek_der],
        &spec.mr_config,
        &spec.report_data,
    ));
    let err = verifier.verify_hex_with(&v3_hex, ctx).await.unwrap_err();
    assert!(
        matches!(err, AttestationVerificationError::SnpVerificationFailed(ref m) if m.contains("unsupported SNP report version 3")),
        "got {err:?}"
    );

    // VMPL != 0, VLEK signing_key, masked chip key, committed/launch TCB below floor, platform mismatch
    let lower = FullTcb {
        snp: 7,
        ..spec.reported
    };
    let cases: [(&str, SynthTurinSpec); 6] = [
        (
            "VMPL 0",
            SynthTurinSpec {
                vmpl: 1,
                ..Default::default()
            },
        ),
        (
            "unmasked VCEK",
            SynthTurinSpec {
                key_info: 1 << 2,
                ..Default::default()
            },
        ),
        (
            "unmasked VCEK",
            SynthTurinSpec {
                key_info: 1 << 1,
                ..Default::default()
            },
        ),
        (
            "committed_tcb",
            SynthTurinSpec {
                committed: lower,
                ..Default::default()
            },
        ),
        (
            "launch_tcb",
            SynthTurinSpec {
                launch: lower,
                ..Default::default()
            },
        ),
        (
            "platform_info",
            SynthTurinSpec {
                policy: 0,
                plat_info: PLAT_SMT_EN_BIT,
                ..Default::default()
            },
        ),
    ];
    for (needle, bad_spec) in cases {
        let err = verifier
            .verify_hex_with(&synth_turin_v5_scale_hex(&chain, &bad_spec), ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(err, AttestationVerificationError::SnpVerificationFailed(ref m) if m.contains(needle)),
            "expected error containing '{needle}', got {err:?}"
        );
    }
}

#[tokio::test]
async fn kds_caches_valid_vcek_never_caches_garbage_200_and_reports_kds_unavailable() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let chain = synth_turin_chain();
    let spec = SynthTurinSpec::default();
    let (report, vcek_der) = synth_turin_v5(&chain.ask_issuer, &spec);
    let empty_chain_hex = hex::encode(encode_scale_v0(
        &report,
        &[],
        &spec.mr_config,
        &spec.report_data,
    ));
    let ctx = DstackSnpContext {
        anchors: &chain.anchors,
        now: fixed_now_2026(),
    };

    // 1. Unreachable KDS surfaces as SnpKdsUnavailable (distinct from SnpVerificationFailed)
    //    and does not leak the chip ID in the error message.
    let offline = DstackSnpVerifier::with_kds_url("http://127.0.0.1:1");
    let err = offline
        .verify_hex_with(&empty_chain_hex, ctx)
        .await
        .unwrap_err();
    assert!(
        matches!(err, AttestationVerificationError::SnpKdsUnavailable(ref m) if !m.contains("1122334455667788")),
        "expected SnpKdsUnavailable without chip_id, got {err:?}"
    );

    // 2. Mock KDS: first response returns garbage HTTP 200 (must NOT be cached);
    //    second response returns valid DER VCEK; third call must hit the cache (total hits == 2).
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = Arc::clone(&hits);
    let vcek_bg = vcek_der.clone();

    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf).await;
            let n = hits_bg.fetch_add(1, Ordering::SeqCst);
            let body: &[u8] = if n == 0 {
                b"not-a-certificate"
            } else {
                &vcek_bg
            };
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(hdr.as_bytes()).await;
            let _ = stream.write_all(body).await;
        }
    });

    let verifier = DstackSnpVerifier::with_kds_url(format!("http://{addr}/vcek/v1"));
    let first_err = verifier
        .verify_hex_with(&empty_chain_hex, ctx)
        .await
        .unwrap_err();
    assert!(matches!(
        first_err,
        AttestationVerificationError::SnpKdsUnavailable(_)
    ));
    let second = verifier
        .verify_hex_with(&empty_chain_hex, ctx)
        .await
        .unwrap();
    let third = verifier
        .verify_hex_with(&empty_chain_hex, ctx)
        .await
        .unwrap();
    assert_eq!(second.compose_hash, third.compose_hash);
    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "garbage 200 must not be cached, valid VCEK must be cached"
    );
    server.abort();
}

#[test]
fn decodes_msgpack_v1_and_rejects_oversized_reservations_or_trailing() {
    fn mp_str(s: &str, out: &mut Vec<u8>) {
        out.push(0xA0 | s.len() as u8);
        out.extend_from_slice(s.as_bytes());
    }
    fn mp_bin(b: &[u8], out: &mut Vec<u8>) {
        out.push(0xC4);
        out.push(b.len() as u8);
        out.extend_from_slice(b);
    }

    let mut buf = vec![0x83];
    mp_str("version", &mut buf);
    buf.push(1);
    mp_str("stack", &mut buf);
    buf.push(0x82);
    mp_str("kind", &mut buf);
    mp_str("dstack", &mut buf);
    mp_str("data", &mut buf);
    buf.push(0x81);
    mp_str("report_data", &mut buf);
    mp_bin(&[0xAB; 64], &mut buf);
    mp_str("platform", &mut buf);
    buf.push(0x82);
    mp_str("kind", &mut buf);
    mp_str("sev-snp", &mut buf);
    mp_str("data", &mut buf);
    buf.push(0x83);
    mp_str("report", &mut buf);
    mp_bin(&[1, 2, 3, 4], &mut buf);
    mp_str("mr_config", &mut buf);
    mp_str("{}", &mut buf);
    mp_str("cert_chain", &mut buf);
    buf.push(0x90);

    let DecodedDstackAttestation::SevSnp(ev) =
        decode_dstack_attestation(&hex::encode(&buf)).unwrap()
    else {
        panic!("expected SevSnp");
    };
    assert_eq!(ev.report, vec![1, 2, 3, 4]);
    assert_eq!(ev.report_data, [0xAB; 64]);

    // Trailing byte rejected
    buf.push(0x00);
    assert!(decode_dstack_attestation(&hex::encode(&buf)).is_err());

    // Crafted map claiming 100_000 entries in a 10-byte buffer rejected without huge alloc
    let crafted_map = [0xDF, 0x00, 0x01, 0x86, 0xA0, 0x00, 0x00, 0x00, 0x00, 0x00];
    assert!(decode_dstack_attestation(&hex::encode(crafted_map)).is_err());

    // Crafted map where n == remaining (but 2*n > remaining) rejected immediately
    let mut half_map = vec![0xDE, 0x00, 0x04];
    half_map.extend_from_slice(&[0xA0, 0x01, 0xA0, 0x02]); // 4 bytes remaining, needs >= 8
    assert!(decode_dstack_attestation(&hex::encode(half_map)).is_err());

    // SCALE kind 0 (TDX) returns UnsupportedPlatform
    assert!(matches!(
        decode_dstack_attestation(&hex::encode([0x00u8, 0x00, 0x04, 0xAA])).unwrap(),
        DecodedDstackAttestation::UnsupportedPlatform(p) if p == "tdx"
    ));
}

#[test]
fn cert_table_guards_vlek_header_overlap_and_unknown_guids() {
    // VLEK rejected
    let mut vlek = Vec::new();
    vlek.extend_from_slice(&GUID_VLEK);
    vlek.extend_from_slice(&48u32.to_le_bytes());
    vlek.extend_from_slice(&4u32.to_le_bytes());
    vlek.extend_from_slice(&[0u8; 24]);
    vlek.extend_from_slice(&[1, 2, 3, 4]);
    assert!(parse_certificate_table(&vlek).is_err());

    // Header overlap rejected
    let mut overlap = Vec::new();
    overlap.extend_from_slice(&GUID_ASK);
    overlap.extend_from_slice(&24u32.to_le_bytes());
    overlap.extend_from_slice(&4u32.to_le_bytes());
    overlap.extend_from_slice(&GUID_VCEK);
    overlap.extend_from_slice(&72u32.to_le_bytes());
    overlap.extend_from_slice(&4u32.to_le_bytes());
    overlap.extend_from_slice(&[0u8; 24]);
    overlap.extend_from_slice(&[1, 2, 3, 4]);
    assert!(parse_certificate_table(&overlap).is_err());

    // 10,000 unknown GUID entries sharing a 256 KiB payload skip without copying
    let unknown_guid = [0xEEu8; 16];
    let unknown_count = 10_000usize;
    let payload_len = 256 * 1024usize;
    let header_len = (unknown_count + 3) * 24;
    let ask_off = header_len as u32;
    let vcek_off = ask_off + TURIN_ASK_PEM.len() as u32;
    let blob_off = vcek_off + TURIN_VCEK_PEM.len() as u32;

    let mut table =
        Vec::with_capacity(header_len + TURIN_ASK_PEM.len() + TURIN_VCEK_PEM.len() + payload_len);
    for _ in 0..unknown_count {
        table.extend_from_slice(&unknown_guid);
        table.extend_from_slice(&blob_off.to_le_bytes());
        table.extend_from_slice(&(payload_len as u32).to_le_bytes());
    }
    table.extend_from_slice(&GUID_ASK);
    table.extend_from_slice(&ask_off.to_le_bytes());
    table.extend_from_slice(&(TURIN_ASK_PEM.len() as u32).to_le_bytes());
    table.extend_from_slice(&GUID_VCEK);
    table.extend_from_slice(&vcek_off.to_le_bytes());
    table.extend_from_slice(&(TURIN_VCEK_PEM.len() as u32).to_le_bytes());
    table.extend_from_slice(&[0u8; 24]);
    table.extend_from_slice(TURIN_ASK_PEM);
    table.extend_from_slice(TURIN_VCEK_PEM);
    table.resize(table.len() + payload_len, 0xAA);

    let (ask_der, vcek_der) = parse_certificate_table(&table).unwrap();
    assert_eq!(ask_der, cert_bytes_to_der(TURIN_ASK_PEM).unwrap());
    assert_eq!(vcek_der, cert_bytes_to_der(TURIN_VCEK_PEM).unwrap());
}

#[test]
fn vcek_url_formats_turin_correctly() {
    let mut chip = [0u8; 64];
    chip[..8].copy_from_slice(&[0xAB; 8]);
    let header = SnpReportHeader {
        product: Product::Turin,
        cpu_floor: &CPU_MIN_TCBS[0],
        chip_id: chip,
        reported_tcb_raw: 0,
        reported_tcb: FullTcb {
            fmc: Some(1),
            bootloader: 3,
            tee: 3,
            snp: 8,
            microcode: 118,
        },
    };
    assert_eq!(
        vcek_url("https://kds.example/vcek/v1", &header).unwrap(),
        "https://kds.example/vcek/v1/Turin/abababababababab?blSPL=3&teeSPL=3&snpSPL=8&ucodeSPL=118&fmcSPL=1"
    );
}
