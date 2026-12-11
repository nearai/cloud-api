use super::*;

fn fixture() -> (Vec<u8>, Vec<u8>) {
    (
        include_bytes!("../testdata/tinfoil/router_report.bin").to_vec(),
        include_bytes!("../testdata/tinfoil/router_vcek.der").to_vec(),
    )
}
fn verify_fixture(ev: &SnpEvidence<'_>, policy: &SnpPolicy) -> Result<VerifiedSnpReport, SnpError> {
    verify_with_roots(ev, policy, embedded_anchors()?, fixed_now())
}
fn lax() -> SnpPolicy {
    SnpPolicy {
        min_tcb: Tcb {
            bootloader: 0,
            tee: 0,
            snp: 0,
            microcode: 0,
        },
    }
}

#[test]
fn verifies_captured_router_report() {
    let (r, v) = fixture();
    let ok = verify_snp_report(
        &SnpEvidence {
            report: &r,
            vcek_der: &v,
        },
        &lax(),
    )
    .unwrap();
    assert_eq!(hex::encode(ok.measurement), "b3be62c7199d8e4d24f130e5651bdc8a62a2532f72c7e87c986bec54bf5f90bab703ad4dbfc5e45bfd385f8972dfc66c");
    assert_eq!(
        hex::encode(&ok.report_data[..32]),
        "2ac79995464edfb139b34e4ee6269f38d0ab63da92b1a431170dec3bdd0c7c84"
    );
    assert_eq!(
        ok.reported_tcb,
        Tcb {
            bootloader: 10,
            tee: 0,
            snp: 23,
            microcode: 84
        }
    );
}
#[test]
fn rejects_flipped_signature_byte() {
    let (mut r, v) = fixture();
    r[0x2A0] ^= 1;
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Signature
    );
}
#[test]
fn rejects_flipped_measurement_byte() {
    let (mut r, v) = fixture();
    r[0x90] ^= 1;
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Signature
    );
}
#[test]
fn rejects_tcb_below_floor() {
    let (r, v) = fixture();
    let p = SnpPolicy {
        min_tcb: Tcb {
            bootloader: 255,
            tee: 255,
            snp: 255,
            microcode: 255,
        },
    };
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &p
        )
        .unwrap_err(),
        SnpError::Tcb
    );
}
#[test]
fn rejects_tcb_below_floor_in_single_component() {
    let (r, v) = fixture();
    let p = SnpPolicy {
        min_tcb: Tcb {
            bootloader: 0,
            tee: 0,
            snp: 0,
            microcode: 85,
        },
    };
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &p
        )
        .unwrap_err(),
        SnpError::Tcb
    );
}
#[test]
fn rejects_broken_vcek() {
    let (r, mut v) = fixture();
    let n = v.len();
    v[n - 10] ^= 1;
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Chain
    );
}
#[test]
fn rejects_truncated_report() {
    let (r, v) = fixture();
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r[..100],
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Malformed
    );
}
#[test]
fn rejects_garbage_vcek() {
    let (r, _) = fixture();
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &[1, 2, 3]
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Chain
    );
}
#[test]
fn rejects_unsupported_report_version() {
    let (mut r, v) = fixture();
    r[0] = 1;
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Malformed
    );
}
#[test]
fn check_policy_rejects_debug_bit() {
    assert_eq!(check_policy(1 << 19).unwrap_err(), SnpError::Debug);
    assert!(check_policy(0).is_ok());
}
#[test]
fn migrate_ma_bit_is_rejected() {
    assert_eq!(check_policy(1 << 18).unwrap_err(), SnpError::MigrateMa);
    assert_eq!(
        check_policy((1 << 18) | (1 << 19)).unwrap_err(),
        SnpError::Debug
    );
    // The captured router policy (0x30000) has neither bit set.
    assert!(check_policy(0x30000).is_ok());
}
#[test]
fn reported_tcb_is_read_from_0x180_not_0x38() {
    let mut r = vec![0u8; REPORT_LEN];
    r[0x38..0x40].copy_from_slice(&[1, 2, 0, 0, 0, 0, 3, 4]);
    r[0x180..0x188].copy_from_slice(&[10, 20, 0, 0, 0, 0, 30, 40]);
    assert_eq!(
        reported_tcb(&r).unwrap(),
        Tcb {
            bootloader: 10,
            tee: 20,
            snp: 30,
            microcode: 40
        }
    );
}
#[test]
fn turin_product_is_rejected() {
    assert_eq!(
        check_product_supported(Product::Turin).unwrap_err(),
        SnpError::Product
    );
    assert!(check_product_supported(Product::Milan).is_ok());
    assert!(check_product_supported(Product::Genoa).is_ok());
}
#[test]
fn rejects_cert_not_chaining_to_any_embedded_ask() {
    // A Milan ASK is signed by the Milan ARK, not by any ASK: it cannot be a VCEK.
    let (r, _) = fixture();
    let der = embedded_anchors()
        .unwrap()
        .iter()
        .find(|a| a.product == Product::Milan)
        .unwrap()
        .ask_der
        .clone();
    assert_eq!(
        verify_fixture(
            &SnpEvidence {
                report: &r,
                vcek_der: &der
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Chain
    );
}
#[test]
fn embedded_chains_are_self_consistent() {
    let products: Vec<Product> = embedded_anchors()
        .unwrap()
        .iter()
        .map(|a| a.product)
        .collect();
    assert_eq!(products, [Product::Milan, Product::Genoa, Product::Turin]);
}

// ---- synthetic chain: exercises everything behind the signature check ----

use rcgen::{
    BasicConstraints, CertificateParams, CustomExtension, DistinguishedName, DnType, IsCa, Issuer,
    KeyPair, KeyUsagePurpose, PKCS_ECDSA_P384_SHA384,
};
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, ECDSA_P384_SHA384_FIXED_SIGNING};

/// 2026-10-07T00:00:00Z.
fn fixed_now() -> SystemTime {
    UNIX_EPOCH + std::time::Duration::from_secs(1_791_331_200)
}

fn at_year(year: u64) -> SystemTime {
    UNIX_EPOCH + std::time::Duration::from_secs((year - 1970) * 365 * 86_400)
}

fn p384_key() -> KeyPair {
    KeyPair::generate_for(&PKCS_ECDSA_P384_SHA384).unwrap()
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

struct SynthChain {
    anchors: Vec<Anchor>,
    ask_issuer: Issuer<'static, KeyPair>,
}

/// A synthetic ARK -> ASK pair (ECDSA P-384) labelled as `product`.
fn synth_chain(product: Product, ask_not_after: (i32, u8, u8)) -> SynthChain {
    let ark_key = p384_key();
    let ark_params = ca_params("SYNTH-ARK");
    let ark = ark_params.self_signed(&ark_key).unwrap();
    let ark_issuer = Issuer::new(ark_params, ark_key);
    let ask_key = p384_key();
    let mut ask_params = ca_params("SYNTH-ASK");
    ask_params.not_after = rcgen::date_time_ymd(ask_not_after.0, ask_not_after.1, ask_not_after.2);
    let ask = ask_params.signed_by(&ask_key, &ark_issuer).unwrap();
    let anchor = Anchor::new(product, ask.der().to_vec(), ark.der().to_vec()).unwrap();
    SynthChain {
        anchors: vec![anchor],
        ask_issuer: Issuer::new(ask_params, ask_key),
    }
}

#[derive(Clone)]
struct ReportSpec {
    policy: u64,
    tcb: Tcb,
    chip_id: [u8; 64],
}

impl Default for ReportSpec {
    fn default() -> Self {
        Self {
            policy: 0x30000,
            tcb: Tcb {
                bootloader: 10,
                tee: 0,
                snp: 23,
                microcode: 200,
            },
            chip_id: [7; 64],
        }
    }
}

#[derive(Clone)]
struct VcekSpec {
    tcb: Tcb,
    hwid: [u8; 64],
    not_after: (i32, u8, u8),
}

impl VcekSpec {
    fn matching(r: &ReportSpec) -> Self {
        Self {
            tcb: r.tcb,
            hwid: r.chip_id,
            not_after: (2040, 1, 1),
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

/// Signs a report with a fresh synthetic VCEK issued under `chain`.
fn synth_evidence(chain: &SynthChain, rs: &ReportSpec, vs: &VcekSpec) -> (Vec<u8>, Vec<u8>) {
    let vcek_key = p384_key();
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "SYNTH-VCEK");
    params.distinguished_name = dn;
    params.not_before = rcgen::date_time_ymd(2025, 1, 1);
    params.not_after = rcgen::date_time_ymd(vs.not_after.0, vs.not_after.1, vs.not_after.2);
    for (oid, v) in [
        (OID_BOOTLOADER, vs.tcb.bootloader),
        (OID_TEE, vs.tcb.tee),
        (OID_SNP, vs.tcb.snp),
        (OID_UCODE, vs.tcb.microcode),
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
            vs.hwid.to_vec(),
        ));
    let vcek = params.signed_by(&vcek_key, &chain.ask_issuer).unwrap();

    let mut r = vec![0u8; REPORT_LEN];
    r[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
    r[OFF_SIG_ALGO..OFF_SIG_ALGO + 4].copy_from_slice(&1u32.to_le_bytes());
    r[OFF_POLICY..OFF_POLICY + 8].copy_from_slice(&rs.policy.to_le_bytes());
    r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48].copy_from_slice(&[0x42; 48]);
    r[OFF_REPORT_DATA..OFF_REPORT_DATA + 64].copy_from_slice(&[0x24; 64]);
    r[OFF_REPORTED_TCB..OFF_REPORTED_TCB + 8].copy_from_slice(&[
        rs.tcb.bootloader,
        rs.tcb.tee,
        0,
        0,
        0,
        0,
        rs.tcb.snp,
        rs.tcb.microcode,
    ]);
    r[OFF_CHIP_ID..OFF_CHIP_ID + 64].copy_from_slice(&rs.chip_id);
    let rng = SystemRandom::new();
    let signer = EcdsaKeyPair::from_pkcs8(
        &ECDSA_P384_SHA384_FIXED_SIGNING,
        &vcek_key.serialize_der(),
        &rng,
    )
    .unwrap();
    let sig = signer.sign(&rng, &r[..SIGNED_LEN]).unwrap();
    let sig = sig.as_ref();
    assert_eq!(sig.len(), 96);
    for i in 0..48 {
        r[SIGNED_LEN + i] = sig[47 - i];
        r[SIGNED_LEN + 72 + i] = sig[48 + 47 - i];
    }
    (r, vcek.der().to_vec())
}

fn run(
    chain: &SynthChain,
    report: &[u8],
    vcek: &[u8],
    min: Tcb,
    now: SystemTime,
) -> Result<VerifiedSnpReport, SnpError> {
    verify_with_roots(
        &SnpEvidence {
            report,
            vcek_der: vcek,
        },
        &SnpPolicy { min_tcb: min },
        &chain.anchors,
        now,
    )
}

fn zero_tcb() -> Tcb {
    Tcb {
        bootloader: 0,
        tee: 0,
        snp: 0,
        microcode: 0,
    }
}

fn happy(product: Product) -> (SynthChain, Vec<u8>, Vec<u8>) {
    let chain = synth_chain(product, (2040, 1, 1));
    let rs = ReportSpec::default();
    let (r, v) = synth_evidence(&chain, &rs, &VcekSpec::matching(&rs));
    (chain, r, v)
}

#[test]
fn synthetic_milan_chain_verifies() {
    let (chain, r, v) = happy(Product::Milan);
    let ok = run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap();
    assert_eq!(ok.measurement, [0x42; 48]);
    assert_eq!(ok.chip_id, [7; 64]);
    assert_eq!(ok.reported_tcb.microcode, 200);
}

#[test]
fn synthetic_genoa_chain_verifies() {
    let (chain, r, v) = happy(Product::Genoa);
    assert!(run(&chain, &r, &v, zero_tcb(), fixed_now()).is_ok());
}

#[test]
fn synthetic_turin_chain_is_product_error() {
    let (chain, r, v) = happy(Product::Turin);
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Product
    );
}

#[test]
fn synthetic_chain_is_not_accepted_by_the_public_entry() {
    let (_, r, v) = happy(Product::Milan);
    assert_eq!(
        verify_snp_report(
            &SnpEvidence {
                report: &r,
                vcek_der: &v
            },
            &lax()
        )
        .unwrap_err(),
        SnpError::Chain
    );
}

#[test]
fn synthetic_debug_policy_bit_is_rejected_after_valid_signature() {
    let chain = synth_chain(Product::Milan, (2040, 1, 1));
    let rs = ReportSpec {
        policy: 0x30000 | POLICY_DEBUG_BIT,
        ..Default::default()
    };
    let (r, v) = synth_evidence(&chain, &rs, &VcekSpec::matching(&rs));
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Debug
    );
}

#[test]
fn synthetic_migrate_ma_policy_bit_is_rejected() {
    let chain = synth_chain(Product::Milan, (2040, 1, 1));
    let rs = ReportSpec {
        policy: 0x30000 | POLICY_MIGRATE_MA_BIT,
        ..Default::default()
    };
    let (r, v) = synth_evidence(&chain, &rs, &VcekSpec::matching(&rs));
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::MigrateMa
    );
}

#[test]
fn synthetic_chip_id_not_matching_vcek_hwid_is_chain_error() {
    let chain = synth_chain(Product::Milan, (2040, 1, 1));
    let rs = ReportSpec::default();
    let vs = VcekSpec {
        hwid: [9; 64],
        ..VcekSpec::matching(&rs)
    };
    let (r, v) = synth_evidence(&chain, &rs, &vs);
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Chain
    );
}

#[test]
fn synthetic_reported_tcb_not_matching_vcek_tcb_is_chain_error() {
    let chain = synth_chain(Product::Milan, (2040, 1, 1));
    let rs = ReportSpec::default();
    let mut vs = VcekSpec::matching(&rs);
    vs.tcb.snp += 1;
    let (r, v) = synth_evidence(&chain, &rs, &vs);
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Chain
    );
}

#[test]
fn synthetic_tcb_floor_is_enforced() {
    let (chain, r, v) = happy(Product::Milan);
    let min = Tcb {
        microcode: 201,
        ..zero_tcb()
    };
    assert_eq!(
        run(&chain, &r, &v, min, fixed_now()).unwrap_err(),
        SnpError::Tcb
    );
}

#[test]
fn synthetic_tampered_report_is_signature_error() {
    let (chain, mut r, v) = happy(Product::Milan);
    r[OFF_MEASUREMENT] ^= 1;
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Signature
    );
}

#[test]
fn vcek_outside_validity_period_is_rejected() {
    let (chain, r, v) = happy(Product::Milan);
    // VCEK is valid 2025-01-01..2040-01-01.
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), at_year(2021)).unwrap_err(),
        SnpError::Chain
    );
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), at_year(2045)).unwrap_err(),
        SnpError::Chain
    );
    assert!(run(&chain, &r, &v, zero_tcb(), at_year(2030)).is_ok());
}

#[test]
fn expired_ask_is_rejected() {
    let chain = synth_chain(Product::Milan, (2028, 1, 1));
    let rs = ReportSpec::default();
    let (r, v) = synth_evidence(&chain, &rs, &VcekSpec::matching(&rs));
    assert!(run(&chain, &r, &v, zero_tcb(), at_year(2027)).is_ok());
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), at_year(2030)).unwrap_err(),
        SnpError::Chain
    );
}

#[test]
fn vcek_with_trailing_bytes_is_rejected() {
    let (chain, r, mut v) = happy(Product::Milan);
    v.push(0);
    assert_eq!(
        run(&chain, &r, &v, zero_tcb(), fixed_now()).unwrap_err(),
        SnpError::Chain
    );
}

#[test]
fn der_u8_decodes_tcb_components() {
    assert_eq!(der_u8(&[0x02, 0x01, 0x7f]), Ok(0x7f));
    assert_eq!(der_u8(&[0x02, 0x02, 0x00, 0x80]), Ok(0x80));
    assert_eq!(der_u8(&[0x02, 0x02, 0x00, 0xff]), Ok(0xff));
    // 0x80 without the sign-padding byte would be negative.
    assert_eq!(der_u8(&[0x02, 0x01, 0x80]), Err(SnpError::Chain));
    assert_eq!(
        der_u8(&[0x02, 0x03, 0x00, 0x01, 0x02]),
        Err(SnpError::Chain)
    );
    assert_eq!(der_u8(&[0x02, 0x02, 0x00]), Err(SnpError::Chain));
    assert_eq!(der_u8(&[0x04, 0x01, 0x01]), Err(SnpError::Chain));
    assert_eq!(der_u8(&[]), Err(SnpError::Chain));
}

#[test]
fn short_buffers_are_malformed_not_panics() {
    assert_eq!(le_u32(&[0; 2], 0), Err(SnpError::Malformed));
    assert_eq!(le_u64(&[0; 8], 1), Err(SnpError::Malformed));
    assert_eq!(reported_tcb(&[0; 16]), Err(SnpError::Malformed));
}

#[test]
fn tcb_meets_is_component_wise() {
    let min = Tcb {
        bootloader: 10,
        tee: 1,
        snp: 23,
        microcode: 84,
    };
    let newer_boot_older_tee = Tcb {
        bootloader: 11,
        tee: 0,
        snp: 23,
        microcode: 84,
    };
    assert!(!newer_boot_older_tee.meets(&min));
    assert!(min.meets(&min));
    assert!(Tcb {
        bootloader: 255,
        tee: 255,
        snp: 255,
        microcode: 255
    }
    .meets(&min));
}

// ---- dstack AMD SEV-SNP v5 synthetic tests ----

#[allow(clippy::too_many_arguments)]
fn synth_dstack_turin_v5(
    chain: &SynthChain,
    chip_id: [u8; 64],
    vcek_hwid: &[u8],
    reported: DstackTcb,
    committed: DstackTcb,
    launch: DstackTcb,
    vmpl: u32,
    key_info: u32,
    policy: u64,
    plat_info: u64,
) -> (Vec<u8>, Vec<u8>, String, [u8; 64]) {
    use sha2::{Digest, Sha256};

    let encode_turin_tcb = |t: DstackTcb| -> u64 {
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

    let vcek_key = p384_key();
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "SYNTH-TURIN-VCEK");
    params.distinguished_name = dn;
    params.not_before = rcgen::date_time_ymd(2025, 1, 1);
    params.not_after = rcgen::date_time_ymd(2040, 1, 1);
    for (oid, v) in [
        (OID_FMC, reported.fmc.unwrap()),
        (OID_BOOTLOADER, reported.bootloader),
        (OID_TEE, reported.tee),
        (OID_SNP, reported.snp),
        (OID_UCODE, reported.microcode),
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
            vcek_hwid.to_vec(),
        ));
    let vcek = params.signed_by(&vcek_key, &chain.ask_issuer).unwrap();

    let mr_config = r#"{"version":3,"compose_hash":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}"#.to_string();
    let host_data: [u8; 32] = Sha256::new()
        .chain_update(MR_CONFIG_V3_HOST_DATA_DOMAIN)
        .chain_update(mr_config.as_bytes())
        .finalize()
        .into();
    let report_data = [0x5A; 64];

    let mut r = vec![0u8; REPORT_LEN];
    r[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&5u32.to_le_bytes());
    r[OFF_POLICY..OFF_POLICY + 8].copy_from_slice(&policy.to_le_bytes());
    r[OFF_VMPL..OFF_VMPL + 4].copy_from_slice(&vmpl.to_le_bytes());
    r[OFF_SIG_ALGO..OFF_SIG_ALGO + 4].copy_from_slice(&SIG_ALGO_ECDSA_P384_SHA384.to_le_bytes());
    r[OFF_PLAT_INFO..OFF_PLAT_INFO + 8].copy_from_slice(&plat_info.to_le_bytes());
    r[OFF_KEY_INFO..OFF_KEY_INFO + 4].copy_from_slice(&key_info.to_le_bytes());
    r[OFF_REPORT_DATA..OFF_REPORT_DATA + 64].copy_from_slice(&report_data);
    r[OFF_MEASUREMENT..OFF_MEASUREMENT + 48].fill(0x33);
    r[OFF_HOST_DATA..OFF_HOST_DATA + 32].copy_from_slice(&host_data);
    r[OFF_REPORTED_TCB..OFF_REPORTED_TCB + 8]
        .copy_from_slice(&encode_turin_tcb(reported).to_le_bytes());
    r[OFF_CPUID] = 0x1A; // Turin family
    r[OFF_CPUID + 1] = 0x02; // Turin model
    r[OFF_CHIP_ID..OFF_CHIP_ID + 64].copy_from_slice(&chip_id);
    r[OFF_COMMITTED_TCB..OFF_COMMITTED_TCB + 8]
        .copy_from_slice(&encode_turin_tcb(committed).to_le_bytes());
    r[OFF_LAUNCH_TCB..OFF_LAUNCH_TCB + 8].copy_from_slice(&encode_turin_tcb(launch).to_le_bytes());

    let signer = EcdsaKeyPair::from_pkcs8(
        &ECDSA_P384_SHA384_FIXED_SIGNING,
        &vcek_key.serialize_der(),
        &SystemRandom::new(),
    )
    .unwrap();
    let sig = signer.sign(&SystemRandom::new(), &r[..SIGNED_LEN]).unwrap();
    let sig_bytes = sig.as_ref();
    for i in 0..48 {
        r[SIGNED_LEN + i] = sig_bytes[47 - i];
        r[SIGNED_LEN + 72 + i] = sig_bytes[48 + 47 - i];
    }

    (r, vcek.der().to_vec(), mr_config, report_data)
}

#[test]
fn dstack_turin_8byte_hwid_rejects_nonzero_trailing_chip_id() {
    let chain = synth_chain(Product::Turin, (2045, 1, 1));
    let tcb = DstackTcb {
        fmc: Some(1),
        bootloader: 3,
        tee: 3,
        snp: 8,
        microcode: 118,
    };
    let mut chip_ok = [0u8; 64];
    chip_ok[..8].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
    let (r_ok, v_ok, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip_ok,
        &chip_ok[..8],
        tcb,
        tcb,
        tcb,
        0,
        0,
        POLICY_SMT_BIT,
        PLAT_SMT_EN_BIT,
    );
    assert!(verify_dstack_snp_with_roots(
        &r_ok,
        None,
        &v_ok,
        &mr,
        &rd,
        &tcb,
        &chain.anchors,
        fixed_now(),
    )
    .is_ok());

    // Non-zero byte in chip_id[8..] must be rejected for Turin 8-byte HWID.
    let mut chip_bad = chip_ok;
    chip_bad[8] = 0x01;
    let (r_bad, v_bad, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip_bad,
        &chip_ok[..8],
        tcb,
        tcb,
        tcb,
        0,
        0,
        POLICY_SMT_BIT,
        PLAT_SMT_EN_BIT,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(
            &r_bad,
            None,
            &v_bad,
            &mr,
            &rd,
            &tcb,
            &chain.anchors,
            fixed_now(),
        )
        .unwrap_err(),
        SnpError::Chain
    );

    // Raw 8-byte Turin HWID beginning with `04 06` must not be unwrapped as DER OCTET STRING.
    let mut chip_0406 = [0u8; 64];
    chip_0406[..8].copy_from_slice(&[0x04, 0x06, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    let (r_raw, v_raw, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip_0406,
        &chip_0406[..8],
        tcb,
        tcb,
        tcb,
        0,
        0,
        POLICY_SMT_BIT,
        PLAT_SMT_EN_BIT,
    );
    assert!(verify_dstack_snp_with_roots(
        &r_raw,
        None,
        &v_raw,
        &mr,
        &rd,
        &tcb,
        &chain.anchors,
        fixed_now(),
    )
    .is_ok());

    // DER-wrapped 8-byte Turin HWID (`04 08 <8 bytes>`) is also accepted.
    let mut wrapped_hwid = vec![0x04, 0x08];
    wrapped_hwid.extend_from_slice(&chip_0406[..8]);
    let (r_wrap, v_wrap, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip_0406,
        &wrapped_hwid,
        tcb,
        tcb,
        tcb,
        0,
        0,
        POLICY_SMT_BIT,
        PLAT_SMT_EN_BIT,
    );
    assert!(verify_dstack_snp_with_roots(
        &r_wrap,
        None,
        &v_wrap,
        &mr,
        &rd,
        &tcb,
        &chain.anchors,
        fixed_now(),
    )
    .is_ok());
}

#[test]
fn dstack_v5_enforces_vmpl_signing_key_tcb_triad_and_plat_info() {
    let chain = synth_chain(Product::Turin, (2045, 1, 1));
    let tcb = DstackTcb {
        fmc: Some(1),
        bootloader: 3,
        tee: 3,
        snp: 8,
        microcode: 118,
    };
    let lower = DstackTcb { snp: 7, ..tcb };
    let mut chip = [0u8; 64];
    chip[..8].copy_from_slice(&[0xAA; 8]);

    // Non-zero VMPL rejected
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        tcb,
        tcb,
        1,
        0,
        POLICY_SMT_BIT,
        0,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Chain
    );

    // Non-VCEK signing_key (VLEK = 1 -> bit 2) rejected
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        tcb,
        tcb,
        0,
        1 << 2,
        POLICY_SMT_BIT,
        0,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Chain
    );

    // Masked chip key (bit 1) rejected
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        tcb,
        tcb,
        0,
        1 << 1,
        POLICY_SMT_BIT,
        0,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Chain
    );

    // committed_tcb below floor rejected even when reported_tcb passes
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        lower,
        tcb,
        0,
        0,
        POLICY_SMT_BIT,
        0,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Tcb
    );

    // launch_tcb below floor rejected even when reported_tcb passes
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        tcb,
        lower,
        0,
        0,
        POLICY_SMT_BIT,
        0,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Tcb
    );

    // SMT enabled in platform_info when disallowed by guest policy rejected
    let (r, v, mr, rd) = synth_dstack_turin_v5(
        &chain,
        chip,
        &chip[..8],
        tcb,
        tcb,
        tcb,
        0,
        0,
        0,
        PLAT_SMT_EN_BIT,
    );
    assert_eq!(
        verify_dstack_snp_with_roots(&r, None, &v, &mr, &rd, &tcb, &chain.anchors, fixed_now())
            .unwrap_err(),
        SnpError::Malformed
    );
}
