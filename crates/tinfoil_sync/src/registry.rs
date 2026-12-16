//! Propose new measurements only for an already reviewed slug/project pair.
//! The router identifies candidates. Each candidate needs its own fresh quote.

use std::time::Duration;

use services::attestation::tinfoil_pins::{ModelPin, TinfoilPins};
use tinfoil_verifier::{random_nonce, Expected, Pin, Verifier};

use crate::{classify::ModelObservation, probe::ProbeOutput};

fn replica(host: &str) -> bool {
    host.strip_suffix(".tinfoil.containers.tinfoil.dev")
        .is_some_and(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        })
}

fn candidate(base: &TinfoilPins, m: &ModelObservation) -> Option<Expected> {
    let project = m.project.as_deref()?;
    let revision = m.revision.as_deref()?;
    // A revision can add a platform, but cannot replace its runtime or an existing measurement.
    let known = base.models.get(&m.slug)?;
    if !m.repo.is_empty()
        || project.is_empty()
        || revision.is_empty()
        || m.tag.is_empty()
        || !known.iter().any(|p| p.project.as_deref() == Some(project))
        || known.iter().any(|p| {
            p.project == m.project
                && p.revision == m.revision
                && (p.tag != m.tag || p.registers.len() == m.registers.len())
        })
    {
        return None;
    }
    match (m.kind.as_str(), m.registers.as_slice()) {
        ("sev-snp", [launch]) => Expected::parse_sev_snp(launch).ok(),
        ("tdx", [mrtd, a, b, c, d]) => Expected::parse_tdx(mrtd, a, b, c, d).ok(),
        _ => None,
    }
}

async fn verify(
    client: &reqwest::Client,
    host: &str,
    m: &ModelObservation,
    expected: &Expected,
) -> Option<ModelPin> {
    let project = m.project.as_deref()?;
    let revision = m.revision.as_deref()?;
    let nonce = random_nonce().ok()?;
    let url = format!(
        "https://{host}/.well-known/tinfoil-attestation?nonce={}",
        hex::encode(nonce)
    );
    let response = client.get(url).send().await.ok()?.error_for_status().ok()?;
    let body = crate::probe::read_capped(response).await.ok()?;
    let pin = Pin::project(format!("{project}@{revision}"));
    let report = Verifier::default()
        .verify_v3(body.as_bytes(), &nonce, &pin)
        .ok()?;
    let facts = report.verified_facts()?;
    bind(
        m,
        expected,
        facts.config()?.name.as_deref()?,
        facts.runtime()?.tag.as_deref()?,
        &facts.enclave_measurement().expected(),
    )
}

fn bind(
    m: &ModelObservation,
    expected: &Expected,
    name: &str,
    tag: &str,
    measured: &Expected,
) -> Option<ModelPin> {
    let identity = format!("/{}/{}", m.project.as_deref()?, m.revision.as_deref()?);
    (name == identity && tag == m.tag && measured == expected).then(|| m.pin())
}

pub(crate) async fn verified_projects(base: &TinfoilPins, out: &ProbeOutput) -> TinfoilPins {
    let mut pins = TinfoilPins::default();
    let Ok(client) = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
    else {
        return pins;
    };
    for m in &out.observations.models {
        let Some(expected) = candidate(base, m) else {
            continue;
        };
        let hosts = out.replicas.get(&m.slug).into_iter().flatten();
        for host in hosts.filter(|host| replica(host)).take(4) {
            if let Some(pin) = verify(&client, host, m, &expected).await {
                pins.models.insert(m.slug.clone(), vec![pin]);
                break;
            }
        }
        if !pins.models.contains_key(&m.slug) {
            eprintln!(
                "::warning::No matching enclave proof for {}",
                crate::report::sanitize(&m.slug)
            );
        }
    }
    pins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::{merge_verified, Earlier};

    fn example() -> (TinfoilPins, ModelObservation) {
        let mut m = ModelObservation {
            slug: "model".into(),
            project: Some("org/model".into()),
            revision: Some("v1".into()),
            repo: String::new(),
            tag: "v1.0.0".into(),
            kind: "sev-snp".into(),
            registers: vec!["ab".repeat(48)],
        };
        let mut base = TinfoilPins::default();
        base.models.insert(m.slug.clone(), vec![m.pin()]);
        m.revision = Some("v2".into());
        (base, m)
    }

    #[test]
    fn only_known_projects_and_new_measurements_are_candidates() {
        let (base, mut m) = example();
        assert!(candidate(&base, &m).is_some());
        assert!(candidate(&TinfoilPins::default(), &m).is_none());
        m.project = Some("other/model".into());
        assert!(candidate(&base, &m).is_none());
        m.project = Some("org/model".into());
        m.revision = Some("v1".into());
        m.registers = vec!["cd".repeat(48)];
        assert!(candidate(&base, &m).is_none());
        m.kind = "tdx".into();
        assert!(candidate(&base, &m).is_none());
        m.registers = vec!["cd".repeat(48); 5];
        assert!(candidate(&base, &m).is_some());
        m.tag = "v2.0.0".into();
        assert!(candidate(&base, &m).is_none());
    }

    #[test]
    fn one_quote_must_match_every_field_and_register() {
        let (base, mut m) = example();
        for kind in ["sev-snp", "tdx"] {
            m.kind = kind.into();
            m.registers = vec!["cd".repeat(48); if kind == "tdx" { 5 } else { 1 }];
            let expected = candidate(&base, &m).unwrap();
            let name = "/org/model/v2";
            let row = bind(&m, &expected, name, &m.tag, &expected).unwrap();
            assert_eq!(row, m.pin());
            for other in ["/org/other/v2", "/org/model/v3"] {
                assert!(bind(&m, &expected, other, &m.tag, &expected).is_none());
            }
            assert!(bind(&m, &expected, name, "v2.0.0", &expected).is_none());
            for i in 0..m.registers.len() {
                let mut changed = m.clone();
                changed.registers[i] = "ab".repeat(48);
                let measured = candidate(&base, &changed).unwrap();
                assert!(bind(&m, &expected, name, &m.tag, &measured).is_none());
            }
            let mut verified = TinfoilPins::default();
            verified.models.insert(m.slug.clone(), vec![row]);
            let (updated, added) = merge_verified(&base, &Earlier::default(), &verified, "now");
            assert_eq!(added[0].repo, "org/model / v2");
            assert!(
                merge_verified(&updated, &Earlier::default(), &verified, "later")
                    .1
                    .is_empty()
            );
        }
    }

    #[test]
    fn only_direct_replica_hostnames_are_contacted() {
        assert!(replica("model-1.tinfoil.containers.tinfoil.dev"));
        for host in [
            "localhost",
            "127.0.0.1",
            "x.tinfoil.containers.tinfoil.dev.example",
            "localhost:80/.tinfoil.containers.tinfoil.dev",
            "x@y.tinfoil.containers.tinfoil.dev",
        ] {
            assert!(!replica(host));
        }
    }
}
