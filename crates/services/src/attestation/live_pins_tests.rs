//! Live checks of the served pins against the real providers. All `#[ignore]`d:
//! they need the network and nothing else (public endpoints, no API key, no
//! inference request). They print counts and model names only, never evidence.
//!
//! ```text
//! cargo test -p services --lib live_pins -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use inference_providers::attested::chutes::attestation as transform;
use inference_providers::attested::chutes::client::ChutesClient;
use inference_providers::attested::chutes::evidence::PublicInstanceEvidence;
use inference_providers::attested::chutes::report_data::PublicEvidenceVerifier;
use inference_providers::attested::tinfoil::verifier_port::TinfoilVerifyError;
use inference_providers::attested::tinfoil::{Config, TinfoilRouterSession};
use serde_json::{json, Value};

use super::attested_pins::{empty_pins_handle, fixture, AttestedPinsHandle, AttestedPinsKey};
use super::chutes::{shared_stage_verifier, verify_gpu, verify_quote, ChutesVerifyError};
use super::tinfoil::TinfoilPolicyVerifier;
use super::tinfoil_trust::{TinfoilTrust, TinfoilTrustHandle, TinfoilTrustKey};
use super::verification::AttestationVerifier;
use crate::admin_settings::{AdminSettingsService, Versioned};

/// The runtime-config `settings` section the pins and trust keys read.
struct Live {
    svc: AdminSettingsService,
    pins: AttestedPinsHandle,
    trust: TinfoilTrustHandle,
}

impl Live {
    fn new() -> Self {
        let pins = empty_pins_handle();
        let trust: TinfoilTrustHandle = Arc::new(arc_swap::ArcSwap::from_pointee(Versioned {
            version: 0,
            value: TinfoilTrust::fail_closed_initial(),
        }));
        let svc = AdminSettingsService::builder()
            .register::<AttestedPinsKey>(pins.clone())
            .register::<TinfoilTrustKey>(trust.clone())
            .build();
        Self { svc, pins, trust }
    }

    /// Publish `pins` as one runtime-config refresh. The document must pass the
    /// same check the poller applies.
    fn refresh(&self, pins: Value) {
        let doc = json!({"attested_3p_pins": pins, "tinfoil_trust": {"router_sigstore": true}});
        let doc = doc.as_object().unwrap();
        assert_eq!(self.svc.check(doc), Ok(()), "the poller would refuse it");
        self.svc.apply(doc);
    }

    fn tinfoil_session(&self) -> Arc<TinfoilRouterSession> {
        let verifier = Arc::new(TinfoilPolicyVerifier::new(self.trust.clone()));
        TinfoilRouterSession::new(Config::new(String::new(), 60), verifier).expect("session")
    }
}

/// Tinfoil: verify the live router through its Sigstore release attestation,
/// take the directory the session published, and check that every model with a
/// listed project is accepted with that project and that a wrong project is
/// refused for one model only.
#[tokio::test]
#[ignore = "live: public Tinfoil endpoints only"]
async fn live_pins_tinfoil_models_are_accepted_with_their_listed_project_and_refused_with_another()
{
    let live = Live::new();
    live.refresh(fixture::served());
    let session = live.tinfoil_session();
    session
        .verify_now()
        .await
        .unwrap_or_else(|e| panic!("live router not verified: {}", e.reason()));
    eprintln!(
        "router verified (pin source {:?})",
        session.verified_router_source().map(|s| s.as_str())
    );
    // One directory read: the state the session published.
    let published = session.published_models();
    let with_project: Vec<(&String, String)> = published
        .iter()
        .filter_map(|(slug, entry)| {
            let project = entry.as_ref().ok()?.project.clone()?;
            Some((slug, project))
        })
        .collect();
    eprintln!(
        "directory lists {} models; {} name a project, {} are closed or name none",
        published.len(),
        with_project.len(),
        published.len() - with_project.len()
    );
    assert!(!with_project.is_empty(), "no live model names a project");
    for (slug, project) in &with_project {
        assert!(
            session.model_status(slug, Some(project)).is_ok(),
            "{slug} is refused with its listed project"
        );
    }
    eprintln!(
        "all {} models accepted with their listed project",
        with_project.len()
    );

    let (wrong_slug, _) = with_project[0];
    assert_eq!(
        session
            .model_status(wrong_slug, Some("wrong/project"))
            .unwrap_err(),
        TinfoilVerifyError::ModelProjectMismatch
    );
    assert_eq!(
        session.model_status(wrong_slug, None).unwrap_err(),
        TinfoilVerifyError::ModelProjectNotConfigured
    );
    for (slug, project) in with_project.iter().skip(1) {
        assert!(session.model_status(slug, Some(project)).is_ok());
    }
    eprintln!("`{wrong_slug}` refused with a wrong project; the others still accepted");
}

/// What the public Chutes evidence of one instance proves, ending at the pins:
/// DCAP quote, then the certificate/nonce freshness proof the public endpoint
/// offers, then the register pins read from the live handle, then NVIDIA. The
/// serving verifier differs only in the freshness proof (it binds the instance's
/// E2EE key, which needs an API key).
async fn verify_public_instance(
    inner: &AttestationVerifier,
    pins: &AttestedPinsHandle,
    ev: &PublicInstanceEvidence,
    nonce: &str,
) -> Result<String, ChutesVerifyError> {
    let snapshot = pins.load_full();
    let policy = &snapshot.value.chutes_policy;
    policy.assert_enforceable()?;
    let (Some(body), Some(signature)) = (&ev.attested_body, &ev.signature) else {
        return Err(
            inference_providers::attested::chutes::report_data::ReportDataError::SignedBody(
                "public evidence has no attested_body/signature".to_string(),
            )
            .into(),
        );
    };
    let instance = &ev.evidence;
    let q = verify_quote(inner, instance).await?;
    let cert_der = transform::certificate_der(instance)?;
    PublicEvidenceVerifier.verify(
        &q.report_data,
        nonce,
        &cert_der,
        &instance.quote,
        body,
        signature,
    )?;
    let matched = policy.verify(&q.mrtd, &q.rtmr0, &q.rtmr1, &q.rtmr2, &q.rtmr3)?;
    let config = format!("{} v{}", matched.name, matched.version);
    verify_gpu(
        inner,
        &instance.gpu_evidence,
        &hex::encode(&q.report_data[..32]),
    )
    .await?;
    Ok(config)
}

/// Chutes: fetch fresh public evidence for real instances until one whose
/// registers are pinned in the fixture passes the full verifier with served
/// pins; then revoke that row and check the same evidence is refused.
#[tokio::test]
#[ignore = "live: public Chutes, Intel and NVIDIA endpoints only"]
async fn live_pins_chutes_a_pinned_instance_is_accepted_and_its_revoked_row_is_refused() {
    const MAX_CHUTES: usize = 6;
    let live = Live::new();
    live.refresh(fixture::served());
    let inner = shared_stage_verifier(None);
    let client = ChutesClient::public(60).expect("client");
    let mut chutes = client.list_models().await.expect("model list");
    if let Ok(only) = std::env::var("CHUTES_LIVE_MODEL") {
        chutes.retain(|(m, _)| *m == only);
    }
    eprintln!("{} chutes listed; probing up to {MAX_CHUTES}", chutes.len());

    let mut outcomes: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut instances = 0usize;
    let mut accepted: Option<(PublicInstanceEvidence, String, String)> = None;
    'probe: for (i, (model, chute_id)) in chutes.iter().take(MAX_CHUTES).enumerate() {
        if i > 0 {
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
        let mut nonce = [0u8; 32];
        rand_core::RngCore::fill_bytes(&mut rand_core::OsRng, &mut nonce);
        let nonce = hex::encode(nonce);
        let Ok(evidence) = client.fetch_public_evidence(chute_id, &nonce).await else {
            *outcomes.entry("evidence fetch failed").or_default() += 1;
            continue;
        };
        for ev in &evidence.evidence {
            instances += 1;
            match verify_public_instance(&inner, &live.pins, ev, &nonce).await {
                Ok(config) => {
                    *outcomes.entry("accepted").or_default() += 1;
                    accepted = Some((ev.clone(), nonce.clone(), config));
                    eprintln!(
                        "accepted an instance of `{model}` as `{}`",
                        accepted.as_ref().unwrap().2
                    );
                    break 'probe;
                }
                Err(e) => *outcomes.entry(e.stage()).or_default() += 1,
            }
        }
    }
    eprintln!("{instances} instances verified; outcomes by stage: {outcomes:?}");
    let (ev, nonce, config) = accepted.expect("no live instance matched a pinned row");

    // Revoke every row with the matched name and version, then verify the same
    // evidence again: the measurement stage must refuse it.
    let (name, version) = config.split_once(" v").unwrap();
    let mut without = fixture::served();
    let families = without["chutes"]["families"].as_array_mut().unwrap();
    // A family holds one or many rows; drop the matched row and any family it empties.
    let mut revoked = 0;
    for family in families.iter_mut().filter(|f| f["version"] == version) {
        let rows = family["hardware_rows"].as_array_mut().unwrap();
        let before = rows.len();
        rows.retain(|r| r["name"] != name);
        revoked += before - rows.len();
    }
    families.retain(|f| !f["hardware_rows"].as_array().unwrap().is_empty());
    assert!(revoked > 0, "the matched row was not found in the fixture");
    live.refresh(without);
    let err = verify_public_instance(&inner, &live.pins, &ev, &nonce)
        .await
        .expect_err("the instance of a revoked row must be refused");
    eprintln!(
        "after revoking {revoked} row(s) of `{config}`: the same instance is refused at stage `{}`",
        err.stage()
    );
    assert_eq!(err.stage(), "measurement");
}
