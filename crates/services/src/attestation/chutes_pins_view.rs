//! Chutes' section of the public pins view served by
//! `GET /v1/attestation/pins`. The pins are the served `attested_3p_pins`
//! setting (reported under `compiled`); Chutes has no other trust input, hence
//! `runtime` is always `null`.

use std::sync::Arc;

use serde::Serialize;

use super::attested_pins::AttestedPinsKey;
use super::chutes_pins::{PinFamily, PinsFile};
use super::pins_view::ProviderPinsSource;
use crate::admin_settings::AdminSettingsService;

/// One compiled row: a software release's registers on one hardware sizing.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ChutesCompiledRowView {
    pub name: String,
    pub version: String,
    pub mrtd: String,
    pub rtmr0: String,
    pub rtmr1: String,
    pub rtmr2: String,
    pub rtmr3: String,
}

/// Families in canonical order: rows of one software identity grouped into one family
/// (the served pins carry one hardware row per family), families stable-sorted by
/// version, rows by name.
fn canonical_families(pins: &PinsFile) -> Vec<PinFamily> {
    let mut families: Vec<PinFamily> = Vec::new();
    for family in &pins.families {
        match families.iter_mut().find(|f| {
            (&f.version, &f.mrtd, &f.rtmr1, &f.rtmr2, &f.rtmr3)
                == (
                    &family.version,
                    &family.mrtd,
                    &family.rtmr1,
                    &family.rtmr2,
                    &family.rtmr3,
                )
        }) {
            Some(known) => known
                .hardware_rows
                .extend(family.hardware_rows.iter().cloned()),
            None => families.push(family.clone()),
        }
    }
    families.sort_by(|a, b| a.version.cmp(&b.version));
    for family in &mut families {
        family.hardware_rows.sort_by(|a, b| a.name.cmp(&b.name));
    }
    families
}

pub fn chutes_compiled_view(pins: &PinsFile) -> Vec<ChutesCompiledRowView> {
    let canonical = PinsFile {
        families: canonical_families(pins),
    };
    canonical
        .rows()
        .map(|(f, row)| ChutesCompiledRowView {
            name: row.name.clone(),
            version: f.version.clone(),
            mrtd: f.mrtd.clone(),
            rtmr0: row.rtmr0.clone(),
            rtmr1: f.rtmr1.clone(),
            rtmr2: f.rtmr2.clone(),
            rtmr3: f.rtmr3.clone(),
        })
        .collect()
}

/// Chutes' section of the pins view, versioned by the `attested_3p_pins` setting.
pub struct ChutesPinsSource {
    settings: Arc<AdminSettingsService>,
}

impl ChutesPinsSource {
    pub fn new(settings: Arc<AdminSettingsService>) -> Self {
        Self { settings }
    }
}

impl ProviderPinsSource for ChutesPinsSource {
    fn provider(&self) -> &'static str {
        "chutes"
    }

    fn version(&self) -> u64 {
        self.settings.version::<AttestedPinsKey>()
    }

    fn public_view(&self) -> serde_json::Value {
        // Read after `version()`, so the view is never older than its version.
        let pins = self.settings.current::<AttestedPinsKey>();
        serde_json::json!({"compiled": chutes_compiled_view(&pins.chutes), "runtime": null})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attestation::attested_pins::{empty_pins_handle, fixture};

    fn source() -> (ChutesPinsSource, Arc<AdminSettingsService>) {
        let settings = Arc::new(
            AdminSettingsService::builder()
                .register::<AttestedPinsKey>(empty_pins_handle())
                .build(),
        );
        (ChutesPinsSource::new(settings.clone()), settings)
    }

    #[test]
    fn lists_every_served_row_and_has_no_runtime_pins() {
        let (source, settings) = source();
        assert_eq!(source.version(), 0);
        assert_eq!(source.public_view()["compiled"], serde_json::json!([]));
        settings.apply(
            serde_json::json!({"attested_3p_pins": fixture::served()})
                .as_object()
                .unwrap(),
        );
        assert_eq!(source.version(), 1);
        let v = source.public_view();
        assert_eq!(
            v["compiled"].as_array().unwrap().len(),
            fixture::served_pins().chutes.rows().count()
        );
        assert!(v["runtime"].is_null());
        let row = &v["compiled"][0];
        for k in [
            "name", "version", "mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3",
        ] {
            assert!(row[k].is_string(), "{k}");
        }
    }

    fn set_of(v: &serde_json::Value) -> std::collections::BTreeSet<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|row| row.to_string())
            .collect()
    }

    /// The view of the served fixture carries exactly the fixture's content under the
    /// documented field names. Order is not part of the contract.
    #[test]
    fn the_view_of_the_served_pins_has_the_content_of_the_fixture() {
        let doc = fixture::served();
        let served = fixture::served_pins();
        let chutes = serde_json::to_value(chutes_compiled_view(&served.chutes)).unwrap();

        // Chutes: one row per (family, hardware row), registers from both.
        let mut expected = Vec::new();
        for family in doc["chutes"]["families"].as_array().unwrap() {
            for row in family["hardware_rows"].as_array().unwrap() {
                expected.push(serde_json::json!({
                    "name": row["name"], "version": family["version"],
                    "mrtd": family["mrtd"], "rtmr0": row["rtmr0"], "rtmr1": family["rtmr1"],
                    "rtmr2": family["rtmr2"], "rtmr3": family["rtmr3"],
                }));
            }
        }
        // The view lists each distinct row once, so compare as sets.
        assert_eq!(set_of(&chutes), set_of(&serde_json::Value::Array(expected)));
        assert!(chutes.as_array().unwrap().len() <= served.chutes.rows().count());
    }
}
