//! The Chutes pin rows: software families with their hardware rows, as served in
//! the `attested_3p_pins` setting (see [`super::attested_pins`]).

use inference_providers::attested::chutes::measurements::{
    normalize_register, ChutesMeasurementPolicy, ExpectedMeasurement,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinsFile {
    pub families: Vec<PinFamily>,
}

/// One software release: MRTD + RTMR1/2 + runtime RTMR3 are shared by every
/// hardware row; only RTMR0 varies per hardware/VM sizing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinFamily {
    pub version: String,
    pub mrtd: String,
    pub rtmr1: String,
    pub rtmr2: String,
    pub rtmr3: String,
    pub hardware_rows: Vec<PinRow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinRow {
    pub name: String,
    pub rtmr0: String,
}

impl PinsFile {
    /// Normalise every register to lowercase hex without `0x`.
    pub fn normalise(&mut self) {
        for f in &mut self.families {
            f.mrtd = normalize_register(&f.mrtd);
            f.rtmr1 = normalize_register(&f.rtmr1);
            f.rtmr2 = normalize_register(&f.rtmr2);
            f.rtmr3 = normalize_register(&f.rtmr3);
            for r in &mut f.hardware_rows {
                r.rtmr0 = normalize_register(&r.rtmr0);
            }
        }
    }

    pub fn rows(&self) -> impl Iterator<Item = (&PinFamily, &PinRow)> {
        self.families
            .iter()
            .flat_map(|f| f.hardware_rows.iter().map(move |r| (f, r)))
    }

    pub fn to_policy(&self) -> ChutesMeasurementPolicy {
        ChutesMeasurementPolicy::new(
            self.rows()
                .map(|(f, r)| {
                    ExpectedMeasurement::new(
                        r.name.clone(),
                        f.version.clone(),
                        &f.mrtd,
                        &r.rtmr0,
                        &f.rtmr1,
                        &f.rtmr2,
                        &f.rtmr3,
                    )
                })
                .collect(),
        )
    }
}
