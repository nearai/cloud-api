//! The compiled allow-list of Tinfoil router and model measurements.
//!
//! Rows live in `tinfoil_golden_measurements.json` (compiled in with
//! `include_str!`). Rows are only ever added: see [`TinfoilPins::merge_never_remove`].

use std::collections::BTreeMap;

use inference_providers::attested::tinfoil::verifier_port::TinfoilVerifyError;
use serde::{Deserialize, Serialize};

pub const COMPILED_PINS_JSON: &str = include_str!("tinfoil_golden_measurements.json");

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TinfoilPins {
    pub router: Vec<RouterPin>,
    pub models: BTreeMap<String, Vec<ModelPin>>,
}

/// SEV-SNP launch measurement (96 hex chars) of a router release.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouterPin {
    pub measurement: String,
    pub repo: String,
    pub tag: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPin {
    pub registers: Vec<String>,
    pub repo: String,
    pub tag: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

/// Borrowed fields shared by directory entries and sync observations.
pub struct ModelEvidence<'a> {
    pub repo: &'a str,
    pub tag: &'a str,
    pub project: Option<&'a str>,
    pub revision: Option<&'a str>,
    pub kind: &'a str,
    pub registers: &'a [String],
}

/// Register order is significant. Hex letter case is not.
pub fn registers_eq(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.eq_ignore_ascii_case(y))
}

impl ModelPin {
    fn matches(&self, model: &ModelEvidence<'_>) -> bool {
        self.repo == model.repo
            && self.tag == model.tag
            && self.project.as_deref() == model.project
            && self.revision.as_deref() == model.revision
            && registers_eq(&self.registers, model.registers)
    }
}

impl TinfoilPins {
    /// Match the entire release identity and measurement against a single row.
    pub fn matches_model(
        &self,
        slug: &str,
        model: ModelEvidence<'_>,
    ) -> Result<bool, TinfoilVerifyError> {
        if (model.project.is_some() || model.revision.is_some())
            && (model.project.is_none_or(str::is_empty)
                || model.revision.is_none_or(str::is_empty)
                || !matches!(
                    (model.kind, model.registers.len()),
                    ("sev-snp", 1) | ("tdx", 5)
                ))
        {
            return Err(TinfoilVerifyError::Malformed {
                stage: "project_measurement",
            });
        }
        Ok(self
            .models
            .get(slug)
            .is_some_and(|pins| pins.iter().any(|p| p.matches(&model))))
    }

    fn canonicalise(&mut self) {
        self.router.sort();
        self.router.dedup();
        for pins in self.models.values_mut() {
            pins.sort();
            pins.dedup();
        }
        self.models.retain(|_, v| !v.is_empty());
    }

    /// Add every row of `other` that is not already present. Never removes.
    pub fn merge_never_remove(&mut self, other: &TinfoilPins) {
        for r in &other.router {
            if !self.router.contains(r) {
                self.router.push(r.clone());
            }
        }
        for (slug, pins) in &other.models {
            let mine = self.models.entry(slug.clone()).or_default();
            for p in pins {
                if !mine.contains(p) {
                    mine.push(p.clone());
                }
            }
        }
        self.canonicalise();
    }

    /// Canonical file contents: sorted, 2-space pretty JSON, trailing newline.
    pub fn to_canonical_json(&self) -> String {
        let mut c = self.clone();
        c.canonicalise();
        let mut s = serde_json::to_string_pretty(&c).expect("TinfoilPins always serialises");
        s.push('\n');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rp(m: &str) -> RouterPin {
        RouterPin {
            measurement: m.into(),
            repo: "r".into(),
            tag: "t".into(),
        }
    }
    fn mp(r: &str) -> ModelPin {
        ModelPin {
            project: None,
            revision: None,
            registers: vec![r.into()],
            repo: "r".into(),
            tag: "t".into(),
        }
    }

    #[test]
    fn compiled_pins_file_is_canonical() {
        let pins: TinfoilPins = serde_json::from_str(COMPILED_PINS_JSON).unwrap();
        assert_eq!(pins.to_canonical_json(), COMPILED_PINS_JSON);
    }

    #[test]
    fn canonical_json_round_trips() {
        let p: TinfoilPins =
            serde_json::from_str(include_str!("testdata/tinfoil/test_pins.json")).unwrap();
        let s = p.to_canonical_json();
        assert_eq!(serde_json::from_str::<TinfoilPins>(&s).unwrap(), p);
        assert!(s.ends_with('\n'));
    }

    #[test]
    fn merge_never_removes_rows() {
        let mut base = TinfoilPins {
            router: vec![rp("a")],
            models: BTreeMap::from([("m".to_string(), vec![mp("a")])]),
        };
        let other = TinfoilPins {
            router: vec![rp("b")],
            models: BTreeMap::from([
                ("m".to_string(), vec![mp("b")]),
                ("n".to_string(), vec![mp("c")]),
            ]),
        };
        base.merge_never_remove(&other);
        assert_eq!(base.router, vec![rp("a"), rp("b")]);
        assert_eq!(base.models["m"], vec![mp("a"), mp("b")]);
        assert_eq!(base.models["n"], vec![mp("c")]);
        let before = base.clone();
        base.merge_never_remove(&TinfoilPins::default());
        assert_eq!(base, before);
    }

    #[test]
    fn canonical_json_sorts_and_dedups_unsorted_input() {
        let p = TinfoilPins {
            router: vec![rp("b"), rp("a"), rp("b")],
            models: BTreeMap::from([
                ("z".to_string(), vec![mp("2"), mp("1"), mp("2")]),
                ("empty".to_string(), vec![]),
            ]),
        };
        let back: TinfoilPins = serde_json::from_str(&p.to_canonical_json()).unwrap();
        assert_eq!(back.router, vec![rp("a"), rp("b")]);
        assert_eq!(back.models["z"], vec![mp("1"), mp("2")]);
        assert!(!back.models.contains_key("empty"));
    }
}
