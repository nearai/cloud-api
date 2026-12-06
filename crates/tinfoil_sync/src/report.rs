//! The PR body: which rows were added and why nothing else was.

use crate::classify::{Added, Source};

/// GitHub rejects PR bodies over 65536 characters. The report stays well under
/// that; the audit artifact (`observations.json`) always has the full set.
const BODY_BUDGET: usize = 60_000;

/// Shown when the run produced admin pins. Fixed text, so it is not sanitised.
const APPLY_SECTION: &str = "\n## Apply without a deploy\n\n\
**Note:** cloud-api no longer reads this setting from its own store. The platform serves it in \
the runtime configuration that cloud-api polls, so the steps below apply only as far as the \
platform's settings flow accepts them. This wording will change when that flow is final.\n\n\
`tinfoil-admin-pins.json` in this run's audit artifact is a ready-to-PATCH body \
for the model releases above that this run saw live, each carrying its Sigstore bundle (the admin API \
verifies every bundle at PATCH, and cloud-api verifies it again on load).\n\n\
**The PATCH replaces the whole `model_pins` list.** Merge these rows with the \
current value from `GET /v1/admin/settings/tinfoil_trust` first. `$ADMIN_API` is the \
base URL of the admin API.\n\n\
```\n\
curl -X PATCH \"$ADMIN_API/v1/admin/settings/tinfoil_trust\" -H \"Authorization: Bearer $ADMIN_TOKEN\" -H 'Content-Type: application/json' --data @tinfoil-admin-pins.json\n\
```\n";

/// Keep only characters that can appear in slugs, repos, tags and hex, so
/// upstream-supplied text cannot inject markdown or mentions (`@` is not
/// allowed) into the PR body.
pub fn sanitize(s: &str) -> String {
    s.chars()
        .take(200)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/' | ':' | ' ' | '=') {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// Append `line` only if the body stays within `limit` bytes.
fn push_within(out: &mut String, line: &str, limit: usize) -> bool {
    if out.len() + line.len() > limit {
        return false;
    }
    out.push_str(line);
    true
}

pub fn render_markdown(
    added: &[Added],
    notes: &[String],
    date: &str,
    has_admin_pins: bool,
) -> String {
    let mut out = format!("# Tinfoil measurement sync, {date}\n\n");
    if added.is_empty() {
        out.push_str(
            "No new rows: every live measurement that Sigstore confirms is already pinned. \
             Anything observed but not pinned is listed under \"Not pinned\".\n",
        );
    } else {
        out.push_str(
            "Each row below was seen in a live Tinfoil attestation or proxy document and \
             equals the measurement in the release's Sigstore attestation (Fulcio chain, \
             Rekor inclusion, signer `tinfoil-release-publish.yml` in the same repo at the \
             same tag). Router rows additionally passed full SEV-SNP verification \
             (VCEK chain, TCB floor, debug bit, TLS key binding). Model rows are checked \
             against the Sigstore predicate; the model enclaves' own attestations are not \
             verified by this job.\n\n",
        );
        out.push_str("| Kind | Slug | Repo | Tag | Measurement | Source | Observed |\n");
        out.push_str("|---|---|---|---|---|---|---|\n");
        let mut omitted = 0usize;
        for a in added {
            let source = match a.source {
                Source::Live => "live",
                Source::Earlier => "earlier run",
            };
            let row = format!(
                "| {} | {} | {} | {} | `{}` | {} | {} |\n",
                if a.slug.is_none() { "router" } else { "model" },
                a.slug.as_deref().map(sanitize).unwrap_or_default(),
                sanitize(&a.repo),
                sanitize(&a.tag),
                a.measurement
                    .iter()
                    .map(|m| sanitize(m))
                    .collect::<Vec<_>>()
                    .join(","),
                source,
                sanitize(&a.observed_at),
            );
            // Leave room for the notes and the truncation lines.
            if !push_within(&mut out, &row, BODY_BUDGET / 2) {
                omitted += 1;
            }
        }
        if omitted > 0 {
            out.push_str(&format!(
                "\n{omitted} more row(s) omitted to fit the PR body limit; the full list is in \
                 `observations.json` of the run's audit artifact.\n"
            ));
        }
    }
    if has_admin_pins {
        // Small and fixed, so it fits within the budget the rows and notes leave.
        out.push_str(APPLY_SECTION);
    }
    if !notes.is_empty() {
        out.push_str("\n## Not pinned\n\n");
        let mut omitted = 0usize;
        for n in notes {
            if !push_within(&mut out, &format!("- {}\n", sanitize(n)), BODY_BUDGET - 200) {
                omitted += 1;
            }
        }
        if omitted > 0 {
            out.push_str(&format!(
                "\n{omitted} more note(s) omitted; see the audit artifact.\n"
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn added(slug: Option<&str>, tag: &str) -> Added {
        Added {
            slug: slug.map(String::from),
            repo: "tinfoilsh/x".into(),
            tag: tag.into(),
            measurement: vec!["ab".into(), "cd".into()],
            observed_at: "2026-10-07T06:30:00Z".into(),
            source: Source::Live,
        }
    }

    #[test]
    fn lists_added_rows_with_repo_tag_measurement_and_time() {
        let md = render_markdown(
            &[added(None, "v1"), added(Some("m"), "v2")],
            &[],
            "2026-10-07",
            false,
        );
        assert!(
            md.contains("| router |  | tinfoilsh/x | v1 | `ab,cd` | live | 2026-10-07T06:30:00Z |")
        );
        assert!(md.contains("| model | m | tinfoilsh/x | v2 |"));
        assert!(!md.contains("Not pinned"));
    }

    #[test]
    fn empty_run_says_so_and_notes_are_sanitised() {
        let md = render_markdown(
            &[],
            &["x: [evil](http://e) `a`".into()],
            "2026-10-07",
            false,
        );
        assert!(md.contains("No new rows"));
        assert!(md.contains("- x: ?evil??http://e? ?a?"));
    }

    #[test]
    fn mentions_cannot_survive_sanitising() {
        assert_eq!(
            sanitize("@org/team and user@host"),
            "?org/team and user?host"
        );
        let md = render_markdown(&[], &["see @org/team".into()], "2026-10-07", false);
        assert!(md.contains("- see ?org/team"));
        assert!(!md.contains('@'));
    }

    #[test]
    fn oversized_reports_are_truncated_within_the_pr_body_limit() {
        let many: Vec<Added> = (0..2_000)
            .map(|i| {
                let mut a = added(Some(&format!("model-{i}")), "v1");
                a.measurement = vec!["a".repeat(200); 3];
                a
            })
            .collect();
        let notes: Vec<String> = (0..5_000)
            .map(|i| format!("note {i} {}", "x".repeat(150)))
            .collect();
        let md = render_markdown(&many, &notes, "2026-10-07", false);
        assert!(md.len() <= 65_000, "{} bytes", md.len());
        assert!(md.contains("more row(s) omitted"));
        assert!(md.contains("more note(s) omitted"));
        assert!(md.contains("| model | model-0 |"), "earliest rows are kept");
        // A small report is untouched.
        let small = render_markdown(&many[..2], &notes[..2], "2026-10-07", false);
        assert!(!small.contains("omitted"));
    }

    #[test]
    fn pr_body_contains_apply_command() {
        let md = render_markdown(&[added(Some("m"), "v2")], &[], "2026-10-07", true);
        assert!(md.contains("## Apply without a deploy"));
        assert!(md.contains("tinfoil-admin-pins.json"));
        assert!(md.contains("served in") || md.contains("serves it in"));
        assert!(md.contains("replaces the whole `model_pins` list"));
        assert!(md.contains("GET /v1/admin/settings/tinfoil_trust"));
        assert!(md.contains(
            "curl -X PATCH \"$ADMIN_API/v1/admin/settings/tinfoil_trust\" -H \"Authorization: Bearer $ADMIN_TOKEN\" -H 'Content-Type: application/json' --data @tinfoil-admin-pins.json"
        ));
        let none = render_markdown(&[added(Some("m"), "v2")], &[], "2026-10-07", false);
        assert!(!none.contains("Apply without a deploy"));
        // The section survives truncation of rows and notes.
        let many: Vec<Added> = (0..2_000)
            .map(|i| added(Some(&format!("model-{i}")), "v1"))
            .collect();
        let notes: Vec<String> = (0..5_000)
            .map(|i| format!("note {i} {}", "x".repeat(150)))
            .collect();
        let big = render_markdown(&many, &notes, "2026-10-07", true);
        assert!(big.len() <= 65_000, "{} bytes", big.len());
        assert!(big.contains("--data @tinfoil-admin-pins.json"));
    }
}
