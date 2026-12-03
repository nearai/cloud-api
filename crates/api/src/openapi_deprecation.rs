//! Marks the routes that are moving to cloud-platform as deprecated in the
//! generated OpenAPI document. Documentation only: no handler, header or
//! status changes.
//!
//! utoipa 5 has no `deprecated` key in `#[utoipa::path]`; the only per-handler
//! form is Rust's `#[deprecated]`, which would warn at every registration site.
//! A `Modify` hook sets the OpenAPI flag from one list instead.

use utoipa::openapi::path::Operation;
use utoipa::openapi::{Deprecated, OpenApi};
use utoipa::Modify;

/// Added at the start of the `check_api_key` description.
pub const DEPRECATION_NOTE: &str = "**Deprecated:** this endpoint will be removed from this API. The removal date has not been set yet.";

/// Operations that move to cloud-platform at the same path.
pub const MOVED_HOST: &str = "https://cloud-platform.near.ai";

/// Removal date of the read operations and of the retired file operations.
pub const READ_REMOVAL_DATE: &str = "2026-12-04";

/// Removal date of the write operations.
pub const WRITE_REMOVAL_DATE: &str = "2026-12-07";

/// Note for an operation that moved to [`MOVED_HOST`] and is removed on `date`.
pub fn moved_note(date: &str) -> String {
    format!(
        "**Deprecated:** this endpoint has moved to {MOVED_HOST} at the same path. It will be removed from this API on {date}."
    )
}

/// Note for an operation that is retired without a replacement.
pub fn retired_note(date: &str) -> String {
    format!("**Deprecated:** this endpoint is retired and will be removed from this API on {date}. There is no replacement.")
}

/// Lowercase HTTP method and OpenAPI path pairs.
type Routes = &'static [(&'static str, &'static str)];

// Operations to deprecate, grouped by the note each gets.
//
// Not listed: `/v1/auth/*`, which moves too but has no `#[utoipa::path]`
// annotation, so it is not in the generated spec for the hook to mark.

/// Keeps the original wording: its removal is not scheduled.
pub const UNDATED: Routes = &[("post", "/v1/check_api_key")];

pub const MOVED_READS: Routes = &[
    ("get", "/v1/organizations"),
    ("get", "/v1/organizations/{org_id}/credit/transfer/capacity"),
    ("get", "/v1/organizations/{org_id}/credit/transfers"),
    ("get", "/v1/organizations/{org_id}/usage/by-model"),
    ("get", "/v1/organizations/{org_id}/usage/history"),
    ("get", "/v1/organizations/{org_id}/usage/metrics"),
    ("get", "/v1/organizations/{org_id}/usage/timeseries"),
    ("get", "/v1/organizations/{org_id}/workspaces"),
    ("get", "/v1/services"),
    ("get", "/v1/services/{service_name}"),
    ("get", "/v1/workspaces/{workspace_id}/api-keys"),
    (
        "get",
        "/v1/workspaces/{workspace_id}/api-keys/{api_key_id}/usage/history",
    ),
];

pub const MOVED_WRITES: Routes = &[
    ("post", "/v1/organizations"),
    ("post", "/v1/organizations/{org_id}/credit/transfer"),
    ("post", "/v1/organizations/{org_id}/workspaces"),
    ("post", "/v1/users/me/access-tokens"),
    ("post", "/v1/workspaces/{workspace_id}/api-keys"),
    ("patch", "/v1/workspaces/{workspace_id}/api-keys/{key_id}"),
    ("delete", "/v1/workspaces/{workspace_id}/api-keys/{key_id}"),
    (
        "patch",
        "/v1/workspaces/{workspace_id}/api-keys/{key_id}/spend-limit",
    ),
];

/// Moved like the reads above, removed on the write operations' date.
pub const MOVED_LATER: Routes = &[
    ("get", "/v1/organizations/{org_id}/usage/balance"),
    ("post", "/v1/billing/costs"),
];

pub const RETIRED: Routes = &[
    ("get", "/v1/files"),
    ("get", "/v1/files/{file_id}"),
    ("delete", "/v1/files/{file_id}"),
    ("get", "/v1/files/{file_id}/content"),
];

/// Every deprecated operation with the note it gets.
pub fn deprecations() -> Vec<(&'static str, &'static str, String)> {
    let groups: [(Routes, String); 5] = [
        (UNDATED, DEPRECATION_NOTE.to_string()),
        (MOVED_READS, moved_note(READ_REMOVAL_DATE)),
        (MOVED_WRITES, moved_note(WRITE_REMOVAL_DATE)),
        (MOVED_LATER, moved_note(WRITE_REMOVAL_DATE)),
        (RETIRED, retired_note(READ_REMOVAL_DATE)),
    ];
    groups
        .into_iter()
        .flat_map(|(routes, note)| {
            routes
                .iter()
                .map(move |(method, path)| (*method, *path, note.clone()))
        })
        .collect()
}

pub struct DeprecatedRoutesAddon;

impl Modify for DeprecatedRoutesAddon {
    fn modify(&self, openapi: &mut OpenApi) {
        for (method, path, note) in deprecations() {
            let Some(item) = openapi.paths.paths.get_mut(path) else {
                continue;
            };
            let operation = match method {
                "get" => item.get.as_mut(),
                "post" => item.post.as_mut(),
                "put" => item.put.as_mut(),
                "patch" => item.patch.as_mut(),
                "delete" => item.delete.as_mut(),
                _ => None,
            };
            if let Some(operation) = operation {
                deprecate(operation, &note);
            }
        }
    }
}

fn deprecate(operation: &mut Operation, note: &str) {
    operation.deprecated = Some(Deprecated::True);
    operation.description = Some(match operation.description.take() {
        Some(description) if !description.is_empty() => {
            format!(
                "{note}

{description}"
            )
        }
        _ => note.to_string(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::collections::HashSet;
    use utoipa::OpenApi as _;

    const METHODS: [&str; 5] = ["get", "post", "put", "patch", "delete"];

    fn spec() -> Value {
        serde_json::to_value(crate::openapi::ApiDoc::openapi()).unwrap()
    }

    #[test]
    fn every_listed_route_is_documented_and_deprecated() {
        let doc = spec();
        for (method, path, note) in deprecations() {
            let operation = &doc["paths"][path][method];
            assert!(
                operation.is_object(),
                "{method} {path}: listed route not found in the spec: was it renamed (update the list) or removed (delete the entry)?"
            );
            assert_eq!(operation["deprecated"], true, "{method} {path}");
            assert!(
                operation["description"]
                    .as_str()
                    .is_some_and(|d| d.starts_with(&note)),
                "{method} {path} lacks the deprecation note"
            );
        }
    }

    #[test]
    fn nothing_else_is_deprecated() {
        let doc = spec();
        let all = deprecations();
        let listed: HashSet<(&str, &str)> = all.iter().map(|(m, p, _)| (*m, *p)).collect();
        for (path, item) in doc["paths"].as_object().unwrap() {
            for method in METHODS {
                let Some(operation) = item.get(method) else {
                    continue;
                };
                let deprecated = operation["deprecated"] == true;
                assert_eq!(
                    deprecated,
                    listed.contains(&(method, path.as_str())),
                    "{method} {path}"
                );
            }
        }
    }

    #[test]
    fn content_paths_stay_in_cloud_api() {
        const CONTENT: [&str; 12] = [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/conversations",
            "/v1/embeddings",
            "/v1/images",
            "/v1/audio",
            "/v1/attestation",
            "/v1/signature",
            "/v1/models",
            "/v1/model",
            "/v1/messages",
        ];
        for (method, path, _) in deprecations() {
            assert!(
                !CONTENT
                    .iter()
                    .any(|c| path == *c || path.starts_with(&format!("{c}/"))),
                "{method} {path} is a content path"
            );
        }
    }

    #[test]
    fn notes_carry_the_removal_dates() {
        let doc = spec();
        let description = |method: &str, path: &str| {
            doc["paths"][path][method]["description"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        };
        let read = description("get", "/v1/organizations/{org_id}/usage/metrics");
        assert!(read.starts_with(
            "**Deprecated:** this endpoint has moved to https://cloud-platform.near.ai at the same path. It will be removed from this API on 2026-12-04."
        ));
        let write = description("post", "/v1/users/me/access-tokens");
        assert!(
            write.contains("https://cloud-platform.near.ai") && write.contains("on 2026-12-07.")
        );
        for (method, path) in MOVED_LATER {
            assert!(
                description(method, path).starts_with(
                    "**Deprecated:** this endpoint has moved to https://cloud-platform.near.ai at the same path. It will be removed from this API on 2026-12-07."
                ),
                "{method} {path}"
            );
        }
        let file = description("delete", "/v1/files/{file_id}");
        assert!(
            file.contains("retired")
                && file.contains("on 2026-12-04.")
                && file.contains("no replacement")
        );
        assert!(!file.contains("cloud-platform"));
        let check = description("post", "/v1/check_api_key");
        assert!(check.starts_with(DEPRECATION_NOTE));
    }

    #[test]
    fn deprecation_keeps_the_existing_description() {
        let mut operation = Operation::new();
        operation.description = Some("Original.".into());
        deprecate(&mut operation, DEPRECATION_NOTE);
        assert_eq!(
            operation.description.as_deref(),
            Some(
                format!(
                    "{DEPRECATION_NOTE}

Original."
                )
                .as_str()
            )
        );
        let mut bare = Operation::new();
        deprecate(&mut bare, DEPRECATION_NOTE);
        assert_eq!(bare.description.as_deref(), Some(DEPRECATION_NOTE));
    }

    /// Every `$ref` in the generated spec names a registered component, so newly
    /// documented operations cannot publish dangling schema references.
    #[test]
    fn every_schema_reference_resolves() {
        fn refs(value: &Value, out: &mut Vec<String>) {
            match value {
                Value::Object(map) => {
                    if let Some(Value::String(target)) = map.get("$ref") {
                        out.push(target.clone());
                    }
                    map.values().for_each(|v| refs(v, out));
                }
                Value::Array(items) => items.iter().for_each(|v| refs(v, out)),
                _ => {}
            }
        }
        let spec = spec();
        let mut found = Vec::new();
        refs(&spec, &mut found);
        let mut missing: Vec<String> = found
            .into_iter()
            .filter(|target| spec.pointer(target.trim_start_matches('#')).is_none())
            .collect();
        missing.sort();
        missing.dedup();
        assert!(missing.is_empty(), "unresolved $ref: {missing:?}");
    }
}
