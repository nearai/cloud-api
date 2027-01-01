---
paths:
  - "crates/**/*.rs"
---

# Architecture and design

## Layers (ports and adapters)

`crates/api/src/routes/` (HTTP adapters) call service traits; services in `crates/services/src/<domain>/` hold domain logic and depend only on traits declared in that domain's `ports.rs`; adapters over the cloud-platform routes (`crates/cp_client`) implement those traits. This keeps services testable with fakes and free of Axum types.

- Services take `Arc<dyn SomeTrait>`, never a concrete adapter type.
- New routes call a service trait, not a repository.
- New external state goes behind a trait in the owning domain's `ports.rs`.
- New service: `crates/services/src/<name>/` with `ports.rs` plus `mod.rs`/`service.rs`, exported from `crates/services/src/lib.rs`.
- New endpoint: handler in `crates/api/src/routes/`, wired into the matching `build_*_routes` function in `crates/api/src/lib.rs`, with `utoipa` annotations so it appears in the OpenAPI spec.

## Extend the existing seam

Most changes fit something the repo already does. Extend it rather than adding a parallel path:

| Need | Existing seam |
|---|---|
| New inference backend | implement `InferenceProvider` (`crates/inference_providers/src/lib.rs`), validated and built by `create_external_provider` in `crates/services/src/inference_provider_pool/external.rs`; `ProviderSource` is the closed list of backends |
| New per-chunk streaming side effect (metrics, billing) | the `InterceptStream` wrapper in `crates/services/src/completions/intercept_stream.rs` |
| New routing policy | its own module beside `crates/services/src/inference_provider_pool/context_routing.rs`, not a flag inside the pool's `failover.rs` |
| New state with a closed set of values | a Rust enum with a strict parser |
| Many related parameters | a context struct, as `ProcessStreamContext` does in `crates/services/src/responses/service.rs` |

A new mode flag, a `match` arm on a provider name inside shared code, or a second function that does what an existing one does usually means the change belongs in the existing seam. The pattern vocabulary (Adapter, Decorator, Strategy, Parameter Object) and code-smell names follow https://refactoring.guru/design-patterns and https://refactoring.guru/refactoring/smells.

## Keep abstractions earned

Add a trait, generic, or wrapper only when it has two real implementations or a test seam that needs it now. Avoid one-call pass-through functions and parameters nothing reads, and prefer deleting an unused abstraction to keeping it "for later". Closed enums such as `ProviderSource` are a deliberate closed set, not something to generalize.

## Errors

API errors use `ErrorResponse` (`crates/api/src/models.rs`; the `/v1/messages` routes use `AnthropicErrorResponse`) with OpenAI-style `type` strings such as `invalid_request_error`, `invalid_api_key`, `not_found_error`, `rate_limit_exceeded` and `server_error`; reuse the one a similar route answers. Services return typed errors; routes convert them (see `crates/api/src/conversions.rs` and `crates/api/src/routes/common.rs`). Keep the cause when converting: `map_err(|_| ...)` that discards the source error hides the real failure.

## Runtime configuration

Runtime-changeable config is served by cloud-platform (`GET /v1/internal/runtime-config`, loaded by `crates/cp_client/src/runtime_config`) and applied to owner-registered keys implementing `SettingKey` (`crates/services/src/admin_settings/registry.rs`), registered via `AdminSettingsService::builder().register::<K>(handle)`. Cloud API has no store, table, migration, or admin API for it, and no source of its own: the `settings` section of the document is the only source.

- The owning module defines the key's type, defaults, parsing, and size cap; `admin_settings` knows no key's type.
- Read values through the published typed handle, never raw JSON.
- The document is not a secret store for settings: no credentials or customer data in a `settings` value. Signed public trust inputs are fine because the owner verifies them. Provider credentials and endpoints are never in it: they stay in the process environment. Neither the document nor any value in it is logged or used as a metric label.
- Parse leniently: a key may only gain a field that older builds ignore, because a newer cloud-platform can serve a field this build does not know.
- Until the first load the process is not ready (`/v1/health` answers 503) and every handle keeps the value its owner created it with, so kill switches fail closed. A later failed or refused poll keeps the last good copy.
- A document is refused whole, and the last good copy stays, when a registered key has no entry in `settings` or the entry has the wrong type (`SettingKey::validate`), or when a `client` tunable is outside its range (`cp_client::runtime_config::bounds`; the poll is 1 to 300 seconds). Each refusal is counted by kind (`cloud_api.runtime_config.refresh`), and `cloud_api.runtime_config.last_good_age_seconds` grows while no poll succeeds: alarm on it. The served `version` is a digest of the settings, not a counter, so it is never compared: a changed strong `ETag` is what makes a document new.
- Consumers that need settings at startup register before the load, so a served value governs the first read.
- A request never reads the configuration from cloud-platform: it is loaded at startup and polled in the background (`If-None-Match`; a `304` keeps the state).
- Runtime trust pins for attested backup providers follow `docs/security/attested-provider-runtime-trust.md`.

## Split modules

In `inference_provider_pool/`, `routes/completions/` and `attested/nearai/` each file owns one concern, given by its name and, where the name is not enough, its `//!` header. Put a change in the file that owns it, not in `mod.rs`.

## Function length

`clippy::too_many_lines` fails CI for functions over 160 lines (blank lines and comments not counted; threshold in `clippy.toml`); unit tests of `api`, `services` and `inference_providers` and the `mock_cp` tests are exempt. Split a new long function. Do not add `#[expect(clippy::too_many_lines)]` to avoid it; remove an existing one once its function fits.

## File size

Keep new files under about 1,000 lines. Many existing files are already far larger; when a change adds a sizable new concern to one of them, put it in a new submodule along an existing seam instead of growing the file further.
