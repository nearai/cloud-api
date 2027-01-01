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

API errors use `ErrorResponse` (`crates/api/src/models.rs`; the `/v1/messages` routes use `AnthropicErrorResponse`) with OpenAI-style `type` strings such as `invalid_request_error`, `authentication_error`, `not_found_error`, `rate_limit_error` and `server_error`; reuse an existing one. Services return typed errors; routes convert them (see `crates/api/src/conversions.rs` and `crates/api/src/routes/common.rs`). Keep the cause when converting: `map_err(|_| ...)` that discards the source error hides the real failure.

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

Put a change in the file that owns the concern; test files are not listed.

- `crates/services/src/inference_provider_pool/`: `mod.rs`: the pool struct, provider registration, signing keys, attestation reports; `chat.rs` / `non_chat.rs`: chat completion entry points / every other modality; `failover.rs`: candidate selection and the retry loop; `error_classify.rs`: retry decisions, error sanitizing, attempt metrics; `context_routing.rs`: input estimate and context-window routing; `body_size.rs`: input estimate counted while a request body is parsed; `route_limits.rs`: the per-candidate attempt bound; `provider_attribution.rs`: result types that name the serving provider; `external.rs`: external and attested third-party providers; `inference_url.rs`: loading inference-URL models; `discovery.rs`: per-backend attestation discovery and pin updates; `verifier.rs`: verified backend clients and channel binding; `refresh.rs`: periodic refresh and removal of stale providers
- `crates/api/src/routes/completions/`: `mod.rs`: shared helpers (aliases, encryption headers, receipts, usage records); `chat.rs`, `text.rs`: `/v1/chat/completions`, `/v1/completions`; `chat_stream.rs`: rewriting stream chunks, stream usage and error frames; `chat_auto_redact.rs`: redacting requests and unredacting replies; `embeddings.rs`, `images.rs`, `audio.rs`, `rerank.rs`, `score.rs`: that modality's handlers; `privacy.rs` (with `privacy/signatures.rs` for receipts): classify and redact; `models.rs`: model listings; `billing.rs`: guards for provider-reported usage
- `crates/inference_providers/src/attested/nearai/`: `mod.rs`: config, provider construction, the `InferenceProvider` impls and non-chat calls; `chat.rs`: chat dispatch, streaming and not; `send.rs`: sending over pinned backends, index fallback, TTFT probing; `connections.rs`: per-index verification and pre-warm; `fleet.rs`: per-provider routing state; `prefix_router.rs`: first-turn routing key; `headers_errors.rs`: request headers, payload preparation, upstream error mapping; `attestation.rs`: report collection per backend; `signatures.rs`: signature fetch; `ephemeral.rs`: requests pinned to an ephemeral model key

## Function length

`clippy::too_many_lines` fails CI for functions over 160 lines (blank lines and comments not counted; threshold in `clippy.toml`); test code is exempt. Split a new long function. Do not add `#[expect(clippy::too_many_lines)]` to avoid it; remove an existing one once its function fits.

## File size

Keep new files under about 1,000 lines. Many existing files are already far larger; when a change adds a sizable new concern to one of them, put it in a new submodule along an existing seam instead of growing the file further.
