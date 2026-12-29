# Attested provider runtime trust

Attested third-party backup providers (today Chutes and Tinfoil) are trusted differently. Chutes is trusted through measurement pins served in the `attested_3p_pins` runtime setting. Cloud API keeps the last good copy in memory and still runs every attestation check itself on each request path; the pins only say which measurements are acceptable. Tinfoil has no measurement pins: its router is admitted through its Sigstore release attestation and each model by the registry project its catalog row names (see [Tinfoil router trust](tinfoil-router-trust.md)).

## The setting

`attested_3p_pins` is an `admin_settings` key in the `settings` section of the runtime configuration. Its value is `{"chutes":{"families":[...]}}`.

- **Validation.** A setting whose registers are not 96 hex digits, or whose Chutes RTMR3 is all zero is refused whole; the last good pins stay. Empty lists are valid and revoke everything. Unknown fields, such as a retired `tinfoil` member, are ignored.
- **Before the first load** the pins are empty and Chutes refuses.
- **Changes apply without a restart.** The Chutes verifier reads the current pins on each verification, and a cached verdict is reused only while the pins version is unchanged. The Tinfoil trust generation moves when `tinfoil_trust` changes.

Tinfoil also has the `tinfoil_trust` key, which carries only the `router_sigstore` switch (see [Tinfoil router trust](tinfoil-router-trust.md)).

## What is generic

- **One `admin_settings` key per provider's pins.** The owning module defines the type, defaults and validation.
- **A `ProviderPinsSource`** (`crates/services/src/attestation/pins_view.rs`) feeds the public `GET /v1/attestation/pins`. The response is an object keyed by `ProviderSource::as_str()`. Each section describes the provider's live trust inputs. It is served with `Cache-Control: no-store` over HTTP (set for every response by the request-correlation middleware) and memoized in process until a provider's trust version changes.
- **A provider-tagged metric**, `cloud_api.attested_3p.time_to_trust_seconds{provider, kind}`: seconds from a measurement first being rejected to its first admission.

## Adding a provider

1. If the provider is measured, define its pin shape and validation in the `attested_3p_pins` value, and have its verifier read the current pins on each check.
2. Implement `ProviderPinsSource` (`provider()` is the `ProviderSource` name; `version()` is the version of the settings it reads) and add it to the sources list in `build_attestation_routes` in `crates/api/src/lib.rs`.
3. Have the provider's session record rejection and admission with a `TrustTimer` and emit `cloud_api.attested_3p.time_to_trust_seconds` with its `provider:` tag.
4. Extend the pins e2e test with the new provider's section.
