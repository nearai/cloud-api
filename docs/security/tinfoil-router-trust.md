# Tinfoil router trust

Cloud API sends Tinfoil-backed requests only to a router whose SEV-SNP attestation verifies and whose Sigstore release attestation vouches for it. The router report shows `pin_source: "sigstore_atc"`: the ATC bundle for the router carried a release attestation that met three conditions. (1) It verifies offline against the Sigstore public-good root. (2) It was signed by GitHub Actions running `confidential-model-router/.github/workflows/tinfoil-release-publish.yml` in `tinfoilsh/confidential-model-router` at a tag. (3) Its signed `snp_measurement` equals the router's live, AMD-verified measurement, and its subject digest equals the ATC `digest`.

The SNP report chain, the debug policy, the minimum TCB, the binding of the report to the router's TLS key, and the router's domain checks run first. There are no served or compiled router measurements.

## Kill switch

Cloud API does not store `tinfoil_trust`: the platform serves it as the `tinfoil_trust` entry of `settings` in the runtime configuration (`GET /v1/internal/runtime-config`) that Cloud API polls. Changes are made in the platform's settings, not through Cloud API.

Operators can turn the Sigstore path off without a deploy. No router is then admitted, so Tinfoil is refused. Set the entry to:

```json
{"router_sigstore": false}
```

The change takes effect on each Cloud API instance at its next poll of the runtime configuration (30 seconds unless the configuration sets another interval). Each Tinfoil session then re-verifies on its next 60-second tick, and the router is dropped. To return to the default (on), set `"router_sigstore": true`.

After a restart, the Sigstore path stays off (Tinfoil refused) until the runtime configuration has loaded, and the instance reports not ready until then; a failed load is retried every few seconds, so an outage of cloud-platform cannot re-enable a router an operator disabled. Once loaded, a failed poll keeps the last good value.

## Verifying the router yourself

The model attestation report (`GET /v1/attestation/report?model=<tinfoil-backed model>`) lists the router under the Tinfoil section, with `measurement`, `pin_source`, `tag` and `rekor_log_index`.

1. **Find the signed release in Rekor.** Look up the log entry: `rekor-cli get --log-index <rekor_log_index>` or `https://search.sigstore.dev/?logIndex=<rekor_log_index>`. Its signer identity must be `https://github.com/tinfoilsh/confidential-model-router/.github/workflows/tinfoil-release-publish.yml@refs/tags/<tag>`, with the issuer `https://token.actions.githubusercontent.com`.
2. **Check the release attestation.** Fetch it from `https://github.com/tinfoilsh/confidential-model-router/releases/tag/<tag>`, or with `gh attestation verify --repo tinfoilsh/confidential-model-router`. Its `snp_measurement` predicate field must equal the report's router `measurement`.
3. **Check the router's attestation.** Verify the router's SEV-SNP report independently, either with Tinfoil's verifier or by checking the AMD VCEK chain. Its measurement must be the same value.

## Models

Cloud API does not check a Tinfoil model's measurement. Each Tinfoil model's catalog row names its registry project beside `upstream_model`:

```json
{"upstream_model": "glm-5-3", "project": "tinfoil-inference/glm-5-3"}
```

After the router is verified, a model is served only when the router's directory entry for its slug names exactly that project. A row with no `project`, an entry with no or a different `project`, or an entry that does not parse refuses that model only. Any revision, tag, measurement or platform the verified router lists is accepted. A change to a row's `project` applies at the next catalog refresh, without a restart. The revision a slug publishes is logged when a session first sees it or it changes; nothing gates on it.

This means Tinfoil, through its verified router, decides which revision of a project serves a model. Cloud API does not approve revisions.

The model's attestation report (`model_entry`) carries the `project` and `revision` the router published, `project_checked: true` and `measurement_checked: false`, the router's other statements for that entry unchanged under `published_unchecked` (capped at 16 KiB of JSON; over the cap it is replaced by `{"omitted": true, "bytes": N}`), and the replicas. Those statements were not checked by Cloud API.

The `tinfoil_trust` entry only carries the `router_sigstore` switch; other fields in it (including retired model-pin fields) are ignored.

## Public pins listing

`GET /v1/attestation/pins` needs no authentication. It is provider-neutral: the body is keyed by provider, and the `tinfoil` section returns:

- `runtime.router_sigstore`: whether a router is admitted through its Sigstore release attestation (off: Tinfoil is refused);
- `models`: `check: "registry_project"` and `measurement_checked: false`.

The `chutes` section lists Chutes' served pins (`compiled`) and has `runtime: null`.

This is the Tinfoil instance of a general pattern; see [Attested provider runtime trust](attested-provider-runtime-trust.md).
