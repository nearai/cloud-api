# Tinfoil router trust

Cloud API sends Tinfoil-backed requests only to a router whose SEV-SNP attestation verifies and whose measurement Cloud API trusts. A router measurement is trusted in one of two ways:

| `pin_source` | Meaning |
|---|---|
| `compiled` | The measurement is in the compiled pins (`crates/services/src/attestation/tinfoil_golden_measurements.json`). |
| `sigstore_atc` | The measurement is not compiled. The ATC bundle for the router carried a Sigstore release attestation that met three conditions. (1) It verifies offline against the Sigstore public-good root. (2) It was signed by GitHub Actions running `.github/workflows/tinfoil-release-publish.yml` in `tinfoilsh/confidential-model-router` at a tag. (3) Its signed `snp_measurement` equals the router's live, AMD-verified measurement, and its subject digest equals the ATC `digest`. |

In both cases the SNP report chain, the debug policy, the minimum TCB, the binding of the report to the router's TLS key, and the router's domain checks run first.

## Kill switch

Cloud API does not store `tinfoil_trust`: the platform serves it as the `tinfoil_trust` entry of `settings` in the runtime configuration (`GET /v1/internal/runtime-config`) that Cloud API polls. Changes are made in the platform's settings, not through Cloud API.

Operators can turn the Sigstore path off without a deploy. Routers are then trusted only through the compiled pins. Set the entry to:

```json
{"router_sigstore": false}
```

The change takes effect on each Cloud API instance at its next poll of the runtime configuration (30 seconds unless the configuration sets another interval). Each Tinfoil session then re-verifies on its next 60-second tick, and a router admitted via `sigstore_atc` is dropped. To return to the default (on), set `"router_sigstore": true`.

After a restart, the Sigstore path stays off (compiled pins only) until the runtime configuration has loaded, and the instance reports not ready until then; a failed load is retried every few seconds, so an outage of cloud-platform cannot re-enable a router an operator disabled. Once loaded, a failed poll keeps the last good value.

## Verifying a `sigstore_atc` router yourself

The model attestation report (`GET /v1/attestation/report?model=<tinfoil-backed model>`) lists the router under the Tinfoil section, with `measurement`, `pin_source`, `tag` and `rekor_log_index`.

1. **Find the signed release in Rekor.** Look up the log entry: `rekor-cli get --log-index <rekor_log_index>` or `https://search.sigstore.dev/?logIndex=<rekor_log_index>`. Its signer identity must be `https://github.com/tinfoilsh/confidential-model-router/.github/workflows/tinfoil-release-publish.yml@refs/tags/<tag>`, with the issuer `https://token.actions.githubusercontent.com`.
2. **Check the release attestation.** Fetch it from `https://github.com/tinfoilsh/confidential-model-router/releases/tag/<tag>`, or with `gh attestation verify --repo tinfoilsh/confidential-model-router`. Its `snp_measurement` predicate field must equal the report's router `measurement`.
3. **Check the router's attestation.** Verify the router's SEV-SNP report independently, either with Tinfoil's verifier or by checking the AMD VCEK chain. Its measurement must be the same value.

## Model pins

Registry projects require a compiled pin. Once a model slug and project have a reviewed pin, the daily sync can propose a new revision or platform. A fresh enclave attestation must match the project's revision, runtime tag and all registers published for that platform. Review the proposed pins before merging. New projects and conflicting measurements for an existing revision and platform require separate review.

For repository releases, an admin can add a verified Sigstore release bundle to `tinfoil_trust.model_pins`. This setting cannot authorize a registry revision.

- **The bundle file.** The daily Tinfoil sync job attaches `tinfoil-admin-pins.json` to every run (`{"model_pins": [...]}`), dry runs included. You can also run the job on demand with `workflow_dispatch` and `dry_run=true`.
- **The setting holds the whole `model_pins` list.** Merge the new rows with the list currently in the platform's settings first.
- **What is checked.** Cloud API verifies every bundle when it loads the setting. It must be a valid Sigstore attestation, signed by that `tinfoilsh/*` repository's release workflow at that tag.
- **What admission checks.** A model is then admitted only when the router's attested proxy document lists it with the same repository, tag and measurement registers as the signed release.
- **Limits.** At most 32 pins, and at most 1 MiB in all.
- **Switch.** `{"admin_model_pins": false}` turns admin pins off without removing them.

The model's attestation report shows `pin_source: "admin"` and the release's `rekor_log_index`.

## Public pins listing

`GET /v1/attestation/pins` needs no authentication. It is provider-neutral: the body is keyed by provider, and the `tinfoil` section returns three things:

- every compiled router and model pin;
- both switches;
- each admin model pin with its verified provenance: tag, Rekor log index, integrated time and measurements.

The `chutes` section lists Chutes' compiled pins (`compiled`) and has `runtime: null`. Raw bundles are not served.

This is the Tinfoil instance of a general pattern; see [Attested provider runtime trust](attested-provider-runtime-trust.md).
