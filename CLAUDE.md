# CLAUDE.md

## Contribution privacy

Keep contributions, including those prepared with AI agents, focused on the change and how it was tested. Before publishing, review all content and remove any confidential or sensitive information.

Guidance for Claude Code and other agents working in this repository. Topic rules live in `.claude/rules/` and load automatically when you work on matching files; each rule has one home, and other files point to it; review criteria live in `REVIEW.md`.

## Privacy comes first

This service runs in a Trusted Execution Environment, and customer trust depends on never exposing customer data. **IMPORTANT: before adding or changing any log, metric label, or `Debug` output, follow `.claude/rules/privacy-logging.md`.** It defines what may be logged (IDs, counts, latencies, error codes) and what never may (credentials and customer content). Customer content also never goes in an outbound call other than to the inference provider; `scripts/check_zdr_logging.py` and the canary test in `crates/api/tests/mock_cp/` enforce it.

Also: this service has no database, client traffic uses HTTPS/TLS, and secrets never go into the repository.

## Routes that are not served

Nothing under `/v1/admin` is served: it answers the generic `404`. Account, organization, workspace, API key, usage balance and history, credit transfer, billing cost, sign-in and access-token endpoints are served by cloud-platform at the same paths. Here they answer a static `410 Gone` (`routes::unsupported::removed_read_routes` and `removed_write_routes`) without authentication. The Files endpoints (`/v1/files*`) are not registered and answer the generic `404`.

## Commands

```bash
cargo fmt --all -- --check              # CI format check
cargo clippy --all-targets --all-features -- -D warnings   # CI lint
bash scripts/check_dep_guards.sh        # CI dependency guards
cargo nextest run -E 'not binary(e2e_mock_cp)'   # every test except the e2e tier (add --lib --bins for unit tests only)
cargo test --doc                        # doctests (nextest does not run them)
cargo nextest run -p api --test e2e_mock_cp  # mock cloud-platform e2e (must be nextest: process-wide state)
python3 scripts/check_zdr_logging.py         # logging tripwire (CI lint)
python3 -B -m unittest discover -s scripts/tests   # tests for the CI scripts
python3 scripts/check_test_rules.py         # test rules (.claude/rules/testing.md), run by CI Lint
python3 scripts/check_references.py            # doc links, repo paths and script names resolve (--self-test runs its own test)
bash scripts/check-docs.sh                   # every .md is listed, within its word cap
```

The layering rules and the existing seams to extend are in `.claude/rules/architecture.md`. This service accepts no session or admin credential: API keys, which cloud-platform issues and checks, are the only credential.

## Signatures

Every stored signature records the organization and workspace of the API key that created it, and only that owner may replace it. `GET /v1/signature/{id}` returns a stored signature to any valid API key, whichever workspace created it, including rows with no owner (stored before owners were recorded), so responses stay verifiable across workspaces. When no signature is stored for the ID but cloud-platform reports that the caller's workspace has a stream for it that ended with a client disconnect, the route returns 200 with `error_code: "STREAM_DISCONNECTED"`; cloud-platform scopes that answer to the caller's organization and workspace, so another workspace's disconnect is 404, and a cloud-platform failure is a 5xx, never 404.

A usage record carries no signature, so a failed write (timeout, 5xx, open breaker, no key) has no fallback: the signature is lost, counted as `cloud_api.usage_sink.signature_write_outcome` with `outcome:failed` and the `kind` of the failure, and the request is never failed for it. Work that runs outside the request's scope (a stream tail, a spawned finalizer) takes `current_caller_credential()` before it leaves and re-enters it with `with_optional_caller_credential`; a missing key shows as `kind:no_credential` on that counter.

## Cancelled requests

A client that goes away after the provider was sent its request is billed for what the provider charges, so cancelling is never free provider work. A cancel the provider never saw, and a provider that failed without a byte, cost it nothing and are not billed.

- Dispatch marker: the provider pool marks the request's usage (`usage_sink::mark_dispatched`) just before each provider request goes out. For chat, text, image generation, image edit, audio transcription and System One, a client that leaves before that mark stops the request (the task is aborted) and it ends `not_billed`; nothing reached the provider. Embeddings, rerank, score and the other routes never mark dispatch and run to their end.
- How a stream cut short after dispatch is billed: `docs/billing/stream-usage-estimates.md`. Images and audio bill by count and seconds, have no token estimate, and are billed only for the usage their provider reports.
- One final per request: it is built under the request's lock (`RequestUsage`), so a cancel and a completion that race cannot both bill; whichever builds it first wins and the other is refused. The final also releases the reservation. The ledger must accept a final that bills input tokens only and no output, with `billing_basis: input_only` and `model_id` = the catalog name of the model (the stream's own model name), as for measured usage. The events crate has no `estimated` basis: a stream's byte estimate is recorded as `actual`.

## API documentation

With the server running: Scalar UI at http://localhost:3000/docs, OpenAPI spec at http://localhost:3000/api-docs/openapi.json (generated from `utoipa` annotations).

The list in `crates/api/src/openapi_deprecation.rs` marks operations as `deprecated` in that spec (documentation only; it changes no behavior). It now holds only `POST /v1/check_api_key`. Routes that moved to the platform service answer `410 Gone` and are not in the spec, so do not add them to the list; content and inference routes stay unmarked.

## Changes

What a change replaces (code, flags, docs, references) goes in the same PR.
