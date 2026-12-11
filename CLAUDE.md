# CLAUDE.md

## Contribution privacy

Keep contributions, including those prepared with AI agents, focused on the change and how it was tested. Before publishing, review all content and remove any confidential or sensitive information.

Guidance for Claude Code and other agents working in this repository. Topic rules live in `.claude/rules/` and load automatically when you work on matching files (see the index below); review criteria live in `REVIEW.md`.

## Privacy comes first

This service runs in a Trusted Execution Environment, and customer trust depends on never exposing customer data. **IMPORTANT: before adding or changing any log, metric label, or `Debug` output, follow `.claude/rules/privacy-logging.md`.** It defines what may be logged (IDs, counts, latencies, error codes) and what never may (credentials and customer content). Customer content also never goes in an outbound call other than to the inference provider; `scripts/check_zdr_logging.py` and the canary test in `crates/api/tests/mock_cp/` enforce it.

Also: API keys and session tokens are SHA-256 hashed before storage, customer data is encrypted at rest and in transit, authentication flows use HTTPS/TLS, and secrets never go into the repository.

## Database freeze

**IMPORTANT: cloud-api has no migrations. Schema changes land in `nearai/cloud-platform` first, and this repo only bumps the pin in `scripts/cloud-platform-schema.env`. Do not change SQL, queries, or behavior of the code that moved to `nearai/cloud-platform` without the matching cloud-platform PR or an owner exception.** cloud-platform owns the schema; a change here alone silently diverges the two services until phase 2. The full rules and the frozen file list are in `.claude/rules/database.md`.

## Project overview

NEAR AI Cloud API is a Rust multi-tenant AI inference platform running in a TEE:
- **Data plane** (API key auth): OpenAI-compatible inference with streaming.

Nothing under `/v1/admin` is served: it answers the generic `404`. Account, organization, workspace, API key, usage balance and history, credit transfer, billing cost, sign-in and access-token endpoints are served by cloud-platform at the same paths. Here they answer a static `410 Gone` (`routes::unsupported::removed_read_routes` and `removed_write_routes`) without authentication or database access. The Files endpoints (`/v1/files*`) are not registered and answer the generic `404`.

## Commands

```bash
cargo build
cargo run --bin api                     # run the API server locally
docker-compose up -d                    # local stack including PostgreSQL
cargo fmt                               # format
cargo fmt --all -- --check              # CI format check
cargo clippy --all-targets --all-features -- -D warnings   # CI lint
bash scripts/check_dep_guards.sh        # CI dependency guards
cargo nextest run --lib --bins          # unit tests
cargo test -p database --test patroni_failover   # failover regression (needs PostgreSQL)
cargo nextest run --test integration_tests   # vLLM integration (needs a vLLM server)
cargo nextest run -p api --test e2e_mock_cp  # mock cloud-platform e2e, no PostgreSQL (must be nextest: process-wide state)
python3 scripts/check_zdr_logging.py         # logging tripwire (CI lint)
python3 -B -m unittest discover -s scripts/tests   # tests for the CI scripts
python3 scripts/affected_crates.py --paths-file <file>   # crates a change reaches (CI test selection)
```

Local PostgreSQL for tests:

```bash
docker run --name test-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=platform_api -p 5432:5432 -d postgres:latest
```

## Architecture

Cargo workspace:

```
crates/
├── api/                  # HTTP routes and server (Axum)
├── services/             # domain logic; each domain declares its traits in ports.rs
├── database/             # repositories implementing those traits
├── cp_client/            # cloud-platform HTTP client and the adapters over its routes
├── config/               # environment-based configuration
└── inference_providers/  # inference backend abstraction (vLLM and attested providers)
```

The layering rules and the existing seams to extend are in `.claude/rules/architecture.md`. Diagrams and flows: `docs/architecture/c4-diagrams.md`.

### Multi-tenancy

```
Organization (tenant root)
├── Members (owner, admin, member)
├── Workspaces
│   ├── API keys (workspace-scoped)
│   └── Settings
├── Usage limits (org-level enforcement)
└── Rate limits
```

### Authentication

**API keys** authenticate inference: `/v1/chat/completions`, `/v1/responses/*`, attestation. `Authorization: Bearer sk-live-...` or `sk-test-...`; SHA-256 hashed, workspace-scoped, with last-used tracking and optional expiry. This service accepts no session or admin credential.

### Inference

- **Chat Completions** (`POST /v1/chat/completions`, `/v1/completions`): drop-in OpenAI-compatible API, SSE streaming with a `[DONE]` terminator, plus non-streaming.
- **Responses** (`POST /v1/responses`): stateless, with events `response.created`, `response.output_text.delta`, `response.completed`, and `response.failed`. Omitted or null `store` is normalized to `false`; `store: true`, `conversation`, `previous_response_id`, and `background: true` are rejected. Clients provide all prior context in each request.
  - After alias resolution, canonical `openai/` models use one provider-native Responses request. The upstream provider executes native `web_search`; Cloud does not run a tool loop for this transport. Other models use the typed adapter, which does not execute search: `web_search` / `web_context_search` there return 400 with `param: tools`. Neither path writes raw response/item history.
  - Client-managed `function` and `custom` tools are supported, including tools grouped in a `namespace` and Codex's leading developer `additional_tools` declarations. Clients execute returned calls and replay each call with its matching output and prior context in a new request. Preserve `call_id`, names, raw arguments or custom input, and provider metadata such as `thought_signature`.
  - Native requests also accept a top-level client-executed `tool_search` tool (`execution: "client"`, as Codex sends) and forward replayed `tool_search_call` / `tool_search_output` items unchanged. Tools loaded by a `tool_search_output` follow the same client-managed `function` / `custom` / `namespace` rules as declared tools. Hosted (`server`) tool search is rejected, and the typed adapter rejects `tool_search` and its replay items.
  - Typed replay accepts assistant `output_text` and plaintext `reasoning` items, using reasoning content or its summary as prior assistant context. Encrypted-only reasoning requires a native Responses backend. The typed adapter supports text custom tools and the Codex `exec` Lark source grammar; other grammars require a native backend.
  - Native requests forward complete replayed `web_search_call` items and `include` unchanged. Provider support determines the returned fields; Cloud preserves source/citation fields instead of stripping them to make providers match. Typed replay accepts completed search markers alongside assistant text and ignores the markers without repeating the search.
  - Generated tool calls finish with `response.output_item.done`; a successful model turn ends with `response.completed`, including when tools await client execution. Reasoning uses `response.reasoning_text.delta`; failures expose `response.error` in `response.failed` and preserve partial usage. Native hosted tools are limited to `web_search`; other builtin/remote tools, file input, and image-generation/editing output models are rejected. MCP tools are no longer supported: any `mcp` tool returns 400 (`param: "tools"`) before model resolution, and cloud-api has no MCP client.
  - Completed-response gateway attestation remains best-effort: when persistence succeeds, `GET /v1/signature/resp_*` returns signatures over request/response digests, not raw content. Interrupted streams create no partial `resp_*` attestation record.
  - Every stored signature records the organization and workspace of the API key that created it, and only that owner may replace it. `GET /v1/signature/{id}` returns a stored signature to any valid API key, whichever workspace created it, including rows with no owner (stored before owners were recorded), so responses stay verifiable across workspaces. When no signature is stored for the ID but cloud-platform reports that the caller's workspace has a stream for it that ended with a client disconnect, the route returns 200 with `error_code: "STREAM_DISCONNECTED"`; cloud-platform scopes that answer to the caller's organization and workspace, so another workspace's disconnect is 404, and a cloud-platform failure is a 5xx, never 404.
  - Signatures are written to cloud-platform before the response ends, so `GET /v1/signature/{id}` finds one as soon as the response is complete. With a usage destination installed, `SignatureQueueRepository` sends `PUT /v1/internal/chat-signatures` under the caller's key and a short deadline (`CLOUD_PLATFORM_SIGNATURE_WRITE_TIMEOUT_MS`, default 250 ms, inside the client call so the `SignatureWrite` breaker counts a timeout). A usage record carries no signature, so a failed write (timeout, 5xx, open breaker, no key) has no fallback: the signature is lost, counted as `cloud_api.usage_sink.signature_write_outcome` with `outcome:failed` and the `kind` of the failure, and the request is never failed for it. Work that runs outside the request's scope (a stream tail, a spawned finalizer) takes `current_caller_credential()` before it leaves and re-enters it with `with_optional_caller_credential`; a missing key shows as `kind:no_credential` on that counter.
  - Named response-history routes (`/v1/responses/{id}`, its `/cancel` and `/input_items` paths) return authenticated `410 Gone`.

Streaming flow:

```
Client → CompletionService → Provider Pool → provider → inference server → SSE
    → InterceptStream (TTFT, ITL, token counts) → usage tracking (atomic with completion)
```

The engine is streaming-first: tokens reach users in real time, usage is tracked during the stream rather than after, and non-streaming clients get the collected stream.

### Cancelled requests

A client that goes away after the provider was sent its request is billed for what the provider charges, so cancelling is never free provider work. A cancel the provider never saw, and a provider that failed without a byte, cost it nothing and are not billed.

- A metered request with a usage destination runs on a task of its own (`with_inference_scope`, `crates/api/src/middleware/auth.rs`). When the server drops the handler future, the request still runs to its end, so the usage the provider reports is recorded and published as the request's one final.
- Dispatch marker: the provider pool marks the request's usage (`usage_sink::mark_dispatched`) just before each provider request goes out. For chat, text, image generation, image edit, audio transcription and System One, a client that leaves before that mark stops the request (the task is aborted) and it ends `not_billed`; nothing reached the provider. Embeddings, rerank, score and the other routes never mark dispatch and run to their end.
- A provider that failed with no response at all (refused connection, an error before any byte) is `not_billed` whether or not the client was still there.
- A stream the provider had started (a chat id or a byte arrived) that is cut short with no usage report (the client left, or the provider failed mid-stream) is billed the stream's own input-token estimate (the same number whether it is cut before or after its first chunk), no output unless the byte estimate adds some: status `client_cancelled` / `upstream_error_billed`, `billing_basis: input_only` for a pure estimate. A stream dropped before any chunk, after dispatch, is billed that same estimate. A stream that withholds its estimate (a client-encrypted request) bills none. `USAGE_ESTIMATE_INCOMPLETE_STREAMS=false` switches off only the byte estimate of output tokens (`docs/billing/stream-usage-estimates.md`).
- Requests that bill in tokens get the estimate (chat, text, the typed responses adapter, messages). Native `openai/` Responses streams bill only the usage the provider reports. Images and audio bill by count and seconds, have no token estimate, and are billed only for the usage their provider reports.
- One final per request: it is built under the request's lock (`RequestUsage`), so a cancel and a completion that race cannot both bill; whichever builds it first wins and the other is refused. The final also releases the reservation. The ledger must accept a final that bills input tokens only and no output, with `billing_basis: input_only` and `model_id` = the catalog name of the model (the stream's own model name), as for measured usage. The events crate has no `estimated` basis: a stream's byte estimate is recorded as `actual`.
- `cloud_api.usage_sink.cancelled_billed{kind: pre_first_byte|non_streaming|mid_stream, basis: provider|estimate}` counts each billed cancel once. `basis:estimate` is the admission estimate; a stream's own estimate counts as `provider`.

### Model discovery

A discovery server is polled (every 5 minutes by default). `GET /models` returns models and their endpoints, and the provider pool updates dynamically, so there are no hardcoded models: capacity scales as servers are added or removed and failed providers drop out. New requests are balanced round-robin; conversations use sticky routing.

### Database

PostgreSQL 16 with deadpool pooling and Patroni (automatic leader discovery, read-replica balancing). The schema is owned by `nearai/cloud-platform`: cloud-api never migrates at startup. `scripts/apply-schema.sh` applies the pinned schema to local and test databases. See `.claude/rules/database.md`.

### Configuration

Static config: environment variables or a `.env` file (see `env.example`), structs in `crates/config/src/types.rs`, YAML templates in `config/`. Runtime-changeable config is served by cloud-platform in its runtime configuration and applied to registered setting keys: `.claude/rules/architecture.md`.

### Observability

Structured logging with `tracing`; production runs at `info` with per-module levels (`LOG_MODULE_API=info`, `LOG_MODULE_SERVICES=debug`). Metrics go out through OpenTelemetry (OTLP exporter), with Datadog integration available.

### External billing service

Cloud API has no direct Stripe integration. Billing, credits and spend limits live in cloud-platform: Cloud API gets each request's credit decision from the platform's admission call and publishes usage records; it reads no limits from a database.

## Rules index

Each rule has one home; other files point to it rather than restating it.

| File | Applies to | Covers |
|---|---|---|
| `.claude/rules/privacy-logging.md` | `crates/**/*.rs` | what may and may not be logged; zero retention of request content on every outbound channel |
| `.claude/rules/architecture.md` | `crates/**/*.rs` | layers, extending existing seams, errors, runtime config, file size |
| `.claude/rules/rust-correctness.md` | `crates/**/*.rs` | panics, untrusted input, fail-closed, async, races, rolling deploys |
| `.claude/rules/database.md` | `crates/database/**`, `ports.rs`, moved services and routes | database freeze, typed parsing vs migrations, migration mechanics, queries, query cost and load |
| `.claude/rules/testing.md` | tests, `.config/nextest.toml` | tests that can fail, e2e isolation on a shared database |
| `.claude/rules/ci-workflows.md` | `.github/**`, `scripts/**` | workflow trust boundaries, concurrency, required checks |
| `REVIEW.md` | pull requests | severity, what to report and skip |

## API documentation

With the server running: Scalar UI at http://localhost:3000/docs, OpenAPI spec at http://localhost:3000/api-docs/openapi.json (generated from `utoipa` annotations).

The list in `crates/api/src/openapi_deprecation.rs` marks operations as `deprecated` in that spec (documentation only; it changes no behavior). It now holds only `POST /v1/check_api_key`. Routes that moved to the platform service answer `410 Gone` and are not in the spec, so do not add them to the list; content and inference routes stay unmarked.

## Troubleshooting

- **Tests fail to connect to the database**: make sure PostgreSQL is on port 5432 with the `env.example` credentials (see the docker command above).
- **vLLM integration tests fail**: set `VLLM_BASE_URL` (and `VLLM_API_KEY` if needed) and check the model is served.
- **Server won't start**: check required variables in `env.example`, database connectivity, then the startup logs for the specific error.
- **Model discovery not working**: check `MODEL_DISCOVERY_SERVER_URL` is reachable, `MODEL_DISCOVERY_API_KEY` is correct, and the response matches the expected schema.
