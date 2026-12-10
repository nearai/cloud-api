# DB-free end-to-end tier (mock cloud-platform)

The production router, built with no database pool, against a mock cloud-platform. A code path that
still needs PostgreSQL fails the test with a closed-pool error, which marks a remaining coupling.

```bash
cargo nextest run -p api --test e2e_mock_cp
```

Run it with nextest: the usage queue, the "cloud-platform configured" flag and the tracing
subscriber are process-wide, and nextest gives each test its own process.

## Layout

| File | Role |
|---|---|
| `cp.rs` | `MockCp` (wiremock) and one typed fixture per call cloud-api makes: key checks (`POST /v1/check_api_key`: the identity scope of routes that are not metered, and the full check the gateways read through cloud-api's own route; `MockCp::grant` also answers the key's admit calls), catalog (`models`, `model-lookup`, `model-names`, `model-access`), chat signatures (`GET`, `PUT`; the mock stores what is written and answers reads from it), and the runtime configuration (`GET /v1/internal/runtime-config`: a strong `ETag`, `304` on a held tag, `no-store`; a test serves a new document, fails it or slows it through `MockCp::runtime_config`). A unit test decodes each fixture with the production type. |
| `stack.rs` | Builds the app: uninitialized pool, platform client pointed at the mock, mock inference provider, in-memory usage queue. |
| `admission.rs` | Admission verdicts tenants meet: valid (usage carries the admitted ids), revoked, no credit, outage, timeout, an allow that does not decode, a model the key may not use, identity scope, inactive. |
| `admit_flow.rs` | The admission client: every contract status is one call, never retried, mapped to today's refusal; faults retried with the same request; 503 within the budget; the breaker counts faults only; `degraded_allow`; a body without a model; the 4 KiB limit; the attempt count from the runtime configuration; each route's product, model and counts. |
| `admit.rs` | The admit fixture: `POST /v1/admission/admit` answered from the events crate's wire types (`cp_client::admit`), never from copies. See "The admit fixture" below. |
| `contract.rs` | The fixtures against the contract's own types: the key check against every field `cp_client::Grant` reads, the catalog and signature fixtures through the production adapters, the runtime-configuration document as the route serves it (a document the production type cannot decode is not servable: `serve_refused` is for one refused on purpose), a published record inside the topic's queue delivery envelope and bare on the spill queue, and a catalog version past 2^53 - 1 (no record can be built; the request is served and the failure counted). |
| `check_api_key.rs` | `POST /v1/check_api_key`: the platform's verdict and ids, refusals, and that key checks do not count against the per-key inference limit. |
| `attestation_auth.rs` | Which attestation routes need a key, and the identity scope of the optional key. |
| `completions.rs` | Chat, streamed chat, text completions, aliases, model list, error codes. |
| `streaming.rs` | Usage chunks of a stream (none unless asked, one final chunk, none after an error), the estimate for a stream without provider usage, cached tokens, the first upstream chunk and error. |
| `request_id.rs` | The response `x-request-id` and `Inference-Id` are one server-minted UUIDv7 on every route family (success, stream, 4xx, 410 stubs), a client `x-request-id` is ignored, every platform call (including the signature write at the end of a stream) and the provider carry the minted id, and CORS exposes both headers. |
| `request_priority.rs` | The priority admission grants (`dispatch.request_priority`) reaches the provider; the client's does not. |
| `route_limits.rs` | The route candidate's caps: the output cap sent upstream is the stricter of the candidate's and the request's (streamed and whole-body, including the caller's bytes and the Anthropic source copy), none leaves the request as it is, and an attempt past `timeout_ms` ends as a provider timeout does on chat and on every other route (native Responses and Anthropic included). |
| `cancelled.rs` | A client that goes away is billed: a non-streaming cancel at the provider's usage (and the cancel/completion race), the same cancel when the provider fails (the admission estimate), a pre-first-byte cancel, a connection closed mid-stream. One final each, counted by `cancelled_billed`. |
| `usage_events.rs` | Event shape and emission, a refusing queue, the serving provider's tier. |
| `usage_routes.rs` | Every metered route publishes one message under the id it returns, with its signatures, and makes one admission call. |
| `billing_records.rs` | The unit and id of each non-chat route's message, retry or fail-closed on a refused message, the zero-unit 502, the auto-redact charge, System One. |
| `privacy_settlement.rs` | Error mapping and billed tokens of privacy classify and redact. |
| `internal_usage.rs` | `POST /v1/internal/usage`: service token, body validation, the published record and a failed publish. |
| `removed_routes.rs` | The announced-removed account and billing endpoints answer 410 through the assembled app, with and without credentials; their CORS preflight matches other routes. |
| `retired_routes.rs` | Routes removed from the service answer the generic 404. |
| `runtime_config.rs` | The runtime configuration: not ready (`/v1/health` 503) until the first load and retried while down or slow, a `304` keeps the state, an error or a refused document keeps the last good copy, a changed document flips an attested third-party routing decision without a restart, and a request never reads the configuration. |
| `signature_sync.rs` | Signatures are written with `PUT /v1/internal/chat-signatures` under the caller's key before each signed route's response ends (readable at once through `GET /v1/signature/{id}`, served from what the mock stored); a slow, failing or breaker-open write falls back to the usage message without adding latency past the deadline; a response signature with nowhere to fall back is counted failed. |
| `signatures.rs` | Signatures on the event, reads with the caller's key. |
| `zdr_canary.rs` | A token per field (content, key, headers, query) must not reach logs, metrics, the usage queue or any outbound call (chat, streamed and failing chat, text completions, `/v1/messages`, rerank and a failing rerank, a bad body, an unknown key). Pins each request's platform calls as an exact multiset. Its header lists the paths it does not cover. |

`MockCp::assert_only_calls` checks the platform calls made per request against an allow-list
(`TODAY_PER_REQUEST_CALLS`). Shrink the list as calls are removed from the request path. The
runtime-configuration load and poll are the process's own calls, not a request's: every per-request
pin leaves them out (`RUNTIME_CONFIG_CALL`), and `runtime_config.rs` pins them separately against
the raw request log (one load at startup, one conditional call per poll, none during a request).
The mock's default document polls every five minutes, so a poll never lands inside a pinned request.
Tests wait for background work with `Stack::settled` (no tracked task running, bounded), never a fixed sleep: `published_exactly` uses it to catch a late extra record.
`MockCp::assert_calls_since` pins the exact calls of one request, so a repeated admission or a
per-item lookup (N+1) fails. `Stack::admitted_once` (and `chat_once`, `post_once`) sends a request
and pins its calls to one admission plus the catalog reads and signature write allowed today; the
ported streaming, billing, privacy and usage route tests send every request through it.

## Seams

- The only production change is `api::init_domain_services_with_cloud_platform`: the same
  constructor as `init_domain_services_with_pool`, with the platform client and the admission
  timeout passed in instead of read from the environment.
- Database handle: `Database::new(DbPool::uninitialized())`. Repositories are built lazily and
  touch the pool only when used.
- Still unconditional in the real binary and not covered here: `init_database` in `main.rs`
  (`Database::from_config(..).expect(..)`).
- The tests that drove the app through local key authentication and the usage database
  (`e2e_all`) were deleted. The catalog and pool code they exercised
  keeps its unit tests beside the code; end-to-end cover returns when routing comes from the
  admission answer.

## The admit fixture

Every metered request calls `admit` once (`admit_flow.rs`); `MockCp::admit_for(key, answer)` and
`admit_sequence_for` answer the calls of one key (matched on the body's `key_credential`), and
`MockCp::grant` mounts an allow for the tenant. Its bodies are the events crate's contract
fixtures (feature `fixtures`): the 200 variants with the route a test needs, and the denial of
each code as the fixture has it. The fixture's own tests (in `admit.rs`) decode every contract
fixture with the types cloud-api reads and check that the mock serves them.

- Mount answers with `MockCp::admit(answer)` (every call) or `MockCp::admit_sequence(answers)` (in
  order, the last repeating: a fault on the first replica, then an allow on the second).
  `AdmitAnswer` is `Allow(body)`, `Deny(code)`, `ServerError(status)` (a 5xx with no contract
  `code`: a fault) or `Timeout(delay)` (a 200 that arrives after the client's per-attempt
  timeout). `refused_uri()` is a URL nothing listens on, for the connect-error fault.
- Bodies are built with the events types: `route(n)` (1..n candidates, each with `endpoint_ref`,
  `provider_type`, `upstream_model`, `attested`, limits and `price_idx`), `allowed`, `degraded`
  (`degraded_allow`), `dup` and `denied(code)`. A `Deny` answer uses the status of
  `ErrorCode::http_status`, so every code of the status table (401, 402, 403, 404, 409, 429, 400,
  503 including `no_route`, `admission_rebuilding` and `admission_unavailable`) is one line.
- Every answer carries the request's own `request_id`. A request the contract refuses (a body past
  4 KiB, a `holder_hint` past 128 bytes, an attempt past the wire bound, a body that does not
  decode as the request type, so also a product that is not in the registry) is answered
  `400 invalid_request` and does not use up an answer. The two size limits are constants of the
  fixture: the events crate does not enforce them in `AdmitRequest::is_valid`.
- Requests are recorded: `admit_requests_since(mark)` returns them decoded and
  `assert_one_admit_since(mark)` pins exactly one admit call. The mock does not check the service
  token; read it with `bearers("POST", ADMIT_PATH)`.

## Coverage the deleted database tier gave and this tier does not yet

Behaviours that only the deleted Postgres tier exercised end to end and that the mock tier does not yet cover: gateway signatures over the exact JSON/SSE bytes (hash check is by shape only in `signatures.rs`), provider-signature retention, no signature on an E2EE stream without `[DONE]`, pin release on stream drop; encrypted chat (18 tests, helper-level units remain); provider failover and error mapping (kill-switch failover, first-verification hang, 429/500 -> 502/400); body-hash limit, audio, rerank/score, embeddings. ITA token and report routes keep route unit tests.

Also removed with the database tier and not yet replaced:

- Database encryption job: its admin routes are still mounted and it rewrites stored data, but no test runs it against PostgreSQL any more (17 end-to-end tests removed). Candidate for the "Database tests" job.
- Admin token permissions (9 tests) and admin audit records (4 tests).
