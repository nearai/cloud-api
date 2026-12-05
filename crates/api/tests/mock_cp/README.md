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
| `cp.rs` | `MockCp` (wiremock) and one typed fixture per call cloud-api makes: key admission (`POST /v1/check_api_key`, full and identity scope), catalog (`models`, `model-lookup`, `model-names`, `model-access`), chat signatures (`GET`, `PUT`). A unit test decodes each fixture with the production type. |
| `stack.rs` | Builds the app: uninitialized pool, platform client pointed at the mock, mock inference provider, in-memory usage queue. |
| `admission.rs` | Verdicts: valid, revoked, no credit, outage, timeout, malformed answer, model allow-list, identity scope. |
| `completions.rs` | Chat, streamed chat, text completions, aliases, model list, error codes. |
| `usage_events.rs` | Event shape and emission, a refusing queue. |
| `signatures.rs` | Signatures on the event, reads with the caller's key. |
| `zdr_canary.rs` | A token per field (content, key, headers, query) must not reach logs, metrics, the usage queue or any outbound call (chat, streamed and failing chat, text completions, `/v1/messages`, a bad body, an unknown key). Pins each request's platform calls as an exact multiset. Its header lists the paths it does not cover. |

`MockCp::assert_only_calls` checks the platform calls made per request against an allow-list
(`TODAY_PER_REQUEST_CALLS`). Shrink the list as calls are removed from the request path.
`MockCp::assert_calls_since` pins the exact calls of one request, so a repeated admission or a
per-item lookup (N+1) fails.

## Seams

- The only production change is `api::init_domain_services_with_cloud_platform`: the same
  constructor as `init_domain_services_with_pool`, with the platform client and the admission
  timeout passed in instead of read from the environment.
- Database handle: `Database::new(DbPool::uninitialized())`. Repositories are built lazily and
  touch the pool only when used.
- Still unconditional in the real binary and not covered here: `init_database` in `main.rs`
  (`Database::from_config(..).expect(..)`), the admin-settings load (the service starts against
  the closed pool and keeps its defaults), `list_restricted_model_access` (local read),
  and the local fallback for a signature read when the platform cannot answer.
- Tests that need those, or the management plane (organizations, workspaces, keys, credits,
  OAuth), stay in `e2e_all` with the database.
