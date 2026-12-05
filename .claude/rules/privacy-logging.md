---
paths:
  - "crates/**/*.rs"
---

# Privacy and logging

This service runs in a TEE and sells privacy. Production logs at `info` and above, and those logs leave the enclave, so anything logged at those levels is effectively disclosed. Customer trust depends on this rule more than any other.

## Log identifiers, never content

Allowed at any level:
- IDs: `conversation_id`, `org_id`, `user_id`, `workspace_id`, `response_id`, `api_key_id`, `session_id`
- Numbers: request counts, token counts, latency, TTFT, ITL, byte sizes
- Error kinds, error codes, HTTP status codes
- System events: startup, shutdown, pool status, auth outcomes (not the credential)

Never log, at any level including `debug`/`trace`:
- Credentials: API keys, session or OAuth tokens, passwords, encryption keys, signed URLs
- Conversation content: messages, prompts, completions, tool arguments/results, file contents
- Customer-authored labels: conversation titles and descriptions, metadata, custom fields, tags
- PII inside user content: names, emails (outside the auth flow), addresses, phone numbers
- Whole request or response bodies

```rust
// Do this
tracing::info!(api_key_id = %key.id, "API key validated");
tracing::warn!(conversation_id = %conv_id, "invalid input format");

// Not this: each line discloses customer data or a credential
tracing::info!("API key: {}", api_key);
tracing::info!("Creating conversation: {}", conversation.title);
tracing::warn!("Invalid input: {}", user_input);
```

## Zero retention: content never leaves the request

Request and response content (messages, prompts, completions, tool arguments and results, files, images, and URLs taken from a request body) is held only for the duration of the request. It may go to the inference provider and back to the client. It must not appear in:

- any log line, metric label, trace attribute, or `Debug` output, at any level;
- any other outbound call: cloud-platform requests (admission, key check, catalog, signatures), usage and signature queue messages, placement or cache writes, database writes.

Allowed on those channels: ids, counts, lengths, model name, status codes, error kinds, routing headers such as stickiness keys.

Enforced by two checks, so a new field or log line cannot slip through review:

- `scripts/check_zdr_logging.py` (lint job) is a tripwire: it rejects logging, printing and span macros that format a request, body, messages, prompt, params, payload or response value, `dbg!`, `field::debug`/`field::display` on such a value, `#[instrument]` without `skip_all`, with `ret`, or with a `fields(...)` entry that records a request or content value, and a raw error value (`?e`, `%err`, `{e}`) in handler and provider code. It matches names, so an alias or a renamed macro gets past it. A green run does not prove nothing leaks; the canary below is the guard. The check fails closed: a macro or attribute it cannot parse is a finding, and it covers every Rust source tree in the repository. Log an id, a count, a length or an error kind instead.
- `crates/api/tests/mock_cp/zdr_canary.rs` puts a unique token in every content field, in the provider's answer and error text, in the API key, in user-supplied headers and in the URL query, then searches all tracing output (and `log` records), captured metric names and labels, the usage queue messages and everything the mock cloud-platform received. Every search is case-insensitive and also looks for the constant token prefix, so a truncated copy is caught; a hashed or re-encoded copy is not. The cloud-platform calls of each request are pinned as an exact multiset (a new call, a repeated call or a missing call fails it), so a change to those calls edits the test in the same PR. Standard output and error are not captured (the static check covers `println!`/`eprintln!`).

When a new request field is added, add it to the canary's request body in the same PR.

Routes the canary does not cover yet (a new route that carries request content needs a case in the canary first):

- `/v1/responses` and the other routes that read or write conversations (they need the database and stay in the database tier);
- embeddings, images, audio, rerank and score;
- model listing and the chat-signature reads.

## Hidden leaks to check

- `{:?}` on a request, message, or config struct prints every field. Log the ID instead, or derive a redacted `Debug`.
- Error values often embed the input that failed (`serde_json` errors quote the offending text, upstream provider errors echo the prompt). Log the error kind or status, not `{e}` / `{e:?}`, when the error can carry customer data.
- `#[tracing::instrument]` records every argument by default. Use `skip_all` and add only ID fields.
- Metric labels are exported too: never put customer-controlled strings in a label.

## Levels

Production does not enable `debug` or `trace`, so detailed diagnostics that contain no customer data (internal state, timings, decision branches) belong there rather than at `info`. The never-log list above still applies at every level.

Before adding a log line, ask whether it could reveal anything about a customer's conversation or activity. If you are unsure whether a value can contain customer data, leave it out of the log.
