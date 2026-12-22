# Privacy response signatures

Successful `POST /v1/privacy/classify` and `POST /v1/privacy/redact` responses
with a valid upstream `id` support `GET /v1/signature/{id}`. URL-encode the ID
when constructing the lookup path. Both `signing_algo=ecdsa` and
`signing_algo=ed25519` are supported.

- `id` is the classifier's response ID. Classify preserves the entire upstream
  response body byte for byte. Redact carries that ID into its final JSON.
- `Inference-Id` is the request id (`docs/request-id.md`), and it is the billing key: the
  usage record is keyed by the request id and its attempt. The classifier's `id` is not
  sent with the usage record.
- No `X-Generation-Id`, separate signature ID, or second redaction ID is added.

Privacy uses the same ID and lookup contract as other inference endpoints:
providers must issue a unique response ID for each inference, and signature
lookup requires a valid API key but does not enforce receipt ownership by
organization or API key. IDs share the existing receipt and billing namespaces.

The receipt has `signature_kind: gateway` and signs:

```text
SHA256(original client request body):SHA256(final response body)
```

Keep the exact request and response application bytes, including whitespace;
re-serializing parsed JSON can change their hashes. For redact, the request hash
covers the original client request (before normalization to a classifier call),
and the response hash covers the final redacted JSON, including its ID, rather
than the classifier's spans.

After inference succeeds, usage settlement and receipt storage continue if the
client disconnects during finalization. The route waits five seconds for each.
The usage record is published on a task of its own with its whole retry budget
(its topic, then the spill queue), so a wait that ends first preserves the
successful response and the charge lands when the publish ends. Every copy of a
record carries the same bytes, and the platform deduplicates on the request id
and attempt, so a resend never charges twice. A signature failure or timeout also preserves the response;
neither path replays inference. A successful signature write is visible when
the HTTP response completes; clients must fail verification if the receipt
cannot be retrieved or validated. A timed-out database write may finish later,
and an unsuccessful billing retry is logged for investigation.

Legacy responses with a missing, malformed, empty, control-character-containing,
or longer-than-255-byte ID keep their classification/redaction behavior. They
receive no receipt or invented response ID; billing retains a random UUID
and no `provider_request_id`.

These signatures authenticate bytes observed and emitted by the gateway. The
Privacy transport currently has no per-response signing contract with the model
provider, even when the classifier is hosted in a TEE. Catalog attestation flags
and chat-signature support do not establish such a contract. A future classify
provider-TEE path must verify a receipt from the actual serving provider over
the appropriate request and response; redact still needs a gateway receipt for
its locally rewritten output. This change does not affect automatic redaction
on Chat Completions. Receipt storage contains hashes, IDs and signatures rather
than raw inputs, detected spans or redacted text. Hashing is not anonymization;
request/response hashes can still reveal whether a candidate payload matches.

## Cloud-platform signature reads

When `CLOUD_PLATFORM_URL` and `CLOUD_PLATFORM_API_KEY_FILE` are both set,
chat-signature reads are served from cloud-platform's
`GET /v1/internal/chat-signatures/{chat_id}` instead of the local repository.
Unset, nothing changes. There is no other switch. When cloud-platform cannot
answer (an error, timeout or open breaker), the read falls back to the local
repository.

This relies on the shared database: cloud-api writes `chat_signatures` locally,
and cloud-platform reads the same table. Do not configure the client if the two
services are ever given separate databases, unless the signature writes also go
to cloud-platform.

## Cloud-platform signature writes

Signatures are written to cloud-platform with `PUT /v1/internal/chat-signatures`
before the response ends (before `[DONE]` on a stream), under the caller's own
key, so a client that fetches `GET /v1/signature/{id}` as soon as the response is
complete finds it. The write has its own deadline,
`CLOUD_PLATFORM_SIGNATURE_WRITE_TIMEOUT_MS` (default 250 ms), and its own
breaker: while the breaker is open the write fails at once and adds no latency.

A usage record carries no signature, so a write that fails or runs out of time
has no fallback: the signature is lost, counted
(`cloud_api.usage_sink.signature_write_outcome`, `outcome:failed`, and
`cloud_api.usage_sink.signature_dropped`, `kind:no_carry`) and logged with the
organization id and an error kind only (never the chat id, key or signature);
the request itself is not failed. A write that lands after its deadline is still
stored by the platform.

When the provider's signature fetch at the end of a response times out or fails
in transport, the response ends as before and one background task fetches the
missing algorithms again, once, on a new verified connection to the backend
that served the response (30 s in total). It writes under the caller's key and
releases the routing pin on every exit. A definitive HTTP error is not retried,
and at most 32 recoveries run at once. A read before it finishes misses; a later
read finds the signature. A restart loses a pending recovery. The outcome is
counted in `cloud_api.signature.recovery` (`outcome:recovered`, `failed` or
`skipped`), and the existing fetch failure log carries `error_kind` `timeout`,
`transport`, `http_status` or `other`.

Metrics, all under `cloud_api.usage_sink.`: `signature_write_seconds`
(histogram, label `outcome`), and `signature_write_outcome` (counter) with
`outcome:ok` and `outcome:failed`; the latter carries `kind:` `timeout`,
`breaker_open`, `no_credential`, `refused` (the platform answered 4xx) or
`server_error`. A response signature under an id of its own is written under
`CLOUD_PLATFORM_WRITE_TIMEOUT_MS` (default 1 s) instead of the short deadline,
and counted in `signature_stored_directly`. Alert on `outcome:failed`.
