# Privacy response signatures

Successful `POST /v1/privacy/classify` and `POST /v1/privacy/redact` responses
with a valid upstream `id` support `GET /v1/signature/{id}`. URL-encode the ID
when constructing the lookup path. Both `signing_algo=ecdsa` and
`signing_algo=ed25519` are supported.

- `id` is the classifier's response ID. Classify preserves the entire upstream
  response body byte for byte. Redact carries that ID into its final JSON.
- `Inference-Id` is the request id (`docs/request-id.md`), not the billing key. The usage
  record is keyed by `hash_inference_id_to_uuid(id)` and stores the original ID as
  `provider_request_id`.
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
client disconnects during finalization. The initial usage write and signature
storage each have a five-second deadline. A usage write failure or timeout
preserves the successful response and retries billing asynchronously with the
same usage record ID, including the random fallback ID. The database's per-org
idempotency key prevents that retry from charging twice if the original write
later commits. A signature failure or timeout also preserves the response;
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

When the write fails or runs out of time, the signature is held for the usage
message of the same request, which carries it to cloud-platform instead. The
platform stores one signature per chat id and algorithm and accepts a repeat, so
a write that lands after its deadline and the copy in the message do not
conflict. A signature that can be neither written nor held is counted
(`cloud_api.usage_sink.signature_write_outcome`, `outcome:failed`) and logged
with the organization id and an error kind only (never the chat id, key or
signature); the request itself is not failed.

Metrics, all under `cloud_api.usage_sink.`: `signature_write_seconds`
(histogram, label `outcome`), and `signature_write_outcome` (counter) with
`outcome:ok`, `outcome:fallback_queue` and `outcome:failed`; the last two carry
`kind:` `timeout`, `breaker_open`, `no_credential`, `refused` (the platform
answered 4xx) or `server_error`. A signature with no usage message to fall back to
(a response signature) is written under `CLOUD_PLATFORM_WRITE_TIMEOUT_MS` (default
1 s) instead of the short deadline.
`signature_queued` now counts only signatures held after a failed write, and
`signature_stored_directly` still counts signatures that have no usage message
(a response signature under an id of its own). Alert on `outcome:failed`.
