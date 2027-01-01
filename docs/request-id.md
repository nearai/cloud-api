# Request id

Every response carries one server-minted request id, in two headers with the same value:
`x-request-id` and `Inference-Id`. It is a UUIDv7 minted once per request at ingress.
Both headers are exposed to browsers through CORS.

## Compatibility notes

- A client `x-request-id` is no longer echoed. It is removed from the request before any
  handler runs, so it is not read, logged, or forwarded to a provider or to the platform.
  A client that needs its own correlation id keeps it on its side.
- `Inference-Id` used to be the usage record's id on routes that record usage, and absent
  elsewhere. It is now the request id on every response, including errors, streams and
  retired-route stubs, and overwrites any value a route or upstream set.
- The request's usage record is keyed by it: the organization, this request id and the
  attempt. Two kinds of record have an id derived with UUIDv5 instead, so a resend keeps the
  same id: the privacy pass that an auto-redacted chat bills on its own (from the request id),
  and a usage report from trusted infrastructure (from the report's id).
- The id is the one sent to providers (as `X-Request-Id`) and to the platform on every call
  made for the request, including work that outlives the handler, such as the signature
  write at the end of a stream. Calls made outside any request (for example the background
  catalog refresh) get a fresh id of their own.
- The id is entered as a task-local scope for platform calls only when the platform client is
  configured. Without it there are no platform calls, so the missing scope is harmless; the
  headers, the log fields and the id sent to providers do not depend on it.
