# Organization request priority

Platform admins control the scheduling priority of Cloud API requests to NEAR AI
inference backends. Higher values run ahead of lower values in a priority-enabled
SGLang waiting queue. The default is `0`; the supported range is `-1000` through
`1000`. A value of `-2` runs below a gateway lane configured at `-1`.

## Setting the priority

The priority is set through cloud-platform's admin API (`GET`/`PATCH /v1/admin/organizations/{org_id}/priority`,
range `-1000` to `1000`, `0` restores the default). Cloud API only reads it. The value is stored
separately from organization JSON settings and omitted from customer-facing responses.

## Request behavior

Cloud API reads the priority from cloud-platform's admission answer for the
request, without a priority cache. The next authenticated request sees a
committed update; already-running requests and their tool iterations retain the
priority captured when the request began.

Chat completions, legacy text completions, and the typed Responses adapter
for non-OpenAI models use the same internal metadata, including streaming and
non-streaming calls, provider retries, and every inference round.
Native Responses for canonical `openai/` models uses a separate provider-native
path and does not accept client priority fields. Its `web_search` executes
upstream within that native request and creates no Cloud tool-loop rounds.
The NEAR AI provider sends `X-NearAI-Priority` using that metadata. Customer headers
and body fields cannot override it. Internal priority metadata is never serialized
into provider JSON and is not sent in external-provider headers. OpenAI
`service_tier` remains independent.

Enforcement requires a trusted Cloud API backend token and an inference proxy
that supports the priority header, plus enabled engine priority scheduling.
Direct customer API-key calls to inference-proxy retain their existing priority.
Setting a priority does not change gateway or engine configuration.
