# Stream usage estimates

## Streams without a usage summary

Cloud API uses a provider usage summary when one arrives, including after a
terminal choice chunk. If a stream ends without one, a client disconnect with
no provider error records an estimate with stop reason `client_disconnect`;
a completed stream records an estimate with stop reason `incomplete`. A
provider or transport error on a stream that had started (a response ID or
output text arrived) records the same estimate, with a stop reason taken from
the error. An error before that records no usage.

If more output arrives after the last provider usage snapshot and there is no
provider or transport error, the record
keeps the reported prompt and cache tokens and uses the greater of the
reported output count and the output estimate below. A usage snapshot that
covers the last observed output remains authoritative, including when the
client disconnects before the terminal marker.

A missing provider response ID does not discard observed usage. Such records
receive an independent inference ID and leave the provider request ID absent.
A stream with no response ID, output text or provider usage creates no record
of its own. If the client dropped it after dispatch, the request's final bills
the input estimate.

The input estimate includes message text, tool definitions, `tool_choice`,
prior `tool_calls`, and a fixed 1,024 tokens per non-text content part by
default (`CONTEXT_ROUTE_MEDIA_PART_TOKENS` can override that fixed amount).
It does not count prior-turn reasoning text, which some adapters drop before
the request is sent. NEAR AI's own fleet reports cumulative usage on every
streamed chunk, so a cut encrypted stream is billed from the last usage it
received. No byte estimate is added for such a request, or for an encrypted
request whose serving provider is unknown, because byte counts over
ciphertext do not reflect the prompt or the output.
The output estimate includes streamed text, reasoning text, and tool-call
name and argument deltas. Text uses a UTF-8 bytes/4 heuristic, so CJK and
emoji counts are approximate. When no usage was reported, cached tokens are
zero and the estimated input is charged at the full input rate. Without a
usage report there is no evidence of a cache hit to discount.

Estimated records debit credits and count toward spend limits in the same way
as exact records. A client retry after a cut stream is a separate request
and is billed separately. A
stream the provider had started that is cut short with no usage report (the
client left, or the provider failed) is always billed at least the stream's own input estimate (the same
number whether it is cut before or after its first chunk), because the provider
charges for the input. A stream that withholds its
estimate (a client-encrypted request, see above) is billed none.

The native Anthropic streaming endpoint uses the same output
heuristic for text, thinking, and tool JSON deltas after its last output
usage snapshot. Reported input and cache counts are preserved. A final
output usage snapshot remains authoritative, even if the connection closes
before `message_stop`. Provider errors do not trigger output estimation.

## Native Responses streams

An `openai/` model on `/v1/responses` reports usage only in the terminal
event. The provider's usage is billed when it arrives. When the client leaves
before that event, the stream moves, with its concurrency slot and upstream
connection, to a tracked background task that keeps reading and discards the
output. It ends at the terminal event, at the end of the upstream stream or
an upstream error, or after 5 seconds. The slot and the upstream connection
are released when it ends. Usage seen is billed exactly, with stop reason
`client_disconnect` and no stored signature.

When no usage was seen, a stream that had started (an event carrying a
response id arrived) records an estimate: the request's input estimate plus
the visible output. The visible output is the string `delta` values of
`*.delta` events at UTF-8 bytes/4, at least 1 token if there was any. The same
estimate covers an upstream error, a premature end and an unreadable event.
Usage reported before the cut is billed as reported. A provider failure with
no usage (`response.failed`, `error`) and a stream with no event before an
upstream end or error record nothing. A client that leaves before the first
event is billed the input estimate when the 5 seconds pass with the upstream
still open, and nothing when the upstream ends or fails first. A provider
failure after the 5 seconds is not seen and does not change the record.

The input estimate is computed once from the request as sent upstream. It
uses the counts of the routing estimate (text at bytes/4, a flat cost per
inline media part, including media in `function_call_output` and
`custom_tool_call_output`), as raw tokens without the routing safety factor.
Replayed `reasoning` input items do not count.
