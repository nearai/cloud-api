# Usage credit allocation

Every newly posted inference or platform-service charge is split, in exact
integer nano-USD, across the organization's active credit limits. The default
order is:

`grant -> staking_farm -> transfer -> payment -> postpay`

Set `CREDIT_USAGE_ORDER` to a comma-separated permutation of those five
API/database names to change the order. Set
`CREDIT_ALLOCATION_POLICY_VERSION` to a new non-empty identifier whenever the
policy meaning changes. The configured version and the active limit/source are
saved on each allocation; configuration changes never rewrite prior usage or
idempotent retries.

One usage row can therefore contain several `credit_allocations`. At posting,
their positive `amount` values plus `unfunded_amount` equal `total_cost`.
Later settlement allocations reduce the effective unfunded remainder by the
same amount, so usage responses remain reconciled without rewriting the
original usage row. Zero-cost usage has an empty allocation list and zero
unfunded cost. Historical rows created before attribution omit these fields
rather than inventing a funding history.

The organization balance endpoint reports `amount`, lifetime `consumed`, and
current `available` nano-USD for every active credit type. It also returns
`legacy_unattributed_amount` from the stored balance, including when no credit
type is active. This is historical consumption still awaiting attribution,
separate from `unfunded_amount` (usage exceeding capacity). Postpay remains a
cumulative contract limit and is kept separate from purchased payment
credits. Replacing a limit does not reset consumption: changing 100 to 150
adds 50 of capacity, while writing 150 again adds none.

The usage-history endpoints accept a
`credit_type` filter. Mixed charges are returned once; filtered cost is only the
matching allocation amount, including later settlement allocations, while request
and token counts are not multiplied. Each matching request contributes its full
token counts once; request/token counts are not additive across credit types.
Unattributed historical usage is excluded when filtering and retained when the
filter is omitted.

Metrics keep an inference-usage scope (not platform-service usage) and a half-open `[start, end)` usage timestamp range.
Settlement amounts belong to the original usage date, not the settlement date.
A period's per-credit totals may therefore increase on later queries until its
outstanding unfunded usage is settled; these are not frozen invoice totals.
Filtered metrics share a 10-second database-query budget across their
statements, using transaction-local timeouts. Unfiltered requests keep their
existing timeout behavior.
The optional filter accepts `grant`, `staking_farm`, `transfer`, `payment`, and `postpay`
(case-insensitively); unsupported values return HTTP 400.
This reports consumed usage, not invoices, payment status, or cash received.

If a completed request costs more than all available capacity, the full charge
is retained with an `unfunded_amount`. Admission checks block subsequent usage
until that debt is resolved. When capacity is later added or re-enabled from
any source, it automatically funds the oldest overage first in the configured
priority order. Settlement appends immutable allocation rows with the current
limit, source, and policy version; it never edits the original posting-time
allocations. If the added capacity exceeds the debt, the remainder is
immediately available for new usage. No admin API call is required.

## Admission

Inference requests place no monetary hold and measure no cost estimate. Whether an
organization may spend is decided before dispatch (by cloud-platform when it is
configured, by the local credit check otherwise), and the actual charge is posted
after the response. Usage above the available capacity is fully posted, with unfunded
debt when needed.

The internal admission endpoints (`/v1/internal/budget`, `/v1/internal/budget/unknown`,
`/v1/internal/budget/release`) and the background hold-expiry pass no longer exist.

## Accounting compatibility

Admission and settlement require compatible reservation tables and accounting operations.
All debit paths must respect active holds. Inference usage posts atomically through
`record_organization_usage`; service usage retains its transaction path. Allocation rows
and the parent usage/balance update commit together. Existing unattributed usage continues
to reduce aggregate admission capacity.

## Credit transfers

Credit transfers, their policies and organization credentials are served by
cloud-platform. This service answers `POST /v1/organizations/{org_id}/credit/transfer`,
`GET /v1/organizations/{org_id}/credit/transfers` and
`GET /v1/organizations/{org_id}/credit/transfer/capacity` with `410 Gone`. Received
transfer capacity keeps consumption and reporting type `transfer` and takes its place in
the allocation order above.
