# Reviewer: design

Judge how the change fits the system.

- A second path or component beside an existing one, a bypassed layer, logic in the wrong component.
- State: unclear source of truth, states that can disagree, values that outlive what they describe.
- Failure policy across components: partial failure, retries, timeouts.
- Compatibility: API and wire changes, rolling deploys, the previous release reading new data.

Leave bugs within one path to `correctness`, duplicated helpers and cleanup to `simplicity`, and scope to `goal` and `need`.
