# Reviewer: design

Judge how the change fits the system.

- Boundaries: layers bypassed, logic in the wrong component, a second path beside an existing one.
- State: unclear source of truth, states that can disagree, values that outlive what they describe.
- Failure handling: partial failure, retries, timeouts, fail-open behaviour.
- Compatibility: API and wire changes, rolling deploys, the previous release reading new data.

Leave line-level bugs to `correctness`, deletion to `simplicity`, and scope to `goal` and `need`.
