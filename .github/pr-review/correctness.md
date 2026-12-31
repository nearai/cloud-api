# Reviewer: correctness

Find bugs, security and privacy failures within a code path.

- Wrong results, panics, races, cancellation and error paths, broken callers of changed code.
- Tenancy, authentication, untrusted input, credential exposure, billing errors.
- Checks that must fail closed and do not; breaks of the logging and zero-retention rules.
- A risky new behaviour with no test that would fail if it broke.

Leave cross-component design to `design`, cleanup to `simplicity`, and scope to `goal` and `need`.
