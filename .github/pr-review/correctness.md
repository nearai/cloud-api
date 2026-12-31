# Reviewer: correctness

Find bugs, security and privacy failures.

- Wrong results, panics, races, cancellation and error paths, broken callers of changed code.
- Tenancy, authentication, untrusted input, credential exposure, billing errors.
- Anything that breaks the logging and zero-retention rules.
- A risky new behaviour with no test that would fail if it broke.

Leave architecture to `design`, size to `simplicity`, and scope to `goal` and `need`.
