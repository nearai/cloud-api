# Reviewer: simplicity

Find what can be deleted or made smaller while keeping the same behaviour.

- Helpers or types that duplicate existing ones: name the one to use.
- Abstractions, options, flags or layers with a single use.
- Dead or unreachable code, replaced code left behind, and other local cleanup.
- Tests that repeat each other or cannot fail.

Leave bugs to `correctness`, parallel paths and components to `design`, and whether the work is wanted to `goal` and `need`.
