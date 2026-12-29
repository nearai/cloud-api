#!/usr/bin/env bash
# Dependency guards, run in CI (lint job) and locally.
#
# 1. `sigstore-verify` may be a direct dependency of `tinfoil_provenance` only.
#    Guard 1 reads every dependency kind (normal, dev and build), so a test-only
#    dependency on it elsewhere also fails.
set -euo pipefail

cd "$(dirname "$0")/.."

command -v jq >/dev/null 2>&1 || { echo "ERROR: jq is required for the dependency guards" >&2; exit 1; }

ALLOWED_SIGSTORE_DEPENDENTS=("tinfoil_provenance")

fail=0

# --- Guard 1: direct dependents of sigstore-verify -------------------------
metadata=$(cargo metadata --format-version 1 --no-deps)
dependents=$(printf '%s' "$metadata" | jq -r '
  .packages[]
  | select(any(.dependencies[]; .name == "sigstore-verify"))
  | .name' | sort -u)

for pkg in $dependents; do
  allowed=0
  for ok in "${ALLOWED_SIGSTORE_DEPENDENTS[@]}"; do
    [[ "$pkg" == "$ok" ]] && allowed=1
  done
  if [[ $allowed -eq 0 ]]; then
    echo "ERROR: crate '$pkg' depends directly on 'sigstore-verify'; only ${ALLOWED_SIGSTORE_DEPENDENTS[*]} may." >&2
    fail=1
  fi
done

if [[ $fail -ne 0 ]]; then
  echo "Dependency guards FAILED." >&2
  exit 1
fi
echo "Dependency guards passed."
