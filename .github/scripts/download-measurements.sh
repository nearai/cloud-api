#!/usr/bin/env bash
set -euo pipefail

provider=$1
job=$2
evidence="$RUNNER_TEMP/evidence"
mkdir -p "$evidence"

# Only reuse evidence from a successful job on main, even when the other
# provider failed. Bound the search during a prolonged outage.
runs=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow chutes-measurements-sync.yml \
  --branch main --status completed --limit 90 --json databaseId,headBranch \
  --jq '.[] | select(.headBranch == "main") | .databaseId')
count=0
for id in $runs; do
  jobs=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$id/jobs")
  jq -e --arg job "$job" 'any(.jobs[]; .name == $job and .conclusion == "success")' \
    <<< "$jobs" >/dev/null || continue
  if gh run download "$id" --repo "$GITHUB_REPOSITORY" --name "$provider-measurements-$id" \
    --dir "$evidence/$id"; then
    count=$((count + 1))
    if [[ "$count" == 7 ]]; then break; fi
  else
    echo "::notice::no audit artifact for run $id"
  fi
done
