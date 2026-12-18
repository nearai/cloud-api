#!/usr/bin/env bash
set -euo pipefail

provider=$1
report=$2
branch="bot/$provider-measurements"
title="chore($provider): pin live-observed measurement rows"
repo="repos/$GITHUB_REPOSITORY"

# A fork can use the same branch name.
existing=$(gh pr list --head "$branch" --base main --state open --json number,isCrossRepository \
  --jq '[.[] | select(.isCrossRepository == false)][0].number // empty')
if git diff --quiet HEAD -- "$PINS_FILE"; then
  if [[ -n "$existing" && "$provider" == chutes ]]; then
    gh pr close "$existing" --delete-branch \
      --comment "Closing: main already pins every row this PR proposed, or Chutes withdrew them from its published list."
  fi
  # An older Tinfoil observation may have aged out of the evidence window.
  # Leave its PR open for review even if this run found no new rows.
  exit 0
fi

# Build from the exact main snapshot used by the probe. Never inherit changes
# from the bot branch or include other files modified during the build.
tree=$(jq -n --arg base "$(git rev-parse 'HEAD^{tree}')" --arg path "$PINS_FILE" \
  --rawfile pins "$PINS_FILE" \
  '{base_tree: $base, tree: [{path: $path, mode: "100644", type: "blob", content: $pins}]}' |
  gh api "$repo/git/trees" --input - --jq .sha)

# GitHub signs the App's commit when it supplies both author and committer.
commit=$(gh api "$repo/git/commits" -f message="$title" -f tree="$tree" \
  -f "parents[]=$(git rev-parse HEAD)")
sha=$(jq -er 'select(.verification.verified == true) | .sha' <<< "$commit") || {
  echo "::error::GitHub did not verify the measurement commit"
  exit 1
}

if git show-ref --verify --quiet "refs/remotes/origin/$branch"; then
  gh api --method PATCH "$repo/git/refs/heads/$branch" -f sha="$sha" -F force=true --silent
else
  gh api "$repo/git/refs" -f ref="refs/heads/$branch" -f sha="$sha" --silent
fi

if [[ -n "$existing" ]]; then
  gh api --method PATCH "$repo/pulls/$existing" -F body=@"$report" --silent
else
  gh pr create --base main --head "$branch" --title "$title" --body-file "$report"
fi
