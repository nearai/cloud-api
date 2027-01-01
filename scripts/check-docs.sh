#!/usr/bin/env bash
# Keeps the docs short: every Markdown file is listed here with the most words it may have. Cut before raising a
# limit; a new file needs a line here, and most belong in a code comment or an existing file instead.
set -euo pipefail

limits='
980 .claude/rules/architecture.md
370 .claude/rules/ci-workflows.md
710 .claude/rules/privacy-logging.md
360 .claude/rules/rust-correctness.md
470 .claude/rules/testing.md
220 .github/pr-review/common.md
90 .github/pr-review/correctness.md
100 .github/pr-review/design.md
80 .github/pr-review/goal.md
90 .github/pr-review/need.md
90 .github/pr-review/simplicity.md
170 .github/pull_request_template.md
1010 CLAUDE.md
590 README.md
670 REVIEW.md
120 crates/api/tests/fixtures/audio/README.md
1740 crates/api/tests/mock_cp/README.md
310 crates/inference_providers/src/attested/tinfoil/testdata/README.md
80 crates/inference_providers/tests/fixtures/emudhra/README.md
800 docs/anthropic-messages-signatures.md
890 docs/billing/stream-usage-estimates.md
230 docs/chutes-public-key-routing.md
310 docs/external-provider-routing.md
1990 docs/jev-systemone.md
2300 docs/local-development.md
490 docs/model-pricing-notices.md
310 docs/organization-request-priority.md
910 docs/privacy-signatures.md
330 docs/request-id.md
430 docs/security/attested-provider-runtime-trust.md
580 docs/security/dstack-model-attestation.md
760 docs/security/tinfoil-router-trust.md
570 scripts/verify_anthropic_beta_relay.md
'

bad=0
while IFS= read -r file; do
  limit=$(awk -v f="$file" '$2 == f {print $1}' <<<"$limits")
  words=$(wc -w <"$file")
  if [ -z "$limit" ]; then
    echo "$file: not listed in scripts/check-docs.sh"
    bad=1
  elif [ "$words" -gt "$limit" ]; then
    echo "$file: $((words)) words, the limit is $limit"
    bad=1
  fi
done < <(git ls-files | grep -iE '\.(md|mdx|markdown)$' | grep -v '^vendor/')
exit "$bad"
