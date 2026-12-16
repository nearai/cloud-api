"""Exercise the sync workflow's GitHub writes without a token or network."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent

MOCK = r"""
git() {
  case "$1" in
    diff) [[ "$changed" == no ]] ;;
    rev-parse) [[ "$2" == HEAD ]] && echo parent || echo base ;;
    show-ref) [[ "$branch_exists" == yes ]] ;;
    *) exit 2 ;;
  esac
}
gh() {
  echo "$*" >> calls
  case "$*" in
    "pr list "*) echo "$existing" ;;
    "api repos/org/repo/git/trees "*) cat > tree.json; echo tree ;;
    "api repos/org/repo/git/commits "*) echo "$result" ;;
    "api --method PATCH "*|"api repos/org/repo/git/refs "*|"pr create "*|"pr close "*) ;;
    "run list "*) printf '3\n2\n1\n' ;;
    "api repos/org/repo/actions/runs/3/jobs") echo '{"jobs":[{"name":"Sync Chutes measurements","conclusion":"failure"}]}' ;;
    "api repos/org/repo/actions/runs/2/jobs") echo '{"jobs":[{"name":"Sync Tinfoil measurements","conclusion":"success"}]}' ;;
    "api repos/org/repo/actions/runs/1/jobs") echo '{"jobs":[{"name":"Sync Chutes measurements","conclusion":"success"}]}' ;;
    "run download "*) ;;
    *) exit 2 ;;
  esac
}
source "$@"
"""


class Measurements(unittest.TestCase):
    def invoke(self, provider, *, existing="", branch=False, changed=True, signed=True, download=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pins = '{"measurements": []}\n'
            (root / "pins.json").write_text(pins)
            script = "download-measurements.sh" if download else "publish-measurements.sh"
            args = [str(SCRIPTS / script), provider, "Sync Chutes measurements" if download else "report.md"]
            proc = subprocess.run(
                ["bash", "-c", MOCK, "test", *args], cwd=temp, capture_output=True, text=True,
                env=dict(PATH=os.environ["PATH"], GITHUB_REPOSITORY="org/repo", RUNNER_TEMP=temp,
                         PINS_FILE="pins.json", existing=existing, changed="yes" if changed else "no",
                         branch_exists="yes" if branch else "no",
                         result=json.dumps({"sha": "signed", "verification": {"verified": signed}})),
            )
            self.assertEqual(proc.returncode, 0 if signed else 1, proc.stderr)
            calls = (root / "calls").read_text()
            if changed and not download:
                tree = json.loads((root / "tree.json").read_text())
                self.assertEqual(tree, {"base_tree": "base", "tree": [
                    {"path": "pins.json", "type": "blob", "mode": "100644", "content": pins}
                ]})
                commit = next(line for line in calls.splitlines() if "/git/commits " in line)
                self.assertIn("parents[]=parent", commit)
                self.assertIn("tree=tree", commit)
                self.assertNotRegex(commit, "author|committer|signature")
            return calls

    def test_create_and_refresh(self):
        calls = self.invoke("chutes")
        self.assertIn("ref=refs/heads/bot/chutes-measurements -f sha=signed", calls)
        self.assertIn("pr create --base main --head bot/chutes-measurements", calls)
        calls = self.invoke("tinfoil", existing="42", branch=True)
        self.assertIn("PATCH repos/org/repo/git/refs/heads/bot/tinfoil-measurements -f sha=signed", calls)
        self.assertIn("PATCH repos/org/repo/pulls/42", calls)

    def test_unverified_commit_never_published(self):
        calls = self.invoke("chutes", branch=True, signed=False)
        self.assertNotRegex(calls, "git/refs|pr create|/pulls/")

    def test_empty_diff(self):
        self.assertIn("pr close 42", self.invoke("chutes", existing="42", changed=False))
        calls = self.invoke("tinfoil", existing="42", changed=False)
        self.assertNotRegex(calls, "pr close|pr create|api ")

    def test_only_successful_provider_jobs_supply_evidence(self):
        calls = self.invoke("chutes", download=True)
        self.assertIn("run download 1 --repo org/repo --name chutes-measurements-1", calls)
        self.assertEqual(calls.count("run download"), 1)
