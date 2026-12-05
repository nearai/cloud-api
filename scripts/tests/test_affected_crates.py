"""Cases for CI crate selection; reads the real crate manifests, no network."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import affected_crates as ac

GRAPH = ac.dependency_graph(Path(__file__).resolve().parents[2])


def packages(*paths):
    return ac.select(list(paths), GRAPH)


class Select(unittest.TestCase):
    def test_leaf_crate_change_reaches_its_dependents(self):
        result = packages("crates/placement/src/lib.rs")
        self.assertFalse(result["full"])
        self.assertTrue({"placement", "inference_providers", "services", "database", "api"} <= result["packages"])
        self.assertNotIn("config", result["packages"])

    def test_top_crate_change_stays_local(self):
        result = packages("crates/api/tests/mock_cp/stack.rs")
        self.assertEqual((result["full"], result["packages"]), (False, {"api"}))

    def test_docs_and_python_only_changes_run_no_crate(self):
        result = packages("docs/x.md", "README.md", "scripts/tests/test_x.py", ".claude/rules/testing.md")
        self.assertEqual((result["full"], result["packages"]), (False, set()))

    def test_build_wide_changes_run_everything(self):
        for path in [
            "Cargo.lock",
            "Cargo.toml",
            "rust-toolchain.toml",
            ".cargo/config.toml",
            ".github/workflows/test.yml",
            ".github/actions/setup-rust-ci/action.yml",
            ".config/nextest.toml",
            "vendor/dstack-sdk/src/lib.rs",
        ]:
            self.assertTrue(packages("crates/api/src/lib.rs", path)["full"], path)

    def test_unmapped_paths_and_empty_diffs_run_everything(self):
        self.assertTrue(packages("Dockerfile")["full"])
        self.assertTrue(packages("crates/not_a_crate/src/lib.rs")["full"])
        self.assertTrue(ac.select([], GRAPH)["full"])

    def test_render_for_github_output(self):
        out = ac.render(packages("crates/config/src/lib.rs"))
        self.assertIn("full=false", out)
        self.assertIn("api=true", out)
        self.assertIn("-p api", out)


if __name__ == "__main__":
    unittest.main()
