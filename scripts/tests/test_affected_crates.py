"""Cases for CI crate selection; reads the real crate manifests, no network."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import affected_crates as ac

GRAPH = ac.dependency_graph(Path(__file__).resolve().parents[2])


def packages(*paths):
    return ac.select(list(paths), GRAPH)


def workspace(root_deps="", **manifests):
    """A throwaway workspace: `manifests` maps crate name to the text after its [package]."""
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    (root / "Cargo.toml").write_text(f"[workspace]\nmembers = [\"crates/*\"]\n[workspace.dependencies]\n{root_deps}\n")
    for name, body in manifests.items():
        (root / "crates" / name).mkdir(parents=True)
        (root / "crates" / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n{body}\n')
    return tmp, root


class Graph(unittest.TestCase):
    def graph(self, root_deps="", **manifests):
        tmp, root = workspace(root_deps, **manifests)
        self.addCleanup(tmp.cleanup)
        return ac.dependency_graph(root)

    def test_plain_target_and_inherited_path_dependencies(self):
        graph = self.graph(
            'c = { path = "crates/c" }\nserde = "1"\n',
            a='[dependencies]\nb = { path = "../b" }\n[target.\'cfg(unix)\'.dev-dependencies]\nd = { path = "../d" }',
            b='[dependencies]\nc = { workspace = true }\nserde = { workspace = true }',
            c="",
            d="",
        )
        self.assertEqual(graph, {"a": {"b", "d"}, "b": {"c"}, "c": set(), "d": set()})

    def test_target_dependency_is_selected(self):
        graph = self.graph(
            a='[target.\'cfg(windows)\'.dependencies]\nb = { path = "../b" }',
            b="",
        )
        self.assertEqual(ac.select(["crates/b/src/lib.rs"], graph)["packages"], {"a", "b"})

    def test_package_rename_runs_everything(self):
        for body in [
            '[dependencies]\nbb = { path = "../b", package = "b" }',
            '[dependencies]\nbb = { workspace = true }',
        ]:
            graph = self.graph('bb = { path = "crates/b", package = "b" }\n', a=body, b="")
            self.assertIsNone(graph)
            self.assertTrue(ac.select(["crates/b/src/lib.rs"], graph)["full"])

    def test_unknown_workspace_dependency_runs_everything(self):
        self.assertIsNone(self.graph(a="[dependencies]\nmissing = { workspace = true }"))


class Select(unittest.TestCase):
    def test_leaf_crate_change_reaches_its_dependents(self):
        result = packages("crates/anthropic_compat/src/lib.rs")
        self.assertFalse(result["full"])
        self.assertTrue({"anthropic_compat", "inference_providers", "services", "api"} <= result["packages"])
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
        self.assertTrue(packages(".github/scripts/helper.py")["full"])
        self.assertTrue(ac.select([], GRAPH)["full"])

    def test_guard_inputs_that_are_not_python_run_everything(self):
        for path in ["scripts/zdr_logging_allowlist.txt", "scripts/check_dep_guards.sh"]:
            self.assertTrue(packages("docs/x.md", path)["full"], path)

    def test_crate_data_files_run_rust_jobs(self):
        # Only `.rs`/manifests used to count as Rust-relevant; data a crate embeds or reads
        # at test time must also run its tests.
        for path in [
            "crates/services/src/prompts/001_x.sql",
            "crates/api/testdata/case.json",
            "crates/api/tests/fixtures/body.txt",
            "crates/services/src/prompts/system.md",
        ]:
            result = packages(path)
            self.assertFalse(result["full"], path)
            self.assertTrue(result["packages"], path)
            self.assertIn("rust=true", ac.render(result), path)

    def test_rust_gate_is_false_only_for_no_code_changes(self):
        for paths in [["docs/x.md"], ["README.md", ".claude/rules/testing.md"], [".github/workflows/deploy.yml"],
                      [".github/pr-review/goal.md"]]:
            self.assertIn("rust=false", ac.render(packages(*paths)), paths)
        for paths in [["Dockerfile"], [], ["Cargo.lock"], ["crates/api/src/lib.rs"]]:
            self.assertIn("rust=true", ac.render(packages(*paths)), paths)

    def test_cli_with_empty_diff_fails_closed(self):
        import subprocess

        out = subprocess.run(
            [sys.executable, "-I", str(Path(ac.__file__)), "--paths-file", "/dev/null"],
            capture_output=True, text=True, check=True,
        ).stdout
        self.assertIn("rust=true", out)
        self.assertIn("full=true", out)

    def test_render_for_github_output(self):
        out = ac.render(packages("crates/config/src/lib.rs"))
        self.assertIn("full=false", out)
        self.assertIn("api=true", out)
        self.assertIn("-p api", out)


if __name__ == "__main__":
    unittest.main()
