"""Cases for the static test-rules guard; no network needed."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_test_rules as guard


def flagged(code: str, test_file: bool = True) -> bool:
    return bool(guard.scan_text(code, test_file))


def in_test_module(body: str) -> str:
    return "#[cfg(test)]\nmod tests {\n" + body + "\n}\n"


class ScanText(unittest.TestCase):
    def test_flags_serial_bare_ignore_and_should_panic_anywhere(self):
        for code in [
            "use serial_test::serial;",
            "#[serial]\nfn t() {}",
            "#[serial(env)]\nfn t() {}",
            "#[test]\n#[ignore]\nfn t() {}",
            "#[ignore] // needs a server\nfn t() {}",
            '#[cfg_attr(miri, ignore)]\nfn t() {}',
            '#[ignore = ""]\nfn t() {}',
            '#[ignore = "  "]\nfn t() {}',
            "#[should_panic]\nfn t() {}",
            '#[should_panic(expected = "x")]\nfn t() {}',
        ]:
            self.assertTrue(flagged(code, test_file=False), code)

    def test_allows_an_ignore_with_a_reason_and_mentions_in_text(self):
        for code in [
            '#[ignore = "needs a live server"]\nfn t() {}',
            "// #[ignore] and #[serial] were here\nfn t() {}",
            'const HINT: &str = "#[should_panic] is not allowed";',
        ]:
            self.assertFalse(flagged(code), code)

    def test_flags_a_sleep_without_a_reason(self):
        for code in [
            "tokio::time::sleep(TICK).await;",
            "std::thread::sleep(TICK);",
            "time::sleep_until(deadline).await;",
            "use tokio::time::{sleep, timeout};\nfn t() { sleep(TICK); }",
            "// sleep:\ntokio::time::sleep(TICK).await;",
            "// sleep: a reason for another line\nlet a = 1;\ntokio::time::sleep(TICK).await;",
        ]:
            self.assertTrue(flagged(code), code)

    def test_allows_a_sleep_with_a_reason(self):
        for code in [
            "tokio::time::sleep(TICK).await; // sleep: poll interval",
            "// sleep: the backend is slow on purpose.\n// More detail.\ntokio::time::sleep(TICK).await;",
            "server.sleep(TICK);",
            "async fn sleep(for_: Duration) {}",
        ]:
            self.assertFalse(flagged(code), code)

    def test_outside_test_files_sleeps_count_from_the_first_test_module(self):
        sleep = "async fn f() { tokio::time::sleep(TICK).await; }\n"
        self.assertFalse(flagged(sleep, test_file=False))
        self.assertFalse(flagged(sleep + in_test_module("fn f() {}"), test_file=False))
        self.assertTrue(flagged(in_test_module(sleep), test_file=False))
        self.assertTrue(flagged("#[cfg(all(test, unix))]\nmod t {\n" + sleep + "}", test_file=False))
        self.assertFalse(flagged("#[cfg(test)]\nmod declared;\n" + sleep, test_file=False))


class ScanRepo(unittest.TestCase):
    def scan(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return sorted({path for path, _, _ in guard.scan_repo(root)})

    def test_finds_test_files_by_name_and_skips_build_and_hidden_directories(self):
        sleep = "async fn f() { tokio::time::sleep(TICK).await; }"
        found = self.scan(
            {
                "crates/x/src/prod.rs": sleep,
                "crates/x/src/tests.rs": sleep,
                "crates/x/src/a_tests.rs": sleep,
                "crates/x/src/client_test_support.rs": sleep,
                "crates/x/tests/it.rs": sleep,
                "target/debug/build.rs": "#[serial]",
                "target-ci/build.rs": "#[serial]",
                ".cargo/x.rs": "#[serial]",
            }
        )
        self.assertEqual(
            found,
            [
                "crates/x/src/a_tests.rs",
                "crates/x/src/client_test_support.rs",
                "crates/x/src/tests.rs",
                "crates/x/tests/it.rs",
            ],
        )

    def test_flags_the_dependency(self):
        manifest = '[dev-dependencies]\nserial_test = "4.0"\n'
        self.assertEqual(self.scan({"Cargo.toml": manifest}), ["Cargo.toml"])


if __name__ == "__main__":
    unittest.main()
