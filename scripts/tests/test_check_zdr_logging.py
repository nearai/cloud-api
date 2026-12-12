"""Cases for the static zero-retention logging guard; no network needed."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_zdr_logging as guard


def flagged(code: str, path: str = "crates/x/src/lib.rs") -> bool:
    return bool(guard.scan_text(path, code))


HANDLER = "crates/api/src/routes/completions/chat.rs"


class ScanText(unittest.TestCase):
    def test_flags_whole_object_dumps(self):
        for code in [
            'tracing::debug!(request = ?request, "got it");',
            'info!("body {:?}", body);',
            'warn!("failed for {request:?}");',
            'tracing::error!(params = %params, "bad");',
            'debug!(messages = ?request.messages, "x");',
            'trace!("{}", payload);',
        ]:
            self.assertTrue(flagged(code), code)

    def test_flags_instrument_without_skip_all(self):
        self.assertTrue(flagged("#[tracing::instrument]\nasync fn f(request: Req) {}"))
        self.assertTrue(flagged("#[instrument(level = \"debug\")]\nfn f() {}"))
        self.assertFalse(flagged("#[tracing::instrument(skip_all, fields(org = %o))]\nfn f() {}"))

    def test_allows_ids_counts_and_lengths(self):
        for code in [
            'tracing::debug!(model = %request.model, stream = ?request.stream, "x");',
            'info!(message_count = request.messages.len(), "x");',
            'warn!(error_kind = "decode", status = status.as_u16(), "x");',
            'debug!("Added member {} role {:?}", request.user_id, request.role);',
            'debug!(user_id = %session.user.id.0, "x");',
        ]:
            self.assertFalse(flagged(code), code)

    def test_ignores_comments_and_test_modules(self):
        self.assertFalse(flagged("// debug!(request = ?request);\nfn f() {}"))
        self.assertFalse(flagged("#[cfg(test)]\nmod tests {\n fn f() { debug!(request = ?request); }\n}\n"))


class MessageAfterFields(unittest.TestCase):
    def test_message_is_the_first_positional_literal(self):
        for code in [
            'tracing::info!(target: "provider", "request {request:?}");',
            'tracing::error!(error_kind = "provider", "failed: {request}");',
            'tracing::warn!(target: "a", stage = "b", "body {:?}", body);',
            'tracing::event!(target: "a", tracing::Level::INFO, "got {payload:?}");',
        ]:
            self.assertTrue(flagged(code), code)
        self.assertTrue(flagged('tracing::info!("request {request:?}");'))

    def test_clean_message_after_fields_passes(self):
        for code in [
            'tracing::info!(target: "provider", "request finished");',
            'tracing::error!(error_kind = "provider", status = 502, "failed");',
            'tracing::info!(target: "provider", model = %request.model, "done");',
        ]:
            self.assertFalse(flagged(code), code)


class MoreSinks(unittest.TestCase):
    def test_flags_print_macros_spans_and_field_wrappers(self):
        for code in [
            'println!("got {:?}", request);',
            'eprintln!("body {body}");',
            'print!("{}", payload);',
            'dbg!(anything);',
            'let s = info_span!("handle", request = ?request);',
            'debug_span!("x", body = %body);',
            'tracing::info_span!("x", req = tracing::field::debug(&request));',
            'info!(messages = tracing::field::display(request.messages), "x");',
            'event!(Level::INFO, field::debug(&body));',
        ]:
            self.assertTrue(flagged(code), code)

    def test_allows_safe_spans_and_prints(self):
        for code in [
            'let s = info_span!("handle", org = %org_id, model = %request.model);',
            'println!("listening on {}", addr);',
            'info!(model = field::display(model_name), "x");',
        ]:
            self.assertFalse(flagged(code), code)

    def test_flags_raw_errors_only_in_handler_and_provider_paths(self):
        for code in [
            'tracing::warn!(error = %e, "upstream failed");',
            'warn!(error = ?err, "upstream failed");',
            'error!("provider said {e}");',
            'error!("provider said {error:?}");',
            'error!("failed: {}", e);',
            'error!("failed: {}", e.to_string());',
        ]:
            self.assertTrue(flagged(code, HANDLER), code)
            self.assertTrue(flagged(code, "crates/inference_providers/src/vllm/mod.rs"), code)
            self.assertFalse(flagged(code, "crates/services/src/inference_provider_pool/mod.rs"), code)

    def test_allows_error_kinds_and_statuses_in_handler_paths(self):
        for code in [
            'warn!(status = e.status().as_u16(), "upstream failed");',
            'warn!(error_kind = ?e.kind(), "upstream failed");',
            'warn!(error_kind = %e.kind, "upstream failed");',
            'warn!("failed with status {}", status);',
        ]:
            self.assertFalse(flagged(code, HANDLER), code)

    def test_known_limitation_aliases_are_not_caught(self):
        # A tripwire matches names. The canary test is what catches these.
        for code in [
            'let r = &request;\ninfo!("{r:?}");',
            'use tracing::info as log;\nlog!("{:?}", request);',
            'info!("{:?}", self.state);',
        ]:
            self.assertFalse(flagged(code), code)


class TestPaths(unittest.TestCase):
    def test_only_tests_dirs_and_tests_files_are_test_code(self):
        for path in ["crates/api/tests/mock_cp/cp.rs", "crates/a/src/routes_tests.rs"]:
            self.assertTrue(guard.is_test_path(Path(path)), path)
        for path in [
            "crates/a/src/mock.rs",
            "crates/a/src/test_support.rs",
            "crates/a/src/tests.rs",
            "crates/a/src/testing/helpers.rs",
            "crates/a/src/contest/x.rs",
        ]:
            self.assertFalse(guard.is_test_path(Path(path)), path)


class FailClosed(unittest.TestCase):
    def test_unbalanced_or_unparseable_macros_are_findings(self):
        for code in [
            'tracing::info!("never closed", a.b;\nfn f() {}',
            'info!("x"; }',
            'warn!("a", (b, c);',
            'info!("unterminated string, request);',
        ]:
            reasons = [f[2] for f in guard.scan_text("crates/x/src/lib.rs", code)]
            self.assertTrue(any("do not balance" in r for r in reasons), code)

    def test_unbalanced_macro_exits_non_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "crates" / "x" / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text('fn f() { info!("oops", a.b; }\n')
            self.assertEqual(guard.main(["--root", tmp]), 1)

    def test_unreadable_file_exits_non_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "crates" / "x" / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_bytes(b"\xff\xfe fn f() {}")
            self.assertEqual(guard.main(["--root", tmp]), 1)

    def test_literals_do_not_confuse_the_scan(self):
        for code in [
            'info!("quote {}", \'"\');',
            'info!(r#"raw "quoted" )"#);',
            'info!("url http://x/y", n);  // trailing )',
            'info!("a /* not a comment */ b", n);',
            'let s = "info!(request = ?request"; let t = 1;',
        ]:
            self.assertEqual(guard.scan_text("crates/x/src/lib.rs", code), [], code)
        self.assertTrue(flagged('info!("{}", \'"\'); warn!(request = ?request);'))

    def test_other_bracket_styles_and_multiline_macros(self):
        for code in [
            'info! { request = ?request, "x" }',
            'tracing::debug![request = ?request];',
            'tracing::info!(\n    org = %org,\n    request = ?request,\n    "handled"\n);',
            'debug!(\n    "got {:?}",\n    body\n);',
        ]:
            self.assertTrue(flagged(code), code)
        self.assertFalse(flagged('info!(\n    org = %org,\n    count = items.len(),\n    "handled"\n);'))


class Instrument(unittest.TestCase):
    def test_skip_without_skip_all_is_flagged(self):
        self.assertTrue(flagged("#[instrument(skip(self))]\nasync fn f(&self, request: Req) {}"))
        self.assertTrue(flagged("#[tracing::instrument(\n    level = \"debug\",\n    skip(a, b)\n)]\nfn f() {}"))

    def test_fields_that_record_content_are_flagged(self):
        for code in [
            "#[instrument(skip_all, fields(req = ?request))]\nfn f() {}",
            "#[instrument(skip_all, fields(m = %request.messages))]\nfn f() {}",
            "#[instrument(\n    skip_all,\n    fields(\n        org = %org,\n        body = ?body,\n    )\n)]\nfn f() {}",
            "#[instrument(skip_all, fields(p = prompt))]\nfn f() {}",
        ]:
            self.assertTrue(flagged(code), code)

    def test_ret_is_flagged_and_err_in_handler_paths(self):
        self.assertTrue(flagged("#[instrument(skip_all, ret)]\nfn f() {}"))
        self.assertFalse(flagged("#[instrument(skip_all, err)]\nfn f() {}"))
        self.assertTrue(flagged("#[instrument(skip_all, err)]\nfn f() {}", HANDLER))

    def test_cfg_attr_instrument_is_checked(self):
        self.assertTrue(flagged('#[cfg_attr(feature = "trace", tracing::instrument)]\nfn f() {}'))
        self.assertFalse(flagged('#[cfg_attr(feature = "trace", tracing::instrument(skip_all))]\nfn f() {}'))

    def test_safe_instrument_forms_pass(self):
        for code in [
            "#[instrument(skip_all, fields(org = %org_id, count = items.len()))]\nfn f() {}",
            "#[tracing::instrument(\n    skip_all,\n    fields(model = %request.model, n = ?arr[0])\n)]\nfn f() {}",
        ]:
            self.assertFalse(flagged(code), code)

    def test_unbalanced_attribute_is_a_finding(self):
        self.assertTrue(flagged("#[instrument(skip_all\nfn f() {}"))


class Repository(unittest.TestCase):
    def test_production_code_is_clean(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(guard.main(["--root", str(root)]), 0)


if __name__ == "__main__":
    unittest.main()
