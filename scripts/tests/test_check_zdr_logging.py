"""Cases for the static zero-retention logging guard; no network needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_zdr_logging as guard


def flagged(code: str) -> bool:
    return bool(guard.scan_text("crates/x/src/lib.rs", code))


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


class Repository(unittest.TestCase):
    def test_production_code_is_clean(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(guard.main(["--root", str(root)]), 0)


if __name__ == "__main__":
    unittest.main()
