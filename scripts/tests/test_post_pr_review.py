"""Cases for the PR review answer handling; synthetic values, no network."""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import post_pr_review as review

# Built at run time so no token-shaped literal sits in the repository.
CANARY = "canary-" + "Zq7" * 10
TOKEN_SHAPED = "sk-" + "a1B2" * 8
HEAD = "a" * 40
OK = "**Verdict:** one finding.\n\n- `src/lib.rs:3` panics on empty input; return an error.\n\nNot checked: none."


class Answer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / "answer" / "answer.json"

    def run_extract(self, result, **fields):
        source = self.dir / "cli.json"
        source.write_text(json.dumps({"type": "result", "subtype": "success", "result": result, **fields}))
        return review.extract(str(self.out), str(source), CANARY)

    def test_keeps_an_ordinary_answer(self):
        self.assertEqual(self.run_extract(OK), 0)
        self.assertEqual(json.loads(self.out.read_text()), {"answer": OK, "withheld": False})

    def test_withholds_the_key_in_any_form(self):
        raw = CANARY.encode()
        for leak in [CANARY, " ".join(CANARY), base64.b64encode(raw).decode(), raw.hex(),
                     raw.hex().upper(), TOKEN_SHAPED]:
            self.assertEqual(self.run_extract(f"{OK}\n{leak}"), 0)
            self.assertEqual(json.loads(self.out.read_text()), {"answer": "", "withheld": True}, leak)

    def test_no_usable_answer(self):
        for result, fields in [("", {}), ("no verdict line", {}), (OK, {"is_error": True}),
                               (OK, {"subtype": "error_during_execution"})]:
            self.assertEqual(self.run_extract(result, **fields), 1)
        self.assertEqual(review.extract(str(self.out), str(self.dir / "missing"), CANARY), 1)
        self.assertFalse(self.out.exists())

    def test_reads_a_message_list(self):
        source = self.dir / "cli.json"
        source.write_text(json.dumps([{"type": "system"}, {"type": "result", "subtype": "success", "result": OK}]))
        self.assertEqual(review.read_answer(str(source)), OK)


class Sanitize(unittest.TestCase):
    def test_removes_links_and_images(self):
        out = review.sanitize(
            "[a](https://x.test/p) ![i](//x.test/i.png) !![j](k) www.x.test HTTP://x.test mailto:a@x.test\n"
            "[b]: /relative\n> [c]: x.test\nh\u200bttps://split.test")
        for gone in ["://", "www.", "](", "![", "]:", "mailto:", "split.test", "x.test/p"]:
            self.assertNotIn(gone, out)

    def test_removes_html_mentions_and_references(self):
        out = review.sanitize('<img src=x> <!-- c --> @someone @org/team &#64;x a@b.test #123 o/r#45 GH-6 &num;7')
        for gone in ["<", "@s", "@o", "@b", "&#", "&num;7", "#1", "#4", "GH-6"]:
            self.assertNotIn(gone, out.replace("&amp;#64;", "").replace("&amp;num;7", ""))

    def test_leaves_code_readable(self):
        text = "`fn f(a: &str) -> Option<u8>` #[derive(Debug)]"
        self.assertEqual(review.sanitize(text), text.replace("<", "\u2039"))

    def test_caps_long_text(self):
        out = review.sanitize("x" * (review.LIMIT + 500))
        self.assertEqual(out, "x" * review.LIMIT + "\n\n[truncated]")


class Post(unittest.TestCase):
    def post(self, result, state="open", head=HEAD, review_result="success"):
        calls = []

        def call(method, path, payload=None):
            calls.append((method, path, payload))
            return {"state": state, "head": {"sha": head}}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "answer.json"
            if result is not None:
                out.write_text(json.dumps(result))
            env = {"PR": "7", "HEAD_SHA": HEAD, "REVIEWER": "goal", "REVIEW_RESULT": review_result}
            code = review.post(str(out), env, call)
        return code, [payload for method, _, payload in calls if method == "POST"]

    def test_posts_a_comment_review_for_the_reviewed_commit(self):
        code, posted = self.post({"answer": OK + " @someone", "withheld": False})
        self.assertEqual(code, 0)
        self.assertEqual((posted[0]["event"], posted[0]["commit_id"]), ("COMMENT", HEAD))
        self.assertIn(HEAD, posted[0]["body"])
        self.assertIn("advisory", posted[0]["body"])
        self.assertNotIn("@someone", posted[0]["body"])

    def test_missing_empty_or_withheld_answer_is_not_a_clean_result(self):
        for result in [None, {"answer": ""}, {"answer": "", "withheld": True}, {"answer": TOKEN_SHAPED}, {"answer": 3}]:
            code, posted = self.post(result)
            self.assertEqual(code, 1, result)
            self.assertIn("did not complete", posted[0]["body"])
            self.assertNotIn(TOKEN_SHAPED, posted[0]["body"])

    def test_skips_a_closed_pr_a_moved_head_and_a_replaced_review(self):
        answer = {"answer": OK}
        for kwargs in [{"state": "closed"}, {"head": "b" * 40}]:
            self.assertEqual(self.post(answer, **kwargs), (0, []))
        self.assertEqual(self.post(None, review_result="cancelled"), (0, []))


if __name__ == "__main__":
    unittest.main()
