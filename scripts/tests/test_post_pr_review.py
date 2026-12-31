"""Cases for the PR review answer handling; synthetic values, no network."""

import base64
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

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
        for result, fields in [("", {}), ("  \n", {}), ("Stray text, not a review.", {}), (OK, {"is_error": True}),
                               (OK, {"subtype": "error_during_execution"})]:
            self.assertEqual(self.run_extract(result, **fields), 1)
        self.assertEqual(review.extract(str(self.out), str(self.dir / "missing"), CANARY), 1)
        self.assertFalse(self.out.exists())

    def test_keeps_an_answer_however_it_writes_its_verdict(self):
        for result in ["**Verdict**: fine", "## Verdict\nfine", "verdict - fine"]:
            self.assertEqual(self.run_extract(result), 0, result)
            self.assertEqual(json.loads(self.out.read_text())["answer"], result)

    def test_withholds_a_token_split_by_an_invisible_character(self):
        split = TOKEN_SHAPED[:2] + "\u200b" + TOKEN_SHAPED[2:]
        self.assertEqual(self.run_extract(f"{OK}\n{split}"), 0)
        self.assertTrue(json.loads(self.out.read_text())["withheld"])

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
    REVIEWERS = ["correctness", "goal", "need"]

    def post(self, results, state="open", head=HEAD, legs=(), refuse=""):
        """`results` maps reviewer to its artifact; `legs` are the review job conclusions."""
        posted = []

        def call(method, path, payload=None):
            if method == "POST":
                if f"({refuse})" in payload["body"]:
                    raise OSError("refused")
                posted.append(payload)
            if path.startswith("actions/runs/11/jobs"):
                jobs = [{"name": f"review ({i})", "conclusion": c} for i, c in enumerate(legs)]
                return {"jobs": [{"name": "gate", "conclusion": "success"}, *jobs]}
            return {"state": state, "head": {"sha": head}}

        with tempfile.TemporaryDirectory() as tmp:
            for reviewer, result in results.items():
                (Path(tmp) / f"{reviewer}.json").write_text(json.dumps(result))
            env = {"PR": "7", "HEAD_SHA": HEAD, "GITHUB_RUN_ID": "11",
                   "REVIEWERS": json.dumps(self.REVIEWERS)}
            code = review.post(tmp, env, call)
        return code, posted

    def all_answered(self, answer=OK):
        return {reviewer: {"answer": answer} for reviewer in self.REVIEWERS}

    def test_posts_one_comment_review_per_reviewer_for_the_reviewed_commit(self):
        code, posted = self.post(self.all_answered(OK + " @someone"), legs=["success"] * 3)
        self.assertEqual((code, len(posted)), (0, 3))
        self.assertEqual((posted[0]["event"], posted[0]["commit_id"]), ("COMMENT", HEAD))
        self.assertIn(HEAD, posted[0]["body"])
        self.assertIn("advisory", posted[0]["body"])
        self.assertNotIn("@someone", posted[0]["body"])

    def test_missing_empty_or_withheld_answer_is_not_a_clean_result(self):
        for result in [None, {"answer": ""}, {"answer": "", "withheld": True}, {"answer": TOKEN_SHAPED},
                       {"answer": 3}, "not an object"]:
            results = self.all_answered()
            del results["goal"]
            if result is not None:
                results["goal"] = result
            code, posted = self.post(results, legs=["success", "failure", "success"])
            self.assertEqual((code, len(posted)), (1, 3), result)
            self.assertIn("did not complete", posted[1]["body"])
            self.assertNotIn(TOKEN_SHAPED, posted[1]["body"])

    def test_one_refused_post_does_not_stop_the_others(self):
        code, posted = self.post(self.all_answered(), refuse="correctness")
        self.assertEqual((code, len(posted)), (1, 2))

    def test_posts_nothing_when_replaced_even_next_to_a_failed_leg(self):
        for legs in [["success", "cancelled", "success"], ["failure", "cancelled", "success"]]:
            self.assertEqual(self.post(self.all_answered(), legs=legs), (0, []), legs)

    def test_skips_a_closed_pr_and_a_moved_head(self):
        for kwargs in [{"state": "closed"}, {"head": "b" * 40}]:
            self.assertEqual(self.post(self.all_answered(), **kwargs), (0, []))


class GitHub(unittest.TestCase):
    def calls(self, method, *outcomes):
        """(attempts made, result or HTTP status raised) for these outcomes in order."""
        effects = [urllib.error.HTTPError("u", o, "", {}, None) if isinstance(o, int) else mock.MagicMock(**{
            "__enter__.return_value.read.return_value": o}) for o in outcomes]
        env = {"GITHUB_API_URL": "https://api.test", "GITHUB_REPOSITORY": "o/r", "GH_TOKEN": "t"}
        with mock.patch.dict(review.os.environ, env), mock.patch.object(review.time, "sleep"), \
                mock.patch.object(review.urllib.request, "urlopen", side_effect=effects) as opened:
            try:
                result = review.github(method, "pulls/1", {} if method == "POST" else None)
            except urllib.error.HTTPError as error:
                result = error.code
            return opened.call_count, result

    def test_only_reads_are_retried_and_only_for_a_transient_failure(self):
        self.assertEqual(self.calls("GET", 502, 429, b'{"ok": 1}'), (3, {"ok": 1}))
        self.assertEqual(self.calls("GET", 502, 502, 502), (3, 502))
        self.assertEqual(self.calls("GET", 404), (1, 404))
        self.assertEqual(self.calls("POST", 502), (1, 502))


if __name__ == "__main__":
    unittest.main()
