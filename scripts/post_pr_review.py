#!/usr/bin/env python3
"""Handle a model review's answer for `.github/workflows/pr-review.yml`.

`extract OUT CLI_JSON` runs where the model key is: it writes the answer to OUT, withholding one
that carries the key or a known token shape. It exits 1 when there is no answer, or when the text
has no verdict and so is not a review.

`post DIR` runs where the write token is: for each reviewer it treats DIR/<reviewer>.json as
untrusted text, neutralises anything that would link, embed, notify or render as HTML, and posts
it as a PR review comment. It exits 1 if any review is missing or could not be posted.
"""
import base64
import json
import os
import pathlib
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

LIMIT = 4000
TOKENS = re.compile(
    r"\bsk-[\w-]{16,}|\bgh[opsur]_\w{20,}|\bgithub_pat_\w{20,}|\bAKIA[0-9A-Z]{16}\b|"
    r"\bglsa_\w{20,}|\bxox[abprs]-[\w-]{10,}|\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.|PRIVATE KEY-----"
)


def visible(text: str) -> str:
    """Without invisible and direction-changing characters, which could split what is matched."""
    return "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf"))


def has_secret(text: str, key: str = "") -> bool:
    text = visible(text)
    if TOKENS.search(text):
        return True
    if len(key) < 8:
        return False
    # Compared without punctuation or case, so a key split up with spaces or dashes still matches.
    def bare(value):
        return re.sub(r"[^a-z0-9]", "", value.lower())

    forms = (key, base64.b64encode(key.encode()).decode(), base64.urlsafe_b64encode(key.encode()).decode(),
             key.encode().hex())
    return any(bare(form) in bare(text) for form in forms)


def read_answer(path: str) -> str:
    """The final text of a `claude --output-format json` run, or "" if it has no usable one."""
    try:
        data = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return ""
    if isinstance(data, list):
        data = next((m for m in reversed(data) if isinstance(m, dict) and m.get("type") == "result"), None)
    if not isinstance(data, dict) or data.get("subtype") != "success" or data.get("is_error"):
        return ""
    return str(data.get("result") or "").strip()


def extract(out: str, source: str, key: str) -> int:
    text = read_answer(source)
    if "verdict" not in text.lower():
        return 1
    withheld = has_secret(text, key)
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"answer": "" if withheld else text, "withheld": withheld}))
    return 0


def sanitize(text: str) -> str:
    text = visible(text)
    text = text.replace("<", "\u2039")  # no HTML or autolinks, and still readable inside code spans
    text = re.sub(r"&(?=#?\w+;)", "&amp;", text)  # no entity that decodes to "@" or "#"
    text = re.sub(r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.|mailto:|xmpp:)[^\s)\]`]*", "[link removed]", text)
    text = re.sub(r"!+\[", "[", text).replace("](", "] (").replace("]:", "] :")  # links, images, definitions
    text = re.sub(r"@(?=[\w-])", "@\u200b", text)  # no mentions
    text = re.sub(r"(?i)(#|\bGH-)(?=\d)", "\\1\u200b", text)  # no issue or PR references
    return text if len(text) <= LIMIT else text[:LIMIT] + "\n\n[truncated]"


def review_body(reviewer: str, head: str, result: dict) -> tuple[str, bool]:
    """The comment to post, and whether it carries a review."""
    answer = result.get("answer")
    answer = answer if isinstance(answer, str) else ""
    withheld = bool(result.get("withheld")) or has_secret(answer)
    header = (f"### Automated review ({reviewer}) of {head}\n"
              "_Written by a model and advisory only: it neither approves nor blocks._\n\n")
    if answer and not withheld:
        return header + sanitize(answer), True
    reason = "its answer matched the secret scan and was withheld" if withheld else "no usable answer"
    return header + f"The review did not complete: {reason}. This is not a clean result.", False


def github(method: str, path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json"},
        method=method,
    )
    # Reads are retried, so a brief API failure does not drop finished reviews. Posts are not.
    for wait in (2, 10, None) if method == "GET" else (None,):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as error:
            if wait is None or getattr(error, "code", 500) not in (429, 500, 502, 503, 504):
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def post(directory: str, env: dict, call=github) -> int:
    # `needs.review.result` hides a cancelled leg behind a failed one, so read the jobs. A cancelled
    # leg means a newer run replaced this one: that run posts, this one says nothing.
    jobs = call("GET", f"actions/runs/{env['GITHUB_RUN_ID']}/jobs?filter=latest&per_page=100")["jobs"]
    if any(job["name"].startswith("review (") and job["conclusion"] == "cancelled" for job in jobs):
        print("Skipped: the review was replaced by a newer one.")
        return 0
    number, head = int(env["PR"]), env["HEAD_SHA"]
    pr = call("GET", f"pulls/{number}")
    if pr["state"] != "open" or pr["head"]["sha"] != head:
        print("Skipped: the PR is closed or its head moved.")
        return 0
    status = 0
    for reviewer in json.loads(env["REVIEWERS"]):
        try:
            result = json.loads(pathlib.Path(directory, f"{reviewer}.json").read_text())
        except (OSError, ValueError):
            result = None
        body, reviewed = review_body(reviewer, head, result if isinstance(result, dict) else {})
        try:
            call("POST", f"pulls/{number}/reviews", {"commit_id": head, "event": "COMMENT", "body": body})
        except Exception as error:  # the other reviewers still post
            print(f"Posting {reviewer} failed: {type(error).__name__} {getattr(error, 'code', '')}")
            reviewed = False
        status = status if reviewed else 1
    return status


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "extract":
        return extract(argv[1], argv[2], os.environ.get("ANTHROPIC_API_KEY", ""))
    if len(argv) == 2 and argv[0] == "post":
        return post(argv[1], dict(os.environ))
    print("usage: post_pr_review.py extract OUT CLI_JSON | post DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
