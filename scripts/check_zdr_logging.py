#!/usr/bin/env python3
"""Static zero-retention guard for logging, run in CI (lint job) and locally.

This is a tripwire, not a proof. It matches names textually, so it misses a value reached
through an alias (`let r = &request; info!("{r:?}")`), a macro imported under another name
(`use tracing::info as log`), a helper that logs on the caller's behalf, and any name it does
not know. The real guard is the canary test in `crates/api/tests/mock_cp/zdr_canary.rs`, which
observes what is actually logged and sent. Treat a green run here as "no obvious dump", never
as "nothing leaks".

Flags production code (outside `tests/` directories, `*_tests.rs` files and `#[cfg(test)]`
modules) that could write customer content to a log:

  1. a logging, printing or span macro (`tracing::<level>!`, `<level>_span!`, `println!`,
     `eprintln!`, ...) that formats a request, body, message, prompt, params, payload or
     response-like value with Debug (`?name`, `{:?}`, `{name:?}`) or Display (`%name`,
     `{name}`), or wraps one in `tracing::field::debug` / `field::display`: a whole-object
     dump. `dbg!` is always flagged;
  2. `#[instrument]` / `#[tracing::instrument]` without `skip_all`, which records every
     argument;
  3. in the handler and provider paths (`ERROR_PATHS`), a raw error value in a log
     (`?e`, `%err`, `{e}`, `{error:?}`): upstream provider errors can echo the prompt, so log
     the status code and an error kind instead.

Log an id, a count or a length instead. A line that is reviewed and safe goes in
`scripts/zdr_logging_allowlist.txt` as `path:<trimmed macro text>`; the allowlist should
only shrink. Usage: `python3 scripts/check_zdr_logging.py [--root DIR]`.
"""
import argparse
import pathlib
import re
import sys

# Whole objects that hold customer content (printing one prints every field) and the content
# fields of a request or response.
OBJECTS = (
    "request|req|body|payload|params|completion|response|resp|input|inputs|chunk|headers|"
    "messages|prompt|prompts|tools|tool_calls|arguments|content|delta"
)
FIELDS = (
    "messages|message|prompt|prompts|input|inputs|content|tools|tool_calls|arguments|body|"
    "delta|instructions|system|stop|response_format|choices|metadata"
)
NAME = rf"(?:self\.)?(?:(?:{OBJECTS})(?![\w.])|(?:[a-z_]+\.(?:{FIELDS})(?![\w]|\.(?:len|is_empty)\b)))"

LOG_START = re.compile(
    r"\b(?:tracing::)?(?:trace|debug|info|warn|error|event|println|eprintln|print|eprint|"
    r"(?:trace|debug|info|warn|error)_span|span)!\s*\(",
    re.MULTILINE,
)
DBG = re.compile(r"\b(?:std::)?dbg!\s*\(")
# `tracing::field::debug(&request)` / `field::display(body)` wrap a value in a span or event field.
FIELD_WRAP = re.compile(rf"\bfield::(?:debug|display)\(\s*&?{NAME}\b")

# Paths where the repository rule bans upstream error text in logs: handlers and the
# inference provider code, where an error can echo the request.
ERROR_PATHS = re.compile(
    r"^crates/(?:"
    r"api/src/routes/(?:completions|responses|anthropic)(?:/|\.rs$)|"
    r"api/src/routes/responses_native\.rs$|"
    r"inference_providers/src/"
    r")"
)
ERR = r"(?:e|err|error|upstream_error|provider_error)"
ERR_SIGIL = re.compile(rf"(?<![\w&])[?%]\s*&?{ERR}(?:\.to_string\(\))?(?![\w.(])")
ERR_INLINE = re.compile(rf"\{{{ERR}(?::[?#]*)?\}}")
ERR_ARG = re.compile(rf"(?:^|,)\s*&?{ERR}(?:\.to_string\(\))?\s*(?:,|$)")
INSTRUMENT = re.compile(r"#\[(?:tracing::)?instrument(?:\((?P<args>[^\]]*)\))?\]")
# `?name` / `%name` shorthand and `field = ?name` / `field = %name`.
SIGIL = re.compile(rf"(?<![\w&])[?%]\s*&?{NAME}\b(?!\s*\()")
# `{:?}` / `{name:?}` / `{name}` inside the format string, with the name in the args.
INLINE = re.compile(rf"\{{(?P<name>{NAME})(?::[?#]*)?\}}")
POSITIONAL_DEBUG = re.compile(r"\{:#?\?\}")


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)


def macro_body(text: str, open_paren: int):
    depth, in_str, esc = 1, False, False
    for i in range(open_paren, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren:i]
    return None


def is_test_path(path: pathlib.Path) -> bool:
    """Only `tests/` directories and `*_tests.rs` files are test code.

    Names like `mock.rs`, `test_support.rs` or `test_utils.rs` can be compiled into the
    production binary, so they are scanned.
    """
    return "tests" in path.parts[:-1] or path.name.endswith("_tests.rs")


def drop_cfg_test_modules(text: str) -> str:
    """Blank `#[cfg(test)] mod x { ... }` blocks so test code is not scanned."""
    out = text
    for m in list(re.finditer(r"#\[cfg\(test\)\]\s*(?:pub(?:\([a-z]+\))?\s+)?mod\s+\w+\s*\{", text)):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out = out[: m.start()] + re.sub(r"[^\n]", " ", text[m.start():i]) + out[i:]
        text = out
    return out


def scan_text(path: str, text: str):
    findings = []
    text = strip_comments(drop_cfg_test_modules(text))
    check_errors = bool(ERROR_PATHS.match(path))
    for m in DBG.finditer(text):
        line = text[: m.start()].count("\n") + 1
        findings.append((path, line, "dbg! prints its argument", m.group(0)))
    for m in LOG_START.finditer(text):
        body = macro_body(text, m.end())
        if body is None:
            continue
        line = text[: m.start()].count("\n") + 1
        # The format string is the first literal; the rest are arguments.
        literals = re.findall(r'"(?:[^"\\]|\\.)*"', body)
        fmt = literals[0] if literals else ""
        args = body.replace(fmt, "", 1) if fmt else body
        args_no_literals = re.sub(r'"(?:[^"\\]|\\.)*"', '""', args)
        reasons = []
        if SIGIL.search(args_no_literals):
            reasons.append("formats a request/body/content value with ? or %")
        if INLINE.search(fmt):
            reasons.append("interpolates a request/body/content value inline")
        if POSITIONAL_DEBUG.search(fmt) and re.search(NAME + r"\b", args_no_literals):
            reasons.append("Debug-prints a request/body/content value")
        if re.search(rf"(?:^|,)\s*&?{NAME}\s*(?:,|$)", args_no_literals.strip()):
            reasons.append("passes a request/body/content value as a format argument")
        if FIELD_WRAP.search(args_no_literals):
            reasons.append("wraps a request/body/content value in field::debug or field::display")
        if check_errors and not m.group(0).rstrip("(").rstrip().endswith("span!"):
            if (
                ERR_SIGIL.search(args_no_literals)
                or ERR_INLINE.search(fmt)
                or ERR_ARG.search(args_no_literals.strip())
            ):
                reasons.append("logs a raw error value; log the status code or an error kind")
        for reason in reasons:
            findings.append((path, line, reason, " ".join(f"{m.group(0)}{body})".split())))
    for m in INSTRUMENT.finditer(text):
        if "skip_all" not in (m.group("args") or ""):
            line = text[: m.start()].count("\n") + 1
            findings.append((path, line, "instrument without skip_all records every argument", m.group(0)))
    return findings


def load_allowlist(root: pathlib.Path):
    file = root / "scripts" / "zdr_logging_allowlist.txt"
    if not file.exists():
        return set()
    return {
        line.rstrip("\n")
        for line in file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def scan_repo(root: pathlib.Path):
    findings = []
    for path in sorted((root / "crates").glob("*/src/**/*.rs")):
        rel = path.relative_to(root)
        if is_test_path(rel):
            continue
        findings += scan_text(str(rel), path.read_text())
    return findings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    parser.add_argument("--print-allowlist", action="store_true")
    args = parser.parse_args(argv)
    root = pathlib.Path(args.root)
    findings = scan_repo(root)
    keyed = [(f"{p}:{snippet}", p, line, reason, snippet) for p, line, reason, snippet in findings]
    if args.print_allowlist:
        for key, *_ in keyed:
            print(key)
        return 0
    allowed = load_allowlist(root)
    unlisted = [f for f in keyed if f[0] not in allowed]
    stale = allowed - {f[0] for f in keyed}
    for _, p, line, reason, snippet in unlisted:
        print(f"{p}:{line}: {reason}: {snippet}", file=sys.stderr)
    for entry in sorted(stale):
        print(f"stale allowlist entry (remove it): {entry}", file=sys.stderr)
    if unlisted or stale:
        print(
            "\nLog an id, count or length instead of the value (see .claude/rules/privacy-logging.md).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
