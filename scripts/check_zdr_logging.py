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
  2. `#[instrument]` / `#[tracing::instrument]` (also inside `cfg_attr`) without `skip_all`,
     which records every argument (`skip(...)` is not enough: it must skip them all), with
     `ret` (logs the return value), or with a `fields(...)` entry that records a request,
     body or content value (`fields(x = ?request)`, `fields(m = %request.messages)`);
  3. in the handler and provider paths (`ERROR_PATHS`), a raw error value in a log
     (`?e`, `%err`, `{e}`, `{error:?}`): upstream provider errors can echo the prompt, so log
     the status code and an error kind instead.

The scan fails closed: a macro or attribute whose brackets do not balance, or a file that
cannot be read, is a finding (exit 1), never a pass. It covers every Rust source tree in the
repository (crates, vendored code, build scripts) except `target/`, `tests/` directories and
`*_tests.rs` files.

Log an id, a count or a length instead. A line that is reviewed and safe goes in
`scripts/zdr_logging_allowlist.txt` as `path:<trimmed macro text>`; the allowlist should
only shrink. Usage: `python3 scripts/check_zdr_logging.py [--root DIR]`.
"""
import argparse
import bisect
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
    r"(?:trace|debug|info|warn|error)_span|span)!\s*[(\[{]",
    re.MULTILINE,
)
DBG = re.compile(r"\b(?:std::)?dbg!\s*[(\[{]")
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
INSTRUMENT = re.compile(r"#\[\s*(?:cfg_attr\s*\((?:[^\]]*?,\s*))?(?:tracing::)?instrument\b")
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
# `?name` / `%name` shorthand and `field = ?name` / `field = %name`.
SIGIL = re.compile(rf"(?<![\w&])[?%]\s*&?{NAME}\b(?!\s*\()")
# `{:?}` / `{name:?}` / `{name}` inside the format string, with the name in the args.
INLINE = re.compile(rf"\{{(?P<name>{NAME})(?::[?#]*)?\}}")
POSITIONAL_DEBUG = re.compile(r"\{:#?\?\}")


UNBALANCED = "brackets do not balance (cannot be parsed); fix the source or review by hand"


def skip_literal(text: str, i: int):
    """The index after the string, raw string or char literal starting at `i`, else `None`.

    An unterminated literal returns `len(text)` so the caller sees an unbalanced body.
    """
    ch = text[i]
    raw = re.compile(r'b?r(#*)"').match(text, i) if ch in "rb" else None
    if raw:
        end = text.find('"' + raw.group(1), raw.end())
        return len(text) if end < 0 else end + 1 + len(raw.group(1))
    if ch == "b" and text.startswith('b"', i):
        i += 1
        ch = '"'
    if ch == '"':
        j = i + 1
        while j < len(text):
            if text[j] == "\\":
                j += 2
                continue
            if text[j] == '"':
                return j + 1
            j += 1
        return len(text)
    char = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^\\'])'").match(text, i) if ch == "'" else None
    return char.end() if char else None


def macro_body(text: str, open_paren: int):
    """The text inside the bracket opened at `open_paren`, or `None` when it never closes."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs[text[open_paren]]]
    i = open_paren + 1
    while i < len(text):
        skipped = skip_literal(text, i)
        if skipped is not None and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            i = skipped
            continue
        ch = text[i]
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")]}":
            if ch != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[open_paren + 1 : i]
        i += 1
    return None


def split_args(body: str):
    """The top-level, comma-separated arguments of a macro body (literals and nested
    brackets are kept whole)."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(body):
        skipped = skip_literal(body, i)
        if skipped is not None and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            i = skipped
            continue
        if body[i] in "([{":
            depth += 1
        elif body[i] in ")]}":
            depth -= 1
        elif body[i] == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
        i += 1
    parts.append(body[start:])
    return parts


STRING_ARG = re.compile(r'\s*(?:b?"(?:[^"\\]|\\.)*"|b?r(#*)".*?"\1)\s*', re.DOTALL)


def split_message(body: str):
    """`(format string, remaining arguments)` of a logging macro body.

    The message is the first argument that is a bare string literal. `target: "x"`,
    `parent: ...` and `name = "value"` fields come before it and must not be taken for it.
    """
    parts = split_args(body)
    for n, part in enumerate(parts):
        if STRING_ARG.fullmatch(part):
            return part.strip(), ",".join(parts[:n] + parts[n + 1 :])
    return "", body


def lex(text: str):
    """`text` with comments blanked, and the (start, end) ranges of its literals.

    A macro name inside a string literal (a scanner's own fixtures, a message) is not a call.
    """
    out, literals, i = [], [], 0
    while i < len(text):
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = len(text) if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < len(text) and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        else:
            ident_before = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
            j = None if ident_before else skip_literal(text, i)
            if j is None:
                out.append(text[i])
                i += 1
            else:
                literals.append((i, j))
                out.append(text[i:j])
                i = j
    return "".join(out), literals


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
    text, literals = lex(drop_cfg_test_modules(text))
    starts = [a for a, _ in literals]

    def in_literal(pos: int) -> bool:
        k = bisect.bisect_right(starts, pos) - 1
        return k >= 0 and literals[k][0] <= pos < literals[k][1]

    check_errors = bool(ERROR_PATHS.match(path))
    for m in DBG.finditer(text):
        if in_literal(m.start()):
            continue
        line = text[: m.start()].count("\n") + 1
        findings.append((path, line, "dbg! prints its argument", m.group(0)))
    for m in LOG_START.finditer(text):
        if in_literal(m.start()):
            continue
        line = text[: m.start()].count("\n") + 1
        body = macro_body(text, m.end() - 1)
        if body is None:
            findings.append((path, line, UNBALANCED, m.group(0)))
            continue
        # The message is the first positional literal, after any `target:` or `name = value`.
        fmt, args = split_message(body)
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
        if in_literal(m.start()):
            continue
        line = text[: m.start()].count("\n") + 1
        close = macro_body(text, m.start() + 1)
        if close is None:
            findings.append((path, line, UNBALANCED, m.group(0)))
            continue
        attr = STRING.sub('""', close)
        shown = " ".join(f"#[{close}]".split())
        reasons = []
        if not re.search(r"\bskip_all\b", attr):
            reasons.append("instrument without skip_all records every argument")
        if re.search(r"\bret\b", attr):
            reasons.append("instrument with ret logs the return value")
        if check_errors and re.search(r"\berr\b", attr):
            reasons.append("instrument with err logs the raw error; log the status code or an error kind")
        if SIGIL.search(attr) or re.search(rf"=\s*&?{NAME}\b(?!\s*\()", attr):
            reasons.append("instrument fields record a request/body/content value")
        for reason in reasons:
            findings.append((path, line, reason, shown))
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


SKIP_DIRS = {"target", ".git", "node_modules"}


def rust_sources(root: pathlib.Path):
    """Every Rust file that can ship, anywhere in the repository (crates, vendored code,
    build scripts), minus build output and test code."""
    stack = [root]
    while stack:
        for entry in sorted(stack.pop().iterdir()):
            if entry.is_dir():
                if entry.name not in SKIP_DIRS and not entry.is_symlink():
                    stack.append(entry)
            elif entry.suffix == ".rs":
                if not is_test_path(entry.relative_to(root)):
                    yield entry


def scan_repo(root: pathlib.Path):
    findings = []
    for path in sorted(rust_sources(root)):
        rel = path.relative_to(root)
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            findings.append((str(rel), 1, "file cannot be read; review by hand", "<unreadable>"))
            continue
        findings += scan_text(str(rel), text)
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
