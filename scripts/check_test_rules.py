#!/usr/bin/env python3
"""Static guard for the test rules in `.claude/rules/testing.md`, run in CI (lint job) and locally.

Flags, in every Rust source file and Cargo manifest:

  1. `serial_test` and `#[serial]`: nextest runs each test in its own process, so an in-process
     lock orders nothing;
  2. `#[ignore]` without a non-empty reason (`#[ignore = "needs ..."]`);
  3. `#[should_panic]`: assert on the error instead;
  4. in test code, a sleep without a `// sleep: <why>` comment on the line or in the comment
     block directly above it.

Test code is a whole file under `tests/`, `tests.rs`, `*_tests.rs` or `*test_support*.rs`, and in
any other file everything from its first inline `#[cfg(test)] mod`. The scan is textual: it does not
see a sleep behind a helper or a renamed import.
Usage: `python3 scripts/check_test_rules.py [--root DIR]`.
"""
import argparse
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_zdr_logging import lex  # noqa: E402

SERIAL = re.compile(r"\bserial_test\b|#\[\s*(?:file_)?serial\b")
IGNORE = re.compile(r'#\[\s*(?:cfg_attr\s*\([^\]]*,\s*)?ignore\b(?:\s*=\s*"(?P<why>[^"]*)")?')
SHOULD_PANIC = re.compile(r"#\[\s*(?:cfg_attr\s*\([^\]]*,\s*)?should_panic\b")
SLEEP = re.compile(r"\b(?:time|thread)::sleep(?:_until)?\s*\(")
BARE_SLEEP = re.compile(r"(?<![\w.:])(?<!fn )sleep(?:_until)?\s*\(")
SLEEP_IMPORT = re.compile(r"\buse\s+(?:std::thread|tokio::time)::(?:\{[^}]*\bsleep|sleep|\*)")
SLEEP_REASON = re.compile(r"//\s*sleep:\s*\S")
# An inline test module. A `#[cfg(test)]` on a single item above production code does not count.
TEST_MODULE = re.compile(
    r"#\[cfg\((?:all\(\s*)?test\b[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([a-z]+\))?\s+)?mod\s+\w+\s*\{"
)


def is_test_path(path: pathlib.PurePath) -> bool:
    name = path.name
    return (
        "tests" in path.parts[:-1]
        or name == "tests.rs"
        or name.endswith("_tests.rs")
        or "test_support" in name
    )


def has_reason(lines, n: int) -> bool:
    """Whether line `n` (0-based) or the comment block above it says why it sleeps."""
    if SLEEP_REASON.search(lines[n]):
        return True
    n -= 1
    while n >= 0 and lines[n].lstrip().startswith("//"):
        if SLEEP_REASON.search(lines[n]):
            return True
        n -= 1
    return False


def scan_text(text: str, whole_file_is_test: bool):
    """`(line, reason)` findings for one Rust source file."""
    code, literals = lex(text)
    blanked = list(code)
    for start, end in literals:
        blanked[start + 1 : end - 1] = [c if c == "\n" else " " for c in blanked[start + 1 : end - 1]]
    blanked = "".join(blanked)
    lines = text.split("\n")

    def line_of(pos: int) -> int:
        return blanked.count("\n", 0, pos) + 1

    findings = [
        (line_of(m.start()), "serial_test orders nothing under nextest; use a nextest test group")
        for m in SERIAL.finditer(blanked)
    ]
    findings += [
        (line_of(m.start()), "`#[should_panic]`: assert on the error instead")
        for m in SHOULD_PANIC.finditer(blanked)
    ]
    for m in IGNORE.finditer(blanked):
        real = IGNORE.match(code, m.start())
        if not (real and (real.group("why") or "").strip()):
            findings.append((line_of(m.start()), '`#[ignore]` needs a reason: `#[ignore = "needs ..."]`'))

    module = TEST_MODULE.search(blanked)
    start = 0 if whole_file_is_test else module.start() if module else len(blanked)
    patterns = [SLEEP] + ([BARE_SLEEP] if SLEEP_IMPORT.search(blanked) else [])
    for line in sorted({line_of(m.start()) for p in patterns for m in p.finditer(blanked, start)}):
        if not has_reason(lines, line - 1):
            reason = "sleep in test code: put `// sleep: <why>` on this line or directly above it"
            findings.append((line, reason))
    return sorted(findings)


def scan_repo(root: pathlib.Path):
    findings = []
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = sorted(
            d for d in subdirectories if not d.startswith((".", "target"))
        )
        for name in sorted(names):
            if not (name.endswith(".rs") or name == "Cargo.toml"):
                continue
            path = pathlib.Path(directory, name)
            rel = path.relative_to(root)
            try:
                text = path.read_text()
            except (OSError, UnicodeDecodeError):
                findings.append((rel.as_posix(), 1, "file cannot be read; review by hand"))
                continue
            if name == "Cargo.toml":
                findings += [
                    (rel.as_posix(), n, "serial_test orders nothing under nextest")
                    for n, line in enumerate(text.split("\n"), 1)
                    if re.search(r"\bserial_test\b", line.split("#")[0])
                ]
            else:
                found = scan_text(text, is_test_path(rel))
                findings += [(rel.as_posix(), line, reason) for line, reason in found]
    return findings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    findings = scan_repo(pathlib.Path(parser.parse_args(argv).root))
    for path, line, reason in findings:
        print(f"{path}:{line}: {reason}", file=sys.stderr)
    if findings:
        print("\nSee .claude/rules/testing.md.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
