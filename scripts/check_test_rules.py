#!/usr/bin/env python3
"""Static guard for the test rules in `.claude/rules/testing.md`, run in CI (lint job) and locally.

Flags, in every Rust source file and Cargo manifest outside `target/`:

  1. `serial_test` and `#[serial]`: nextest runs each test in its own process, so an in-process
     lock orders nothing. A test that needs exclusive use of a shared resource goes in a nextest
     test group;
  2. `#[ignore]` without a reason (`#[ignore = "needs ..."]`);
  3. `#[should_panic]`: assert on the error instead;
  4. in test code, a sleep without a `// sleep: <why>` comment on the line or in the comment
     block above it. Wait for the event, or poll the result with a deadline; keep a fixed sleep
     only when the passing of time is what the test needs.

Test code is a file under a `tests/` directory, `tests.rs`, `*_tests.rs`, a `#[cfg(test)]`
block, and a module file declared under `#[cfg(test)]`. The scan is textual: it does not see a
sleep behind a helper or a renamed import. Usage: `python3 scripts/check_test_rules.py [--root DIR]`.
"""
import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_zdr_logging import SKIP_DIRS, lex  # noqa: E402

SERIAL = re.compile(r"\bserial_test\b|#\[\s*(?:file_)?serial\b")
BARE_IGNORE = re.compile(r"#\[\s*ignore\s*\]|#\[\s*cfg_attr\s*\([^\]]*,\s*ignore\s*[,)]")
SHOULD_PANIC = re.compile(r"#\[\s*(?:cfg_attr\s*\([^\]]*,\s*)?should_panic\b")
SLEEP = re.compile(r"\b(?:time|thread)::sleep(?:_until)?\s*\(")
BARE_SLEEP = re.compile(r"(?<![\w.:])(?<!fn )sleep(?:_until)?\s*\(")
SLEEP_IMPORT = re.compile(r"\buse\s+(?:std::thread|tokio::time)::(?:\{[^}]*\bsleep|sleep|\*)")
SLEEP_REASON = re.compile(r"//\s*sleep:\s*\S")

CFG_TEST = r"#\[cfg\((?:test|all\(\s*test\b[^\]]*)\)\]"
ATTRS = r"(?:\s*#\[[^\]]*\])*?"
VIS = r"(?:pub(?:\([a-z]+\))?\s+)?"
TEST_BLOCK = re.compile(CFG_TEST + r"(?:\s*#\[[^\]]*\])*\s*" + VIS + r"(?:mod|fn|impl)\b[^;{]*\{")
TEST_MODULE = re.compile(
    CFG_TEST + ATTRS + r'(?:\s*#\[path\s*=\s*"(?P<path>[^"]+)"\])?'
    + r"(?:\s*#\[[^\]]*\])*\s*" + VIS + r"mod\s+(?P<name>\w+)\s*;"
)


def is_test_path(path: pathlib.PurePath) -> bool:
    return "tests" in path.parts[:-1] or path.name == "tests.rs" or path.name.endswith("_tests.rs")


def blank_literals(text: str) -> str:
    """`text` with comments and the insides of string and char literals blanked, line for line."""
    code, literals = lex(text)
    out = list(code)
    for start, end in literals:
        for i in range(start + 1, end - 1):
            if out[i] != "\n":
                out[i] = " "
    return "".join(out)


def test_ranges(code: str):
    """(start, end) offsets of the `#[cfg(test)]` blocks of blanked source."""
    for m in TEST_BLOCK.finditer(code):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        yield m.start(), i


def test_module_files(path: pathlib.PurePath, text: str):
    """The files (or directories) of the modules `path` declares under `#[cfg(test)]`."""
    directory = path.parent
    nested = directory if path.name in ("lib.rs", "main.rs", "mod.rs") else directory / path.stem
    for m in TEST_MODULE.finditer(lex(text)[0]):
        if m.group("path"):
            yield directory / m.group("path")
        else:
            yield nested / f"{m.group('name')}.rs"
            yield nested / m.group("name")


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
    code = blank_literals(text)
    lines = text.split("\n")
    findings = []

    def line_of(pos: int) -> int:
        return code.count("\n", 0, pos) + 1

    for pattern, reason in (
        (SERIAL, "serial_test orders nothing under nextest; use a nextest test group"),
        (BARE_IGNORE, '`#[ignore]` needs a reason: `#[ignore = "needs ..."]`'),
        (SHOULD_PANIC, "`#[should_panic]`: assert on the error instead"),
    ):
        findings += [(line_of(m.start()), reason) for m in pattern.finditer(code)]

    ranges = [(0, len(code))] if whole_file_is_test else list(test_ranges(code))
    sleeps = [SLEEP] + ([BARE_SLEEP] if SLEEP_IMPORT.search(code) else [])
    seen = set()
    for pattern in sleeps:
        for m in pattern.finditer(code):
            line = line_of(m.start())
            if line in seen or not any(a <= m.start() < b for a, b in ranges):
                continue
            seen.add(line)
            # `use tokio::time::sleep;` has no parenthesis, so every match is a call.
            if not has_reason(lines, line - 1):
                findings.append((line, "sleep in test code without a `// sleep: <why>` comment"))
    return sorted(findings)


def source_files(root: pathlib.Path):
    stack = [root]
    while stack:
        for entry in sorted(stack.pop().iterdir()):
            if entry.is_dir():
                if entry.name not in SKIP_DIRS and not entry.is_symlink():
                    stack.append(entry)
            elif entry.suffix == ".rs" or entry.name == "Cargo.toml":
                yield entry


def scan_repo(root: pathlib.Path):
    findings = []
    sources = {}
    for path in sorted(source_files(root)):
        rel = path.relative_to(root)
        try:
            sources[rel] = path.read_text()
        except (OSError, UnicodeDecodeError):
            findings.append((rel.as_posix(), 1, "file cannot be read; review by hand"))
    test_modules = set()
    for rel, text in sources.items():
        if rel.suffix == ".rs":
            test_modules.update(test_module_files(rel, text))
    for rel, text in sources.items():
        if rel.name == "Cargo.toml":
            findings += [
                (rel.as_posix(), n, "serial_test orders nothing under nextest")
                for n, line in enumerate(text.split("\n"), 1)
                if re.search(r"\bserial_test\b", line.split("#")[0])
            ]
            continue
        in_test = is_test_path(rel) or any(p in test_modules for p in (rel, *rel.parents))
        findings += [(rel.as_posix(), line, reason) for line, reason in scan_text(text, in_test)]
    return findings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    args = parser.parse_args(argv)
    findings = scan_repo(pathlib.Path(args.root))
    for path, line, reason in findings:
        print(f"{path}:{line}: {reason}", file=sys.stderr)
    if findings:
        print("\nSee .claude/rules/testing.md.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
