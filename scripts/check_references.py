#!/usr/bin/env python3
"""Fails on a missing file named in a doc, a missing .md named in a comment line, and a script that nothing names.

A path counts when its first folder is in this repository, or when it is a relative link. Write a path in another
repository as `<repo>/<path>`. Something must name each script; a doc does for one run by hand.
"""
import os
import re
import subprocess
import sys
import tempfile

SKIP = re.compile(r"(^|/)(fixtures|testdata|vendor)/")
DOC = re.compile(r"\.(md|mdx)$", re.I)
COMMENT = re.compile(r"\s*(//|#|--)")
SCRIPT = re.compile(r"(^|/)(scripts|runbooks(/[^/]+)?)/[^/]+\.(sh|py)$")


def find_problems():
    files = subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")[:-1]
    known = set(files)
    for name in files:
        while name := os.path.dirname(name):
            known.add(name)
    texts = {}
    for name in files:
        if not SKIP.search(name) and os.path.isfile(name) and not os.path.islink(name):
            with open(name, encoding="utf-8", errors="ignore") as f:
                texts[name] = f.read()

    problems = []
    names = {os.path.basename(name) for name in files}
    for file, text in texts.items():
        here = os.path.dirname(file)
        for number, line in enumerate(text.splitlines(), 1):
            gone = []
            if DOC.search(file):
                links = re.findall(r"\]\(<?(?!\w+:|#|/)([^)\s#?<>]+)", line)
                gone += [p for p in links if os.path.normpath(os.path.join(here, p)) not in known]
                paths = re.findall(r"`([\w.@/-]+/[\w.@/-]*)(?::[\w:,-]+)?`", line)
                gone += [p for p in paths if p.removeprefix("./").split("/")[0] in known | {".."} and os.path.normpath(p) not in known
                         and os.path.normpath(os.path.join(here, p)) not in known]
            elif COMMENT.match(line):
                docs = re.findall(r"(?<![\w./:-])[\w.-]+(?:/[\w.-]+)*\.md\b", line)
                gone += [p for p in docs if p not in names and p.removeprefix("./").split("/")[0] in known | {p, ".."}
                         and os.path.normpath(p) not in known and os.path.normpath(os.path.join(here, p)) not in known]
            problems += [f"{file}:{number}: {p} is not here; for another repository write <repo>/<path>" for p in gone]
    for script in filter(SCRIPT.search, texts):
        name = os.path.basename(script)
        stem = re.escape(name.rsplit(".", 1)[0])
        used = re.compile(rf"(?<![\w.-]){re.escape(name)}\b|^\s*(from|import)\b.*\b{stem}\b", re.M)
        own = {script, f"test_{name}", f"test-{name}"}
        others = (text for other, text in texts.items() if not own & {other, os.path.basename(other)})
        if not any(used.search(text) for text in others):
            problems.append(f"{script}: nothing names it; say in a doc when to run it, or delete it if nobody does")
    return problems


def self_test():
    planted = {
        "README.md": "[a](gone.md) `./docs/gone.txt` [b](<docs/ok.md>) [c](docs/ok.md?x=1) [d](<https://a.b/c.md>) `docs/ok.md:3` `other-repo/x.md` `scripts/run.sh`\n",
        "docs/ok.md": "", "scripts/run.sh": "# see docs/lost.md, https://example.com/a.md\n", "scripts/unused.py": "",
        "tests/test_unused.py": "import unused\n",
    }
    with tempfile.TemporaryDirectory() as root:
        os.chdir(root)
        for name, text in planted.items():
            os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
            with open(name, "w", encoding="utf-8") as f:
                f.write(text)
        subprocess.check_call(["git", "init", "-q"])
        subprocess.check_call(["git", "add", "-A"])
        found = sorted(re.split(r" is not here|: nothing", problem)[0] for problem in find_problems())
        os.chdir("/")
    wanted = ["README.md:1: ./docs/gone.txt", "README.md:1: gone.md", "scripts/run.sh:1: docs/lost.md", "scripts/unused.py"]
    return [] if found == wanted else [f"self-test found {found}, not {wanted}"]


def main():
    if sys.argv[1:] == ["--self-test"]:
        result = self_test()
    else:
        os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        result = find_problems()
    print(*result, sep="\n", end="\n" if result else "")
    return bool(result)


if __name__ == "__main__":
    sys.exit(main())
