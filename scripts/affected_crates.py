#!/usr/bin/env python3
"""Select the crates a pull request affects, for the CI test jobs.

Reads changed paths (one per line) from stdin, or from `--paths-file`, and prints
`key=value` lines for `$GITHUB_OUTPUT`:

  rust      `true` when any Rust job must run: the whole suite, or at least one crate is reached
  full      `true` when the whole suite must run
  packages  `-p a -p b ...` for the affected crates (empty when `full` is true)
  api       `true` when the api crate is affected (its end-to-end tiers run)
  database  `true` when the database crate is affected (its typed-query tests run)

The whole suite runs when the diff is unavailable, on any change that can alter every
build (lockfile, toolchain, cargo config, workspace manifest, vendored code, this workflow,
the CI actions or nextest config), and on any path that is not mapped to a crate or to a
known no-code area. Otherwise the affected set is each changed crate plus every crate that
depends on it (normal, dev and build dependencies, including `[target.*]` and
workspace-inherited ones), read from the crate manifests. A manifest this script cannot map
(a `package =` rename) runs the full suite.
"""
import argparse
import pathlib
import re
import sys
import tomllib

# Paths that never change a Rust build or test result.
NO_CODE = (
    re.compile(r"^docs/"),
    re.compile(r"^\.claude/"),
    re.compile(r"^[^/]+\.md$"),
    re.compile(r"^scripts/(tests/|[^/]+\.py$)"),
    re.compile(r"^\.github/scripts/"),
    # Other workflows; this workflow is matched by EVERYTHING first.
    re.compile(r"^\.github/workflows/"),
    re.compile(r"^\.github/(CODEOWNERS|ISSUE_TEMPLATE/|PULL_REQUEST_TEMPLATE)"),
    re.compile(r"^LICENSE"),
)
# Paths that can change every build.
EVERYTHING = (
    re.compile(r"^Cargo\.(toml|lock)$"),
    re.compile(r"^rust-toolchain(\.toml)?$"),
    re.compile(r"^\.cargo/"),
    re.compile(r"^vendor/"),
    re.compile(r"^\.config/nextest\.toml$"),
    re.compile(r"^\.github/workflows/test\.yml$"),
    re.compile(r"^\.github/actions/"),
    re.compile(r"^scripts/(check_dep_guards\.sh|check_zdr_logging\.py|affected_crates\.py|zdr_logging_allowlist\.txt)$"),
    re.compile(r"^scripts/(apply-schema\.sh|cloud-platform-schema\.env)$"),
)
CRATE_PATH = re.compile(r"^crates/([^/]+)/")
DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


class Unresolvable(Exception):
    """A manifest declares a dependency this script cannot map to a crate."""


def _path_dependencies(table, workspace_deps, where):
    """Crate names reached through the path dependencies in one dependency table."""
    deps = set()
    for key, dep in table.items():
        if not isinstance(dep, dict):
            continue
        if "package" in dep:
            raise Unresolvable(f"{where}: `{key}` renames its package")
        if dep.get("workspace") is True:
            inherited = workspace_deps.get(key)
            if inherited is None:
                raise Unresolvable(f"{where}: `{key}` inherits an unknown workspace dependency")
            if isinstance(inherited, dict) and "package" in inherited:
                raise Unresolvable(f"{where}: workspace dependency `{key}` renames its package")
            dep = inherited if isinstance(inherited, dict) else {}
        if "path" in dep:
            deps.add(pathlib.PurePosixPath(dep["path"]).name)
    return deps


def dependency_graph(root: pathlib.Path):
    """`{crate: set(crates it depends on)}` from the path dependencies in each manifest.

    Covers the dependency tables, their `[target.*]` variants and dependencies inherited
    from `[workspace.dependencies]`. A package rename cannot be mapped from the manifest:
    the graph is then `None` and every selection is the full suite.
    """
    workspace_deps = tomllib.loads((root / "Cargo.toml").read_text()).get("workspace", {}).get("dependencies", {})
    graph = {}
    try:
        for manifest in sorted((root / "crates").glob("*/Cargo.toml")):
            data = tomllib.loads(manifest.read_text())
            name = data["package"]["name"]
            where = str(manifest.relative_to(root))
            tables = [data.get(t, {}) for t in DEP_TABLES]
            for target in data.get("target", {}).values():
                tables += [target.get(t, {}) for t in DEP_TABLES]
            deps = set()
            for table in tables:
                deps |= _path_dependencies(table, workspace_deps, where)
            graph[name] = deps
    except Unresolvable as err:
        print(f"affected_crates: {err}; running the full suite", file=sys.stderr)
        return None
    return graph


def select(paths, graph):
    paths = [p.strip() for p in paths if p.strip()]
    if graph is None or not paths:
        return {"full": True, "packages": set()}
    affected = set()
    for path in paths:
        if any(p.match(path) for p in EVERYTHING):
            return {"full": True, "packages": set()}
        crate = CRATE_PATH.match(path)
        if crate:
            if crate.group(1) not in graph:
                return {"full": True, "packages": set()}
            affected.add(crate.group(1))
        elif not any(p.match(path) for p in NO_CODE):
            return {"full": True, "packages": set()}
    # Add everything that depends on an affected crate, transitively.
    changed = True
    while changed:
        changed = False
        for crate, deps in graph.items():
            if crate not in affected and deps & affected:
                affected.add(crate)
                changed = True
    return {"full": False, "packages": affected}


def render(result) -> str:
    packages = result["packages"]
    lines = [
        f"rust={'true' if result['full'] or packages else 'false'}",
        f"full={'true' if result['full'] else 'false'}",
        "packages=" + " ".join(f"-p {p}" for p in sorted(packages)),
        f"api={'true' if result['full'] or 'api' in packages else 'false'}",
        f"database={'true' if result['full'] or 'database' in packages else 'false'}",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    parser.add_argument("--paths-file")
    parser.add_argument("--full", action="store_true", help="force the full suite")
    args = parser.parse_args(argv)
    root = pathlib.Path(args.root)
    text = pathlib.Path(args.paths_file).read_text() if args.paths_file else sys.stdin.read()
    result = {"full": True, "packages": set()} if args.full else select(text.splitlines(), dependency_graph(root))
    print(render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
