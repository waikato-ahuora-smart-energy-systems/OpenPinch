"""Choose the tests a change can affect, from a map of what each test file runs.

The map comes from a unit run with the pytest plugin ``record_test_map.py``: for
each source file under ``OpenPinch/``, the test files that ran one of its functions.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

EVERYTHING = ("tests",)
# Files every test depends on without the map seeing it.
GLOBAL_FILES = {"pyproject.toml", "uv.lock", ".python-version", "pytest.ini"}
# Test files that check the repository's own files (docs, scripts, examples,
# workflows, READMEs) as well as package code.
REPOSITORY_CHECKS = ("tests/packaging/", "tests/architecture/")


@dataclass(frozen=True)
class Selection:
    """The test paths to run for a change, sorted.

    ``everything_because`` names the first changed path that the map cannot
    trace; the selection is then the whole suite.
    """

    tests: tuple[str, ...]
    everything_because: str | None = None


def _untraceable(path: str, test_map: Mapping[str, Sequence[str]]) -> bool:
    """Whether a change to ``path`` can affect tests the map does not name."""
    if path in GLOBAL_FILES:
        return True
    name = Path(path).name
    if path.startswith("tests/"):
        # Conftests, helpers, strategies and data are shared by many tests.
        return not (name.startswith("test_") and name.endswith(".py"))
    if path.startswith("OpenPinch/"):
        # Package data, or a source file no test ran (new, renamed, or only
        # run at import, which happens outside any test's context).
        return not name.endswith(".md") and path not in test_map
    return False


def select_tests(
    changed: Iterable[str],
    test_map: Mapping[str, Sequence[str]],
    test_files: Iterable[str],
    test_importers: Mapping[str, Iterable[str]] | None = None,
    test_sources: Mapping[str, str] | None = None,
) -> Selection:
    """Choose the test files a change to the given paths can affect.

    ``test_importers`` maps a test file to the test files that import from it
    (shared helpers): the map sees only package code, so a changed test file
    also selects its importers, and theirs. ``test_sources`` maps a test file
    to its text: a changed Python file outside the package (a script or an
    example) selects the test files that name its module.
    """
    test_files = set(test_files)
    test_importers = test_importers or {}
    test_sources = test_sources or {}
    mapped = {test for tests in test_map.values() for test in tests}
    chosen = test_files - mapped
    walked: set[str] = set()
    for path in changed:
        if _untraceable(path, test_map):
            return Selection(tests=EVERYTHING, everything_because=path)
        if not path.startswith(("OpenPinch/", "tests/")) or (
            path.startswith("OpenPinch/") and path.endswith(".md")
        ):
            # Docs, scripts, examples, workflows and the package READMEs: the
            # map sees none of them, but these checks read them.
            chosen.update(t for t in test_files if t.startswith(REPOSITORY_CHECKS))
            if path.endswith(".py"):
                named = re.compile(rf"\b{re.escape(Path(path).stem)}\b")
                chosen.update(
                    t for t, text in test_sources.items() if named.search(text)
                )
        if path in test_files:
            todo = [path]
            while todo:
                test = todo.pop()
                if test not in walked:
                    walked.add(test)
                    todo.extend(test_importers.get(test, ()))
            chosen.update(walked & test_files)
        # The map can name test files this branch deleted or renamed.
        chosen.update(test_files.intersection(test_map.get(path, ())))
    return Selection(tests=tuple(sorted(chosen)))


def _imported_modules(path: str, tree: ast.Module) -> set[str]:
    """Every module an import in ``tree`` names, at any depth, resolved."""
    package = path.removesuffix(".py").replace("/", ".").rpartition(".")[0]
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.rsplit(".", node.level - 1)[0]
                base = f"{anchor}.{base}" if base else anchor
            modules.add(base)
            # `from tests.analysis import test_pinch` imports a module too.
            modules.update(f"{base}.{alias.name}" for alias in node.names)
    return modules


def find_test_importers(root: Path, test_files: Iterable[str]) -> dict[str, list[str]]:
    """Map each test file to the test files that import from it."""
    test_files = sorted(test_files)
    by_module = {
        path.removesuffix(".py").replace("/", "."): path for path in test_files
    }
    importers: dict[str, set[str]] = defaultdict(set)
    for path in test_files:
        tree = ast.parse((root / path).read_text(), filename=path)
        for module in _imported_modules(path, tree):
            if module in by_module and by_module[module] != path:
                importers[by_module[module]].add(path)
    return {test: sorted(paths) for test, paths in sorted(importers.items())}


def _git_lines(root: Path, *args: str) -> list[str]:
    run = subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )
    return run.stdout.splitlines()


def changed_files(base: str, root: Path) -> list[str]:
    """Paths changed since the merge base with ``base``, working tree included.

    A rename counts as both paths: the tests of the old file and the new one.
    """
    (merge_base,) = _git_lines(root, "merge-base", base, "HEAD")
    changed = _git_lines(root, "diff", "--name-only", "--no-renames", merge_base)
    untracked = _git_lines(root, "ls-files", "--others", "--exclude-standard")
    return sorted(set(changed) | set(untracked))


def build_map(records: Path) -> dict[str, list[str]]:
    """Join the records each test process wrote: source file to test files."""
    tests_by_source: dict[str, set[str]] = defaultdict(set)
    for record in records.glob("record-*.json"):
        for source, tests in json.loads(record.read_text()).items():
            tests_by_source[source].update(tests)
    return {source: sorted(tests) for source, tests in sorted(tests_by_source.items())}


def _test_files(root: Path) -> list[str]:
    return [
        path.relative_to(root).as_posix() for path in root.glob("tests/**/test_*.py")
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="print the test files to run")
    select.add_argument("--map", type=Path, required=True)
    select.add_argument("--base", default="origin/develop")
    select.add_argument("--root", type=Path, default=Path("."))
    build = commands.add_parser("build", help="join a test run's records into the map")
    build.add_argument("--records", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "build":
        # A process that died left its record empty: tests it ran are missing.
        if lost := [
            p for p in args.records.glob("record-*.json") if not p.stat().st_size
        ]:
            names = ", ".join(sorted(path.name for path in lost))
            print(f"No map written: unfinished records {names}", file=sys.stderr)
            return 1
        test_map = build_map(args.records)
        if not test_map:
            print(f"No map written: no test records in {args.records}", file=sys.stderr)
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(test_map, indent=1, sort_keys=True) + "\n")
        return 0
    if not args.map.is_file():
        print(f"Running every test: no test map at {args.map}", file=sys.stderr)
        print("\n".join(EVERYTHING))
        return 0
    root = args.root.resolve()
    test_map = json.loads(args.map.read_text())
    changed = changed_files(args.base, root)
    test_files = _test_files(root)
    importers = find_test_importers(root, test_files)
    sources = {test: (root / test).read_text() for test in test_files}
    selection = select_tests(changed, test_map, test_files, importers, sources)
    if selection.everything_because:
        print(
            f"Running every test: the map cannot trace {selection.everything_because}",
            file=sys.stderr,
        )
    print("\n".join(selection.tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
