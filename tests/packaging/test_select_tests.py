"""Choosing the tests a change can affect, from a per-test coverage map."""

import json
import subprocess

import pytest
from coverage import CoverageData

from scripts.select_tests import (
    Selection,
    build_map,
    changed_files,
    main,
    select_tests,
)

MAP = {
    "OpenPinch/analysis/targeting/direct.py": ["tests/analysis/test_pinch.py"],
    "OpenPinch/analysis/heat_exchanger_networks/service.py": [
        "tests/analysis/test_hen.py"
    ],
    "OpenPinch/domain/value.py": [
        "tests/analysis/test_hen.py",
        "tests/analysis/test_pinch.py",
    ],
}
TEST_FILES = [
    "tests/analysis/test_hen.py",
    "tests/analysis/test_pinch.py",
    # Runs no package code (it reads READMEs as text), so the map never sees it.
    "tests/packaging/test_package_readmes.py",
]


def record(tmp_path, runs):
    """Write a coverage file where each test context ran the given source files."""
    data = CoverageData(basename=str(tmp_path / ".coverage"))
    for context, sources in runs.items():
        data.set_context(context)
        data.add_lines({str(tmp_path / source): [1] for source in sources})
    data.write()
    return tmp_path / ".coverage"


def test_the_map_lists_the_test_files_that_ran_each_source_file(tmp_path):
    coverage_file = record(
        tmp_path,
        {
            "tests/domain/test_value.py::test_units|run": ["OpenPinch/domain/value.py"],
            "tests/domain/test_value.py::test_sum|setup": ["OpenPinch/domain/value.py"],
            "tests/analysis/test_pinch.py::test_target|run": [
                "OpenPinch/domain/value.py",
                "OpenPinch/analysis/targeting/direct.py",
            ],
            # Imports at collection time run outside any test.
            "": ["OpenPinch/analysis/heat_pumps/service.py"],
        },
    )

    assert build_map(coverage_file, tmp_path) == {
        "OpenPinch/analysis/targeting/direct.py": ["tests/analysis/test_pinch.py"],
        "OpenPinch/domain/value.py": [
            "tests/analysis/test_pinch.py",
            "tests/domain/test_value.py",
        ],
    }


def test_a_changed_source_file_selects_the_tests_that_ran_it_and_the_unmapped_tests():
    selection = select_tests(
        ["OpenPinch/analysis/targeting/direct.py"], MAP, TEST_FILES
    )

    assert selection == Selection(
        tests=(
            "tests/analysis/test_pinch.py",
            "tests/packaging/test_package_readmes.py",
        )
    )


def test_a_changed_test_file_selects_itself_unless_it_was_deleted():
    selection = select_tests(
        ["tests/analysis/test_hen.py", "tests/analysis/test_removed.py"],
        MAP,
        TEST_FILES,
    )

    assert selection.tests == (
        "tests/analysis/test_hen.py",
        "tests/packaging/test_package_readmes.py",
    )


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "tests/conftest.py",
        "tests/analysis/heat_exchanger_networks/conftest.py",
        "tests/support/paths.py",
        "tests/application/heat_pump_stream_cases.py",
        "tests/fixtures/openhens/case.json",
        "OpenPinch/tutorials/sample_cases/basic_pinch.json",
        # A source file no test ran: new, renamed, or only run at import.
        "OpenPinch/domain/new_module.py",
    ],
)
def test_a_change_the_map_cannot_trace_runs_every_test(path):
    selection = select_tests(["OpenPinch/domain/value.py", path], MAP, TEST_FILES)

    assert selection == Selection(tests=("tests",), everything_because=path)


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_changed_files_cover_commits_since_the_base_and_the_working_tree(tmp_path):
    git(tmp_path, "init", "-q", "-b", "develop")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "CI")
    for name in ("kept.py", "moved.py", "edited.py", "later.py"):
        (tmp_path / name).write_text(f"{name}\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "switch", "-q", "-c", "feature")
    git(tmp_path, "mv", "moved.py", "renamed.py")
    git(tmp_path, "commit", "-q", "-m", "rename")
    git(tmp_path, "switch", "-q", "develop")
    (tmp_path / "later.py").write_text("changed on develop after the branch\n")
    git(tmp_path, "commit", "-q", "-am", "develop moves on")
    git(tmp_path, "switch", "-q", "feature")
    (tmp_path / "edited.py").write_text("uncommitted\n")
    (tmp_path / "untracked.py").write_text("new\n")

    assert changed_files("develop", tmp_path) == [
        "edited.py",
        "moved.py",
        "renamed.py",
        "untracked.py",
    ]


def repository(tmp_path):
    """A repository on a branch off develop, with two test files and a map."""
    git(tmp_path, "init", "-q", "-b", "develop")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "CI")
    for path in (
        "OpenPinch/analysis/targeting/direct.py",
        "OpenPinch/analysis/heat_exchanger_networks/service.py",
        "tests/analysis/test_pinch.py",
        "tests/analysis/test_hen.py",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "switch", "-q", "-c", "feature")
    (tmp_path / "test-map.json").write_text(json.dumps(MAP))
    return tmp_path


def test_select_prints_the_chosen_test_files(tmp_path, capsys):
    repo = repository(tmp_path)
    (repo / "OpenPinch/analysis/targeting/direct.py").write_text("x = 1\n")

    code = main(
        [
            "select",
            "--map",
            str(repo / "test-map.json"),
            "--base",
            "develop",
            "--root",
            str(repo),
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.splitlines() == ["tests/analysis/test_pinch.py"]


def test_select_without_a_map_runs_every_test_and_says_why(tmp_path, capsys):
    repo = repository(tmp_path)

    code = main(
        [
            "select",
            "--map",
            str(repo / "missing.json"),
            "--base",
            "develop",
            "--root",
            str(repo),
        ]
    )

    out, err = capsys.readouterr()
    assert code == 0
    assert out.splitlines() == ["tests"]
    assert "missing.json" in err


def test_build_writes_the_map_as_sorted_json(tmp_path):
    coverage_file = record(
        tmp_path,
        {"tests/domain/test_value.py::test_units|run": ["OpenPinch/domain/value.py"]},
    )
    output = tmp_path / "test-map.json"

    code = main(
        [
            "build",
            "--coverage-file",
            str(coverage_file),
            "--output",
            str(output),
            "--root",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert json.loads(output.read_text()) == {
        "OpenPinch/domain/value.py": ["tests/domain/test_value.py"]
    }
