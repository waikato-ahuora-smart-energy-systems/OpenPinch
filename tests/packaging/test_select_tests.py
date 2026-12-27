"""Choosing the tests a change can affect, from a map of what each test file runs."""

import json
import subprocess

import pytest

from scripts.select_tests import (
    Selection,
    build_map,
    changed_files,
    find_test_importers,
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


def test_the_map_joins_the_records_of_every_test_process(tmp_path):
    # Two pytest-xdist workers each ran a part of the tests of test_pinch.py.
    workers = {
        "record-gw0.json": {
            "OpenPinch/domain/value.py": [
                "tests/analysis/test_pinch.py",
                "tests/domain/test_value.py",
            ],
        },
        "record-gw1.json": {
            "OpenPinch/analysis/targeting/direct.py": ["tests/analysis/test_pinch.py"],
            "OpenPinch/domain/value.py": [
                "tests/analysis/test_hen.py",
                "tests/analysis/test_pinch.py",
            ],
        },
    }
    for name, ran in workers.items():
        (tmp_path / name).write_text(json.dumps(ran))

    assert build_map(tmp_path) == {
        "OpenPinch/analysis/targeting/direct.py": ["tests/analysis/test_pinch.py"],
        "OpenPinch/domain/value.py": [
            "tests/analysis/test_hen.py",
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


def test_a_pytest_configuration_change_runs_every_test():
    # pytest.ini sets markers, options and warning filters for every test.
    selection = select_tests(["pytest.ini"], MAP, TEST_FILES)

    assert selection == Selection(tests=("tests",), everything_because="pytest.ini")


def test_a_repository_file_change_selects_the_packaging_and_architecture_checks():
    # These checks read docs, scripts and examples as files, but they also run
    # some package code, so the map has seen them and names them under it.
    test_map = {
        "OpenPinch/domain/value.py": [
            "tests/analysis/test_pinch.py",
            "tests/architecture/test_dependency_rules.py",
            "tests/packaging/test_docs_consistency.py",
        ]
    }
    test_files = [*TEST_FILES, *test_map["OpenPinch/domain/value.py"][1:]]

    selection = select_tests(
        ["docs/guides/heat-pump-workflows.rst"], test_map, test_files
    )

    assert selection == Selection(
        tests=(
            "tests/analysis/test_hen.py",
            "tests/architecture/test_dependency_rules.py",
            "tests/packaging/test_docs_consistency.py",
            "tests/packaging/test_package_readmes.py",
        )
    )


def test_a_package_readme_change_selects_the_packaging_checks():
    test_map = {
        "OpenPinch/domain/value.py": ["tests/packaging/test_docs_consistency.py"]
    }
    test_files = [*TEST_FILES, "tests/packaging/test_docs_consistency.py"]

    selection = select_tests(["OpenPinch/analysis/README.md"], test_map, test_files)

    assert "tests/packaging/test_docs_consistency.py" in selection.tests


def test_a_script_change_selects_the_test_files_that_name_it():
    # A test outside the packaging checks can load a script by its path.
    bench = "tests/analysis/test_benchmark.py"
    sources = {bench: 'SCRIPT = ROOT / "scripts" / "benchmark_performance.py"\n'}
    test_map = {"OpenPinch/domain/value.py": [bench]}

    selection = select_tests(
        ["scripts/benchmark_performance.py"],
        test_map,
        [*TEST_FILES, bench],
        test_sources=sources,
    )

    assert bench in selection.tests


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
    records = tmp_path / "records"
    records.mkdir()
    (records / "record-main.json").write_text(
        '{"OpenPinch/domain/value.py": ["tests/domain/test_value.py"]}'
    )
    output = tmp_path / "test-map.json"

    code = main(["build", "--records", str(records), "--output", str(output)])

    assert code == 0
    assert json.loads(output.read_text()) == {
        "OpenPinch/domain/value.py": ["tests/domain/test_value.py"]
    }


@pytest.mark.parametrize("files", [None, {}, {"record-main.json": "{}"}])
def test_build_without_records_fails_and_writes_no_map(tmp_path, capsys, files):
    # An empty map would look like a map: every later pull request would run
    # the whole suite, and nothing would say why.
    records = tmp_path / "records"
    if files is not None:
        records.mkdir()
        for name, text in files.items():
            (records / name).write_text(text)
    output = tmp_path / "test-map.json"

    code = main(["build", "--records", str(records), "--output", str(output)])

    assert code == 1
    assert str(records) in capsys.readouterr().err
    assert not output.exists()


def test_build_refuses_a_record_that_was_begun_and_never_filled(tmp_path, capsys):
    # A process that died leaves its record empty. A map without it would let
    # a later change skip tests that only that process had seen run.
    (tmp_path / "record-gw0.json").write_text("")
    (tmp_path / "record-gw1.json").write_text('{"OpenPinch/a.py": ["tests/test_a.py"]}')
    output = tmp_path / "test-map.json"

    code = main(["build", "--records", str(tmp_path), "--output", str(output)])

    assert code == 1
    assert "record-gw0.json" in capsys.readouterr().err
    assert not output.exists()


def test_a_test_file_the_branch_deleted_is_not_selected_from_the_map():
    # The map still names test_hen.py, which this branch removed.
    remaining = [path for path in TEST_FILES if path != "tests/analysis/test_hen.py"]

    selection = select_tests(["OpenPinch/domain/value.py"], MAP, remaining)

    assert selection.tests == (
        "tests/analysis/test_pinch.py",
        "tests/packaging/test_package_readmes.py",
    )


def test_build_creates_the_output_directory(tmp_path):
    # reports/ is ignored by git, so a fresh checkout has no such folder.
    (tmp_path / "record-main.json").write_text(
        '{"OpenPinch/domain/value.py": ["tests/domain/test_value.py"]}'
    )
    output = tmp_path / "reports" / "test-map.json"

    main(["build", "--records", str(tmp_path), "--output", str(output)])

    assert output.is_file()


def test_a_changed_test_file_also_selects_the_test_files_that_import_it():
    # test_site imports a helper from test_hen, and test_report one from
    # test_site; the map knows only the package code each test ran.
    test_map = {
        **MAP,
        "OpenPinch/presentation/report.py": [
            "tests/application/test_site.py",
            "tests/presentation/test_report.py",
        ],
    }
    test_files = [
        *TEST_FILES,
        "tests/application/test_site.py",
        "tests/presentation/test_report.py",
    ]
    importers = {
        "tests/analysis/test_hen.py": ["tests/application/test_site.py"],
        "tests/application/test_site.py": ["tests/presentation/test_report.py"],
    }

    selection = select_tests(
        ["tests/analysis/test_hen.py"], test_map, test_files, importers
    )

    assert selection.tests == (
        "tests/analysis/test_hen.py",
        "tests/application/test_site.py",
        "tests/packaging/test_package_readmes.py",
        "tests/presentation/test_report.py",
    )


def test_an_unmapped_test_file_still_selects_the_test_files_that_import_it():
    # test_package_readmes always runs; test_pinch imports a helper from it.
    importers = {
        "tests/packaging/test_package_readmes.py": ["tests/analysis/test_pinch.py"]
    }

    selection = select_tests(
        ["tests/packaging/test_package_readmes.py"], MAP, TEST_FILES, importers
    )

    assert selection.tests == (
        "tests/analysis/test_pinch.py",
        "tests/packaging/test_package_readmes.py",
    )


def test_find_test_importers_reads_every_kind_of_import_between_test_files(tmp_path):
    files = {
        "tests/analysis/test_hen.py": "def helper():\n    pass\n",
        "tests/analysis/test_pinch.py": "from .test_hen import helper\n",
        "tests/application/test_site.py": (
            "def test_site():\n    from tests.analysis.test_hen import helper\n"
        ),
        "tests/application/test_report.py": "from tests.analysis import test_pinch\n",
        "tests/application/test_other.py": "import tests.application.test_site\n",
        "tests/domain/test_value.py": "from OpenPinch.domain import value\n",
    }
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)

    assert find_test_importers(tmp_path, sorted(files)) == {
        "tests/analysis/test_hen.py": [
            "tests/analysis/test_pinch.py",
            "tests/application/test_site.py",
        ],
        "tests/analysis/test_pinch.py": ["tests/application/test_report.py"],
        "tests/application/test_site.py": ["tests/application/test_other.py"],
    }


def test_select_adds_the_test_files_that_name_a_changed_script(tmp_path, capsys):
    repo = repository(tmp_path)
    git(repo, "switch", "-q", "develop")
    (repo / "tests/analysis/test_hen.py").write_text(
        'SCRIPT = "scripts/benchmark_performance.py"\n'
    )
    git(repo, "commit", "-q", "-am", "test_hen loads a script")
    git(repo, "switch", "-q", "feature")
    git(repo, "merge", "-q", "develop")
    (repo / "scripts").mkdir()
    (repo / "scripts/benchmark_performance.py").write_text("x = 1\n")

    main(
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

    assert capsys.readouterr().out.splitlines() == ["tests/analysis/test_hen.py"]


def test_select_adds_the_test_files_that_import_a_changed_test(tmp_path, capsys):
    repo = repository(tmp_path)
    # The import is already on develop; the branch changes only test_pinch.
    git(repo, "switch", "-q", "develop")
    (repo / "tests/analysis/test_hen.py").write_text(
        "from tests.analysis.test_pinch import helper\n"
    )
    git(repo, "commit", "-q", "-am", "test_hen shares a helper")
    git(repo, "switch", "-q", "feature")
    git(repo, "merge", "-q", "develop")
    (repo / "tests/analysis/test_pinch.py").write_text("def helper():\n    pass\n")

    main(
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

    assert capsys.readouterr().out.splitlines() == [
        "tests/analysis/test_hen.py",
        "tests/analysis/test_pinch.py",
    ]
