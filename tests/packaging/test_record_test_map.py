"""Recording which test files run which source files, for the test map."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

VALUE = "def double(x):\n    return 2 * x\n"
# Runs double(); the import alone runs outside any test.
CALLS_DOUBLE = "from OpenPinch.value import double\n\ndef test_it():\n    double(1)\n"


def project(tmp_path, files):
    """A project with a small OpenPinch package and the given files."""
    # With an __init__.py, the project's packages hide this repository's own.
    empty = ("pytest.ini", "OpenPinch/__init__.py", "tests/__init__.py")
    for path, text in {**dict.fromkeys(empty, ""), **files}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def record(root, *args):
    """Run the project's tests in a pytest of their own, with the plugin.

    The plugin claims a sys.monitoring tool id of its process, so it cannot
    be loaded twice into the pytest that runs these tests.
    """
    command = [sys.executable, "-m", "pytest", "-p", "scripts.record_test_map"]
    # With its COVERAGE_FILE, the inner run would replace the outer one's data.
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}
    return subprocess.run(
        [*command, "--test-map-records=records", *args],
        cwd=root,
        env={**env, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
    )


def records(root):
    """What each process wrote."""
    paths = sorted((root / "records").iterdir())
    return [json.loads(path.read_text()) for path in paths]


def test_a_source_file_whose_function_two_test_files_ran_lists_both(tmp_path):
    root = project(
        tmp_path,
        {
            "OpenPinch/value.py": VALUE,
            "OpenPinch/idle.py": VALUE,
            "tests/test_a.py": "import OpenPinch.idle\n" + CALLS_DOUBLE,
            "tests/test_b.py": CALLS_DOUBLE,
        },
    )

    run = record(root)

    assert run.returncode == 0, run.stdout + run.stderr
    # test_a.py only imports idle.py, while pytest collects.
    assert records(root) == [
        {"OpenPinch/value.py": ["tests/test_a.py", "tests/test_b.py"]}
    ]


def test_a_generator_resumed_under_a_second_test_file_lists_both(tmp_path):
    takes_one = (
        "from tests.shared import NUMBERS\n\ndef test_it():\n    next(NUMBERS)\n"
    )
    root = project(
        tmp_path,
        {
            "OpenPinch/numbers.py": "def count():\n    yield 1\n    yield 2\n",
            "tests/shared.py": (
                "from OpenPinch.numbers import count\n\nNUMBERS = count()\n"
            ),
            "tests/test_a.py": takes_one,
            "tests/test_b.py": takes_one,
        },
    )

    run = record(root)

    assert run.returncode == 0, run.stdout + run.stderr
    assert records(root) == [
        {"OpenPinch/numbers.py": ["tests/test_a.py", "tests/test_b.py"]}
    ]


def test_each_xdist_worker_writes_a_record_and_the_controller_none(tmp_path):
    root = project(
        tmp_path,
        {
            "OpenPinch/value.py": VALUE,
            "tests/test_a.py": CALLS_DOUBLE,
            "tests/test_b.py": CALLS_DOUBLE,
        },
    )

    run = record(root, "-n", "2", "--dist", "loadfile")

    assert run.returncode == 0, run.stdout + run.stderr
    by_worker = sorted(records(root), key=str)
    assert by_worker == [
        {"OpenPinch/value.py": ["tests/test_a.py"]},
        {"OpenPinch/value.py": ["tests/test_b.py"]},
    ]


def test_a_run_replaces_the_records_of_the_run_before(tmp_path):
    # Records of workers that this run does not have would keep the old
    # run's test files in the map.
    root = project(
        tmp_path, {"OpenPinch/value.py": VALUE, "tests/test_a.py": CALLS_DOUBLE}
    )
    (root / "records").mkdir()
    (root / "records/record-gw7.json").write_text(
        '{"OpenPinch/value.py": ["tests/test_removed.py"]}'
    )

    run = record(root)

    assert run.returncode == 0, run.stdout + run.stderr
    assert records(root) == [{"OpenPinch/value.py": ["tests/test_a.py"]}]


def test_a_run_whose_tool_id_is_taken_stops_and_names_the_other_tool(tmp_path):
    root = project(
        tmp_path,
        {
            "conftest.py": 'import sys\n\nsys.monitoring.use_tool_id(4, "other")\n',
            "tests/test_a.py": "def test_it():\n    pass\n",
        },
    )

    run = record(root)

    assert run.returncode == pytest.ExitCode.USAGE_ERROR
    assert "sys.monitoring tool id 4 is taken by other" in run.stderr
    assert "passed" not in run.stdout


def test_the_plugin_needs_a_folder_for_its_records(tmp_path):
    root = project(tmp_path, {"tests/test_a.py": "def test_it():\n    pass\n"})

    run = record(root, "--test-map-records=")

    assert run.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--test-map-records=DIR" in run.stderr


def test_recording_stops_with_the_tests(tmp_path):
    # Package code that runs while Python shuts down would call the recorder
    # after its module is gone.
    root = project(
        tmp_path,
        {
            "OpenPinch/value.py": VALUE,
            "tests/test_a.py": CALLS_DOUBLE,
            "tests/test_b.py": (
                "import atexit\n\nfrom OpenPinch.value import double\n\n"
                "def test_it():\n    atexit.register(double, 1)\n"
            ),
        },
    )

    run = record(root)

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == ""
    assert records(root) == [{"OpenPinch/value.py": ["tests/test_a.py"]}]


def test_coverage_measures_the_same_beside_the_plugin(tmp_path):
    root = project(
        tmp_path,
        {
            "OpenPinch/value.py": (
                "def sign(x):\n    if x < 0:\n        return -1\n"
                "    if x > 0:\n        return 1\n    return 0\n"
            ),
            "tests/test_a.py": (
                "from OpenPinch.value import sign\n\ndef test_it():\n    sign(-1)\n"
            ),
            "tests/test_b.py": (
                "from OpenPinch.value import sign\n\ndef test_it():\n    sign(1)\n"
            ),
        },
    )
    coverage = ("--cov=OpenPinch", "--cov-branch", "--cov-report=json")

    run = record(root, *coverage)

    assert run.returncode == 0, run.stdout + run.stderr
    assert records(root) == [
        {"OpenPinch/value.py": ["tests/test_a.py", "tests/test_b.py"]}
    ]
    report = json.loads((root / "coverage.json").read_text())
    measured = report["files"]["OpenPinch/value.py"]
    assert measured["executed_lines"] == [1, 2, 3, 4, 5]
    assert measured["executed_branches"] == [[2, 3], [2, 4], [4, 5]]


def test_a_worker_that_dies_leaves_its_record_empty(tmp_path):
    root = project(
        tmp_path,
        {
            "OpenPinch/value.py": VALUE,
            "tests/test_a.py": "import os\n\ndef test_it():\n    os._exit(1)\n",
            "tests/test_b.py": CALLS_DOUBLE,
        },
    )

    run = record(root, "-n", "2")

    assert run.returncode != 0
    texts = [path.read_text() for path in (root / "records").iterdir()]
    assert texts.count("") == 1


def test_a_records_folder_that_cannot_be_made_stops_the_run(tmp_path):
    # An error that a worker raises after its last test leaves the exit code
    # at 0, so the folder is made before the first.
    root = project(tmp_path, {"tests/test_a.py": "def test_it():\n    pass\n"})
    (root / "records").write_text("a file, not a folder")

    run = record(root, "-n", "2")

    assert run.returncode != 0
    assert "records" in run.stdout + run.stderr
    assert "passed" not in run.stdout
