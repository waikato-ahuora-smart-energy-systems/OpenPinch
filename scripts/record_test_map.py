"""Pytest plugin: record which test files run which source files.

Load it with ``-p scripts.record_test_map --test-map-records=DIR``. Each process
that runs tests writes one JSON file into DIR: for each source file under
``OpenPinch/``, the test files that started at least one of its functions. The
file stays empty when the process dies first.
``scripts/select_tests.py build`` joins the files into the test map.

A ``sys.monitoring`` tool reports the first start of each function and then
switches that function off, so code runs at its own speed. All are switched on
again when the next test file starts. Code run while pytest collects (imports)
belongs to no test and is not recorded.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from collections.abc import Generator
from pathlib import Path
from types import CodeType

import pytest

PACKAGE = "OpenPinch"
# sys.monitoring leaves 3 and 4 to tools without an id of their own; coverage
# uses 1.
TOOL_ID = 4
# A generator made under one test file can run on under another.
EVENTS = (sys.monitoring.events.PY_START, sys.monitoring.events.PY_RESUME)


class Recorder:
    """The source files each test file ran in this process."""

    def __init__(self, root: Path, record: Path) -> None:
        self.package = os.path.join(root, PACKAGE, "")
        self.root = root
        self.record = record
        self.tests_by_source: dict[str, set[str]] = defaultdict(set)
        self.test_file: str | None = None

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Generator[None, bool, bool]:
        test_file = item.nodeid.split("::", 1)[0]
        if test_file != self.test_file:
            self.test_file = test_file
            sys.monitoring.set_events(TOOL_ID, sum(EVENTS))
            sys.monitoring.restart_events()
        return (yield)

    def started(self, code: CodeType, _offset: int) -> object:
        """Note the first start of a function under this test file."""
        if code.co_filename.startswith(self.package):
            source = Path(code.co_filename).relative_to(self.root).as_posix()
            self.tests_by_source[source].add(self.test_file)
        return sys.monitoring.DISABLE

    def pytest_sessionfinish(self) -> None:
        # Package code can still run while Python shuts down.
        sys.monitoring.set_events(TOOL_ID, 0)
        tests_by_source = {
            source: sorted(tests)
            for source, tests in sorted(self.tests_by_source.items())
        }
        self.record.write_text(json.dumps(tests_by_source, indent=1) + "\n")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--test-map-records",
        metavar="DIR",
        help="folder for the record of which test files ran which source files",
    )


def pytest_configure(config: pytest.Config) -> None:
    if not (folder := config.getoption("--test-map-records")):
        raise pytest.UsageError("record_test_map needs --test-map-records=DIR")
    directory = Path(folder).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    if not hasattr(config, "workerinput"):
        # The xdist controller gets here before it starts its workers.
        for stale in directory.glob("record-*.json"):
            stale.unlink()
        if config.getoption("dist", "no") != "no":
            # The controller runs no tests itself.
            return
    worker = getattr(config, "workerinput", {}).get("workerid", "main")
    recorder = Recorder(config.rootpath, directory / f"record-{worker}.json")
    if taken_by := sys.monitoring.get_tool(TOOL_ID):
        raise pytest.UsageError(
            f"sys.monitoring tool id {TOOL_ID} is taken by {taken_by}: "
            "no test map can be recorded"
        )
    sys.monitoring.use_tool_id(TOOL_ID, "record_test_map")
    # Empty until the tests end, so the record of a process that died shows.
    recorder.record.touch()
    for event in EVENTS:
        sys.monitoring.register_callback(TOOL_ID, event, recorder.started)
    config.pluginmanager.register(recorder, "test-map-recorder")
