"""The default traversal gives no Total Site target to a process zone with no
child zones (review finding 9): it has nothing to integrate through
utilities, and its row read 0 kW hot and 0 kW cold."""

from pathlib import Path

import OpenPinch
from OpenPinch import PinchProblem

CASES = Path(OpenPinch.__file__).parent / "tutorials" / "sample_cases"


def test_a_process_zone_with_no_child_zones_gets_no_utility_row():
    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))

    problem.target.all_heat_integration()

    rows = problem.summary_frame()
    scopes = rows[rows["Integration Type"] == "Utility"]["Scope"].tolist()
    assert scopes == ["Site"]
