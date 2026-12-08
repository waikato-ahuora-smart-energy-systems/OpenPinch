"""Which heat pump and refrigeration targets become streams of a case.

A heat pump on the process is added to a process zone and one on the
utility system as zones of its own (``test_utility_heat_pump_zones.py``).
A refrigerator on the process is added to a process zone, its streams
marked with its duty (row 10.9, ``test_refrigeration_stream_case.py``);
one on the utility system is still refused.

Until utility heat pumps were built as zones, this file held their
refusal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import OpenPinch
from OpenPinch import PinchProblem

BASIC_PINCH = (
    Path(OpenPinch.__file__).parent / "tutorials/sample_cases/basic_pinch.json"
)


pytestmark = pytest.mark.carnot_lift_unlimited


def test_a_refrigeration_target_on_the_utility_system_is_refused():
    problem = PinchProblem(
        source=json.loads(BASIC_PINCH.read_text(encoding="utf-8")),
        project_name="basic",
    )
    # A small search, as ``full_load_target`` takes: the refusal does not
    # depend on how good the target is.
    target = problem.target.carnot_refrigeration(
        load_fraction=1.0,
        maximum_restarts=0,
        maximum_evaluations=1,
        is_utility_refrigeration=True,
    )

    with pytest.raises(ValueError, match="takes a heat pump target.*Indirect Refr"):
        problem.with_heat_pump_streams(target)
