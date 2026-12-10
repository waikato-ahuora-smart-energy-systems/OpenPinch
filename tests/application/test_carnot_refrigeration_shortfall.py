"""A Carnot refrigeration target says when it serves part of its duty.

A Carnot target serves what its model can reach, which can be part of the
duty asked for. It reported success with no word of the rest.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.resources import read_sample_case

pytestmark = pytest.mark.carnot_lift_unlimited


def test_a_carnot_refrigeration_target_warns_of_cooling_it_does_not_serve():
    problem = PinchProblem(
        json.loads(read_sample_case("basic_pinch.json")), project_name="basic"
    )

    # One evaluation with ambient air off, so the condenser has only the
    # process to reject to: it serves 266.7 kW. (With air on it served
    # 889.1 kW until the condenser's room on air left space for the work,
    # review finding 6; it now serves all 1,000 kW.)
    with pytest.warns(UserWarning, match=r"serves 266\.7 of the 1000 kW"):
        target = problem.target.carnot_refrigeration(
            load_fraction=1.0,
            maximum_restarts=0,
            maximum_evaluations=1,
            options={"HPR_AMBIENT_AIR_ENABLED": False},
        )

    assert target.hpr_load.achieved == pytest.approx(266.73, abs=0.01)
