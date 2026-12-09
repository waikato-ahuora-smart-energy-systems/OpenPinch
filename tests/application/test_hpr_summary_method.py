"""A heat pump target's headline results from the target itself.

Wave 11 (user, 2026-12-10): summaries are methods on the results. The
tutorials imported ``hpr_summary`` from an internal module.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = pytest.mark.carnot_lift_unlimited

BASIC_PINCH = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def test_a_heat_pump_target_summarises_itself():
    target = PinchProblem(BASIC_PINCH, project_name="summary").target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=1
    )

    summary = target.summary("first start")

    assert summary["name"] == "first start"
    assert summary["status"] == "feasible"
    assert summary["cycle"] == target.hpr_cycle
    assert summary["objective"] == pytest.approx(float(target.hpr_details.obj))
    assert summary["achieved_load"] == pytest.approx(float(target.hpr_load.achieved))
