"""A shared multiperiod design reports its load and residual like one period.

Review finding 75 (G-HPT-11): a target designed once for every period had
no ``hpr_load`` or ``hpr_residual``, though the guide says to read
``hpr_load`` for the available, selected and achieved service. Without it
the unserved-cooling warning cannot fire for a shared refrigeration design.
The records are the reporting period's, as the target's other fields are.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = [pytest.mark.heat_at_electricity_price, pytest.mark.carnot_lift_unlimited]


def test_a_shared_design_reports_the_reporting_periods_load_and_residual():
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    target = problem.target.carnot_heat_pump(
        period_id="base",
        options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    assert target.hpr_load is not None
    assert target.hpr_load.selected == pytest.approx(
        0.25 * target.hpr_load.available, rel=1e-9
    )
    assert target.hpr_residual.period_id == "base"
    # The load asked for in every period, which a network starts from.
    asked = target.hpr_details.asked_loads
    assert len(asked) == len(problem.period_ids)
    assert target.hpr_load.selected == pytest.approx(
        asked[list(problem.period_ids).index("base")], rel=1e-9
    )
