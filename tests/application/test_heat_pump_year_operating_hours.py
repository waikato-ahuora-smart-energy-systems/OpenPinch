"""The year of a heat pump's periods is charged at the hours it was solved at."""

from __future__ import annotations

import pytest

from tests.analysis.heat_pumps.test_shared_design_idle_period_utilities import (
    _two_periods,
)


def _year(problem, **arguments):
    """The year row of a Carnot heat pump with a load in "on" alone."""
    problem.target.all_periods.carnot_heat_pump(
        period_loads={"on": 1000.0, "off": 0.0},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=20,
        **arguments,
    )
    year = problem._summary_results(periods="weighted_average")
    return next(row for row in year.targets if row.target_method == "Heat Pump")


def test_a_period_without_load_pays_for_the_hours_of_the_call():
    # The running period's costs were at the call's 4,000 h and the other's
    # at the problem's 8,300 h, 150,500 $/y too much (J7).
    single = {
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": False,
        "HPR_OBJECTIVE": "total_annualised_cost",
    }
    on_the_problem = _year(_two_periods(**single, COSTING_ANNUAL_OP_TIME=4000.0))
    in_the_call = _year(
        _two_periods(**single), options={"COSTING_ANNUAL_OP_TIME": 4000.0}
    )

    assert in_the_call.hpr_operating_cost.value == pytest.approx(
        on_the_problem.hpr_operating_cost.value
    )
