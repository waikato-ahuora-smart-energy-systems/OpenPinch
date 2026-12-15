"""The as-piped heat pump of a network of several periods is one machine.

Its design serves the coolers and heaters of every period, each as it runs
there (``as_piped_period_profiles``), so its streams are known in each
period: the target holds every period's outputs.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.context import ensure_target_results
from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    as_piped_heat_pump,
)
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_as_piped_period_profiles as case,
)

# One evaluation takes the search's starting point as it is.
BUDGET = {"maximum_evaluations": 1}


pytestmark = pytest.mark.carnot_lift_unlimited


def _two_periods_with_cheap_electricity():
    """The two-period case with electricity at 1 $/MWh: a shared Carnot
    design is designed and operated (row 10.5) and is no heat pump unless
    the year costs less with it, which at the case's own prices it does
    not; the shared vector, which never compared, returned one anyway."""
    source = case.two_period_problem().to_problem_json()
    source["options"] = (source.get("options") or {}) | {"COSTING_HPR_ELE_PRICE": 1.0}
    return PinchProblem(source)


def test_the_as_piped_heat_pump_of_two_periods_holds_each_periods_outputs():
    problem = _two_periods_with_cheap_electricity()
    ensure_target_results(problem, {}, None)

    machine = as_piped_heat_pump(problem, case.two_period_network(), args=BUDGET)

    assert set(machine.period_outputs or {}) == set(case.PERIODS)


def test_the_retrofit_heat_pump_targets_of_two_periods_are_their_year():
    # One machine per target over both periods (row 7b): each period is
    # reported, and the year costs each period's at its share.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
        retrofit_heat_pumps,
    )

    problem = _two_periods_with_cheap_electricity()
    ensure_target_results(problem, {}, None)

    targets = retrofit_heat_pumps(problem, case.two_period_network(), args=BUDGET)

    weights = problem.master_zone.weights
    share = {
        period: float(weights[index]) / float(sum(weights))
        for period, index in problem.period_ids.items()
    }
    assert (
        set(targets.periods),
        targets.as_piped.operating_cost_after,
        targets.ideal.operating_cost_before,
    ) == (
        set(case.PERIODS),
        pytest.approx(
            sum(
                share[p] * t.as_piped.operating_cost_after
                for p, t in targets.periods.items()
            )
        ),
        pytest.approx(
            sum(
                share[p] * t.ideal.operating_cost_before
                for p, t in targets.periods.items()
            )
        ),
    )
