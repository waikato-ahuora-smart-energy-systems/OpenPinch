"""A site with its utility heat pump's zones targets as the heat pump did.

The site imports 800 kW of MPS and dumps 1000 kW of LPS. With the heat
pump's two zones in the case, total site targeting of the case alone
gives the hot and cold utility the heat pump target left. All the cooling
left is on the target's cold utilities: outside air serves the machine, not
the site beside it.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows.case_derivation import (
    _require_heat_pump_site_target,
)
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.analysis.heat_pumps.two_level_site import (
    SITE_HOT_UTILITY,
    two_level_site,
    two_level_site_source,
    utility_heat_pump_target,
)


def test_the_site_target_of_the_case_is_the_heat_pump_targets_net_utility():
    problem = two_level_site()
    target = utility_heat_pump_target(problem)
    assert target.hot_utility_target < 1.0 < SITE_HOT_UTILITY

    case = problem.with_heat_pump_streams(target)
    site = case.target.total_site_heat_integration()

    assert site.hot_utility_target == pytest.approx(target.hot_utility_target, abs=1e-6)
    assert target.cold_utility_target > 1.0
    assert site.cold_utility_target == pytest.approx(
        target.cold_utility_target, abs=1e-6
    )


def test_the_case_of_a_design_is_checked_at_the_options_of_its_call():
    """Process A is cooled to 50 degC, with cooling water for 50 kW of it: the
    default cooler takes the rest, at the price of the call."""
    source = two_level_site_source()
    source["streams"][0]["t_target"]["value"] = 50.0
    source["streams"][0]["heat_flow"]["value"] = 2500.0
    source["utilities"][-1]["maximum_heat_flow"] = {"value": 50.0, "unit": "kW"}
    lift = {"HPR_MAX_CARNOT_LIFT": None}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        heat_pump_design_case(
            PinchProblem(source),
            1.0,
            placement="utility",
            load={"fraction": 0.5},
            levels={"condensers": 1, "evaporators": 1},
            search={"restarts": 0, "evaluations": 1},
            options=lift | {"COSTING_UTILITY_PRICE": 90.0},
        )

    said = [str(w.message) for w in caught if "CU carries" in str(w.message)]
    assert said and all("at 90 $/MWh" in message for message in said)


def test_a_site_case_that_differs_by_a_ten_thousandth_of_the_duty_is_refused():
    """What a 0.01 K level gains when one of its ends moves by the 1e-6 K of the
    problem table's grid is an error of the target, not a tolerance."""
    problem = two_level_site()
    target = utility_heat_pump_target(problem)
    case = problem.with_heat_pump_streams(target)
    credited = 1e-4 * float(target.hpr_details.Q_cond[0])
    assert credited > 0.01

    left_too_little = target.model_copy(
        update={"cold_utility_target": float(target.cold_utility_target) - credited}
    )

    with pytest.raises(ValueError, match="cannot exchange with the heat pump"):
        _require_heat_pump_site_target(case, left_too_little)
