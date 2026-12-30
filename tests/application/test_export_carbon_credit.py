"""Exported steam earns a carbon credit (decision 5, adoption plan row 12).

An export is a utility whose price is a credit (negative): a neighbour pays
for the steam raised (user, 2026-12-08). A negative ``emission_factor`` on
its row is the CO2 the neighbour no longer emits per kWh, so the credit
flows wherever the price does: its effective price is its price plus the
carbon price times that factor, and its emissions are negative. A negative
factor on any utility that is not an export in every period is refused.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.problem import PinchProblem
from tests.application.test_net_utility_accounting import (
    _problem,
    _quantity,
    _utility,
)


def _with_export(price, factor):
    source = _problem().to_problem_json()
    export = _utility("LPG", "Cold", 120.0, 120.1, price)
    export["emission_factor"] = _quantity(factor, "kg/kWh")
    source["utilities"].append(export)
    source.setdefault("options", {})["COSTING_CARBON_PRICE"] = 100.0
    return source


def test_a_design_case_drawing_an_export_as_cooling_is_priced_as_its_target():
    # CU at -5 $/MWh and -0.2 kg/kWh with carbon at 100 $/t is worth -25.
    # The drawn factor (-0.2) went in as the cooling water factor, which the
    # configuration refuses below 0, so the design raised.
    from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {"COSTING_CARBON_PRICE": 100.0}
    for utility in source["utilities"]:
        if utility["name"] == "CU":
            utility["price"] = {"value": -5.0, "unit": "$/MWh"}
            utility["emission_factor"] = -0.2
    problem = PinchProblem(source=source, project_name="export")
    machine = {
        "load": {"fraction": 1.0},
        "levels": {"condensers": 1, "evaporators": 1},
        "search": {"restarts": 0, "evaluations": 1},
        "options": {"HPR_MAX_CARNOT_LIFT": None},
    }

    case = heat_pump_design_case(problem, 1.0, **machine)

    offered = problem.target.heat_pump_and_refrigeration("carnot", **machine)
    assert case.target.utility_cost == pytest.approx(offered.utility_cost)


def test_a_negative_factor_on_a_utility_that_is_not_an_export_is_refused():
    with pytest.raises(ValueError, match="LPG.*emission factor"):
        PinchProblem(_with_export(30.0, -0.2))._require_prepared_root_zone()
