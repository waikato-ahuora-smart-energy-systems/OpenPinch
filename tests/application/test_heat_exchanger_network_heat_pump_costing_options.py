"""A design's costing options price its heat pumps too.

``options`` of ``heat_exchanger_network`` set the prices and the
annualisation a design costs its networks with, for that call alone. The
heat pump's electricity and compressor are part of the same total, so
they take the same values: an electricity price given for the call, not
the one stored on the problem.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from tests.application.heat_pump_stream_cases import basic_source


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = [
    pytest.mark.carnot_lift_unlimited,
    pytest.mark.synthesis,
    pytest.mark.skipif(not _highs_available(), reason="needs highspy"),
]


def test_an_electricity_price_given_for_the_call_prices_the_heat_pump():
    design = PinchProblem(
        source=basic_source(), project_name="basic"
    ).design.heat_exchanger_network(
        heat_pump={
            "levels": {"condensers": 1, "evaporators": 1},
            "search": {"restarts": 0, "evaluations": 1},
        },
        heat_pump_cost=200.0,
        # The problem stores 100 $/MWh and 8300 h.
        options={"COSTING_HPR_ELE_PRICE": 50.0, "COSTING_ANNUAL_OP_TIME": 8000.0},
        width=0,
        depth=0,
        max_parallel=1,
    )

    machine = next(
        outcome.network.heat_pumps[0]
        for outcome in design.top(1000)
        if outcome.network.heat_pumps
    )
    assert machine.electricity_cost == pytest.approx(machine.work * 50.0 * 8.0)


def test_an_electricity_price_in_the_heat_pumps_options_prices_its_record():
    # Given with the heat pump, over the call's: it was ignored, and the
    # machine kept the problem's 100 $/MWh.
    design = PinchProblem(
        source=basic_source(), project_name="basic"
    ).design.heat_exchanger_network(
        heat_pump={
            "levels": {"condensers": 1, "evaporators": 1},
            "search": {"restarts": 0, "evaluations": 1},
            "options": {"COSTING_HPR_ELE_PRICE": 50.0},
        },
        heat_pump_cost=200.0,
        options={"COSTING_HPR_ELE_PRICE": 80.0, "COSTING_ANNUAL_OP_TIME": 8000.0},
        width=0,
        depth=0,
        max_parallel=1,
    )

    machine = next(
        outcome.network.heat_pumps[0]
        for outcome in design.top(1000)
        if outcome.network.heat_pumps
    )
    assert machine.electricity_cost == pytest.approx(machine.work * 50.0 * 8.0)


def test_a_designs_provenance_names_the_settings_its_heat_pump_ran_with():
    # The budget and the price given with the heat pump win over the call's;
    # the provenance named the call's budget. The networks' own price stays.
    design = PinchProblem(
        source=basic_source(), project_name="basic"
    ).design.heat_exchanger_network(
        heat_pump={
            "levels": {"condensers": 1, "evaporators": 1},
            "search": {"restarts": 0, "evaluations": 1},
            "options": {"HPR_CAPITAL_BUDGET": 5e4, "COSTING_HPR_ELE_PRICE": 50.0},
        },
        heat_pump_cost=200.0,
        options={"HPR_CAPITAL_BUDGET": 1e5, "COSTING_HPR_ELE_PRICE": 80.0},
        width=0,
        depth=0,
        max_parallel=1,
    )

    settings = design.result.provenance.effective_settings
    assert settings["HPR_CAPITAL_BUDGET"] == 5e4
    assert settings["COSTING_HPR_ELE_PRICE"] == 80.0
    assert settings["HEAT_PUMP_OPTIONS"] == {
        "HPR_CAPITAL_BUDGET": 5e4,
        "COSTING_HPR_ELE_PRICE": 50.0,
    }
