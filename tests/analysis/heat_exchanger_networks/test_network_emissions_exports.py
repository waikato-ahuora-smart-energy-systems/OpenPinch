"""A network's emissions sit beside its cost in every synthesis export
(adoption plan row 14b, gap 18)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.reporting import exports
from OpenPinch.analysis.heat_exchanger_networks.reporting.emissions import (
    NetworkEmissions,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

# Each utility's factor (kg/kWh), and 1000 h a year: 150 kW of LPS heating
# at 0.2 kg/kWh emits 30 t/y.
_EMISSIONS = NetworkEmissions(
    emission_factors={"Hot Utility.LPS": (0.2,)}, annual_op_time=1000.0
)


def _network() -> HeatExchangerNetwork:
    structure = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=[("C1", "Hot Utility.LPS")], coolers=[]
    )
    (heater,) = structure.exchangers
    state = heater.period_states[0].model_copy(update={"duty": 150.0, "active": True})
    return structure.model_copy(
        update={"exchangers": (heater.model_copy(update={"period_states": (state,)}),)}
    )


def test_a_zones_network_emissions_take_its_utilities_factors_and_hours():
    from OpenPinch import PinchProblem

    source = PinchProblem("basic_pinch.json").to_problem_json()
    for utility in source["utilities"]:
        utility["emission_factor"] = 0.2
    source.setdefault("options", {})["COSTING_ANNUAL_OP_TIME"] = 1000.0
    problem = PinchProblem(source=source, project_name="emissions")
    problem.target.direct_heat_integration()

    emissions = NetworkEmissions.of_zone(problem.master_zone)

    assert (dict(emissions.emission_factors), emissions.annual_op_time) == (
        {"Hot Utility.HU": (0.2,), "Cold Utility.CU": (0.2,)},
        1000.0,
    )


def test_the_run_summary_reports_the_accepted_networks_emissions():
    design = SimpleNamespace(
        run_id="run",
        task_id="task",
        network=_network(),
        ranked_networks=(),
        objective_values={"utility_cost": 10.0},
    )

    row = exports._run_summary_row(
        design, problem_id=None, workspace_variant=None, emissions=_EMISSIONS
    )

    assert row.get("utility_emissions") == pytest.approx(30.0)
