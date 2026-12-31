"""The case a heat pump network was designed on, built from the network.

``heat_pump_network_case`` adds the streams the network's machine carries
to the problem it is given. The network may come back as JSON to a problem
loaded under another project name, whose zones have other addresses.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows.heat_pump_design import (
    heat_pump_design_case,
    heat_pump_network_case,
)
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)
from tests.application.heat_pump_stream_cases import basic_source

pytestmark = pytest.mark.carnot_lift_unlimited


def test_the_streams_join_their_zone_of_a_problem_of_another_name():
    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
    )
    network = HeatExchangerNetwork(heat_pumps=(run.record,))
    other = PinchProblem(source=basic_source(), project_name="other")

    case = heat_pump_network_case(other, network)

    added = {
        record["name"]: record["zone"]
        for record in case.to_problem_json()["streams"]
        if record.get("heat_pump")
    }
    # Each in a unit operation of its own, beside those of Plant (S7.6).
    assert added == {"HP_H1": "other/Plant/O9", "HP_C1": "other/Plant/O8"}


def test_the_case_a_network_was_designed_on_already_holds_its_streams():
    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
    )

    network = HeatExchangerNetwork(heat_pumps=(run.record,))

    assert heat_pump_network_case(run.case, network) is None


def _condenser(values: list[float], **fields) -> dict:
    return {
        "zone": "basic/Plant",
        "name": "HP_H1",
        "t_supply": {"values": [120.0, 110.0], "unit": "degC"},
        "t_target": {"values": [119.99, 109.99], "unit": "degC"},
        "heat_flow": {"values": values, "unit": "kW"},
        "heat_pump": {"machine": "HP", "role": "condenser", "duty": "heat_pump"},
        **fields,
    }


def _machine(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=600.0,
        evaporator_duty=400.0,
        work=150.0,
        cop=3.0,
        electricity_cost=0.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        **fields,
    )


def _in_periods(*ids: str) -> PinchProblem:
    source = basic_source()
    source["options"] = (source.get("options") or {}) | {
        "PROBLEM_PERIOD_IDS": list(ids)
    }
    return PinchProblem(source=source, project_name="basic")


def _added(case: PinchProblem) -> dict:
    (record,) = [
        record
        for record in case.to_problem_json()["streams"]
        if record.get("heat_pump")
    ]
    return record


def test_the_streams_take_the_order_of_the_cases_periods():
    # Designed on (a, b) at 300 kW in a and 600 in b, and put on the case
    # listed as (b, a): the machine gave a's heat in b (review 2026-12-25,
    # D-03: 268,189 $/y was rated at 358,864).
    machine = _machine(period_ids=("a", "b"), streams=(_condenser([300.0, 600.0]),))

    case = heat_pump_network_case(
        _in_periods("b", "a"), HeatExchangerNetwork(heat_pumps=(machine,))
    )

    record = _added(case)
    assert record["heat_flow"]["values"] == [600.0, 300.0]
    assert record["t_supply"]["values"] == [110.0, 120.0]
