"""A heat pump case with no network is designed again with the machine
trimmed.

A heat pump target sets its condenser and evaporator levels against the
grand composite curve, and a level that condenses or evaporates over
0.01 K can then sit on the case's pinch, closing a pocket of the curve to
within a watt. On ``basic_pinch`` with a full-load Carnot heat pump at
steam 30 $/MWh both pinch design sides had no solution at any stage count;
with the machine at 0.9999 of its size each solves. A case with no network
is designed once more with every condenser and evaporator stream trimmed by
``HEAT_PUMP_TRIM``.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.application.workflows import heat_pump_design
from tests.application.heat_pump_stream_cases import basic_source
from tests.application.test_heat_pump_stream_case_air_source import _short_of_heat

pytestmark = pytest.mark.carnot_lift_unlimited


def _run():
    problem = PinchProblem(source=basic_source(), project_name="basic")
    return heat_pump_design.heat_pump_design_case(
        problem,
        1.0,
        cycle="carnot",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        cost_per_kw=200.0,
    )


def _machine_flows(case) -> dict[str, float]:
    return {
        record["name"]: record["heat_flow"]["value"]
        for record in case.to_problem_json()["streams"]
        if (record.get("heat_pump") or {}).get("role") in ("condenser", "evaporator")
    }


def test_a_case_with_no_network_is_designed_again_with_the_machine_trimmed():
    run = _run()
    full = _machine_flows(run.case)
    designed = []

    def design(case, multiplier):
        designed.append(_machine_flows(case))
        if len(designed) == 1:
            raise WorkflowContractError("no successful task outcomes")
        return "view"

    trimmed, view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    assert view == "view"
    scale = 1.0 - heat_pump_design.HEAT_PUMP_TRIM
    assert designed[1] == pytest.approx(
        {name: flow * scale for name, flow in full.items()}
    )
    assert _machine_flows(trimmed.case) == designed[1]


def test_another_machines_streams_are_not_trimmed():
    run = _run()
    # A machine the problem already holds, under another name.
    source = run.case.to_problem_json()
    held = [
        record
        | {
            "name": f"Old_{record['name']}",
            "heat_pump": {**record["heat_pump"], "machine": "Old"},
        }
        for record in source["streams"]
        if (record.get("heat_pump") or {}).get("machine") == "HP"
    ]
    source["streams"].extend(held)
    run = replace(run, case=type(run.case)(source, project_name="basic"))
    held_flows = {
        name: flow for name, flow in _machine_flows(run.case).items() if "Old_" in name
    }

    def design(case, multiplier):
        if case is run.case:
            raise WorkflowContractError("no successful task outcomes")
        return "view"

    trimmed, _view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    flows = _machine_flows(trimmed.case)
    assert {name: flows[name] for name in held_flows} == held_flows


def test_the_air_an_evaporator_draws_on_is_trimmed_with_it():
    # The air may only heat evaporators: at its full duty it would hold more
    # heat than a trimmed evaporator takes.
    run = heat_pump_design.heat_pump_design_case(
        _short_of_heat(),
        1.0,
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
    )

    def air(case):
        (record,) = [
            record
            for record in case.to_problem_json()["streams"]
            if (record.get("heat_pump") or {}).get("role") == "ambient_source"
        ]
        return record["heat_flow"]["value"]

    def design(case, multiplier):
        if case is run.case:
            raise WorkflowContractError("no successful task outcomes")
        return "view"

    trimmed, _view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    scale = 1.0 - heat_pump_design.HEAT_PUMP_TRIM
    assert air(trimmed.case) == pytest.approx(air(run.case) * scale, rel=1e-12)


def test_the_heat_a_trimmed_machine_rejects_to_air_is_trimmed_with_it():
    # The air is a stream of the machine: at 0.9 of its size 180 kW go to it.
    from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump

    problem = PinchProblem(source=basic_source(), project_name="basic")
    record = NetworkHeatPump(
        machine="R1",
        cycle="carnot",
        condenser_duty=200.0,
        evaporator_duty=150.0,
        work=50.0,
        cop=3.0,
        electricity_cost=0.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        rejected_heat=200.0,
        rejected_by_period=(200.0,),
        rejected_heat_cost=33_200.0,
    )
    run = heat_pump_design.HeatPumpDesignCase(1.0, None, problem, record)

    trimmed = heat_pump_design._trimmed(run, 0.9).record

    assert trimmed.rejected_heat == pytest.approx(180.0)
    assert trimmed.rejected_by_period == pytest.approx((180.0,))
    assert trimmed.rejected_heat_cost == pytest.approx(29_880.0)


def test_a_machine_trimmed_by_the_period_does_its_part_in_each():
    # A refrigerator grows only in the periods it left cooling in: here by a
    # tenth in the second, so 110 kW of work there and 100 in the first.
    from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump

    problem = PinchProblem(source=basic_source(), project_name="basic")
    record = NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=400.0,
        evaporator_duty=300.0,
        work=100.0,
        cop=4.0,
        electricity_cost=0.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        period_ids=("a", "b"),
        work_by_period=(100.0, 100.0),
        duty_by_period=(400.0, 400.0),
    )
    run = heat_pump_design.HeatPumpDesignCase(1.0, None, problem, record)

    grown = heat_pump_design._trimmed(run, (1.0, 1.1))

    assert grown.record.work_by_period == pytest.approx((100.0, 110.0))
    assert grown.record.duty_by_period == pytest.approx((400.0, 440.0))


def test_the_trimmed_machine_is_recorded_and_priced_at_its_trimmed_size():
    run = _run()

    def design(case, multiplier):
        if case is run.case:
            raise WorkflowContractError("no successful task outcomes")
        return "view"

    trimmed, _view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    scale = 1.0 - heat_pump_design.HEAT_PUMP_TRIM
    for field in (
        "condenser_duty",
        "evaporator_duty",
        "work",
        "electricity_cost",
        "capital_cost",
        "annual_capital_cost",
    ):
        assert getattr(trimmed.record, field) == pytest.approx(
            getattr(run.record, field) * scale, rel=1e-12
        ), field
    assert trimmed.record.cop == run.record.cop
    assert {s["name"]: s["heat_flow"]["value"] for s in trimmed.record.streams} == (
        _machine_flows(trimmed.case)
    )
