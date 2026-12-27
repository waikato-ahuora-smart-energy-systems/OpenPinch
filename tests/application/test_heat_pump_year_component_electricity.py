"""A heat pump's costs hold a process component's electricity in every period.

The compressor of a process vapour recompression runs beside the heat pump.
Its electricity and CO2 were in the yearly costs of a period without a heat
pump load and in no other, so the year mixed two rules, and a shared
machine's own year held none (J2, J8).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.analysis.heat_pumps.test_shared_design_idle_period_utilities import (
    HOURS,
    _two_periods,
)

pytest.importorskip("CoolProp")

QUICK = {
    "condensers": 1,
    "evaporators": 1,
    "maximum_restarts": 0,
    "maximum_evaluations": 20,
}


def _with_component(**options) -> PinchProblem:
    """The two-period case with 100 kW of vapour that a compressor lifts,
    electricity at 0.5 t/MWh and 40 $/t of CO2."""
    source = _two_periods(
        HPR_OBJECTIVE="total_annualised_cost",
        COSTING_ELE_EMISSION_FACTOR=0.5,
        COSTING_CARBON_PRICE=40.0,
        **options,
    ).to_problem_json()
    source["streams"].append(
        {
            "zone": "Site/Unit",
            "name": "Vapour",
            "t_supply": 120.0,
            "t_target": 80.0,
            "p_supply": 101.325,
            "heat_flow": 100.0,
            "dt_cont": 0.0,
            "htc": 1.0,
            "fluid_name": "Air",
            "fluid_phase": "gas",
        }
    )
    problem = PinchProblem(source)
    problem.components.add_process_mvr(
        "Vapour", mvr_stage_t_lift=20.0, liquid_injection=False
    )
    return problem


def test_a_running_periods_costs_hold_the_components_electricity_once():
    problem = _with_component(HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=False)
    target = problem.target.carnot_heat_pump(
        period_id="on", load={"duty": 1000.0}, **QUICK
    )
    # A later call on the same zone charges its targets again.
    problem.target.direct_heat_integration(period_id="on")

    # The utilities, the machine and the component, as utility_cost has them.
    operating = target.utility_cost * HOURS
    assert target.process_component_work_target > 0.0
    assert target.hpr_operating_cost.to("$/y").value == pytest.approx(operating)
    assert target.hpr_total_annualized_cost.to("$/y").value == pytest.approx(
        operating + target.hpr_annualized_capital_cost.to("$/y").value
    )
    assert target.hpr_emissions.to("t/y").value == pytest.approx(
        target.utility_emissions.to("t/y").value
    )


def _year_row(problem):
    year = problem._summary_results(periods="weighted_average")
    return next(row for row in year.targets if row.target_method == "Heat Pump")


def test_a_shared_machines_own_year_is_the_summarys():
    # The electricity in both, over the period without a load too.
    problem = _with_component(HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True)
    problem.target.all_periods.carnot_heat_pump(
        load={"period_loads": {"on": 1000.0, "off": 0.0}}, **QUICK
    )

    zone = problem._period_result_states["on"].root
    (machine,) = (
        target.hpr_details
        for target in zone.targets.values()
        if getattr(target, "hpr_details", None) is not None
    )
    row = _year_row(problem)
    for field in ("hpr_operating_cost", "hpr_total_annualized_cost", "hpr_emissions"):
        assert float(machine.weighted_output[field].value) == pytest.approx(
            getattr(row, field).value
        )


def test_a_shared_machines_periods_add_up_to_its_year():
    # The year held the component's electricity and its periods did not (K2).
    problem = _with_component(HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True)
    target = problem.target.carnot_heat_pump(
        period_id="on",
        load={"period_loads": {"on": 1000.0, "off": 800.0}},
        **QUICK,
    )
    # A later call on the same zone charges its targets again.
    problem.target.direct_heat_integration(period_id="on")

    machine = target.hpr_details
    for field in ("hpr_operating_cost", "hpr_total_annualized_cost", "hpr_emissions"):
        periods = [float(one[field].value) for one in machine.period_outputs.values()]
        year = float(machine.weighted_output[field].value)
        assert sum(periods) / 2 == pytest.approx(year)
        # The reported period's own figures are the target's.
        assert periods[0] == pytest.approx(getattr(target, field).value)
        assert getattr(machine, field).value == pytest.approx(periods[0])


def test_a_year_of_separate_machines_has_the_machines_own_objective():
    # The search never saw the component's electricity, so its objective holds
    # none, as a shared machine's holds none.
    problem = _with_component(HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=False)
    problem.target.all_periods.carnot_heat_pump(
        load={"period_loads": {"on": 1000.0, "off": 0.0}}, **QUICK
    )

    row = _year_row(problem)
    # 100 $/MWh and 40 $/t on 0.5 t/MWh: 120 $/MWh.
    electricity = row.process_component_work_target.value * 0.120 * HOURS
    assert electricity > 0.0
    assert row.hpr_weighted_objective == pytest.approx(
        row.hpr_total_annualized_cost.value - electricity
    )
