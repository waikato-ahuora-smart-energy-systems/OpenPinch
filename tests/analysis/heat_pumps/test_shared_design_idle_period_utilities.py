"""The year of a shared heat pump counts every period's utilities.

Review finding V-16: a period with no heat pump load is left out of the
shared design, and its steam and cooling water were left out of the year's
operating cost, emissions and objective too, though every other period's
are counted.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

HOURS = 8300.0


def _two_periods(**options) -> PinchProblem:
    """1000 kW of waste heat at 60 degC and 1000 kW of heating at 90 degC in
    two periods of equal weight; steam at 60 and cooling water at 10 $/MWh,
    so a period without a machine pays 70 $/h."""

    def stream(name, supply, target):
        return {
            "zone": "Site/Unit",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": 1000.0,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": {"value": price, "unit": "$/MWh"},
            # t/MWh; there is no carbon price, so no cost depends on it.
            "emission_factor": 0.2 if kind == "Hot" else 0.0,
            "dt_cont": 5.0,
            "htc": 1.0,
            "heat_flow": None,
        }

    return PinchProblem(
        {
            "streams": [stream("Waste", 60.0, 59.0), stream("Dryer", 90.0, 91.0)],
            "utilities": [
                utility("Steam", "Hot", 260.0, 259.9, 60.0),
                utility("Water", "Cold", 10.0, 10.1, 10.0),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["on", "off"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
                "COSTING_ANNUAL_OP_TIME": HOURS,
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
                **options,
            },
        }
    )


def test_a_shared_heat_pumps_year_pays_for_a_period_without_load():
    target = _two_periods(
        HPR_OBJECTIVE="total_annualised_cost"
    ).target.carnot_heat_pump(
        period_loads={"on": 1000.0, "off": 0.0},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=20,
    )

    details = target.hpr_details
    running = details.period_outputs["on"]["hpr_operating_cost"].to("$/y").value
    year = details.weighted_output["hpr_operating_cost"].to("$/y").value
    assert year == pytest.approx(0.5 * running + 0.5 * 70.0 * HOURS)


def test_a_shared_years_objective_and_total_count_a_period_without_load():
    # The year's total annualised cost is its operation plus its capital, and
    # the objective of that name is that total.
    target = _two_periods(
        HPR_OBJECTIVE="total_annualised_cost"
    ).target.carnot_heat_pump(
        period_loads={"on": 1000.0, "off": 0.0},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=20,
    )

    year = target.hpr_details.weighted_output
    operation, capital, total = (
        year[field].to("$/y").value
        for field in (
            "hpr_operating_cost",
            "hpr_annualized_capital_cost",
            "hpr_total_annualized_cost",
        )
    )
    assert (total, year["obj"], target.hpr_details.obj) == pytest.approx(
        (operation + capital,) * 3
    )


def test_a_shared_years_emissions_count_a_period_without_load():
    # The steam of "off" emits 0.2 t/MWh x 1 MW x 8,300 h = 1,660 t/y.
    target = _two_periods(
        HPR_OBJECTIVE="total_annualised_cost"
    ).target.carnot_heat_pump(
        period_loads={"on": 1000.0, "off": 0.0},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=20,
    )

    details = target.hpr_details
    running = details.period_outputs["on"]["hpr_emissions"].to("t/y").value
    year = details.weighted_output["hpr_emissions"].to("t/y").value
    assert year == pytest.approx(0.5 * running + 0.5 * 1660.0)
