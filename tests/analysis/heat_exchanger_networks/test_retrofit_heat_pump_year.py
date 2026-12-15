"""A retrofit heat pump of several periods reports its year.

Adoption row 7b (user, 2026-12-16): ``retrofit_heat_pumps`` reports each
target as one machine shared by every period, a row per period and the
year's at the period weights on top.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.contracts.synthesis.retrofit import RetrofitHeatPumpTarget


def _target(hot, delivered, price, relieved, factor) -> RetrofitHeatPumpTarget:
    return RetrofitHeatPumpTarget(
        hot_utility_before=hot,
        cold_utility_before=500.0,
        heat_delivered=delivered,
        process_heat_absorbed=0.8 * delivered,
        ambient_heat=0.0,
        work=0.2 * delivered,
        cop=5.0,
        condensing_temperatures=(116.0,),
        condenser_duties=(delivered,),
        evaporating_temperatures=(30.0,),
        evaporator_duties=(0.8 * delivered,),
        hot_utility_price=price,
        cold_utility_price=20.0,
        electricity_price=400.0 + price,
        relieved_heat_price=relieved,
        hot_emission_factor=factor,
        relieved_heat_emission_factor=factor / 2.0,
        electricity_emission_factor=0.4,
        annual_op_time=8000.0,
    )


def test_the_year_costs_and_emits_each_periods_at_its_share():
    # A quarter of the year on cheap steam and three quarters on dear: the
    # year's costs and emissions, before and after, are each period's at
    # its share.
    periods = {
        "summer": _target(1000.0, 400.0, 100.0, 80.0, 0.2),
        "winter": _target(3000.0, 900.0, 300.0, None, 0.3),
    }
    weights = {"summer": 0.25, "winter": 0.75}

    year = heat_pump_targets._year(periods, weights)

    def shared(name):
        return sum(weights[p] * getattr(target, name) for p, target in periods.items())

    names = (
        "operating_cost_before",
        "operating_cost_after",
        "emissions_before",
        "emissions_after",
    )
    assert [getattr(year, name) for name in names] == pytest.approx(
        [shared(name) for name in names]
    )
