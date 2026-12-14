"""A retrofit with a heat pump picks its designs on HPR_OBJECTIVE.

Adoption row 5 (decision 3 of 2026-12-15): each number of steps keeps the
design best on the objective, the search's moves still made on net annual
benefit (as Q3 keeps a free heat pump's). "auto" and total annual cost keep
the best net annual benefit; "payback" takes a design's own payback, its
capital over its savings against the existing network; "operating_cost" its
utility cost (the machine's electricity included) over the heat pump's
condenser duty; "least_work" the machine's work over that duty.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_retrofit import retrofit_objective
from OpenPinch.contracts.synthesis.retrofit import HeatExchangerNetworkRetrofitDesign
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)


def _machine(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=500.0,
        evaporator_duty=350.0,
        work=150.0,
        cop=500.0 / 150.0,
        electricity_cost=120_000.0,
        capital_cost=400_000.0,
        annual_capital_cost=40_000.0,
    ).model_copy(update=fields)


def _design(*, utility, savings, capital, machine=None):
    annualised = 0.1 * capital
    return HeatExchangerNetworkRetrofitDesign(
        network=HeatExchangerNetwork(
            heat_pumps=() if machine is None else (machine,)
        ),
        hot_utility=0.0,
        cold_utility=0.0,
        utility_cost=utility,
        annual_savings=savings,
        capital_cost=capital,
        annualised_capital_cost=annualised,
        net_annual_benefit=savings - annualised,
        payback_years=capital / savings if savings > 0.0 else None,
    )


@pytest.mark.parametrize(
    ("objective", "value"),
    [
        ("payback", 600_000.0 / 200_000.0),
        ("operating_cost", 300_000.0 / 500.0),
        ("least_work", 150.0 / 500.0),
    ],
)
def test_a_heat_pump_retrofit_design_is_scored_on_the_objective(objective, value):
    design = _design(
        utility=300_000.0, savings=200_000.0, capital=600_000.0, machine=_machine()
    )

    assert retrofit_objective(objective, design) == pytest.approx(value)
