"""A design's heat pump networks are ranked on HPR_OBJECTIVE.

Decision 3 of 2026-12-15 and Q2 of the adoption work plan: total annual
cost ranks on the network's total annual cost; "operating_cost" on the
network's operating cost over the heat pump's duty; "least_work" on its
work over its duty; "payback" on its record capital over the network's
annual saving against the network without a heat pump.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_design import network_objective
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)


def _record(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine="HP",
        cycle="vapour_compression",
        condenser_duty=500.0,
        evaporator_duty=350.0,
        work=150.0,
        cop=500.0 / 150.0,
        electricity_cost=120_000.0,
        capital_cost=400_000.0,
        annual_capital_cost=40_000.0,
    ).model_copy(update=fields)


def test_payback_is_the_machines_capital_over_the_networks_saving():
    # The network runs at 300,000 $/y against 400,000 without a heat pump:
    # 400,000 $ of machine pays back in 4 years.
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "payback", network, _record(), baseline_operating=400_000.0
    )

    assert value == pytest.approx(4.0)
