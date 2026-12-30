"""What the exchangers on a machine's own streams cost, beside the machine.

A target counts a heat pump's whole installed capital, its condensers and
evaporators in it. A network pays for those as exchangers of its own, so its
machine records their installed cost apart (user 2026-12-27: "The heat pump
should already include the costs of heat transfer").
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
    network_with_heat_pumps,
)
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)

# 1,000 $ an exchanger and 10 $/m2 of it, installed.
COSTING = SimpleNamespace(
    hx_unit_cost=1000.0,
    hx_area_coeff=10.0,
    hx_area_exp=1.0,
    discount_rate=0.0,
    service_life=2.0,
)


def _machine(name: str) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine=name,
        cycle="Cascade Carnot cycles",
        condenser_duty=300.0,
        evaporator_duty=200.0,
        work=100.0,
        cop=3.0,
        electricity_cost=80_000.0,
        capital_cost=20_000.0,
        annual_capital_cost=10_000.0,
        streams=(
            {"zone": "Site/Plant", "name": f"{name}_H1"},
            {"zone": "Site/Plant", "name": f"{name}_C1"},
        ),
    )


def _network(*matches: tuple[str, str, float]) -> HeatExchangerNetwork:
    """A network of recovery exchangers, each a (hot, cold, m2). A designed
    network's hold no cost of their own."""
    return HeatExchangerNetwork.model_construct(
        utility_cost=0.0,
        total_annual_cost=0.0,
        objective_value=0.0,
        summary_metrics={},
        heat_pumps=(),
        exchangers=tuple(
            SimpleNamespace(
                source_stream=f"Plant.{hot}",
                sink_stream=f"Plant.{cold}",
                area=area,
                capital_cost=None,
            )
            for hot, cold, area in matches
        ),
    )


def test_a_machine_records_the_installed_cost_of_the_exchangers_on_its_streams():
    network = _network(
        ("H1", "C1", 100.0),
        ("H1", "HP_C1", 200.0),
        ("HP_H1", "C1", 700.0),
        # On a stream of the machine at both ends: counted once.
        ("HP_H1", "HP_C1", 100.0),
    )

    (machine,) = network_with_heat_pumps(
        network, (_machine("HP"),), costing=COSTING
    ).heat_pumps

    # Three exchangers of 1,000 m2 in all.
    assert machine.exchanger_capital_cost == pytest.approx(13_000.0)
    assert machine.installed_capital_cost == pytest.approx(33_000.0)
