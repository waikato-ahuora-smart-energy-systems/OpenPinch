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


@pytest.mark.parametrize(
    ("refrigeration", "duty"), [(False, 500.0), (True, 350.0)]
)
def test_operating_cost_is_the_networks_over_the_heat_pumps_duty(
    refrigeration, duty
):
    # A heat pump's duty is its condenser's; a refrigerator's, its
    # evaporator's.
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "operating_cost",
        network,
        _record(),
        baseline_operating=400_000.0,
        refrigeration=refrigeration,
    )

    assert value == pytest.approx(300_000.0 / duty)


def test_least_work_is_the_heat_pumps_work_over_its_duty():
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "least_work", network, _record(), baseline_operating=400_000.0
    )

    assert value == pytest.approx(150.0 / 500.0)


def test_heat_pump_networks_rank_on_their_objective_ahead_of_plain_ones():
    # Under "payback" a heat pump network ranks on its payback, a site
    # network's site cost notwithstanding; the networks without a heat pump
    # rank after every heat pump network that saves (row 3, asked
    # 2026-12-15), among themselves on their cost.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        outcome_ranking_key,
    )

    def outcome(task_id, **metrics):
        network = HeatExchangerNetwork(
            total_annual_cost=metrics.pop("cost"), summary_metrics=metrics
        )
        return SimpleNamespace(
            network=network,
            objective_value=network.total_annual_cost,
            task=SimpleNamespace(task_id=task_id),
        )

    outcomes = [
        outcome("plain-dear", cost=200_000.0, ranked_after_heat_pumps=True),
        outcome("plain-cheap", cost=100_000.0, ranked_after_heat_pumps=True),
        outcome(
            "pump-slow",
            cost=300_000.0,
            heat_pump_objective=6.0,
            site_total_annual_cost=250_000.0,
        ),
        outcome("pump-fast", cost=500_000.0, heat_pump_objective=4.0),
    ]

    ranked = sorted(outcomes, key=outcome_ranking_key)

    assert [o.task.task_id for o in ranked] == [
        "pump-fast",
        "pump-slow",
        "plain-cheap",
        "plain-dear",
    ]
