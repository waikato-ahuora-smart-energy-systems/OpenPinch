"""PinchProblem.compare: labelled results as one table, one row per label."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

# A one-evaluation Carnot search that lifts beyond the 140 K default limit.
pytestmark = pytest.mark.carnot_lift_unlimited


def test_heat_integration_targets_compare_by_utility_and_recovery():
    basic = PinchProblem("basic_pinch.json").target.direct_heat_integration()
    four = PinchProblem(
        "Four-stream-Yee-and-Grossmann-1990-1.json"
    ).target.direct_heat_integration()

    table = PinchProblem.compare({"Basic": basic, "Four stream": four})

    assert list(table.index) == ["Basic", "Four stream"]
    for label, target in (("Basic", basic), ("Four stream", four)):
        row = table.loc[label]
        assert row["hot_utility"] == target.hot_utility_target
        assert row["cold_utility"] == target.cold_utility_target
        assert row["heat_recovery"] == target.heat_recovery_target
        assert row["utility_cost"] == target.utility_cost


def test_a_heat_pump_target_adds_its_summary_values():
    target = PinchProblem("basic_pinch.json").target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=1
    )

    row = PinchProblem.compare({"Carnot": target}).loc["Carnot"]

    summary = target.summary("Carnot")
    for key in ("status", "cycle", "achieved_load", "objective"):
        assert row[key] == summary[key], key
    assert row["hot_utility"] == target.hot_utility_target
    assert "design_vector" not in row.index


def test_a_design_compares_by_its_costs_units_and_utility():
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.domain.enums import HeatExchangerKind

    def exchanger(kind, duty):
        return SimpleNamespace(
            kind=kind, period_states=[SimpleNamespace(duty=duty, active=True)]
        )

    network = SimpleNamespace(
        total_annual_cost=300.0,
        capital_cost=120.0,
        utility_cost=180.0,
        period_ids=("0",),
        source_metadata={},
        exchangers=[
            exchanger(HeatExchangerKind.RECOVERY, 50.0),
            exchanger(HeatExchangerKind.HOT_UTILITY, 20.0),
            exchanger(HeatExchangerKind.COLD_UTILITY, 0.0),
        ],
        total_duty=lambda kind, period_id=None: {
            HeatExchangerKind.HOT_UTILITY: 20.0,
            HeatExchangerKind.COLD_UTILITY: 0.0,
        }[kind],
    )
    design = HeatExchangerNetworkDesignView(SimpleNamespace(network=network))

    row = PinchProblem.compare({"Design": design}).loc["Design"]

    assert row.to_dict() == {
        "total_annual_cost": 300.0,
        "capital_cost": 120.0,
        "utility_cost": 180.0,
        "units": 2,
        "hot_utility": 20.0,
        "cold_utility": 0.0,
    }
