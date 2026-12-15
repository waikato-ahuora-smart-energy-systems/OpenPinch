"""The targets of a shared retrofit heat pump over several periods hold
each period's, and their table lists the year's then each period's
(adoption row 7b, user 2026-12-16)."""

from __future__ import annotations

from OpenPinch.contracts.synthesis.retrofit import (
    RetrofitHeatPumpPeriodTargets,
    RetrofitHeatPumpTarget,
    RetrofitHeatPumpTargets,
)


def _target() -> RetrofitHeatPumpTarget:
    return RetrofitHeatPumpTarget(
        hot_utility_before=2000.0,
        cold_utility_before=1700.0,
        heat_delivered=1000.0,
        process_heat_absorbed=800.0,
        ambient_heat=0.0,
        work=200.0,
        cop=5.0,
        condensing_temperatures=(116.0,),
        condenser_duties=(1000.0,),
        evaporating_temperatures=(30.0,),
        evaporator_duties=(800.0,),
        hot_utility_price=200.0,
        cold_utility_price=50.0,
        electricity_price=800.0,
    )


def test_the_table_lists_the_year_then_each_period():
    pair = {"ideal": _target(), "as_piped": _target()}
    targets = RetrofitHeatPumpTargets(
        **pair,
        periods={
            "summer": RetrofitHeatPumpPeriodTargets(**pair),
            "winter": RetrofitHeatPumpPeriodTargets(**pair),
        },
    )

    frame = targets.frame()

    assert list(zip(frame["period"], frame["target"], strict=True)) == [
        ("year", "ideal"),
        ("year", "as_piped"),
        ("summer", "ideal"),
        ("summer", "as_piped"),
        ("winter", "ideal"),
        ("winter", "as_piped"),
    ]
