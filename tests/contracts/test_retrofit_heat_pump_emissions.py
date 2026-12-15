"""A retrofit heat pump target's emissions beside its operating costs
(adoption plan row 14, gap 18)."""

from __future__ import annotations

import pytest

from OpenPinch.contracts.synthesis.retrofit import RetrofitHeatPumpTarget


def _target(**factors) -> RetrofitHeatPumpTarget:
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
        **factors,
    )


def test_the_emissions_after_relieve_what_the_machine_relieves_and_add_its_work():
    # Over 1000 h: 2000 kW at 0.25 and 1700 kW at 0.02 kg/kWh before, 534
    # t/y; after, the 1000 kW delivered relieves LPS at 0.2, the 800 kW
    # absorbed relieves CW at 0.01, and the 200 kW of work adds 0.4.
    target = _target(
        hot_emission_factor=0.25,
        cold_emission_factor=0.02,
        relieved_heat_emission_factor=0.2,
        relieved_cooling_emission_factor=0.01,
        electricity_emission_factor=0.4,
        annual_op_time=1000.0,
    )

    assert (target.emissions_before, target.emissions_after) == pytest.approx(
        (534.0, 534.0 - 200.0 - 8.0 + 80.0)
    )


def test_the_targets_table_lists_each_targets_emissions_before_and_after():
    from OpenPinch.contracts.synthesis.retrofit import RetrofitHeatPumpTargets

    target = _target(hot_emission_factor=0.25, annual_op_time=1000.0)
    targets = RetrofitHeatPumpTargets(ideal=target, as_piped=target)

    frame = targets.frame()

    assert frame["emissions_before"].tolist() == [target.emissions_before] * 2
    assert frame["emissions_after"].tolist() == [target.emissions_after] * 2
