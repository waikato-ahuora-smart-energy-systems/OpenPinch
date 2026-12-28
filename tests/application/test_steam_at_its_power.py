"""A case with a turbine pays for steam what its power leaves of it (row S2.5)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.power.steam_price import SteamMain, steam_level_price
from OpenPinch.application.workflows.residual_utility import create_hpr_residual_case


def _stream(name, supply, target, heat, zone="P"):
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, side, supply, target, price, **more):
    return {
        "name": name,
        "type": side,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": 0.0,
        "dt_cont": 5.0,
        "htc": 1.0,
        "price": price,
        **more,
    }


_HP = _utility("HP", "Hot", 250.0, 249.9, 40.0)
_LP = _utility("LP", "Hot", 180.0, 179.9, 40.0)
_WATER = _utility("CW", "Cold", 20.0, 25.0, 5.0)


def _case(streams, utilities, **options):
    options = {"POWER_TURBINE_WORK_ENABLED": True, **options}
    return PinchProblem(
        {"streams": streams, "utilities": utilities, "options": options}
    )


def _prices(problem):
    return {
        u.name: pytest.approx(float(u.price.value), abs=1e-9)
        for u in problem.master_zone.hot_utilities
    }


@pytest.mark.parametrize("enabled", [True, False])
def test_only_steam_is_priced_at_its_power_and_only_with_a_turbine(enabled):
    # A hot water loop and hot oil keep the prices that they are given.
    water = _utility("Loop", "Hot", 95.0, 75.0, 20.0)
    oil = _utility("Oil", "Hot", 390.0, 370.0, 70.0)

    problem = _case(
        [_stream("C", 20.0, 350.0, 1000.0)],
        [_HP, _LP, water, oil, _WATER],
        POWER_TURBINE_WORK_ENABLED=enabled,
    )

    mains = [SteamMain(249.9, 40.0, 0.0), SteamMain(179.9, 40.0, 0.0)]
    config = problem.master_zone.config
    high, low = (steam_level_price(main.temperature, mains, config) for main in mains)
    assert _prices(problem) == {"HP": high[0], "LP": low[0], "Loop": 20.0, "Oil": 70.0}
    assert (low[0] < high[0] < 40.0) is enabled


@pytest.mark.parametrize("heat", [1e3, 1e4, 1e5])
def test_steam_has_one_price_whatever_the_case_draws_of_it(heat):
    # The default model, Medina-Flores, makes 0.021, 0.144 and 0.192 kWh of
    # power per kWh of heat at 1, 10 and 100 MW, as it has a no-load loss. The
    # price takes one more kWh, 0.198: 1.198 x 40 - 19.8 at 180 degC.
    steam = _utility("Steam", "Hot", 180.5, 180.0, 40.0)

    problem = _case([_stream("C", 20.0, 150.0, heat)], [steam, _WATER])
    target = problem.target.direct_heat_integration()

    drawn = next(u for u in target.hot_utilities if u.name == "Steam")
    assert float(drawn.heat_flow.value) == pytest.approx(heat)
    assert float(drawn.price.value) == pytest.approx(28.129, abs=1e-3)


def test_hot_oil_keeps_the_price_of_each_of_its_segments():
    parts = [
        {"t_supply": 390.0, "t_target": 350.0, "heat_flow": 5.0, "price": 90.0},
        {"t_supply": 350.0, "t_target": 300.0, "heat_flow": 95.0, "price": 60.0},
    ]
    oil = {"name": "Oil", "type": "Hot", "dt_cont": 5.0, "htc": 1.0, "segments": parts}

    problem = _case([_stream("C", 20.0, 330.0, 1000.0)], [oil, _HP, _WATER])

    held = next(u for u in problem.master_zone.hot_utilities if u.name == "Oil")
    assert [float(part.price.value) for part in held.segments] == [90.0, 60.0]


def _cogeneration(enabled):
    mains = [main | {"emission_factor": 0.2} for main in (_HP, _LP)]
    problem = _case(
        [_stream("C", 20.0, 240.0, 40000.0)],
        [*mains, _WATER],
        POWER_TURBINE_WORK_ENABLED=enabled,
        COSTING_CARBON_PRICE=50.0,
        COSTING_ELE_EMISSION_FACTOR=0.4,
    )
    target = problem.target.cogeneration()
    return (
        float(target.utility_cost),
        float(target.utility_emissions.value),
        float(target.power_value_change.value),
        float(target.power_emissions_change.value),
    )


def test_a_cogeneration_target_counts_the_power_of_its_turbine_once():
    # It earns the power itself, so its steam is billed at the inlet's price.
    assert _cogeneration(enabled=True) == pytest.approx(_cogeneration(enabled=False))


def test_a_residual_case_does_not_take_the_power_off_a_second_time():
    # Preparing the residual case prices its steam again, from what was given.
    superheat = {"t_supply": 300.0, "t_target": 250.0, "heat_flow": 5.0}
    condensing = {"t_supply": 250.0, "t_target": 249.9, "heat_flow": 95.0}
    main = {
        key: value
        for key, value in _HP.items()
        if key not in ("t_supply", "t_target", "heat_flow")
    }
    problem = _case(
        [_stream("C", 20.0, 240.0, 3000.0), _stream("H", 120.0, 50.0, 1000.0)],
        [main | {"segments": [superheat, condensing]}, _LP, _WATER],
        # So cheap that any machine pays, wherever a short search stops.
        COSTING_HPR_ELE_PRICE=5.0,
    )
    machine = problem.target.carnot_heat_pump(
        load_fraction=0.3, maximum_evaluations=20, maximum_restarts=0
    )

    residual = create_hpr_residual_case(problem, base_target=machine)

    prices, given = (
        [
            float(part.price.value)
            for u in sorted(case.master_zone.hot_utilities, key=lambda u: u.name)
            for part in u.segments or (u,)
        ]
        for case in (residual, problem)
    )
    assert prices == pytest.approx(given)
