"""What steam costs at a level when a turbine makes power from it (row S2.5)."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.power.steam_price import SteamMain, steam_level_price
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import TurbineModel


def _config(enabled=True, **options):
    # Isentropic at 0.75 from the default 90 bar and 450 degC.
    config = Configuration(
        options={
            "POWER_TURBINE_WORK_ENABLED": enabled,
            "POWER_ELE_PRICE": 100.0,
            "POWER_MIN_EFF": 0.75,
            **options,
        }
    )
    config.update_values(POWER_TURB_MODEL=TurbineModel.ISENTROPIC.value)
    return config


@pytest.mark.parametrize(("enabled", "price"), [(True, 28.764), (False, 40.0)])
def test_a_level_costs_its_inlet_steam_less_the_power_made_on_the_way(enabled, price):
    # 1 kWh at 180 degC leaves 0.18726 kWh of work: 1.18726 x 40 - 18.726.
    mains = [SteamMain(temperature=250.0, price=40.0, factor=0.0)]

    assert steam_level_price(180.0, mains, _config(enabled)) == (
        pytest.approx(price, abs=1e-3),
        0.0,
    )


@pytest.mark.parametrize(
    ("low_price", "power", "price"),
    [
        # Low pressure steam at 25 is cheaper than what the turbine leaves.
        (25.0, 100.0, 25.0),
        # Power below the steam's own price does not pay for the turbine.
        (50.0, 30.0, 40.0),
    ],
)
def test_a_level_costs_no_more_than_a_given_main_that_is_hot_enough(
    low_price, power, price
):
    mains = [SteamMain(250.0, 40.0, 0.0), SteamMain(180.0, low_price, 0.0)]

    found, _factor = steam_level_price(180.0, mains, _config(POWER_ELE_PRICE=power))

    assert found == pytest.approx(price)


@pytest.mark.parametrize(
    ("carbon", "answer"),
    # 1.18726 x 0.2 kg of the inlet steam less 0.18726 x 0.4 kg of the grid's.
    # At 50 $/t that adds 8.13 $/MWh, and the clean steam at 29 is the cheaper.
    [(0.0, (28.7646, 0.16255)), (50.0, (29.0, 0.0))],
)
def test_a_levels_carbon_follows_its_steam_and_its_power(carbon, answer):
    mains = [SteamMain(250.0, 40.0, 0.2), SteamMain(180.0, 29.0, 0.0)]
    config = _config(COSTING_CARBON_PRICE=carbon, COSTING_ELE_EMISSION_FACTOR=0.4)

    assert steam_level_price(180.0, mains, config) == pytest.approx(answer, abs=1e-4)


@pytest.mark.parametrize("carbon", [0.0, 200.0])
def test_of_two_mains_as_hot_the_turbine_takes_the_cheaper(carbon):
    # The clean one costs 60 $/MWh, the other 40 and 0.2 kg/kWh: 80 with carbon
    # at 200 $/t. The dearer one set the price, so a main that nobody needs
    # made every level dearer.
    fired, clean = SteamMain(250.0, 40.0, 0.2), SteamMain(250.0, 60.0, 0.0)
    config = _config(COSTING_CARBON_PRICE=carbon)

    found = steam_level_price(180.0, [fired, clean], config)

    cheaper = clean if carbon else fired
    assert found == steam_level_price(180.0, [cheaper], config)


@pytest.mark.parametrize(
    ("mains", "temperature", "price"),
    [
        # Steam at 320 degC condenses at 113 bar, above the inlet's 90: the
        # turbine starts from the 250 degC main's steam, and gives none at 320.
        ({320.0: 60.0, 250.0: 40.0}, 180.0, 28.7646),
        ({320.0: 60.0, 250.0: 40.0}, 320.0, 60.0),
        ({320.0: 60.0}, 180.0, 60.0),
    ],
)
def test_steam_above_the_inlet_pressure_has_no_part_in_the_turbine(
    mains, temperature, price
):
    given = [SteamMain(t, main_price, 0.0) for t, main_price in mains.items()]

    found, _factor = steam_level_price(temperature, given, _config())

    assert found == pytest.approx(price, abs=1e-4)
