"""The carbon price and the utilities' emission factors (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor. The carbon price and every factor default to 0, so results
do not change until a user sets them.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.domain.configuration import Configuration

_BASIC = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def test_a_utility_row_carries_its_own_emission_factor():
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == 0.2


def test_a_utilitys_emission_factor_converts_from_its_unit():
    # As a price does: 200 g/kWh is 0.2 kg/kWh.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = {"value": 200.0, "unit": "g/kWh"}

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == pytest.approx(0.2)


def test_an_empty_emission_factor_takes_the_default():
    # An empty workbook cell reads as a value of None with its unit.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = {"value": None, "unit": "kg/kWh"}
    data.setdefault("options", {})["COSTING_UTILITY_EMISSION_FACTOR"] = 0.05

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == pytest.approx(0.05)


def test_the_carbon_price_and_every_emission_factor_default_to_zero():
    costing = Configuration().costing

    assert (
        costing.carbon_price,
        costing.utility_emission_factor,
        costing.ele_emission_factor,
        costing.hpr_cooling_water_emission_factor,
        costing.hpr_refrigeration_emission_factor,
        costing.orc_cooling_emission_factor,
    ) == (0.0,) * 6
