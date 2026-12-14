"""The carbon price in ORC targeting (decided 2026-12-14).

Electricity an ORC generates displaces grid electricity, so it is credited
at its effective price: COSTING_ORC_ELE_PRICE plus the carbon price times
COSTING_ELE_EMISSION_FACTOR. Its cooling costs COSTING_ORC_COOLING_PRICE
plus the carbon price times COSTING_ORC_COOLING_EMISSION_FACTOR.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.orc.service import orc_target_inputs
from OpenPinch.domain.configuration import Configuration


def test_an_orcs_power_is_worth_more_with_the_carbon_price():
    # 100 $/MWh and 0.4 kg/kWh at 100 $/t: 140 $/MWh.
    config = Configuration(
        options={
            "COSTING_ORC_ELE_PRICE": 100.0,
            "COSTING_CARBON_PRICE": 100.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
        }
    )

    assert orc_target_inputs(config).ele_price == pytest.approx(140.0)


def test_an_orcs_cooling_costs_its_carbon():
    # 2.5 $/MWh and 0.01 kg/kWh at 100 $/t: 3.5 $/MWh.
    config = Configuration(
        options={
            "COSTING_ORC_COOLING_PRICE": 2.5,
            "COSTING_CARBON_PRICE": 100.0,
            "COSTING_ORC_COOLING_EMISSION_FACTOR": 0.01,
        }
    )

    assert orc_target_inputs(config).cooling_price == pytest.approx(3.5)
