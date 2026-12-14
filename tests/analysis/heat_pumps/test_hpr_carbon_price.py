"""The carbon price in heat pump targeting (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; heat pump prices are ratios to electricity, so electricity
takes its effective price and each ratio becomes an effective price over it.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
from OpenPinch.domain.configuration import Configuration


def _target_inputs(options, **kwargs):
    return hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options=options),
        **kwargs,
    )


def test_heat_pump_electricity_takes_its_carbon_cost():
    # 100 $/MWh + 50 $/t x 0.4 kg/kWh.
    args = _target_inputs(
        {"COSTING_CARBON_PRICE": 50.0, "COSTING_ELE_EMISSION_FACTOR": 0.4}
    )

    assert args.ele_price == 120.0


def test_cooling_water_is_priced_with_its_carbon_against_electricity():
    # Cooling water at 0.025 x 100 = 2.5 $/MWh plus 50 x 0.1 = 7.5 $/MWh,
    # over electricity's 100 + 50 x 0.4 = 120 $/MWh.
    args = _target_inputs(
        {
            "COSTING_CARBON_PRICE": 50.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
            "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": 0.1,
        }
    )

    assert args.cooling_water_to_power_ratio == pytest.approx(7.5 / 120.0)


def test_default_refrigeration_is_priced_with_its_own_carbon():
    # Its electricity per kW removed, at 100 $/MWh, plus 50 x 0.3 $/MWh, over
    # electricity's 120 $/MWh.
    base = _target_inputs({}).refrigeration_to_power_ratio
    args = _target_inputs(
        {
            "COSTING_CARBON_PRICE": 50.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
            "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": 0.3,
        }
    )

    assert args.refrigeration_to_power_ratio == pytest.approx(
        (base * 100.0 + 50.0 * 0.3) / 120.0
    )
