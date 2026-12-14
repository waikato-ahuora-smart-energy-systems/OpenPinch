"""Heat pump emissions, reported in t CO2/y (decided 2026-12-14)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.domain.value import Value


def test_the_hot_utilitys_emission_factor_is_weighted_by_its_duty():
    # 30 kW at 0.2 kg/kWh and 10 kW at 0: 0.15 kg/kWh drawn.
    from OpenPinch.analysis.heat_pumps.common.prices import drawn_emission_factor

    utilities = [
        SimpleNamespace(
            price=Value(100.0, "$/MWh"),
            heat_flow=Value(30.0, "kW"),
            emission_factor=0.2,
        ),
        SimpleNamespace(
            price=Value(80.0, "$/MWh"),
            heat_flow=Value(10.0, "kW"),
            emission_factor=0.0,
        ),
    ]

    assert drawn_emission_factor(utilities) == pytest.approx(0.15)


def test_target_inputs_carry_every_utilitys_emission_factor():
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
    from OpenPinch.domain.configuration import Configuration

    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(
            options={
                "COSTING_ELE_EMISSION_FACTOR": 0.4,
                "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": 0.01,
                "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": 0.3,
            }
        ),
        heat_emission_factor=0.2,
    )

    assert (
        args.heat_emission_factor,
        args.ele_emission_factor,
        args.cooling_water_emission_factor,
        args.refrigeration_emission_factor,
    ) == (0.2, 0.4, 0.01, 0.3)
