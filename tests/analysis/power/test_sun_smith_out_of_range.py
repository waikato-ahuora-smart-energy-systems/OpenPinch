"""Sun and Smith (2015) outside its correlations' range (review finding 5).

The pulp mill's second stage (63.2 to 3.46 bar, 10.79 kg/s) has a slightly
wet back-pressure exit, which switched it to the condensing-turbine
coefficients. At a 3.46 bar exhaust those give -87,970 kW, which the
efficiency floor then silently replaced with a tenth of the isentropic work.
"""

import numpy as np
import pytest

from OpenPinch.analysis.power.steam_turbine import (
    MultiStageSteamTurbine,
    _work_SunModel,
)
from OpenPinch.domain.enums import TurbineModel


def test_a_wet_back_pressure_exit_keeps_its_coefficients_when_the_condensing_ones_do_not_apply():
    work = _work_SunModel(63.203, 3189.3, 3.457, 2731.4, 10.789, 10.789, 625.30, 1.0)

    # The back-pressure coefficients' own prediction: efficiency 0.748.
    assert work == pytest.approx(5043.1, rel=1e-3)


def test_a_stage_held_at_the_efficiency_floor_is_flagged():
    # A 1,000 kW stage is too small for the default correlation, which
    # predicts less than POWER_MIN_EFF of the isentropic work; the floor
    # stands in silently (review findings 5 and 24).
    _work, details = MultiStageSteamTurbine().solve(
        np.array([160.0]),
        np.array([1000.0]),
        mode="above_pinch",
        model=TurbineModel.MEDINA_FLORES.value,
        T_in=450.0,
        P_in=90.0,
    )

    assert details["stages"][0]["isentropic_efficiency"] == 0.1
    assert details["converged"] is False
    assert any("floor" in message for message in details["diagnostics"])


def test_a_turbine_inlet_of_liquid_water_is_flagged():
    # 300 degC at 90 bar is below saturation (303 degC): the "steam" is
    # liquid water, which the solve accepted as a converged target
    # (review finding 24).
    _work, details = MultiStageSteamTurbine().solve(
        np.array([160.0]),
        np.array([20000.0]),
        mode="above_pinch",
        model=TurbineModel.MEDINA_FLORES.value,
        T_in=300.0,
        P_in=90.0,
    )

    assert details["converged"] is False
    assert any("liquid" in message for message in details["diagnostics"])


def test_a_turbine_inlet_at_saturation_is_flagged_not_raised():
    # An inlet exactly at saturation reached the inlet enthalpy lookup first,
    # where CoolProp raises on the phase-ambiguous state (raised by the review
    # of #590). The liquid check now comes before any property lookup.
    from OpenPinch.analysis.thermodynamics.water import Tsat_p

    try:
        _work, details = MultiStageSteamTurbine().solve(
            np.array([160.0]),
            np.array([20000.0]),
            mode="above_pinch",
            model=TurbineModel.MEDINA_FLORES.value,
            T_in=Tsat_p(90.0),
            P_in=90.0,
        )
    except ValueError as error:
        raise AssertionError(f"raised instead of flagging: {error}") from None

    assert details["converged"] is False
    assert any("liquid" in message for message in details["diagnostics"])


def test_a_compressed_liquid_inlet_above_the_critical_pressure_is_flagged():
    # Above the critical pressure but below the critical temperature water is
    # still a compressed liquid: 300 degC at 250 bar gave 1,829 kW as a
    # converged target (raised by the review of #590).
    _work, details = MultiStageSteamTurbine().solve(
        np.array([160.0]),
        np.array([20000.0]),
        mode="above_pinch",
        model=TurbineModel.MEDINA_FLORES.value,
        T_in=300.0,
        P_in=250.0,
    )

    assert details["converged"] is False
    assert any("liquid" in message for message in details["diagnostics"])
