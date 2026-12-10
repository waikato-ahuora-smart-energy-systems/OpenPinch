"""Core formulas on default paths, pinned to values worked by hand.

By mutation, an entropic mean replaced by the arithmetic mean (a Carnot
COP of 4.62 read as 3.00), an exergetic temperature that ignores its
reference or reads 2 % high, and turbine models with a coefficient ten
times low, a sign flipped or their efficiency ignored each passed every
related test, up to 1,157 of them (review finding 69,
G-CI/mutation/summary.tsv). Each test here fails against its mutant.
"""

from __future__ import annotations

import pytest


def test_the_entropic_mean_temperature_is_heat_over_entropy():
    # 100 kW at 400 K and 100 kW at 300 K: 200 / (100/400 + 100/300)
    # = 342.857 K; the arithmetic mean is 350 K (mutant M24).
    from OpenPinch.analysis.heat_pumps.common.shared import (
        compute_entropic_mean_temperature,
    )

    T_m = compute_entropic_mean_temperature(
        [400.0, 300.0], [100.0, 100.0], input_T_units="K"
    )

    assert T_m == pytest.approx(342.857142857, rel=1e-9)


def test_the_exergetic_temperature_takes_its_reference():
    # 200 degC against 25 degC: T0 (x - 1 - ln x) with x = 473.15 / 298.15
    # gives 37.310 K; a 15 degC reference gives 42.097 K (mutant M12), and
    # the formula 2 % high 38.056 K (M13).
    from OpenPinch.analysis.exergy.service import compute_exergetic_temperature

    assert compute_exergetic_temperature(200.0, T_ref_in_C=25.0) == pytest.approx(
        37.3096349171, rel=1e-9
    )


def test_a_streams_entropic_mean_is_its_log_mean_in_kelvin():
    # 200 to 100 degC: (473.15 - 373.15) / ln(473.15 / 373.15) K = 148.023
    # degC; the log 1 % high reads 143.853 degC (mutant M33).
    from OpenPinch.domain.stream import Stream

    stream = Stream(
        name="H1",
        supply_temperature=200.0,
        target_temperature=100.0,
        heat_flow=100.0,
    )

    assert float(stream.entropic_mean_temperature.to("degC").value) == pytest.approx(
        148.0232567047, rel=1e-9
    )


def _stage_work(model, **overrides):
    from OpenPinch.analysis.power.steam_turbine import _predict_stage_work

    # 10 kg/s of 40 bar steam at 3,200 kJ/kg to 5 bar, 500 kJ/kg isentropic
    # drop, the turbine sized for 20 kg/s, its saturation at 2,700 kJ/kg.
    stage = {
        "model": model.value,
        "pressure_in": 40.0,
        "enthalpy_in": 3200.0,
        "pressure_out": 5.0,
        "saturation_enthalpy": 2700.0,
        "mass_flow": 10.0,
        "mass_flow_max": 20.0,
        "dh_isentropic": 500.0,
        "mech_eff": 1.0,
        "min_eff": 0.75,
    }
    return _predict_stage_work(**(stage | overrides))


def test_each_turbine_model_gives_its_correlations_work():
    from OpenPinch.domain.enums import TurbineModel

    # Fixed isentropic: 10 x 500 x 0.75 = 3,750 kW; ideal work 5,000 kW
    # (mutant M10).
    assert _stage_work(TurbineModel.ISENTROPIC) == pytest.approx(3750.0, rel=1e-12)
    # Medina-Flores: A0 = 185.4 + 43.3 x 4 = 358.6, b0 = 1.2057 + 0.0075 x 4
    # = 1.2357, (10 x 500 - 358.6) / 1.2357 = 3,756.09 kW; a coefficient of
    # 4.33 gives 3,882.2 kW (M11).
    assert _stage_work(TurbineModel.MEDINA_FLORES) == pytest.approx(
        3756.0896657765, rel=1e-9
    )
    # Sun and Smith, back pressure: A0 = 1.1993645, b0 = 619.26088, c0 =
    # 0.19156555; W_int = c0/A0 (20 x 500 - b0) = 1,498.32 kW, n = (1 + c0)/A0
    # (500 - b0/20) = 465.987, so 10 n - W_int = 3,161.55 kW; the outlet,
    # 2,883.8 kJ/kg, stays above saturation. The intercept's sign flipped
    # in n gives 3,776.8 kW (M25).
    assert _stage_work(TurbineModel.SUN_SMITH) == pytest.approx(
        3161.5545924463, rel=1e-9
    )
