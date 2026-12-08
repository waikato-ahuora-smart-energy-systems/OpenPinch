"""Regression tests for heat exchanger eq utility helpers."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import OpenPinch.analysis.heat_transfer as hx
from OpenPinch.analysis.heat_transfer import *
from OpenPinch.domain.enums import HeatExchangerTypes as HX

"""Test cases for the find_LMTD function."""


def test_lmtd_typical_counterflow():
    """Basic counter-current case with distinct ΔT1 and ΔT2."""
    T_hot_in, T_hot_out = 150, 50
    T_cold_in, T_cold_out = 30, 80
    result = compute_LMTD_from_ts(T_hot_in, T_hot_out, T_cold_in, T_cold_out)
    dT1 = T_hot_in - T_cold_out
    dT2 = T_hot_out - T_cold_in
    expected = (dT1 - dT2) / math.log(dT1 / dT2)
    assert math.isclose(result, expected, rel_tol=1e-6)


def test_lmtd_equal_temperature_difference_returns_deltaT():
    """Return arithmetic mean if ΔT1 == ΔT2."""
    T_hot_in = 100
    T_hot_out = 80
    T_cold_in = 40
    T_cold_out = 60
    result = compute_LMTD_from_ts(T_hot_in, T_hot_out, T_cold_in, T_cold_out)
    expected = 40  # ΔT1 = ΔT2 = 40
    assert math.isclose(result, expected, rel_tol=1e-6)


def test_lmtd_one_deltaT_zero_returns_half_sum():
    """If one ΔT is zero, fall back to arithmetic mean."""
    T_hot_in, T_hot_out = 150, 50
    T_cold_in, T_cold_out = 30, 30
    result = compute_LMTD_from_ts(
        T_hot_in, T_hot_out, T_cold_in, T_cold_out
    )  # Cold fluid at constant temperature (phase change)
    dT1 = T_hot_in - T_cold_out
    dT2 = T_hot_out - T_cold_in
    expected = (dT1 - dT2) / math.log(dT1 / dT2)
    assert math.isclose(result, expected, rel_tol=1e-6)


def test_lmtd_negative_temperature_difference_raises_error():
    """Raise error if either ΔT1 or ΔT2 < 0."""
    with pytest.raises(ValueError, match="must heat up"):
        compute_LMTD_from_ts(100, 80, 90, 70)  # cold fluid cooling


def test_lmtd_hot_fluid_heats_up_invalid():
    with pytest.raises(ValueError, match="Hot fluid must cool down"):
        compute_LMTD_from_ts(90, 100, 40, 80)


def test_lmtd_cold_fluid_cools_down_invalid():
    with pytest.raises(ValueError, match="Cold fluid must heat up"):
        compute_LMTD_from_ts(150, 100, 80, 60)


def test_lmtd_from_temperatures_accepts_arrays():
    result = compute_LMTD_from_ts(
        [150.0, 120.0], [100.0, 90.0], [50.0, 40.0], [80.0, 60.0]
    )

    np.testing.assert_allclose(
        result,
        [
            compute_LMTD_from_ts(150.0, 100.0, 50.0, 80.0),
            compute_LMTD_from_ts(120.0, 90.0, 40.0, 60.0),
        ],
    )
    with pytest.raises(ValueError, match="Hot fluid must cool down"):
        compute_LMTD_from_ts([150.0, 80.0], [100.0, 90.0], [50.0, 40.0], [80.0, 60.0])


def test_Coth():
    assert round(Coth(1), 3) == round((math.exp(2) + 1) / (math.exp(2) - 1), 3)


@pytest.mark.parametrize(
    "arrangement, Ntu, c, expected_range",
    [
        (HX.CF.value, 2.0, 0.5, (0.75, 0.8)),
        (HX.PF.value, 2.0, 0.5, (0.6, 0.65)),
        (HX.CrFMM, 2.0, 0.5, (0.6, 0.7)),
        (HX.CrFMUmax, 2.0, 0.5, (0.7, 0.75)),
        (HX.CrFMUmin, 2.0, 0.5, (0.65, 0.75)),
        (HX.CondEvap, 2.0, 0.5, (0.86, 0.88)),
    ],
)
def test_HX_Eff_variants(arrangement, Ntu, c, expected_range):
    eff = HX_Eff(arrangement, Ntu, c)
    assert expected_range[0] < eff < expected_range[1]


def test_HX_Eff_crossflow_unmixed1():
    eff = HX_Eff(HX.CrFUU, 2.0, 0.5)
    assert 0.73 < eff < 0.735


def test_crossflow_unmixed_series_matches_reference_values():
    # Mason (1954) series: 0.4762 at NTU = 1, C = 1; the C = 0 limit is
    # 1 - exp(-NTU).
    assert hx.CrossflowUnmixedEff1(1.0, 1.0) == pytest.approx(0.4762, abs=1e-4)
    assert hx.CrossflowUnmixedEff1(1.0, 0.0) == pytest.approx(1 - math.exp(-1.0))
    eff = HX_Eff(HX.CrFUU, 2.0, 0.5)
    assert hx.HX_NTU(HX.CrFUU, eff, 0.5) == pytest.approx(2.0, rel=1e-5)


def test_HX_Eff_crossflow_unmixed2_air():
    eff = HX_Eff(HX.CrFUU, 2.0, 0.5, Rows=2, Cmin_Phase="Air")
    assert 0.72 < eff < 0.73


def test_HX_Eff_crossflow_unmixed2_steam():
    eff = HX_Eff(HX.CrFUU, 2.0, 0.5, Rows=2, Cmin_Phase="Steam")
    assert 0.72 < eff < 0.73


def test_HX_Eff_multi_pass():
    eff = HX_Eff(HX.CF.value, 4.0, 0.5, Passes=2)
    assert 0.85 < eff < 0.95


@pytest.mark.parametrize(
    "arrangement, eff, c",
    [
        (HX.CF.value, 0.75, 0.5),
        (HX.PF.value, 0.6, 0.5),
        (HX.CrFUU, 0.6, 0.5),
        (HX.CrFMUmax, 0.8, 0.5),
        (HX.CrFMUmin, 0.7, 0.5),
        (HX.CondEvap, 0.86, 0.5),
    ],
)
def test_HX_NTU_coverage(arrangement, eff, c):
    Ntu = HX_NTU(arrangement, eff, c)
    assert Ntu > 0


def test_CalcAreaUE():
    A = CalcAreaUE(
        HX.CF.value, U=100, C_p=500, T_p1=150, T_p2=100, T_u1=50, T_u2=90, Passes=1
    )
    assert A > 0


def test_eNTU_slope_Numerical():
    slope = eNTU_slope_Numerical(HX.CF.value, Ntu=1.0, c=0.5, Passes=1)
    assert 0.1 < slope < 1.0


def test_MultiPassEff():
    eff = MultiPassEff(0.7, 0.5, 2)
    assert 0.799 < eff < 0.881


def test_MultiPassNTU():
    ntu = MultiPassNTU(0.8, 0.5, 2)
    assert ntu > 0.5


def test_CrossflowUnmixedEff1():
    eff = CrossflowUnmixedEff1(2.0, 0.5)
    assert 0.73 < eff < 0.735


def test_CrossflowUnmixedEff2():
    eff = CrossflowUnmixedEff2(2.0, 0.5, Rows=2, Cmin_fluid="Steam")
    assert 0.72 < eff < 0.73


def test_HX_NTU_Numerical():
    ntu = HX_NTU_Numerical(HX.CrFUU, 0.65, 0.5)
    assert 1.44 < ntu < 1.45


# ===== Merged from test_heat_exchanger_extra.py =====
"""Additional coverage tests for heat-exchanger helpers."""


def test_compute_lmtd_from_dts_rejects_non_positive_values():
    with pytest.raises(ValueError, match="Invalid temperature differences"):
        hx.compute_LMTD_from_dts([10.0, -1.0], [5.0, 2.0])


def test_hx_eff_counterflow_c_equal_one_branch():
    eff = hx.HX_Eff(HX.CF.value, Ntu=2.0, c=1.0)
    assert eff == pytest.approx(2.0 / 3.0)


def test_hx_eff_shell_and_tube_and_unknown_arrangement_branches():
    shell = hx.HX_Eff(HX.ShellTube.value, Ntu=2.0, c=0.7)
    fallback = hx.HX_Eff("unknown", Ntu=2.0, c=0.7)
    zero = hx.HX_Eff(HX.CF.value, Ntu=0.0, c=0.5)
    assert shell > 0.0
    assert fallback > 0.0
    assert zero == 0.0


def test_hx_ntu_additional_branches():
    multipass = hx.HX_NTU(HX.CF.value, eff=0.7, c=0.4, Passes=2)
    c_equal_one = hx.HX_NTU(HX.CF.value, eff=0.7, c=1.0)
    mixed = hx.HX_NTU(HX.CrFMM, eff=0.6, c=0.5)
    shell = hx.HX_NTU(HX.ShellTube.value, eff=0.5, c=0.7)
    unknown = hx.HX_NTU("unknown", eff=0.5, c=0.7)
    low_eff = hx.HX_NTU(HX.CF.value, eff=0.0, c=0.7)

    assert multipass > 0.0
    assert c_equal_one == pytest.approx(0.7 / (1 - 0.7))
    assert mixed > 0.0
    assert shell > 0.0
    assert unknown == -1
    assert low_eff == 0


def test_calc_area_ue_else_branch():
    # Chooses else branch: C_p >= C_u
    area_ue = hx.CalcAreaUE(
        Arrangement=HX.CF.value,
        U=100.0,
        C_p=500.0,
        T_p1=120.0,
        T_p2=100.0,
        T_u1=20.0,
        T_u2=80.0,
        Passes=1,
    )
    assert area_ue > 0.0


def test_multipass_helpers_c_equal_one_branches():
    eff = hx.MultiPassEff(eff=0.5, c=1.0, Passes=3)
    ntu = hx.MultiPassNTU(Eff_p=0.5, c=1.0, Passes=3)
    assert eff == pytest.approx(3 * 0.5 / (1 + 0.5 * (3 - 1)))
    assert ntu == pytest.approx(0.5 / (3 - 0.5 * (3 - 1)))


@pytest.mark.parametrize(
    "rows,cmin_fluid",
    [
        (1, "Air"),
        (3, "Air"),
        (4, "Air"),
        (5, "Air"),
        (1, "Water"),
        (3, "Water"),
        (4, "Water"),
        (5, "Water"),
    ],
)
def test_crossflow_unmixed_eff2_all_row_branches(rows, cmin_fluid):
    eff = hx.CrossflowUnmixedEff2(Ntu=2.0, c=0.5, Rows=rows, Cmin_fluid=cmin_fluid)
    assert math.isfinite(eff)
    assert eff >= 0.0


@pytest.mark.parametrize("rows", [0, -1, 1.5])
def test_crossflow_unmixed_eff2_rejects_invalid_row_counts(rows):
    with pytest.raises(ValueError, match="Rows must be a positive integer"):
        hx.CrossflowUnmixedEff2(
            Ntu=2.0,
            c=0.5,
            Rows=rows,
            Cmin_fluid="Air",
        )


def test_hx_ntu_numerical_raises_when_not_converging(monkeypatch):
    monkeypatch.setattr(
        hx,
        "HX_Eff",
        lambda Arrangement, Ntu, c, Passes=None: Ntu**2 + 10.0,
    )
    with pytest.raises(ValueError, match="does not converge"):
        hx.HX_NTU_Numerical(HX.CrFUU, eff=0.5, c=0.5)


@pytest.mark.parametrize("arrangement", list(HX))
def test_arrangement_accepts_the_enum_or_its_value(arrangement):
    assert hx.HX_Eff(arrangement, 1.5, 0.5) == pytest.approx(
        hx.HX_Eff(arrangement.value, 1.5, 0.5)
    )
    assert hx.HX_NTU(arrangement, 0.5, 0.5) == pytest.approx(
        hx.HX_NTU(arrangement.value, 0.5, 0.5)
    )


def test_shell_and_tube_matches_the_standard_correlation():
    # One shell pass, 2n tube passes: eff = 2 / (1 + c + d coth(NTU d / 2)).
    ntu, c = 1.0, 0.5
    d = math.sqrt(1 + c**2)
    expected = 2 / (1 + c + d * (1 + math.exp(-ntu * d)) / (1 - math.exp(-ntu * d)))
    eff = hx.HX_Eff(HX.ShellTube, ntu, c)
    assert eff == pytest.approx(expected)
    assert hx.HX_NTU(HX.ShellTube, eff, c) == pytest.approx(ntu)


@pytest.mark.parametrize("arrangement", list(HX))
def test_zero_capacity_ratio_uses_the_phase_change_limit(arrangement):
    # c = 0 (one stream condensing or evaporating): eff = 1 - exp(-NTU) for all
    # arrangements, and NTU inverts it.
    assert hx.HX_Eff(arrangement, 1.5, 0.0) == pytest.approx(1 - math.exp(-1.5))
    assert hx.HX_NTU(arrangement, 1 - math.exp(-1.5), 0.0) == pytest.approx(1.5)


@pytest.mark.parametrize("arrangement", [HX.CrFMM, HX.CrFMUmax, HX.CrFMUmin])
def test_small_capacity_ratio_approaches_the_zero_limit(arrangement):
    assert hx.HX_Eff(arrangement, 1.5, 1e-6) == pytest.approx(
        hx.HX_Eff(arrangement, 1.5, 0.0), abs=1e-5
    )


@pytest.mark.parametrize("arrangement", [HX.CondEvap, HX.CF, HX.ShellTube])
def test_calc_area_ue_treats_an_isothermal_utility_as_infinite_capacity(arrangement):
    # Process stream 150 -> 100 degC against a utility at 50 degC: eff = 0.5.
    area_ue = hx.CalcAreaUE(
        arrangement, U=100, C_p=500, T_p1=150, T_p2=100, T_u1=50, T_u2=50, Passes=1
    )
    assert area_ue == pytest.approx(-math.log(0.5) * 500 / 100)


def test_calc_area_ue_needs_unbounded_area_at_a_zero_approach():
    # Outlet reaches the utility temperature: eff = 1.
    assert (
        hx.CalcAreaUE(
            HX.CondEvap, U=100, C_p=500, T_p1=150, T_p2=50, T_u1=50, T_u2=50, Passes=1
        )
        == math.inf
    )


def test_calc_area_ue_rejects_an_outlet_beyond_the_utility_temperature():
    with pytest.raises(ValueError, match="exceeds 1"):
        hx.CalcAreaUE(
            HX.CondEvap, U=100, C_p=500, T_p1=150, T_p2=40, T_u1=50, T_u2=50, Passes=1
        )


def test_calc_area_ue_rejects_a_process_moving_away_from_the_utility():
    # A 50 degC utility cannot heat the process from 100 to 125 degC ...
    with pytest.raises(ValueError, match="toward the utility"):
        hx.CalcAreaUE(
            HX.CondEvap, U=100, C_p=500, T_p1=100, T_p2=125, T_u1=50, T_u2=50, Passes=1
        )
    # ... and a 150 degC utility cannot cool it from 100 to 75 degC.
    with pytest.raises(ValueError, match="toward the utility"):
        hx.CalcAreaUE(
            HX.CondEvap, U=100, C_p=500, T_p1=100, T_p2=75, T_u1=150, T_u2=150, Passes=1
        )


_temperature = st.floats(min_value=-50.0, max_value=500.0, allow_nan=False)
_positive = st.floats(min_value=1e-2, max_value=1e4, allow_nan=False)


@settings(deadline=None, max_examples=200)
@given(
    T_p1=_temperature,
    utility_offset=st.floats(min_value=1.0, max_value=300.0),
    heating=st.booleans(),
    fraction=st.floats(min_value=0.0, max_value=1.5),
    C_p=_positive,
    U=_positive,
)
def test_isothermal_area_invariants(T_p1, utility_offset, heating, fraction, C_p, U):
    # Process moves from T_p1 toward an isothermal utility at T_u by `fraction` of
    # the available difference: finite area below 1, unbounded at 1, rejected above.
    T_u = T_p1 + utility_offset if heating else T_p1 - utility_offset
    T_p2 = T_p1 + fraction * (T_u - T_p1)
    eff = abs(T_p2 - T_p1) / abs(T_u - T_p1)
    args = dict(U=U, C_p=C_p, T_p1=T_p1, T_p2=T_p2, T_u1=T_u, T_u2=T_u, Passes=1)
    if eff > 1.0 + 1e-9:
        with pytest.raises(ValueError, match="exceeds 1"):
            hx.CalcAreaUE(HX.CondEvap, **args)
    elif eff >= 1.0 - 1e-9:
        assert hx.CalcAreaUE(HX.CondEvap, **args) == math.inf
    else:
        area_ue = hx.CalcAreaUE(HX.CondEvap, **args)
        assert area_ue == pytest.approx(-math.log(1.0 - eff) * C_p / U, rel=1e-9)
        assert area_ue >= 0.0
        # Moving the other way from the same utility is infeasible.
        if T_p2 != T_p1:
            with pytest.raises(ValueError, match="toward the utility"):
                hx.CalcAreaUE(HX.CondEvap, **{**args, "T_p2": T_p1 - (T_p2 - T_p1)})


def test_one_log_mean_states_its_crossed_ends_and_its_tie_tolerance():
    # Package review step 13: one exact log mean for every HEN caller, each
    # saying what a crossed exchanger gives and how close ends count as equal.
    assert hx.log_mean_temperature_difference(30.0, 10.0) == pytest.approx(
        20.0 / math.log(3.0), rel=1e-12
    )
    assert hx.log_mean_temperature_difference(20.0, 20.0 + 1e-12) == pytest.approx(
        20.0, rel=1e-12
    )
    assert hx.log_mean_temperature_difference(0.0, 10.0) == 0.0
    assert hx.log_mean_temperature_difference(10.0, -1.0, crossed=None) is None
    assert hx.log_mean_temperature_difference(
        10.0, 10.0005, rel_tol=1e-4, abs_tol=1e-3
    ) == pytest.approx(10.00025, rel=1e-12)


def test_one_chen_mean_serves_numbers_and_solver_expressions():
    # Chen (1987): the stage-wise, pinch design and fixed-structure models
    # write the same expression, so the Couenne models stay as they were.
    assert hx.chen_lmtd(30.0, 10.0) == pytest.approx(
        (30.0 * 10.0 * 40.0 / 2 + 1e-3) ** (1 / 3), rel=1e-12
    )
    assert hx.chen_lmtd(30.0, 10.0, smoothing=0.0) == pytest.approx(
        6000.0 ** (1 / 3), rel=1e-12
    )
    assert hx.chen_lmtd(30.0, 10.0) == pytest.approx(
        hx.log_mean_temperature_difference(30.0, 10.0), rel=0.02
    )


def test_counter_flow_ntu_and_ua_match_hand_values():
    # The tests checked only signs, so 1/(1+c) for 1/(1-c) in the
    # counter-flow NTU, or the process CP for Cmin in CalcAreaUE, passed
    # (review finding 81, G-CI-11).
    # eff 0.6, c 0.5: NTU = 1/(1 - 0.5) ln((1 - 0.3)/(1 - 0.6)) = 2 ln 1.75.
    assert HX_NTU(HX.CF, 0.6, 0.5) == pytest.approx(2.0 * math.log(1.75), rel=1e-12)
    # Cold stream CP 10 from 20 to 60 degC (400 kW) on a utility from 120 to
    # 40 degC (C 5, so Cmin): c 0.5, eff 400 / 5 / 100 = 0.8, NTU 2 ln 3,
    # UA = NTU x Cmin = 10 ln 3 with U = 1.
    assert CalcAreaUE(HX.CF, 1.0, 10.0, 20.0, 60.0, 120.0, 40.0, 1) == pytest.approx(
        10.0 * math.log(3.0), rel=1e-12
    )
