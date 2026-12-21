import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.common.preprocessing as hp_pre
from OpenPinch.domain.configuration import Configuration, tol
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle
from OpenPinch.domain.stream_collection import StreamCollection


def test_get_reduced_bckgrd_cascade_till_Q_target_returns_full_profile_when_target_matches_peak():
    T_cold = np.array([160.0, 150.0, 140.0, 130.0])
    H_cold = np.array([600.0, 450.0, 200.0, 0.0])
    Q_hpr_target = np.abs(H_cold).max()

    T_out, H_out = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        Q_hpr_target, T_cold.copy(), H_cold.copy()
    )

    np.testing.assert_allclose(T_out, T_cold)
    np.testing.assert_allclose(H_out, H_cold)


def test_get_reduced_bckgrd_cascade_till_Q_target_interpolates_to_target():
    T_cold = np.array([160.0, 150.0, 140.0, 130.0])
    H_cold = np.array([600.0, 400.0, 150.0, 0.0])

    T_out, H_out = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        250.0, T_cold.copy(), H_cold.copy()
    )

    np.testing.assert_allclose(T_out[0], 144.0)
    np.testing.assert_allclose(H_out[0], 250.0)
    np.testing.assert_allclose(T_out[1:], np.array([140.0, 130.0]))
    np.testing.assert_allclose(H_out[1:], np.array([150.0, 0.0]))


def test_get_reduced_bckgrd_cascade_till_Q_target_interpolates_to_target_at_existing_temperature():
    T_cold = np.array([160.0, 150.0, 140.0, 130.0])
    H_cold = np.array([600.0, 400.0, 150.0, 0.0])

    T_out, H_out = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        150.0, T_cold.copy(), H_cold.copy()
    )

    np.testing.assert_allclose(T_out, np.array([140.0, 130.0]))
    np.testing.assert_allclose(H_out, np.array([150.0, 0.0]))


def test_get_reduced_bckgrd_cascade_till_Q_target_handles_zero_target_without_index_error():
    T_cold = np.array([160.0, 150.0, 140.0, 130.0])
    H_cold = np.array([600.0, 400.0, 150.0, 0.0])

    with pytest.raises(ValueError, match="Target for heat pumping cannot be zero."):
        hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
            0.0, T_cold.copy(), H_cold.copy()
        )


def test_get_reduced_bckgrd_cascade_till_Q_target_refrigeration_interpolates():
    # Refrigeration targets the coldest 120 kW: from 75 degC down to 30 degC.
    T_hot = np.array([120.0, 90.0, 60.0, 30.0])
    H_hot = np.array([0.0, -80.0, -160.0, -240.0])

    T_out, H_out = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        120.0, T_hot.copy(), H_hot.copy(), is_cold=False
    )

    np.testing.assert_allclose(T_out, np.array([75.0, 60.0, 30.0]))
    np.testing.assert_allclose(H_out, np.array([0.0, -40.0, -120.0]))


def test_refrigeration_profile_split_keeps_the_warmer_rest():
    T_hot = np.array([120.0, 90.0, 60.0, 30.0])
    H_hot = np.array([0.0, -80.0, -160.0, -240.0])

    (T_out, H_out), (T_rest, H_rest) = (
        hp_pre._split_cooling_profile_at_coldest_Q_target(120.0, T_hot, H_hot)
    )

    np.testing.assert_allclose(T_out, [75.0, 60.0, 30.0])
    np.testing.assert_allclose(T_rest, [120.0, 90.0, 75.0])
    np.testing.assert_allclose(H_rest, [0.0, -80.0, -120.0])


def test_get_reduced_bckgrd_cascade_till_Q_target_refrigeration_edges():
    T_hot = np.array([120.0, 90.0, 60.0])
    H_hot = np.array([0.0, -80.0, -160.0])

    T_full, H_full = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        250.0, T_hot.copy(), H_hot.copy(), is_cold=False
    )
    np.testing.assert_allclose(T_full, T_hot)
    np.testing.assert_allclose(H_full, H_hot)

    with pytest.raises(ValueError, match="Target for refrigeration cannot be zero."):
        hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
            0.0, T_hot.copy(), H_hot.copy(), is_cold=False
        )


def test_temperature_shift_and_h_column_edge_branches():
    T_hot, T_cold = hp_pre._apply_temperature_shift_for_hpr_stream_dtmin_cont(
        np.array([100.0, 80.0]), 10.0
    )
    np.testing.assert_allclose(T_hot, np.array([90.0, 70.0]))
    np.testing.assert_allclose(T_cold, np.array([110.0, 90.0]))

    t_i0, h_i0 = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        1000.0,
        np.array([100.0, 80.0]),
        np.array([5.0, 0.0]),
    )
    np.testing.assert_allclose(t_i0, np.array([100.0, 80.0]))
    np.testing.assert_allclose(h_i0, np.array([5.0, 0.0]))

    with pytest.raises(ValueError, match="Target for heat pumping cannot be zero."):
        hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
            0.1,
            np.array([100.0, 90.0, 80.0]),
            np.array([1.0, 0.5, 0.1]),
        )


def test_prepare_hpr_background_profile_trims_and_builds_stream_collection():
    config = Configuration(
        options={
            "ENV_TEMPERATURE": 20.0,
            "HPR_DT_ENV_CONT": 5.0,
            "HPR_DT_CONT": 5.0,
            "THERMAL_DT_PHASE_CHANGE": 1.0,
        }
    )

    T_out, H_out, z_amb, streams = hp_pre._prepare_hpr_background_profile(
        Q_hpr_target=150.0,
        T_vals=np.array([120.0, 100.0, 80.0]),
        H_vals=np.array([200.0, 150.0, 0.0]),
        config=config,
        is_heat_pumping=True,
        is_cold=True,
    )

    assert np.max(H_out) <= 150.0
    assert z_amb.shape == T_out.shape
    assert isinstance(streams, StreamCollection)


def test_heat_pump_target_cut_just_above_a_steep_point_keeps_no_zero_width_interval():
    # The pulp mill's heating profile at dt_cont multiplier 1.5, captured
    # going into the reduction. The load fraction 0.040074 is the kink
    # 0.0400735 rounded: Q sits 0.078 kW above the point at 153.65 degC on a
    # segment of 1302 kW over 0.0011 K, so the cut fell 6.6e-8 K above it and
    # the background streams were refused.
    T_vals = np.array(
        [
            190.14423,
            190.05,
            154.100371,
            154.05,
            153.749941,
            153.651099,
            153.65,
            110.983759,
            110.65,
            108.15,
            101.75,
            101.05,
            7.15,
        ]
    )
    H_vals = np.array(
        [
            158065.10499999078,
            130671.39099999244,
            130671.39099999244,
            124755.93099999311,
            124755.93099999311,
            7636.446530208748,
            6334.222999999853,
            6334.222999999853,
            5948.151000000013,
            4644.001000000018,
            407.39300000001094,
            0.0,
            0.0,
        ]
    )
    Q_hpr_target = 6334.301017769631

    T_out, H_out = hp_pre._get_reduced_bckgrd_cascade_till_Q_target(
        Q_hpr_target, T_vals, H_vals
    )

    assert np.min(T_out[:-1] - T_out[1:]) > tol
    assert H_out[0] == Q_hpr_target
    np.testing.assert_array_equal(T_out, T_vals[6:])
    np.testing.assert_array_equal(H_out[1:], H_vals[7:])


def test_construct_hpr_target_inputs_carries_penalty_options_from_config():
    config = Configuration(
        options={
            "HPR_ETA_PENALTY": 0.123,
            "HPR_RHO_PENALTY": 4.5,
            "HPR_REFRIGERANTS": ["water", "r134a"],
            "HPR_MVR_FLUIDS": ["ammonia", "R245FA"],
            "HPR_HE_ETA_II_CARNOT": 0.42,
            "HPR_INTEGRATED_EXPANDER_ENABLED": True,
        }
    )

    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=config,
    )

    assert args.eta_penalty == pytest.approx(0.123)
    assert args.rho_penalty == pytest.approx(4.5)
    assert args.refrigerant_ls == ["WATER", "R134A"]
    assert args.mvr_fluid_ls == ["AMMONIA", "R245FA"]
    assert args.eta_ii_he_carnot == pytest.approx(0.42)
    assert args.ambient_air_enabled is True


def test_construct_hpr_target_inputs_keeps_every_listed_refrigerant_as_a_candidate():
    # The stage fluids are cut to the stage count before a search; a stage
    # that cannot work on its own may take any listed fluid (review of #748).
    config = Configuration(options={"HPR_REFRIGERANTS": ["water", "ammonia"]})

    args = hp_pre.construct_HPRTargetInputs(
        100.0,
        np.array([150.0, 50.0]),
        np.array([0.0, -100.0]),
        np.array([100.0, 0.0]),
        config=config,
    )

    assert args.refrigerant_candidates == ["WATER", "AMMONIA"]


def test_construct_hpr_target_inputs_carries_the_ambient_air_option():
    config = Configuration(options={"HPR_AMBIENT_AIR_ENABLED": False})

    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=config,
    )

    assert args.ambient_air_enabled is False


def test_add_t_amb_interval_aligns_profile_to_ambient_breakpoints():
    T_out, H_out = hp_pre._add_T_amb_interval(
        T_vals=np.array([120.0, 80.0]),
        H_vals=np.array([10.0, 0.0]),
        T_amb=100.0,
        dt_phase_change=5.0,
        is_cold=True,
    )

    np.testing.assert_allclose(T_out, np.array([120.0, 105.0, 100.0, 80.0]))
    np.testing.assert_allclose(H_out, np.array([10.0, 6.25, 5.0, 0.0]))


def test_extend_profile_with_temperature_margin_keeps_empty_profiles_empty():
    T_out, H_out, z_out = hp_pre._extend_profile_with_temperature_margin(
        np.array([]), np.array([]), np.array([])
    )

    assert T_out.size == 0
    assert H_out.size == 0
    assert z_out.size == 0


def test_only_vapour_compression_cycles_take_a_compressor_model():
    # Brayton passes eta_comp to TESPy, which needs a number.
    config = Configuration(options={"HPR_COMPRESSOR_MODEL": "pareto_front"})
    config.update_values(HPR_TYPE=HeatPumpAndRefrigerationCycle.Brayton.value)

    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=config,
    )

    assert args.eta_comp == pytest.approx(0.7, abs=0.0)


def test_a_vapour_cycle_on_a_synthetic_refrigerant_warns_and_names_it():
    # Only natural refrigerants are offered (review G-HPC-8): R134a and the
    # R32/R125 blend are named, the natural fluids beside them are not.
    config = Configuration(
        options={"HPR_REFRIGERANTS": ["R134a", "R717", "R410A.mix", "propane"]}
    )
    config.update_values(
        HPR_TYPE=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
    )

    with pytest.warns(UserWarning, match="not natural") as caught:
        hp_pre._configured_fields(config, T_min=0.0)

    message = str(caught[0].message)
    assert "R134a" in message and "R410A.mix" in message
    assert "R717" not in message and "propane" not in message
