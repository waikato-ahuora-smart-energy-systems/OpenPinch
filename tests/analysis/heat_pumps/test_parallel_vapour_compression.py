from types import SimpleNamespace

import CoolProp.CoolProp as coolprop
import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.targeting.parallel_vapour_compression as hp_parallel_vapour
import OpenPinch.analysis.targeting.cascade as target_cascade
from OpenPinch.analysis.heat_pumps.common._shared.streams import (
    get_carnot_hpr_cycle_streams,
)
from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState
from OpenPinch.analysis.heat_pumps.common.encoding import decode_available_fractions

from .helpers import (
    _base_args,
    _patch_output_model_validate,
    _pt_with_hnet,
    _sc,
    _stream,
)


def test_parallel_hp_x0_and_bounds_shapes_are_consistent():
    pytest.importorskip("CoolProp")

    args = SimpleNamespace(
        T_cold=np.array([140.0, 80.0, 20.0]),
        T_hot=np.array([130.0, 70.0, 10.0]),
        H_cold=np.array([1000.0, 500.0, 0.0]),
        H_hot=np.array([0.0, -500.0, -1000.0]),
        z_amb_cold=np.zeros(3),
        z_amb_hot=np.zeros(3),
        n_cond=2,
        n_evap=2,
        dt_range_max=130.0,
        dt_phase_change=1.0,
        T_env=20.0,
        Q_hpr_target=1000.0,
        refrigerant_ls=["R134A", "R134A"],
        Q_cool_max=1000.0,
        Q_heat_max=1000.0,
    )
    init_results = SimpleNamespace(
        T_cond=np.array([120.0, 90.0]),
        T_evap=np.array([50.0, 20.0]),
        Q_cond=np.array([600.0, 400.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )

    x0, bnds = hp_parallel_vapour._get_parallel_hp_opt_setup(init_results, args)

    assert x0.shape == (10,)
    assert len(bnds) == len(x0)
    assert np.all(
        (x0 >= np.array([b[0] for b in bnds])) & (x0 <= np.array([b[1] for b in bnds]))
    )


def test_parallel_x0_round_trips_with_ambient_cooling_seed():
    args = _base_args(n_cond=2, n_evap=2)
    init_res = SimpleNamespace(
        T_cond=np.array([120.0, 90.0]),
        Q_cond=np.array([120.0, 80.0]),
        T_evap=np.array([70.0, 50.0]),
        Q_evap=np.array([90.0, 60.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=20.0,
    )

    x0, _ = hp_parallel_vapour._get_parallel_hp_opt_setup(
        init_res=init_res,
        args=args,
    )
    vars = hp_parallel_vapour._parse_parallel_hp_state_temperatures(x0, args)

    np.testing.assert_allclose(vars.T_evap, init_res.T_evap - args.dt_phase_change)
    np.testing.assert_allclose(
        decode_available_fractions(vars.x_heat_split, vars.Q_heat_available),
        np.minimum(init_res.Q_cond, vars.Q_heat_available),
    )
    assert vars.Q_heat_available.shape == init_res.Q_cond.shape


def test_parallel_refrigeration_maps_primary_duty_to_cooling():
    args = _base_args(n_cond=2, n_evap=2, is_heat_pumping=False)
    init_res = SimpleNamespace(
        T_cond=np.array([120.0, 90.0]),
        Q_cond=np.array([120.0, 80.0]),
        T_evap=np.array([70.0, 50.0]),
        Q_evap=np.array([90.0, 60.0]),
        Q_amb_hot=20.0,
        Q_amb_cold=0.0,
    )

    x0, _ = hp_parallel_vapour._get_parallel_hp_opt_setup(
        init_res=init_res,
        args=args,
    )
    vars = hp_parallel_vapour._parse_parallel_hp_state_temperatures(x0, args)

    assert vars.Q_heat_base is None
    assert vars.Q_heat_available is None
    np.testing.assert_allclose(
        decode_available_fractions(vars.x_cool_split, vars.Q_cool_available),
        np.minimum(init_res.Q_evap, vars.Q_cool_available),
    )


def test_parallel_x0_bounds_parse_and_performance(monkeypatch):
    init_res = SimpleNamespace(
        T_cond=np.array([120.0, 90.0]),
        Q_cond=np.array([120.0, 80.0]),
        T_evap=np.array([70.0, 50.0]),
        Q_evap=np.array([90.0, 60.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )
    args = _base_args(n_cond=2, n_evap=2)
    x0, bnds = hp_parallel_vapour._get_parallel_hp_opt_setup(
        init_res=init_res,
        args=args,
    )
    assert x0.shape[0] == 10

    monkeypatch.setattr(
        coolprop,
        "PropsSI",
        lambda prop, *_args: 200.0 if prop == "Tmin" else 422.0,
    )
    assert len(bnds) == 10

    vars = hp_parallel_vapour._parse_parallel_hp_state_temperatures(
        np.array([0.1] * 10), args
    )
    assert vars.T_cond.shape == (2,)
    assert vars.dT_subcool.shape == (2,)
    assert vars.x_heat_split.shape == (2,)
    assert vars.Q_heat_available.shape == (2,)
    np.testing.assert_allclose(vars.T_evap, np.array([59.0, 50.0]))
    assert vars.dT_ihx_gas_side.shape == (2,)

    monkeypatch.setattr(
        hp_parallel_vapour,
        "_parse_parallel_hp_state_temperatures",
        lambda x, _args: HPRParsedState.model_validate(
            {
                "T_cond": np.array([100.0, 90.0]),
                "dT_subcool": np.array([10.0, 10.0]),
                "T_evap": np.array([90.0, 80.0]),
                "dT_superheat": np.array([5.0, 5.0]),
                "Q_amb_hot": 0.0,
                "Q_amb_cold": 0.0,
                "Q_heat_base": 200.0,
                "x_heat_split": np.array([0.6, 1.0]),
                "Q_heat_available": np.array([120.0, 80.0]),
            }
            if x[0] > 0.5
            else {
                "T_cond": np.array([120.0, 100.0]),
                "dT_subcool": np.array([5.0, 5.0]),
                "T_evap": np.array([70.0, 50.0]),
                "dT_superheat": np.array([2.0, 2.0]),
                "Q_amb_hot": 0.0,
                "Q_amb_cold": 0.0,
                "Q_heat_base": 200.0,
                "x_heat_split": np.array([0.6, 1.0]),
                "Q_heat_available": np.array([120.0, 80.0]),
            }
        ),
    )

    out_bad = hp_parallel_vapour._compute_parallel_hp_system_obj(
        np.array([0.9] * 10), args
    )
    assert np.isinf(out_bad.obj)


def test_parallel_refrigeration_objective_solves_refrigeration_mode(monkeypatch):
    args = _base_args(n_cond=1, n_evap=1, is_heat_pumping=False)
    captured = {}
    monkeypatch.setattr(
        hp_parallel_vapour,
        "_parse_parallel_hp_state_temperatures",
        lambda _x, _args: HPRParsedState.model_validate(
            {
                "T_cond": np.array([100.0]),
                "dT_subcool": np.array([5.0]),
                "T_evap": np.array([60.0]),
                "dT_superheat": np.array([0.0]),
                "dT_ihx_gas_side": np.array([0.0]),
                "Q_amb_hot": 0.0,
                "Q_amb_cold": 0.0,
                "Q_cool_base": 80.0,
                "x_cool_split": np.array([1.0]),
                "Q_cool_available": np.array([80.0]),
            }
        ),
    )

    class _FakeParallelSolved:
        solved = True
        _subcycles = []  # no stages, so an empty effective topology
        work = 20.0
        work_arr = np.array([20.0])
        Q_heat_arr = np.array([100.0])
        Q_cond_arr = np.array([100.0])
        Q_cool_arr = np.array([80.0])
        penalty = 0.0

        def solve(self, **kwargs):
            captured.update(kwargs)

        def build_stream_collection(self, **kwargs):
            return _sc(_stream("HP", 90.0, 80.0, 10.0, is_process_stream=False))

    monkeypatch.setattr(
        hp_parallel_vapour,
        "ParallelVapourCompressionCycles",
        _FakeParallelSolved,
    )
    # Condenser and evaporator cascades, then the full background for the
    # refrigeration allowance.
    seq = iter([_pt_with_hnet(1.0, 1.0) for _ in range(3)])
    monkeypatch.setattr(
        target_cascade, "get_process_heat_cascade", lambda **kwargs: next(seq)
    )

    out = hp_parallel_vapour._compute_parallel_hp_system_obj(np.array([0.2]), args)

    assert captured["dtcont"] == pytest.approx(args.dtcont_hp)
    assert captured["is_heat_pump"] is False
    duty = captured["duty_allocation"]
    assert duty.heat.Q_base is None
    assert duty.heat.Q_available is None
    assert duty.cool.Q_base == pytest.approx(80.0)
    np.testing.assert_allclose(duty.cool.x_split, np.array([1.0]))
    np.testing.assert_allclose(duty.cool.Q_available, np.array([80.0]))
    assert out.cop_h == pytest.approx(4.0)


def test_parallel_optimiser_allows_missing_initial_seed(monkeypatch):
    captured = {}
    args = _base_args(n_cond=2, n_evap=2, initialise_simulated_cycle=False)
    _patch_output_model_validate(monkeypatch)
    monkeypatch.setattr(
        hp_parallel_vapour,
        "preflight_coolprop_hpr_targeting",
        lambda **_kwargs: None,
    )

    monkeypatch.setattr(
        hp_parallel_vapour,
        "validate_vapour_hp_refrigerant_ls",
        lambda num_stages, args: ["R134A"] * num_stages,
    )

    def fake_solve_hpr_placement(*, f_obj, x0_ls, bnds, args):
        captured["x0_ls"] = x0_ls
        return SimpleNamespace(success=True)

    monkeypatch.setattr(
        hp_parallel_vapour,
        "solve_hpr_placement",
        fake_solve_hpr_placement,
    )

    out = hp_parallel_vapour.optimise_parallel_heat_pump_placement(args)

    assert captured["x0_ls"] is None
    assert out.success is True


def test_parallel_parse_floors_evaporation_at_the_refrigerant_minimum():
    args = _base_args(n_cond=2, n_evap=2)
    args.T_hot = np.array([30.0, 10.0, -20.0])
    args.refrigerant_ls = ["water", "ammonia"]
    size = hp_parallel_vapour._parallel_layout(args).size

    # x_evap = 0 decodes every evaporator to the coldest source, -20 degC.
    state = hp_parallel_vapour._parse_parallel_hp_state_temperatures(
        np.zeros(size), args
    )

    assert state.T_evap[0] == pytest.approx(0.01, abs=1e-5)
    assert state.T_evap[1] == pytest.approx(-20.0)


def test_warm_start_evaporator_stream_covers_carnot_evaporator_stream():
    # A Carnot evaporator at T_evap = -0.09 C spans [-0.10, -0.09] C. The
    # vapour evaporator widens a flat profile upwards from its saturation
    # temperature, so the decoded seed must start at the same lower edge,
    # not 0.01 K above it.
    args = _base_args(
        n_cond=1,
        n_evap=1,
        dt_phase_change=0.01,
        T_hot=np.array([30.0, 10.0, -20.0]),
        refrigerant_ls=["ammonia"],
    )
    init_res = SimpleNamespace(
        T_cond=np.array([40.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([-0.09]),
        Q_evap=np.array([80.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )

    x0, _ = hp_parallel_vapour._get_parallel_hp_opt_setup(init_res, args)
    state = hp_parallel_vapour._parse_parallel_hp_state_temperatures(x0, args)
    carnot = get_carnot_hpr_cycle_streams(
        init_res.T_cond, init_res.Q_cond, init_res.T_evap, init_res.Q_evap, args
    )
    carnot_bottom = min(float(s.supply_temperature) for s in carnot.get_cold_streams())

    assert carnot_bottom == pytest.approx(-0.10, abs=1e-9)
    assert state.T_evap[-1] == pytest.approx(carnot_bottom, abs=1e-9)
