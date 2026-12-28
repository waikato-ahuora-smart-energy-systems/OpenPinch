from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.encoding import (
    DutyAllocationRequest,
    StageDutyRequest,
    decode_available_fractions,
)
from OpenPinch.analysis.heat_pumps.common.streams import (
    get_Q_vals_at_T_hpr_from_bckgrd_profile,
)
from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import ParallelCarnotCycles
from OpenPinch.analysis.heat_pumps.targeting.parallel_carnot import (
    _compute_parallel_carnot_hp_opt_obj,
    _get_parallel_carnot_hp_opt_setup,
    _parse_parallel_carnot_hp_state_variables,
    optimise_parallel_carnot_heat_pump_placement,
)


def _with_cascade_inputs(args):
    """Add the background streams and air temperatures the evaluator cascades."""
    from OpenPinch.analysis.heat_pumps.common.preprocessing import (
        _create_stream_collection_of_background_profile,
    )

    for name, value in (
        ("T_env", 20.0),
        ("dt_env_cont", 5.0),
        ("dtcont_hp", 5.0),
        ("dt_phase_change", 1.0),
        ("period_idx", 0),
    ):
        if not hasattr(args, name):
            setattr(args, name, value)
    args.bckgrd_hot_streams = _create_stream_collection_of_background_profile(
        args.T_hot, args.H_hot
    )
    args.bckgrd_cold_streams = _create_stream_collection_of_background_profile(
        args.T_cold, args.H_cold
    )
    return args


def test_parallel_carnot_unsolved_properties_and_empty_stream_collection():
    cycle = ParallelCarnotCycles()

    assert cycle.solved is False
    assert cycle.T_cond.size == 0
    assert cycle.T_evap.size == 0
    assert cycle.Q_heat.size == 0
    assert cycle.Q_cool.size == 0
    assert cycle.Q_cond.size == 0
    assert cycle.Q_evap.size == 0
    assert cycle.Q_cond_he.size == 0
    assert cycle.Q_evap_he.size == 0
    assert cycle.w_hpr.size == 0
    assert cycle.w_he.size == 0
    assert cycle.heat_recovery == 0.0
    assert cycle.work == 0.0
    assert cycle.work_arr.size == 0
    assert cycle.penalty.size == 0
    assert cycle.COP_h == 0.0
    assert cycle.eta_he == 0.0
    assert len(cycle.build_stream_collection()) == 0


def test_parallel_carnot_cycle_positive_lift_uses_absolute_temperatures():
    args = SimpleNamespace(
        T_hot=np.array([120.0, 20.0]),
        T_cold=np.array([80.0, 40.0]),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
    )

    Q_heat_available = np.array([120.0])
    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=np.array([80.0]),
        T_evap=np.array([20.0]),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=float(Q_heat_available.sum()),
                x_split=np.ones_like(Q_heat_available),
                Q_available=Q_heat_available,
            ),
            cool=StageDutyRequest(Q_available=np.array([200.0])),
        ),
        eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
        eta_ii_he_carnot=args.eta_ii_he_carnot,
        args=args,
    )

    expected_cop = (20.0 + 273.15) / (80.0 - 20.0) * args.eta_ii_hpr_carnot + 1.0
    expected_work = 120.0 / expected_cop
    expected_Q_evap = 120.0 - expected_work

    np.testing.assert_allclose(cycle.Q_cond, np.array([120.0]))
    np.testing.assert_allclose(cycle.Q_evap, np.array([expected_Q_evap]))
    np.testing.assert_allclose(cycle.w_hpr, np.array([expected_work]))
    np.testing.assert_allclose(cycle.w_he, np.array([0.0]))
    assert cycle.heat_recovery == 0.0
    assert len(cycle.build_stream_collection()) > 0


def test_parallel_carnot_rejects_mismatched_stage_arrays():
    args = SimpleNamespace(
        T_hot=np.array([120.0, 20.0]),
        T_cold=np.array([80.0, 40.0]),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
    )
    cycle = ParallelCarnotCycles()

    with pytest.raises(ValueError, match="matching sizes"):
        cycle.solve(
            T_cond=np.array([80.0]),
            T_evap=np.array([20.0, 10.0]),
            duty_allocation=DutyAllocationRequest(
                heat=StageDutyRequest(
                    Q_base=100.0, x_split=np.array([1.0]), Q_available=np.array([100.0])
                ),
                cool=StageDutyRequest(Q_available=np.array([100.0, 50.0])),
            ),
            eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
            eta_ii_he_carnot=args.eta_ii_he_carnot,
            args=args,
        )
    with pytest.raises(ValueError, match="Q_cool_available"):
        cycle.solve(
            T_cond=np.array([80.0]),
            T_evap=np.array([20.0]),
            duty_allocation=DutyAllocationRequest(
                heat=StageDutyRequest(
                    Q_base=100.0, x_split=np.array([1.0]), Q_available=np.array([100.0])
                ),
                cool=StageDutyRequest(Q_available=np.array([100.0, 50.0])),
            ),
            eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
            eta_ii_he_carnot=args.eta_ii_he_carnot,
            args=args,
        )


def test_parallel_carnot_cycle_uses_per_stage_pools():
    args = SimpleNamespace(
        T_hot=np.array([120.0, 80.0, 40.0]),
        T_cold=np.array([100.0, 70.0, 40.0]),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.5,
    )
    T_cond = np.array([100.0, 70.0])
    T_evap = np.array([100.0, 110.0])
    H_hot = np.array([0.0, -120.0, -200.0])
    H_cold = np.array([300.0, 150.0, 0.0])

    Q_heat_available = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        T_cond, args.T_cold, H_cold, is_cond=True
    )
    Q_cool_available = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        T_evap, args.T_hot, H_hot, is_cond=False
    )
    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=T_cond,
        T_evap=T_evap,
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=float(Q_heat_available.sum()),
                x_split=np.ones_like(Q_heat_available),
                Q_available=Q_heat_available,
            ),
            cool=StageDutyRequest(Q_available=Q_cool_available),
        ),
        eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
        eta_ii_he_carnot=args.eta_ii_he_carnot,
        args=args,
    )

    available_total = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        np.array([100.0]), args.T_hot, H_hot, is_cond=False
    )[0]

    np.testing.assert_allclose(cycle.Q_evap, np.array([available_total, 0.0]))
    np.testing.assert_allclose(cycle.Q_cond, np.array([available_total, 0.0]))
    np.testing.assert_allclose(cycle.w_hpr, np.array([0.0, 0.0]))
    np.testing.assert_allclose(cycle.w_he, np.array([0.0, 0.0]))
    assert cycle.heat_recovery == available_total
    assert cycle.Q_evap.sum() == available_total


def test_a_colder_parallel_machine_draws_on_all_the_source_heat_above_it():
    """A source of 20 kW/K from 144 to 94 degC. Machines evaporating at 128.8
    and 117.3 degC need 303.3 and 230.6 kW; the source holds 304 kW at or
    above the first and 534 kW at or above the second, so both run. Each
    stage's availability is the heat between it and the stage above, and
    the hotter machine's duty was taken from the colder one's a second
    time: it was allowed -73 kW and switched off."""
    T_evap = np.array([128.8, 117.3])
    Q_cool_available = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        T_evap, np.array([144.0, 94.0]), np.array([0.0, -1000.0]), is_cond=False
    )
    cycle = ParallelCarnotCycles()

    cycle.solve(
        T_cond=np.array([226.0, 176.0]),
        T_evap=T_evap,
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=750.0,
                x_split=np.array([1.0, 1.0]),
                Q_available=np.array([450.0, 300.0]),
            ),
            cool=StageDutyRequest(Q_available=Q_cool_available),
        ),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
        args=None,
    )

    np.testing.assert_allclose(cycle.Q_cond, [450.0, 300.0], rtol=1e-9)
    np.testing.assert_allclose(cycle.Q_evap, [303.3, 230.6], atol=0.1)
    assert cycle.Q_evap.sum() <= 20.0 * (144.0 - 117.3)


def test_compute_parallel_carnot_objective_handles_mixed_lift_without_ambiguous_truth():
    args = SimpleNamespace(
        n_cond=2,
        n_evap=2,
        T_cold=np.array([100.0, 70.0, 40.0]),
        H_cold=np.array([300.0, 150.0, 0.0]),
        T_hot=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -120.0, -260.0]),
        z_amb_hot=np.zeros(3),
        z_amb_cold=np.zeros(3),
        dt_range_max=80.0,
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.5,
        Q_hpr_target=300.0,
        is_heat_pumping=False,
        Q_heat_max=300.0,
        Q_cool_max=260.0,
        heat_to_power_ratio=1.0,
        refrigeration_to_power_ratio=0.0,
        cooling_water_to_power_ratio=0.0,
        eta_penalty=0.001,
        rho_penalty=10,
        allow_integrated_expander=False,
    )

    res = _compute_parallel_carnot_hp_opt_obj(
        np.array([0.0, 0.0, 0.25, 0.25, 0.5, 1.0]), _with_cascade_inputs(args)
    )

    assert np.isfinite(res.obj)
    assert np.isfinite(res.utility_tot)
    assert res.Q_cond.shape == (2,)


def test_compute_parallel_carnot_utility_total_includes_residual_cold_utility():
    args = SimpleNamespace(
        n_cond=1,
        n_evap=1,
        T_cold=np.array([100.0, 50.0]),
        H_cold=np.array([200.0, 0.0]),
        T_hot=np.array([90.0, 40.0]),
        H_hot=np.array([0.0, -20.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
        Q_hpr_target=200.0,
        is_heat_pumping=False,
        Q_heat_max=200.0,
        Q_cool_max=20.0,
        heat_to_power_ratio=1.0,
        refrigeration_to_power_ratio=1.0,
        cooling_water_to_power_ratio=0.0,
        eta_penalty=0.001,
        rho_penalty=10.0,
    )

    res = _compute_parallel_carnot_hp_opt_obj(
        np.array([0.5, 0.5, 1.0]), _with_cascade_inputs(args)
    )

    assert res.Q_ext > 0.0
    # Heat to air is cooling the case buys, as heat to cooling water is.
    assert np.isclose(res.utility_tot, res.w_net + res.Q_ext + res.Q_amb_cold)


def test_parse_parallel_carnot_state_variables_decodes_temperatures_and_duty():
    args = SimpleNamespace(
        n_cond=1,
        n_evap=1,
        T_cold=np.array([100.0, 50.0]),
        H_cold=np.array([200.0, 0.0]),
        T_hot=np.array([90.0, 40.0]),
        H_hot=np.array([0.0, -160.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        is_heat_pumping=False,
        Q_heat_max=200.0,
        Q_cool_max=160.0,
    )

    vars = _parse_parallel_carnot_hp_state_variables(
        np.array([0.5, 0.5, 1.0]),
        args,
    )

    np.testing.assert_allclose(vars.T_cond, np.array([75.0]))
    np.testing.assert_allclose(vars.T_evap, np.array([65.0]))
    # Air is placed by the cascade at evaluation, not decided by the vector.
    assert vars.Q_amb_hot == 0.0
    assert vars.Q_amb_cold == 0.0
    assert vars.Q_heat_base == pytest.approx(
        decode_available_fractions(vars.x_heat_split, vars.Q_heat_available).sum()
    )
    np.testing.assert_allclose(vars.x_heat_split, np.array([1.0]))


def test_parallel_carnot_optimise_normalises_stage_count_and_delegates(monkeypatch):
    # A refrigerator since review row R1.1: a heat pump's second warm start
    # reads the profiles' duties, which this delegation check does not set.
    args = SimpleNamespace(
        n_cond=1,
        n_evap=3,
        T_cold=np.array([100.0, 75.0, 50.0]),
        T_hot=np.array([90.0, 65.0, 40.0]),
        is_heat_pumping=False,
    )
    captured = {}

    def fake_solve_hpr_placement(**kwargs):
        captured.update(kwargs)
        return "backend-result"

    monkeypatch.setattr(
        "OpenPinch.analysis.heat_pumps.targeting.parallel_carnot.solve_hpr_placement",
        fake_solve_hpr_placement,
    )

    assert optimise_parallel_carnot_heat_pump_placement(args) == "backend-result"

    expected_x0, expected_bounds = _get_parallel_carnot_hp_opt_setup(args)
    assert args.n_cond == args.n_evap == 3
    assert captured["f_obj"] is _compute_parallel_carnot_hp_opt_obj
    np.testing.assert_allclose(captured["x0_ls"], expected_x0)
    assert captured["bnds"] == expected_bounds
    assert captured["args"] is args


def test_parallel_carnot_cooling_cop_counts_only_heat_pump_stages():
    # Codex review on PR #191: a recovery stage (T_cond below T_evap) adds
    # evaporator duty without compressor work, so dividing the total
    # evaporator duty by the compressor work inflated the cooling COP. The
    # cooling COP is the heat-pump stages' evaporator duty over their work,
    # as in CascadeCarnotCycle.COP_c.
    T_cond = np.array([80.0, 30.0])
    T_evap = np.array([20.0, 60.0])
    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=T_cond,
        T_evap=T_evap,
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=200.0,
                x_split=np.ones(2),
                Q_available=np.array([100.0, 100.0]),
            ),
            cool=StageDutyRequest(Q_available=np.array([1000.0, 1000.0])),
        ),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
        args=SimpleNamespace(),
    )

    w_hpr = float(cycle.w_hpr.sum())
    heat_pump_evap = cycle.Q_cond[0] - w_hpr
    assert cycle.Q_evap[1] == pytest.approx(100.0)
    assert cycle.COP_c == pytest.approx(heat_pump_evap / w_hpr, rel=1e-9)
    assert cycle.COP_c == pytest.approx(0.5 * 293.15 / 60.0, rel=1e-9)


def test_parallel_carnot_cooling_cop_is_zero_without_heat_pump_stages():
    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=np.array([30.0]),
        T_evap=np.array([60.0]),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=100.0, x_split=np.ones(1), Q_available=np.array([100.0])
            ),
            cool=StageDutyRequest(Q_available=np.array([1000.0])),
        ),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.0,
        args=SimpleNamespace(),
    )

    assert cycle.Q_evap.sum() == pytest.approx(100.0)
    assert cycle.COP_c == 0.0
