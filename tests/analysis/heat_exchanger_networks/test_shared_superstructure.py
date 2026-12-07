"""Superstructure builders the pinch design and stage-wise models share."""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.models._base import superstructure
from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import PyomoModel


def _owner(**extra):
    owner = SimpleNamespace(
        m=PyomoModel(),
        N_periods=1,
        I=2,
        J=1,
        S=2,
        K=3,
        T_h_in_period=[[400.0, 380.0]],
        T_h_out_period=[[300.0, 320.0]],
        T_c_in_period=[[290.0]],
        T_c_out_period=[[390.0]],
    )
    for key, value in extra.items():
        setattr(owner, key, value)
    return owner


def test_stream_temperatures_are_free_inside_and_fixed_at_the_inlets():
    # Package review step 15: one builder for both models' stage temperature
    # grids; the pinch design side also fixes a stream absent from its side.
    owner = _owner(z_i_active=[1, 0], z_j_active=[1])
    superstructure.create_stream_temperature_grids(owner, hold_inactive=True)

    hot, cold = owner.T_h_by_period[0], owner.T_c_by_period[0]
    assert [t.fixed for t in hot[0]] == [True, False, False]
    assert [t.fixed for t in hot[1]] == [True, True, True]
    assert [t.fixed for t in cold[0]] == [False, False, True]
    assert hot[0][1].value == 400.0 and hot[0][1].lb == 300.0

    every_stream = _owner()
    superstructure.create_stream_temperature_grids(every_stream, hold_inactive=False)
    assert [t.fixed for t in every_stream.T_h_by_period[0][1]] == [True, False, False]


def test_a_disallowed_recovery_duty_is_a_fixed_zero_or_a_plain_zero():
    # The pinch design side writes a fixed parameter for a disallowed match,
    # the stage-wise model a plain 0.0; each keeps its own form.
    allowed = [[[1, 0]], [[0, 1]]]
    q_max = [[[90.0], [60.0]]]
    owner = _owner(z_allowed=allowed, Q_max_period=q_max)
    superstructure.create_recovery_duty_grid(owner, disallowed_param=True)

    duties = owner.Q_r_by_period[0]
    assert duties[0][0][0].value == 30.0 and duties[0][0][0].ub == 90.0
    assert duties[0][0][1].fixed and duties[0][0][1].value == 0.0

    plain = _owner(z_allowed=allowed, Q_max_period=q_max)
    superstructure.create_recovery_duty_grid(plain, disallowed_param=False)
    assert plain.Q_r_by_period[0][1][0][0] == 0.0
    assert not plain.Q_r_by_period[0][1][0][1].fixed


def test_switch_equations_tie_each_allowed_units_duty_to_its_binary():
    allowed = [[[1, 0]], [[0, 0]]]
    owner = _owner(
        z_allowed=allowed,
        Q_max_period=[[[90.0], [60.0]]],
        NCU=1,
        NHU=1,
        z_cu_allowed=[[1], [0]],
        z_hu_allowed=[[1]],
        Qtot_sh_period=[[100.0, 80.0]],
        Qtot_sc_period=[[120.0]],
    )
    superstructure.create_recovery_duty_grid(owner, disallowed_param=True)
    superstructure.create_utility_duty_grids(owner)
    owner.z = [
        [[owner.m.Var(value=1.0, lb=0.0, ub=1.0) for _k in range(2)]] for _i in range(2)
    ]
    owner.z_cu = [[owner.m.Var(value=1.0, lb=0.0, ub=1.0)] for _i in range(2)]
    owner.z_hu = [[owner.m.Var(value=1.0, lb=0.0, ub=1.0)]]

    superstructure.set_match_switch_equations(owner)

    # One allowed match, one allowed cooler and one allowed heater.
    assert len(owner.m.model.constraints) == 3
