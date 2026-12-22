"""StageWise superstructure and dQ/dA equation construction."""

from __future__ import annotations

from ...indexing import build_index_grid
from .._base import approach as _approach
from .._base import interior_approach as _interior
from .._base import piecewise as _piecewise
from .._base import utility_caps as _caps
from .._base import utility_slices as _slices
from .._base.superstructure import (
    create_match_binaries,
    create_recovery_duty_grid,
    create_stream_temperature_grids,
    create_utility_duty_grids,
    set_match_switch_equations,
)
from . import free_streams as _free
from . import heat_pump_block as _heat_pumps
from . import level_targets as _levels
from . import staged_utilities as _staged


def set_stage_wise_superstructure(owner) -> None:
    """Create StageWise variables, constraints, and binaries."""

    owner._set_multiperiod_stage_wise_superstructure()


def _set_multiperiod_stage_wise_superstructure(owner) -> None:
    """Create shared topology with state-indexed operating variables."""

    create_recovery_duty_grid(owner, disallowed_param=False)
    create_utility_duty_grids(owner)
    create_stream_temperature_grids(owner, hold_inactive=False)
    # An approach depends on the period and the pair, not the stage, so each
    # is looked up once for both theta grids.
    approaches = [
        [
            [
                _approach._recovery_approach_temperature(owner, i, j, n)
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]
    owner.theta_1_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=approaches[n][i][j],
                            ub=_free.supply_span(owner, n, i, j),
                            lb=approaches[n][i][j],
                        )
                        if _runs(owner, n, i, j, k)
                        else approaches[n][i][j]
                    )
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]
    owner.theta_2_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=approaches[n][i][j],
                            ub=_free.supply_span(owner, n, i, j),
                            lb=approaches[n][i][j],
                        )
                        if _runs(owner, n, i, j, k)
                        else approaches[n][i][j]
                    )
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]

    _staged.create_staged_utility_grids(owner)

    owner.Q_r = owner.Q_r_by_period[0]
    owner.Q_c = owner.Q_c_by_period[0]
    owner.Q_h = owner.Q_h_by_period[0]
    owner.T_h = owner.T_h_by_period[0]
    owner.T_c = owner.T_c_by_period[0]
    owner.theta_1 = owner.theta_1_by_period[0]
    owner.theta_2 = owner.theta_2_by_period[0]

    # A free stream's duty and heat capacity flowrate scale together by a
    # variable within its box; a segmented one's heat coordinates use it.
    _free.create_scale_variables(owner)
    _heat_pumps.create_capacity_variables(owner)
    _piecewise._set_piecewise_stage_heat_coordinates(owner)

    # A values-only model keeps no constraints, so their expressions are
    # not built.
    if not owner.values_only:
        for n in range(owner.N_periods):
            owner.m.Equations(
                [
                    _free.duty(owner, "hot", n, i)
                    - owner.m.sum(
                        [
                            owner.Q_r_by_period[n][i][j][k]
                            for k in range(owner.S)
                            for j in range(owner.J)
                        ]
                    )
                    - sum(owner.Q_c_by_period[n][i])
                    - _staged.staged_cooler_duty(owner, n, i)
                    == 0.0
                    for i in range(owner.I)
                    if not _free.balanced_by_its_stages(owner, "hot", i)
                ]
            )
            owner.m.Equations(
                [
                    _free.duty(owner, "cold", n, j)
                    - owner.m.sum(
                        [
                            owner.Q_r_by_period[n][i][j][k]
                            for k in range(owner.S)
                            for i in range(owner.I)
                        ]
                    )
                    - sum(owner.Q_h_by_period[n][j])
                    - _staged.staged_heater_duty(owner, n, j)
                    == 0.0
                    for j in range(owner.J)
                    if not _free.balanced_by_its_stages(owner, "cold", j)
                ]
            )
            owner.m.Equations(
                [
                    (
                        owner.T_h_mid_by_period[n][i][k + 1]
                        - owner.T_h_by_period[n][i][k]
                    )
                    * _free.cp(owner, "hot", n, i)
                    + sum(owner.Q_r_by_period[n][i][j][k] for j in range(owner.J))
                    == 0
                    for k in range(owner.S)
                    for i in range(owner.I)
                    if not _piecewise._hot_parent_segmented(owner, i)
                ]
            )
            owner.m.Equations(
                [
                    (
                        owner.T_c_by_period[n][j][k + 1]
                        - owner.T_c_mid_by_period[n][j][k]
                    )
                    * _free.cp(owner, "cold", n, j)
                    + sum(owner.Q_r_by_period[n][i][j][k] for i in range(owner.I))
                    == 0
                    for k in range(owner.S)
                    for j in range(owner.J)
                    if not _piecewise._cold_parent_segmented(owner, j)
                ]
            )

    create_match_binaries(owner)
    if owner.integers and not owner.values_only:
        set_match_switch_equations(owner)

    # The approach builders add constraints only; a values-only model skips
    # them. The non-isothermal one also creates the branch variables.
    if not owner.values_only:
        _heat_pumps.set_block_equations(owner)
        _approach._set_multiperiod_utility_approach_equations(owner)
        _staged.set_staged_utility_equations(owner)
        _slices.set_utility_slice_coupling(owner)
        _caps.set_utility_cap_equations(owner)
        _levels.set_level_target_equations(owner)

    if owner.non_isothermal_model:
        _set_multiperiod_non_isothermal_equations(owner)
        if not owner.values_only:
            # As the isothermal model does, on each match's own branches.
            _interior.install_interior_cuts(owner, owner.M_ij_period)
    elif not owner.values_only:
        _set_multiperiod_isothermal_approach_equations(owner)
        # The approach inside a match on a segmented stream, checked on each
        # solution as the pinch design side model does.
        _interior.install_interior_cuts(owner, owner.M_ij_period)

    owner.dqda = []
    owner.alpha = []


def _set_multiperiod_isothermal_approach_equations(owner) -> None:
    for n in range(owner.N_periods):
        _ = [
            (
                owner.m.Equation(
                    owner.theta_1_by_period[n][i][j][k]
                    <= (owner.T_h_by_period[n][i][k] - owner.T_c_mid_by_period[n][j][k])
                    + owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.theta_1_by_period[n][i][j][k]
                    >= (owner.T_h_by_period[n][i][k] - owner.T_c_mid_by_period[n][j][k])
                    - owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.theta_2_by_period[n][i][j][k]
                    <= (
                        owner.T_h_mid_by_period[n][i][k + 1]
                        - owner.T_c_by_period[n][j][k + 1]
                    )
                    + owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.theta_2_by_period[n][i][j][k]
                    >= (
                        owner.T_h_mid_by_period[n][i][k + 1]
                        - owner.T_c_by_period[n][j][k + 1]
                    )
                    - owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]


def _set_multiperiod_non_isothermal_equations(owner) -> None:
    owner.X_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=0.5,
                            ub=1.0,
                            lb=0.0,
                        )
                        if owner.z_allowed[i][j][k] > 0
                        else 0.0
                    )
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]
    owner.Y_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=0.5,
                            ub=1.0,
                            lb=0.0,
                        )
                        if owner.z_allowed[i][j][k] > 0
                        else 0.0
                    )
                    for k in range(owner.S)
                ]
                for i in range(owner.I)
            ]
            for j in range(owner.J)
        ]
        for n in range(owner.N_periods)
    ]
    owner.T_h_out_x_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=owner.T_h_in_period[n][i],
                            ub=_free.hottest(owner, "hot", n, i),
                            lb=_free.coldest(owner, "hot", n, i),
                        )
                        if owner.z_allowed[i][j][k] > 0
                        # Warm start writes the stage outlet temperature
                        # here: evolution starts an added match from it.
                        else owner.m.Param(value=0)
                    )
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]
    owner.T_c_out_y_by_period = [
        [
            [
                [
                    (
                        owner.m.Var(
                            value=owner.T_c_in_period[n][j],
                            ub=_free.hottest(owner, "cold", n, j),
                            lb=_free.coldest(owner, "cold", n, j),
                        )
                        if owner.z_allowed[i][j][k] > 0
                        # Warm start writes the stage outlet temperature
                        # here: evolution starts an added match from it.
                        else owner.m.Param(value=0)
                    )
                    for k in range(owner.S)
                ]
                for i in range(owner.I)
            ]
            for j in range(owner.J)
        ]
        for n in range(owner.N_periods)
    ]
    owner.X = owner.X_by_period[0]
    owner.Y = owner.Y_by_period[0]
    owner.T_h_out_x = owner.T_h_out_x_by_period[0]
    owner.T_c_out_y = owner.T_c_out_y_by_period[0]

    _piecewise._set_piecewise_match_outlet_equations(owner)

    if owner.values_only:
        return
    for n in range(owner.N_periods):
        _ = [
            (
                owner.m.Equation(
                    owner.theta_1_by_period[n][i][j][k]
                    <= (
                        owner.T_h_by_period[n][i][k]
                        - owner.T_c_out_y_by_period[n][j][i][k]
                    )
                    + owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.theta_2_by_period[n][i][j][k]
                    <= (
                        owner.T_h_out_x_by_period[n][i][j][k]
                        - owner.T_c_by_period[n][j][k + 1]
                    )
                    + owner.M_ij_period[n][i][j] * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.Q_r_by_period[n][i][j][k]
                    - owner.X_by_period[n][i][j][k]
                    * _free.cp(owner, "hot", n, i)
                    * (
                        owner.T_h_by_period[n][i][k]
                        - owner.T_h_out_x_by_period[n][i][j][k]
                    )
                    == 0.0
                )
                if owner.z_allowed[i][j][k] > 0
                and not _piecewise._hot_parent_segmented(owner, i)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.Q_r_by_period[n][i][j][k]
                    - owner.Y_by_period[n][j][i][k]
                    * _free.cp(owner, "cold", n, j)
                    * (
                        owner.T_c_out_y_by_period[n][j][i][k]
                        - owner.T_c_by_period[n][j][k + 1]
                    )
                    == 0.0
                )
                if owner.z_allowed[i][j][k] > 0
                and not _piecewise._cold_parent_segmented(owner, j)
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.m.sum([owner.X_by_period[n][i][j][k] for j in range(owner.J)])
                    == 1.0
                )
                if sum(owner.z_allowed[i][j][k] for j in range(owner.J)) > 0
                else None
            )
            for k in range(owner.S)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.m.sum([owner.Y_by_period[n][j][i][k] for i in range(owner.I)])
                    == 1.0
                )
                if sum(owner.z_allowed[i][j][k] for i in range(owner.I)) > 0
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
        ]


def set_dqda_equations(owner) -> None:
    """Apply the source TDM minimum dQ/dA restriction."""

    if getattr(owner, "N_periods", 1) > 1:
        owner.min_dqda_int = build_index_grid(
            lambda n, i, j, k: (
                owner.m.Intermediate(
                    owner.min_dqda
                    * (owner.T_h_by_period[n][i][k] - owner.T_c_by_period[n][j][k + 1])
                    - owner.theta_1_by_period[n][i][j][k]
                    * owner.theta_2_by_period[n][i][j][k]
                    * owner.U_r_period[n][i][j],
                )
                if _runs(owner, n, i, j, k)
                else None
            ),
            (owner.N_periods, owner.I, owner.J, owner.S),
        )
        owner.min_dQ_dA_eqn = [
            (
                owner.m.Equation(
                    owner.min_dqda_int[n][i][j][k]
                    <= owner.min_dqda
                    * owner.M_ij_period[n][i][j]
                    * (1 - owner.z[i][j][k])
                )
                if _runs(owner, n, i, j, k)
                else None
            )
            for n in range(owner.N_periods)
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        return

    owner.min_dqda_int = build_index_grid(
        lambda i, j, k: (
            owner.m.Intermediate(
                owner.min_dqda * (owner.T_h[i][k] - owner.T_c[j][k + 1])
                - owner.theta_1[i][j][k] * owner.theta_2[i][j][k] * owner.U_r[i][j],
            )
            if owner.z_allowed[i][j][k] > 0
            else None
        ),
        (owner.I, owner.J, owner.S),
    )
    owner.min_dQ_dA_eqn = [
        (
            owner.m.Equation(
                owner.min_dqda_int[i][j][k]
                <= owner.min_dqda * owner.M_ij[i][j] * (1 - owner.z[i][j][k])
            )
            if owner.z_allowed[i][j][k] > 0
            else None
        )
        for k in range(owner.S)
        for j in range(owner.J)
        for i in range(owner.I)
    ]


def _runs(owner, n: int, i: int, j: int, k: int) -> bool:
    """Whether allowed match ``(i, j, k)`` can carry duty in period ``n``.

    A match is allowed when it can run in some period; in a period where
    its supply temperatures are too close for its approach its duty bound
    is zero, and its approach temperatures stay constants with no
    constraints, so their bounds cannot cross.
    """
    return owner.z_allowed[i][j][k] > 0 and owner.Q_max_period[n][i][j] > owner.tol
