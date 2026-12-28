"""StageWise preprocessing owned by the StageWise model."""

from __future__ import annotations

import numpy as np

from .._base import approach as _approach
from .._base import chillers as _chillers
from .._base import default_utilities as _defaults
from .._base import piecewise as _piecewise
from . import free_streams as _free


def set_preprocessing(owner) -> None:
    """Pre-process SynHEAT superstructure parameters for all states."""

    owner.S = owner.stages
    owner.K = owner.S + 1
    owner.I = owner.f_h_period.shape[1]
    owner.J = owner.f_c_period.shape[1]

    owner.Qtot_sh_period = np.array(
        [
            [
                _piecewise._parent_profile_duty(
                    owner,
                    "hot",
                    n,
                    i,
                    owner.T_h_in_period[n][i],
                    owner.T_h_out_period[n][i],
                    owner.f_h_period[n][i],
                )
                for i in range(owner.I)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    owner.Qtot_sc_period = np.array(
        [
            [
                _piecewise._parent_profile_duty(
                    owner,
                    "cold",
                    n,
                    j,
                    owner.T_c_in_period[n][j],
                    owner.T_c_out_period[n][j],
                    owner.f_c_period[n][j],
                )
                for j in range(owner.J)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    owner.Qtot_sh = np.max(owner.Qtot_sh_period, axis=0)
    owner.Qtot_sc = np.max(owner.Qtot_sc_period, axis=0)

    owner.U_r_period = np.array(
        [
            [
                [
                    1 / (1 / owner.htc_h_period[n][i] + 1 / owner.htc_c_period[n][j])
                    for j in range(owner.J)
                ]
                for i in range(owner.I)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    owner.U_hu_period, owner.U_cu_period = _utility_heat_transfer_coefficients(owner)
    owner.U_r = owner.U_r_period[0].copy()
    owner.U_hu = owner.U_hu_period[0].copy()
    owner.U_cu = owner.U_cu_period[0].copy()

    # A free stream's bounds hold at every corner of its box.
    _free.index_boxes(owner)
    duty_bounds = np.array(
        [
            [
                [
                    max(
                        *(
                            _piecewise._recovery_heat_upper_bound(
                                owner,
                                period_index=n,
                                hot_index=i,
                                cold_index=j,
                                hot_total_duty=hot_duty,
                                cold_total_duty=cold_duty,
                                hot_cp=hot_cp,
                                cold_cp=cold_cp,
                                hot_supply=hot_supply,
                                cold_supply=cold_supply,
                            )
                            for hot_supply, _, hot_cp, hot_duty in _free.corners(
                                owner, "hot", n, i
                            )
                            for cold_supply, _, cold_cp, cold_duty in _free.corners(
                                owner, "cold", n, j
                            )
                        ),
                        0.0,
                    )
                    for j in range(owner.J)
                ]
                for i in range(owner.I)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    owner.Q_max = np.max(duty_bounds, axis=0)
    # Python floats, as M_ij_period below: the bound multiplies z in Q <= Q_max * z.
    owner.Q_max_period = duty_bounds.tolist()
    big_m = np.array(
        [
            [
                [
                    max(
                        max(
                            abs(hot_in - cold_in),
                            abs(hot_in - cold_out),
                            abs(hot_out - cold_in),
                            abs(hot_out - cold_out),
                        )
                        for hot_in, hot_out, _, _ in _free.corners(owner, "hot", n, i)
                        for cold_in, cold_out, _, _ in _free.corners(
                            owner, "cold", n, j
                        )
                    )
                    + _approach._recovery_approach_temperature(owner, i, j, n)
                    for j in range(owner.J)
                ]
                for i in range(owner.I)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    owner.M_ij = np.max(big_m, axis=0)
    # Python floats, not NumPy scalars: M * (1 - z) with a NumPy M goes
    # through NumPy's ufunc dispatch before Pyomo builds the term.
    owner.M_ij_period = big_m.tolist()

    owner.z_feasible = [
        [
            [
                (
                    1
                    if max(owner.Q_max_period[n][i][j] for n in range(owner.N_periods))
                    > owner.tol
                    else 0
                )
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
        for i in range(owner.I)
    ]
    groups = getattr(owner, "stream_groups", None)
    if groups is not None:
        hot_groups, cold_groups = groups
        for i in range(owner.I):
            for j in range(owner.J):
                if hot_groups[i] != cold_groups[j]:
                    owner.z_feasible[i][j] = [0] * owner.S
    # ``HENS_FORBIDDEN_MATCHES``: hot by cold, present only when the option
    # names a recovery match (``solver/arrays.py``).
    forbidden = getattr(owner, "forbidden_recovery", None)
    if forbidden is not None:
        for i in range(owner.I):
            for j in range(owner.J):
                if forbidden[i][j]:
                    owner.z_feasible[i][j] = [0] * owner.S
    owner.z_hu_feasible, owner.z_cu_feasible = _defaults.match_feasibility(owner)
    for s, u in _chillers.idle_chillers(owner):
        owner.z_cu_feasible[s][u] = 0
    _free.refuse_unsupported(owner)


def _utility_heat_transfer_coefficients(owner) -> tuple[np.ndarray, np.ndarray]:
    """Return heater U ``[period][cold][utility]`` and cooler U ``[period][hot][u]``."""
    hot = np.array(
        [
            [
                [
                    1 / (1 / owner.htc_hu_period[n][u] + 1 / owner.htc_c_period[n][j])
                    for u in range(owner.NHU)
                ]
                for j in range(owner.J)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    cold = np.array(
        [
            [
                [
                    1 / (1 / owner.htc_h_period[n][i] + 1 / owner.htc_cu_period[n][u])
                    for u in range(owner.NCU)
                ]
                for i in range(owner.I)
            ]
            for n in range(owner.N_periods)
        ],
        dtype=float,
    )
    return hot, cold
