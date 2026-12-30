"""StageWise result post-processing and benefit ranking."""

from __future__ import annotations

from operator import is_not

import numpy as np

from ...solver.piecewise import branch_fractions
from .._base import alpha as _alpha
from .._base import area as _area
from .._base import piecewise as _piecewise
from .._base.costing import set_period_totals_and_costs
from .._base.values import _value
from . import free_streams as _free
from . import staged_utilities as _staged

# How far (K) a solved stage boundary may lie from the temperature its duties
# give: what the checks on an extracted network allow.
_BOUNDARY_TOLERANCE = 1e-3


def get_post_process(owner) -> None:
    """Extract source post-process arrays after a successful solve."""

    if owner.mSuccess != 1:
        return
    owner._get_multiperiod_post_process()


def settle_boundaries(owner) -> None:
    """Put each stream's stage boundaries where its solved duties leave it.

    A solver may report another temperature at a boundary the stream reaches
    unchanged, against the model's own balances. Only a stream of one line
    whose recovery matches alone change its temperature is settled.
    """

    for n in range(owner.N_periods):
        duties = owner.Q_r_by_period[n]
        for i in range(owner.I):
            if _settles(owner, "hot", n, i):
                _settle(
                    owner.T_h_by_period[n][i],
                    [
                        -sum(_value(duties[i][j][k]) for j in range(owner.J))
                        / owner.f_h_period[n][i]
                        for k in range(owner.S)
                    ],
                )
        for j in range(owner.J):
            if _settles(owner, "cold", n, j):
                _settle(
                    owner.T_c_by_period[n][j][::-1],
                    [
                        sum(_value(duties[i][j][k]) for i in range(owner.I))
                        / owner.f_c_period[n][j]
                        for k in reversed(range(owner.S))
                    ],
                )


def _settles(owner, side: str, n: int, index: int) -> bool:
    """Whether a stream's recovery duties alone give its boundaries: it runs,
    is one line, does not move in the model and has no utility between
    stages."""

    if side == "hot":
        flow = owner.f_h_period[n][index]
        segmented = _piecewise._hot_parent_segmented(owner, index)
        mids, ends = owner.T_h_mid_by_period, owner.T_h_by_period
    else:
        flow = owner.f_c_period[n][index]
        segmented = _piecewise._cold_parent_segmented(owner, index)
        mids, ends = owner.T_c_mid_by_period, owner.T_c_by_period
    return not (
        flow <= 0.0
        or segmented
        or _free.is_free(owner, side, index)
        or any(map(is_not, mids[n][index], ends[n][index]))
    )


def _settle(boundaries, changes) -> None:
    """Walk a stream from its inlet by each stage's temperature change."""

    temperature = _value(boundaries[0])
    for boundary, change in zip(boundaries[1:], changes, strict=True):
        temperature += change
        if abs(_value(boundary) - temperature) > _BOUNDARY_TOLERANCE:
            boundary.set_value(temperature, skip_validation=True)


def _get_multiperiod_post_process(owner) -> None:
    q_r = [
        [
            [
                [_value(owner.Q_r_by_period[n][i][j][k]) for k in range(owner.S)]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        for n in range(owner.N_periods)
    ]
    q_h, q_c = _area.solved_utility_duties(owner)

    owner.z = [
        [
            [
                [
                    (
                        1
                        if max(q_r[n][i][j][k] for n in range(owner.N_periods))
                        > owner.tol
                        else 0
                    )
                ]
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
        for i in range(owner.I)
    ]
    owner.z_hu, owner.z_cu = _area.used_utility_matches(owner, q_h, q_c)
    owner.n_recovery_units = sum(
        _value(owner.z[i][j][k])
        for k in range(owner.S)
        for j in range(owner.J)
        for i in range(owner.I)
    )
    _staged.post_process_staged_utilities(owner)
    owner.n_hu_units = (
        sum(flag[0] for row in owner.z_hu for flag in row) + owner.n_hs_units
    )
    owner.n_cu_units = (
        sum(flag[0] for row in owner.z_cu for flag in row) + owner.n_cs_units
    )
    owner.n_units = owner.n_recovery_units + owner.n_hu_units + owner.n_cu_units

    _set_solved_approaches(owner, q_r)
    # An inactive match has no log-mean, so its approaches are not read: on
    # a large network nearly every slot is inactive.
    owner.LMTD_r_by_period = [
        [
            [
                [
                    (
                        _area._post_process_lmtd(
                            owner,
                            _value(owner.theta_1_by_period[n][i][j][k]),
                            _value(owner.theta_2_by_period[n][i][j][k]),
                            _value(owner.z[i][j][k]),
                            formula_allowed=False,
                        )
                        if _value(owner.z[i][j][k]) > owner.tol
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
    owner.area_r_by_period = [
        [
            [
                [
                    (
                        q_r[n][i][j][k]
                        / owner.U_r_period[n][i][j]
                        / owner.LMTD_r_by_period[n][i][j][k]
                        if owner.LMTD_r_by_period[n][i][j][k] > owner.tol
                        and q_r[n][i][j][k] > owner.tol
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

    _area.set_utility_lmtd_and_areas(owner, q_h, q_c)

    owner.LMTD_r = owner.LMTD_r_by_period[0]
    owner.area_r = [
        [
            [
                max(owner.area_r_by_period[n][i][j][k] for n in range(owner.N_periods))
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
        for i in range(owner.I)
    ]
    _area._apply_segment_recovery_areas(owner, q_r)

    set_period_totals_and_costs(
        owner,
        _staged.with_staged_duties(owner, q_h, "hot"),
        _staged.with_staged_duties(owner, q_c, "cold"),
        q_r,
    )
    owner.unit_cost_total = owner.unit_cost[0] * owner.n_recovery_units
    owner.utility_unit_cost_total = owner.unit_cost[0] * (
        owner.n_hu_units + owner.n_cu_units
    )

    owner.dqda = period_weighted_dqda(owner, q_r)
    # Only benefit ranking reads alpha, and most solved models are never
    # ranked, so the alpha solve waits for _solve_ranking_alpha.
    owner._ranking_alpha_pending = True

    owner.TAC_model = owner.solver_run.objective_value
    owner.TAC = owner.capital_cost_value + owner.weighted_operating_cost_value


def _set_solved_approaches(owner, q_r) -> None:
    """Raise a running match's approaches to its solved temperatures' own.

    The model only bounds an approach by the temperature difference at that
    end, so the solver may leave it smaller where area is free or where
    another period sets the shared area. Areas, dQ/dA and the extracted
    network then read the true differences. One a solver tolerance above its
    difference is kept.
    """

    hot_mids = getattr(owner, "T_h_mid_by_period", owner.T_h_by_period)
    cold_mids = getattr(owner, "T_c_mid_by_period", owner.T_c_by_period)
    for n in range(owner.N_periods):
        for i in range(owner.I):
            for j in range(owner.J):
                for k in range(owner.S):
                    if q_r[n][i][j][k] <= owner.tol:
                        continue
                    if owner.non_isothermal_model:
                        hot_outlet = owner.T_h_out_x_by_period[n][i][j][k]
                        cold_outlet = owner.T_c_out_y_by_period[n][j][i][k]
                    else:
                        hot_outlet = hot_mids[n][i][k + 1]
                        cold_outlet = cold_mids[n][j][k]
                    for theta, hot, cold in (
                        (
                            owner.theta_1_by_period[n][i][j],
                            owner.T_h_by_period[n][i][k],
                            cold_outlet,
                        ),
                        (
                            owner.theta_2_by_period[n][i][j],
                            hot_outlet,
                            owner.T_c_by_period[n][j][k + 1],
                        ),
                    ):
                        difference = _value(hot) - _value(cold)
                        if _value(theta[k]) < difference:
                            theta[k].set_value(difference, skip_validation=True)


def period_weighted_dqda(owner, q_r) -> list[list[list[float]]]:
    """Every match's dQ/dA, averaged over periods by the period weights.

    Each period's dQ/dA is read from that period's approaches, temperatures
    and coefficient, as ``_base.area.recovered_value`` weights a match's
    recovered value; one period gives that period's dQ/dA.
    """

    weights = [float(weight) for weight in owner.period_weights]
    total = sum(weights)
    dqda = [
        [[0.0 for _k in range(owner.S)] for _j in range(owner.J)]
        for _i in range(owner.I)
    ]
    hot_segmented = [
        _piecewise._solver_parent_is_segmented(owner, "hot", i) for i in range(owner.I)
    ]
    cold_segmented = [
        _piecewise._solver_parent_is_segmented(owner, "cold", j) for j in range(owner.J)
    ]
    for n in range(owner.N_periods):
        share = weights[n] / (total if total > 0.0 else 1.0)
        if share == 0.0:
            continue
        for i in range(owner.I):
            for j in range(owner.J):
                for k in range(owner.S):
                    dqda[i][j][k] += share * _period_dqda(
                        owner, q_r, n, i, j, k, hot_segmented[i] or cold_segmented[j]
                    )
    return dqda


def _period_dqda(owner, q_r, n, i, j, k, segmented) -> float:
    """Match ``(i, j, k)``'s dQ/dA in period ``n``."""

    # A temperature depends on its stream and stage boundary only.
    hot_temperature = _value(owner.T_h_by_period[n][i][k])
    cold_temperature = _value(owner.T_c_by_period[n][j][k + 1])
    driving_force = hot_temperature - cold_temperature
    duty = float(q_r[n][i][j][k])
    if duty > 0.0 and driving_force > 0.0:
        dqda = (
            _value(owner.theta_1_by_period[n][i][j][k])
            * _value(owner.theta_2_by_period[n][i][j][k])
            * owner.U_r_period[n][i][j]
        ) / driving_force
    elif driving_force > 0.0:
        dqda = owner.U_r_period[n][i][j] * driving_force
    else:
        return 0.0
    if not segmented:
        return dqda
    hot_share, cold_share = (
        _area.split_shares(owner, q_r, n, i, j, k, branch_fractions)
        if duty > 0.0
        else (1.0, 1.0)
    )
    exact_dqda = _area._segment_exact_dqda(
        owner,
        period_index=n,
        hot_parent_index=i,
        cold_parent_index=j,
        duty=duty,
        hot_inlet_temperature=hot_temperature,
        cold_inlet_temperature=cold_temperature,
        hot_share=hot_share,
        cold_share=cold_share,
    )
    return dqda if exact_dqda is None else exact_dqda


def get_lowest_benefit_HX(owner) -> list[list[int]]:
    """Return the active exchanger with the lowest source net benefit."""

    return owner.get_lowest_benefit_HX_candidates(1)


def _solve_ranking_alpha(owner) -> None:
    """Solve alpha and alpha-weighted dQ/dA once, when a ranking first needs them."""

    if not getattr(owner, "_ranking_alpha_pending", False):
        return
    owner._ranking_alpha_pending = False
    alpha = owner.get_alpha_values()
    # A failed alpha solve is not cached; rank with neutral alpha instead.
    owner.alpha = alpha if alpha is not None else []
    owner.alpha_dqda = [
        [
            [
                _alpha.alpha_value(owner, i, j, k) * owner.dqda[i][j][k]
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
        for i in range(owner.I)
    ]


def get_lowest_benefit_HX_candidates(owner, limit: int) -> list[list[int]]:
    """Return active exchangers sorted by ascending source net benefit."""

    _solve_ranking_alpha(owner)

    owner.net_benefit = np.array(
        [
            [[0.0 for _k in range(owner.S)] for _j in range(owner.J)]
            for _i in range(owner.I)
        ]
    )
    candidates: list[tuple[float, int, list[int]]] = []
    order = 0
    for k in range(owner.S):
        for j in range(owner.J):
            for i in range(owner.I):
                if owner._active_binary_value(owner.z[i][j][k]) > owner.tol:
                    owner.net_benefit[i][j][k] = _area.recovered_value(
                        owner, i, j, k
                    ) * _alpha.alpha_value(owner, i, j, k) - (
                        owner.unit_cost[0]
                        + owner.A_coeff[0] * (owner.area_r[i][j][k] ** owner.A_exp[0])
                    )
                    candidates.append(
                        (float(owner.net_benefit[i][j][k]), order, [i, j, k])
                    )
                order += 1
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [position for _benefit, _order, position in candidates[: int(limit)]]


def get_max_benefit_HX(owner) -> list[list[int]]:
    """Return the inactive feasible exchanger with the highest alpha-dQ/dA."""

    return owner.get_max_benefit_HX_candidates(1)


def get_max_benefit_HX_candidates(owner, limit: int) -> list[list[int]]:
    """Return inactive feasible exchangers sorted by descending alpha-dQ/dA."""

    _solve_ranking_alpha(owner)

    owner.net_benefit = np.array(
        [
            [[0.0 for _k in range(owner.S)] for _j in range(owner.J)]
            for _i in range(owner.I)
        ]
    )
    candidates: list[tuple[float, int, list[int]]] = []
    order = 0
    for k in range(owner.S):
        for j in range(owner.J):
            for i in range(owner.I):
                if (
                    owner._active_binary_value(owner.z[i][j][k]) <= owner.tol
                    and owner.alpha_dqda[i][j][k] > 0.0
                    and owner.z_feasible[i][j][k]
                ):
                    candidates.append(
                        (-float(owner.alpha_dqda[i][j][k]), order, [i, j, k])
                    )
                order += 1
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [position for _benefit, _order, position in candidates[: int(limit)]]
