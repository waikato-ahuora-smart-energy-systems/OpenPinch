"""Approach-temperature and match-restriction equations for base HEN models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ...solver.arrays import MINIMUM_PAIR_APPROACH, pair_minimum_approach
from . import utility_axis as _utility_axis
from . import values as _values


def _set_minimum_approach_temperatures(model) -> None:
    """Derive pair-specific approach limits from stream contributions.

    Heaters are ``dT_hu_period[period][utility][cold]`` and coolers
    ``dT_cu_period[period][hot][utility]``, the orientation of the recovery
    pairs. A model with no utility on a side gets one at ``dTmin / 2``. Each
    pair is the sum of its two contributions, floored on the pair
    (``pair_minimum_approach``).
    """

    def contributions(values):
        return [float(value) for value in values] or [model.dTmin / 2.0]

    model.dT_r_period = np.array(
        [
            [
                [
                    pair_minimum_approach(
                        model.T_h_cont_period[n][i], model.T_c_cont_period[n][j]
                    )
                    for j in range(len(model.T_c_cont_period[n]))
                ]
                for i in range(len(model.T_h_cont_period[n]))
            ]
            for n in range(model.N_periods)
        ],
        dtype=float,
    )
    model.dT_hu_period = np.array(
        [
            [
                [
                    pair_minimum_approach(utility, cold)
                    for cold in model.T_c_cont_period[n]
                ]
                for utility in contributions(model.T_hu_cont_period[n])
            ]
            for n in range(model.N_periods)
        ],
        dtype=float,
    )
    model.dT_cu_period = np.array(
        [
            [
                [
                    pair_minimum_approach(hot, utility)
                    for utility in contributions(model.T_cu_cont_period[n])
                ]
                for hot in model.T_h_cont_period[n]
            ]
            for n in range(model.N_periods)
        ],
        dtype=float,
    )
    model.dT_hu_min_period = utility_minimum_approach_by_period(model, "hot")
    model.dT_cu_min_period = utility_minimum_approach_by_period(model, "cold")
    model.dT_r = model.dT_r_period[0].copy()
    model.dT_hu = model.dT_hu_period[0].copy()
    model.dT_cu = model.dT_cu_period[0].copy()


def _recovery_approach_temperature(
    model,
    i: int,
    j: int,
    period_idx: int = 0,
) -> float:
    if not hasattr(model, "dT_r"):
        return float(model.dTmin)
    if hasattr(model, "dT_r_period"):
        return float(model.dT_r_period[period_idx][i][j])
    return float(model.dT_r[i][j])


def _hot_utility_inlet_approach_temperature(
    model,
    j: int,
    u: int,
    period_idx: int,
) -> float:
    contribution = (
        model.T_hu_in_cont_by_period[period_idx][u]
        if hasattr(model, "T_hu_in_cont_by_period")
        else model.T_hu_cont_period[period_idx][u]
    )
    return pair_minimum_approach(contribution, model.T_c_cont_period[period_idx][j])


def _hot_utility_outlet_approach_temperature(
    model,
    j: int,
    u: int,
    period_idx: int,
    heat_duty: float | None = None,
):
    contribution = _utility_outlet_temperature_contribution(
        model,
        "hot",
        period_idx,
        match_index=j,
        utility=u,
        heat_duty=heat_duty,
    )
    return _floored_pair(contribution, model.T_c_cont_period[period_idx][j])


def _cold_utility_inlet_approach_temperature(
    model,
    i: int,
    u: int,
    period_idx: int,
) -> float:
    contribution = (
        model.T_cu_in_cont_by_period[period_idx][u]
        if hasattr(model, "T_cu_in_cont_by_period")
        else model.T_cu_cont_period[period_idx][u]
    )
    return pair_minimum_approach(model.T_h_cont_period[period_idx][i], contribution)


def _cold_utility_outlet_approach_temperature(
    model,
    i: int,
    u: int,
    period_idx: int,
    heat_duty: float | None = None,
):
    contribution = _utility_outlet_temperature_contribution(
        model,
        "cold",
        period_idx,
        match_index=i,
        utility=u,
        heat_duty=heat_duty,
    )
    return _floored_pair(model.T_h_cont_period[period_idx][i], contribution)


def _floored_pair(first, second):
    """The pair's minimum approach, floored when both sides are numbers.

    A segmented utility's outlet contribution at a duty the solver chooses is
    an expression of the model; its sum is returned as it is.
    """
    if _is_number(first) and _is_number(second):
        return pair_minimum_approach(first, second)
    return first + second


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.floating))


def _outlet_floor(model, side: str, period_idx: int, utility: int, partner, approach):
    """The pair floor a utility outlet needs as a constraint of its own.

    ``_floored_pair`` leaves an expression as its plain sum. That sum can
    fall below the floor only where the ``partner`` stream's contribution and
    the utility's least segment contribution do; there the floor is returned,
    to hold beside the sum. Elsewhere, and for a number, ``None``.
    """
    if _is_number(approach):
        return None
    least = float(
        np.min(_utility_segment_contributions(model, side, period_idx, utility))
    )
    if float(partner) + least >= MINIMUM_PAIR_APPROACH:
        return None
    return MINIMUM_PAIR_APPROACH


def _utility_outlet_temperature_contribution(
    model,
    side: str,
    period_idx: int,
    match_index: int,
    utility: int,
    heat_duty: float | None = None,
):
    if heat_duty is None and hasattr(
        model,
        f"T_{side[0]}u_out_cont_by_period",
    ):
        return getattr(model, f"T_{side[0]}u_out_cont_by_period")[period_idx][utility][
            match_index
        ]
    scalar = (
        model.T_hu_cont_period[period_idx][utility]
        if side == "hot"
        else model.T_cu_cont_period[period_idx][utility]
    )
    if heat_duty is None or not _utility_axis._utility_is_segmented(
        model, side, utility
    ):
        return float(scalar)

    from ...solver.piecewise import profile_from_solver_arrays

    profile = profile_from_solver_arrays(
        model.solver_arrays,
        side=f"{side}_utility",
        parent_index=utility,
        period_index=period_idx,
    )
    return profile.temperature_contribution_at_heat(heat_duty)


def _utility_solved_outlet_temperature(
    model,
    side: str,
    period_idx: int,
    match_index: int,
    utility: int,
    heat_duty: float | None = None,
):
    if heat_duty is None and hasattr(
        model,
        f"T_{side[0]}u_solved_out_by_period",
    ):
        return getattr(model, f"T_{side[0]}u_solved_out_by_period")[period_idx][
            utility
        ][match_index]
    if heat_duty is None or not _utility_axis._utility_is_segmented(
        model, side, utility
    ):
        return (
            model.T_hu_out_period[period_idx][utility]
            if side == "hot"
            else model.T_cu_out_period[period_idx][utility]
        )

    from ...solver.piecewise import profile_from_solver_arrays

    return profile_from_solver_arrays(
        model.solver_arrays,
        side=f"{side}_utility",
        parent_index=utility,
        period_index=period_idx,
    ).temperature_at_heat(heat_duty)


def _utility_segment_contributions(model, side: str, period_idx: int, u: int):
    values = model.solver_arrays.arrays[f"{side}_utility_segment_dt_cont_period"][
        period_idx, u
    ]
    count = int(model.solver_arrays.arrays[f"{side}_utility_segment_count"][u])
    return values[:count]


def _utility_max_temperature_contribution(
    model,
    side: str,
    period_idx: int,
    u: int,
) -> float:
    if not _utility_axis._utility_is_segmented(model, side, u):
        return float(
            model.T_hu_cont_period[period_idx][u]
            if side == "hot"
            else model.T_cu_cont_period[period_idx][u]
        )
    return float(np.max(_utility_segment_contributions(model, side, period_idx, u)))


def utility_minimum_approach_by_period(model, side: str) -> list:
    """Return the least approach any heater or cooler may have, by period.

    Hot utilities give ``[period][utility][cold stream]`` and cold utilities
    ``[period][hot stream][utility]``, the recovery pairs' orientation. A
    segmented utility's approach varies along it, so its least segment
    contribution bounds every terminal.
    """
    by_period = []
    for n in range(model.N_periods):
        if side == "hot":
            rows = [[float(value) for value in row] for row in model.dT_hu_period[n]]
            for u in range(len(rows)):
                if _utility_axis._utility_is_segmented(model, "hot", u):
                    least = float(
                        np.min(_utility_segment_contributions(model, "hot", n, u))
                    )
                    rows[u] = [
                        pair_minimum_approach(least, c)
                        for c in model.T_c_cont_period[n]
                    ]
        else:
            rows = [[float(value) for value in row] for row in model.dT_cu_period[n]]
            for u in range(len(rows[0]) if rows else 0):
                if _utility_axis._utility_is_segmented(model, "cold", u):
                    least = float(
                        np.min(_utility_segment_contributions(model, "cold", n, u))
                    )
                    for i, hot in enumerate(model.T_h_cont_period[n]):
                        rows[i][u] = pair_minimum_approach(hot, least)
        by_period.append(rows)
    return by_period


def utility_match_feasibility(owner) -> tuple[list[list[int]], list[list[int]]]:
    """Flag each (stream, utility) pair whose fixed end can meet its approach.

    A heater's utility inlet faces the cold stream's target, and a cooler's
    utility inlet the hot stream's target. Both temperatures are fixed, so a
    pair below its least approach there in any period the stream runs can
    never be used. A pair ``HENS_FORBIDDEN_MATCHES`` names is not used
    either.
    """

    def periods(side: str, index: int) -> list[int]:
        return [
            n for n in range(owner.N_periods) if _stream_active(owner, side, n, index)
        ]

    hot = [
        [
            int(
                all(
                    owner.T_hu_in_period[n][u] - owner.T_c_out_period[n][j]
                    >= owner.dT_hu_min_period[n][u][j] - owner.tol
                    for n in periods("cold", j)
                )
            )
            for u in range(owner.NHU)
        ]
        for j in range(owner.J)
    ]
    cold = [
        [
            int(
                all(
                    owner.T_h_out_period[n][i] - owner.T_cu_in_period[n][u]
                    >= owner.dT_cu_min_period[n][i][u] - owner.tol
                    for n in periods("hot", i)
                )
            )
            for u in range(owner.NCU)
        ]
        for i in range(owner.I)
    ]
    # ``HENS_FORBIDDEN_MATCHES``: masks by utility then stream, present only
    # when the option names a heater or cooler (``solver/arrays.py``).
    for flags, mask in (
        (hot, getattr(owner, "forbidden_hu", None)),
        (cold, getattr(owner, "forbidden_cu", None)),
    ):
        if mask is None:
            continue
        for stream, row in enumerate(flags):
            for u in range(len(row)):
                if mask[u][stream]:
                    row[u] = 0
    return hot, cold


def _stream_active(model, side: str, period_idx: int, index: int) -> bool:
    """Return whether a stream takes part in period ``period_idx``.

    Pinch-decomposition models flag a stream absent from their side of the
    pinch in a period (and clip it to 0 K); elsewhere a stream takes part in
    the periods where it has duty.
    """
    flags = getattr(model, f"z_{'i' if side == 'hot' else 'j'}_active_period", None)
    if flags is not None:
        return flags[period_idx][index] > 0
    duties = getattr(model, f"Qtot_s{'h' if side == 'hot' else 'c'}_period", None)
    return duties is None or duties[period_idx][index] > model.tol


def _set_multiperiod_utility_approach_equations(model) -> None:
    """Constrain both terminals of every heater and cooler.

    Each (stream, utility) pair is its own unit. Segmented utilities use the
    local segment contribution at each terminal; flat utilities use their
    single contribution.
    """
    for n in range(model.N_periods):
        for j in range(model.J):
            if not _stream_active(model, "cold", n, j):
                continue
            for u in range(model.NHU):
                if model.z_hu_allowed[j][u] <= 0:
                    continue
                _set_hot_utility_approach_equations(model, n, j, u)
        for i in range(model.I):
            if not _stream_active(model, "hot", n, i):
                continue
            for u in range(model.NCU):
                if model.z_cu_allowed[i][u] <= 0:
                    continue
                _set_cold_utility_approach_equations(model, n, i, u)


def _set_hot_utility_approach_equations(model, n: int, j: int, u: int) -> None:
    outlet_approach = _hot_utility_outlet_approach_temperature(model, j, u, n)
    outlet_difference = (
        model._utility_solved_outlet_temperature("hot", n, j, u)
        - model.T_c_by_period[n][j][0]
    )
    floor = _outlet_floor(
        model, "hot", n, u, model.T_c_cont_period[n][j], outlet_approach
    )
    maximum_approach = (
        _utility_max_temperature_contribution(model, "hot", n, u)
        + model.T_c_cont_period[n][j]
    )
    big_m = max(
        abs(model.T_hu_in_period[n][u] - model.T_c_out_period[n][j]),
        abs(model.T_hu_in_period[n][u] - model.T_c_in_period[n][j]),
        abs(model.T_hu_out_period[n][u] - model.T_c_out_period[n][j]),
        abs(model.T_hu_out_period[n][u] - model.T_c_in_period[n][j]),
    ) + max(maximum_approach, float(model.dTmin))
    _set_terminal_approach_equations(
        model,
        match=model.z_hu[j][u],
        duty=model.Q_h_by_period[n][j][u],
        inlet_shortfall=_hot_utility_inlet_approach_temperature(model, j, u, n)
        - (model.T_hu_in_period[n][u] - model.T_c_out_period[n][j]),
        outlet_margin=outlet_difference - outlet_approach,
        outlet_floor_margin=None if floor is None else outlet_difference - floor,
        big_m=big_m,
    )


def _set_cold_utility_approach_equations(model, n: int, i: int, u: int) -> None:
    outlet_approach = _cold_utility_outlet_approach_temperature(model, i, u, n)
    outlet_difference = model.T_h_by_period[n][i][
        model.S
    ] - model._utility_solved_outlet_temperature("cold", n, i, u)
    floor = _outlet_floor(
        model, "cold", n, u, model.T_h_cont_period[n][i], outlet_approach
    )
    maximum_approach = model.T_h_cont_period[n][
        i
    ] + _utility_max_temperature_contribution(model, "cold", n, u)
    big_m = max(
        abs(model.T_h_in_period[n][i] - model.T_cu_out_period[n][u]),
        abs(model.T_h_in_period[n][i] - model.T_cu_in_period[n][u]),
        abs(model.T_h_out_period[n][i] - model.T_cu_out_period[n][u]),
        abs(model.T_h_out_period[n][i] - model.T_cu_in_period[n][u]),
    ) + max(maximum_approach, float(model.dTmin))
    _set_terminal_approach_equations(
        model,
        match=model.z_cu[i][u],
        duty=model.Q_c_by_period[n][i][u],
        inlet_shortfall=_cold_utility_inlet_approach_temperature(model, i, u, n)
        - (model.T_h_out_period[n][i] - model.T_cu_in_period[n][u]),
        outlet_margin=outlet_difference - outlet_approach,
        outlet_floor_margin=None if floor is None else outlet_difference - floor,
        big_m=big_m,
    )


def _set_terminal_approach_equations(
    model,
    *,
    match,
    duty,
    inlet_shortfall: float,
    outlet_margin,
    big_m: float,
    outlet_floor_margin=None,
) -> None:
    """Keep a heater's or cooler's two ends at their approach.

    The utility inlet faces the stream's fixed target, so ``inlet_shortfall``
    is a number; the other end moves with the stream. A binary ``match``
    relaxes both by big-M. A relaxed model fixes ``match``, so a unit whose
    fixed end falls short of its approach there can carry no duty. Its
    ``match`` can change after the model is built (a warm start sets it to
    the parent's flag), and the relaxed model has no other link from duty to
    ``match``, so the duty is also bounded by ``match``: a unit switched off
    carries no duty instead of duty at any temperature. ``outlet_floor_margin``
    is the moving end's margin over the pair floor, given where its approach
    is an expression that could fall below the floor (``_outlet_floor``); it
    is held like ``outlet_margin``.
    """
    if not _is_parameter(match):
        model.m.Equation(-inlet_shortfall >= -big_m * (1 - match))
    elif inlet_shortfall > model.tol:
        model.m.Equation(duty == 0)
        return
    else:
        model.m.Equation(duty <= duty.ub * match)
    model.m.Equation(outlet_margin >= -big_m * (1 - match))
    if outlet_floor_margin is not None:
        model.m.Equation(outlet_floor_margin >= -big_m * (1 - match))


def switch_on_idle_safe_utilities(model) -> None:
    """Switch on, in a relaxed model, each allowed utility that may sit idle.

    A warm start sets a relaxed model's fixed heater and cooler binaries to
    the parent's flags, and a unit switched off carries no duty, so evolution
    could never add one the parent lacked. A unit switched on keeps its
    moving end at approach even at zero duty, so only units whose outlet
    clears the stream's target by their approach in every period are switched
    back on; the others (a utility leaving below the stream's target) keep
    the parent's flag. Reported costs count units by their duty, so an idle
    unit left on costs nothing there.
    """

    for j, row in enumerate(model.z_hu):
        for u, flag in enumerate(row):
            if _switchable(flag, model.z_hu_allowed[j][u]) and all(
                _idle_margin(
                    model._utility_solved_outlet_temperature("hot", n, j, u),
                    model.T_c_out_period[n][j],
                    _hot_utility_outlet_approach_temperature(model, j, u, n),
                )
                >= -model.tol
                for n in range(model.N_periods)
                if _stream_active(model, "cold", n, j)
            ):
                _set_parameter(model, flag)
    for i, row in enumerate(model.z_cu):
        for u, flag in enumerate(row):
            if _switchable(flag, model.z_cu_allowed[i][u]) and all(
                _idle_margin(
                    model.T_h_out_period[n][i],
                    model._utility_solved_outlet_temperature("cold", n, i, u),
                    _cold_utility_outlet_approach_temperature(model, i, u, n),
                )
                >= -model.tol
                for n in range(model.N_periods)
                if _stream_active(model, "hot", n, i)
            ):
                _set_parameter(model, flag)


def _switchable(flag, allowed) -> bool:
    """A fixed binary, switched off, on an allowed unit."""

    return _is_parameter(flag) and float(flag.value) < 0.5 and allowed > 0


def _idle_margin(hot_end, cold_end, approach) -> float:
    """``hot_end - cold_end - approach``, or minus infinity if not a number."""

    try:
        return float(hot_end) - float(cold_end) - float(approach)
    except (TypeError, ValueError):
        return -math.inf


def _set_parameter(model, flag) -> None:
    _values._set_value(model, flag, 1.0)


def _is_parameter(value) -> bool:
    """Return whether a model value is fixed: a ``PyomoModel`` parameter."""

    return bool(getattr(value, "fixed", False))


def _weighted_state_average(model, values: Sequence[Any]) -> Any:
    """Return ``sum_s(w_s * value_s) / sum_s(w_s)`` for model expressions."""

    return (
        sum(float(model.period_weights[n]) * values[n] for n in range(model.N_periods))
        / model.period_weight_sum
    )


def set_match_restrictions(model, restrictions) -> None:
    """Apply inherited topology restrictions in the source array shape."""

    if restrictions is None:
        restrictions = [None, None, None]
    z_restriction, zhu_restriction, zcu_restriction = (
        restrictions[0],
        restrictions[1],
        restrictions[2],
    )

    if z_restriction is not None:
        if isinstance(z_restriction[0][0][0], int):
            model.z_allowed = [
                [
                    [
                        1 if z_restriction[i][j][k] > model.tol else 0
                        for k in range(model.S)
                    ]
                    for j in range(model.J)
                ]
                for i in range(model.I)
            ]
        elif isinstance(z_restriction[0][0][0], list):
            model.z_allowed = [
                [
                    [
                        1 if z_restriction[i][j][k][0] > model.tol else 0
                        for k in range(model.S)
                    ]
                    for j in range(model.J)
                ]
                for i in range(model.I)
            ]
        else:
            raise ValueError("Invalid restriction type")
    else:
        model.z_allowed = model.z_feasible

    model.z_hu_allowed = (
        _utility_restriction(model, zhu_restriction, model.J, model.NHU)
        if zhu_restriction is not None
        else model.z_hu_feasible
    )
    model.z_cu_allowed = (
        _utility_restriction(model, zcu_restriction, model.I, model.NCU)
        if zcu_restriction is not None
        else model.z_cu_feasible
    )


def _utility_restriction(model, restriction, streams: int, utilities: int):
    """Return ``[stream][utility]`` 0/1 flags from solved or given values."""

    def flag(value) -> int:
        number = _values._value(value)
        return 1 if number > model.tol else 0

    return [
        [flag(restriction[index][u]) for u in range(utilities)]
        for index in range(streams)
    ]
