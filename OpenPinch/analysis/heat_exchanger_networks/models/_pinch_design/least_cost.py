"""The least the utilities of a side placed by price can cost.

A bound no design of the side passes, so it can stop the solver at a design
that reaches it: the cheapest utilities that close the heat cascade of the
side's own streams, a linear programme over temperatures shifted by each
stream's contribution. The case's targets cannot give it: they may go by
temperature, and taking the cheapest level first is not the least cost beside
a sliding utility.
"""

from __future__ import annotations

import numpy as np

from ...solver.piecewise import profile_from_solver_arrays
from .._base import approach as _approach
from .._base import piecewise as _piecewise
from .._base import utility_axis as _utility_axis
from .._base import utility_caps as _caps
from .._base import utility_slices as _slices

# How far a side's cost may fall below the bound, as a share of it: more than
# the solver's rounding, less than the gap it stops at.
_FLOOR_SLACK = 1e-5


def least_utility_cost(owner) -> float | None:
    """The least a side placed by price can pay for its utilities.

    ``None`` where the side has no choice to make or no units between its
    stages, where it holds its levels, where the cheapest utilities include
    one in segments, whose cost this cannot tell closely, and where HiGHS
    cannot take the model.
    """

    side = "hot" if owner.pinch_loc == "above" else "cold"
    count = owner.NHU if side == "hot" else owner.NCU
    if (
        not owner.staged_utilities
        or owner.hold_utility_levels
        or count < 2
        or owner.solver != "highs"
    ):
        return None
    floors = []
    for n in range(owner.N_periods):
        prices, ranges = zip(*(_priced_range(owner, side, n, u) for u in range(count)))
        duties = _cheapest_duties(owner, side, n, prices, ranges)
        if duties is None or any(
            duties[u] > owner.tol
            and _utility_axis._utility_is_segmented(owner, side, u)
            for u in range(count)
        ):
            return None
        costs = np.asarray(prices) * duties
        floors.append(float(costs.sum() - _FLOOR_SLACK * np.abs(costs).sum()))
    return float(_approach._weighted_state_average(owner, floors))


def _cheapest_duties(owner, side: str, n: int, prices, ranges):
    """Each utility's duty (kW) in the cheapest cascade of period ``n``."""

    from scipy.optimize import linprog

    streams = _stream_pieces(owner, n)
    # Heat above each temperature: what the hot streams bring there must cover
    # the cold ones, counting a hot utility in and a cold one out.
    # A constant level steps there, so both sides of the step are held.
    temperatures = {t for piece in (*streams, *ranges) for t in piece[:2]}
    steps = [(t, at) for t in sorted(temperatures) for at in (False, True)]
    brought = np.array(
        [
            sum(duty * _share(low, high, *step) for low, high, duty in streams)
            for step in steps
        ]
    )
    served = np.array([[_share(*ends, *step) for ends in ranges] for step in steps])
    limits = [
        (indices, limit)
        for limited, indices, period, limit in _caps.utility_limits(owner)
        if limited == side and period == n
    ]
    together = np.zeros((len(limits), len(prices)))
    for row, (indices, _limit) in enumerate(limits):
        together[row, indices] = 1.0
    # All together they close the balance; slices keep the ratio of one flow.
    held = [np.ones(len(prices))]
    for sliced, (s, share_s), (t, share_t) in _slices.neighbouring_slices(owner):
        if sliced == side:
            ratio = np.zeros(len(prices))
            ratio[s], ratio[t] = share_t, -share_s
            held.append(ratio)
    sign = 1.0 if side == "hot" else -1.0
    balance = -sign * sum(duty for _low, _high, duty in streams)
    solved = linprog(
        prices,
        A_ub=np.vstack([-sign * served, together]),
        b_ub=[*brought, *(limit for _indices, limit in limits)],
        A_eq=np.array(held),
        b_eq=[max(balance, 0.0)] + [0.0] * (len(held) - 1),
        bounds=(0.0, None),
        method="highs",
    )
    return solved.x if solved.status == 0 else None


def _share(low: float, high: float, temperature: float, at: bool) -> float:
    """The share of heat between ``low`` and ``high`` above ``temperature``,
    with a constant level ``at`` that temperature or without it."""

    if low == high == temperature:
        return float(at)
    if temperature >= high:
        return 0.0
    return 1.0 if temperature <= low else (high - temperature) / (high - low)


def _stream_pieces(owner, n: int) -> list[tuple[float, float, float]]:
    """The side's streams in period ``n``, a segmented one segment by segment,
    as (low, high, duty): the ends shifted by the stream's contribution, a
    cold stream's duty negative."""

    pieces = []
    for i in range(owner.I):
        if owner.z_i_active_period[n][i]:
            shift = -owner.T_h_cont_period[n][i]
            ends = (owner.T_h_in_period[n][i], owner.T_h_out_period[n][i])
            pieces += _stretches(
                owner, "hot", n, i, ends, owner.Qtot_sh_period[n][i], shift
            )
    for j in range(owner.J):
        if owner.z_j_active_period[n][j]:
            shift = owner.T_c_cont_period[n][j]
            ends = (owner.T_c_in_period[n][j], owner.T_c_out_period[n][j])
            pieces += _stretches(
                owner, "cold", n, j, ends, -owner.Qtot_sc_period[n][j], shift
            )
    return pieces


def _stretches(owner, kind: str, n: int, index: int, ends, duty, shift):
    stretches = [(*ends, 1.0)]
    if _piecewise._solver_parent_is_segmented(owner, kind, index):
        profile = profile_from_solver_arrays(
            owner.solver_arrays, side=kind, parent_index=index, period_index=n
        ).clipped(*ends)
        stretches = zip(
            profile.temperatures_in,
            profile.temperatures_out,
            profile.duties / profile.total_duty,
        )
    for start, end, share in stretches:
        low, high = sorted((float(start + shift), float(end + shift)))
        yield low, high, float(duty * share)


def _priced_range(owner, side: str, n: int, u: int):
    """The utility's price and its (low, high) range, shifted.

    One in segments counts as if all its heat were at its inlet, where it does
    most, and at its least price and contribution.
    """

    hot = side == "hot"
    inlet = (owner.T_hu_in_period if hot else owner.T_cu_in_period)[n][u]
    if _utility_axis._utility_is_segmented(owner, side, u):
        profile = profile_from_solver_arrays(
            owner.solver_arrays,
            side=f"{side}_utility",
            parent_index=u,
            period_index=n,
        )
        price = np.min(profile.prices)
        contribution = np.min(profile.temperature_contributions)
        outlet = inlet
    else:
        price = _piecewise._utility_cost_expression(owner, side, n, 1.0, utility=u)
        contribution = (owner.T_hu_cont_period if hot else owner.T_cu_cont_period)[n][u]
        outlet = (owner.T_hu_out_period if hot else owner.T_cu_out_period)[n][u]
    shift = -contribution if hot else contribution
    low, high = sorted((float(inlet + shift), float(outlet + shift)))
    return float(price), (low, high)


__all__ = ["least_utility_cost"]
