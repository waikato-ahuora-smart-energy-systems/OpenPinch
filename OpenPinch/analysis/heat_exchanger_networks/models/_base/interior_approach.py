"""The approach inside a match on a segmented stream, as lazy cuts.

A segmented stream stays one stream in design, so a match along it holds
the approach wherever its profile kinks, not only at its two ends. Checking
that exactly is bilinear in the branch's share of each stream's stage heat,
so a model holds the ends and checks each solution here, cutting the pairs
that cross; the solve loop solves again while it cuts
(``execution._solve_and_post_process``). The model needs the isothermal
stage temperatures (``T_h_by_period``, ``T_h_mid_by_period``,
``T_c_by_period``, ``T_c_mid_by_period``) and match binaries ``z``. With
integers a cut is switched by binaries for where the boundary lies; without
(network evolution, whose topology is fixed) it holds in the stage that
crossed.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from ...solver import piecewise as _curves
from ...solver.arrays import pair_minimum_approach
from .._stagewise import free_streams as _free
from ..thermal_profiles import smooth_clip, smooth_max0
from . import piecewise as _piecewise
from .values import _pyomo_value, _solver_value

_HEAT_ROUNDING = 1e-5
"""Share of a stream's heat over which a kink is rounded into its branch."""

_CUT_TOLERANCE = 1e-6
"""Kelvin a solved match may fall short of its approach inside by rounding."""


def _branch_ends(owner, n: int, i: int, j: int, k: int) -> tuple:
    """The match's hot inlet and outlet and cold inlet and outlet
    temperatures in stage ``k``: the stage's own in the isothermal model,
    each branch's outlet in the non-isothermal one."""

    # The branch outlets of the model that has them: the pinch design side
    # takes non_isothermal_model from the same settings but has stage
    # temperatures only.
    if hasattr(owner, "T_h_out_x_by_period"):
        return (
            owner.T_h_by_period[n][i][k],
            owner.T_h_out_x_by_period[n][i][j][k],
            owner.T_c_by_period[n][j][k + 1],
            owner.T_c_out_y_by_period[n][j][i][k],
        )
    return (
        owner.T_h_by_period[n][i][k],
        owner.T_h_mid_by_period[n][i][k + 1],
        owner.T_c_by_period[n][j][k + 1],
        owner.T_c_mid_by_period[n][j][k],
    )


def _within(profile, temperature: float) -> float:
    """``temperature`` held to the profile's range. A branch end is bounded
    by its stream's supply and target temperatures, and a solver holds a
    bound to a relative tolerance only (Ipopt: 1e-8 of its size, 4e-6 K at
    140 degC), so a solved end can sit that far past the profile's."""

    ends = (float(profile.temperatures_in[0]), float(profile.temperatures_out[-1]))
    return min(max(temperature, min(ends)), max(ends))


def _solved_profile(owner, side: str, index: int, n: int):
    """A stream's profile in period ``n`` as the solution holds it: between
    its supply and target, a free stream's where the solution moved it, a
    free tail's down to its floor (a branch may end anywhere on it)."""
    ends = (
        (owner.T_h_in_period[n][index], owner.T_h_out_period[n][index])
        if side == "hot"
        else (owner.T_c_in_period[n][index], owner.T_c_out_period[n][index])
    )
    if not _free.is_free(owner, side, index):
        return _curves.profile_from_solver_arrays(
            owner.solver_arrays, side=side, parent_index=index, period_index=n
        ).clipped(*ends)
    shift = _free.solved_shift(owner, side, n, index)
    if _free.tail(owner, side, index) is not None:
        return _curves.moved_profile(
            _free.stream_profile(owner, side, n, index),
            shift,
            _free.solved_scale(owner, side, n, index),
        )
    # A free stream's profile where the solution moved it.
    return _free.profile(owner, side, n, index).clipped(
        ends[0] + shift, ends[1] + shift
    )


def install_interior_cuts(owner, M_ij_period) -> None:
    """Check each solution of a model with a segmented stream.

    ``M_ij_period[n][i][j]`` is the pair's big-M on its approach.
    """

    if any(_piecewise._hot_parent_segmented(owner, i) for i in range(owner.I)) or any(
        _piecewise._cold_parent_segmented(owner, j) for j in range(owner.J)
    ):
        # Ordered, so a model of the same superstructure can replay them.
        owner._interior_cuts = {}
        owner._interior_constraints = {}
        owner._interior_big_m = M_ij_period
        # A partial of a module function, not a lambda: a worker process
        # sends its solved model back pickled.
        owner._add_lazy_cuts = partial(_add_interior_approach_cuts, owner, M_ij_period)


def _add_interior_approach_cuts(owner, M_ij_period) -> bool:
    """Cut a solution whose matches cross inside, at a segment boundary.

    Each solved match is checked at every segment boundary strictly inside
    it: the partner's temperature is the one at the same fraction of its own
    stage heat, counter-current. Where the approach fails, the match gets a
    linear cut for that boundary: with the boundary inside the hot branch,
    the boundary less the cold branch outlet must be at least the approach
    (inside a heating branch the cold side never exceeds its outlet); a cold
    boundary likewise against the hot branch outlet. The cut is
    conservative, so the model may serve the match with a stage boundary at
    the kink instead. Returns whether a cut was added, so the caller
    re-solves.
    """

    def value(variable) -> float:
        return _solver_value(owner, variable)

    def profile(side: str, index: int, n: int):
        return _solved_profile(owner, side, index, n)

    # Without integers a cut holds whatever the branch does next: one whose
    # boundary has left the branch and still binds is released first.
    added = False if owner.integers else _release_cuts_off_their_boundary(owner)
    for n in range(owner.N_periods):
        for k in range(owner.S):
            for i in range(owner.I):
                for j in range(owner.J):
                    # A match with duty has both streams active.
                    if not (
                        owner.z_allowed[i][j][k] > 0
                        and value(owner.Q_r_by_period[n][i][j][k]) > _CUT_TOLERANCE
                    ):
                        continue
                    hot, cold = profile("hot", i, n), profile("cold", j, n)
                    h_in, h_out, c_in, c_out = (
                        value(t) for t in _branch_ends(owner, n, i, j, k)
                    )
                    h_in, h_out = _within(hot, h_in), _within(hot, h_out)
                    c_in, c_out = _within(cold, c_in), _within(cold, c_out)
                    hot_span = hot.heat_at_temperature(h_out) - hot.heat_at_temperature(
                        h_in
                    )
                    cold_span = cold.heat_at_temperature(
                        c_out
                    ) - cold.heat_at_temperature(c_in)
                    for boundary in (float(t) for t in hot.temperatures_in[1:]):
                        if not h_out < boundary < h_in or hot_span <= 0.0:
                            continue
                        heat = hot.heat_at_temperature(boundary)
                        share = (heat - hot.heat_at_temperature(h_in)) / hot_span
                        partner_heat = (
                            cold.heat_at_temperature(c_out) - share * cold_span
                        )
                        partner = cold.temperature_at_heat(partner_heat)
                        # The segments meeting here set the approach, not
                        # the parent streams.
                        local = pair_minimum_approach(
                            hot.temperature_contribution_at_heat(heat),
                            cold.temperature_contribution_at_heat(partner_heat),
                        )
                        if boundary - partner < local - _CUT_TOLERANCE:
                            # The cut cannot know where the partner will
                            # sit, so it holds the partner's largest.
                            approach = pair_minimum_approach(
                                hot.temperature_contribution_at_heat(heat),
                                float(np.max(cold.temperature_contributions)),
                            )
                            added |= _cut_pair(
                                owner,
                                M_ij_period,
                                n,
                                i,
                                j,
                                k,
                                "hot",
                                # In the stream's given frame: the cut moves
                                # with a free stream's shift.
                                boundary - _free.solved_shift(owner, "hot", n, i),
                                approach,
                            )
                    for boundary in (float(t) for t in cold.temperatures_in[1:]):
                        if not c_in < boundary < c_out or cold_span <= 0.0:
                            continue
                        heat = cold.heat_at_temperature(boundary)
                        share = (heat - cold.heat_at_temperature(c_in)) / cold_span
                        partner_heat = hot.heat_at_temperature(h_out) - share * hot_span
                        partner = hot.temperature_at_heat(partner_heat)
                        local = pair_minimum_approach(
                            hot.temperature_contribution_at_heat(partner_heat),
                            cold.temperature_contribution_at_heat(heat),
                        )
                        if partner - boundary < local - _CUT_TOLERANCE:
                            approach = pair_minimum_approach(
                                float(np.max(hot.temperature_contributions)),
                                cold.temperature_contribution_at_heat(heat),
                            )
                            added |= _cut_pair(
                                owner,
                                M_ij_period,
                                n,
                                i,
                                j,
                                k,
                                "cold",
                                boundary - _free.solved_shift(owner, "cold", n, j),
                                approach,
                            )
    return added


def _release_cuts_off_their_boundary(owner) -> bool:
    """Release each active cut of a model without integers whose boundary
    the solved branch no longer spans and that still binds (its gap within
    1e-6 K of the approach). Returns whether one was released."""

    def value(variable) -> float:
        return _solver_value(owner, variable)

    released = False
    kept = getattr(owner, "_interior_kept", set())
    for key, constraint in getattr(owner, "_interior_constraints", {}).items():
        if not constraint.active or key in kept:
            continue
        n, i, j, k, side, _rounded = key
        boundary, approach = owner._interior_cuts[key]
        boundary += _free.solved_shift(owner, side, n, i if side == "hot" else j)
        h_in, h_out, c_in, c_out = (value(t) for t in _branch_ends(owner, n, i, j, k))
        if side == "hot":
            ends = (h_out, h_in)
            gap = boundary - c_out
        else:
            ends = (c_in, c_out)
            gap = h_out - boundary
        inside = ends[0] < boundary < ends[1]
        if not inside and gap <= approach + _CUT_TOLERANCE:
            constraint.deactivate()
            released = True
    return released


def _cut_pair(
    owner, M_ij_period, n, i, j, k, side: str, boundary: float, approach: float
) -> bool:
    """Cut the pair at ``boundary``. With integers, in every stage it may
    use: cut in one stage only, the match moves to the next and crosses
    there. Without, the topology is fixed, so in stage ``k`` alone."""

    stages = range(owner.S) if owner.integers else (k,)
    added = False
    for stage in stages:
        if owner.z_allowed[i][j][stage] > 0:
            added |= _cut(owner, M_ij_period, n, i, j, stage, side, boundary, approach)
    return added


def replay_interior_cuts(target, source) -> None:
    """Add ``source``'s interior approach cuts to ``target``, a model of the
    same superstructure, in the order they were made, so their variables
    line up."""

    for (n, i, j, k, side, _key), (boundary, approach) in getattr(
        source, "_interior_cuts", {}
    ).items():
        _cut(target, target._interior_big_m, n, i, j, k, side, boundary, approach)


def _partner_beside(owner, n: int, i: int, j: int, k: int, side: str, boundary: float):
    """The other stream's temperature beside ``boundary``, a kink of the
    match's ``side`` stream in its given frame, as a model expression.

    The two run counter-current, so the partner has as much of its own heat
    behind it, as a share, as the kinked branch has at the kink. A kink
    outside the branch counts as the branch's nearer end.
    """

    other = "cold" if side == "hot" else "hot"
    index, partner = (i, j) if side == "hot" else (j, i)
    curve = _modelled_curve(owner, side, n, index)
    rounding = _HEAT_ROUNDING * float(curve.total_duty)
    enters, leaves = _branch_heats(owner, side, n, i, j, k)
    kink = smooth_clip(curve.heat_at_temperature(boundary), enters, leaves, rounding)
    # The clip ends a hair below ``enters`` for a kink before the branch. Taken
    # as it is, that share is below 0, and the match could not go idle.
    passed = smooth_max0(kink - enters, rounding)
    whole = leaves - enters + rounding
    share = owner.m.Var(
        value=_pyomo_value(passed) / _pyomo_value(whole), lb=0.0, ub=1.0
    )
    owner.m.Equation(share * whole == passed)
    h_in, h_out, c_in, c_out = _branch_ends(owner, n, i, j, k)
    near, far = (c_out, c_in) if side == "hot" else (h_out, h_in)
    beside = near + share * (far - near)
    if not (
        _piecewise._cold_parent_segmented(owner, partner)
        if other == "cold"
        else _piecewise._hot_parent_segmented(owner, partner)
    ):
        return beside

    # Both streams bend: the partner's temperature is on its own curve.
    curve = _modelled_curve(owner, other, n, partner)
    total = float(curve.total_duty)
    far, near = _branch_heats(owner, other, n, i, j, k)
    heat = owner.m.Var(
        value=min(max(_pyomo_value(near + share * (far - near)), 0.0), total),
        lb=0.0,
        ub=total,
    )
    owner.m.Equation(heat == near + share * (far - near))
    temperature = owner.m.Var(value=_pyomo_value(beside))
    _piecewise._register_piecewise_mapping(
        owner,
        _curves.add_piecewise_temperature_mapping(
            owner.m,
            heat,
            _free.unshifted(owner, other, n, partner, temperature),
            curve,
            integer_capable=False,
            initial_segment=curve.segment_index_at_heat(_pyomo_value(heat)),
        ),
    )
    return temperature


def _branch_heats(owner, side: str, n: int, i: int, j: int, k: int) -> tuple:
    """Where on its curve a match's segmented ``side`` stream enters the
    match and where its branch leaves it, in heat."""

    if side == "hot":
        stages = owner.Q_coordinate_h_by_period[n][i]
        outlets = getattr(owner, "Q_coordinate_h_out_x_by_period", None)
        return stages[k], stages[k + 1] if outlets is None else outlets[n][i][j][k]
    stages = owner.Q_coordinate_c_by_period[n][j]
    outlets = getattr(owner, "Q_coordinate_c_out_y_by_period", None)
    return stages[k + 1], stages[k] if outlets is None else outlets[n][j][i][k]


def _modelled_curve(owner, side: str, n: int, index: int):
    """The curve that a segmented stream's heats are positions on."""

    if _free.tail(owner, side, index) is not None:
        return _free.stream_profile(owner, side, n, index)
    ends = (
        (owner.T_h_in_period[n][index], owner.T_h_out_period[n][index])
        if side == "hot"
        else (owner.T_c_in_period[n][index], owner.T_c_out_period[n][index])
    )
    return _curves.profile_from_solver_arrays(
        owner.solver_arrays, side=side, parent_index=index, period_index=n
    ).clipped(*ends)


def _cut(
    owner, M_ij_period, n, i, j, k, side: str, boundary: float, approach: float
) -> bool:
    """Add the linear cut for one match, stage and segment boundary, once.
    ``boundary`` is in its stream's given frame; on a free stream that
    shifts the cut holds the boundary plus the shift variable."""

    key = (n, i, j, k, side, round(boundary, 9))
    if key in owner._interior_cuts:
        constraint = getattr(owner, "_interior_constraints", {}).get(key)
        if constraint is None or constraint.active:
            return False
        # Released, then crossed again: put back and kept for good.
        constraint.activate()
        if not hasattr(owner, "_interior_kept"):
            owner._interior_kept = set()
        owner._interior_kept.add(key)
        return True
    owner._interior_cuts[key] = (boundary, approach)
    m = owner.m
    big = M_ij_period[n][i][j]
    h_in, h_out, c_in, c_out = _branch_ends(owner, n, i, j, k)
    index = i if side == "hot" else j
    given = boundary
    if _free.shifts(owner, side, index):
        boundary = boundary + _free.shift(owner, side, n, index)
    gap = boundary - c_out if side == "hot" else h_out - boundary
    if not owner.integers:
        if getattr(owner, "solver", None) == "ipopt-pyomo":
            partner = _partner_beside(owner, n, i, j, k, side, given)
            gap = boundary - partner if side == "hot" else partner - boundary
        # The stage crossed with the boundary inside the branch; the cut
        # holds there until the branch leaves the boundary, so it is kept
        # to be released (``_release_cuts_off_their_boundary``).
        owner._interior_constraints[key] = m.Equation(
            gap >= approach - big * (1 - owner.z[i][j][k])
        )
        return True
    # The stream's temperature range, over its box when it shifts.
    span = (
        _free.hottest(owner, side, n, index) - _free.coldest(owner, side, n, index)
    ) + 1.0
    ends = (h_in, h_out) if side == "hot" else (c_out, c_in)
    # 1 when the branch end is at or above the boundary: the boundary is
    # inside the branch when its upper end is above and its lower end not.
    flags = []
    for temperature in ends:
        flag = m.Var(value=0, lb=0, ub=1, integer=True)
        m.Equation(temperature - boundary <= span * flag)
        m.Equation(temperature - boundary >= -span * (1 - flag))
        flags.append(flag)
    upper, lower = flags
    m.Equation(
        gap >= approach - big * (1 - owner.z[i][j][k]) - big * (1 - upper) - big * lower
    )
    return True
