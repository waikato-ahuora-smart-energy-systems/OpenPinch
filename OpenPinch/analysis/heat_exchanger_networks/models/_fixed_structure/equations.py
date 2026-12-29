"""The fixed-structure NLP's variables and equations: balances, recovery and
utility exchangers, utility caps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .._base import chillers as _chillers
from .._base import default_utilities as _defaults
from .._base import utility_caps as _caps
from ..thermal_profiles import smooth_clip
from .areas import (
    _common_areas,
    _installed_areas,
    _retrofit_areas,
)
from .common import (
    _sum,
)
from .preprocessing import (
    _off,
    _recovery_off,
    _utility_htc,
    stream_off,
    stream_profile,
    utility_off,
    utility_profile,
    utility_side_temperatures,
)
from .slices import (
    _SIZED_GOALS,
    _approach_var,
    _interior_approaches,
    _segments,
    _slice_area,
    _start_clip,
    _start_heat,
    _start_rest,
)
from .spec import (
    COOLER,
    HEATER,
)
from .start import (
    _clamp,
    _q_max,
    initial_point,
)

# A held level's duty stays within this share of its target (or of 1 kW),
# half the tolerance a network is checked against when it holds its levels.
LEVEL_BAND = 5e-4


def build_fixed_structure_equations(owner) -> None:
    """Create variables and constraints for every period."""

    for name in (
        "q_r",
        "q_u",
        "th_in",
        "th_out",
        "tc_in",
        "tc_out",
        "x",
        "y",
        "t_hx",
        "t_cy",
        "theta_r",
        "theta_u",
        "utility_in",
        "utility_out",
    ):
        setattr(owner, name, [])
    # Each segmented unit's slice area by (area name, period), for the goals
    # that size areas (``_slice_area``).
    owner.slice_areas = {}
    for n in range(owner.N_periods):
        start = initial_point(owner, n)
        _period_variables(owner, n, start)
        _stream_balances(owner, n)
        _recovery_equations(owner, n, start)
        _utility_equations(owner, n, start)
        _utility_caps(owner, n)
        for cooler, heater in owner.spec.loops:
            owner._equal(owner.q_u[n][heater], owner.q_u[n][cooler])
        for units, targets in owner.spec.level_holds:
            # A band, not an equality: a level at zero would otherwise pin
            # duties bounded at zero, which some Ipopt builds cannot solve.
            target = float(targets[n])
            band = LEVEL_BAND * max(1.0, abs(target))
            duty = sum(owner.q_u[n][e] for e in units)
            owner._at_least(duty, target - band)
            owner._at_least(target + band, duty)
    _utility_limits(owner)
    if owner.minimisation_goal not in {"rating", "retrofit"}:
        _default_utility_limits(owner)
        _chiller_limits(owner)
    if owner.minimisation_goal in {"total area", "total cost"}:
        _common_areas(owner)
    elif owner.minimisation_goal == "rating":
        _installed_areas(owner)
    elif owner.minimisation_goal == "retrofit":
        _retrofit_areas(owner)
    else:
        owner.area_r = None
        owner.area_u = None


def _utility_limits(owner) -> None:
    """Hold each utility, over all its exchangers and slices, to its
    ``maximum_heat_flow`` in every period, as a new design is, or to what the
    network at hand draws where that is more (``spec.utility_draws``)."""

    draws = owner.spec.utility_draws
    for side, utilities, n, most in _caps.utility_limits(owner):
        duties = [
            owner.q_u[n][e]
            for e, m in enumerate(owner.spec.utilities)
            if m.side == side
            and m.utility in utilities
            and not utility_off(owner, n, e)
        ]
        most = max(most, sum(draws.get((side, u, n), 0.0) for u in utilities))
        if duties and math.isfinite(most):
            owner._at_least(most, _sum(duties))


def _default_utility_limits(owner) -> None:
    """Hold a default utility to what a given one beside it on the same stream
    cannot serve, or what the network already takes from it.

    The structure is fixed, so a stream with the default alone keeps it. A
    given utility taken out as idle still holds the default beside it, which
    would otherwise take over what the solve before found another source for.
    """
    for side in (HEATER, COOLER):
        defaults = _defaults.held_defaults(owner, side)
        units = [(e, m) for e, m in enumerate(owner.spec.utilities) if m.side == side]
        both = {m.stream for _e, m in units if m.utility in defaults} & {
            m.stream
            for m in (*owner.spec.utilities, *owner.spec.removed_utilities)
            if m.side == side and m.utility not in defaults
        }
        if not both:
            continue
        for streams, n, most in _defaults.limits_beside_given(
            owner, side, sorted(both)
        ):
            duties = [
                owner.q_u[n][e]
                for e, m in units
                if m.stream in streams
                and m.utility in defaults
                and not utility_off(owner, n, e)
            ]
            if duties:
                owner._at_least(most + LEVEL_BAND * max(1.0, most), _sum(duties))


def _chiller_limits(owner) -> None:
    """Hold a chiller beside a cooler with a limit to the heat of its stream
    that no other cooler reaches, or what the network already gives it.

    The structure is fixed, so a stream with no cooler free of limits keeps
    the chiller: it has no other way out.
    """
    units = [(e, m) for e, m in enumerate(owner.spec.utilities) if m.side == COOLER]
    for streams, chillers, n, most in _chillers.limits_on_streams(
        owner, sorted({m.stream for _e, m in units})
    ):
        ways_out = {
            m.stream
            for m in (*owner.spec.utilities, *owner.spec.removed_utilities)
            if m.side == COOLER
            and m.utility not in chillers
            and not math.isfinite(owner.Q_cu_max_period[n][m.utility])
        }
        duties = [
            owner.q_u[n][e]
            for e, m in units
            if m.stream in ways_out.intersection(streams)
            and m.utility in chillers
            and not utility_off(owner, n, e)
        ]
        if duties:
            owner._at_least(most + LEVEL_BAND * max(1.0, most), _sum(duties))


def _period_variables(owner, n: int, start: Mapping[str, Any]) -> None:
    spec = owner.spec
    # A stream that is off in a period carries no duty there: its exchangers'
    # duties are fixed at zero and its heat balances are skipped, which keeps
    # the period's equations free of empty or duplicated rows.
    owner.q_r.append(
        [
            owner._param(f"qr{r}p{n}", 0.0)
            if _recovery_off(owner, n, m) or owner.recovery_idle[n][r]
            else owner._var(f"qr{r}p{n}", start["q_r"][r], 0.0, _q_max(owner, n, m))
            for r, m in enumerate(spec.recovery)
        ]
    )
    owner.q_u.append(
        [
            owner._param(f"qu{e}p{n}", 0.0)
            if utility_off(owner, n, e)
            else owner._var(
                f"qu{e}p{n}",
                start["q_u"][e],
                0.0,
                stream_profile(owner, n, m).total,
            )
            for e, m in enumerate(spec.utilities)
        ]
    )

    def temperature(name, profile, value):
        return owner._var(name, value, profile.lowest, profile.highest)

    hot = owner.hot_profiles[n]
    cold = owner.cold_profiles[n]
    owner.th_in.append(
        [
            [
                owner._param(f"thi{i}s{k}p{n}", hot[i].supply)
                if k == 0
                else temperature(f"thi{i}s{k}p{n}", hot[i], start["th_in"][i][k])
                for k in range(owner.S)
            ]
            for i in range(owner.I)
        ]
    )
    owner.th_out.append(
        [
            [
                temperature(f"tho{i}s{k}p{n}", hot[i], start["th_out"][i][k])
                for k in range(owner.S)
            ]
            for i in range(owner.I)
        ]
    )
    owner.tc_in.append(
        [
            [
                owner._param(f"tci{j}s{k}p{n}", cold[j].supply)
                if k == owner.S - 1
                else temperature(f"tci{j}s{k}p{n}", cold[j], start["tc_in"][j][k])
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
    )
    owner.tc_out.append(
        [
            [
                temperature(f"tco{j}s{k}p{n}", cold[j], start["tc_out"][j][k])
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
    )
    # The last exchanger of a chain shares its outlet with what follows: the
    # next stage's inlet, or the fixed stream target at the stream end.
    utility_out: list[Any] = [None] * len(spec.utilities)
    utility_in: list[Any] = [None] * len(spec.utilities)
    for (side, stream, k), members in owner.utility_chain.items():
        profile = cold[stream] if side == HEATER else hot[stream]
        if side == HEATER:
            previous = owner.tc_out[n][stream][k]
            following = (
                owner.tc_in[n][stream][k - 1]
                if k > 0
                else owner._param(f"tce{stream}p{n}", profile.target)
            )
        else:
            previous = owner.th_out[n][stream][k]
            following = (
                owner.th_in[n][stream][k + 1]
                if k < owner.S - 1
                else owner._param(f"the{stream}p{n}", profile.target)
            )
        for position, e in enumerate(members):
            utility_in[e] = previous
            utility_out[e] = (
                following
                if position == len(members) - 1
                else temperature(f"tuo{e}p{n}", profile, start["utility_out"][e])
            )
            previous = utility_out[e]
    owner.utility_out.append(utility_out)
    owner.utility_in.append(utility_in)


def _stream_balances(owner, n: int) -> None:
    q_r = owner.q_r[n]
    q_u = owner.q_u[n]
    for i in range(owner.I):
        profile = owner.hot_profiles[n][i]
        for k in range(owner.S):
            if not _off(profile):
                owner._equal(
                    profile.heat(owner.th_out[n][i][k])
                    - profile.heat(owner.th_in[n][i][k]),
                    _sum([q_r[r] for r in owner.hot_matches_at[(i, k)]]),
                )
            _close_stream_link(
                owner,
                profile,
                owner.th_out[n][i][k],
                owner.utility_chain.get((COOLER, i, k), []),
                n,
                owner.th_in[n][i][k + 1] if k < owner.S - 1 else profile.target,
            )
    for j in range(owner.J):
        profile = owner.cold_profiles[n][j]
        for k in range(owner.S):
            if not _off(profile):
                owner._equal(
                    profile.heat(owner.tc_out[n][j][k])
                    - profile.heat(owner.tc_in[n][j][k]),
                    _sum([q_r[r] for r in owner.cold_matches_at[(j, k)]]),
                )
            _close_stream_link(
                owner,
                profile,
                owner.tc_out[n][j][k],
                owner.utility_chain.get((HEATER, j, k), []),
                n,
                owner.tc_in[n][j][k - 1] if k > 0 else profile.target,
                implied=k == 0 and j in owner.implied_cold_ends[n],
            )
    del q_u


def _close_stream_link(
    owner, profile, leaving, chain, n, downstream, *, implied: bool = False
) -> None:
    """Utility exchangers in series between a stage and the next one (or end).

    A chain's last outlet already is ``downstream``; without a chain the
    leaving temperature must equal it. Where the energy balance implies the
    end, the last equation is left out: a chain at rest has one too.
    """

    current = leaving
    for e in chain:
        outlet = owner.utility_out[n][e]
        if not _off(profile) and not (implied and e == chain[-1]):
            owner._equal(profile.heat(outlet) - profile.heat(current), owner.q_u[n][e])
        current = outlet
    if not chain and not implied:
        owner._equal(current, downstream)


def _recovery_equations(owner, n: int, start: Mapping[str, Any]) -> None:
    spec = owner.spec
    x_row, y_row, hx_row, cy_row, theta_row = [], [], [], [], []
    for r, match in enumerate(spec.recovery):
        i, j, k = match.hot, match.cold, match.stage
        hot = owner.hot_profiles[n][i]
        cold = owner.cold_profiles[n][j]
        hot_branches = owner.hot_matches_at[(i, k)]
        cold_branches = owner.cold_matches_at[(j, k)]
        x = (
            owner._param(f"x{r}p{n}", 1.0)
            if len(hot_branches) == 1
            else owner._var(f"x{r}p{n}", 1.0 / len(hot_branches), 0.0, 1.0)
        )
        y = (
            owner._param(f"y{r}p{n}", 1.0)
            if len(cold_branches) == 1
            else owner._var(f"y{r}p{n}", 1.0 / len(cold_branches), 0.0, 1.0)
        )
        if owner.recovery_idle[n][r]:
            # An idle match changes neither stream: each leaves at its inlet
            # temperature, and the approaches are constants no equation holds.
            dt = owner.recovery_dt[n][r]
            x_row.append(x)
            y_row.append(y)
            hx_row.append(owner.th_in[n][i][k])
            cy_row.append(owner.tc_in[n][j][k])
            theta_row.append(
                (owner._param(f"tr1{r}p{n}", dt), owner._param(f"tr2{r}p{n}", dt))
            )
            continue
        th_in0 = start["th_in"][i][k]
        tc_in0 = start["tc_in"][j][k]
        q0 = start["q_r"][r]
        hx0 = _clamp(
            hot,
            hot.temperature_at(hot.heat(th_in0, smooth=False) + q0 * len(hot_branches)),
        )
        cy0 = _clamp(
            cold,
            cold.temperature_at(
                cold.heat(tc_in0, smooth=False) + q0 * len(cold_branches)
            ),
        )
        t_hx = owner._var(f"thx{r}p{n}", hx0, hot.lowest, hot.highest)
        t_cy = owner._var(f"tcy{r}p{n}", cy0, cold.lowest, cold.highest)
        dt = owner.recovery_dt[n][r]
        upper = hot.supply - cold.supply
        theta_1 = owner._var(
            f"tr1{r}p{n}", min(max(dt, th_in0 - cy0), upper), dt, upper
        )
        theta_2 = owner._var(
            f"tr2{r}p{n}", min(max(dt, hx0 - tc_in0), upper), dt, upper
        )
        q = owner.q_r[n][r]
        th_in = owner.th_in[n][i][k]
        tc_in = owner.tc_in[n][j][k]
        if not _off(hot):
            owner._equal(q, x * (hot.heat(t_hx) - hot.heat(th_in)))
        if not _off(cold):
            owner._equal(q, y * (cold.heat(t_cy) - cold.heat(tc_in)))
        owner._equal(theta_1, th_in - t_cy)
        owner._equal(theta_2, t_hx - tc_in)
        if not _recovery_off(owner, n, match):
            bounds = _interior_approaches(
                owner,
                f"r{r}p{n}",
                (hot, x, th_in, t_hx),
                (cold, y, tc_in, t_cy),
                q,
                dt,
            )
            if bounds is not None:
                owner.slice_areas[(f"ar{r}", n)] = _slice_area(
                    owner,
                    _segments(hot),
                    _segments(cold),
                    q,
                    (theta_1, theta_2),
                    *bounds,
                )
        x_row.append(x)
        y_row.append(y)
        hx_row.append(t_hx)
        cy_row.append(t_cy)
        theta_row.append((theta_1, theta_2))
    owner.x.append(x_row)
    owner.y.append(y_row)
    owner.t_hx.append(hx_row)
    owner.t_cy.append(cy_row)
    owner.theta_r.append(theta_row)
    for branches in owner.hot_matches_at.values():
        if len(branches) > 1:
            owner._equal(_sum([x_row[r] for r in branches]), 1.0)
    for branches in owner.cold_matches_at.values():
        if len(branches) > 1:
            owner._equal(_sum([y_row[r] for r in branches]), 1.0)


def _utility_equations(owner, n: int, start: Mapping[str, Any]) -> None:
    theta_row = []
    for e, match in enumerate(owner.spec.utilities):
        profile = stream_profile(owner, n, match)
        own = utility_profile(owner, n, match)
        stream_in = owner.utility_in[n][e]
        stream_out = owner.utility_out[n][e]
        q = owner.q_u[n][e]
        dt = owner.utility_dt[n][e]
        if owner.utility_idle[n][e]:
            # Its stream passes as it is, and the approaches are constants no
            # equation holds, as an idle match's.
            theta_row.append(
                (owner._param(f"tu1{e}p{n}", dt), owner._param(f"tu2{e}p{n}", dt))
            )
            continue
        if own is None:
            util_in, util_out = utility_side_temperatures(owner, n, e)
            fraction = None
            util_outlet = util_out
        else:
            fraction = owner._var(
                f"w{e}p{n}", start["q_u"][e] / max(own.total, 1e-9), 0.0, None
            )
            util_in = own.supply
            # Its flow runs through the whole profile, as a utility given in
            # one line does; only the share of flow is free.
            util_outlet = own.target
            owner._equal(q, fraction * own.total)
        if match.side == HEATER:
            hot_end = util_in - stream_out
            cold_end = util_outlet - stream_in
        else:
            hot_end = stream_in - util_outlet
            cold_end = stream_out - util_in
        start_in = _start_stream_inlet(owner, n, e, start)
        start_out = start["utility_out"][e]
        start_util_out = own.target if own is not None else util_out
        if match.side == HEATER:
            start_ends = (util_in - start_out, start_util_out - start_in)
        else:
            start_ends = (start_in - start_util_out, start_out - util_in)
        theta_1 = owner._var(f"tu1{e}p{n}", max(dt, start_ends[0]), dt, None)
        theta_2 = owner._var(f"tu2{e}p{n}", max(dt, start_ends[1]), dt, None)
        owner._equal(theta_1, hot_end)
        owner._equal(theta_2, cold_end)
        if stream_off(owner, n, match):
            pass
        elif own is not None:
            utility_side = (own, fraction, util_in, util_outlet)
            stream_side = (profile, 1.0, stream_in, stream_out)
            hot_side, cold_side = (
                (utility_side, stream_side)
                if match.side == HEATER
                else (stream_side, utility_side)
            )
            bounds = _interior_approaches(
                owner, f"u{e}p{n}", hot_side, cold_side, q, dt
            )
            if bounds is not None:
                owner.slice_areas[(f"au{e}", n)] = _slice_area(
                    owner,
                    _segments(hot_side[0]),
                    _segments(cold_side[0]),
                    q,
                    (theta_1, theta_2),
                    *bounds,
                )
        elif profile.segmented and (
            abs(util_in - util_out) > 1e-9 or owner.minimisation_goal in _SIZED_GOALS
        ):
            bounds = _linear_utility_interior(
                owner,
                match,
                profile,
                stream_in,
                stream_out,
                util_in,
                util_out,
                q,
                dt,
                tag=f"u{e}p{n}",
            )
            if bounds is not None:
                utility = [
                    (
                        min(util_in, util_out),
                        max(util_in, util_out),
                        _utility_htc(owner, n, match),
                    )
                ]
                stream = _segments(profile)
                hot, cold = (
                    (utility, stream) if match.side == HEATER else (stream, utility)
                )
                owner.slice_areas[(f"au{e}", n)] = _slice_area(
                    owner, hot, cold, q, (theta_1, theta_2), *bounds
                )
        theta_row.append((theta_1, theta_2))
    owner.theta_u.append(theta_row)


def _start_stream_inlet(owner, n: int, e: int, start) -> float:
    """Stream-side inlet temperature of utility exchanger ``e`` at the start."""

    match = owner.spec.utilities[e]
    members = owner.utility_chain[(match.side, match.stream, match.after_stage)]
    position = members.index(e)
    if position > 0:
        return start["utility_out"][members[position - 1]]
    if match.side == HEATER:
        return start["tc_out"][match.stream][match.after_stage]
    return start["th_out"][match.stream][match.after_stage]


def _linear_utility_interior(
    owner, match, profile, stream_in, stream_out, util_in, util_out, q, dt, tag=""
):
    """Approach at stream segment boundaries against a sliding utility.

    A constant-flow utility's temperature is linear in duty, so with ``d`` the
    stream-side duty at the boundary the utility temperature there is
    ``util_in + (util_out - util_in) * (q - d) / q``. Multiplying by ``q``
    keeps the constraint smooth and true at zero duty.

    When the goal sizes areas by slices, returns the stream's boundaries as
    ``(position, approach, start)`` on its side, none on the utility's, for
    ``_slice_area``; otherwise ``None``. Each approach is a variable bounded
    at zero that ``q`` plus a floor times holds the constraint's left side.
    The floor (a millionth of the duty tolerance, as the slices' smoothing
    width has) lets that equation hold at zero duty, where the smooth clip
    leaves ``d``, and so the left side, slightly off zero: without it a unit
    run dry made the solve infeasible (review finding 28).
    """

    sized = owner.minimisation_goal in _SIZED_GOALS
    floor = 1e-6 * float(owner.duty_tolerance)
    bounds = []
    for index, (boundary, width) in enumerate(
        zip(profile.breakpoints, profile.rounding_widths)
    ):
        begin = _start_heat(
            profile, 1.0, stream_in, _start_clip(boundary, stream_in, stream_out)
        )
        if match.side == HEATER:
            point = smooth_clip(boundary, stream_in, stream_out, width)
            d = profile.heat(point) - profile.heat(stream_in)
            gap = q * (util_in - point) - (util_in - util_out) * (q - d)
            position, begin = q - d, _start_rest(q, begin)
        else:
            point = smooth_clip(boundary, stream_out, stream_in, width)
            d = profile.heat(point) - profile.heat(stream_in)
            gap = q * (point - util_in) - (util_out - util_in) * (q - d)
            position = d
        owner._at_least(gap, dt * q)
        if sized:
            approach = _approach_var(owner, f"ds{index}{tag}", dt)
            owner._equal((q + floor) * approach, gap)
            bounds.append((position, approach, begin))
    if not sized:
        return None
    return ([], bounds) if match.side == HEATER else (bounds, [])


def _utility_caps(owner, n: int) -> None:
    heaters = [
        e
        for e, m in enumerate(owner.spec.utilities)
        if m.side == HEATER and not stream_off(owner, n, m)
    ]
    coolers = [
        e
        for e, m in enumerate(owner.spec.utilities)
        if m.side == COOLER and not stream_off(owner, n, m)
    ]
    if owner.max_hot_utility is not None and heaters:
        owner._at_least(
            float(owner.max_hot_utility), _sum([owner.q_u[n][e] for e in heaters])
        )
    if owner.max_cold_utility is not None and coolers:
        owner._at_least(
            float(owner.max_cold_utility), _sum([owner.q_u[n][e] for e in coolers])
        )
