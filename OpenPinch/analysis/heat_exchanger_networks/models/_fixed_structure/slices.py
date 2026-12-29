"""Duty-aligned slices: approaches inside a match and slice areas on segmented
streams.
"""

from __future__ import annotations

from dataclasses import replace

from ....heat_transfer import chen_lmtd
from ..thermal_profiles import ThermalProfile, smooth_clip
from .common import (
    _numeric,
    _sum,
)
from .preprocessing import (
    _overall,
    _utility_htc,
    stream_profile,
    utility_profile,
    utility_side_temperatures,
)
from .spec import (
    HEATER,
)

# Smoothing width of a slice overlap, as a share of the exchanger's duty.
_SLICE_WIDTH = 1e-4


# Goals whose areas are sized by slices on segmented streams.
_SIZED_GOALS = frozenset({"total area", "total cost", "rating", "retrofit"})


def _interior_approaches(owner, tag: str, hot_side, cold_side, q, dt: float):
    """Minimum approach at segment boundaries inside a counter-current match.

    Each side is ``(profile, flow fraction, inlet, outlet)``. A boundary of one
    side is clipped (smoothly) into that side's temperature range; the other
    side's temperature at the same duty position follows from its heat
    balance and must stay ``dt`` away.

    When the goal sizes areas by slices, returns each side's boundaries as
    ``(position, approach, start of the position)`` for ``_slice_area``;
    otherwise ``None``, and a boundary that is ``dt`` or more off the other
    side's whole range, which can never be too near it, is left out.
    """

    hot, a, h_in, h_out = hot_side
    cold, b, c_in, c_out = cold_side
    sized = owner.minimisation_goal in _SIZED_GOALS and (
        hot.segmented or cold.segmented
    )
    margin = owner.solve_try.margin
    hot_bounds, cold_bounds = [], []
    for index, boundary in enumerate(hot.breakpoints):
        if not sized and boundary - cold.highest >= dt:
            continue
        point = smooth_clip(boundary, h_out, h_in, hot.rounding_widths[index])
        given = a * (hot.heat(point) - hot.heat(h_in))
        at = _start_clip(boundary, h_out, h_in)
        start = _midpoint(cold)
        limits = cold.lowest - margin, cold.highest + margin
        partner = owner._var(f"bh{index}{tag}", start, *limits)
        owner._equal(b * (cold.heat(partner) - cold.heat(c_in)), q - given)
        owner._at_least(point - partner, dt)
        if sized:
            approach = _approach_var(
                owner, f"dh{index}{tag}", dt, None if at is None else at - start
            )
            owner._equal(approach, point - partner)
            hot_bounds.append((given, approach, _start_heat(hot, a, h_in, at)))
    for index, boundary in enumerate(cold.breakpoints):
        if not sized and hot.lowest - boundary >= dt:
            continue
        point = smooth_clip(boundary, c_in, c_out, cold.rounding_widths[index])
        received = b * (cold.heat(point) - cold.heat(c_in))
        at = _start_clip(boundary, c_in, c_out)
        start = _midpoint(hot)
        limits = hot.lowest - margin, hot.highest + margin
        partner = owner._var(f"bc{index}{tag}", start, *limits)
        owner._equal(a * (hot.heat(partner) - hot.heat(h_in)), q - received)
        owner._at_least(partner - point, dt)
        if sized:
            approach = _approach_var(
                owner, f"dc{index}{tag}", dt, None if at is None else start - at
            )
            owner._equal(approach, partner - point)
            begin = _start_rest(q, _start_heat(cold, b, c_in, at))
            cold_bounds.append((q - received, approach, begin))
    if not sized:
        return None
    return hot_bounds, cold_bounds


def _start_heat(profile, share, inlet, at: float | None) -> float | None:
    """The start value of the heat a ``share`` of ``profile`` exchanges from
    ``inlet`` to the temperature ``at``; ``None`` when a value is missing."""

    share, inlet = _start_of(share), _start_of(inlet)
    if share is None or inlet is None or at is None:
        return None
    return share * (profile.heat(at, smooth=False) - profile.heat(inlet, smooth=False))


def _start_rest(duty, heat: float | None) -> float | None:
    """The start value of ``duty`` less ``heat``."""

    duty = _start_of(duty)
    return None if duty is None or heat is None else duty - heat


def _approach_var(owner, name: str, dt: float, start: float | None = None):
    """The approach at a boundary inside an exchanger, bounded at zero so the
    slice LMTDs stay real while the solver moves. It starts where the
    temperatures around it start (``start``) when that is positive, so its
    equation holds at the start."""

    value = start if start is not None and start > 0.0 else max(float(dt), 1.0)
    return owner._var(name, value, 0.0, None)


def _start_clip(boundary: float, low, high) -> float | None:
    """``boundary`` clipped between the start values of ``low`` and ``high``
    (numbers or solver variables); ``None`` when one has no start value."""

    lower, upper = _start_of(low), _start_of(high)
    if lower is None or upper is None:
        return None
    lower, upper = sorted((lower, upper))
    return min(max(float(boundary), lower), upper)


def _start_of(value) -> float | None:
    """The start value of a number or solver variable; ``None`` for an
    expression, which has none of its own."""

    try:
        return _numeric(value)
    except (TypeError, ValueError, AttributeError, IndexError):
        return None


def _segments(profile: ThermalProfile) -> list[tuple[float, float, float]]:
    """``profile``'s segments as ``(lowest, highest, film coefficient)``, in
    the order a counter-current exchanger meets them from its hot inlet end:
    a hot stream's from its supply, a cold stream's from its target."""

    segments = [
        (min(a, b), max(a, b), h)
        for a, b, h in zip(profile.t_in, profile.t_out, profile.htc)
    ]
    return segments if profile.side == "hot" else segments[::-1]


def _slice_area(owner, hot_segments, cold_segments, q, ends, hot_bounds, cold_bounds):
    """An exchanger's area as the sum of its slices, for the solver.

    Positions run along the duty from the hot inlet end (0) to the hot outlet
    end (``q``). Each side's segments lie between its boundaries there, given
    as ``(position, approach, start)``: ``hot_bounds`` from the hot inlet end,
    ``cold_bounds`` in profile order, so from the other end. A slice is where
    a hot segment overlaps a cold one: both sides run linearly and the overall
    film coefficient is constant, so its area is its duty over that
    coefficient and the Chen LMTD of the approaches at its two ends. Each end
    is a boundary of one side or the other, whichever lies further in.
    Overlaps use smooth maxima over a width that is a share of the
    exchanger's own duty (``_SLICE_WIDTH``, with a floor so a unit at no
    duty stays smooth), so a pair that does not overlap adds next to nothing
    however small the exchanger is beside the model's largest load; a pair
    whose hot segment is nowhere hotter than the cold one never overlaps and
    is left out.
    """

    # Each boundary's position is a variable: every cell it bounds reads it,
    # and repeating its heat expression there made each solver iteration
    # many times dearer (a Hallberg retrofit step took 257 s, not 6 s).
    hot_bounds = [(_position_var(owner, p, at), d) for p, d, at in hot_bounds]
    cold_bounds = [(_position_var(owner, p, at), d) for p, d, at in cold_bounds]
    return _slice_cells(
        float(owner.duty_tolerance),
        hot_segments,
        cold_segments,
        q,
        ends,
        hot_bounds,
        cold_bounds,
    )


def _slice_cells(
    tolerance, hot_segments, cold_segments, q, ends, hot_bounds, cold_bounds
):
    """The cells of ``_slice_area`` summed, for solver expressions or for
    numbers (one-element arrays round as the solver does)."""

    width = _SLICE_WIDTH * q + 1e-6 * tolerance
    theta_1, theta_2 = ends
    hot_marks = [(0.0, theta_1), *hot_bounds, (q, theta_2)]
    cold_marks = [(0.0, theta_1), *reversed(cold_bounds), (q, theta_2)]
    terms = []
    for k, (_hot_low, hot_high, hot_htc) in enumerate(hot_segments):
        (h0, dh0), (h1, dh1) = hot_marks[k], hot_marks[k + 1]
        for j, (cold_low, _cold_high, cold_htc) in enumerate(cold_segments):
            if hot_high <= cold_low:
                continue
            (c0, dc0), (c1, dc1) = cold_marks[j], cold_marks[j + 1]
            # Both sides share the ends (0 and ``q``): there the overlap
            # starts or stops exactly, with no smoothing to take off.
            if h0 is c0:
                start, first = h0, dh0
            else:
                start = c0 + _smooth_max0(h0 - c0, width)
                first = dc0 + _smooth_step(h0 - c0, width) * (dh0 - dc0)
            if h1 is c1:
                end, last = h1, dh1
            else:
                end = h1 - _smooth_max0(h1 - c1, width)
                last = dc1 + _smooth_step(c1 - h1, width) * (dh1 - dc1)
            length = _smooth_max0(end - start, width)
            overall = _overall(hot_htc, cold_htc)
            terms.append(length / (overall * chen_lmtd(first, last)))
    return _sum(terms)


def _design_slice_area(owner, unit, n: int, point) -> float | None:
    """The slice area the solver's own geometry gives an exchanger (``unit``
    a ``(side, index)``) at a design point ``(duty, theta_1, theta_2,
    required, source inlet, source outlet, sink inlet, sink outlet, source
    split, sink split)``.

    The solver rounds each segment kink, which puts its slice area a few
    tenths of a percent from the exact slices'. The boundaries are clipped
    and their heat taken as the solve does, on one-element arrays (which
    round as the solver's expressions do); the outlets and each boundary's
    partner follow from the inlets and the duty. Against a utility without
    a profile its temperature runs linearly in duty, as in
    ``_linear_utility_interior``.
    """

    side, index = unit
    if side != "recovery":
        return _design_utility_slice_area(owner, index, n, point)
    match = owner.spec.recovery[index]
    hot = _as_designed(owner.hot_profiles[n][match.hot], point)
    cold = _as_designed(owner.cold_profiles[n][match.cold], point)
    duty = float(point[0])

    def fraction(profile, inlet, outlet, recorded) -> float:
        # Each side's flow fraction is the duty over its rounded heat from
        # inlet to outlet, as the solve's balance holds it; a record need
        # not carry its split.
        span = abs(_rounded_heat(profile, outlet) - _rounded_heat(profile, inlet))
        return duty / span if span > 1e-9 else float(recorded or 1.0)

    h_in, h_out, c_in, c_out = _solver_endpoints(point, (hot, hot, cold, cold))
    a = fraction(hot, h_in, h_out, point[8])
    b = fraction(cold, c_in, c_out, point[9])
    return _design_pair_slice_area(owner, (hot, a, h_in), (cold, b, c_in), duty)


def _as_designed(profile: ThermalProfile, point) -> ThermalProfile:
    """``profile`` with the film coefficients that a design point recorded
    (its twelfth field, by side and segment identity), and today's for a
    segment without one. The factor of a slice cap then holds only what the
    solver's slices and the exact ones differ by, not what fouled since."""

    films = _recorded_films(point, profile.side)
    if len(films) == 1 and not profile.segmented:
        return replace(profile, htc=tuple(films.values()))
    return replace(
        profile,
        htc=tuple(
            films.get(identity, today)
            for identity, today in zip(profile.identities, profile.htc)
        ),
    )


def _recorded_films(point, side: str) -> dict[str, float]:
    """A design point's film coefficients on ``side``, by segment identity."""

    return point[11].get(side, {}) if len(point) > 11 else {}


def _solver_endpoints(point, profiles) -> list[float]:
    """A design point's source and sink inlet and outlet temperatures on the
    solver's rounded heat curves. An endpoint the point flags as taken from
    its slices (its eleventh field) is on the exact profile, so it is mapped
    to the solver's temperature with the same heat; ``profiles`` gives each
    endpoint's profile, ``None`` to leave it as it is."""

    flags = point[10] if len(point) > 10 else (False,) * 4
    endpoints = []
    for temperature, profile, exact in zip(point[4:8], profiles, flags):
        temperature = float(temperature)
        if exact and profile is not None:
            temperature = _rounded_temperature(profile, profile.heat(temperature))
        endpoints.append(temperature)
    return endpoints


def _design_pair_slice_area(
    owner, hot_side, cold_side, duty: float, *, utility: str = ""
) -> float:
    """``_design_slice_area`` between two profiles, each side given as
    ``(profile, flow fraction, inlet)``. The side (``"hot"`` or ``"cold"``)
    of a ``utility`` runs from end to end of its profile, so the solve takes
    its boundaries, numbers there, without rounding."""

    import numpy as np

    hot, a, h_in = hot_side
    cold, b, c_in = cold_side
    h_out = _rounded_temperature(hot, _rounded_heat(hot, h_in) + duty / a)
    c_out = _rounded_temperature(cold, _rounded_heat(cold, c_in) + duty / b)

    def at_boundary(profile, k: int, inlet: float, outlet: float):
        boundary = profile.breakpoints[k]
        if profile.side == utility:
            return np.array([boundary]), np.array([profile.heat(float(boundary))])
        ends = sorted((inlet, outlet))
        at = smooth_clip(np.array([boundary]), *ends, profile.rounding_widths[k])
        return at, profile.heat(at) - _rounded_heat(profile, inlet)

    hot_bounds, cold_bounds = [], []
    for k in range(len(hot.breakpoints)):
        at, heat = at_boundary(hot, k, h_in, h_out)
        given = a * heat
        rest = (duty - given[0]) / b
        partner = _rounded_temperature(cold, _rounded_heat(cold, c_in) + rest)
        hot_bounds.append((given, at - partner))
    for k in range(len(cold.breakpoints)):
        at, heat = at_boundary(cold, k, c_in, c_out)
        received = b * heat
        rest = (duty - received[0]) / a
        partner = _rounded_temperature(hot, _rounded_heat(hot, h_in) + rest)
        cold_bounds.append((duty - received, partner - at))
    sized = _slice_cells(
        float(owner.duty_tolerance),
        _segments(hot),
        _segments(cold),
        np.array([duty]),
        (np.array([h_in - c_out]), np.array([h_out - c_in])),
        hot_bounds,
        cold_bounds,
    )
    return float(np.asarray(sized).ravel()[0])


def _rounded_heat(profile: ThermalProfile, temperature: float) -> float:
    """``profile``'s heat at ``temperature``, rounded at its kinks as the
    solver's expressions are (an array takes that path; a number is exact)."""

    import numpy as np

    return float(profile.heat(np.array([float(temperature)]))[0])


def _rounded_temperature(profile: ThermalProfile, heat: float) -> float:
    """The inverse of ``_rounded_heat``, by bisection over the profile's
    range: the solve finds each temperature on the rounded curve, which near
    a kink parts from the exact one ``temperature_at`` inverts."""

    low, high = float(profile.lowest), float(profile.highest)
    for _ in range(100):
        middle = 0.5 * (low + high)
        if (_rounded_heat(profile, middle) < heat) == (profile.side == "cold"):
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _design_utility_slice_area(owner, index: int, n: int, point) -> float | None:
    """``_design_slice_area`` for heater or cooler ``index``. Against a
    utility without a profile the stream's boundaries carry the approach to
    the utility's temperature, linear in duty. A segmented utility is a
    profile like a stream's, its flow scale the duty over its heat from its
    supply to its recorded outlet (rounded, as the solve's)."""

    import numpy as np

    match = owner.spec.utilities[index]
    profile = _as_designed(stream_profile(owner, n, match), point)
    own = utility_profile(owner, n, match)
    if own is not None:
        own = _as_designed(own, point)
    heater = match.side == HEATER
    # Source then sink, each inlet and outlet: a heater's source is its
    # utility, a cooler's its stream.
    sides = (own, own, profile, profile) if heater else (profile, profile, own, own)
    source_in, source_out, sink_in, sink_out = _solver_endpoints(point, sides)
    if own is not None:
        outlet = source_out if heater else sink_out
        scale = float(point[0]) / float(own.heat(np.array([outlet]))[0])
        utility = (own, scale, own.supply)
        stream = (profile, 1.0, sink_in if heater else source_in)
        hot_side, cold_side = (utility, stream) if heater else (stream, utility)
        return _design_pair_slice_area(
            owner, hot_side, cold_side, float(point[0]), utility=own.side
        )
    util_in, util_out = utility_side_temperatures(owner, n, index)
    duty = float(point[0])
    stream_in = sink_in if heater else source_in
    stream_out = _rounded_temperature(profile, _rounded_heat(profile, stream_in) + duty)
    bounds = []
    for boundary, width in zip(profile.breakpoints, profile.rounding_widths):
        low, high = (stream_in, stream_out) if heater else (stream_out, stream_in)
        at = smooth_clip(np.array([boundary]), low, high, width)
        d = profile.heat(at) - profile.heat(np.array([stream_in]))
        if heater:
            gap = duty * (util_in - at) - (util_in - util_out) * (duty - d)
            bounds.append((duty - d, gap / duty))
        else:
            gap = duty * (at - util_in) - (util_out - util_in) * (duty - d)
            bounds.append((d, gap / duty))
    films = _recorded_films(point, "hot" if heater else "cold")
    film = next(iter(films.values()), _utility_htc(owner, n, match))
    utility = [(min(util_in, util_out), max(util_in, util_out), film)]
    stream = _segments(profile)
    if heater:
        ends = (util_in - stream_out, util_out - stream_in)
        hot, cold, hot_bounds, cold_bounds = utility, stream, [], bounds
    else:
        ends = (stream_in - util_out, stream_out - util_in)
        hot, cold, hot_bounds, cold_bounds = stream, utility, bounds, []
    sized = _slice_cells(
        float(owner.duty_tolerance),
        hot,
        cold,
        np.array([duty]),
        tuple(np.array([end]) for end in ends),
        hot_bounds,
        cold_bounds,
    )
    return float(np.asarray(sized).ravel()[0])


def _position_var(owner, position, start: float | None):
    """``position`` held by a variable of its own, which begins at ``start``
    in a try that asks for it and at 0 otherwise; a number stays as it is."""

    if isinstance(position, int | float):
        return position
    begin = start if owner.solve_try.positions_started and start is not None else 0.0
    held = owner._var("slice_position", begin, None, None)
    owner._equal(held, position)
    return held


def _smooth_max0(x, width: float):
    """Smooth ``max(x, 0)`` over ``width``; exact for plain numbers."""

    if isinstance(x, int | float):
        return max(float(x), 0.0)
    return 0.5 * (x + (x * x + width * width) ** 0.5)


def _smooth_step(x, width: float):
    """Smooth step from 0 (``x`` well below zero) to 1 (well above)."""

    if isinstance(x, int | float):
        return 1.0 if x > 0.0 else (0.5 if x == 0.0 else 0.0)
    return 0.5 + 0.5 * x / (x * x + width * width) ** 0.5


def _midpoint(profile: ThermalProfile) -> float:
    return 0.5 * (profile.supply + profile.target)
