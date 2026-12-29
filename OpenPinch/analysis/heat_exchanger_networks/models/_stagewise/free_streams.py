"""Free streams: a stream whose temperatures shift and whose duty scales.

The free heat pump in evolution (review row 10.10, the 2026-11-25 plan's row
6.3) lets a heat pump's condenser or evaporator move inside a box. Its
supply and target temperatures shift together by a model variable within
``shift`` K either way, and its duty and heat capacity flowrate scale by a
model variable within ``scale``. A box of zero width is the model of today.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._base import approach as _approach
from .._base import piecewise as _piecewise


@dataclass(frozen=True)
class FreeStream:
    """The box a free stream moves in: its temperatures within ``shift`` K
    of the given ones, its duty within ``scale`` (lower, upper) times the
    given one.

    ``tail``, for a vapour compression condenser's segmented stream (R12):
    ``(capacity share, gap)``, its subcooled liquid's heat capacity
    flowrate per unit of the stream's given duty (1/K) and how far its
    given outlet sits above its circuit's evaporating temperature (K), both
    free of the network's units. Its outlet is then free along its
    profile, past the given outlet at that flowrate, from the end of its
    condensing segment down to no lower than that evaporating temperature
    plus the least approach of a match it may make; its duty follows its
    outlet. An evaporator's (R12 step 4) mirrors it: its superheated
    vapour's flowrate and how far its given outlet sits below its circuit's
    condensing temperature, its outlet free up to that temperature less the
    least approach.

    ``least``: the least offset a free tail keeps past its phase change (K),
    an evaporator's fluid's least superheat: its outlet goes no nearer its
    evaporating segment's end than that.

    ``reach``: the farthest a free tail's outlet moves from its given
    outlet in one solve, either way (K): the outer loop's step, as its
    temperatures' (unbounded by default)."""

    shift: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)
    tail: tuple[float, float] | None = None
    least: float = 0.0
    reach: float = float("inf")


def index_boxes(owner) -> None:
    """Hold each free stream's box by its side and position in the arrays:
    ``free_hot`` and ``free_cold``. A box of zero width is left out; a key
    that names no process stream raises ``ValueError``."""
    maps = owner.solver_arrays.axis_maps
    unknown = [
        key
        for key in owner.free_streams
        if key not in maps["hot_process_streams"]
        and key not in maps["cold_process_streams"]
    ]
    if unknown:
        raise ValueError(f"Free stream {unknown[0]} names no process stream.")
    moving = {
        key: box
        for key, box in owner.free_streams.items()
        if box.shift != 0.0 or box.scale != (1.0, 1.0) or box.tail is not None
    }
    owner.free_hot = {
        maps["hot_process_streams"][key]: box
        for key, box in moving.items()
        if key in maps["hot_process_streams"]
    }
    owner.free_cold = {
        maps["cold_process_streams"][key]: box
        for key, box in moving.items()
        if key in maps["cold_process_streams"]
    }


def refuse_unsupported(owner) -> None:
    """Raise ``ValueError`` for a free stream this version cannot move: a
    stream that may match a segmented one, one a staged utility may meet,
    or one that shifts and a stream-end utility may meet, whose heater or
    cooler holds its fixed target."""
    maps = owner.solver_arrays.axis_maps
    names = {
        **{("hot", i): key for key, i in maps["hot_process_streams"].items()},
        **{("cold", j): key for key, j in maps["cold_process_streams"].items()},
    }
    # A match with a segmented stream is sliced on both streams' given
    # profiles, which a moved stream leaves (Codex review of #717).
    partners = [
        (names["hot", i], names["cold", j])
        for i in owner.free_hot
        for j in range(owner.J)
        if any(owner.z_feasible[i][j])
        and _piecewise._solver_parent_is_segmented(owner, "cold", j)
    ] + [
        (names["cold", j], names["hot", i])
        for j in owner.free_cold
        for i in range(owner.I)
        if any(owner.z_feasible[i][j])
        and _piecewise._solver_parent_is_segmented(owner, "hot", i)
    ]
    if partners:
        free, partner = partners[0]
        raise ValueError(
            f"Free stream {free} may match segmented stream {partner}; a "
            "match with a segmented stream does not follow a moved stream yet."
        )
    # A staged unit between stages is offered on the stream's supply side,
    # so it can reach a stream no stream-end unit can (Codex review of #717).
    # Its duty is the stream's given flowrate times its temperature change,
    # so it follows neither a shift nor a scale (W12 row 12.10). The staged
    # units' module reads this one's duties, so it is imported here.
    from . import staged_utilities as _staged

    staged_coolers = _staged._allowed(owner, "cold")
    staged_heaters = _staged._allowed(owner, "hot")
    staged = [
        names["hot", i]
        for i, box in owner.free_hot.items()
        if box.shift != 0.0 and _any_flag(staged_coolers[i])
    ] + [
        names["cold", j]
        for j, box in owner.free_cold.items()
        if box.shift != 0.0 and _any_flag(staged_heaters[j])
    ]
    if staged:
        raise ValueError(
            f"Free stream {staged[0]} may meet a utility between stages; a "
            "staged heater or cooler holds the stream's fixed flowrate."
        )
    # A stream-end unit holds the stream's fixed target, so a stream that
    # shifts may not meet one; its duty follows a scaled stream's flowrate
    # through the stream's balances (W12 row 12.10).
    # A unit its restriction rules out is not offered (a refrigerator's
    # condenser may always reject to cold utility, row 10.8, but the free
    # solve offers only its network's units).
    restriction = getattr(owner, "z_restriction", None) or [None, None, None]
    # A free tail leaves its stream's target too (R12).
    meets = [
        names["hot", i]
        for i, box in owner.free_hot.items()
        if (box.shift != 0.0 or box.tail is not None)
        and _offered(owner.z_cu_feasible[i], restriction[2], i, owner.tol)
    ] + [
        names["cold", j]
        for j, box in owner.free_cold.items()
        if (box.shift != 0.0 or box.tail is not None)
        and _offered(owner.z_hu_feasible[j], restriction[1], j, owner.tol)
    ]
    if meets:
        raise ValueError(
            f"Free stream {meets[0]} may meet a utility; only a stream that "
            "does not shift, or one that meets none, as a heat pump's "
            "condenser or evaporator, may move."
        )


def refuse_verification(owner) -> None:
    """Raise ``ValueError`` for a model with a free stream that moves:
    verification and extraction read each stream's given values, so its
    network is solved again with the streams fixed at the solved point
    (plan row 6.6) and that network is verified."""
    moving = getattr(owner, "free_hot", {}) or getattr(owner, "free_cold", {})
    if moving:
        raise ValueError(
            "A model with free streams is not verified; solve it again with "
            "its streams fixed at the solved point."
        )


def solved_point(owner) -> dict[str, list[tuple[float, ...]]]:
    """Each moving free stream's solved (shift in K, scale) per period, by
    key: the point its streams are fixed at for the network verified. A
    free tail's (R12) is (shift, scale, subcooling): its scale on its given
    duty with its tail's heat in, and how much more it is subcooled (K)."""
    maps = owner.solver_arrays.axis_maps
    point = {}
    for side, boxes in (("hot", owner.free_hot), ("cold", owner.free_cold)):
        keys = {index: key for key, index in maps[f"{side}_process_streams"].items()}
        for index in boxes:
            point[keys[index]] = [
                (
                    solved_shift(owner, side, n, index),
                    solved_scale(owner, side, n, index),
                )
                if tail(owner, side, index) is None
                else _solved_tail(owner, side, n, index)
                for n in range(owner.N_periods)
            ]
    return point


def _solved_tail(owner, side: str, n: int, index: int) -> tuple[float, float, float]:
    """A free tail's solved (shift, scale with its tail's heat, offset
    more than given: a condenser's subcooling, an evaporator's superheat)
    in period ``n``."""
    shift = solved_shift(owner, side, n, index)
    if _piecewise._off(owner, side, n, index):
        return (shift, solved_scale(owner, side, n, index), 0.0)
    if side == "hot":
        given = owner.Qtot_sh_period[n][index]
        heat = float(owner.Q_coordinate_h_by_period[n][index][owner.S].value)
        outlet = float(owner.T_h_by_period[n][index][owner.S].value) - shift
        more = owner.T_h_out_period[n][index] - outlet
    else:
        given = owner.Qtot_sc_period[n][index]
        heat = float(owner.Q_coordinate_c_by_period[n][index][0].value)
        outlet = float(owner.T_c_by_period[n][index][0].value) - shift
        more = outlet - owner.T_c_out_period[n][index]
    return (shift, solved_scale(owner, side, n, index) * heat / given, more)


def solved_shift(owner, side: str, n: int, index: int) -> float:
    """How far a stream's temperatures sit from its given ones at the
    model's current values (K): 0 for a stream that does not shift."""
    box = _box(owner, side, index)
    if box is None or box.shift == 0.0:
        return 0.0
    supply, _ = _ends(owner, side, n, index)
    inlet = (
        owner.T_h_by_period[n][index][0]
        if side == "hot"
        else owner.T_c_by_period[n][index][owner.S]
    )
    return float(inlet.value) - supply


def solved_scale(owner, side: str, n: int, index: int) -> float:
    """A stream's duty scale at the model's current values: 1 for a stream
    that does not scale."""
    scales = (owner.free_scale_h if side == "hot" else owner.free_scale_c)[n]
    return float(scales[index].value) if index in scales else 1.0


def profile(owner, side: str, n: int, index: int):
    """A process stream's profile in period ``n`` from the solver arrays,
    moved to a free stream's current shift and scale: what a solved model's
    cuts and areas read."""
    from ...solver.piecewise import moved_profile, profile_from_solver_arrays

    given = profile_from_solver_arrays(
        owner.solver_arrays, side=side, parent_index=index, period_index=n
    )
    if _box(owner, side, index) is None:
        return given
    if _piecewise._off(owner, side, n, index):
        # Nothing holds its outlet where it carries no heat.
        return given
    if tail(owner, side, index) is not None:
        # Its tail runs to the solved outlet, in its given frame: on past
        # its end to the farthest stage temperature the solver leaves a
        # hair past it, inside its tolerance.
        supply, _target = _ends(owner, side, n, index)
        shift = solved_shift(owner, side, n, index)
        temperatures = (
            owner.T_h_by_period[n][index]
            if side == "hot"
            else owner.T_c_by_period[n][index]
        )
        stages = [float(T.value) - shift for T in temperatures]
        solved = (
            owner.T_h_by_period[n][index][owner.S]
            if side == "hot"
            else owner.T_c_by_period[n][index][0]
        )
        outlet = float(solved.value) - shift
        end = tail_end(owner, side, n, index)
        farthest = min(stages) if side == "hot" else max(stages)
        past = farthest < end if side == "hot" else farthest > end
        extended = stream_profile(owner, side, n, index, farthest if past else None)
        given = extended.clipped(supply, farthest if past else outlet)
    return moved_profile(
        given,
        solved_shift(owner, side, n, index),
        solved_scale(owner, side, n, index),
    )


def _any_flag(by_utility) -> bool:
    """Whether any utility is offered at any boundary."""
    return any(any(by_boundary) for by_boundary in by_utility)


def _offered(feasible, restriction, index: int, tol: float) -> bool:
    """Whether a stream-end utility is both feasible and, under a
    ``[stream][utility]`` restriction, kept by it."""
    if restriction is None:
        return any(feasible)
    return any(flag and restriction[index][u] > tol for u, flag in enumerate(feasible))


def corners(owner, side: str, n: int, index: int) -> tuple[tuple[float, ...], ...]:
    """A stream's (supply, target, heat capacity flowrate, duty) at each
    corner of its box in period ``n``; today's values alone when it is
    fixed. A bound taken over a box is its largest over these."""
    if side == "hot":
        values = (
            owner.T_h_in_period[n][index],
            owner.T_h_out_period[n][index],
            owner.f_h_period[n][index],
            owner.Qtot_sh_period[n][index],
        )
    else:
        values = (
            owner.T_c_in_period[n][index],
            owner.T_c_out_period[n][index],
            owner.f_c_period[n][index],
            owner.Qtot_sc_period[n][index],
        )
    box = _box(owner, side, index)
    if box is None:
        return (values,)
    supply, target, cp, duty = values
    # A free tail's outlet reaches its end, its duty its tail heat more.
    ends = [(target, duty)]
    if box.tail is not None:
        ends.append(
            (
                tail_end(owner, side, n, index),
                duty + tail_heat(owner, side, n, index),
            )
        )
    return tuple(
        (supply + shift, end + shift, cp * scale, end_duty * scale)
        for shift in (-box.shift, box.shift)
        for scale in box.scale
        for end, end_duty in ends
    )


def hottest(owner, side: str, n: int, index: int) -> float:
    """The hottest a stream's temperatures reach over its box."""
    return max(_temperatures(owner, side, n, index))


def coldest(owner, side: str, n: int, index: int) -> float:
    """The coldest a stream's temperatures reach over its box."""
    return min(_temperatures(owner, side, n, index))


def create_scale_variables(owner) -> None:
    """A scale variable per period for each free stream whose duty may
    change, in ``free_scale_h`` and ``free_scale_c`` by period and position.
    """
    owner.free_scale_h = [{} for _n in range(owner.N_periods)]
    owner.free_scale_c = [{} for _n in range(owner.N_periods)]
    # Made side by side and period by period, the order of today's model.
    for boxes, by_period in (
        (owner.free_hot, owner.free_scale_h),
        (owner.free_cold, owner.free_scale_c),
    ):
        for n, scales in enumerate(by_period):
            for index, box in boxes.items():
                if box.scale == (1.0, 1.0):
                    continue
                scales[index] = owner.m.Var(value=1.0, lb=box.scale[0], ub=box.scale[1])


def duty(owner, side: str, n: int, index: int):
    """A stream's duty in period ``n``: a free stream's times its scale; a
    free tail's, the heat its profile gives up to its outlet."""
    # A stream off in the period has no heat coordinates to read there.
    if tail(owner, side, index) is not None and not _piecewise._off(
        owner, side, n, index
    ):
        if side == "hot":
            outlet = owner.Q_coordinate_h_by_period[n][index][owner.S]
        else:
            outlet = owner.Q_coordinate_c_by_period[n][index][0]
        return _scaled(owner, side, n, index, outlet)
    given = (owner.Qtot_sh_period if side == "hot" else owner.Qtot_sc_period)[n][index]
    return _scaled(owner, side, n, index, given)


def largest_duty(owner, side: str, n: int, index: int) -> float:
    """A stream's largest duty over its box in period ``n``: its given duty
    when it is fixed, so a bound on it is today's."""
    given = (owner.Qtot_sh_period if side == "hot" else owner.Qtot_sc_period)[n][index]
    box = _box(owner, side, index)
    if box is None:
        return given
    if box.tail is not None:
        given = given + tail_heat(owner, side, n, index)
    return given * box.scale[1]


def cp(owner, side: str, n: int, index: int):
    """A stream's heat capacity flowrate in period ``n``: a free stream's
    times its scale."""
    given = (owner.f_h_period if side == "hot" else owner.f_c_period)[n][index]
    return _scaled(owner, side, n, index, given)


def shift(owner, side: str, n: int, index: int):
    """How far a stream's temperatures moved in period ``n`` (K): its inlet
    variable less its supply temperature, or 0 for a stream that does not
    shift."""
    box = _box(owner, side, index)
    if box is None or box.shift == 0.0:
        return 0.0
    supply, _ = _ends(owner, side, n, index)
    if side == "hot":
        return owner.T_h_by_period[n][index][0] - supply
    return owner.T_c_by_period[n][index][owner.S] - supply


def is_free(owner, side: str, index: int) -> bool:
    """Whether a stream moves in the model (a box of non-zero width)."""
    return _box(owner, side, index) is not None


def shifts(owner, side: str, index: int) -> bool:
    """Whether a stream's temperatures shift in the model."""
    box = _box(owner, side, index)
    return box is not None and box.shift != 0.0


def unshifted(owner, side: str, n: int, index: int, temperature):
    """``temperature`` of a stream in its given frame: less its shift, or
    itself for a stream that does not shift (so its expression is today's).
    """
    if not shifts(owner, side, index):
        return temperature
    return temperature - shift(owner, side, n, index)


def _scaled(owner, side: str, n: int, index: int, given):
    """``given`` times a stream's scale variable, or itself for a stream
    that does not scale (so its expression is today's)."""
    scales = getattr(owner, "free_scale_h" if side == "hot" else "free_scale_c", None)
    if scales is None or index not in scales[n]:
        return given
    return given * scales[n][index]


scaled = _scaled


def supply_span(owner, n: int, i: int, j: int) -> float:
    """The widest gap between a hot and a cold stream's supply temperatures
    over their boxes."""
    hot = _temperatures(owner, "hot", n, i)[:2]
    cold = _temperatures(owner, "cold", n, j)[:2]
    return max(abs(h - c) for h in hot for c in cold)


def _temperatures(owner, side: str, n: int, index: int) -> tuple[float, ...]:
    """A stream's supply and target temperatures at both ends of its shift."""
    supply, target = _ends(owner, side, n, index)
    box = _box(owner, side, index)
    shift = 0.0 if box is None else box.shift
    if tail(owner, side, index) is not None:
        # A free tail's outlet reaches its end.
        end = tail_end(owner, side, n, index)
        target = min(target, end) if side == "hot" else max(target, end)
    return (supply - shift, supply + shift, target - shift, target + shift)


def _ends(owner, side: str, n: int, index: int) -> tuple[float, float]:
    if side == "hot":
        return owner.T_h_in_period[n][index], owner.T_h_out_period[n][index]
    return owner.T_c_in_period[n][index], owner.T_c_out_period[n][index]


def inlet(owner, side: str, n: int, index: int):
    """A stream's inlet temperature in the model: a parameter at its supply
    temperature, or a variable within the box of a stream that shifts."""
    supply, _ = _ends(owner, side, n, index)
    box = _box(owner, side, index)
    if box is None or box.shift == 0.0:
        return owner.m.Param(value=supply)
    return owner.m.Var(value=supply, lb=supply - box.shift, ub=supply + box.shift)


CONDENSING_SPAN = 0.05
"""The widest a condensing segment spans (K); a cycle writes 0.01 K."""


def tail(owner, side: str, index: int) -> tuple[float, float] | None:
    """A condenser's or an evaporator's free tail, ``(capacity share,
    gap)``, or None (``FreeStream.tail``)."""
    box = _box(owner, side, index)
    return None if box is None else box.tail


def balanced_by_its_stages(owner, side: str, index: int) -> bool:
    """Whether a stream's stage balances alone carry its duty: a free tail
    meets no stream-end utility (``refuse_unsupported``), so a stream
    balance beside them would repeat their sum, which left Ipopt at locally
    infeasible points (R12). With staged utilities on, it keeps its
    balance."""
    return tail(owner, side, index) is not None and not getattr(
        owner, "staged_utilities", False
    )


def tail_end(owner, side: str, n: int, index: int) -> float:
    """The farthest a free tail's outlet may reach in period ``n``, in its
    stream's given frame: a condenser's no lower than its circuit's
    evaporating temperature plus the least approach of a match its stream
    may make (user 2026-12-23), an evaporator's no higher than its
    circuit's condensing temperature less that approach (R12 step 4). A
    given outlet already past that runs no further: its end is the outlet
    (a target may subcool a condenser to its circuit's evaporating
    temperature)."""
    _share, gap = tail(owner, side, index)
    _supply, target = _ends(owner, side, n, index)
    reach = _box(owner, side, index).reach
    feasible = getattr(owner, "z_feasible", None)
    if side == "hot":
        approaches = [
            _approach._recovery_approach_temperature(owner, index, j, n)
            for j in range(owner.J)
            if feasible is None or any(feasible[index][j])
        ]
        floor = target - gap + (min(approaches) if approaches else 0.0)
        return min(max(floor, target - reach), target)
    approaches = [
        _approach._recovery_approach_temperature(owner, i, index, n)
        for i in range(owner.I)
        if feasible is None or any(feasible[i][index])
    ]
    ceiling = target + gap - (min(approaches) if approaches else 0.0)
    return max(min(ceiling, target + reach), target)


def tail_capacity(owner, side: str, n: int, index: int) -> float:
    """A free tail's heat capacity flowrate in period ``n`` at the given
    scale: its share of its stream's given duty."""
    share, _gap = tail(owner, side, index)
    given = (owner.Qtot_sh_period if side == "hot" else owner.Qtot_sc_period)[n]
    return share * given[index]


def tail_heat(owner, side: str, n: int, index: int) -> float:
    """The most heat a free tail adds past its stream's given outlet, at
    the given scale: its flowrate on to its end (0 without a tail)."""
    if tail(owner, side, index) is None:
        return 0.0
    _supply, target = _ends(owner, side, n, index)
    end = tail_end(owner, side, n, index)
    return tail_capacity(owner, side, n, index) * max(abs(target - end), 0.0)


def stream_profile(owner, side: str, n: int, index: int, end: float | None = None):
    """A process stream's given profile in period ``n``, between its supply
    and target; a free tail's runs on past its target at the tail's
    flowrate to the tail's end (or to ``end``, a solved outlet past it)."""
    from ...solver.piecewise import PiecewiseThermalProfile, profile_from_solver_arrays

    given = profile_from_solver_arrays(
        owner.solver_arrays, side=side, parent_index=index, period_index=n
    ).clipped(*_ends(owner, side, n, index))
    capacity = tail_capacity(owner, side, n, index) if tail(owner, side, index) else 0.0
    outlet = float(given.temperatures_out[-1])
    floor = tail_end(owner, side, n, index) if end is None else end
    if capacity * (outlet - floor if side == "hot" else floor - outlet) <= 0.0:
        return given

    def extended(values, last):
        return np.append(np.asarray(values, dtype=float), last)

    return PiecewiseThermalProfile(
        identities=(*given.identities, f"{given.identities[-1]}.tail"),
        temperatures_in=extended(given.temperatures_in, outlet),
        temperatures_out=extended(given.temperatures_out, floor),
        duties=extended(given.duties, capacity * abs(outlet - floor)),
        heat_capacity_flowrates=extended(given.heat_capacity_flowrates, capacity),
        heat_transfer_coefficients=extended(
            given.heat_transfer_coefficients, given.heat_transfer_coefficients[-1]
        ),
        prices=extended(given.prices, given.prices[-1]),
        temperature_contributions=extended(
            given.temperature_contributions, given.temperature_contributions[-1]
        ),
    )


def tail_least_heat(profile, least: float = 0.0) -> float:
    """The heat a condenser's profile has given up, or an evaporator's
    taken, at the end of its condensing or evaporating segment (its last
    one spanning no more than ``CONDENSING_SPAN``): its outlet at no
    subcooling or superheat, or ``least`` K on past it along the profile
    (a fluid's least superheat, ``FreeStream.least``). Its whole heat when
    it has none."""
    temperatures_in = np.asarray(profile.temperatures_in)
    temperatures_out = np.asarray(profile.temperatures_out)
    spans = np.abs(temperatures_in - temperatures_out)
    condensing = [place for place, span in enumerate(spans) if span <= CONDENSING_SPAN]
    if not condensing:
        return profile.total_duty
    if least <= 0.0:
        return float(profile.cumulative_duties[condensing[-1] + 1])
    onward = np.sign(temperatures_out[-1] - temperatures_in[0])
    end = float(temperatures_out[condensing[-1]]) + onward * least
    farthest = float(temperatures_out[-1])
    end = min(end, farthest) if onward > 0 else max(end, farthest)
    return float(profile.heat_at_temperature(end))


def tail_lower_heat(owner, side: str, n: int, index: int, profile) -> float:
    """The least heat a free tail's outlet coordinate takes along its
    ``profile``: its phase change's end, its ``least`` on past it, and no
    further back from its given outlet than its ``reach``."""
    box = _box(owner, side, index)
    least = tail_least_heat(profile, box.least)
    if box.reach == float("inf"):
        return least
    supply, target = _ends(owner, side, n, index)
    back = (
        min(target + box.reach, supply)
        if side == "hot"
        else max(target - box.reach, supply)
    )
    return max(least, float(profile.heat_at_temperature(back)))


def _box(owner, side: str, index: int) -> FreeStream | None:
    """A stream's box, or None when it is fixed. The pinch design models
    have no free streams."""
    return getattr(owner, "free_hot" if side == "hot" else "free_cold", {}).get(index)
