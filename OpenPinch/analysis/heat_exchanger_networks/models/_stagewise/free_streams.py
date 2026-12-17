"""Free streams: a stream whose temperatures shift and whose duty scales.

The free heat pump in evolution (review row 10.10, the 2026-11-25 plan's row
6.3) lets a heat pump's condenser or evaporator move inside a box. Its
supply and target temperatures shift together by a model variable within
``shift`` K either way, and its duty and heat capacity flowrate scale by a
model variable within ``scale``. A box of zero width is the model of today.
"""

from __future__ import annotations

from dataclasses import dataclass

from .._base import piecewise as _piecewise


@dataclass(frozen=True)
class FreeStream:
    """The box a free stream moves in: its temperatures within ``shift`` K
    of the given ones, its duty within ``scale`` (lower, upper) times the
    given one."""

    shift: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)
    group: str | None = None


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
        if box.shift != 0.0 or box.scale != (1.0, 1.0)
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
    meets = [
        names["hot", i]
        for i, box in owner.free_hot.items()
        if box.shift != 0.0
        and _offered(owner.z_cu_feasible[i], restriction[2], i, owner.tol)
    ] + [
        names["cold", j]
        for j, box in owner.free_cold.items()
        if box.shift != 0.0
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


def solved_point(owner) -> dict[str, list[tuple[float, float]]]:
    """Each moving free stream's solved (shift in K, scale) per period, by
    key: the point its streams are fixed at for the network verified."""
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
                for n in range(owner.N_periods)
            ]
    return point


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
    return tuple(
        (supply + shift, target + shift, cp * scale, duty * scale)
        for shift in (-box.shift, box.shift)
        for scale in box.scale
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
    The streams of one ``group`` share one variable per period (W12 row
    12.2), made for the group's first member, so a stream with no group
    gets its own as before.
    """
    owner.free_scale_h = [{} for _n in range(owner.N_periods)]
    owner.free_scale_c = [{} for _n in range(owner.N_periods)]
    # Made side by side and period by period, the order of today's model.
    shared = [{} for _n in range(owner.N_periods)]
    for boxes, by_period in (
        (owner.free_hot, owner.free_scale_h),
        (owner.free_cold, owner.free_scale_c),
    ):
        for n, scales in enumerate(by_period):
            for index, box in boxes.items():
                if box.scale == (1.0, 1.0):
                    continue
                if box.group is not None and box.group in shared[n]:
                    scales[index] = shared[n][box.group]
                    continue
                scales[index] = owner.m.Var(value=1.0, lb=box.scale[0], ub=box.scale[1])
                if box.group is not None:
                    shared[n][box.group] = scales[index]


def tie_group_shifts(owner) -> None:
    """Hold the shift of each stream of a ``group`` that shifts at its
    group's first shifting member's, in every period (W12 row 12.2): the
    group moves as one, within the narrowest of its members' boxes. A
    model with no group gains no equation."""
    for n in range(owner.N_periods):
        first = {}
        ties = []
        for side, boxes in (("hot", owner.free_hot), ("cold", owner.free_cold)):
            for index, box in boxes.items():
                if box.group is None or box.shift == 0.0:
                    continue
                if box.group not in first:
                    first[box.group] = (side, index)
                    continue
                leader_side, leader = first[box.group]
                ties.append(
                    shift(owner, side, n, index) == shift(owner, leader_side, n, leader)
                )
        if ties:
            owner.m.Equations(ties)


def duty(owner, side: str, n: int, index: int):
    """A stream's duty in period ``n``: a free stream's times its scale."""
    given = (owner.Qtot_sh_period if side == "hot" else owner.Qtot_sc_period)[n][index]
    return _scaled(owner, side, n, index, given)


def largest_duty(owner, side: str, n: int, index: int) -> float:
    """A stream's largest duty over its box in period ``n``: its given duty
    when it is fixed, so a bound on it is today's."""
    given = (owner.Qtot_sh_period if side == "hot" else owner.Qtot_sc_period)[n][index]
    box = _box(owner, side, index)
    return given if box is None else given * box.scale[1]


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


def _box(owner, side: str, index: int) -> FreeStream | None:
    """A stream's box, or None when it is fixed. The pinch design models
    have no free streams."""
    return getattr(owner, "free_hot" if side == "hot" else "free_cold", {}).get(index)
