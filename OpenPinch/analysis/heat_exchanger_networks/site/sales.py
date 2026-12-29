"""How much heat a site may sell to an outlet that pays for it.

A site buys no steam to sell its heat (the user, 2026-12-27): what its
processes give off first replaces bought heat wherever it is hot enough, and
only the rest earns an outlet's credit. A network is judged on its own
heaters and coolers, by the temperatures of the process streams in them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ....contracts.synthesis.site import SiteUtilityLevels
from ....domain.enums import HeatExchangerKind
from .levels import SiteUtilitySystem
from .utility_system import letdowns

_KELVIN = 273.15
# Solved temperatures this close (K) are the same.
_SAME = 1e-2


@dataclass(frozen=True)
class _Piece:
    """Part of a heater's or a cooler's duty (kW) between two temperatures of
    its process stream (K, moved by the stream's contribution to the
    approach), on the utility level (index) it draws from or gives to."""

    heat: float
    top: float
    bottom: float
    level: int
    stream: int
    process: str


def utility_loads(network) -> list[dict[str, Any]]:
    """Each heater and cooler of ``network`` as plain data: its ``kind``
    (``"heater"`` or ``"cooler"``), ``utility`` and process ``stream``, and as
    ``periods`` the index, the duty (kW) and the stream's inlet and outlet
    temperature (K) of each period it runs in."""

    loads = []
    for unit in network.exchangers:
        if unit.kind is HeatExchangerKind.HOT_UTILITY:
            kind, side = "heater", "sink"
            utility, stream = unit.source_stream, unit.sink_stream
        elif unit.kind is HeatExchangerKind.COLD_UTILITY:
            kind, side = "cooler", "source"
            utility, stream = unit.sink_stream, unit.source_stream
        else:
            continue
        periods = [
            [
                state.period_idx,
                float(state.duty),
                getattr(state, f"{side}_inlet_temperature"),
                getattr(state, f"{side}_outlet_temperature"),
            ]
            for state in unit.period_states
            if state.active and state.duty > 0.0
        ]
        loads.append(
            {"kind": kind, "utility": utility, "stream": stream, "periods": periods}
        )
    return loads


def with_sale_limits(
    system: SiteUtilitySystem,
    loads: Iterable[Mapping[str, Any]],
    solver_arrays,
    processes: Collection[str] = (),
) -> SiteUtilitySystem:
    """``system`` with the ``credit_capacity`` of each level that pays for
    heat: what ``loads`` (``utility_loads``) leave for it in each period once
    their heat has served every heater it is hot enough for, through the
    site's levels or within one of the ``processes`` (stream-key prefixes)."""

    levels = system.levels.levels
    loads = list(loads)
    periods = len(system.levels.period_weights)
    limits: dict[int, list[float | None]] = {}
    barred = _barred_streams(system, solver_arrays)
    for n in range(periods):
        paying = [i for i, u in enumerate(levels) if u.dumps and u.dump_price[n] < 0.0]
        if not paying:
            continue
        edges = _level_edges(system, solver_arrays, n)
        pieces = _pieces(system, loads, solver_arrays, processes, n, edges)
        left = _left_to_sell(
            system.levels, *pieces, solver_arrays, n, edges, barred, paying
        )
        for i, heat in left.items():
            limits.setdefault(i, [None] * periods)[n] = heat
    return system.with_levels(
        level.model_copy(update={"credit_capacity": tuple(limits[i])})
        if i in limits
        else level
        for i, level in enumerate(levels)
    )


def _left_to_sell(
    site_levels: SiteUtilityLevels,
    raised: Sequence[_Piece],
    wanted: Sequence[_Piece],
    solver_arrays,
    n: int,
    edges: Mapping[str, Sequence[float]],
    barred: Mapping[str, Sequence[Collection[int]]],
    paying: Sequence[int],
) -> dict[int, float]:
    """The heat (kW) the coolers' pieces (``raised``) can sell to each
    ``paying`` level, at the highest credit, while they serve as much of the
    heaters' (``wanted``) as they can."""

    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    levels = site_levels.levels
    downs = letdowns(site_levels, n)
    forbidden = solver_arrays.arrays.get("forbidden_recovery")

    def recovers(hot: _Piece, cold: _Piece) -> bool:
        return (
            bool(hot.process)
            and hot.process == cold.process
            and not (forbidden is not None and forbidden[hot.stream][cold.stream])
            and hot.top >= cold.top - _SAME
            and hot.bottom >= cold.bottom - _SAME
        )

    # Every way the heat can go, from one row to another: a row per piece
    # and per level.
    need, level_row = len(raised), len(raised) + len(wanted)
    ways: list[tuple[str, int, int]] = []
    for j, piece in enumerate(raised):
        ways += [
            ("raise", j, level_row + i)
            for i, level in enumerate(levels)
            if i == piece.level
            or (
                level.dumps
                and piece.stream not in barred["raise"][i]
                and piece.bottom >= edges["raise"][i] - _SAME
            )
        ]
        ways += [
            ("serve", j, need + k)
            for k, cold in enumerate(wanted)
            if recovers(piece, cold)
        ]
        ways += [
            ("sell", j, i)
            for i in paying
            if i == piece.level or (piece.level, i) in downs
        ]
    for k, piece in enumerate(wanted):
        ways += [
            ("serve", level_row + i, need + k)
            for i, level in enumerate(levels)
            if i == piece.level
            or (
                level.imports
                and piece.stream not in barred["heat"][i]
                and piece.top <= edges["heat"][i] + _SAME
            )
        ]
    ways += [("down", level_row + hot, level_row + cold) for hot, cold in downs]

    left = dict.fromkeys(paying, 0.0)
    if not any(kind == "sell" for kind, _from, _to in ways):
        return left
    # Each row's flow out, less what flows into a level, plus what flows into
    # a heater, is at most its heat (none at a level). The last row is the
    # heat served, less than nothing.
    last = level_row + len(levels)
    entries = []
    for c, (kind, start, end) in enumerate(ways):
        entries.append((start, c, 1.0))
        if kind == "serve":
            entries += [(end, c, 1.0), (last, c, -1.0)]
        elif kind != "sell":
            entries.append((end, c, -1.0))
    at, column, share = zip(*entries, strict=True)
    rows = coo_matrix((share, (at, column)), shape=(last + 1, len(ways))).tocsr()
    most = [piece.heat for piece in (*raised, *wanted)] + [0.0] * len(levels)
    served = linprog(
        [-1.0 if kind == "serve" else 0.0 for kind, _from, _to in ways],
        A_ub=rows[:-1],
        b_ub=most,
        method="highs",
    ).fun
    sold = linprog(
        [levels[to].dump_price[n] if kind == "sell" else 0.0 for kind, _j, to in ways],
        A_ub=rows,
        b_ub=[*most, served + 1e-7 * max(1.0, -served)],
        method="highs",
    )
    for (kind, _j, to), heat in zip(ways, sold.x, strict=True):
        if kind == "sell":
            left[to] += float(heat)
    return left


def _own_share(solver_arrays) -> float:
    """What the case's own contributions are of the arrays': heat that is hot
    enough at them is hot enough, so a larger dt_cont multiplier leaves no
    more to sell."""
    multiplier = float(solver_arrays.configuration["active_dt_cont_multiplier"])
    return 1.0 / max(1.0, multiplier)


def _barred_streams(system, solver_arrays) -> dict[str, list[set[int]]]:
    """For each level the hot streams that may not raise it (``"raise"``) and
    the cold ones it may not heat (``"heat"``): ``HENS_FORBIDDEN_MATCHES``
    names them with every utility of the level."""

    hot_levels, cold_levels = system.members(solver_arrays)

    def barred(level: int, of_utility: Sequence[int], short: str) -> set[int]:
        mask = solver_arrays.arrays.get(f"forbidden_{short}")
        rows = [u for u, held in enumerate(of_utility) if held == level]
        if mask is None or not rows:
            return set()
        return {s for s in range(len(mask[0])) if all(mask[u][s] for u in rows)}

    levels = range(len(system.levels.levels))
    return {
        "raise": [barred(i, cold_levels, "cu") for i in levels],
        "heat": [barred(i, hot_levels, "hu") for i in levels],
    }


def _level_edges(system, solver_arrays, n: int) -> dict[str, list[float]]:
    """The temperatures (K, moved as a ``_Piece``'s) from which heat can be
    raised on each level (``"raise"``), and up to which each can heat
    (``"heat"``)."""

    levels = system.levels.levels
    hot_levels, cold_levels = system.members(solver_arrays)

    def contribution(level: int, of_utility: Sequence[int], short: str) -> float:
        if level not in of_utility:
            return 0.0
        held = solver_arrays.arrays[f"T_{short}_cont_period"][n]
        return _own_share(solver_arrays) * float(held[of_utility.index(level)])

    return {
        "raise": [
            level.t_high[n] + _KELVIN + contribution(i, cold_levels, "cu")
            for i, level in enumerate(levels)
        ],
        "heat": [
            level.t_low[n] + _KELVIN - contribution(i, hot_levels, "hu")
            for i, level in enumerate(levels)
        ],
    }


def _pieces(
    system, loads, solver_arrays, processes, n: int, edges
) -> tuple[list[_Piece], list[_Piece]]:
    """The coolers' and the heaters' duties in period ``n``, cut wherever a
    level or another heater or cooler of the process begins or ends."""

    names = [level.name for level in system.levels.levels]
    level_of = {
        utility: names.index(name)
        for utility, name in (*system.hot_utilities, *system.cold_utilities)
    }
    arrays, share = solver_arrays.arrays, _own_share(solver_arrays)
    whole: tuple[list[tuple], list[tuple]] = ([], [])
    ends: dict[str, set[float]] = {}
    for load in loads:
        cooler = load["kind"] == "cooler"
        side, short, sign = ("hot", "h", -1.0) if cooler else ("cold", "c", 1.0)
        stream = solver_arrays.axis_maps[f"{side}_process_streams"][load["stream"]]
        process = max(
            (p for p in processes if load["stream"].startswith(f"{p}.")),
            key=len,
            default="",
        )
        shift = sign * share * float(arrays[f"T_{short}_cont_period"][n][stream])
        line = [
            (min(a, b) + shift, max(a, b) + shift, float(cp))
            for a, b, cp, duty in zip(
                *(
                    arrays[f"{side}_segment_{name}_period"][n][stream]
                    for name in ("t_in", "t_out", "cp", "duty")
                ),
                strict=True,
            )
            if duty > 0.0
        ]
        for period, heat, enters, leaves in load["periods"]:
            if period != n:
                continue
            low, high = sorted((enters + shift, leaves + shift))
            ends.setdefault(process, set()).update((low, high))
            unit = _Piece(heat, high, low, level_of[load["utility"]], stream, process)
            whole[0 if cooler else 1].append((unit, line))
    return tuple(
        [
            piece
            for unit, line in units
            for piece in _cut(
                unit,
                line,
                [*edges[side], *(ends[unit.process] if unit.process else ())],
            )
        ]
        for units, side in zip(whole, ("raise", "heat"), strict=True)
    )


def _cut(unit: _Piece, line, cuts: Iterable[float]) -> list[_Piece]:
    """``unit`` in pieces between the ``cuts``, each with its share of the
    heat along the stream's ``line`` of ``(bottom, top, heat per K)``."""

    at = [unit.bottom]
    for cut in sorted(cuts):
        if at[-1] + _SAME < cut < unit.top - _SAME:
            at.append(cut)
    at.append(unit.top)
    parts = [
        sum(cp * max(0.0, min(b, top) - max(a, bottom)) for a, b, cp in line)
        for bottom, top in zip(at, at[1:])
    ]
    total = sum(parts)
    if total <= 0.0:
        return [unit]
    return [
        replace(unit, heat=unit.heat * part / total, bottom=bottom, top=top)
        for bottom, top, part in zip(at, at[1:], parts)
        if part > 0.0
    ]
