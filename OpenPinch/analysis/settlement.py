"""Where the heat of utilities goes: one settlement for every target.

Pure array functions: they know temperatures, kilowatts and prices, and
nothing of zones or streams, so each target can ask them.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import linprog

from ..domain.configuration import tol

__all__ = [
    "Demand",
    "Main",
    "Side",
    "cheapest_first",
    "given_on_the_pinch_side",
    "least_cost",
    "least_site_cost",
    "net_heat",
    "over_their_ranges",
    "refined",
]


def cheapest_first(demand: Demand, order, limits) -> np.ndarray:
    """The duty (kW) of each utility where those of ``order`` take, one after
    the other, the most that ``demand`` and their ``limits`` (kW) leave them."""
    duties = np.zeros(len(demand.given))
    room, total = demand.room, demand.total
    for i in order:
        given = demand.given[i]
        held = given > 0.0
        most = np.min(room[held] / given[held], initial=min(total, limits[i]))
        # Rounding is no duty, and would use up what a dearer one needs.
        duties[i] = most if most > tol else 0.0
        room = room - duties[i] * given
        total -= duties[i]
    return duties


class Demand(NamedTuple):
    """One side of a process: ``total`` (kW) for its utilities to serve, where
    each may give the share ``given`` (a row a utility) of its heat on the
    pinch side of each temperature, within the demand there, ``room`` (kW)."""

    given: np.ndarray
    room: np.ndarray
    total: float


class Main(NamedTuple):
    """A utility of a site: pieces ``(high, low, share of its heat)`` at its own
    temperatures, its cost ($/MWh) and its limit (kW). A ``default`` one was
    added for what the given ones cannot serve."""

    pieces: list[tuple[float, float, float]]
    cost: float
    limit: float
    default: bool = False


class Side(NamedTuple):
    """The utilities that serve one side of a target: each one's ``pieces``
    ``(end, end, share of its heat)``, the ``order`` they serve in, their
    ``limits`` (kW, infinite without one), those that are ``chillers``, and the
    ``costs`` a programme weighs them at, or None where they go by temperature."""

    is_hot: bool
    pieces: list[tuple[tuple[float, float, float], ...]]
    order: list[int]
    limits: np.ndarray
    chillers: np.ndarray
    costs: np.ndarray | None

    def duties(self, temperatures, demand) -> np.ndarray:
        """The duty (kW) of each utility on a ``demand`` that adds up from the
        pinch along the falling ``temperatures``.

        A chiller beside a limited cooler gets what no cooler could take if none
        had a limit: a cooler at its limit leaves the rest to the other coolers
        and the default CU (the user, 2026-12-27)."""
        ends = [end for each in self.pieces for piece in each for end in piece[:2]]
        temperatures, demand = refined(temperatures, demand, ends)
        total = float(demand[0] if self.is_hot else demand[-1])
        given = [
            given_on_the_pinch_side(temperatures, each, self.is_hot, 1.0)
            for each in self.pieces
        ]
        side = Demand(np.array(given), demand, total)
        limits = np.where(self.chillers, self.limits, np.inf)
        if self.chillers.any() and (limits != self.limits).any():
            needed = self._least(side, limits)
            limits = np.where(self.chillers, needed, self.limits)
        else:
            limits = self.limits
        return self._least(side, limits)

    def _least(self, demand: Demand, limits) -> np.ndarray:
        duties = cheapest_first(demand, self.order, limits)
        if self.costs is None:
            return duties
        return cheaper_where_one_slopes(duties, demand, self.costs, limits)


def cheaper_where_one_slopes(
    served: np.ndarray, side: Demand, costs, limits
) -> np.ndarray:
    """The duties ``served``, or those of least cost where they cost less or
    serve more.

    Serving the cheapest utility first costs the least unless one that slopes
    is held somewhere along its range (``given``, the share of each utility's
    heat on the pinch side of each temperature, is neither none nor all of it
    where no demand is left): it then uses up driving force that a dearer
    utility needs.
    """
    given, demand = side.given, side.room
    total = float(demand.max())
    slight = 1e-6 * max(total, 1.0)
    # A share this small is none here: a machine that ends a hair off a utility's
    # end leaves a trace of demand there, which bars no utility from serving. Where
    # a utility is held it still counts: a hair holds it as any row does.
    free = ~(given[:, demand <= slight] > 1e-4).any(axis=1)
    held = (demand > slight) & (demand - served @ given <= slight)
    along = given[free][:, held]
    if not ((along > 1e-9) & (along < 1.0 - 1e-9)).any():
        return served
    largest = float(np.abs(costs).max())
    spent = costs @ served + 10.0 * largest * max(total - served.sum(), 0.0)
    # A search asks this of every candidate, so the programme is only for those
    # where it could cost less.
    if _least_possible(side, costs, limits) >= spent - slight * largest:
        return served
    best = least_cost([side], costs, limits)
    if best is None:
        return served
    return best if costs @ best < spent - slight * largest else served


def _least_possible(side: Demand, costs, limits) -> float:
    """What no settlement costs less than: the cheapest utility gives all it
    could with none beside it, and the next by cost all the rest."""
    cheapest = int(np.argmin(costs))
    most = float(cheapest_first(side, [cheapest], limits)[cheapest])
    rest = float(np.min(np.delete(costs, cheapest), initial=np.inf))
    left = side.total - most
    return costs[cheapest] * most + (rest * left if left > 0.0 else 0.0)


def refined(T_segment, H_segment, temperatures):
    """``T_segment`` (descending) with each of ``temperatures`` strictly
    inside it inserted, and ``H_segment`` read straight between rows."""
    T = np.asarray(T_segment, dtype=float)
    H = np.asarray(H_segment, dtype=float)
    if T.size < 2:
        return T, H
    ends = np.asarray(temperatures, dtype=float)
    ends = ends[(ends > T.min() + tol) & (ends < T.max() - tol)]
    ends = ends[np.abs(T[:, None] - ends).min(axis=0) > tol]
    if not ends.size:
        return T, H
    refined = np.unique(np.concatenate([T, ends]))[::-1]
    # np.interp needs ascending abscissae; the rows are kept as they were.
    heat = np.interp(refined, T[::-1], H[::-1])
    return refined, heat


def _at_the_rows(temperatures: np.ndarray, pieces) -> list[tuple]:
    """``pieces`` ``(end, end, kW or share)`` with each end that lies within
    ``tol`` of one of the ``temperatures`` at it: a table rounds its rows, and
    0.01 K holds enough heat for that to show."""

    def at(end: float) -> float:
        row = temperatures[np.argmin(np.abs(temperatures - end))]
        return float(row) if abs(row - end) <= tol else end

    return [(at(first), at(second), heat) for first, second, heat in pieces]


def over_their_ranges(
    temperatures, demand, uses, *, is_hot: bool, settled=None, order=()
):
    """The ``demand`` on a site's mains, which adds up from the pinch along the
    falling ``temperatures``, with what a machine leaves inside the range of a
    main spread evenly over that range.

    That heat is the main's own to serve, and a main serves its range evenly:
    read where the machine stopped, all of it lies at one end, which the main
    could not reach. ``uses`` holds each main's pieces ``(high, low, kW)`` with
    no machine. Mains that overlap share what is left there as they did before,
    and demand outside every range stays where it is. ``settled`` holds the
    pieces at the duties that the mains' limits leave them with no machine, for
    what is left beyond a limit (``_from_the_limited``), and ``order`` the order
    they serve in. Returns the falling temperatures, with the ends of the ranges
    among them, and the demand there.
    """
    ends = [end for pieces in uses for piece in pieces for end in piece[:2]]
    grid, demand = refined(temperatures, demand, ends)
    left, used = np.abs(np.diff(demand)), _over_the_grid(grid, uses)
    before, whole = used.sum(axis=0), used.sum(axis=1)
    share = np.divide(left, before, out=np.zeros(len(left)), where=before > 0.0)
    kept = np.divide(used @ share, whole, out=np.zeros(len(whole)), where=whole > 0.0)
    left = np.where(before > 0.0, kept @ used, left)
    if settled is not None:
        bought = _over_the_grid(grid, settled)
        left = left + _from_the_limited(kept, used, bought, order, is_hot=is_hot)
    if is_hot:
        return grid, demand[-1] + np.append(np.cumsum(left[::-1])[::-1], 0.0)
    return grid, demand[0] + np.insert(np.cumsum(left), 0, 0.0)


def _over_the_grid(grid: np.ndarray, uses) -> np.ndarray:
    """The heat (kW) of each of ``uses`` between the rows of ``grid``."""
    width, middle = -np.diff(grid), (grid[:-1] + grid[1:]) / 2.0
    used = np.zeros((len(uses), len(width)))
    for own, pieces in zip(used, uses, strict=True):
        for high, low, heat in _at_the_rows(grid, pieces):
            if high - low > tol:
                within = (middle < high) & (middle > low)
                own += np.where(within, width * heat / (high - low), 0.0)
    return used


def _from_the_limited(kept, used, bought, order, *, is_hot: bool) -> np.ndarray:
    """The change (kW) between the rows where what a machine leaves of a main
    beyond its limit goes to the mains that stand in for it.

    ``used`` is what the processes want of each main, of which ``kept`` is left,
    and ``bought`` what the limits let them have. The mains stand in by
    ``order``, each up to what is bought of it. One can serve that heat where it
    lies if it gives none nearer the pinch. Hot oil that returns colder than
    limited steam does, and the processes take its heat over its own range: it
    stands in for no more than it does with no machine (``_standing_in``)."""
    wanted, most = used.sum(axis=1), bought.sum(axis=1)
    over = np.maximum(kept * wanted - most, 0.0)
    room = np.maximum(most - kept * wanted, 0.0)
    moved = np.zeros(used.shape[1])
    if not (over > tol).any():
        return moved
    from_the_pinch = slice(None, None, -1 if is_hot else 1)
    plan = _standing_in(used[:, from_the_pinch], bought[:, from_the_pinch])
    for limited in np.flatnonzero(over > tol):
        for main in np.asarray(order)[most[order] > 0.0]:
            change = bought[main] / most[main] - used[limited] / wanted[limited]
            nearer = (np.cumsum(change[from_the_pinch]) > 1e-9).any()
            reach = plan[limited, main] if nearer else np.inf
            part = min(over[limited], room[main], reach)
            over[limited], room[main] = over[limited] - part, room[main] - part
            if nearer:
                moved += part * change
    return moved


def _standing_in(used, bought) -> np.ndarray:
    """How much (kW) each main stands in for each other with no machine: what is
    ``bought`` of it over what is ``used`` for what is wanted of the other beyond
    its limit, the nearest to the pinch for the nearest. The rows run from the
    pinch."""
    beyond = used.sum(axis=1) - bought.sum(axis=1)
    plan, left = np.zeros((len(beyond), len(beyond))), np.abs(beyond)
    given = np.where(beyond[:, None] > 0.0, used, bought)
    middle = given @ np.arange(used.shape[1]) / np.maximum(given.sum(axis=1), tol)
    nearest = np.argsort(middle, kind="stable")
    for limited in nearest[beyond[nearest] > 0.0]:
        for main in nearest[beyond[nearest] < 0.0]:
            plan[limited, main] = min(left[limited], left[main])
            left[[limited, main]] -= plan[limited, main]
    return plan


def given_on_the_pinch_side(
    temperatures: np.ndarray, pieces, is_hot: bool, span: float
) -> np.ndarray:
    """The share of a utility's heat its ``pieces`` give on the pinch side of
    each temperature, times ``span``: for one piece over ``span``, the
    temperature difference to its pinch end."""
    given = np.zeros(len(temperatures))
    for first, second, share in _at_the_rows(temperatures, pieces):
        low, high = min(first, second), max(first, second)
        reach = temperatures - low if is_hot else high - temperatures
        reach = np.where(reach > tol, reach, 0.0)
        if high - low > tol:
            reach = np.where(reach < high - low - tol, reach, high - low)
            given += reach * (share * (span / (high - low)))
        else:
            given += np.where(reach > tol, share * span, 0.0)
    return given


def net_heat(uses, raises) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is left of the heat that utilities give and take once raised
    steam has served every use it is hot enough for.

    ``uses`` (heat taken from utilities) and ``raises`` (heat given to them)
    are pieces ``(high, low, kW)`` at the utilities' own temperatures, each
    spread evenly over its range. Heat flows down to the uses, the nearest
    first, so what is left over is as hot as it can be. Returns the falling
    temperatures, the heat still wanted below each and the heat still on
    offer above each.
    """
    grid = np.array(
        sorted({float(t) for piece in (*uses, *raises) for t in piece[:2]})[::-1]
    )
    wanted, offered = (_by_interval(grid, pieces) for pieces in (uses, raises))
    for k in range(len(wanted)):
        for j in range(k, -1, -1):
            served = min(wanted[k], offered[j])
            wanted[k] -= served
            offered[j] -= served
            if wanted[k] <= 0.0:
                break
    return (
        grid,
        np.append(np.cumsum(wanted[::-1])[::-1], 0.0),
        np.insert(np.cumsum(offered), 0, 0.0),
    )


def least_cost(demands: list[Demand], costs, limits) -> np.ndarray | None:
    """The duty (kW) of each utility that serves the ``demands`` of processes
    which exchange no heat at the least cost, together within its limit (kW,
    may be infinite), or None where they cannot.

    Serving the cheapest first comes to the same for utilities at one level,
    but not for hot oil, hot water or flue gas: the cheap one may use up the
    driving force that another needs.
    """
    count = len(costs)
    held = np.isfinite(limits)
    duties = _solved(
        np.tile(costs, len(demands)),
        [block_diag(*(demand.given.T for demand in demands))]
        + [np.hstack([np.eye(count)[held]] * len(demands))],
        [demand.room for demand in demands] + [np.asarray(limits)[held]],
        [block_diag(*(np.ones(count) for _ in demands))],
        [demand.total for demand in demands],
        np.full(count * len(demands), np.inf),
    )
    return None if duties is None else duties.reshape(-1, count).sum(axis=0)


def least_site_cost(
    processes: list[tuple[Demand, Demand]], hot, cold, *, fixed=()
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """What each process takes from the hot mains and raises on the cold ones,
    and what the site buys and sends out, at the least cost; None where the
    mains cannot serve them.

    Each process has a hot and a cold ``Demand``, and heat runs down from the
    mains it is raised on and bought at to those it is used and sent out at.
    ``fixed`` holds the same pairs (kW a main) of those whose duties stand, such
    as the sites of a region. No more is bought than an outlet that pays nothing
    would leave: the site is served first.
    """
    mains = (*hot, *cold)
    stand = np.zeros(len(mains)) + sum(np.concatenate(pair) for pair in fixed)
    block, blocks = len(mains), len(processes) + 1
    grid = np.array(sorted({t for m in mains for p in m.pieces for t in p[:2]}))
    above = np.array([_above(grid, main.pieces) for main in mains])
    # Uses and what is sent out take heat; what is raised and bought gives it.
    takes = np.where(np.arange(block) < len(hot), 1.0, -1.0)
    # A default main's level is made up, so no other main meets it there: the
    # site buys (sends out) just what is booked on it.
    default = np.array([main.default for main in mains])
    ledger = (np.where(default, 0.0, takes)[:, None] * above).T
    rows, room, totals, total = [], [], [], []
    for booked in np.eye(block)[default]:
        totals.append(np.concatenate([booked] * len(processes) + [-booked]))
        total.append(-booked @ stand)
    for k, sides in enumerate(processes):
        for at, side in zip((0, len(hot)), sides, strict=True):
            columns = slice(k * block + at, k * block + at + len(side.given))
            row = np.zeros((len(side.room), block * blocks))
            row[:, columns] = side.given.T
            rows.append(row)
            room.append(side.room)
            whole = np.zeros(block * blocks)
            whole[columns] = 1.0
            totals.append(whole)
            total.append(side.total)
    balance = np.hstack([ledger] * len(processes) + [-ledger])
    rows.append(balance[1:])
    room.append(-ledger[1:] @ stand)
    totals.append(balance[0])
    total.append(-ledger[0] @ stand)
    # Nor does the site buy more heat than its processes use, to run a cheap
    # main down past the level of a dear one: its recovery is never negative.
    uses = np.where(default, 0.0, np.arange(block) < len(hot))
    rows.append(np.concatenate([-uses] * len(processes) + [uses])[None, :])
    room.append([uses @ stand])

    costs = np.zeros(block * blocks)
    costs[-block:] = [main.cost for main in mains]
    # At one cost a process uses its coldest main and raises its hottest.
    hair = 1e-8 * max(1.0, float(np.abs(costs).max()))
    levels = takes * [main.pieces[0][0] for main in mains]
    ranks = np.argsort(np.argsort(levels))
    costs[:-block] = np.tile(hair * ranks, len(processes))
    limits = np.full(block * blocks, np.inf)
    limits[-block:] = [main.limit for main in mains]
    duties = _solved(np.maximum(costs, 0.0), rows, room, totals, total, limits)
    if duties is not None and any(main.cost < 0.0 for main in cold):
        bought = slice(-block, -len(cold))
        limits[bought] = duties[bought] + 1e-9 * max(1.0, *duties)
        duties = _solved(costs, rows, room, totals, total, limits)
    if duties is None:
        return None
    each = duties.reshape(blocks, block)
    return [(row[: len(hot)], row[len(hot) :]) for row in each]


def _above(grid: np.ndarray, pieces) -> np.ndarray:
    """The share of a main's heat above each temperature of ``grid``."""
    share = np.zeros(len(grid))
    for high, low, part in pieces:
        share += part * np.clip((high - grid) / (high - low), 0.0, 1.0)
    return share


def _solved(costs, rows, room, totals, total, limits) -> np.ndarray | None:
    solution = linprog(
        costs,
        A_ub=np.vstack(rows),
        b_ub=np.concatenate(room),
        A_eq=np.vstack(totals),
        b_eq=total,
        bounds=[(0.0, None if np.isinf(limit) else limit) for limit in limits],
        method="highs",
    )
    return np.maximum(solution.x, 0.0) if solution.status == 0 else None


def _by_interval(grid: np.ndarray, pieces) -> np.ndarray:
    """The heat (kW) of ``pieces`` in each interval of the falling ``grid``."""
    upper, lower = grid[:-1], grid[1:]
    heat = np.zeros(len(upper))
    for high, low, duty in pieces:
        shared = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0.0, None)
        heat += duty * shared / (high - low)
    return heat
