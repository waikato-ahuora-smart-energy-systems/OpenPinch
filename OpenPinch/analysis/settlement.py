"""Where the heat of utilities goes: one settlement for every target.

Pure array functions: they know temperatures, kilowatts and prices, and
nothing of zones or streams, so each target can ask them.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog

__all__ = ["Demand", "Main", "least_cost", "least_site_cost", "net_heat"]


class Demand(NamedTuple):
    """One side of a process: ``total`` (kW) for its utilities to serve, where
    each may give the share ``given`` (a row a utility) of its heat on the
    pinch side of each temperature, within the demand there, ``room`` (kW)."""

    given: np.ndarray
    room: np.ndarray
    total: float


class Main(NamedTuple):
    """A utility of a site: pieces ``(high, low, share of its heat)`` at its own
    temperatures, its cost ($/MWh) and its limit (kW)."""

    pieces: list[tuple[float, float, float]]
    cost: float
    limit: float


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


def least_cost(demand: Demand, costs, limits) -> np.ndarray | None:
    """The duty (kW) of each utility that serves ``demand`` at the least cost
    within its limit (kW, may be infinite), or None where they cannot.

    Serving the cheapest first comes to the same for utilities at one level,
    but not for hot oil, hot water or flue gas: the cheap one may use up the
    driving force that another needs.
    """
    return _solved(
        costs,
        [demand.given.T],
        [demand.room],
        [np.ones(len(costs))],
        [demand.total],
        limits,
    )


def least_site_cost(processes: list[tuple[Demand, Demand]], hot, cold):
    """What each process takes from the hot mains and raises on the cold ones,
    and what the site buys and sends out, at the least cost; None where the
    mains cannot serve them.

    Each process has a hot and a cold ``Demand``, and heat runs down from the
    mains it is raised on and bought at to those it is used and sent out at.
    No more is bought than an outlet that pays nothing would leave: the site
    is served first.
    """
    mains = (*hot, *cold)
    block, blocks = len(mains), len(processes) + 1
    grid = np.array(sorted({t for m in mains for p in m.pieces for t in p[:2]}))
    above = np.array([_above(grid, main.pieces) for main in mains])
    # Uses and what is sent out take heat; what is raised and bought gives it.
    takes = np.where(np.arange(block) < len(hot), 1.0, -1.0)
    ledger = (takes[:, None] * above).T
    rows, room, totals, total = [], [], [], []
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
    room.append(np.zeros(len(grid) - 1))
    totals.append(balance[0])
    total.append(0.0)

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
