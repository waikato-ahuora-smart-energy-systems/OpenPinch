"""The least bill of a site's utilities, by a linear programme of its own.

A second route to the figure of a Total Site target. It reads the case as the
user writes it and takes nothing from OpenPinch: each process cascades its own
heat at its shifted temperatures (Papoulias and Grossmann's transshipment
model) and may take heat from a utility level or raise it; the utility system
joins the processes at the levels' real temperatures, buys what they lack and
rejects what is left.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def least_site_bill(
    case: dict, *, carbon_price: float = 0.0, own_recovery: bool = False
) -> float:
    """The least bill ($/h) of ``case``, a problem's streams and utilities.

    Streams and utilities are linear and one-period, in degC, kW and $/MWh; a
    utility's type is Hot, Cold or Both. ``carbon_price`` is in $/t, for an
    ``emission_factor`` in kg/kWh, and a ``maximum_heat_flow`` limits what the
    site buys. With ``own_recovery`` each process takes no more heat from the
    utilities than it lacks after its own heat recovery, as in a Total Site
    target; without, it may take more to raise steam above its own pinch.
    """
    programme = _Programme()
    sources = [u for u in case["utilities"] if u["type"] != "Cold"]
    sinks = [u for u in case["utilities"] if u["type"] != "Hot"]
    used = {u["name"]: [] for u in sources}
    raised = {u["name"]: [] for u in sinks}
    for zone in sorted({s["zone"] for s in case["streams"]}):
        streams = [s for s in case["streams"] if s["zone"] == zone]
        taken = _process(programme, streams, sources, sinks, used, raised)
        if own_recovery:
            alone = _Programme()
            for duty in _process(alone, streams, sources, sinks):
                alone.costs[duty] = 1.0
            programme.balances.append(
                {None: -alone.least_cost()} | dict.fromkeys(taken, 1.0)
            )
    system = []
    for levels, taken, sign in ((sources, used, 1.0), (sinks, raised, -1.0)):
        for u in levels:
            carbon = u.get("emission_factor", 0.0) * carbon_price
            bought = programme.variable(
                (u["price"] + carbon) / 1000.0, most=u.get("maximum_heat_flow")
            )
            heat = {bought: sign} | dict.fromkeys(taken[u["name"]], -sign)
            system.append((*_range(u, 0.0), heat))
    programme.cascade(system)
    return programme.least_cost()


def _process(
    programme: _Programme, streams, sources, sinks, used=None, raised=None
) -> list[int]:
    """Cascade one process's ``streams`` with the utilities it may take heat
    from and raise, whose variables join ``used`` and ``raised``; those of the
    heat it takes."""
    pieces = []
    for s in streams:
        sign = 1.0 if s["t_supply"] > s["t_target"] else -1.0
        pieces.append((*_range(s, -sign), {None: sign * s["heat_flow"]}))
    duties = []
    for levels, taken, sign in ((sources, used, 1.0), (sinks, raised, -1.0)):
        for u in levels:
            duty = programme.variable()
            if taken is not None:
                taken[u["name"]].append(duty)
            if sign > 0.0:
                duties.append(duty)
            pieces.append((*_range(u, -sign), {duty: sign}))
    programme.cascade(pieces)
    return duties


def _range(item: dict, shift: float) -> tuple[float, float]:
    ends = (item["t_supply"], item["t_target"])
    return max(ends) + shift * item["dt_cont"], min(ends) + shift * item["dt_cont"]


class _Programme:
    """Variables of at least 0, their costs, and one heat balance an interval."""

    def __init__(self) -> None:
        self.costs: list[float] = []
        self.bounds: list[tuple[float, float | None]] = []
        self.balances: list[dict] = []

    def variable(self, cost: float = 0.0, most: float | None = None) -> int:
        self.costs.append(cost)
        self.bounds.append((0.0, most))
        return len(self.costs) - 1

    def cascade(self, pieces: list) -> None:
        """Balance ``pieces``, heat running down from interval to interval.

        A piece is its hot end, its cold end and the heat (kW) it gives over
        them: a number under None, and a factor under each variable.
        """
        grid = sorted({t for hot, cold, _ in pieces for t in (hot, cold)})[::-1]
        above = None
        for hot, cold in zip(grid, grid[1:]):
            balance: dict = {}
            for top, bottom, heat in pieces:
                share = max(min(top, hot) - max(bottom, cold), 0.0) / (top - bottom)
                for key, value in heat.items():
                    balance[key] = balance.get(key, 0.0) + share * value
            if above is not None:
                balance[above] = 1.0
            if cold != grid[-1]:
                above = self.variable()
                balance[above] = -1.0
            self.balances.append(balance)

    def least_cost(self) -> float:
        matrix = np.zeros((len(self.balances), len(self.costs)))
        given = np.zeros(len(self.balances))
        for row, balance in enumerate(self.balances):
            for key, value in balance.items():
                if key is None:
                    given[row] = -value
                else:
                    matrix[row, key] = value
        solution = linprog(
            self.costs, A_eq=matrix, b_eq=given, bounds=self.bounds, method="highs"
        )
        assert solution.status == 0, solution.message
        return float(solution.fun)
