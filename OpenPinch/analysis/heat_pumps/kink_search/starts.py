"""The designs a kink search descends from.

Every unit starts on a kink of the sink and every evaporator on one of the
source. The cheapest ones that are not close to each other are kept.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import combinations
from math import gcd

import numpy as np

from ....contracts.hpr import HPRSearchBudget
from .costs import FAILED, CostedDesign, KinkCosts, dearer_by
from .designs import Design, Unit
from .moves import CascadeMoves

__all__ = ["LEAST_LIFT_K", "SAME_LEVELS_K", "CascadeStarts"]

# A machine starts with at least this lift (K).
LEAST_LIFT_K = 5.0
_ONE_UNIT_STARTS = 14
_TWO_UNIT_STARTS = 6
# The shares of a small evaluation budget spent once the one-unit starts, and
# then the two-unit ones, are costed. Steps of the golden ratio spread them.
_ONE_UNIT_BUDGET = 1.0 / 3.0
_TWO_UNIT_BUDGET = 0.5
_GOLDEN = 0.618
# Pairs of units are tried on this many kinks of the sink, over this many of
# the best evaporator sets, with these shares of the duty.
_PAIRED_LEVELS = 9
_PAIRED_EVAPORATOR_SETS = 4
_PAIR_SHARES = ((1.0, 1.0), (1.0, 3.0), (3.0, 1.0))
# Units one lift apart are tried over this many of them. Their levels are set
# this far over the lift, and they stay in the range of the kinks (K).
_LADDER_EVAPORATOR_SETS = 14
_OVER_LIFT_K = 1e-3
_OVER_COLDEST_K = 0.5
_OVER_HOTTEST_K = 3.0
# The upper unit is subcooled to this far over the lower one's level (K).
_OVER_NEXT_K = 0.01
# Two starts are one if they cost the same within this share, or if their
# levels are no further apart than this and their duties about the same.
_SAME_COST = 1e-6
SAME_LEVELS_K = 8.0
_SAME_DUTY = 0.35


class CascadeStarts:
    """Starting designs of a vapour compression cascade."""

    def __init__(self, moves: CascadeMoves, costs: KinkCosts) -> None:
        self.moves = moves
        self.costs = costs
        self.machine = moves.machine
        self.largest_duty = float(np.max(self.machine.args.H_cold))
        budget = getattr(self.machine.args, "search_budget", None) or HPRSearchBudget()
        self.budget = budget.maximum_evaluations

    def one_unit(self) -> list[CostedDesign]:
        """The best machines with one condenser at work."""
        tried = self._costed(self.singles(), _ONE_UNIT_BUDGET)
        return _distinct(tried, _ONE_UNIT_STARTS, self.close)

    def two_units(self, one_unit: list[CostedDesign]) -> list[CostedDesign]:
        """The best machines with two condensers at work, over the
        evaporators of the ``one_unit`` starts."""
        pairs = self.pairs([design for _, design in one_unit])
        tried = self._costed(pairs, _TWO_UNIT_BUDGET)
        return _distinct(tried, _TWO_UNIT_STARTS, self._same_levels)

    def _costed(self, designs: list[Design], share: float) -> list[CostedDesign]:
        """``designs`` costed, spread over their list, until one runs and the
        search has spent ``share`` of its budget."""
        costed = {}
        runs = False
        for i in _spread_order(len(designs)):
            if runs and self.costs.evaluations >= share * self.budget:
                break
            costed[i] = self.costs.at(designs[i])
            runs = runs or costed[i][0] < FAILED
        return [costed[i] for i in sorted(costed)]

    def singles(self) -> list[Design]:
        """One condenser over one set of evaporators, on every kink."""
        return [
            self._design([(level, 0.5)], evaporators)
            for level in self.moves.sink_levels
            for evaporators in self._evaporator_sets()
            if level - evaporators[0] >= LEAST_LIFT_K
        ]

    def pairs(self, singles: list[Design]) -> list[Design]:
        """Two condensers over the evaporators of ``singles``."""
        sets = list(dict.fromkeys(design.evaporators for design in singles))
        levels = _spread(self.moves.sink_levels, _PAIRED_LEVELS)
        pairs = [
            self._design(
                [(upper, 0.25 * shares[0]), (lower, 0.25 * shares[1])], evaporators
            )
            for evaporators in sets[:_PAIRED_EVAPORATOR_SETS]
            for lower, upper in combinations(levels, 2)
            if lower - evaporators[0] >= LEAST_LIFT_K
            for shares in _PAIR_SHARES
        ]
        return pairs + self._ladders(sets)

    def close(self, a: Design, b: Design) -> bool:
        """Two one-unit designs lie in the same basin."""
        duties = np.log(a.units[0].heat) - np.log(b.units[0].heat)
        return abs(duties) < _SAME_DUTY and self._same_levels(a, b)

    def _ladders(self, sets: list[tuple[float, ...]]) -> list[Design]:
        """Two condensers and the evaporators each the shortest lift apart,
        one condenser on a kink, both subcooled to the level below them."""
        lift = self.machine.shortest_lift + _OVER_LIFT_K
        kinks = self.moves.sink_levels
        coldest, hottest = min(kinks), max(kinks)
        steps = [(t, t - lift) for t in kinks] + [(t + lift, t) for t in kinks]
        ladders: dict[tuple[float, ...], Design] = {}
        for upper, lower in steps:
            if (
                lower < coldest + _OVER_COLDEST_K
                or upper > self.machine.hottest_condenser
                or upper > hottest + _OVER_HOTTEST_K
            ):
                continue
            for evaporators in sets[:_LADDER_EVAPORATOR_SETS]:
                placed = self._stepped_down(lower, evaporators, lift)
                key = tuple(round(level, 1) for level in (upper, *placed))
                if key in ladders or min(placed) < self.machine.coldest_evaporator:
                    continue
                design = self._design([(upper, 0.25), (lower, 0.25)], placed)
                units = (
                    replace(design.units[0], outlet=lower + _OVER_NEXT_K),
                    replace(design.units[1], outlet=coldest),
                )
                ladders[key] = replace(design, units=units)
        return list(ladders.values())

    def _stepped_down(
        self, condenser: float, evaporators: tuple[float, ...], lift: float
    ) -> list[float]:
        placed = []
        above = condenser
        for level in evaporators:
            above = min(level, above - lift)
            placed.append(above)
        return placed

    def _evaporator_sets(self) -> Iterable[tuple[float, ...]]:
        """One or two evaporators on kinks, and any others below them."""
        kinks = sorted(self.moves.source_levels, reverse=True)
        stages = int(self.machine.layout.n_evap)
        if stages == 1:
            return [(level,) for level in kinks]
        lift, coldest = self.machine.shortest_lift, self.machine.coldest_evaporator
        return [
            (
                upper,
                lower,
                *(max(lower - lift * (k + 1), coldest) for k in range(stages - 2)),
            )
            for upper, lower in combinations(kinks, 2)
        ]

    def _design(
        self, units: Sequence[tuple[float, float]], evaporators: Sequence[float]
    ) -> Design:
        """Units without subcooling: each a level and a share of the sink."""
        layout = self.machine.layout
        return Design(
            units=tuple(
                Unit(level, level, share * self.largest_duty) for level, share in units
            ),
            evaporators=tuple(evaporators),
            cool_splits=(1.0,) * (int(layout.n_evap) - 1),
            ihx=(0.0,) * int(layout.n_ihx),
        )

    def _same_levels(self, a: Design, b: Design) -> bool:
        first, second = (
            [*(unit.level for unit in d.units), *self.machine.evaporators(d)]
            for d in (a, b)
        )
        return max(abs(p - q) for p, q in zip(first, second)) < SAME_LEVELS_K


def _spread_order(count: int) -> list[int]:
    """0 to ``count`` - 1, any first few of them spread over the whole."""
    step = max(round(_GOLDEN * count), 1)
    while gcd(step, count) > 1:
        step += 1
    return [i * step % count for i in range(count)]


def _spread(levels: Sequence[float], count: int) -> list[float]:
    """``count`` of ``levels``, spread evenly over them with both ends."""
    ordered = sorted(levels)
    if len(ordered) <= count:
        return ordered
    last = len(ordered) - 1
    return [ordered[round(i * last / (count - 1))] for i in range(count)]


def _distinct(tried: list[CostedDesign], count: int, close) -> list[CostedDesign]:
    """The ``count`` cheapest designs, none of them ``close`` to a cheaper."""
    kept: list[CostedDesign] = []
    for cost, design in sorted(tried, key=lambda costed: costed[0]):
        if cost >= FAILED or len(kept) >= count:
            break
        if not any(
            abs(dearer_by(cost, other)) < _SAME_COST or close(design, known)
            for other, known in kept
        ):
            kept.append((cost, design))
    return kept
