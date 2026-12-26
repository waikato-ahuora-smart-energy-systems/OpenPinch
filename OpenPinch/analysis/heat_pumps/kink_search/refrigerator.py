"""The kink search of refrigerators.

A refrigerator's duty is on its evaporators. Every condenser but the top one
takes a share of the sink it can reach, so all of them are always at work.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

from .coordinates import RefrigeratorCoordinates
from .costs import CostedDesign
from .designs import Design, Unit
from .moves import (
    SAME_K,
    STEPS_K,
    SUBCOOLED_K,
    CascadeMoves,
    LevelMove,
    Reach,
    levels_around,
    with_unit,
)
from .starts import LEAST_LIFT_K, SAME_LEVELS_K, CascadeStarts
from .structures import CascadeStructures, hottest_first

__all__ = ["RefrigeratorMoves", "RefrigeratorStarts", "RefrigeratorStructures"]

# A second evaporator starts at least this far below the first (K).
_LEAST_BETWEEN_K = 3.0
# An evaporator's whole share counts as this many degrees between starts (K).
_PER_SHARE_K = 30.0

# A stage that is started or stopped takes none of its duty or all of it.
_ON_AND_OFF = (0.0, 1.0)
# How far below its condenser an outlet is tried (K).
_OUTLET_DEPTHS_K = (0.0, 5.0, 10.0, 20.0, 35.0)
# An evaporator with a smaller share of the source than this stands idle.
_IDLE_SHARE = 1e-6


class RefrigeratorMoves(CascadeMoves):
    """The moves of a refrigerator."""

    _control_values = {"ihx": (0.0, 0.3, 0.6, 1.0)}

    def coordinates(self) -> RefrigeratorCoordinates:
        return RefrigeratorCoordinates(
            self.machine, self.sink_levels, self.source_levels
        )

    def outlets(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One condenser's outlet moved, to any kink below it."""
        placed = design.units[unit]
        tried = {placed.level - depth for depth in _OUTLET_DEPTHS_K}
        tried |= {placed.outlet + step * reach.step for step in STEPS_K}
        if reach.on_kinks:
            tried |= {kink for kink in self.sink_levels if kink < placed.level}
        return [
            with_unit(design, unit, outlet=outlet)
            for outlet in sorted(tried)
            if outlet <= placed.level and abs(outlet - placed.outlet) > SAME_K
        ]

    def together(self, design: Design, reach: Reach) -> list[Design]:
        """The whole machine moved by the same step, the condensers without
        the top one, all of them, or the coldest with its evaporator."""
        units = range(len(design.units))
        stages = range(len(design.evaporators))
        groups = (
            (units, stages),
            (units[1:], ()),
            (units, ()),
            (units[-1:], stages[:1]),
        )
        return [
            self._shifted(design, moved, cooled, step * reach.step)
            for step in STEPS_K
            for moved, cooled in groups
        ]

    def duty_moves(self, design: Design) -> list[LevelMove]:
        """Each evaporator's share, then those of the lower condensers."""
        stages = range(len(design.evaporators))
        lower = range(1, len(design.units))
        return [(self.source_shares, i) for i in stages] + [
            (self.sink_shares, i) for i in lower
        ]

    def source_shares(self, design: Design, stage: int, reach: Reach) -> list[Design]:
        """One evaporator's share of the source it can reach moved."""
        shares = design.cool_splits
        return [
            replace(design, cool_splits=(*shares[:stage], share, *shares[stage + 1 :]))
            for share in _shares_around(shares[stage])
        ]

    def sink_shares(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One condenser's share of the sink it can reach moved."""
        return [
            with_unit(design, unit, heat=share)
            for share in _shares_around(design.units[unit].heat)
        ]

    def condensers(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One condenser's level moved, with its outlet kept and moved along;
        with the top one, the others in proportion too."""
        machine = self.machine
        placed = design.units[unit]
        kinks = {*self.sink_levels, *self._condenser_kinks(design, unit)}
        subcooling = placed.level - placed.outlet
        tried = []
        for level in levels_around(
            kinks,
            placed.level,
            reach,
            low=machine.coldest_condenser,
            high=machine.hottest_condenser,
        ):
            moved = with_unit(
                design, unit, level=level, outlet=min(placed.outlet, level)
            )
            tried.append(moved)
            if subcooling > SUBCOOLED_K:
                tried.append(with_unit(moved, unit, outlet=level - subcooling))
            if unit == 0 and len(design.units) > 1:
                tried.append(self._followed(moved, placed.level))
        return [machine.ordered(design) for design in tried]

    def evaporators(self, design: Design, stage: int, reach: Reach) -> list[Design]:
        """One evaporator's level moved, the ones after it kept below."""
        machine = self.machine
        levels = design.evaporators
        above = [design.units[-1].level, *levels[:stage]]
        tried = []
        for level in levels_around(
            {*self.source_levels, *(t - machine.shortest_lift for t in above)},
            levels[stage],
            reach,
            low=machine.coldest_evaporator,
            high=machine.hottest_evaporator,
        ):
            later = [
                min(t, level if share > _IDLE_SHARE else level - machine.shortest_lift)
                for t, share in zip(
                    levels[stage + 1 :], design.cool_splits[stage + 1 :]
                )
            ]
            moved = replace(design, evaporators=(*levels[:stage], level, *later))
            tried.append(machine.ordered(moved))
        return tried

    def _shifted(self, design: Design, units, stages, step: float) -> Design:
        moved = [
            replace(u, level=u.level + step, outlet=u.outlet + step)
            if i in units
            else u
            for i, u in enumerate(design.units)
        ]
        evaporators = [
            level + step if i in stages else level
            for i, level in enumerate(design.evaporators)
        ]
        shifted = replace(design, units=tuple(moved), evaporators=tuple(evaporators))
        return self.machine.ordered(shifted)

    def _condenser_kinks(self, design: Design, unit: int) -> set[float]:
        """The levels a lift from the machine's others, and halfway between
        the two next to it."""
        lift = self.machine.shortest_lift
        units = design.units
        others = [u.level for i, u in enumerate(units) if i != unit]
        hotter = units[unit - 1].level if unit else self.machine.hottest_condenser
        last = unit == len(units) - 1
        colder = design.evaporators[0] if last else units[unit + 1].level
        return {
            *(t + lift for t in [*design.evaporators, *others]),
            *(t - lift for t in others),
            0.5 * (hotter + colder),
        }

    def _followed(self, moved: Design, level: float) -> Design:
        """``moved``, whose top condenser was at ``level``, with the others as
        far up from the evaporator to it as they were."""
        base = moved.evaporators[0]
        top, *lower = moved.units
        stretch = (top.level - base) / max(level - base, 1e-6)
        followed = []
        for unit in lower:
            to = base + (unit.level - base) * stretch
            outlet = unit.outlet + to - unit.level
            followed.append(replace(unit, level=to, outlet=outlet))
        return replace(moved, units=(top, *followed))


class RefrigeratorStructures(CascadeStructures):
    """One stage of a refrigerator elsewhere, started or stopped."""

    def around(self, design: Design) -> list[CostedDesign]:
        """Every evaporator and every condenser but the top one on every
        kink, with all of the duty it can take or none, costed."""
        tried = []
        for stage in range(len(design.evaporators)):
            for level, share in product(self.moves.source_levels, _ON_AND_OFF):
                stages = list(zip(design.evaporators, design.cool_splits))
                stages[stage] = level, share
                stages.sort(key=lambda placed: -placed[0])
                levels, shares = zip(*stages)
                tried.append(replace(design, evaporators=levels, cool_splits=shares))
        for unit in range(1, len(design.units)):
            for level, share in product(self._free_sink_levels(design), _ON_AND_OFF):
                units = list(design.units)
                units[unit] = Unit(level, level, share)
                top, *lower = hottest_first(units)
                units = replace(top, heat=0.0), *lower
                tried.append(replace(design, units=units))
        return [self.costs.at(self.machine.ordered(other)) for other in tried]

    def _free_sink_levels(self, design: Design) -> list[float]:
        lift = self.machine.shortest_lift
        ends = {design.evaporators[0] + lift, design.units[0].level - lift}
        return sorted({*self.moves.sink_levels, *ends})


class RefrigeratorStarts(CascadeStarts):
    """Starting designs of a refrigerator."""

    def singles(self) -> list[Design]:
        """The top condenser on every kink of the sink over every one or two
        evaporators on kinks of the source."""
        return [
            self._stacked(level, evaporators, condensers)
            for level, first in product(
                self.moves.sink_levels, self.moves.source_levels
            )
            if level - first >= LEAST_LIFT_K
            for evaporators in self._under(first)
            for condensers in self._lower_condensers(level, first)
        ]

    def close(self, a: Design, b: Design) -> bool:
        """The top condenser, the upper evaporator and the last one's share
        are about the same."""
        shares = a.cool_splits[-1] - b.cool_splits[-1]
        apart = (
            a.units[0].level - b.units[0].level,
            a.evaporators[0] - b.evaporators[0],
            _PER_SHARE_K * shares,
        )
        return max(abs(distance) for distance in apart) < SAME_LEVELS_K

    def _under(self, first: float) -> list[list[tuple[float, float]]]:
        """An evaporator at ``first`` and those below it, each a level and a
        share: only the first at work, or a second one on a kink too."""
        machine = self.machine
        lift, coldest = machine.shortest_lift, machine.coldest_evaporator
        stages = int(machine.layout.n_evap)
        idle = max(first - lift, coldest)
        seconds = {idle}
        if stages > 1:
            kinks = self.moves.source_levels
            seconds |= {t for t in kinks if t < first - _LEAST_BETWEEN_K}
        return [
            [
                (first, 1.0),
                *(
                    (
                        max(second - lift * k, coldest),
                        1.0 if k == 0 and second != idle else 0.0,
                    )
                    for k in range(stages - 1)
                ),
            ]
            for second in sorted(seconds)
        ]

    def _lower_condensers(self, top: float, evaporator: float) -> list[list[float]]:
        """The condensers below the top one spread evenly down to the
        evaporator, or each the shortest lift below the one before it."""
        count = int(self.machine.layout.n_cond)
        if count == 1:
            return [[]]
        lift, coldest = self.machine.shortest_lift, self.machine.coldest_condenser
        lower = range(1, count)
        return [
            [evaporator + (top - evaporator) * (count - k) / count for k in lower],
            [max(top - lift * k, coldest) for k in lower],
        ]

    def _stacked(self, top: float, evaporators, condensers: list[float]) -> Design:
        levels, shares = zip(*evaporators)
        design = Design(
            units=tuple(Unit(level, level, 0.0) for level in (top, *condensers)),
            evaporators=levels,
            cool_splits=shares,
            ihx=(0.0,) * int(self.machine.layout.n_ihx),
        )
        return self.machine.ordered(design)


def _shares_around(share: float) -> list[float]:
    """None, half and all of what can be reached, and a little less and more
    than ``share``."""
    tried = {0.0, 0.5, 1.0, share * 0.8, share * 0.95}
    tried |= {min(share * 1.05, 1.0), min(share * 1.25, 1.0)}
    return [other for other in sorted(tried) if abs(other - share) > 1e-4]
