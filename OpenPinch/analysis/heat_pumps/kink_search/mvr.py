"""The kink search of parallel vapour compression units that feed MVR stages.

Each unit has its own evaporator, which moves with it. The top unit may feed
the MVR stages, whose controls are searched as well.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product

from .costs import CostedDesign
from .designs import Design, Unit
from .moves import CascadeMoves, LevelMove, Reach, levels_around, with_unit
from .starts import LEAST_LIFT_K, CascadeStarts
from .structures import (
    APART_K,
    FIRST_SHARE,
    KEPT_SHARES,
    CascadeStructures,
    hottest_first,
)

__all__ = ["MvrMoves", "MvrStarts", "MvrStructures", "idle_mvr_starts"]

# A new unit's evaporator starts this far below its condenser (K).
_LEAST_NEW_LIFT_K = 10.0
# The two halves of a unit are this far apart, or at least the second (K).
_SPLIT_K = 12.0
_LEAST_SPLIT_K = 2.0
# MVR stages that take a smaller share of the vapour than this stand idle.
_IDLE_MVR_SHARE = 0.02
_STARTED_MVR = ("started_mvr", 0)
# What a start sets the MVR stages' other controls to.
_FIRST_MVR_CONTROL = 0.3


class MvrMoves(CascadeMoves):
    """The moves of parallel units and their MVR stages."""

    _control_values = {
        "mvr": (0.0, 0.15, 0.3, 0.5, 1.0),
        "mvr_subcool": (0.0, 0.5, 1.0),
        "ihx": (0.0, 0.3, 1.0),
    }

    def evaporators(self, design: Design, stage: int, reach: Reach) -> list[Design]:
        """One unit's evaporator moved."""
        unit = design.units[stage]
        return [
            with_unit(design, stage, evaporator=level)
            for level in levels_around(
                {*self.source_levels, unit.level - self.machine.shortest_lift},
                unit.evaporator,
                reach,
                low=self.machine.coldest_evaporator,
                high=self.machine.hottest_evaporator,
            )
            if level < unit.level - LEAST_LIFT_K
        ]

    def level_moves(self, design: Design) -> list[LevelMove]:
        """Each unit's condenser, then its evaporator."""
        return [
            (move, i)
            for i in range(len(design.units))
            for move in (self.condensers, self.evaporators)
        ]

    def together(self, design: Design, reach: Reach) -> list[Design]:
        """A unit's condenser and evaporator moved by the same step."""
        return [
            with_unit(
                design,
                i,
                level=unit.level + step,
                outlet=min(unit.outlet, unit.level + step),
                evaporator=self.machine.in_source(unit.evaporator + step),
            )
            for step in self.joint_steps(design, reach)
            for i, unit in enumerate(design.units)
            if self.in_sink(unit.level + step)
        ]

    def control_names(self, design: Design) -> list[tuple[str, int]]:
        """The fractions, then the idle MVR stages' start."""
        return [*super().control_names(design), _STARTED_MVR]

    def controls(self, design: Design, control: tuple[str, int]) -> list[Design]:
        if control != _STARTED_MVR:
            return super().controls(design, control)
        if design.mvr[0] >= _IDLE_MVR_SHARE:
            return []
        stages = len(design.mvr_subcool)
        return [
            replace(design, mvr=(share, *[lift] * stages, *design.mvr[1 + stages :]))
            for share in (0.05, 0.3, 1.0)
            for lift in (0.2, 0.4, 0.8)
        ]

    def condenser_kinks(self, design: Design, unit: int | None = None) -> set[float]:
        """The levels the shortest lift above a unit's own evaporator."""
        units = design.units if unit is None else [design.units[unit]]
        return {placed.evaporator + self.machine.shortest_lift for placed in units}


class MvrStructures(CascadeStructures):
    """One unit more or less, and other units feeding the MVR stages."""

    def rounds(self, design: Design) -> list[list[CostedDesign]]:
        return [self._other_feeds(design), self.around(design)]

    def around(self, design: Design) -> list[CostedDesign]:
        """Every machine one unit away from ``design``, costed."""
        if len(design.units) >= int(self.machine.layout.n_cond):
            return self.without_one(design)
        return [
            *self._with_unit(design),
            *self.without_one(design),
            *self._with_a_unit_split(design),
        ]

    def _other_feeds(self, design: Design) -> list[CostedDesign]:
        """The MVR stages fed by another unit, idle ones too, and with all of
        their share of the source or none of it."""
        idle = int(self.machine.layout.n_cond) - len(design.units)
        tried = [
            replace(design, idle_above=above)
            for above in range(idle + 1)
            if above != design.idle_above
        ]
        share = 0.0 if design.mvr[0] > 0.5 else 1.0
        tried.append(replace(design, mvr=(share, *design.mvr[1:])))
        return [self.costs.at(other) for other in tried]

    def _with_unit(self, design: Design) -> list[CostedDesign]:
        """A new unit on each pair of kinks, filled to its own duty kink."""
        tried = []
        for level, evaporator in product(
            self.moves.sink_levels, self.moves.source_levels
        ):
            taken = any(
                abs(level - unit.level) < APART_K
                and abs(evaporator - unit.evaporator) < APART_K
                for unit in design.units
            )
            if taken or level - evaporator < _LEAST_NEW_LIFT_K:
                continue
            for kept in KEPT_SHARES:
                others = [replace(u, heat=u.heat * kept) for u in design.units]
                heat = FIRST_SHARE * sum(unit.heat for unit in design.units)
                new = Unit(level, level, heat, evaporator)
                more = _paired(design, [*others, new])
                if any(u.level - u.evaporator < LEAST_LIFT_K for u in more.units):
                    continue
                place = sum(unit.level >= level for unit in others)
                tried.append(self.costs.fill(more, place))
                if self.costs.every_kink and kept == 1.0:
                    tried.append(self.costs.full(more))
        return tried

    def _with_a_unit_split(self, design: Design) -> list[CostedDesign]:
        """Each unit as two that share its duty, evaporator and outlet."""
        tried = []
        for i, unit in enumerate(design.units):
            for level in (
                unit.level + _SPLIT_K,
                unit.level - _SPLIT_K,
                0.5 * (unit.level + unit.outlet),
            ):
                if (
                    not self.moves.in_sink(level)
                    or level - unit.evaporator < self.machine.shortest_lift
                    or abs(level - unit.level) < _LEAST_SPLIT_K
                ):
                    continue
                half = replace(unit, heat=0.5 * unit.heat)
                new = replace(half, level=level, outlet=min(level, unit.outlet))
                units = [*design.units[:i], half, *design.units[i + 1 :], new]
                tried.append(self.costs.at(_paired(design, units)))
        return tried


class MvrStarts(CascadeStarts):
    """Starting designs of parallel units and their MVR stages."""

    def singles(self) -> list[Design]:
        """One unit on every pair of kinks. It feeds the MVR stages, an idle
        one above it does, or they take their whole share of the source."""
        most_idle = int(self.machine.layout.n_cond) - 1
        return [
            self._placed([(level, evaporator)], 0.5, idle, self._stages(share))
            for level, evaporator in product(
                self.moves.sink_levels, self.moves.source_levels
            )
            if level - evaporator >= LEAST_LIFT_K
            for share, idle in ((0.0, 0), (0.0, most_idle), (1.0, 0))
        ]

    def pairs(self, singles: list[Design]) -> list[Design]:
        """Every two units of ``singles`` that differ, side by side."""
        idle = int(self.machine.layout.n_cond) - 2
        pairs = []
        for first, second in combinations(singles, 2):
            units = [*first.units, *second.units]
            upper, lower = sorted((u.level for u in units), reverse=True)
            warm, cold = sorted((u.evaporator for u in units), reverse=True)
            lift = self.machine.shortest_lift
            if upper - lower < APART_K or upper - warm < lift or lower - cold < lift:
                continue
            pairs += [
                self._placed([(upper, warm), (lower, cold)], 0.25, above, first.mvr)
                for above in range(idle + 1)
            ]
        return pairs

    def close(self, a: Design, b: Design) -> bool:
        feeds = [(d.idle_above, d.mvr[0] > 0.5) for d in (a, b)]
        return feeds[0] == feeds[1] and super().close(a, b)

    def _stages(self, share: float) -> tuple[float, ...]:
        """The MVR stages' controls for a share of the source."""
        controls = self.machine.layout.misc_slice
        return share, *[_FIRST_MVR_CONTROL] * (controls.stop - controls.start - 1)

    def _placed(
        self,
        levels: list[tuple[float, float]],
        share: float,
        idle_above: int,
        mvr: tuple[float, ...],
    ) -> Design:
        layout = self.machine.layout
        heat = share * self.largest_duty
        return Design(
            units=tuple(Unit(level, level, heat, cold) for level, cold in levels),
            ihx=(0.0,) * int(layout.n_ihx),
            idle_above=idle_above,
            mvr=mvr,
            mvr_subcool=(0.0,) * int(layout.n_subcool - layout.n_cond),
        )


def idle_mvr_starts(starts: list[CostedDesign]) -> list[CostedDesign]:
    """Those of ``starts`` whose MVR stages stand idle."""
    return [start for start in starts if start[1].mvr[0] < _IDLE_MVR_SHARE]


def _paired(design: Design, units: list[Unit]) -> Design:
    """``design`` with ``units``, the hottest with the hottest evaporator."""
    ordered = hottest_first(units)
    evaporators = sorted((unit.evaporator for unit in units), reverse=True)
    paired = (replace(u, evaporator=t) for u, t in zip(ordered, evaporators))
    return replace(design, units=tuple(paired))
