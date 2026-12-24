"""The designs a kink search tries next, from the one it has.

Each move changes one or two levels, outlets or duties, to a kink of the
site's profiles or of the machine, or by a step to each side.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

from .coordinates import Coordinates, HeatingCoordinates
from .designs import Design, Machine

__all__ = [
    "SAME_K",
    "STEPS_K",
    "SUBCOOLED_K",
    "CascadeMoves",
    "LevelMove",
    "Reach",
    "levels_around",
    "with_unit",
]

# A level or outlet moves to a kink no further away than this (K).
_FURTHEST_KINK_K = 60.0
# Levels moved together go less than this far to a kink (K).
_FURTHEST_JOINT_K = 40.0
# The steps to each side of a level or outlet, before scaling (K).
STEPS_K = (-6.0, -2.0, 2.0, 6.0)
# How far below its condenser an outlet is tried (K).
_OUTLET_DEPTHS_K = (0.0, 10.0, 20.0, 30.0, 45.0)
# How far below the coldest condensing level an outlet may go (K).
_OUTLET_BELOW_K = 20.0
# A condenser with less subcooling than this has none to move along (K).
SUBCOOLED_K = 0.5
# Levels no further apart than this are the same (K).
SAME_K = 1e-3


@dataclass(frozen=True)
class Reach:
    """How far a pass moves: its step's scale, and whether kinks are tried."""

    step: float = 1.0
    on_kinks: bool = True


type LevelMove = tuple[Callable[[Design, int, Reach], list[Design]], int]


class CascadeMoves:
    """The moves of a vapour compression cascade."""

    # The values tried for each fraction no kink is known for.
    _control_values = {"cool_splits": (0.0, 0.5, 1.0), "ihx": (0.0, 0.3, 1.0)}

    def __init__(
        self,
        machine: Machine,
        sink_levels: Sequence[float],
        source_levels: Sequence[float],
    ) -> None:
        self.machine = machine
        self.sink_levels = tuple(sink_levels)
        self.source_levels = tuple(source_levels)

    def coordinates(self) -> Coordinates:
        """The machine's levels and duties as a refinement moves them."""
        return HeatingCoordinates(self.machine, self.sink_levels)

    def outlets(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One condenser's outlet moved."""
        placed = design.units[unit]
        lowest = self.machine.coldest_condenser - _OUTLET_BELOW_K
        tried = {
            *levels_around(
                self.sink_levels, placed.outlet, reach, low=lowest, high=placed.level
            ),
            *(placed.level - depth for depth in _OUTLET_DEPTHS_K),
        }
        return [
            with_unit(design, unit, outlet=outlet)
            for outlet in sorted(tried)
            if abs(outlet - placed.outlet) > SAME_K
        ]

    def condensers(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One condenser's level moved, with its outlet kept, as far as the
        level allows, and moved along."""
        placed = design.units[unit]
        kinks = {*self.sink_levels, *self.condenser_kinks(design, unit)}
        subcooling = placed.level - placed.outlet
        tried = []
        for level in levels_around(
            kinks,
            placed.level,
            reach,
            low=self.machine.coldest_condenser,
            high=self.machine.hottest_condenser,
        ):
            tried.append(
                with_unit(design, unit, level=level, outlet=min(placed.outlet, level))
            )
            if subcooling > SUBCOOLED_K:
                tried.append(
                    with_unit(design, unit, level=level, outlet=level - subcooling)
                )
        return tried

    def evaporators(self, design: Design, stage: int, reach: Reach) -> list[Design]:
        """One evaporator's level moved."""
        levels = self.machine.evaporators(design)
        others = [t for i, t in enumerate(levels) if i != stage]
        lifts = self._lifts_from([*(u.level for u in design.units), *others])
        return [
            replace(design, evaporators=tuple(sorted([*others, level], reverse=True)))
            for level in levels_around(
                {*self.source_levels, *lifts},
                levels[stage],
                reach,
                low=self.machine.coldest_evaporator,
                high=self.machine.hottest_evaporator,
            )
        ]

    def level_moves(self, design: Design) -> list[LevelMove]:
        """The moves of a pass over the levels, in order: each with the unit
        or the evaporator it moves."""
        units = [(self.condensers, i) for i in range(len(design.units))]
        stages = range(len(self.machine.evaporators(design)))
        return units + [(self.evaporators, i) for i in stages]

    def together(self, design: Design, reach: Reach) -> list[Design]:
        """Levels tied by the shortest lift, moved by the same step."""
        tried = []
        for step in self.joint_steps(design, reach):
            coldest = len(design.units) - 1
            if self.in_sink(design.units[coldest].level + step):
                tried.append(self._condenser_with_evaporator(design, coldest, step))
            if len(design.evaporators) > 1:
                moved = [self.machine.in_source(t + step) for t in design.evaporators]
                apart = moved[0] - moved[1] >= 0.5 * self.machine.shortest_lift
                if apart or moved[1] == self.machine.coldest_evaporator:
                    tried.append(replace(design, evaporators=tuple(moved)))
        return tried

    def duty_moves(self, design: Design) -> list[LevelMove]:
        """The moves of a pass over the duties. A lone unit has its duty set
        by the search's kinks."""
        units = len(design.units)
        return [(self.duties, i) for i in range(units)] if units > 1 else []

    def duties(self, design: Design, unit: int, reach: Reach) -> list[Design]:
        """One unit's share of the duty made smaller and larger."""
        ratio = 1.0 + 0.5 * reach.step
        heat = design.units[unit].heat
        return [
            with_unit(design, unit, heat=heat * factor)
            for factor in (1.0 / ratio**3, 1.0 / ratio, ratio, ratio**3)
        ]

    def control_names(self, design: Design) -> list[tuple[str, int]]:
        """The fractions no kink is known for: each field and its index."""
        return [
            (name, i)
            for name in self._control_values
            for i in range(len(getattr(design, name)))
        ]

    def controls(self, design: Design, control: tuple[str, int]) -> list[Design]:
        """One such fraction set to each of a few values."""
        name, at = control
        now = getattr(design, name)
        return [
            replace(design, **{name: (*now[:at], value, *now[at + 1 :])})
            for value in self._control_values[name]
            if abs(value - now[at]) > 1e-6
        ]

    def _condenser_with_evaporator(
        self, design: Design, unit: int, step: float
    ) -> Design:
        levels = list(design.evaporators)
        levels[0] = self.machine.in_source(levels[0] + step)
        highest = levels[0] - self.machine.shortest_lift
        if len(levels) > 1 and levels[1] > highest:
            levels[1] = max(highest, self.machine.coldest_evaporator)
        return replace(
            _stepped(design, unit, step),
            evaporators=tuple(levels),
        )

    def joint_steps(self, design: Design, reach: Reach) -> list[float]:
        """The steps tried for levels that move together."""
        steps = [step * reach.step for step in STEPS_K]
        if reach.on_kinks:
            to_kinks = [kink - design.units[-1].level for kink in self.sink_levels]
            steps += [s for s in to_kinks if SAME_K < abs(s) < _FURTHEST_JOINT_K]
        return steps

    def in_sink(self, level: float) -> bool:
        """A condenser may run at ``level``."""
        machine = self.machine
        return machine.coldest_condenser <= level <= machine.hottest_condenser

    def condenser_kinks(self, design: Design, unit: int | None = None) -> set[float]:
        """The levels the shortest lift from the machine's other levels."""
        others = [u.level for i, u in enumerate(design.units) if i != unit]
        return self._lifts_from([*self.machine.evaporators(design), *others])

    def _lifts_from(self, levels: Iterable[float]) -> set[float]:
        lift = self.machine.shortest_lift
        return {t + s for t in levels for s in (lift, -lift)}


def levels_around(
    kinks: Iterable[float], level: float, reach: Reach, *, low: float, high: float
) -> list[float]:
    """The kinks near ``level`` and a step to each side of it, in range."""
    tried = {round(level + step * reach.step, 3) for step in STEPS_K}
    if reach.on_kinks:
        tried |= {
            round(kink, 3) for kink in kinks if abs(kink - level) <= _FURTHEST_KINK_K
        }
    return sorted(t for t in tried if low <= t <= high and abs(t - level) > SAME_K)


def _stepped(design: Design, unit: int, step: float) -> Design:
    """``design`` with one condenser moved, its outlet kept below it."""
    level = design.units[unit].level + step
    return with_unit(
        design, unit, level=level, outlet=min(design.units[unit].outlet, level)
    )


def with_unit(design: Design, unit: int, **changes: float) -> Design:
    """``design`` with one of its units changed."""
    units = list(design.units)
    units[unit] = replace(units[unit], **changes)
    return replace(design, units=tuple(units))
