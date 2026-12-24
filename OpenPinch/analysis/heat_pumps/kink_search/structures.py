"""Machines with one unit more, or one less, than a design has.

A step along one level cannot start a unit or stop one, so a kink search tries
these whole: the new unit on a kink, filled to its own duty kink.
"""

from __future__ import annotations

from dataclasses import replace

from .costs import CostedDesign, KinkCosts
from .designs import Design, Unit
from .moves import CascadeMoves

__all__ = [
    "APART_K",
    "FIRST_SHARE",
    "KEPT_SHARES",
    "CascadeStructures",
    "hottest_first",
]

# A new unit stands this far from every other one, and this far over the
# hottest evaporator (K).
APART_K = 1.0
_OVER_EVAPORATOR_K = 5.0
# What the units there already keep of their duty when one is added.
KEPT_SHARES = (1.0, 0.6)
# The share of the units' duty a new one is first given.
FIRST_SHARE = 0.2
_SHARE_OVER_LOWERED = 0.3
# A level this little short of the shortest lift still has it (K).
_LIFT_MARGIN_K = 0.01
# Evaporators that make room for a condenser go this far past its lift (K).
_BELOW_LIFT_K = 1e-3
# How far the lower ones are dropped further (K).
_DROPS_K = (0.0, 0.5)
# Units that cover the sink's steps: how far each stays over the next one's
# level, and how far they are raised together (K).
_OVER_NEXT_K = 0.5
_RAISES_K = (0.0, 5.0)


class CascadeStructures:
    """One condenser more or less in a vapour compression cascade."""

    def __init__(self, moves: CascadeMoves, costs: KinkCosts) -> None:
        self.moves = moves
        self.costs = costs
        self.machine = moves.machine

    def rounds(self, design: Design) -> list[list[CostedDesign]]:
        """The machines to try from ``design``, costed: the best of each round
        are followed up before the next one."""
        return [self.around(design)]

    def around(self, design: Design) -> list[CostedDesign]:
        """Every machine one unit away from ``design``, costed."""
        tried = []
        if len(design.units) < int(self.machine.layout.n_cond):
            for level in self._free_levels(design):
                tried += self._with_condenser(design, level)
        return tried + self.without_one(design)

    def without_one(self, design: Design) -> list[CostedDesign]:
        """``design`` less each of its units in turn."""
        if len(design.units) < 2:
            return []
        return [
            self.costs.at(
                replace(design, units=design.units[:gone] + design.units[gone + 1 :])
            )
            for gone in range(len(design.units))
        ]

    def _free_levels(self, design: Design) -> list[float]:
        halfway = {0.5 * (unit.level + unit.outlet) for unit in design.units}
        machine = {
            level
            for level in self.moves.condenser_kinks(design) | halfway
            if self.moves.in_sink(level)
        }
        lowest = self.machine.evaporators(design)[0] + _OVER_EVAPORATOR_K
        return [
            level
            for level in sorted({*self.moves.sink_levels, *machine})
            if min(abs(level - unit.level) for unit in design.units) >= APART_K
            and level >= lowest
        ]

    def _with_condenser(self, design: Design, level: float) -> list[CostedDesign]:
        tried = []
        for kept in KEPT_SHARES:
            others = [replace(unit, heat=unit.heat * kept) for unit in design.units]
            tried.append(self._filled(design, level, others, share=FIRST_SHARE))
        tried += self._with_lower_evaporator(design, level)
        if self.costs.every_kink:
            tried += self._with_room_below(design, level)
            tried += self._covering_the_sink(design, level)
        return tried

    def _with_room_below(self, design: Design, level: float) -> list[CostedDesign]:
        """The evaporators lowered until a condenser at ``level`` has its
        lift, each unit filled or taking all it can reach."""
        machine = self.machine
        if (
            level >= self._lifted(design) - _LIFT_MARGIN_K
            or level - machine.shortest_lift <= machine.coldest_evaporator
        ):
            return []
        highest = level - machine.shortest_lift - _BELOW_LIFT_K
        lowered = replace(
            design, evaporators=tuple(min(t, highest) for t in design.evaporators)
        )
        filled = self._filled(lowered, level, list(design.units), share=FIRST_SHARE)
        tried = [filled]
        placed = self._placed(lowered, level, list(design.units), share=FIRST_SHARE)[0]
        # The lower evaporators may sit just above a step of the source.
        for drop in _DROPS_K:
            first, *lower = placed.evaporators
            dropped = (max(t - drop, machine.coldest_evaporator) for t in lower)
            stepped = replace(placed, evaporators=(first, *dropped))
            uncooled = tuple(replace(u, outlet=u.level) for u in stepped.units)
            tried.append(self.costs.full(stepped))
            tried.append(self.costs.full(replace(stepped, units=uncooled)))
        return tried

    def _covering_the_sink(self, design: Design, level: float) -> list[CostedDesign]:
        """Every unit covering its own step of the sink, down to the level of
        the one below it."""
        outlets = [unit.outlet for unit in design.units if unit.level > level]
        heat = FIRST_SHARE * sum(u.heat for u in design.units)
        tried = []
        for raised in _RAISES_K:
            for outlet in (level, min([level, *outlets])):
                units = hottest_first([*design.units, Unit(level, outlet, heat)])
                covering = [
                    replace(
                        unit,
                        outlet=min(
                            unit.level, max(unit.outlet, below.level + _OVER_NEXT_K)
                        ),
                    )
                    for unit, below in zip(units[:-1], units[1:])
                ]
                placed = tuple(
                    replace(
                        unit,
                        level=min(unit.level + raised, self.machine.hottest_condenser),
                    )
                    for unit in (*covering, units[-1])
                )
                tried.append(self.costs.full(replace(design, units=placed)))
        return tried

    def _with_lower_evaporator(
        self, design: Design, level: float
    ) -> list[CostedDesign]:
        """The last evaporator on the source's next kink below it, for the
        duty of a condenser with lift enough over the first."""
        coldest = design.evaporators[-1] - APART_K
        below = [t for t in self.moves.source_levels if t < coldest]
        if not below or level < self._lifted(design) - _LIFT_MARGIN_K:
            return []
        lowered = replace(design, evaporators=(*design.evaporators[:-1], max(below)))
        return [
            self._filled(lowered, level, list(design.units), share=_SHARE_OVER_LOWERED)
        ]

    def _lifted(self, design: Design) -> float:
        """The coldest level a condenser reaches from the first evaporator."""
        return design.evaporators[0] + self.machine.shortest_lift

    def _filled(
        self, design: Design, level: float, others: list[Unit], *, share: float
    ) -> CostedDesign:
        """``design`` with a new condenser at ``level``, filled to its kink."""
        return self.costs.fill(*self._placed(design, level, others, share=share))

    def _placed(
        self, design: Design, level: float, others: list[Unit], *, share: float
    ) -> tuple[Design, int]:
        """``design`` with a new condenser at ``level``, and that unit.

        A unit whose range spans the level hands its colder part to the new
        one, which is subcooled as far as the units above it were."""
        outlets = [unit.outlet for unit in design.units if unit.level > level]
        new = Unit(
            level=level,
            outlet=min([level, *outlets]),
            heat=share * sum(unit.heat for unit in design.units),
        )
        above = [
            replace(unit, outlet=level) if unit.outlet < level < unit.level else unit
            for unit in others
        ]
        units = hottest_first([*above, new])
        return replace(design, units=tuple(units)), units.index(new)


def hottest_first(units: list[Unit]) -> list[Unit]:
    """``units`` in the order a design holds them."""
    return sorted(units, key=lambda unit: -unit.level)
