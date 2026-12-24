"""A design as the few numbers that shape its cost, all of one size.

Levels and outlets are in degC, evaporators are lifts below the level above
them, and the units' shares of the duty are ten times their logarithm, so a
step of one means about as much along each of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .designs import Design, Machine

__all__ = ["HeatingCoordinates"]

_PER_LOG_HEAT = 10.0


class HeatingCoordinates:
    """The coordinates of a machine that serves a heat load."""

    def __init__(self, machine: Machine, sink_levels: Sequence[float]) -> None:
        self.machine = machine
        self._sink_levels = tuple(sink_levels)

    def of(self, design: Design) -> np.ndarray:
        """The coordinates of ``design``."""
        shared = len(design.units) > 1
        z = []
        for unit in design.units:
            z += [unit.level, unit.outlet]
            if shared:
                z.append(np.log(unit.heat) * _PER_LOG_HEAT)
        return np.array([*z, *self.machine.lifts(design)])

    def design(self, z: np.ndarray, like: Design) -> Design:
        """The design at ``z``, with the units and the settings of ``like``."""
        per_unit = self._per_unit(like)
        units = []
        for number, unit in enumerate(like.units):
            at = number * per_unit
            level = min(
                max(z[at], self.machine.coldest_condenser),
                self.machine.hottest_condenser,
            )
            heat = np.exp(z[at + 2] / _PER_LOG_HEAT) if per_unit > 2 else unit.heat
            units.append(
                replace(
                    unit,
                    level=float(level),
                    outlet=float(min(z[at + 1], level)),
                    heat=float(heat),
                )
            )
        lifts = np.maximum(z[len(units) * per_unit :], self.machine.shortest_lift)
        return self.machine.at_lifts(replace(like, units=tuple(units)), lifts)

    def kinks(self, design: Design) -> list[Sequence[float]]:
        """The kinks along each coordinate."""
        unit = [self._sink_levels, self._sink_levels, ()][: self._per_unit(design)]
        lift = [(self.machine.shortest_lift,)]
        return unit * len(design.units) + lift * len(self.machine.evaporators(design))

    def evaporator(self, design: Design, stage: int) -> int:
        """The coordinate of an evaporator."""
        return len(design.units) * self._per_unit(design) + stage

    def _per_unit(self, design: Design) -> int:
        return 3 if len(design.units) > 1 else 2
