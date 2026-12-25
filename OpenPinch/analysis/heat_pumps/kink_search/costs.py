"""The cost of a design at its own duty kink.

A kink search moves a machine's levels and outlets. Each design it tries is
costed at the duty where its source runs out or its sink is full, so the duty
is never searched for.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .designs import Design, Machine
from .duty import DutyLimits

__all__ = ["FAILED", "CostedDesign", "KinkCosts", "dearer_by"]

# The cost of a design that cannot run.
FAILED = 1e30
# A duty is set this share short of its kink, on its cheap side.
_SHORT_OF_KINK = 1e-6
# No duty is taken this small a share of the design's own.
_SMALLEST_FACTOR = 1e-4
# Duties whose shares differ by less than this differ by rounding alone.
_SAME_SHARE = 1e-9
# The share of its reach an idle unit's duty kink is probed at.
_IDLE_UNIT_PROBE = 0.1
_ALL_IT_CAN_REACH = 1.0 - 1e-9

# Costs below this are none, so that a share of them can be taken ($/y).
_NO_COST = 1e-9

type CostedDesign = tuple[float, Design]


def dearer_by(cost: float, other: float) -> float:
    """How much dearer ``cost`` is than ``other``, as a share of ``other``:
    negative where it is cheaper. Costs may be zero or negative."""
    return (cost - other) / max(abs(other), _NO_COST)


class KinkCosts:
    """Costs designs at their duty kinks, each design once.

    ``cost(x)`` is the cost of a design vector, ``FAILED`` or more where the
    machine cannot run. ``every_kink`` tries more than the first kink of every
    design, for a fixed load or a refrigerator: the cheapest duty may then lie
    past it. ``load`` is the cooling a refrigerator must serve (kW); the duty
    that just serves it is a kink too. ``suction(x)`` sets the internal heat
    exchange a design vector is costed with (``DrySuction``).
    """

    def __init__(
        self,
        machine: Machine,
        limits: DutyLimits,
        cost: Callable[[np.ndarray], float],
        *,
        every_kink: bool = False,
        load: float | None = None,
        suction: Callable[[np.ndarray], np.ndarray] = lambda x: x,
    ) -> None:
        self.machine = machine
        self.limits = limits
        self.every_kink = every_kink
        self.load = load
        # The cheapest design vector costed so far, after its cost.
        self.cheapest: tuple[float, np.ndarray] | None = None
        self._cost_of = cost
        self._suction = suction
        self._costs: dict[bytes, float] = {}
        self._known: dict[tuple, CostedDesign] = {}

    @property
    def evaluations(self) -> int:
        """How many design vectors have been costed."""
        return len(self._costs)

    def at(self, design: Design, *, every_kink: bool = False) -> CostedDesign:
        """The cost of ``design`` and the design, its duty set at its kink:
        the first one, or with ``every_kink`` the cheapest of its kinks, the
        most it can carry and its own duty. The units come back in order."""
        design = self.machine.in_order(design)
        every_kink = every_kink or self.every_kink
        key = design, every_kink
        known = self._known.get(key)
        if known is None:
            known = self._at_kink(design, every_kink)
            if self.fills_every_unit(design):
                known = min(known, self.full(design), key=lambda costed: costed[0])
            self._known[key] = known
        return known

    def fills_every_unit(self, design: Design) -> bool:
        """Every unit taking all it can reach is one more duty to try."""
        return self.every_kink and self.machine.serves_heat and len(design.units) > 1

    def _at_kink(self, design: Design, every_kink: bool) -> CostedDesign:
        x = self._vector(design)
        splits = self.machine.duty_splits
        if x is None or x[splits].max() <= 0.0:
            return FAILED, design
        found = self.limits.factors(x, splits, proportional=self.machine.proportional)
        if found is None:
            return self._cost(x), design
        source, sink = found
        if source <= _SMALLEST_FACTOR:
            # Nothing to draw on: it can only pay on bought heat, so its duty
            # ends where the sink is full.
            source = np.inf
        kinks = [f for f in (source, sink) if np.isfinite(f)]
        most = 1.0 / x[splits].max()
        kinks.append(most)
        factors = {min(kinks) * (1.0 - _SHORT_OF_KINK)}
        if every_kink:
            factors |= {f * (1.0 - _SHORT_OF_KINK) for f in kinks} | {1.0}
        if self.every_kink and self.machine.serves_heat and len(design.units) == 1:
            # Heating left unserved is refused, so the unit takes all it can
            # reach, not a little less. Several units do so in ``full``.
            factors.add(most)
        if self.load is not None:
            # Cooling left unserved is refused, so this kink is just passed.
            serving = self.limits.serving(x, splits, self.load)
            serving *= 1.0 + _SHORT_OF_KINK
            if serving <= most:
                factors.add(serving)
        if self.machine.evaporators_start_in_turn:
            factors.update(
                self.limits.evaporator_starts(
                    x, splits, design.evaporators, below=min(factors)
                )
            )
        best = FAILED, design
        last = None
        for factor in sorted(factors):
            if factor <= _SMALLEST_FACTOR:
                continue
            y = x.copy()
            y[splits] = np.clip(x[splits] * factor, 0.0, 1.0)
            if last is not None and np.abs(y - last).max() < _SAME_SHARE:
                continue
            last = y
            cost = self._cost(y)
            if cost < best[0]:
                best = cost, self.machine.scaled(design, x, factor)
        return best

    def fill(self, design: Design, unit: int) -> CostedDesign:
        """The cost and the design with one unit's duty alone at its kink."""
        key = design, unit, "fill"
        known = self._known.get(key)
        if known is None:
            known = self._known[key] = self._filled(design, unit)
        return known

    def full(self, design: Design) -> CostedDesign:
        """The cost and the design with every unit taking all the heat it can
        reach."""
        key = design, "full"
        known = self._known.get(key)
        if known is None:
            known = self._known[key] = self._at_full_reach(design)
        return known

    def _at_full_reach(self, design: Design) -> CostedDesign:
        x = self._vector(design)
        if x is None:
            return FAILED, design
        reach = self.machine.reach(x)
        units = []
        for unit, placed in enumerate(design.units):
            stage = self.machine.stage_of(design, unit)
            x[self.machine.duty_splits.start + stage] = _ALL_IT_CAN_REACH
            units.append(replace(placed, heat=float(reach[stage])))
        return self._cost(x), replace(design, units=tuple(units))

    def _filled(self, design: Design, unit: int) -> CostedDesign:
        x = self._vector(design)
        if x is None:
            return FAILED, design
        number = self.machine.stage_of(design, unit)
        stage = self.machine.duty_splits.start + number
        if x[stage] <= 0.0:
            x[stage] = _IDLE_UNIT_PROBE
        share = x[stage]
        found = self.limits.factors(x, slice(stage, stage + 1), proportional=False)
        if found is None:
            return FAILED, design
        kinks = [f for f in found if np.isfinite(f)] + [1.0 / share]
        factor = min(kinks) * (1.0 - _SHORT_OF_KINK)
        if factor <= _SMALLEST_FACTOR:
            return FAILED, design
        x[stage] = min(share * factor, 1.0)
        units = list(design.units)
        heat = float(x[stage] * self.machine.reach(x)[number])
        units[unit] = replace(units[unit], heat=heat)
        return self._cost(x), replace(design, units=tuple(units))

    def _cost(self, x: np.ndarray) -> float:
        key = x.tobytes()
        cost = self._costs.get(key)
        if cost is None:
            cost = self._costs[key] = self._cost_of(x)
            if self.cheapest is None or cost < self.cheapest[0]:
                self.cheapest = cost, x.copy()
        return cost

    def _vector(self, design: Design) -> np.ndarray | None:
        try:
            return self._suction(self.machine.vector(design))
        except ValueError:
            return None
