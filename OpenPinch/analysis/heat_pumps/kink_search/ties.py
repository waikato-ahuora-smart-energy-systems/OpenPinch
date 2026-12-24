"""Evaporators tied to the source: a level that just suffices for its duty.

Above that level the source runs short and the next evaporator, or a smaller
duty, takes over, so the cheapest level often sits on it. The level moves
with every other change to the design; a tied evaporator moves along with it.
"""

from __future__ import annotations

import numpy as np

from .designs import Design, Machine
from .duty import DutyLimits

__all__ = ["EvaporatorTies"]

# An evaporator this close to the level that just suffices is tied to it (K).
_TIED_K = 0.05
# A tied evaporator is set this far below that level (K).
_BELOW_SUFFICIENT_K = 2e-5
_TIE_ROUNDS = 2


class EvaporatorTies:
    """Finds the evaporators tied to a site's source, and keeps them there."""

    def __init__(self, machine: Machine, limits: DutyLimits) -> None:
        self.machine = machine
        self.limits = limits

    def stages(self, design: Design) -> range:
        """The evaporators that can be tied. A refrigerator's cannot: each
        takes a share of the source above it, not a duty."""
        serves_heat = self.machine.serves_heat
        return range(len(self.machine.evaporators(design)) if serves_heat else 0)

    def held(self, design: Design) -> frozenset[int]:
        """The evaporators of ``design`` that just suffice for their duty."""
        if not self.stages(design):
            return frozenset()
        levels = self.machine.evaporators(design)
        return frozenset(
            stage
            for stage, (enough, level) in enumerate(
                zip(self._sufficient_levels(design), levels)
            )
            if abs(enough - level) < _TIED_K
        )

    def tied(self, design: Design, stages: frozenset[int]) -> Design:
        """``design`` with the evaporators ``stages`` at the level that just
        suffices, and every level the shortest lift apart."""
        if not stages:
            return design
        for _ in range(_TIE_ROUNDS):
            enough = self._sufficient_levels(design)
            before = self.machine.evaporators(design)
            wanted = [
                float(enough[stage])
                if stage in stages and np.isfinite(enough[stage])
                else level
                for stage, level in enumerate(before)
            ]
            design = self.machine.with_evaporators(
                design, self.machine.spaced(design, wanted)
            )
            after = self.machine.evaporators(design)
            if max(abs(a - b) for a, b in zip(after, before)) < 1e-5:
                break
        return design

    def _sufficient_levels(self, design: Design) -> np.ndarray:
        """The hottest level with enough source above it for the duty each
        evaporator carries; not a number where there is none."""
        levels = self.machine.evaporators(design)
        found = np.full(len(levels), np.nan)
        try:
            flows = self.limits.heat_flows(self.machine.vector(design))
        except ValueError:
            return found
        if flows is None:
            return found
        T, heat = self.limits.source_T, self.limits.source_heat
        for stage, duty in enumerate(self.machine.duty_above(levels, flows[0])):
            if duty <= 1e-6 or duty >= heat.max():
                continue
            level = T[heat >= duty].max()
            at = int(np.searchsorted(T, level))
            if at + 1 < len(T) and heat[at] > heat[at + 1]:
                step = heat[at] - heat[at + 1]
                level += (T[at + 1] - level) * (heat[at] - duty) / step
            if level > self.limits.air_level + 0.02:
                found[stage] = level - _BELOW_SUFFICIENT_K
        return found
