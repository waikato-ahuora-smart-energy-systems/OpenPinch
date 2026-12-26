"""The descent from kink to kink of a kink search.

Each cycle moves the outlets, the levels, tied levels together, the units
there are and their shares of the duty, one after the other, and keeps every
design that is cheaper. It starts on the kinks and ends with ever smaller
steps around the design it has.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace

from .costs import FAILED, CostedDesign, KinkCosts, dearer_by
from .designs import Design
from .moves import CascadeMoves, Reach
from .structures import CascadeStructures
from .ties import EvaporatorTies

__all__ = ["Descent"]

_CYCLES = 6
# A design has to be cheaper by this share to replace the present one.
_CHEAPER = 1e-8
# A cycle that gains less than this share takes smaller steps from there on,
# and one that gains more goes back to the kinks.
_SMALL_GAIN = 1e-3
_LARGE_GAIN = 5e-3
# The descent ends when a cycle of small steps gains less than this share.
_NO_GAIN = 2e-5
_SMALL_STEP = 0.3
# New structures are followed up while no dearer than this share.
_PROMISING = 0.06
# The least number followed up where every kink of the duty is tried.
_LEAST_FOLLOWED = 3
# A unit with a smaller share of the duty than this is dropped if that costs
# no more than a share of the present cost.
_IDLE_SHARE = 3e-3
_DROP_LOSS = 2e-5
# Settings no kink is known for are worth another pass past this gain.
_CONTROL_GAIN = 1e-4


class Descent:
    """Descends from one design at a time; ``width`` new structures at most
    are followed up in each cycle."""

    def __init__(
        self,
        costs: KinkCosts,
        ties: EvaporatorTies,
        moves: CascadeMoves,
        structures: CascadeStructures,
        *,
        width: int = 4,
    ) -> None:
        self.costs = costs
        self.ties = ties
        self.moves = moves
        self.structures = structures
        self.width = width
        self.machine = costs.machine

    def cycles(self, start: CostedDesign) -> Iterator[CostedDesign]:
        """The design after every cycle, so that descents can be raced."""
        now = start
        step, on_kinks, restructure = 1.0, True, True
        for _ in range(_CYCLES):
            reach = Reach(step, on_kinks)
            before = now[0]
            now = self._without_idle_units(now)
            units = len(now[1].units)
            now = self.settled(now, reach)
            if restructure:
                for tried in self.structures.rounds(now[1]):
                    now = self._followed_up(now, tried)
            now = self._duties(now, reach)
            gain = dearer_by(before, now[0])
            restructure = len(now[1].units) != units
            on_kinks = gain > _LARGE_GAIN or restructure
            if gain < _SMALL_GAIN:
                step /= 3.0
            if gain < _NO_GAIN and step < _SMALL_STEP:
                break
            yield now
        before = now[0]
        now = self._controls(now)
        if dearer_by(now[0], before) < -_CONTROL_GAIN:
            reach = Reach(step, on_kinks)
            now = self._levels(self._outlets(now, reach), reach)
        yield now

    def settled(self, now: CostedDesign, reach: Reach) -> CostedDesign:
        """``now`` with its outlets, its levels and its tied levels moved."""
        now = self._levels(self._outlets(now, reach), reach)
        return self._cheapest(now, self.moves.together(now[1], reach))

    def _cheapest(
        self, now: CostedDesign, candidates: Iterable[Design]
    ) -> CostedDesign:
        """The cheapest of ``now`` and the candidates. A tied evaporator
        follows any change that leaves the evaporators where they are."""
        start = now[1]
        levels = self.machine.evaporators(start)
        held = self.ties.held(start)
        for design in candidates:
            if (
                held
                and len(design.units) == len(start.units)
                and self.machine.evaporators(design) == levels
            ):
                design = self.ties.tied(design, held)
            now = _cheaper(now, self.costs.at(design))
        return now

    def _outlets(self, now: CostedDesign, reach: Reach) -> CostedDesign:
        for unit in range(len(now[1].units)):
            now = self._cheapest(now, self.moves.outlets(now[1], unit, reach))
        return now

    def _levels(self, now: CostedDesign, reach: Reach) -> CostedDesign:
        for move, moved in self.moves.level_moves(now[1]):
            now = self._cheapest(now, move(now[1], moved, reach))
        return now

    def _duties(self, now: CostedDesign, reach: Reach) -> CostedDesign:
        moves = self.moves.duty_moves(now[1])
        for move, moved in moves:
            now = self._cheapest(now, move(now[1], moved, reach))
        return self._refilled(now) if moves else now

    def _refilled(self, now: CostedDesign) -> CostedDesign:
        """``now`` with each unit in turn taken to its own duty kink. The
        units of a refrigerator share one duty."""
        if not self.machine.serves_heat:
            return now
        for unit in range(len(now[1].units)):
            filled = self.costs.fill(now[1], unit)
            if filled[0] < now[0]:
                now = filled
        if self.costs.fills_every_unit(now[1]):
            full = self.costs.full(now[1])
            if full[0] < now[0]:
                now = full
        return now

    def _controls(self, now: CostedDesign) -> CostedDesign:
        for control in self.moves.control_names(now[1]):
            now = self._cheapest(now, self.moves.controls(now[1], control))
        return now

    def _without_idle_units(self, now: CostedDesign) -> CostedDesign:
        """``now`` less the units that carry next to nothing: each holds a
        place that a useful one could take. A refrigerator needs them all."""
        while self.machine.serves_heat and len(now[1].units) > 1:
            units = now[1].units
            heats = [unit.heat for unit in units]
            least = heats.index(min(heats))
            if heats[least] > _IDLE_SHARE * sum(heats):
                break
            fewer = self.costs.at(
                replace(now[1], units=units[:least] + units[least + 1 :])
            )
            if dearer_by(fewer[0], now[0]) > _DROP_LOSS:
                break
            now = fewer
        return now

    def _followed_up(
        self, now: CostedDesign, tried: list[CostedDesign]
    ) -> CostedDesign:
        """The best of ``now`` and the cheapest new structures, each given a
        pass over its outlets, levels and duties before it is compared."""
        reach = Reach(1.0, on_kinks=False)
        followed: list[float] = []
        for new in sorted(tried, key=lambda costed: costed[0]):
            cost = new[0]
            if cost >= FAILED or len(followed) >= self.width:
                break
            if any(abs(dearer_by(cost, other)) < 1e-6 for other in followed):
                continue
            least = self.costs.every_kink and len(followed) < _LEAST_FOLLOWED
            if dearer_by(cost, now[0]) > _PROMISING and not least:
                break
            followed.append(cost)
            new = self._levels(self._outlets(new, reach), reach)
            new = self._refilled(self._duties(new, reach))
            if dearer_by(new[0], now[0]) < -1e-6:
                now = new
        return now


def _cheaper(now: CostedDesign, other: CostedDesign) -> CostedDesign:
    return other if dearer_by(other[0], now[0]) < -_CHEAPER else now
