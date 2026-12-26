"""The race of a kink search: every start descends a little, the best go on.

Which start leads to the best design shows after a cycle or two, so the rest
are dropped before they have cost much.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .costs import FAILED, CostedDesign, dearer_by
from .descent import Descent
from .moves import Reach
from .refinement import Refinement

__all__ = ["Race"]

# Runners whose costs differ by less than this share have met.
_MET = 1e-5
_TRUST_REGION_EVALUATIONS = 200
_SIMPLEX_EVALUATIONS = 150
_SIMPLEX_SIZE = 0.5
_FINISH_EVALUATIONS = 90
_FINISH_SIZE = 0.15


@dataclass
class _Runner:
    """A descent and the best design it has reached."""

    now: CostedDesign
    cycles: Iterator[CostedDesign]

    def go_on(self) -> bool:
        """Descend one cycle more; ``False`` once the descent has ended."""
        reached = next(self.cycles, None)
        if reached is None:
            return False
        self.now = reached
        return True


class Race:
    """Races the descents from a list of starts and refines the best.

    ``field`` runners go into each of the first two cycles; ``finalists``
    descend to the end and are refined by a trust region.
    """

    def __init__(
        self,
        descent: Descent,
        refinement: Refinement,
        *,
        field: tuple[int, int] = (3, 3),
        finalists: int = 3,
    ) -> None:
        self.descent = descent
        self.refinement = refinement
        self.field = field
        self.finalists = finalists

    def run(self, starts: Sequence[CostedDesign]) -> CostedDesign:
        """The best design reached from any of ``starts``."""
        runners = []
        for start in starts:
            settled = self.descent.settled(start, Reach())
            runners.append(_Runner(settled, self.descent.cycles(settled)))
        for places in self.field:
            runners = _leaders(runners, places)
            for runner in runners:
                runner.go_on()
        runners = _leaders(runners, self.finalists)
        for runner in runners:
            while runner.go_on():
                pass
        runners = _leaders(runners, self.finalists)
        for runner in runners:
            runner.now = self.refinement.trust_region(
                runner.now, _TRUST_REGION_EVALUATIONS
            )
        return self._finished(_leaders(runners, 1)[0].now)

    def _finished(self, now: CostedDesign) -> CostedDesign:
        now = self.refinement.simplex(now, _SIMPLEX_EVALUATIONS, _SIMPLEX_SIZE)
        now = self._at_every_kink(now)
        now = self.refinement.simplex(now, _FINISH_EVALUATIONS, _FINISH_SIZE)
        return self._at_every_kink(now)

    def _at_every_kink(self, now: CostedDesign) -> CostedDesign:
        """``now`` at the cheapest of its duty kinks, not only the first."""
        other = self.descent.costs.at(now[1], every_kink=True)
        return min(now, other, key=lambda costed: costed[0])


def _leaders(runners: list[_Runner], places: int) -> list[_Runner]:
    """The ``places`` cheapest runners that have not met each other."""
    ordered = sorted(runners, key=lambda runner: runner.now[0])
    leaders: list[_Runner] = []
    for runner in ordered:
        cost = runner.now[0]
        if len(leaders) >= places or cost >= FAILED:
            break
        if all(abs(dearer_by(cost, other.now[0])) >= _MET for other in leaders):
            leaders.append(runner)
    return leaders or ordered[:1]
