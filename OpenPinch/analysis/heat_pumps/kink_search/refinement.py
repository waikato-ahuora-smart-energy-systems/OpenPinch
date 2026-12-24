"""The last part of a kink search: all levels and duties moved at once.

A trust region models the cost along each coordinate from a step to each side,
and also tries the kinks inside it. A tied evaporator stays tied, and a tie is
taken up or let go where that is cheaper.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .coordinates import HeatingCoordinates
from .costs import FAILED, CostedDesign, KinkCosts
from .designs import Design
from .moves import CascadeMoves
from .ties import EvaporatorTies

__all__ = ["Refinement"]

_FIRST_RADIUS = 2.0
_LARGEST_RADIUS = 8.0
_SMALLEST_RADIUS = 4e-3
# The radius grows after a move that uses most of it and shrinks after none.
_MOST_OF_IT = 0.7
_GROWTH = 1.5
_SHRINKAGE = 0.4
_CHEAPER = 1e-9
# A simplex ends once it is this small and its costs differ by this share.
_SIMPLEX_SIZE = 1e-3
_SIMPLEX_COST = 1e-7


class Refinement:
    """Refines one design at a time, within a number of evaluations."""

    def __init__(
        self, costs: KinkCosts, ties: EvaporatorTies, moves: CascadeMoves
    ) -> None:
        self.costs = costs
        self.ties = ties
        self.coordinates = HeatingCoordinates(costs.machine, moves.sink_levels)

    def trust_region(self, now: CostedDesign, budget: int) -> CostedDesign:
        """The design a trust region reaches from ``now``."""
        like = now[1]
        z = self.coordinates.of(like)
        held = self.ties.held(like)
        radius, last = _FIRST_RADIUS, None
        spent = self.costs.evaluations
        while self.costs.evaluations - spent < budget and radius > _SMALLEST_RADIUS:
            tried, step = self._probed(now, z, held, radius, like)
            for y, ties in self._steps(z, held, radius, step, last, like):
                tried.append((self._at(y, ties, like), ties))
            best, ties = min(tried, key=lambda each: each[0][0])
            if best[0] < now[0] * (1.0 - _CHEAPER):
                now, held = best, ties
                last = self.coordinates.of(now[1]) - z
                z = z + last
                if np.abs(last).max() > _MOST_OF_IT * radius:
                    radius = min(radius * _GROWTH, _LARGEST_RADIUS)
            else:
                radius *= _SHRINKAGE
                last = None
        return now

    def simplex(self, now: CostedDesign, budget: int, size: float) -> CostedDesign:
        """The best design a Nelder-Mead simplex of ``size`` meets from
        ``now``: it follows creases that run across the coordinates."""
        like = now[1]
        start = self.coordinates.of(like)
        best = now

        def cost(z: np.ndarray) -> float:
            nonlocal best
            costed = self.costs.at(self.coordinates.design(z, like))
            if costed[0] < best[0]:
                best = costed
            return costed[0]

        sides = [size if i % 2 else -size for i in range(start.size)]
        minimize(
            cost,
            start,
            method="Nelder-Mead",
            options={
                "maxfev": budget,
                "initial_simplex": np.vstack([start, start + np.diag(sides)]),
                "xatol": _SIMPLEX_SIZE,
                "fatol": _SIMPLEX_COST * abs(now[0]),
                "adaptive": True,
            },
        )
        return best

    def _at(self, z: np.ndarray, held: frozenset[int], like: Design) -> CostedDesign:
        return self.costs.at(self.ties.tied(self.coordinates.design(z, like), held))

    def _probed(self, now, z, held, radius, like):
        """The designs a radius to each side along each coordinate, and the
        step to the least of the parabola through them."""
        tied = {self.coordinates.evaporator(like, stage) for stage in held}
        tried, step = [], np.zeros(z.size)
        for i in range(z.size):
            if i in tied:
                continue
            up, down = (
                self._at(_moved(z, i, z[i] + side), held, like)
                for side in (radius, -radius)
            )
            tried += [(up, held), (down, held)]
            step[i] = _least_of_parabola(now[0], up[0], down[0], radius)
        return tried, step

    def _steps(self, z, held, radius, step, last, like):
        """The points to try besides the probes, with the ties they keep."""
        yield z + step, held
        yield z + 0.5 * step, held
        for i, kinks in enumerate(self.coordinates.kinks(like)):
            for kink in kinks:
                if 1e-6 < abs(kink - z[i]) <= radius:
                    yield _moved(z, i, kink), held
        if last is not None:
            yield z + last, held
            yield z + 2.0 * last, held
        stages = len(self.costs.machine.evaporators(like))
        for stage in range(stages):
            if stage in held:
                yield z + step, held - {stage}
            else:
                yield z, held | {stage}
        for stage in sorted(held):
            i = self.coordinates.evaporator(like, stage)
            for side in (radius, -radius):
                yield _moved(z, i, z[i] + side), held - {stage}


def _moved(z: np.ndarray, i: int, value: float) -> np.ndarray:
    y = z.copy()
    y[i] = value
    return y


def _least_of_parabola(now: float, up: float, down: float, radius: float) -> float:
    """The step to the least cost between a radius up and one down."""
    if max(up, down) >= FAILED:
        if up < min(down, now):
            return radius
        return -radius if down < min(up, now) else 0.0
    curvature = (up + down - 2.0 * now) / radius**2
    slope = (up - down) / (2.0 * radius)
    if curvature > 0.0:
        return float(np.clip(-slope / curvature, -radius, radius))
    return float(-radius * np.sign(slope))
