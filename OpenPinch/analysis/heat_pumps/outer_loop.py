"""The outer loop of the free heat pump in network evolution.

Review row 10.10, the 2026-11-25 plan's row 6.6. One machine's point moves
in passes: evaluate the actual cycle there, rebuild the local model
(``local_levels_model``, each level free), solve the network with the
machine free inside its range, then solve the network again with the
streams fixed at the solved point on the actual cycle. Only a fixed-stream
network that costs less than the best so far replaces it, so the loop
returns a fixed-stream network never dearer than the one it started from.
The solves are passed in, so the loop holds no network model of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .design_point import level_offsets
from .local_model import local_levels_model

__all__ = ["FixedSolve", "OuterLoopOutcome", "OuterLoopSettings", "run_outer_loop"]


@dataclass(frozen=True)
class OuterLoopSettings:
    """How far one pass may move the point (``temperature_range`` K for
    each temperature, ``size_range`` a fraction of the condenser duty), the
    most passes, when a point counts as unmoved, and the share of its
    starting condenser duty below which a machine is dropped
    (``drop_size``: the network shrinking it away says it does not pay),
    and the share of the best cost within which a dearer step still moves
    the point on at the same range (``cost_tolerance``)."""

    temperature_range: float = 10.0
    size_range: float = 0.25
    passes: int = 8
    tolerance_temperature: float = 0.1
    tolerance_size: float = 0.001
    drop_size: float = 0.05
    # A step dearer than the best by less than this share of it moves the
    # point on at the same range (W12b): the check of nearly the same point
    # varies by about 1 % on the crude preheat train.
    cost_tolerance: float = 0.01


@dataclass(frozen=True)
class FixedSolve:
    """A network solved with the machine's streams fixed, its annual cost with
    the machine's, and whether the machine is over the capital budget there
    (``over_budget``), so a design would leave it out."""

    network: Any
    cost: float
    over_budget: bool = False


@dataclass(frozen=True)
class OuterLoopOutcome:
    """The point the kept fixed-stream network was checked at, and that
    network (not where a pass within the cost tolerance last moved the
    loop on to)."""

    point: Any
    network: Any
    cost: float
    converged: bool
    passes: int
    dropped: bool = False
    # Why the loop stopped at a point it could not move on from.
    reason: str | None = None


def run_outer_loop(
    point, today, *, evaluate, solve_free, solve_fixed, settings, model_evaluate=None
):
    """Move ``point`` from ``today``'s fixed-stream network.

    ``evaluate`` is the design point evaluator a point the network moves
    the machine to is checked with; ``model_evaluate`` (``evaluate`` by
    default) the one the point the loop stands at, and its local model's
    differences, are solved with: one that solves past the machine's
    limits, since a target sits on one as often as not (#825).
    ``solve_free(point,
    performance, model, temperature_range, size_range)`` returns the point
    the network moves the machine to, or ``None`` when that network did not
    solve, which is tried once more at half the range, a second failure in
    a row ending the loop; ``solve_fixed(point, performance)``
    returns the ``FixedSolve`` there, or ``None`` when there is no network
    around the streams there.

    While the best network is over the capital budget
    (``FixedSolve.over_budget``) failures do not end the loop, and a try that
    fails or costs more is followed by one at the same temperatures, the
    machine's size alone free.
    """
    best = today
    # The point the best network was checked at, which the outcome returns;
    # ``point`` is where the loop goes on from, which a pass within the
    # cost tolerance moves without a kept network (W12b).
    best_point = point
    temperature_range, size_range = settings.temperature_range, settings.size_range
    converged, passes, dropped, failed_free = False, 0, False, False
    reason = None
    # Whether the next pass holds the machine's temperatures and moves its
    # size alone.
    held = False
    starting_size = _size(point)
    while passes < settings.passes:
        passes += 1
        try:
            performance = _each(model_evaluate or evaluate, point)
            # Each level free (user 2026-12-18): one way to move.
            model = _each(
                lambda one: local_levels_model(one, model_evaluate or evaluate), point
            )
        except ValueError as error:
            # The cycle does not solve where the model's differences reach:
            # no step can be taken from here.
            reason = str(error)
            break
        size_alone, held = held, False
        reach = 0.0 if size_alone else temperature_range
        moved = solve_free(point, performance, model, reach, size_range)
        if moved is None:
            if failed_free and not best.over_budget:
                break
            # An Ipopt free solve can fail where a smaller step solves (user
            # 2026-12-23): tried once more at half the range; a second
            # failure in a row ends the loop. A machine over the budget has to
            # shrink or be left out, so its loop goes on, and every other try
            # moves its size alone.
            failed_free = True
            held = best.over_budget and not size_alone
            temperature_range, size_range = temperature_range / 2.0, size_range / 2.0
            continue
        failed_free = False
        if _agrees(moved, point, settings):
            if best.network is None:
                # No incumbent (a rescue, W12 row 12.0): the point the
                # network settles at is checked before the loop stops.
                trial = _checked(moved, evaluate, solve_fixed)
                if trial is not None and trial.cost < best.cost:
                    point, best, best_point = moved, trial, moved
            converged = True
            break
        trial = _checked(moved, evaluate, solve_fixed)
        if trial is not None and trial.cost < best.cost:
            point, best, best_point = moved, trial, moved
            # A kept step regrows the range, never past its setting, so one
            # dearer step does not slow every pass after it (user
            # 2026-12-18, basic_pinch x1.5).
            temperature_range = min(2.0 * temperature_range, settings.temperature_range)
            size_range = min(2.0 * size_range, settings.size_range)
            if _size(point) < settings.drop_size * starting_size:
                # Shrinking away: it does not pay, and the design without
                # it is ranked anyway.
                dropped = True
                break
        elif trial is not None and (
            trial.cost < best.cost + settings.cost_tolerance * abs(best.cost)
        ):
            # Within the check's own scatter: no worse than the best by what
            # the check can tell, so the loop goes on from there at the same
            # range, keeping the best network (W12b, crude x1.5). A share of
            # the cost's size, since steam credits can make it negative.
            point = moved
        else:
            # The local model led the network astray: a smaller step from
            # the same point, over the budget at the same temperatures.
            temperature_range, size_range = temperature_range / 2.0, size_range / 2.0
            held = best.over_budget and not size_alone
    return OuterLoopOutcome(
        point=best_point,
        network=best.network,
        cost=best.cost,
        converged=converged,
        passes=passes,
        dropped=dropped,
        reason=reason,
    )


def _size(point) -> float:
    """A machine's size: its condenser duty, the largest of any period for
    a machine over several."""
    points = point if isinstance(point, tuple) else (point,)
    return max(sum(level.duty for level in one.condensers) for one in points)


def _checked(moved, evaluate, solve_fixed):
    """The fixed-stream solve at ``moved`` on the actual cycle, or ``None``
    when the cycle does not solve there (``ValueError``: a vapour
    compression machine outside its fluid's envelope, say)."""
    try:
        performance = _each(evaluate, moved)
    except ValueError:
        return None
    return solve_fixed(moved, performance)


def _each(function, point):
    """``function`` of ``point``, or of each period's point of a machine
    over several periods (a tuple of points, plan row 6.8)."""
    if isinstance(point, tuple):
        return tuple(function(one) for one in point)
    return function(point)


def _shares(levels) -> list[float]:
    """Each level's share of the duty of ``levels`` together."""
    total = sum(level.duty for level in levels)
    return [level.duty / total if total > 0.0 else 0.0 for level in levels]


def _agrees(moved, point, settings: OuterLoopSettings) -> bool:
    if isinstance(point, tuple):
        return all(
            _agrees(one_moved, one, settings)
            for one_moved, one in zip(moved, point, strict=True)
        )
    """Whether ``moved`` is ``point`` within the tolerances: each level's
    temperature, subcooling and superheat within ``tolerance_temperature``
    K; the condenser duty, each condenser level's duty and the air the
    evaporators draw on each within ``tolerance_size`` of the point's
    condenser duty; and each evaporator level's share of their duty within
    ``tolerance_size``."""
    levels = tuple(
        zip(
            (*moved.condensers, *moved.evaporators),
            (*point.condensers, *point.evaporators),
            strict=True,
        )
    )
    duty = sum(level.duty for level in point.condensers)
    return (
        all(
            abs(a.temperature - b.temperature) <= settings.tolerance_temperature
            for a, b in levels
        )
        and abs(sum(level.duty for level in moved.condensers) - duty)
        <= settings.tolerance_size * duty
        # Each condenser level's duty too (W12 row 12.8): with each level
        # free the network may move duty between levels.
        and all(
            abs(a.duty - b.duty) <= settings.tolerance_size * duty
            for a, b in zip(moved.condensers, point.condensers, strict=True)
        )
        # The evaporators' likewise (review of #853), as shares: the network
        # gives what they may draw, up to the condensers' duty, and a
        # target's point what they draw.
        and all(
            abs(a - b) <= settings.tolerance_size
            for a, b in zip(
                _shares(moved.evaporators), _shares(point.evaporators), strict=True
            )
        )
        and abs(moved.air_duty - point.air_duty) <= settings.tolerance_size * duty
        # Each level's subcooling and superheat, which the network may free
        # (R12), within the temperature tolerance too, read per level however
        # each state holds them.
        and all(
            abs(a - b) <= settings.tolerance_temperature
            for key in ("subcooling", "superheat")
            for a, b in zip(
                level_offsets(moved, key), level_offsets(point, key), strict=False
            )
        )
    )
