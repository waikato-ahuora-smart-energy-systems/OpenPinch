"""The outer search over a shared heat pump's installed sizes.

A shared multiperiod design installs each size at the peak any period's own
design needs, which every period's own operation fits. The outer search
resizes from there: a multiplier on each size, searched coordinate by
coordinate on the year's cost, which each trial prices by operating every
period on the resized machine (review finding 34, decided 2026-12-08, row
10.6: on by default with a small budget, never dearer than the peak
machine).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ....contracts.hpr import HPRSearchBudget

__all__ = [
    "SIZE_SEARCH_STEP",
    "SIZE_SEARCH_UPPER",
    "TRIAL_EVALUATIONS",
    "search_sizes",
    "trial_args",
]

# A trial re-operates each period with this many evaluations and one start
# set: with each period's own search, 24 trials took Carnot 1x1 on the crude
# preheat train from 95 to 870 s and would have added hours to vapour
# compression (decided 2026-12-09, row 10.6). A trial's year is still the
# cost of a feasible operation, so a kept machine is never dearer.
TRIAL_EVALUATIONS = 20

# Each multiplier lies in [0, SIZE_SEARCH_UPPER] times the peak size.
SIZE_SEARCH_UPPER = 1.5
# The first step of every multiplier; halved after a pass that improves
# nothing, and the search stops below SIZE_SEARCH_STEP / 2**6.
SIZE_SEARCH_STEP = 0.25
_HALVINGS = 6


def search_sizes(
    year: Callable[[Sequence[float]], float],
    count: int,
    *,
    start_cost: float,
    budget: int,
) -> tuple[tuple[float, ...], float]:
    """The multipliers on ``count`` sizes, and their year's cost, from a
    coordinate search starting at every multiplier 1 (``start_cost``).

    Each size in turn is tried a step smaller, then a step larger, within
    ``[0, SIZE_SEARCH_UPPER]``; a trial is kept only when ``year`` costs
    less. A pass that keeps nothing halves the step. The search stops after
    ``budget`` trials, or when the step has been halved ``_HALVINGS``
    times; it never returns a dearer year than the start.
    """
    best = [1.0] * count
    best_cost = float(start_cost)
    step = SIZE_SEARCH_STEP
    trials = 0
    halvings = 0
    while trials < budget and halvings <= _HALVINGS:
        improved = False
        for index in range(count):
            for direction in (-1.0, 1.0):
                if trials >= budget:
                    break
                trial = list(best)
                trial[index] = min(
                    max(best[index] + direction * step, 0.0), SIZE_SEARCH_UPPER
                )
                if trial[index] == best[index]:
                    continue
                cost = float(year(tuple(trial)))
                trials += 1
                if cost < best_cost:
                    best, best_cost, improved = trial, cost, True
                    break
        if not improved:
            step /= 2.0
            halvings += 1
    return tuple(best), best_cost


def trial_args(args: Any) -> Any:
    """A period's inputs for a trial: one restart and ``TRIAL_EVALUATIONS``
    evaluations (fewer where its own search has fewer); ``args`` is kept."""
    budget = args.search_budget
    return args.model_copy(
        update={
            "max_multi_start": 1,
            "search_budget": HPRSearchBudget(
                maximum_iterations=budget.maximum_iterations,
                maximum_evaluations=min(budget.maximum_evaluations, TRIAL_EVALUATIONS),
            ),
        }
    )
