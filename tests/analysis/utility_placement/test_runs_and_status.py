"""Utility placement says when its search runs disagree.

One CMA-ES run stopped at a local optimum on ``basic_pinch`` with three
isothermal levels for three seeds of eight (0.288 against 0.202 kW/K,
+43 %), left a level idle and reported ``status="complete"``; three runs
recover the optimum (review finding 21, decided 2026-12-01). Runs that end
at different objectives are the sign of such a stop.
"""

from __future__ import annotations

from OpenPinch.analysis.utility_placement.allocation import AllocationAdapterResult
from OpenPinch.analysis.utility_placement.evaluation import (
    PlacementEvaluationSession,
    PlacementTaskReport,
)
from OpenPinch.analysis.utility_placement.optimisation import (
    coordinate_optimisation,
)
from OpenPinch.analysis.utility_placement.penalties import feasible_objective_scalar
from OpenPinch.optimisation.models import (
    OptimisationCandidate,
    OptimisationMethod,
    OptimisationResult,
)
from tests.analysis.utility_placement.test_evaluation import _case


class _SplittingAdapter:
    """Move hot duty to the second level the further it sits below 260 degC."""

    def allocate(self, period, placement):
        share = (260.0 - placement.coordinates[1]) / 80.0
        duty = period.residual_hot_duty
        return AllocationAdapterResult(
            hot_duties=(duty * (1.0 - share), duty * share),
            cold_duties=(period.residual_cold_duty, 0.0),
        )


class _OneStartPerRunRunner:
    """Run one search task per start, each evaluating only its own start."""

    def __call__(self, problem, *, method, options):
        objective = problem.objective
        starts = problem.initial_points
        tasks = [
            objective.for_task(index, len(starts), phase="search")
            for index in range(len(starts))
        ]
        values = [task(point) for task, point in zip(tasks, starts, strict=True)]
        objective.merge_task_reports([task.task_report() for task in tasks])
        return OptimisationResult(
            method=OptimisationMethod(method),
            candidates=tuple(
                OptimisationCandidate(objective=value, point=tuple(point))
                for value, point in zip(values, starts, strict=True)
            ),
        )


def test_search_runs_ending_at_different_objectives_say_so() -> None:
    request, context, model = _case()
    session = PlacementEvaluationSession(
        request=request,
        context=context,
        model=model,
        allocation_adapter=_SplittingAdapter(),
    )

    outcome = coordinate_optimisation(session=session, runner=_OneStartPerRunRunner())

    objectives = {item.scalar_objective for item in outcome.evaluations}
    assert len(objectives) > 1
    assert outcome.termination.status == "runs_disagree"
    assert "run_count" in outcome.termination.message


class _ReportedRunsRunner:
    """Hand the coordinator search runs that ended at the given scalars."""

    def __init__(self, scalars):
        self.scalars = scalars

    def __call__(self, problem, *, method, options):
        problem.objective.merge_task_reports(
            [
                PlacementTaskReport(
                    evaluation_count=1,
                    memo_hit_count=0,
                    budget_exhausted_count=0,
                    best_objective=scalar,
                )
                for scalar in self.scalars
            ]
        )
        return OptimisationResult(method=OptimisationMethod(method), candidates=())


def test_runs_are_compared_by_their_costs_not_the_squashed_scalar() -> None:
    # The search sees cost/scale squashed by 0.5 + atan(.)/pi, so the 43 %
    # apart local optima of basic_pinch (0.2882 and 0.2018 kW/K) end only
    # 0.0006 apart as scalars.
    scalars = [feasible_objective_scalar(cost, scale=30.0) for cost in (0.2018, 0.2882)]
    request, context, model = _case()
    session = PlacementEvaluationSession(
        request=request,
        context=context,
        model=model,
        allocation_adapter=_SplittingAdapter(),
    )

    outcome = coordinate_optimisation(
        session=session, runner=_ReportedRunsRunner(scalars)
    )

    assert outcome.termination.status == "runs_disagree"
    assert "43" in outcome.termination.message
