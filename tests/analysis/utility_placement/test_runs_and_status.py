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
from OpenPinch.analysis.utility_placement.penalties import (
    feasible_objective_scalar,
    penalized_feasible_objective_scalar,
)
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
    """Hand the coordinator search runs that ended at the given costs."""

    def __init__(self, costs, *, penalty=0.0, scale=30.0):
        self.costs = costs
        self.penalty = penalty
        self.scale = scale

    def __call__(self, problem, *, method, options):
        problem.objective.merge_task_reports(
            [
                PlacementTaskReport(
                    evaluation_count=1,
                    memo_hit_count=0,
                    budget_exhausted_count=0,
                    best_objective=penalized_feasible_objective_scalar(
                        feasible_objective_scalar(cost, scale=self.scale),
                        self.penalty,
                    ),
                    best_physical_objective=cost,
                    best_fallback_penalty=self.penalty,
                )
                for cost in self.costs
            ]
        )
        return OptimisationResult(method=OptimisationMethod(method), candidates=())


def test_runs_are_compared_by_their_costs_not_the_search_scalar() -> None:
    # The search sees cost/scale squashed by 0.5 + atan(.)/pi and then pushed
    # towards 1 by any fallback penalty, so costs 0.20 and 0.22 under a
    # penalty of 80 end 0.0003 apart as scalars.
    request, context, model = _case()
    session = PlacementEvaluationSession(
        request=request,
        context=context,
        model=model,
        allocation_adapter=_SplittingAdapter(),
    )

    outcome = coordinate_optimisation(
        session=session, runner=_ReportedRunsRunner((0.20, 0.22), penalty=80.0)
    )

    assert outcome.termination.status == "runs_disagree"
    assert "10%" in outcome.termination.message
