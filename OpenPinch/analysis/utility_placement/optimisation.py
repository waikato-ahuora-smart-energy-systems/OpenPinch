"""Solver-neutral optimization adaptation for utility placement."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from ...contracts.utility_placement import (
    CandidateDiagnostic,
    PlacementTermination,
    UtilityPlacementOptions,
)
from ...domain.progress import emit as emit_progress
from ...optimisation.errors import OptimisationError
from ...optimisation.models import (
    OptimisationMethod,
    OptimisationOptions,
    OptimisationProblem,
    OptimisationResult,
)
from ...optimisation.service import run_multistart_minimisation
from .errors import NoFeasiblePlacementError, PlacementOptimisationError
from .evaluation import (
    PlacementEvaluation,
    PlacementEvaluationSession,
    PlacementTaskReport,
    polish_budget_reserve,
)

OptimisationRunner = Callable[..., OptimisationResult]


def _coordinate_processing_order(model) -> list[int]:
    """Return coordinate indices with supply temperatures in declaration order.

    Supply ordering is chained down each side's templates as they were
    declared, which is also the order the verifier checks. Coordinates may be
    listed in another order, so they are not simply taken as listed.
    """
    declared = {
        template.key: index for index, template in enumerate(model.templates.all)
    }
    coordinates = list(model.coordinates)

    def sort_key(index: int):
        key = coordinates[index].coordinate
        is_supply = key.field.value == "supply_temperature"
        rank = declared.get(key.template_key, len(declared))
        # Supply temperatures first, by declaration; the rest keep their place.
        return (0, rank, index) if is_supply else (1, 0, index)

    return sorted(range(len(coordinates)), key=sort_key)


def _supply_family(model, key, kinds):
    side = key.template_key.side
    if model.request.uses_generated_pairs:
        return (side, kinds[key.template_key])
    return side


def _optimizer_point_to_physical(
    session: PlacementEvaluationSession,
    point,
) -> tuple[float, ...]:
    """Decode bounded optimizer coordinates with structural supply ordering."""
    model = session.model
    separation = model.envelope.minimum_separation.value
    kinds = {template.key: template.kind for template in model.templates.all}
    coordinates = list(model.coordinates)
    raw = list(point)
    if len(raw) != len(coordinates):
        raise ValueError("Optimizer point length does not match the coordinates.")
    values: dict[object, float] = {}
    previous_supply: dict[object, float] = {}
    for index in _coordinate_processing_order(model):
        coordinate = coordinates[index]
        fraction = min(max(float(raw[index]), 0.0), 1.0)
        key = coordinate.coordinate
        lower = coordinate.bounds.lower
        upper = coordinate.bounds.upper
        if key.field.value == "supply_temperature":
            family = _supply_family(model, key, kinds)
            previous = previous_supply.get(family)
            if previous is not None:
                if key.template_key.side.value == "hot":
                    upper = min(upper, previous - separation)
                elif not model.request.uses_generated_pairs:
                    lower = max(lower, previous + separation)
            previous_supply[family] = lower + fraction * max(upper - lower, 0.0)
            value = previous_supply[family]
        else:
            value = lower + fraction * (upper - lower)
        values[key] = value
    return tuple(values[item.coordinate] for item in coordinates)


def _physical_point_to_optimizer(
    session: PlacementEvaluationSession,
    point,
) -> tuple[float, ...]:
    """Encode physical coordinates into the bounded structural search space."""
    model = session.model
    separation = model.envelope.minimum_separation.value
    kinds = {template.key: template.kind for template in model.templates.all}
    coordinates = list(model.coordinates)
    raw = [float(value) for value in point]
    if len(raw) != len(coordinates):
        raise ValueError("Physical point length does not match the coordinates.")
    fractions = [0.0] * len(coordinates)
    previous_supply: dict[object, float] = {}
    for index in _coordinate_processing_order(model):
        coordinate = coordinates[index]
        value = raw[index]
        key = coordinate.coordinate
        lower = coordinate.bounds.lower
        upper = coordinate.bounds.upper
        if key.field.value == "supply_temperature":
            family = _supply_family(model, key, kinds)
            previous = previous_supply.get(family)
            if previous is not None:
                if key.template_key.side.value == "hot":
                    upper = min(upper, previous - separation)
                elif not model.request.uses_generated_pairs:
                    lower = max(lower, previous + separation)
            previous_supply[family] = value
        width = upper - lower
        fraction = (value - lower) / width if width > 0.0 else 0.0
        fractions[index] = min(max(fraction, 0.0), 1.0)
    return tuple(fractions)


class _PlacementProgress:
    """Evaluations spent and the best objective found, for progress reports.

    Evaluations are counted as they happen in this process; after each task
    batch the parent session's merged count and best objective, which
    include worker processes, replace them and are reported.
    """

    def __init__(self, total: int) -> None:
        self.total = total
        self.merged = 0
        self.live = 0
        self.best: float | None = None
        self.stage = "search"

    def evaluated(self, evaluation: PlacementEvaluation, fresh: bool) -> None:
        self.live += fresh
        if evaluation.feasible and (
            self.best is None or evaluation.scalar_objective < self.best
        ):
            self.best = evaluation.scalar_objective
        self.report()

    def merge(self, spent: int, best: float | None) -> None:
        self.merged = spent
        self.live = 0
        if best is not None and (self.best is None or best < self.best):
            self.best = best
        self.report()

    def report(self) -> None:
        emit_progress(
            analysis="utility_placement",
            stage=self.stage,
            done=self.merged + self.live,
            total=self.total,
            unit="evaluations",
            best_objective=self.best,
            objective="placement objective",
        )


class _BoundedSessionObjective:
    """Optimizer objective whose evaluation budget is shared by every task.

    It satisfies :class:`OpenPinch.optimisation.execution.TaskScopedObjective`:
    each optimiser run or polish task evaluates on its own task session, and
    their spending is charged back to the parent session.
    """

    def __init__(
        self,
        session: PlacementEvaluationSession,
        tracker: _PlacementProgress | None = None,
        phase: str = "search",
    ) -> None:
        self.session = session
        self.tracker = tracker or _PlacementProgress(session.evaluation_budget)
        self.phase = phase

    def __call__(self, point, *args) -> float:
        spent = self.session.evaluation_count
        evaluation = self.session.evaluate(
            _optimizer_point_to_physical(self.session, point)
        )
        self.tracker.stage = self.phase
        self.tracker.evaluated(evaluation, self.session.evaluation_count > spent)
        return evaluation.scalar_objective

    def for_task(
        self, index: int, count: int, *, phase: str = "search"
    ) -> _BoundedSessionObjective:
        self.tracker.stage = phase
        return _BoundedSessionObjective(
            self.session.task_session(index, count, phase=phase), self.tracker, phase
        )

    def task_report(self) -> PlacementTaskReport:
        return self.session.task_report()

    def merge_task_reports(self, reports) -> None:
        self.session.merge_task_reports(reports)
        self.tracker.merge(self.session.evaluation_count, self.session.best_objective)


class PlacementOptimisationOutcome(BaseModel):
    """Canonical feasible evaluations and backend-independent termination."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evaluations: tuple[PlacementEvaluation, ...]
    termination: PlacementTermination
    diagnostics: tuple[CandidateDiagnostic, ...] = ()


def map_optimisation_options(
    options: UtilityPlacementOptions,
) -> tuple[OptimisationMethod, OptimisationOptions]:
    """Map frozen specialist options onto the existing optimizer contract."""
    # Each run stops at its share of the search budget (the limit less the
    # polish reserve) instead of spending calls on budget-exhausted penalties.
    search_budget = options.evaluation_limit - polish_budget_reserve(
        options.evaluation_limit
    )
    run_share = max(1, -(-search_budget // options.run_count))
    return (
        OptimisationMethod(options.method.value),
        OptimisationOptions(
            n_runs=options.run_count,
            maxiter=options.iteration_limit,
            seed=options.seed,
            maxfun=run_share,
            cluster_tol=options.cluster_tolerance,
            max_minima=options.candidate_limit,
            local_method=options.local_method,
            backend_options=options.backend_options,
        ),
    )


# Search runs agree when their best objectives lie within this fraction of the
# larger one; a wider spread means a run stopped at another local optimum.
RUN_AGREEMENT_RTOL = 1e-3


# Fallback penalties below this are rounding residue (1000 times the squared
# share of a duty left on a default utility: a 0.003 % share), not a run that
# leans on the default utility.
RUN_PENALTY_FLOOR = 1e-6


def _apart(values: list[float], *, floor: float = 0.0) -> bool:
    low, high = min(values), max(values)
    return high - low > max(RUN_AGREEMENT_RTOL * max(abs(low), abs(high)), floor)


def _run_disagreement(runs: tuple[tuple[float, float] | None, ...]) -> str | None:
    """Say how the search runs' best placements differ, or ``None`` if they agree.

    Each run is the physical objective and fallback penalty of its best
    evaluation, not the search's scalar: that squashes costs by ``atan`` and
    pushes them towards 1 by the penalty, so runs 10 % apart in cost can end a
    few parts in ten thousand apart as scalars.
    """
    found = [item for item in runs if item is not None]
    if len(runs) < 2 or not found:
        return None
    if len(found) < len(runs):
        return "a run found no feasible placement"
    if _apart([penalty for _, penalty in found], floor=RUN_PENALTY_FLOOR):
        return "the runs leave different duties on the default utilities"
    costs = [cost for cost, _ in found]
    if not _apart(costs):
        return None
    low, high = min(costs), max(costs)
    spread = (high - low) / (abs(low) or max(abs(low), abs(high)))
    return f"the worst run's objective is {spread:.0%} above the best"


def coordinate_optimisation(
    *,
    session: PlacementEvaluationSession,
    runner: OptimisationRunner = run_multistart_minimisation,
) -> PlacementOptimisationOutcome:
    """Invoke one existing optimizer, deduplicate, and fully replay in the parent."""
    method, options = map_optimisation_options(session.request.options)
    model = session.model
    problem = OptimisationProblem(
        objective=_BoundedSessionObjective(session),
        bounds=((0.0, 1.0),) * len(model.coordinates),
        initial_points=tuple(
            _physical_point_to_optimizer(session, point)
            for point in model.initial_points
        ),
    )
    try:
        backend_result = runner(problem, method=method, options=options)
    except OptimisationError as exc:
        raise PlacementOptimisationError(
            code="optimizer_failure",
            message="Utility-placement optimization failed.",
            method=method.value,
            seed=session.request.options.seed,
            details=(("reason", str(exc)),),
        ) from exc
    except Exception as exc:
        raise PlacementOptimisationError(
            code="optimizer_adapter_failure",
            message="Utility-placement optimizer adapter failed.",
            method=method.value,
            seed=session.request.options.seed,
            details=(("reason", str(exc)),),
        ) from exc

    points = tuple(model.initial_points) + tuple(
        _optimizer_point_to_physical(session, candidate.point)
        for candidate in backend_result.candidates
    )
    unique_points = tuple(dict.fromkeys(points))
    evaluations: list[PlacementEvaluation] = []
    diagnostics: list[CandidateDiagnostic] = []
    canonical_session = PlacementEvaluationSession(
        request=session.request.model_copy(
            update={
                "options": session.request.options.model_copy(
                    update={
                        "evaluation_limit": max(
                            session.request.options.evaluation_limit,
                            len(unique_points),
                        )
                    }
                )
            }
        ),
        context=session.context,
        model=session.model,
        allocation_adapter=session.allocation_adapter,
    )
    best: float | None = None
    for index, point in enumerate(unique_points, start=1):
        canonical = canonical_session.evaluate(point)
        if canonical.feasible and (best is None or canonical.scalar_objective < best):
            best = canonical.scalar_objective
        emit_progress(
            analysis="utility_placement",
            stage="replay",
            done=index,
            total=len(unique_points),
            unit="candidates",
            best_objective=best,
            objective="placement objective",
        )
        if canonical.feasible:
            evaluations.append(canonical)
        elif len(diagnostics) < 10:
            diagnostics.extend(canonical.diagnostics[: 10 - len(diagnostics)])

    evaluations.sort(
        key=lambda item: (
            item.scalar_objective,
            item.physical_objective
            if item.physical_objective is not None
            else float("inf"),
            item.coordinates,
        )
    )
    evaluations = evaluations[: session.request.options.candidate_limit]
    if not evaluations:
        raise NoFeasiblePlacementError(
            code="no_feasible_placement",
            message="Optimization produced no placement feasible in every period.",
            method=method.value,
            seed=session.request.options.seed,
            details=(("candidate_count", len(unique_points)),),
        )

    # The limit is reached only when the whole budget is spent: a task that
    # used up its own share while others stopped early has not hit the limit.
    run_costs = session.run_costs
    if session.limit_reached:
        status = "evaluation_limit_reached"
        message = (
            "Optimization stopped at the evaluation limit; feasible placements "
            "were canonically replayed."
        )
    elif (disagreement := _run_disagreement(run_costs)) is not None:
        status = "runs_disagree"
        message = (
            f"The {len(run_costs)} search runs ended at different objectives "
            f"({disagreement}), so the best placement may be a local optimum; "
            "raise run_count or evaluation_limit to check. Feasible placements "
            "were canonically replayed."
        )
    else:
        status = "complete"
        message = (
            "Optimization completed with canonically replayed feasible placements."
        )
    termination = PlacementTermination(
        method=method.value,
        seed=session.request.options.seed,
        status=status,
        code="feasible_candidates",
        message=message,
        iterations=None,
        evaluations=session.evaluation_count + canonical_session.evaluation_count,
        candidate_count=len(unique_points),
        feasible_candidate_count=len(evaluations),
        iteration_limit=session.request.options.iteration_limit,
        evaluation_limit=session.request.options.evaluation_limit,
    )
    return PlacementOptimisationOutcome(
        evaluations=tuple(evaluations),
        termination=termination,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "PlacementOptimisationOutcome",
    "coordinate_optimisation",
    "map_optimisation_options",
]
