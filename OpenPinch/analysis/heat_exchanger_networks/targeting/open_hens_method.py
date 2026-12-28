"""OpenHENS workflow orchestration for HEN synthesis."""

from __future__ import annotations

import warnings
from dataclasses import replace
from time import perf_counter

import numpy as np

from ....domain.configuration import tol
from ....domain.enums import HeatExchangerNetworkDesignMethod
from ...targeting.utilities import is_default_utility
from ..errors import WorkflowContractError
from ..execution.executor import LocalSynthesisExecutor, SynthesisExecutor
from ..execution.fallbacks import (
    _can_skip_derivative_stage_for_missing_couenne,
    _can_skip_preliminary_stages_for_missing_couenne,
    _warn_couenne_fallback,
)
from ..execution.settings import SynthesisWorkflowSettings
from ..execution.task_builders import _outcome_map, is_pdm_variant_outcome
from ..results.assembly import (
    SynthesisWorkflowResult,
    build_synthesis_result,
    demote_infeasible_outcomes,
)
from ..solver.arrays import check_forbidden_matches
from ..utility_only import is_one_sided, utility_only_workflow
from .network_evolution_method import (
    execute_direct_network_evolution_method_stage,
    execute_network_evolution_method_from_pinch_design_stage,
    execute_network_evolution_method_stage,
)
from .pinch_design_method import execute_pinch_design_stages
from .thermal_derivative_method import execute_thermal_derivative_method_stage


def execute_open_hens_method(
    problem,
    settings: SynthesisWorkflowSettings,
    *,
    executor: SynthesisExecutor | None = None,
) -> SynthesisWorkflowResult:
    """Generate, execute, and collect the synthesis task graph.

    The search depth sets the stages: pinch design (heuristic, and MILP when
    on), then from depth 1 network evolution of the heuristic networks, and
    from depth 2 the thermal derivative method on the main MILP networks
    before their evolution. Extra minimum-unit MILP networks, and from depth
    3 every MILP network, seed evolution directly. A problem with only hot
    or only cold streams has one network, of heaters or coolers alone at the
    targeted utility levels (``../utility_only.py``).
    """
    settings = replace(
        settings, design_method=HeatExchangerNetworkDesignMethod.OpenHENS
    )
    if is_one_sided(problem.master_zone):
        return utility_only_workflow(problem, settings)
    # A name no stream or utility has is refused before any task runs.
    check_forbidden_matches(problem)
    if executor is None:
        executor = LocalSynthesisExecutor()
    # One session for the run, so its worker pool, if it needs one, starts
    # once. An executor without sessions runs each stage on its own.
    session = getattr(executor, "session", None)
    try:
        if session is None:
            return _execute_stages(problem, settings, executor)
        start = perf_counter()
        with session():
            result = _execute_stages(problem, settings, executor)
    except WorkflowContractError as exc:
        hint = _unreachable_utility_hint(problem.master_zone)
        if not hint:
            raise
        raise WorkflowContractError(f"{exc} {hint}") from exc
    # Closing the session joins its worker processes while the caller still
    # waits, so the run time is taken after it.
    return replace(result, total_run_time=perf_counter() - start)


def _unreachable_utility_hint(zone) -> str:
    """Why a design may have found no network: no utility the case gives
    reaches a stream's target at their contributions, in some period, so only
    a process stream or a default utility can finish that stream (review
    findings 76 and C-48); ``""`` when every target is reached or the case
    gives no utility on that side."""

    def beyond(utility, stream, *, hot: bool) -> np.ndarray:
        """How far (K) the utility stays from the stream's shifted target,
        period by period."""
        end = "shifted_maximum_temperature" if hot else "shifted_minimum_temperature"
        gap = np.atleast_1d(getattr(stream, end).value) - np.atleast_1d(
            getattr(utility, end).value
        )
        return gap if hot else -gap

    notes = []
    for hot, utilities, streams in (
        (True, zone.hot_utilities, zone.cold_streams),
        (False, zone.cold_utilities, zone.hot_streams),
    ):
        given = [u for u in utilities if not is_default_utility(u)]
        for stream in streams:
            gaps = [beyond(u, stream, hot=hot) for u in given]
            if not gaps or np.all(np.min(np.broadcast_arrays(*gaps), axis=0) <= tol):
                continue
            target = float(stream.target_temperature[0])
            notes.append(
                f"no {'hot' if hot else 'cold'} utility given "
                f"({', '.join(u.name for u in given)}) {'heats' if hot else 'cools'} "
                f"{stream.name} to its target ({target:.6g} degC) at their approach"
            )
    if not notes:
        return ""
    text = "; ".join(notes)
    return (
        text[0].upper()
        + text[1:]
        + ": that takes a process stream or a default utility, and no network "
        "found has one there. Add a utility that reaches it."
    )


def _execute_stages(
    problem, settings: SynthesisWorkflowSettings, executor: SynthesisExecutor
) -> SynthesisWorkflowResult:
    """The stages of ``execute_open_hens_method``, run in ``executor``."""
    start = perf_counter()

    pdm_tasks, pdm_outcomes, heuristic_tasks, heuristic_outcomes = (
        execute_pinch_design_stages(problem, settings, executor=executor)
    )
    pdm_outcome_map = _outcome_map(pdm_outcomes) | _outcome_map(heuristic_outcomes)
    tdm_tasks, tdm_outcomes, esm_tasks, esm_outcomes = (), (), (), ()

    def evolve_from_pinch_design(seeds):
        return execute_network_evolution_method_from_pinch_design_stage(
            problem=problem,
            settings=settings,
            pdm_outcomes=seeds,
            parent_outcomes=pdm_outcome_map,
            executor=executor,
        )

    if _forbidden_matches_left_no_pinch_design(
        problem, pdm_outcomes, heuristic_outcomes
    ):
        # At any depth, depth 0 (pinch design alone) included: there is no
        # other network to return.
        warnings.warn(
            "Pinch design found no network without the HENS_FORBIDDEN_MATCHES "
            "pairs: a pinch side takes no heater below the pinch and no "
            "cooler above it, so it cannot make up for a recovery match it "
            "may not use. The design starts network evolution directly, at "
            "the HENS_STAGE_SELECTION stage counts.",
            UserWarning,
            stacklevel=2,
        )
        esm_tasks, esm_outcomes = execute_direct_network_evolution_method_stage(
            problem=problem,
            settings=settings,
            executor=executor,
        )
    elif not settings.runs_evolution:
        pass
    elif _can_skip_preliminary_stages_for_missing_couenne(
        settings,
        pdm_tasks,
        pdm_outcomes,
    ):
        _warn_couenne_fallback(
            "Couenne is unavailable for the heat exchanger network "
            "pinch-design-method stage",
        )
        esm_tasks, esm_outcomes = execute_direct_network_evolution_method_stage(
            problem=problem,
            settings=settings,
            executor=executor,
        )
        if heuristic_outcomes:
            seeded_tasks, seeded_outcomes = evolve_from_pinch_design(heuristic_outcomes)
            esm_tasks = tuple(esm_tasks + seeded_tasks)
            esm_outcomes = tuple(esm_outcomes + seeded_outcomes)
    else:
        refines_milp = settings.runs_thermal_derivative_method
        direct_pdm_outcomes = (
            pdm_outcomes
            if settings.milp_networks_seed_evolution or not refines_milp
            else tuple(o for o in pdm_outcomes if is_pdm_variant_outcome(o))
        ) + heuristic_outcomes
        if direct_pdm_outcomes:
            esm_tasks, esm_outcomes = evolve_from_pinch_design(direct_pdm_outcomes)
        if refines_milp and pdm_outcomes:
            tdm_tasks, tdm_outcomes = execute_thermal_derivative_method_stage(
                problem=problem,
                settings=settings,
                pdm_outcomes=pdm_outcomes,
                parent_outcomes=pdm_outcome_map,
                executor=executor,
            )
            if _can_skip_derivative_stage_for_missing_couenne(
                settings,
                tdm_tasks,
                tdm_outcomes,
            ):
                _warn_couenne_fallback(
                    "Couenne is unavailable for the heat exchanger network "
                    "thermal-derivative-method topology stage",
                )
                after_tasks, after_outcomes = (), ()
            else:
                after_tasks, after_outcomes = execute_network_evolution_method_stage(
                    problem=problem,
                    settings=settings,
                    tdm_outcomes=tdm_outcomes,
                    parent_outcomes=pdm_outcome_map | _outcome_map(tdm_outcomes),
                    executor=executor,
                )
            # A MILP network that had derivative tasks, none of which succeeded
            # (Couenne missing, a time limit without an incumbent, a failed
            # check), is evolved directly rather than left unevolved. One that
            # ``tdm_parent_limit`` left out had no task and is not evolved.
            tried = {task.parent_task_id for task in tdm_tasks}
            refined = {
                o.task.parent_task_id for o in tdm_outcomes if o.status == "success"
            }
            seeded = {task.parent_task_id for task in esm_tasks}
            unrefined = tuple(
                o
                for o in pdm_outcomes
                if o.task.task_id in tried
                and o.task.task_id not in refined
                and o.task.task_id not in seeded
            )
            if unrefined:
                direct_tasks, direct_outcomes = evolve_from_pinch_design(unrefined)
                after_tasks = tuple(after_tasks) + tuple(direct_tasks)
                after_outcomes = tuple(after_outcomes) + tuple(direct_outcomes)
            esm_tasks = tuple(esm_tasks + after_tasks)
            esm_outcomes = tuple(esm_outcomes + after_outcomes)

    # Judged after demotion: an outcome that stopped before converging, or
    # fails its feasibility check, is not an evolved network.
    if esm_outcomes and not any(
        o.status == "success" for o in demote_infeasible_outcomes(esm_outcomes)
    ):
        warnings.warn(
            "Every network evolution task failed, so the result is a network "
            "that was not evolved.",
            RuntimeWarning,
            stacklevel=2,
        )

    tasks = tuple(pdm_tasks + heuristic_tasks + tdm_tasks + esm_tasks)
    outcomes = demote_infeasible_outcomes(
        pdm_outcomes + heuristic_outcomes + tdm_outcomes + esm_outcomes
    )
    return SynthesisWorkflowResult(
        tasks=tasks,
        outcomes=outcomes,
        accepted_result=build_synthesis_result(settings, tasks, outcomes),
        total_run_time=perf_counter() - start,
    )


def _forbidden_matches_left_no_pinch_design(problem, *outcome_groups) -> bool:
    """Whether ``HENS_FORBIDDEN_MATCHES`` is set and no pinch design task,
    MILP or heuristic, returned a network."""

    if not problem.master_zone.config.hens.forbidden_matches:
        return False
    return not any(
        outcome.status == "success" for group in outcome_groups for outcome in group
    )


__all__ = ["execute_open_hens_method"]
