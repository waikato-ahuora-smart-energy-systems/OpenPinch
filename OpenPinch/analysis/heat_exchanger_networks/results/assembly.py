"""Result assembly helpers for HEN synthesis methods."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

from ....contracts.synthesis.common import (
    HeatExchangerNetworkSynthesisManifest,
)
from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from ....contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from ....domain.enums import HeatExchangerNetworkDesignMethod
from ..errors import WorkflowContractError
from ..execution.fallbacks import _couenne_was_missing
from ..execution.settings import SynthesisWorkflowSettings
from ..reporting.verification import verify_network_feasibility
from ..solver.backend import LIMIT_TERMINATION_CONDITIONS

_METHOD_SEQUENCE: tuple[HeatExchangerNetworkDesignMethod, ...] = (
    HeatExchangerNetworkDesignMethod.PinchDesign,
    HeatExchangerNetworkDesignMethod.HeuristicPinchDesign,
    HeatExchangerNetworkDesignMethod.ThermalDerivative,
    HeatExchangerNetworkDesignMethod.NetworkEvolution,
)


@dataclass(frozen=True)
class SynthesisWorkflowResult:
    """Executed task graph plus accepted design data."""

    tasks: tuple[HeatExchangerNetworkSynthesisTask, ...]
    outcomes: tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...]
    accepted_result: HeatExchangerNetworkSynthesisResult
    total_run_time: float


def build_synthesis_result(
    settings: SynthesisWorkflowSettings,
    tasks: Sequence[HeatExchangerNetworkSynthesisTask],
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> HeatExchangerNetworkSynthesisResult:
    """Convert accepted task outcomes into the canonical design data.

    The ranked networks are the run record's entries and the accepted network
    is its first; ``outcomes`` explain a run that admitted none.
    """
    from .record import run_record

    _warn_skipped_evolutions(outcomes)
    _warn_dropped_levels(outcomes)
    _warn_unconverged_seeds(outcomes)
    _warn_stopped_at_deadline(outcomes)
    outcomes = demote_infeasible_outcomes(outcomes)
    ranked = run_record(outcomes).outcomes()
    if not ranked:
        _accepted_outcome(outcomes)
        raise WorkflowContractError(
            "heat exchanger network synthesis admitted no network."
        )
    accepted = ranked[0]

    network = accepted.network.model_copy(
        update={
            "run_id": settings.run_id,
            "task_id": accepted.task.task_id,
            "period_id": settings.period_id,
            "method": accepted.task.method,
            "stage_count": accepted.network.stage_count or accepted.task.stage_count,
        }
    )
    objective_values = {
        key: value
        for key, value in {
            "total_annual_cost": network.total_annual_cost,
            "utility_cost": network.utility_cost,
            "capital_cost": network.capital_cost,
        }.items()
        if value is not None
    }
    task_methods = {task.method for task in tasks}
    manifest = HeatExchangerNetworkSynthesisManifest(
        run_id=settings.run_id,
        # The dt_cont multipliers the tasks ran.
        dt_cont_multipliers=tuple(
            sorted({float(task.dt_cont_multiplier) for task in tasks})
        )
        or settings.dt_cont_multipliers,
        derivative_thresholds=settings.quality_derivative_thresholds,
        stage_selection=settings.stage_selection,
        method_sequence=_executed_method_sequence(outcomes),
        export_formats=settings.output_formats,
        solve_tolerance=settings.solve_tolerance,
        best_solutions_to_save=settings.best_solutions_to_save,
        search_width=settings.search_width,
        search_depth=settings.search_depth,
        # Each stage limit only for the stage it limits, when that stage ran.
        pdm_stage_pair_limit=(
            settings.pdm_stage_pair_limit
            if settings.runs_milp_pinch_design
            and HeatExchangerNetworkDesignMethod.PinchDesign in task_methods
            else None
        ),
        tdm_parent_limit=(
            settings.tdm_parent_limit
            if HeatExchangerNetworkDesignMethod.ThermalDerivative in task_methods
            else None
        ),
        stage_packing=settings.stage_packing,
        evm_n_ad_branches=settings.effective_evm_n_ad_branches,
        evm_n_rm_branches=settings.effective_evm_n_rm_branches,
        task_ids=tuple(task.task_id for task in tasks if task.task_id is not None),
        problem_id=settings.problem_id,
        workspace_variant=settings.workspace_variant,
        period_id=settings.period_id,
        design_method=settings.design_method,
        task_count_by_method=_task_count_by_method(tasks),
    )
    return HeatExchangerNetworkSynthesisResult(
        network=network,
        run_id=settings.run_id,
        task_id=accepted.task.task_id,
        problem_id=settings.problem_id,
        workspace_variant=settings.workspace_variant,
        period_id=settings.period_id,
        solver_name=settings.solver_for(accepted.task.method),
        solver_status=accepted.solver_status,
        design_method=settings.design_method,
        method=accepted.task.method,
        stage_count=network.stage_count,
        objective_values=objective_values,
        ranked_networks=ranked,
        manifest=manifest,
    )


def _warn_skipped_evolutions(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> None:
    """Warn once for each task whose evolution its failed seed skipped."""

    for outcome in outcomes:
        reason = outcome.diagnostics.get("evolution_skipped")
        if reason is None:
            continue
        warnings.warn(
            f"{_task_label(outcome.task)}: its initial model was not solved "
            f"({reason}), so its network evolution was skipped.",
            UserWarning,
            stacklevel=3,
        )


def _warn_unconverged_seeds(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> None:
    """Warn for each seeded task whose solve stopped before converging:
    demotion drops its network, so the result holds nothing evolved from
    that seed. A fixed-structure solve is kept, and its service warns."""

    # The registry is this call's own, and each message names its task, so
    # every dropped seed is shown on every run (as _warn_dropped_levels).
    shown: dict = {}
    for outcome in outcomes:
        termination = outcome.diagnostics.get("unconverged_termination")
        seed = outcome.task.seed_network_index
        # Read from the diagnostic, which demotion keeps: callers demote
        # before the result is built, so the outcome is a failure by now.
        if (
            termination is None
            or seed is None
            or (outcome.task.settings or {}).get("fixed_structure")
        ):
            continue
        derivative = (
            outcome.task.method == HeatExchangerNetworkDesignMethod.ThermalDerivative
        )
        made, key = (
            ("derived", "HENS_SOLVER_OPTIONS_TDM")
            if derivative
            else ("evolved", "HENS_SOLVER_OPTIONS_EVM")
        )
        warnings.warn_explicit(
            f"{_task_label(outcome.task)} (task {outcome.task.task_id}): its "
            "solve stopped before converging "
            f"({termination}), so the network {made} from seed {seed} was "
            f"dropped and the result holds nothing {made} from it."
            + (
                " Raise the limit (time_limit for HiGHS, max_iter or "
                f"max_wall_time for Ipopt) in {key}."
                if termination in LIMIT_TERMINATION_CONDITIONS
                else ""
            ),
            UserWarning,
            filename=__file__,
            lineno=_warn_unconverged_seeds.__code__.co_firstlineno,
            module=__name__,
            registry=shown,
        )


def _warn_stopped_at_deadline(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> None:
    """Warn once when any evolution stopped at the call's time limit
    (``diagnostics["evolution_stopped_at_deadline"]``)."""

    stopped = [
        outcome
        for outcome in outcomes
        if outcome.diagnostics.get("evolution_stopped_at_deadline")
    ]
    if stopped:
        warnings.warn(
            f"{len(stopped)} network evolution task"
            f"{'s' if len(stopped) > 1 else ''} stopped at the time limit "
            "(HENS_SITE_TIME_LIMIT) and returned the best network found so "
            "far; a longer limit may find cheaper networks.",
            UserWarning,
            stacklevel=3,
        )


def _warn_dropped_levels(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> None:
    """Warn for each outcome whose task designed a pinch side without its
    utility levels (``diagnostics["levels_dropped"]``, where).

    A task's networks share the message. Python's default filter shows a
    message once and remembers it for the life of the process, which would
    silence a second run of the same design; the record of what was shown is
    therefore this call's own, so each run shows the message once per task.
    """

    shown: dict = {}
    for outcome in outcomes:
        sides = outcome.diagnostics.get("levels_dropped")
        if not sides:
            continue
        warnings.warn_explicit(
            f"{_task_label(outcome.task)}: no design {sides} the pinch held "
            "the utility levels at their targets, so it was designed there "
            "without them, choosing levels by price. Its networks may hold "
            "some levels and not others.",
            UserWarning,
            filename=__file__,
            lineno=_warn_dropped_levels.__code__.co_firstlineno,
            module=__name__,
            registry=shown,
        )


def _executed_method_sequence(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> tuple[HeatExchangerNetworkDesignMethod, ...]:
    """Return the methods that ran, in order, without stages Couenne could not run."""
    return tuple(
        dict.fromkeys(
            outcome.task.method
            for outcome in outcomes
            if not _couenne_was_missing(outcome)
        )
    )


def _task_count_by_method(
    tasks: Sequence[HeatExchangerNetworkSynthesisTask],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in tasks:
        counts[str(task.method)] = counts.get(str(task.method), 0) + 1
    return counts


def _accepted_outcome(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> HeatExchangerNetworkSynthesisTaskOutcome:
    """Return the cheapest successful outcome, whichever method produced it.

    The result records that outcome's method. A later method usually improves
    on its parent, but a utility-only PDM network, or one whose descendants
    failed, can still be the cheapest.
    """
    candidates = [outcome for outcome in outcomes if outcome.status == "success"]
    if candidates:
        from ..reporting.ranking import outcome_ranking_key

        return min(candidates, key=outcome_ranking_key)
    detail = _failed_outcome_summary(outcomes)
    message = "heat exchanger network synthesis produced no successful task outcomes."
    if detail:
        message = f"{message} Failed task details: {detail}"
    if any(
        outcome.diagnostics.get("unconverged_termination")
        in LIMIT_TERMINATION_CONDITIONS
        for outcome in outcomes
    ):
        message = (
            f"{message} A solve stopped at a solver limit before converging: "
            "raise the limit (time_limit for HiGHS, max_iter or max_wall_time "
            "for Ipopt) in "
            "HENS_SOLVER_OPTIONS_PDM, HENS_SOLVER_OPTIONS_TDM or "
            "HENS_SOLVER_OPTIONS_EVM."
        )
    raise WorkflowContractError(message)


def demote_infeasible_outcomes(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...]:
    """Mark solver successes that fail post-solve feasibility checks as failed.

    One infeasible outcome no longer aborts the synthesis: it keeps its network
    and reasons for diagnostics, and the result is selected from the feasible
    outcomes. Selection raises only when none is left. A solve that stopped
    before converging is demoted too: it stayed a success only so downstream
    tasks could start from it, and its objective is not a converged optimum.
    """
    demoted = []
    for outcome in outcomes:
        termination = outcome.diagnostics.get("unconverged_termination")
        # A fixed-structure allocation is verified where it is solved and
        # has no downstream task: it is kept, and its service warns.
        fixed = (outcome.task.settings or {}).get("fixed_structure")
        if outcome.status == "success" and termination is not None and not fixed:
            demoted.append(
                outcome.model_copy(
                    update={
                        "status": "failed",
                        "error": f"solver stopped before converging ({termination})",
                    }
                )
            )
            continue
        failures = (
            verify_network_feasibility(outcome.network, warn_without_stream_data=False)
            if outcome.status == "success"
            else ()
        )
        if failures:
            reasons = "; ".join(failures[:3])
            outcome = outcome.model_copy(
                update={
                    "status": "failed",
                    "error": f"post-solve feasibility check failed: {reasons}",
                }
            )
        demoted.append(outcome)
    return tuple(demoted)


def _failed_outcome_summary(
    outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> str:
    method_rank = {method: rank for rank, method in enumerate(_METHOD_SEQUENCE)}
    failed = sorted(
        (outcome for outcome in outcomes if outcome.status != "success"),
        key=lambda outcome: method_rank.get(outcome.task.method, -1),
        reverse=True,
    )
    if not failed:
        return ""
    summaries = []
    for outcome in failed[:3]:
        reason = outcome.error or outcome.solver_status or "no failure reason"
        summaries.append(f"{_task_label(outcome.task)}: {reason}")
    if len(failed) > len(summaries):
        summaries.append(f"{len(failed) - len(summaries)} more failed task(s)")
    return "; ".join(summaries)


def _task_label(task) -> str:
    """How a failure names ``task``: a fixed-structure duty optimisation by
    its objective (its method stamp is the evolution method's), any other
    task by its method and dt_cont multiplier."""
    settings = task.settings or {}
    if settings.get("fixed_structure"):
        return (
            "fixed-structure duty optimisation "
            f"({settings.get('duty_objective')!r} objective)"
        )
    return f"{task.method}(dt_cont x{task.dt_cont_multiplier:g})"


def _infeasible_task_label(task) -> str:
    """How an infeasibility names ``task``: a fixed-structure duty
    optimisation by its objective, any other task by its method and id."""
    if (task.settings or {}).get("fixed_structure"):
        return _task_label(task)
    return f"{task.method}({task.task_id or 'unknown-task'})"


def _infeasible_outcome_summary(
    outcomes: Sequence[
        tuple[HeatExchangerNetworkSynthesisTaskOutcome, tuple[str, ...]]
    ],
) -> str:
    if not outcomes:
        return ""
    summaries = []
    for outcome, failures in outcomes[:3]:
        summaries.append(
            f"{_infeasible_task_label(outcome.task)} infeasible: {failures[0]}"
        )
    if len(outcomes) > len(summaries):
        summaries.append(f"{len(outcomes) - len(summaries)} more infeasible task(s)")
    return "; ".join(summaries)


__all__ = [
    "SynthesisWorkflowResult",
    "build_synthesis_result",
    "demote_infeasible_outcomes",
]
