"""Shared stage runner and seeded-task builder for HEN method orchestration."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Callable, Sequence

from ....contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from ....domain.enums import HeatExchangerKind, HeatExchangerNetworkDesignMethod
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ..execution.executor import SynthesisExecutor
from ..execution.settings import SynthesisWorkflowSettings
from ..execution.task_builders import (
    dt_cont_multiplier_from_network,
    topology_restrictions_from_network,
)
from ..reporting.ranking import held_utility_levels
from ..results.assembly import (
    SynthesisWorkflowResult,
    build_synthesis_result,
    demote_infeasible_outcomes,
)
from ..results.record import admit
from ..solver.arrays import chiller_duties_of, default_duties_of
from .topology import (
    canonical_stage_count,
    canonical_topology_restrictions,
    site_stages,
    topology_restriction_signature,
)

StageResult = tuple[
    tuple[HeatExchangerNetworkSynthesisTask, ...],
    tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...],
]


def run_stage(
    tasks: tuple[HeatExchangerNetworkSynthesisTask, ...],
    *,
    problem,
    settings: SynthesisWorkflowSettings,
    executor: SynthesisExecutor | None,
    default_executor: Callable[[], SynthesisExecutor],
    parent_outcomes: dict[str, HeatExchangerNetworkSynthesisTaskOutcome] | None = None,
) -> StageResult:
    """Execute one built task stage, creating the default executor if needed.

    ``default_executor`` is passed by each method module (its own
    ``LocalSynthesisExecutor`` name) so the default stays patchable per module.
    """

    if executor is None:
        executor = default_executor()
    outcomes = executor.execute(
        tasks,
        problem=problem,
        parent_outcomes={} if parent_outcomes is None else parent_outcomes,
        max_parallel=settings.max_parallel,
    )
    if not getattr(executor, "admits_outcomes", False):
        # An executor that does not offer its outcomes as it solves them
        # has them offered here, once the stage is done.
        for outcome in outcomes:
            admit(outcome)
    # The executor can add outcomes for tasks it derived, such as the extra
    # networks of a pinch design task.
    task_ids = {task.task_id for task in tasks}
    return tasks + tuple(
        outcome.task for outcome in outcomes if outcome.task.task_id not in task_ids
    ), outcomes


def run_single_method_workflow(
    settings: SynthesisWorkflowSettings,
    method: HeatExchangerNetworkDesignMethod,
    run_method_stage: Callable[[SynthesisWorkflowSettings], StageResult],
) -> SynthesisWorkflowResult:
    """Run one method stage with method-only settings and assemble the result."""

    method_settings = replace(
        settings,
        method_sequence=(method,),
        design_method=method,
    )
    start = perf_counter()
    tasks, outcomes = run_method_stage(method_settings)
    outcomes = demote_infeasible_outcomes(outcomes)
    return SynthesisWorkflowResult(
        tasks=tasks,
        outcomes=outcomes,
        accepted_result=build_synthesis_result(method_settings, tasks, outcomes),
        total_run_time=perf_counter() - start,
    )


def with_default_utilities(
    tasks: Sequence[HeatExchangerNetworkSynthesisTask],
    seed_networks: Sequence[HeatExchangerNetwork],
    problem,
) -> tuple[HeatExchangerNetworkSynthesisTask, ...]:
    """Seeded ``tasks``, each told what its seed takes from the default
    utilities (the setting ``default_utilities``: kW per period on each
    stream).

    A task offers a default beside the given utilities where its own target
    puts duty on it. A seed may run on one its target does not need: a site
    network on the default one of its processes takes. It may keep that duty,
    and its chillers' beside a cooler with a limit (the setting ``chillers``).
    """

    def told(task):
        network = seed_networks[task.seed_network_index]
        chilled = chiller_duties_of(problem, network)
        if chilled:
            task = task.model_copy(
                update={"settings": task.settings | {"chillers": chilled}}
            )
        used = default_duties_of(problem, network)
        if not used:
            return task
        update = {"settings": task.settings | {"default_utilities": used}}
        if "site_processes" not in task.settings:
            # As a site seed's task has: a given utility serves a stream
            # before the default between two stages only.
            restrictions, stage_count = site_stages(
                network,
                topology_restrictions_from_network(
                    network, downstream_method=task.method
                ),
            )
            wide = task.method != HeatExchangerNetworkDesignMethod.ThermalDerivative
            update["topology_restrictions"], update["stage_count"] = (
                _with_empty_end_stages(restrictions, stage_count)
                if wide or stage_count <= _SMALL_NETWORK_STAGES
                else _with_room_beside_defaults(
                    restrictions, stage_count, network, used
                )
            )
        return task.model_copy(update=update)

    return tuple(told(task) for task in tasks)


# A thermal derivative step on a network of up to this many stages solves in
# seconds with two stages more. A larger one can run to TDM_TIME_LIMIT on them
# and return its seed.
_SMALL_NETWORK_STAGES = 3


def _with_room_beside_defaults(
    restrictions, stage_count: int, network, used
) -> tuple[tuple, int]:
    """``restrictions`` with an empty stage after the last match of each
    stream that ``network`` gives a default utility (``used``) and no other.

    A cold stream runs to the first stage and a hot one to the last, so that
    is one stage more at either end at most.
    """

    given = {
        stream
        for e in network.exchangers
        if e.kind is not HeatExchangerKind.RECOVERY
        and not {e.source_stream, e.sink_stream} & used.keys()
        for stream in (e.source_stream, e.sink_stream)
    }
    alone = {stream for by_stream in used.values() for stream in by_stream} - given
    before = any(r.stage == 1 and r.sink_stream in alone for r in restrictions)
    after = any(
        r.stage == stage_count and r.source_stream in alone for r in restrictions
    )
    return (
        tuple(
            r.model_copy(update={"stage": r.stage + int(before)}) for r in restrictions
        ),
        stage_count + before + after,
    )


def _with_empty_end_stages(restrictions, stage_count: int) -> tuple[tuple, int]:
    """``restrictions`` moved one stage on, with an empty stage at each end.

    Staged heaters and coolers sit between stages only, so this leaves room
    for a cooler before the first recovery stage (steam raised from a hot
    stream's hottest part) and a heater after the last.
    """

    return (
        tuple(r.model_copy(update={"stage": r.stage + 1}) for r in restrictions),
        stage_count + 2,
    )


def build_seeded_quality_tasks(
    settings: SynthesisWorkflowSettings,
    seed_networks: Sequence[HeatExchangerNetwork],
    *,
    method: HeatExchangerNetworkDesignMethod,
    derivative_thresholds: Callable[[HeatExchangerNetwork], Sequence[float | None]],
    distinct_thresholds: bool,
) -> tuple[HeatExchangerNetworkSynthesisTask, ...]:
    """Build canonical, de-duplicated seeded tasks for quality tiers above 1.

    Tasks are de-duplicated on dt_cont multiplier and canonical topology,
    plus the derivative threshold when ``distinct_thresholds`` is true.
    """

    tasks: list[HeatExchangerNetworkSynthesisTask] = []
    seen: set[tuple] = set()
    for seed_index, network in enumerate(seed_networks):
        restrictions = topology_restrictions_from_network(
            network,
            downstream_method=method,
        )
        # A site seed records each process's levels; its tasks hold them as
        # HENS_SITE_LEVEL_HOLDS says (not at all when relaxed).
        site_processes = network.source_metadata.get("site_processes")
        if site_processes is None:
            restrictions = canonical_topology_restrictions(restrictions)
            stage_count = canonical_stage_count(restrictions)
        else:
            restrictions, stage_count = site_stages(network, restrictions)
        dt_cont_multiplier = dt_cont_multiplier_from_network(network, settings)
        signature = topology_restriction_signature(restrictions)
        if site_processes is not None:
            restrictions, stage_count = _with_empty_end_stages(
                restrictions, stage_count
            )
        task_settings = {
            name: network.source_metadata[name]
            for name in ("site_processes", "site_loads")
            if network.source_metadata.get(name) is not None
        }
        # A seed that records utility level targets passes them on, with the
        # part of them it holds: its tasks have no parent task to take
        # either from (``HENS_EVOLUTION_LEVEL_HOLDS``).
        level_targets = network.source_metadata.get("utility_level_targets")
        if level_targets and site_processes is None:
            task_settings = task_settings | {
                "utility_level_targets": level_targets,
                "held_utility_levels": held_utility_levels(network),
            }
        for derivative_threshold in derivative_thresholds(network):
            key = (
                (dt_cont_multiplier, derivative_threshold, signature)
                if distinct_thresholds
                else (dt_cont_multiplier, signature)
            ) + (repr(site_processes),)
            if key in seen:
                continue
            seen.add(key)
            tasks.append(
                HeatExchangerNetworkSynthesisTask(
                    run_id=settings.run_id,
                    method=method,
                    dt_cont_multiplier=dt_cont_multiplier,
                    derivative_threshold=derivative_threshold,
                    stage_count=stage_count,
                    problem_id=settings.problem_id,
                    workspace_variant=settings.workspace_variant,
                    period_id=settings.period_id,
                    seed_network_index=seed_index,
                    topology_restrictions=restrictions,
                    settings=task_settings,
                )
            )
    return tuple(tasks)
