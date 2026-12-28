"""Thermal derivative method orchestration for HEN synthesis."""

from __future__ import annotations

import math
import warnings
from typing import Sequence

from ....contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from ....domain.enums import HeatExchangerNetworkDesignMethod
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ..costing import priced_network
from ..duty_optimisation import dearer_than_recorded
from ..execution.executor import LocalSynthesisExecutor, SynthesisExecutor
from ..execution.settings import SynthesisWorkflowSettings
from ..execution.task_builders import (
    _required_stage_count,
    _successful_method,
    is_pdm_variant_outcome,
    is_utility_only_outcome,
    required_topology_restrictions_from_outcome,
)
from ..heat_pump_cost import network_with_component_electricity
from ..reporting.ranking import SITE_TOTAL_ANNUAL_COST
from ..results.assembly import SynthesisWorkflowResult
from ..solver.arrays import (
    named_streams,
    nominal_approach_temperature,
    problem_to_solver_arrays,
)
from ._seed_data import other_stream_data
from ._stage import (
    build_seeded_quality_tasks,
    run_single_method_workflow,
    run_stage,
    with_default_utilities,
)


def _execute_thermal_derivative_method_workflow(
    problem,
    settings: SynthesisWorkflowSettings,
    seed_networks: Sequence[HeatExchangerNetwork],
    *,
    executor: SynthesisExecutor | None = None,
) -> SynthesisWorkflowResult:
    """Execute only the seeded TDM method and collect validated method outputs."""
    return run_single_method_workflow(
        settings,
        HeatExchangerNetworkDesignMethod.ThermalDerivative,
        lambda method_settings: execute_seeded_thermal_derivative_method_stage(
            problem=problem,
            settings=method_settings,
            seed_networks=seed_networks,
            executor=executor,
        ),
    )


def execute_thermal_derivative_method_stage(
    problem,
    settings: SynthesisWorkflowSettings,
    pdm_outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
    *,
    parent_outcomes: dict[str, HeatExchangerNetworkSynthesisTaskOutcome],
    executor: SynthesisExecutor | None = None,
):
    """Build and execute one TDM stage from PDM parent outcomes."""
    return run_stage(
        build_thermal_derivative_method_tasks(settings, pdm_outcomes),
        problem=problem,
        settings=settings,
        executor=executor,
        default_executor=LocalSynthesisExecutor,
        parent_outcomes=parent_outcomes,
    )


def execute_seeded_thermal_derivative_method_stage(
    problem,
    settings: SynthesisWorkflowSettings,
    seed_networks: Sequence[HeatExchangerNetwork],
    *,
    executor: SynthesisExecutor | None = None,
):
    """Build and execute one standalone seeded TDM stage.

    The step minimises hot utility, not total annual cost, so each seed is
    ranked alongside its networks: under the usual ranking (cheapest first)
    what the step returns is never dearer than what it started from (review
    finding 29).
    """
    tasks, outcomes = run_stage(
        with_default_utilities(
            build_seeded_thermal_derivative_method_tasks(settings, seed_networks),
            seed_networks,
            problem,
        ),
        problem=problem,
        settings=settings,
        executor=executor,
        default_executor=LocalSynthesisExecutor,
    )
    return tasks, (*outcomes, *_seed_outcomes(tasks, seed_networks, problem))


def _seed_outcomes(
    tasks: Sequence[HeatExchangerNetworkSynthesisTask],
    seed_networks: Sequence[HeatExchangerNetwork],
    problem,
) -> tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...]:
    """Each priced seed as an outcome of the task run for it, at the call's
    costing.

    A seed is priced by the network costing law at this call's prices,
    operating time and capital costs, as its rivals are: it was ranked at
    the cost it was designed at, so a 1,000 h/y seed won a 4,000 h/y call
    (review finding 41). A site seed, ranked by its site utility
    accounting, keeps its recorded cost with a warning. A seed whose task
    was dropped as a duplicate of an earlier seed's takes the first task
    run. The seed takes its task's run and task ids, as a result's networks
    do; its method stays its own. A seed designed for another case is not
    ranked, with a warning: its cost is that case's, and its matches have
    their task.
    """
    if not tasks:
        return ()
    run_for = {task.seed_network_index: task for task in reversed(tasks)}
    arrays = None
    outcomes = []
    for index, network in enumerate(seed_networks):
        if network.total_annual_cost is None:
            continue
        config = problem.master_zone.config
        if arrays is None:
            arrays = problem_to_solver_arrays(
                problem,
                nominal_approach_temperature(config, 1.0),
                keep=named_streams(*seed_networks),
            )
        network = _under_the_cases_period(network, arrays)
        foreign = _of_another_case(network, arrays, problem.master_zone)
        if foreign is not None:
            step = tasks[0].method.removesuffix("_method").replace("_", " ")
            warnings.warn(
                f"seed network {index + 1} ({network.task_id or 'no task id'}) is "
                f"not a design of this problem: {foreign}. This {step} starts "
                "from its matches alone and does not rank it.",
                UserWarning,
                stacklevel=2,
            )
            continue
        # Its rivals get the process components' electricity after they are
        # ranked (the design accessor adds it to every network), so the seed
        # is ranked without the electricity it records.
        network = network_with_component_electricity(
            network, work=0.0, electricity_cost=0.0
        )
        if SITE_TOTAL_ANNUAL_COST in network.summary_metrics:
            step = tasks[0].method.removesuffix("_method").replace("_", " ")
            warnings.warn(
                f"a site network seeds this {step} at the site cost "
                "it was designed at: its site utility accounting is not priced "
                "again at this call's costing.",
                UserWarning,
                stacklevel=2,
            )
        else:
            network = priced_network(network, arrays, config.costing)
        cost = network.total_annual_cost
        task = run_for.get(index, tasks[0])
        outcomes.append(
            HeatExchangerNetworkSynthesisTaskOutcome(
                task=task,
                status="success",
                network=network.model_copy(
                    update={"run_id": task.run_id, "task_id": task.task_id}
                ),
                objective_value=float(cost),
                solver_status="seed",
            )
        )
    return tuple(outcomes)


def _under_the_cases_period(network: HeatExchangerNetwork, arrays):
    """``network`` of one period under the id a case of one period gives its
    own ("0", or a name): between the two the id says nothing."""
    ids = tuple(arrays.axis_maps["periods"])
    if len(ids) != 1 or len(network.period_ids) != 1 or network.period_ids == ids:
        return network
    (period_id,) = ids
    exchangers = tuple(
        exchanger.model_copy(
            update={
                "period_states": tuple(
                    state.model_copy(update={"period_id": period_id})
                    for state in exchanger.period_states
                ),
                "segment_area_contributions": tuple(
                    piece.model_copy(update={"period": period_id})
                    for piece in exchanger.segment_area_contributions
                ),
            }
        )
        for exchanger in network.exchangers
    )
    return network.model_copy(update={"exchangers": exchangers})


def _of_another_case(network: HeatExchangerNetwork, arrays, zone) -> str | None:
    """Why ``network`` is no design of ``zone``, whose solver arrays are
    ``arrays``; else ``None``.

    Its duties bring every stream of the case to its target in every period
    unless it was designed at other loads or for one period, and it names
    only the case's streams and utilities.
    """
    periods = tuple(arrays.axis_maps["periods"])
    if set(network.period_ids) != set(periods):
        own, theirs = (
            ", ".join(map(repr, ids)) for ids in (network.period_ids, periods)
        )
        return f"it was designed for period {own}, and this problem has {theirs}"
    try:
        # Any duties of the case cost less than infinity.
        if dearer_than_recorded(math.inf, network, arrays):
            return other_stream_data(network, arrays, zone)
    except ValueError as exc:
        return str(exc).rstrip(".")
    return "its duties do not bring every stream to its target in every period"


def build_thermal_derivative_method_tasks(
    settings: SynthesisWorkflowSettings,
    pdm_outcomes: Sequence[HeatExchangerNetworkSynthesisTaskOutcome],
) -> tuple[HeatExchangerNetworkSynthesisTask, ...]:
    """Fan successful PDM topologies out over derivative thresholds.

    Each distinct threshold gives one task per parent. With
    ``tdm_parent_limit`` set, only that many parents are refined, the
    cheapest by objective value first (one without a value last).
    """
    parents = [
        outcome
        for outcome in pdm_outcomes
        if _successful_method(outcome, HeatExchangerNetworkDesignMethod.PinchDesign)
        # utility-only: a final candidate, nothing to refine; extra PDM
        # networks seed evolution directly
        and not is_utility_only_outcome(outcome)
        and not is_pdm_variant_outcome(outcome)
    ]
    if settings.tdm_parent_limit is not None:
        parents = sorted(parents, key=_objective_or_inf)[
            : max(1, int(settings.tdm_parent_limit))
        ]
    tasks: list[HeatExchangerNetworkSynthesisTask] = []
    for outcome in parents:
        restrictions = required_topology_restrictions_from_outcome(
            outcome,
            HeatExchangerNetworkDesignMethod.ThermalDerivative,
        )
        stage_count = _required_stage_count(
            outcome, HeatExchangerNetworkDesignMethod.ThermalDerivative
        )
        for derivative_threshold in settings.quality_derivative_thresholds:
            tasks.append(
                HeatExchangerNetworkSynthesisTask(
                    run_id=settings.run_id,
                    method=HeatExchangerNetworkDesignMethod.ThermalDerivative,
                    dt_cont_multiplier=outcome.task.dt_cont_multiplier,
                    derivative_threshold=derivative_threshold,
                    stage_count=stage_count,
                    problem_id=settings.problem_id,
                    workspace_variant=settings.workspace_variant,
                    period_id=settings.period_id,
                    parent_task_id=outcome.task.task_id,
                    topology_restrictions=restrictions,
                )
            )
    return tuple(tasks)


def _objective_or_inf(outcome: HeatExchangerNetworkSynthesisTaskOutcome) -> float:
    value = outcome.objective_value
    return float("inf") if value is None else float(value)


def build_seeded_thermal_derivative_method_tasks(
    settings: SynthesisWorkflowSettings,
    seed_networks: Sequence[HeatExchangerNetwork],
) -> tuple[HeatExchangerNetworkSynthesisTask, ...]:
    """Standalone TDM tasks from seed topologies, one per distinct threshold."""
    return build_seeded_quality_tasks(
        settings,
        seed_networks,
        method=HeatExchangerNetworkDesignMethod.ThermalDerivative,
        derivative_thresholds=lambda _network: settings.quality_derivative_thresholds,
        distinct_thresholds=True,
    )


__all__ = [
    "_execute_thermal_derivative_method_workflow",
    "build_seeded_thermal_derivative_method_tasks",
    "build_thermal_derivative_method_tasks",
    "execute_seeded_thermal_derivative_method_stage",
    "execute_thermal_derivative_method_stage",
]
