"""Ranking helpers for heat exchanger network synthesis outcomes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ..targeting.topology import StageNode, canonical_stage_indices
from .verification import is_network_feasible

if TYPE_CHECKING:
    from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from ....contracts.synthesis.task import HeatExchangerNetworkSynthesisTaskOutcome


def rank_unique_network_outcomes(
    result: "HeatExchangerNetworkSynthesisResult",
    *,
    limit: int | None = None,
) -> tuple["HeatExchangerNetworkSynthesisTaskOutcome", ...]:
    """Return ranked successful outcomes with duplicate structures removed."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1 when supplied")

    unique_outcomes: list[HeatExchangerNetworkSynthesisTaskOutcome] = []
    seen_structures: set[tuple[tuple[Any, ...], ...]] = set()
    for outcome in _ranked_candidate_outcomes(result):
        structure = network_structure_signature(outcome.network)
        if structure in seen_structures:
            continue
        seen_structures.add(structure)
        unique_outcomes.append(outcome)
        if limit is not None and len(unique_outcomes) >= limit:
            break

    return tuple(unique_outcomes)


def network_structure_signature(
    network: HeatExchangerNetwork,
) -> tuple[tuple[Any, ...], ...]:
    """Return the stable topology signature used by grid-diagram plotting.

    Recovery matches and staged heaters and coolers are numbered by
    ``canonical_stage_indices``: a staged heater at stage ``s`` sits on its
    cold stream at the boundary before stage ``s``, a staged cooler at
    stage ``s`` on its hot stream at the boundary after it. The signature
    therefore follows each stream's order of exchangers, however stages
    were numbered. A stream-end heater or cooler keeps stage ``None``.
    """
    placed: list[tuple[tuple[str, str, str], StageNode]] = []
    for exchanger in network.exchangers:
        if exchanger.stage is None or not any(
            state.active for state in exchanger.period_states
        ):
            continue
        kind = exchanger.kind.value
        link = (kind, exchanger.source_stream, exchanger.sink_stream)
        stage = int(exchanger.stage)
        if kind == "recovery" and exchanger.match_allowed:
            streams = {("hot", link[1]), ("cold", link[2])}
            node = StageNode(frozenset(streams), stage, (0, *link[1:]))
        elif kind == "hot_utility":
            node = StageNode(
                frozenset({("cold", link[2])}), stage - 0.5, (1, *link[1:])
            )
        elif kind == "cold_utility":
            node = StageNode(frozenset({("hot", link[1])}), stage + 0.5, (2, *link[1:]))
        else:
            continue
        placed.append((link, node))

    stages = canonical_stage_indices([node for _, node in placed])
    links = [(*link, stage) for (link, _), stage in zip(placed, stages, strict=True)]
    links.extend(
        (exchanger.kind.value, exchanger.source_stream, exchanger.sink_stream, None)
        for exchanger in network.exchangers
        if exchanger.stage is None
        and exchanger.kind.value in ("hot_utility", "cold_utility")
        and any(state.active for state in exchanger.period_states)
    )
    # An end heater (stage None) sorts before a staged one on the same pair.
    return tuple(sorted(links, key=lambda link: (*link[:3], _stage_order(link[3]))))


def _stage_order(stage) -> int:
    return -1 if stage is None else int(stage)


# A utility's duty within this fraction of its level target (or this many
# kW of a small one) holds the level: the heuristic counts a load within
# 0.1% as met.
LEVEL_TOLERANCE = 1e-3


def holds_utility_levels(network: HeatExchangerNetwork) -> bool:
    """Whether each utility's duty meets its level target in every period.

    The targets are ``source_metadata["utility_level_targets"]`` (utility
    name to per-period kW), recorded by a design that holds the levels and
    by the tasks built on it. A network without them holds no level to miss.
    """
    targets = (network.source_metadata or {}).get("utility_level_targets") or {}
    return len(held_utility_levels(network)) == len(targets)


def held_utility_levels(network: HeatExchangerNetwork) -> dict[str, list[float]]:
    """The level targets of ``network`` that it holds: each utility whose
    duty meets its target in every period, with that target.

    A design that dropped the levels on one side of the pinch still records
    every target, so that it does not rank as a holder; this gives the part
    it does hold, which is what a later step can be asked to keep.
    """
    targets = (network.source_metadata or {}).get("utility_level_targets")
    if not targets:
        return {}
    duties: dict[str, dict[int, float]] = {}
    for exchanger in network.exchangers:
        if exchanger.kind.value == "hot_utility":
            name = exchanger.source_stream
        elif exchanger.kind.value == "cold_utility":
            name = exchanger.sink_stream
        else:
            continue
        for state in exchanger.period_states:
            by_period = duties.setdefault(name, {})
            by_period[state.period_idx] = by_period.get(state.period_idx, 0.0) + (
                float(state.duty) if state.active else 0.0
            )

    def met(name: str, by_period) -> bool:
        return all(
            abs(duties.get(name, {}).get(period, 0.0) - float(target))
            <= LEVEL_TOLERANCE * max(1.0, abs(target))
            for period, target in enumerate(by_period)
        )

    return {
        name: [float(target) for target in by_period]
        for name, by_period in targets.items()
        if met(name, by_period)
    }


# A site network's total annual cost with site utility accounting
# (``../models/_stagewise/site_utilities.py``): the site pays only for its
# net utility use.
SITE_TOTAL_ANNUAL_COST = "site_total_annual_cost"
# A heat pump network's value on HPR_OBJECTIVE, which it ranks on; and the
# mark of a network without a heat pump that ranks after the heat pump ones.
HEAT_PUMP_OBJECTIVE = "heat_pump_objective"
RANKED_AFTER_HEAT_PUMPS = "ranked_after_heat_pumps"


def without_heat_pump_ranking(network: HeatExchangerNetwork) -> HeatExchangerNetwork:
    """``network`` without what a heat pump design ranked it on, which means
    nothing beside the networks of another call."""
    metrics = {
        name: value
        for name, value in network.summary_metrics.items()
        if name != RANKED_AFTER_HEAT_PUMPS and not name.startswith(HEAT_PUMP_OBJECTIVE)
    }
    return network.model_copy(update={"summary_metrics": metrics})


def ranking_cost(network: HeatExchangerNetwork | None, fallback):
    """The cost a network ranks by: its site total annual cost when it has
    one, else ``fallback`` (its total annual cost or objective)."""
    value = (network.summary_metrics if network is not None else {}).get(
        SITE_TOTAL_ANNUAL_COST
    )
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return fallback


def outcome_ranking_key(
    outcome: "HeatExchangerNetworkSynthesisTaskOutcome",
) -> tuple[int, float, float, str]:
    """Return the one key used both to accept and to rank outcomes.

    Lowest objective (a site network's site total annual cost,
    ``ranking_cost``) first, whether or not the network holds its utility
    levels (``holds_utility_levels`` is reported, not ranked on); ties go to
    the task id, so the choice never depends on the order in which tasks
    finished. A heat pump network a design ranks on ``HPR_OBJECTIVE``
    ranks on that value (``HEAT_PUMP_OBJECTIVE``) to nine significant
    digits, ties going to the lower cost first: networks around the same
    machine score alike but for their solves' last digits. A network the
    design marks ``RANKED_AFTER_HEAT_PUMPS`` (one without a heat pump) ranks
    after every other.
    """
    network = getattr(outcome, "network", None)
    metrics = network.summary_metrics if network is not None else {}
    cost = ranking_cost(network, outcome.objective_value)
    cost = float("inf") if cost is None else float(cost)
    score = metrics.get(HEAT_PUMP_OBJECTIVE)
    return (
        1 if metrics.get(RANKED_AFTER_HEAT_PUMPS) else 0,
        cost if score is None else float(f"{score:.9g}"),
        cost,
        outcome.task.task_id or "",
    )


def _ranked_candidate_outcomes(
    result: "HeatExchangerNetworkSynthesisResult",
) -> tuple["HeatExchangerNetworkSynthesisTaskOutcome", ...]:
    candidates = [
        outcome
        for outcome in result.ranked_networks
        if outcome.status == "success"
        and outcome.network is not None
        and outcome.objective_value is not None
        and is_network_feasible(outcome.network)
    ]
    return tuple(sorted(candidates, key=outcome_ranking_key))


__all__ = [
    "HEAT_PUMP_OBJECTIVE",
    "LEVEL_TOLERANCE",
    "RANKED_AFTER_HEAT_PUMPS",
    "held_utility_levels",
    "holds_utility_levels",
    "without_heat_pump_ranking",
    "network_structure_signature",
    "SITE_TOTAL_ANNUAL_COST",
    "outcome_ranking_key",
    "ranking_cost",
    "rank_unique_network_outcomes",
]
