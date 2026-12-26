"""The design view of a HEN synthesis result as plain data."""

from __future__ import annotations

from ...analysis.heat_exchanger_networks.reporting.accounts import (
    machine_heat_recovery,
    network_units,
    ranking_entry,
)
from ...analysis.heat_exchanger_networks.reporting.emissions import (
    NetworkEmissions,
    site_balance_of,
)
from ...analysis.heat_exchanger_networks.results.selection import (
    network_for_rank,
    ranked_networks,
)
from ...contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from ...contracts.synthesis.view import (
    HeatExchangerNetworkMachine,
    HeatExchangerNetworkRankingRow,
    HeatExchangerNetworkUtilityDuty,
    HeatExchangerNetworkView,
)
from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger_network import HeatExchangerNetwork
from .layout import build_grid_layout


def build_network_view(
    result: HeatExchangerNetworkSynthesisResult,
    *,
    rank: int = 1,
    period_id: str | None = None,
    emissions: NetworkEmissions | None = None,
) -> HeatExchangerNetworkView:
    """Return the ranking, one ranked network's totals, duties and grid,
    with each network's utility emissions (t/y) when ``emissions`` gives
    the problem's factors."""
    network = network_for_rank(result, rank)
    resolved_period_id = network.resolve_period_id(period_id)
    recovery, hot, cold = _totals(network, resolved_period_id)
    on_machines = machine_heat_recovery(network, resolved_period_id)
    return HeatExchangerNetworkView(
        rank=rank,
        period_id=resolved_period_id,
        ranking=tuple(
            _ranking_row(index, outcome, resolved_period_id, emissions)
            for index, outcome in enumerate(ranked_networks(result), start=1)
        ),
        total_heat_recovery=recovery,
        process_heat_recovery=None if on_machines is None else recovery - on_machines,
        machine_heat_recovery=on_machines,
        total_hot_utility=hot,
        total_cold_utility=cold,
        gross_hot_utility=_duty(
            network, HeatExchangerKind.HOT_UTILITY, resolved_period_id
        ),
        gross_cold_utility=_duty(
            network, HeatExchangerKind.COLD_UTILITY, resolved_period_id
        ),
        utility_emissions=None if emissions is None else emissions.of(network),
        unit_count=network_units(network),
        utility_duties=_utility_duties(network, resolved_period_id),
        heat_pumps=tuple(
            HeatExchangerNetworkMachine(
                **{
                    name: getattr(machine, name)
                    for name in HeatExchangerNetworkMachine.model_fields
                }
            )
            for machine in network.heat_pumps
        ),
        grid=build_grid_layout(network, period_id=resolved_period_id),
    )


def _ranking_row(rank, outcome, period_id, emissions) -> HeatExchangerNetworkRankingRow:
    network = outcome.network
    recovery, hot, cold = _totals(network, network.resolve_period_id(period_id))
    return HeatExchangerNetworkRankingRow(
        **ranking_entry(rank, outcome, emissions),
        status=str(outcome.status),
        objective_value=outcome.objective_value,
        total_heat_recovery=recovery,
        total_hot_utility=hot,
        total_cold_utility=cold,
    )


def _duty(
    network: HeatExchangerNetwork, kind: HeatExchangerKind, period_id: str | None
) -> float:
    """The duty (kW) of the exchangers of ``kind`` in one period."""
    return float(network.total_duty(kind=kind, period_id=period_id))


def _totals(
    network: HeatExchangerNetwork, period_id: str | None
) -> tuple[float, float, float]:
    """The recovery and the hot and cold utility (kW) of a network in one
    period, net of the steam a site raises itself, as the design's totals."""
    recovery, hot, cold = (
        _duty(network, kind, period_id)
        for kind in (
            HeatExchangerKind.RECOVERY,
            HeatExchangerKind.HOT_UTILITY,
            HeatExchangerKind.COLD_UTILITY,
        )
    )
    balance = site_balance_of(network)
    if balance is not None:
        index = network.period_ids.index(period_id)
        hot = float(balance.hot_utility[index])
        cold = float(balance.cold_utility[index])
    return recovery, hot, cold


def _utility_duties(
    network: HeatExchangerNetwork, period_id: str | None
) -> tuple[HeatExchangerNetworkUtilityDuty, ...]:
    duties: dict[tuple[str, str], float] = {}
    for kind, side in (
        (HeatExchangerKind.HOT_UTILITY, "hot"),
        (HeatExchangerKind.COLD_UTILITY, "cold"),
    ):
        for exchanger in network.exchangers:
            if exchanger.kind is not kind:
                continue
            name = exchanger.source_stream if side == "hot" else exchanger.sink_stream
            state = exchanger.state(period_id)
            duties.setdefault((name, side), 0.0)
            if state.active:
                duties[(name, side)] += float(state.duty)
    return tuple(
        HeatExchangerNetworkUtilityDuty(name=name, side=side, duty=duty)
        for (name, side), duty in duties.items()
    )


__all__ = ["build_network_view"]
