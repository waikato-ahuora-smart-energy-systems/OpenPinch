"""The CO2 a synthesised network's utilities emit over the year."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def site_balance_of(network) -> Any:
    """``network``'s site utility balance (``UtilitySystemBalance``), or None.

    A network reloaded from JSON holds it as a dict.
    """
    from ....contracts.synthesis.site import UtilitySystemBalance

    balance = (getattr(network, "source_metadata", None) or {}).get(
        "site_utility_balance"
    )
    if balance is None or isinstance(balance, UtilitySystemBalance):
        return balance
    return UtilitySystemBalance.model_validate(balance)


@dataclass(frozen=True)
class NetworkEmissions:
    """What a network's emissions need: each utility's accounted emission
    factor (kg/kWh) in each period, by its network name ("Hot
    Utility.HPS"), the heat pumps' electricity factor, the year's operating
    hours and each period's share of the year by period id (equal shares
    when not given)."""

    emission_factors: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    electricity_emission_factor: float = 0.0
    annual_op_time: float = 0.0
    period_weights: Mapping[str, float] = field(default_factory=dict)
    # In a sweep of placed levels, the inputs of the other counts' networks
    # by level count (0: the case's given levels), as counts share names.
    by_level_count: Mapping[int, "NetworkEmissions"] = field(default_factory=dict)

    @classmethod
    def of_zone(cls, zone, *, costing=None) -> "NetworkEmissions":
        """A zone's network emission inputs: each of its utilities'
        accounted factor in each period, by identity, with the electricity
        factor and operating hours of ``costing`` (the zone's when ``None``)
        and each period's weight."""
        from ...targeting.utilities import accounted_emission_factor

        period_ids = dict(getattr(zone, "period_ids", None) or {"0": 0})
        if costing is None:
            costing = zone.config.costing
        return cls(
            emission_factors={
                identity: tuple(
                    accounted_emission_factor(utility, n)
                    for n in range(len(period_ids))
                )
                for collection in (zone.hot_utilities, zone.cold_utilities)
                for identity, utility in collection.items()
            },
            electricity_emission_factor=float(costing.ele_emission_factor),
            annual_op_time=float(costing.annual_op_time),
            period_weights={
                period: float(zone.weights[index])
                for period, index in period_ids.items()
            },
        )

    def of(self, network) -> float:
        """``network``'s utility emissions (t/y): each utility exchanger's
        duty at its utility's factor, each period at its share of the year,
        and each heat pump's work at the electricity factor and its heat to
        air at the ambient rejector's (``rejected_heat_emission_factor``),
        over the operating hours. A site network (one holding a site balance)
        counts instead what it imports into each level at the level's hot
        utility factor and what it dumps at its cold utility factor, as it
        is costed: steam it raises and reuses or lets down counts nothing."""
        from ....domain.enums import HeatExchangerKind
        from ..site.levels import COLD_PREFIX, HOT_PREFIX, level_utility

        if self.by_level_count:
            count = network.summary_metrics.get("utility_level_count", 0)
            own = self.by_level_count.get(count)
            if own is not None:
                return own.of(network)
        factors_by_name = self.emission_factors
        periods = list(self.period_weights) or ["0"]
        total = float(sum(self.period_weights.values())) or 1.0
        share = {
            period: self.period_weights.get(period, 1.0) / total for period in periods
        }
        utility_ends = {
            HeatExchangerKind.HOT_UTILITY: "source_stream",
            HeatExchangerKind.COLD_UTILITY: "sink_stream",
        }
        kg_per_hour = 0.0
        balance = site_balance_of(network)
        if balance is not None:
            # A site network emits for what it buys into each level and
            # dumps from it, net of steam it raises and reuses or lets down:
            # the basis it is costed on (``site/levels.py:priced_by_site_balance``).
            for row in balance.balances:
                period = (
                    periods[row.period_idx] if row.period_idx < len(periods) else None
                )
                for prefix, flow in (
                    (HOT_PREFIX, row.imported),
                    (COLD_PREFIX, row.dump),
                ):
                    utility = level_utility(row.level, prefix, factors_by_name)
                    factors = factors_by_name.get(utility, ())
                    n = min(row.period_idx, len(factors) - 1)
                    factor = factors[n] if factors else 0.0
                    kg_per_hour += share.get(period, 1.0) * factor * flow
        for exchanger in network.exchangers if balance is None else ():
            end = utility_ends.get(exchanger.kind)
            if end is None:
                continue
            factors = factors_by_name.get(getattr(exchanger, end), ())
            for state in exchanger.period_states:
                n = periods.index(state.period_id) if state.period_id in periods else 0
                factor = factors[min(n, len(factors) - 1)] if factors else 0.0
                kg_per_hour += share.get(state.period_id, 1.0) * factor * state.duty
        for machine in network.heat_pumps:
            work = float(getattr(machine, "work", 0.0) or 0.0)
            kg_per_hour += self.electricity_emission_factor * work
            kg_per_hour += machine.rejected_heat_emission_factor * machine.rejected_heat
        component_work = float(getattr(network, "process_component_work", 0.0))
        kg_per_hour += self.electricity_emission_factor * component_work
        return kg_per_hour * self.annual_op_time / 1000.0


__all__ = ["NetworkEmissions", "site_balance_of"]
