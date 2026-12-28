"""The site utility balance inside a site network's stage-wise model.

A site task's model sums each level's heater duties (use) and cooler duties
(generation) per period, closes every level with imports, letdowns and
dumps (``../../site/utility_system.py:add_site_balance``), and costs those
instead of each heater and cooler at its own price: the site pays only for
its net utility use. Reporting and verification read the solved balance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .....contracts.synthesis.site import SiteUtilityLevels, UtilitySystemBalance
from .....domain.heat_exchanger_network import HeatExchangerNetwork
from ...site.utility_system import (
    add_site_balance,
    balance_of_loads,
    period_cost,
    solved_balance,
)

# A level's solved balance may miss closing by this much (relative to its
# largest flow, or of 1 kW): the solver's feasibility tolerance.
BALANCE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class SiteUtilities:
    """A model's site levels and the level each of its utilities serves."""

    levels: SiteUtilityLevels
    hot_levels: tuple[int, ...]
    cold_levels: tuple[int, ...]


def site_costs(owner, n: int, hot_totals: Sequence[Any], cold_totals: Sequence[Any]):
    """Period ``n``'s site import cost and dump and letdown cost.

    ``hot_totals`` and ``cold_totals`` are each utility's duty in the
    period. The balance rows are added once per period and model.
    """

    blocks = _blocks(owner)
    if n not in blocks:
        site: SiteUtilities = owner.site_utilities
        count = len(site.levels.levels)
        use = [
            owner.m.sum(
                [t for u, t in enumerate(hot_totals) if site.hot_levels[u] == level]
            )
            for level in range(count)
        ]
        generation = [
            owner.m.sum(
                [t for u, t in enumerate(cold_totals) if site.cold_levels[u] == level]
            )
            for level in range(count)
        ]
        blocks[n] = add_site_balance(owner.m, site.levels, n, use, generation)
    return blocks[n].hot_cost, blocks[n].cold_cost


def site_cost_value(owner, side: str, n: int) -> float | None:
    """The solved site cost of one side in period ``n`` (imports for
    ``"hot"``, dumps and letdowns for ``"cold"``); ``None`` without a
    balance in the model."""
    block = _blocks(owner).get(n)
    if block is None:
        return None
    hot, cold = period_cost(owner.site_utilities.levels, block)
    return hot if side == "hot" else cold


def site_balance(model) -> UtilitySystemBalance | None:
    """The solved site balance of a model that carries one, else ``None``."""
    blocks = getattr(model, "_site_balance_blocks", None)
    if not blocks:
        return None
    return solved_balance(
        model.site_utilities.levels, [blocks[n] for n in sorted(blocks)]
    )


def priced_site_balance(
    model, levels: SiteUtilityLevels | None = None
) -> UtilitySystemBalance | None:
    """The cheapest balance of a solved model's loads, else ``None``: on
    ``levels`` where given (the model's own, with what the solved network
    leaves over to sell), else on the model's.

    The model's own balance bounds a credited dump by the steam raised on
    its level, since its loads are variables there; with the loads solved,
    ``balance_of_loads`` bounds it by the steam the level exports, net of
    its use (user, 2026-12-08). Without that a main used and raised the
    same steam, bought it, and sold its own for the credit (Codex review of
    #708). A network reports and ranks by this balance.
    """
    balance = site_balance(model)
    if balance is None:
        return None
    periods = len(model.site_utilities.levels.period_weights)
    use: dict[str, list[float]] = {}
    generation: dict[str, list[float]] = {}
    for row in balance.balances:
        use.setdefault(row.level, [0.0] * periods)[row.period_idx] = row.use
        generation.setdefault(row.level, [0.0] * periods)[row.period_idx] = (
            row.generation
        )
    return balance_of_loads(
        _within_tolerance(levels or model.site_utilities.levels, use, generation),
        use,
        generation,
    )


def _within_tolerance(
    levels: SiteUtilityLevels,
    use: dict[str, list[float]],
    generation: dict[str, list[float]],
) -> SiteUtilityLevels:
    """``levels`` with each import and dump capacity widened by the
    tolerance a solved balance may miss closing by (``BALANCE_TOLERANCE``
    of the level's largest flow, or of 1 kW): a load a solver tolerance over
    a capped import passes ``balance_misses`` and must be priced too (Codex
    review of #708). A period without a cap (``None``) keeps none."""

    def wider(level, capacity):
        if capacity is None:
            return None
        none = [0.0] * len(capacity)
        used, raised = use.get(level.name, none), generation.get(level.name, none)
        return tuple(
            None
            if cap is None
            else cap + BALANCE_TOLERANCE * max(1.0, cap, used[n] + raised[n])
            for n, cap in enumerate(capacity)
        )

    widened = [
        level.model_copy(
            update={
                "import_capacity": wider(level, level.import_capacity),
                "dump_capacity": wider(level, level.dump_capacity),
            }
        )
        for level in levels.levels
    ]
    return levels.model_copy(update={"levels": tuple(widened)})


def balance_misses(model) -> list[str]:
    """Each level and period whose solved balance does not close."""
    balance = site_balance(model)
    if balance is None:
        return []
    misses = []
    for row in balance.balances:
        inflow = row.generation + row.letdown_in + row.imported
        outflow = row.use + row.letdown_out + row.dump
        scale = max(1.0, inflow, outflow)
        if abs(inflow - outflow) > BALANCE_TOLERANCE * scale:
            misses.append(f"site utility level {row.level} period {row.period_idx}")
    return misses


def with_site_cost(
    network: HeatExchangerNetwork, balance: UtilitySystemBalance
) -> HeatExchangerNetwork:
    """``network`` with its site balance and cost.

    Its ``utility_cost`` is the balance's operating cost and its
    ``total_annual_cost`` that plus its capital cost, so a network reports
    the balance it ranks by (a repriced balance reached only the metrics,
    Codex review of #708). ``summary_metrics`` gain ``site_capital_cost``,
    ``site_operating_cost`` and ``site_total_annual_cost`` (scalars, as
    summary metrics must be); ``source_metadata["site_utility_balance"]``
    holds the balance.
    """
    capital = float(network.capital_cost or 0.0)
    operating = float(balance.operating_cost)
    return network.model_copy(
        update={
            "utility_cost": operating,
            "total_annual_cost": capital + operating,
            "summary_metrics": network.summary_metrics
            | {
                "site_capital_cost": capital,
                "site_operating_cost": operating,
                "site_total_annual_cost": capital + operating,
            },
            "source_metadata": network.source_metadata
            | {"site_utility_balance": balance},
        }
    )


def _blocks(owner) -> dict:
    blocks = getattr(owner, "_site_balance_blocks", None)
    if blocks is None:
        blocks = {}
        owner._site_balance_blocks = blocks
    return blocks


__all__ = [
    "priced_site_balance",
    "BALANCE_TOLERANCE",
    "SiteUtilities",
    "balance_misses",
    "site_balance",
    "site_cost_value",
    "site_costs",
    "with_site_cost",
]
