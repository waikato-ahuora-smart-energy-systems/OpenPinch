"""The application view of one heat exchanger network synthesis result."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

import pandas as pd

if TYPE_CHECKING:
    from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
    from ....contracts.synthesis.task import HeatExchangerNetworkSynthesisTaskOutcome
    from ....contracts.synthesis.view import (
        HeatExchangerNetworkGridLayout,
        HeatExchangerNetworkView,
    )
    from ....domain.heat_exchanger_network import HeatExchangerNetwork
    from ....domain.value import Value
    from ....presentation.network_grid.results import HeatExchangerNetworkGridDiagram


def network_units(network) -> int:
    """A network's units: its exchangers with duty in any period."""
    return sum(
        1
        for exchanger in network.exchangers
        if any(state.duty > 0.0 for state in exchanger.period_states)
    )


class HeatExchangerNetworkDesignView:
    """Explicit application behavior around one serializable HEN result."""

    def __init__(
        self,
        result: "HeatExchangerNetworkSynthesisResult",
        *,
        utility_names: Sequence[str] | None = None,
        period_weights: Mapping[str, float] | None = None,
        emission_factors: Mapping[str, Sequence[float]] | None = None,
        electricity_emission_factor: float = 0.0,
        annual_op_time: float = 0.0,
    ) -> None:
        self._result = result
        # Each utility's accounted emission factor (kg/kWh) in each period, by
        # its network name, with the heat pumps' electricity factor and the
        # year's operating hours: what ``utility_emissions`` needs.
        self._emission_factors = {
            name: tuple(float(f) for f in factors)
            for name, factors in (emission_factors or {}).items()
        }
        self._electricity_emission_factor = float(electricity_emission_factor)
        self._annual_op_time = float(annual_op_time)
        # Each period's share of the year, by period id, for the totals of a
        # design over several periods; equal shares when not given.
        self._period_weights = dict(period_weights or {})
        # The problem's utilities as the network names them ("Hot Utility.HPS"),
        # so ``utility`` can resolve a utility's own name and reject others.
        self._utility_names = None if utility_names is None else tuple(utility_names)

    @property
    def result(self) -> "HeatExchangerNetworkSynthesisResult":
        """Return the complete serializable synthesis result."""
        return self._result

    @property
    def selected_network(self) -> "HeatExchangerNetwork":
        """Return the network selected by the synthesis service."""
        return self.result.network

    def top(self, n: int) -> tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...]:
        """Return the first ``n`` ranked successful outcomes.

        Uses the same ranking as ``network(rank=)`` and ``grid(rank=)``, so
        ``top(n)[k - 1]`` is the outcome at rank ``k``: a
        ``HeatExchangerNetworkSynthesisTaskOutcome``, whose ``network`` is
        ``network(rank=k)``.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer.")
        from ....analysis.heat_exchanger_networks.results.selection import (
            ranked_networks,
        )

        return ranked_networks(self.result, n)

    def ranking(self, n: int | None = None) -> "pd.DataFrame":
        """The ranked networks as a table, the first ``n`` (every one when
        ``None``), in ``top``'s order: each one's rank, method, dt_cont
        multiplier, total annual, capital and utility cost ($/y), units
        with duty, and its heat pump when it has one (machine, condenser
        duty in kW, COP, and the passes a freed machine took)."""
        from ....analysis.heat_exchanger_networks.results.selection import (
            ranked_networks,
        )

        columns = [
            "rank",
            "method",
            "dt_cont_multiplier",
            "total_annual_cost",
            "capital_cost",
            "utility_cost",
            "utility_emissions",
            "units",
            "heat_pump",
            "heat_pump_condenser_kW",
            "heat_pump_cop",
            "heat_pump_free_passes",
        ]
        rows = []
        for rank, outcome in enumerate(ranked_networks(self.result, n), start=1):
            network = outcome.network
            machine = network.heat_pumps[0] if network.heat_pumps else None
            free = None if machine is None else machine.free
            rows.append(
                {
                    "rank": rank,
                    "method": str(outcome.task.method),
                    # The multiplier the network was designed at; a task
                    # solving its duties again runs at it times the share.
                    "dt_cont_multiplier": float(
                        (getattr(network, "summary_metrics", None) or {}).get(
                            "dt_cont_multiplier", outcome.task.dt_cont_multiplier
                        )
                    ),
                    "total_annual_cost": network.total_annual_cost,
                    "capital_cost": network.capital_cost,
                    "utility_cost": network.utility_cost,
                    "utility_emissions": self._emissions(network),
                    "units": network_units(network),
                    "heat_pump": None if machine is None else machine.machine,
                    "heat_pump_condenser_kW": (
                        None if machine is None else machine.condenser_duty
                    ),
                    "heat_pump_cop": None if machine is None else machine.cop,
                    "heat_pump_free_passes": None if free is None else free.passes,
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def utility_emissions(self, *, rank: int = 1) -> "Value":
        """The CO2 (t/y) one ranked network's utilities emit over the year:
        each utility exchanger's duty at its utility's accounted emission
        factor, each period at its share of the year, and each heat pump's
        work at the electricity factor, over the operating hours. A site
        network (one holding a site utility balance) counts instead what it
        imports into each level at the level's hot utility factor and what it
        dumps at its cold utility factor, as it is costed: steam it raises
        and reuses or lets down counts nothing."""
        from ....domain.value import Value

        return Value(self._emissions(self.network(rank=rank)), "t/y")

    def _emissions(self, network) -> float:
        """``network``'s utility emissions (t/y), as ``utility_emissions``."""
        from ....analysis.heat_exchanger_networks.site.levels import (
            COLD_PREFIX,
            HOT_PREFIX,
            level_utility,
        )
        from ....domain.enums import HeatExchangerKind

        periods = list(self._period_weights) or ["0"]
        total = float(sum(self._period_weights.values())) or 1.0
        share = {
            period: self._period_weights.get(period, 1.0) / total for period in periods
        }
        utility_ends = {
            HeatExchangerKind.HOT_UTILITY: "source_stream",
            HeatExchangerKind.COLD_UTILITY: "sink_stream",
        }
        kg_per_hour = 0.0
        balance = self._balance_of(network)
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
                    utility = level_utility(row.level, prefix, self._emission_factors)
                    factors = self._emission_factors.get(utility, ())
                    n = min(row.period_idx, len(factors) - 1)
                    factor = factors[n] if factors else 0.0
                    kg_per_hour += share.get(period, 1.0) * factor * flow
        for exchanger in network.exchangers if balance is None else ():
            end = utility_ends.get(exchanger.kind)
            if end is None:
                continue
            factors = self._emission_factors.get(getattr(exchanger, end), ())
            for state in exchanger.period_states:
                n = periods.index(state.period_id) if state.period_id in periods else 0
                factor = factors[min(n, len(factors) - 1)] if factors else 0.0
                kg_per_hour += share.get(state.period_id, 1.0) * factor * state.duty
        for machine in network.heat_pumps:
            work = float(getattr(machine, "work", 0.0) or 0.0)
            kg_per_hour += self._electricity_emission_factor * work
        return kg_per_hour * self._annual_op_time / 1000.0

    def network(self, *, rank: int = 1) -> "HeatExchangerNetwork":
        """Return one ranked network using a one-based rank."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....analysis.heat_exchanger_networks.results.selection import (
            network_for_rank,
        )

        return network_for_rank(self.result, rank)

    def grid(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
        temperature_scaled: bool = False,
    ) -> HeatExchangerNetworkGridDiagram | tuple[HeatExchangerNetworkGridDiagram, ...]:
        """Lazily render one ranked network as a grid diagram."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....presentation.network_grid.results import build_result_grid_diagram

        return build_result_grid_diagram(
            self.result,
            solution_rank=rank,
            period_id=period_id,
            temperature_scaled=temperature_scaled,
        )

    def grid_layout(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
    ) -> "HeatExchangerNetworkGridLayout":
        """Return one ranked network's grid topology as data (no plotting)."""
        from ....presentation.network_grid.layout import build_grid_layout

        return build_grid_layout(self.network(rank=rank), period_id=period_id)

    def view(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
    ) -> "HeatExchangerNetworkView":
        """Return the ranking, and one ranked network's totals, duties and grid."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....presentation.network_grid.view import build_network_view

        return build_network_view(self.result, rank=rank, period_id=period_id)

    def views(self, *, rank: int = 1) -> tuple["HeatExchangerNetworkView", ...]:
        """Return ``view`` for each period of one ranked network, in period order.

        A single-period network has one view; a shared multiperiod network
        has one per period, each naming its ``period_id``.
        """
        period_ids = self.network(rank=rank).period_ids or (None,)
        return tuple(
            self.view(rank=rank, period_id=period_id) for period_id in period_ids
        )

    @property
    def total_heat_recovery(self) -> float:
        """The recovery exchangers' duty (kW): over several periods, the mean
        by each period's share of the year."""
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.RECOVERY)

    @property
    def total_hot_utility(self) -> float:
        """Hot utility (kW): on a site network the site's net import, the
        heaters' duty less the steam the site raises itself; otherwise the
        heaters' duty (``gross_hot_utility``)."""
        balance = self._site_balance()
        if balance is None:
            return self.gross_hot_utility
        return self._weighted(balance.hot_utility)

    @property
    def total_cold_utility(self) -> float:
        """Cold utility (kW): on a site network the site's net dump;
        otherwise the coolers' duty (``gross_cold_utility``)."""
        balance = self._site_balance()
        if balance is None:
            return self.gross_cold_utility
        return self._weighted(balance.cold_utility)

    @property
    def gross_hot_utility(self) -> float:
        """The heaters' duty (kW), whatever the site raises itself."""
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.HOT_UTILITY)

    @property
    def gross_cold_utility(self) -> float:
        """The coolers' duty (kW)."""
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.COLD_UTILITY)

    def _site_balance(self):
        """The selected network's site utility balance, or None."""
        return self._balance_of(self.selected_network)

    @staticmethod
    def _balance_of(network):
        """``network``'s site utility balance, or None.

        A network reloaded from JSON holds it as a dict.
        """
        from ....contracts.synthesis.site import UtilitySystemBalance

        balance = (getattr(network, "source_metadata", None) or {}).get(
            "site_utility_balance"
        )
        if balance is None or isinstance(balance, UtilitySystemBalance):
            return balance
        return UtilitySystemBalance.model_validate(balance)

    def _total_duty(self, kind) -> float:
        """The selected network's duty of ``kind`` (kW): over several
        periods, the mean by each period's share of the year."""
        network = self.selected_network
        if len(network.period_ids) <= 1:
            return network.total_duty(kind=kind)
        return self._weighted(
            [network.total_duty(kind=kind, period_id=p) for p in network.period_ids]
        )

    def _weighted(self, values) -> float:
        """``values``, one per period of the selected network in its period
        order, as their mean by each period's share of the year."""
        periods = self.selected_network.period_ids
        if len(periods) <= 1:
            return float(values[0])
        weights = [float(self._period_weights.get(p, 1.0)) for p in periods]
        total = sum(weights)
        return sum(w * float(v) for w, v in zip(weights, values, strict=True)) / (
            total if total > 0.0 else 1.0
        )

    def _network_utility_name(self, name: str) -> str:
        """The network's stream name for ``name``, a utility or stream name."""
        if self._utility_names is None or name in self._utility_names:
            return name
        matches = [
            utility
            for utility in self._utility_names
            if utility.split(".", 1)[-1] == name
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Utility {name!r} is both a hot and a cold utility; ask for "
                + " or ".join(repr(match) for match in matches)
                + "."
            )
        if not matches:
            raise ValueError(
                f"Unknown utility {name!r}. The problem's utilities are "
                f"{', '.join(self._utility_names)}."
            )
        return matches[0]

    def utility(self, name: str, *, period_id: str | None = None) -> float:
        """Return selected-network utility duty for one named utility."""
        from ....domain.enums import HeatExchangerKind

        if not isinstance(name, str) or not name.strip():
            raise ValueError("utility name must be a non-empty string")
        utility_name = self._network_utility_name(name.strip())
        network = self.selected_network
        resolved_period_id = network.resolve_period_id(period_id)
        total = 0.0
        for exchanger in network.exchangers:
            if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
                stream = exchanger.source_stream
            elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
                stream = exchanger.sink_stream
            else:
                continue
            if stream == utility_name:
                state = exchanger.state(resolved_period_id)
                if state.active:
                    total += float(state.duty)
        return total


__all__ = ["HeatExchangerNetworkDesignView"]
