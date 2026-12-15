"""Labelled targets and designs compared in one table."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from ....domain.targets import (
    DirectOrcTarget,
    HeatPumpTargetBase,
    UtilitySummaryTarget,
)
from ....domain.value import Value
from .design_view import HeatExchangerNetworkDesignView, network_units


def _metrics(result: Any) -> dict[str, Any]:
    """One result's standard metrics, by its kind."""
    if isinstance(result, HeatExchangerNetworkDesignView):
        network = result.selected_network
        return {
            "total_annual_cost": network.total_annual_cost,
            "capital_cost": network.capital_cost,
            "utility_cost": network.utility_cost,
            # The selected network's, as its costs are (Codex review of #795).
            "utility_emissions": Value(result._emissions(network), "t/y"),
            "units": network_units(network),
            "hot_utility": result.total_hot_utility,
            "cold_utility": result.total_cold_utility,
        }
    if isinstance(result, UtilitySummaryTarget):
        metrics = {
            "hot_utility": result.hot_utility_target,
            "cold_utility": result.cold_utility_target,
            "heat_recovery": result.heat_recovery_target,
            "utility_cost": result.utility_cost,
            "utility_emissions": result.utility_emissions,
        }
        if getattr(result, "work_target", None) is not None:
            # A cogeneration target: its turbines' work and efficiency, and
            # their value and CO2 change against no turbine.
            metrics |= {
                "work": result.work_target,
                "turbine_efficiency": result.turbine_efficiency_target,
                "power_value_change": result.power_value_change,
                "power_emissions_change": result.power_emissions_change,
            }
        if isinstance(result, HeatPumpTargetBase):
            # The summary's single values; its lists stay with the target.
            metrics |= {
                key: value
                for key, value in result.summary().items()
                if key != "name" and not isinstance(value, list)
            }
            metrics["hpr_emissions"] = result.hpr_emissions
        if isinstance(result, DirectOrcTarget):
            # Its CO2 change against no ORC, negative when it saves CO2.
            metrics["orc_emissions_change"] = result.orc_emissions_change
        return metrics
    raise TypeError(f"cannot compare a {type(result).__name__}.")


def compare_results(results: Mapping[str, Any]) -> pd.DataFrame:
    """``results`` (label to target or design) as one table, one row per
    label in order, with each result's standard metrics as columns."""
    rows = {label: _metrics(result) for label, result in results.items()}
    return pd.DataFrame.from_dict(rows, orient="index")


__all__ = ["compare_results"]
