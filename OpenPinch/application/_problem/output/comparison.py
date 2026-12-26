"""Labelled targets and designs compared in one table."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from ....analysis.heat_exchanger_networks.reporting.accounts import network_units
from ....domain.targets import (
    DirectOrcTarget,
    HeatPumpTargetBase,
    UtilitySummaryTarget,
)
from ....domain.value import Value
from .design_view import HeatExchangerNetworkDesignView


def _valued(value: Any, unit: str) -> Value | None:
    """``value`` with its unit, so a column names it; ``None`` kept."""
    return None if value is None else Value(float(value), unit)


def _metrics(result: Any) -> dict[str, Any]:
    """One result's standard metrics, by its kind. Each column holds one
    unit, which every value carries: costs in $/y (a target's $/h over
    its operating year; review finding 25) and duties in kW."""
    if isinstance(result, HeatExchangerNetworkDesignView):
        network = result.selected_network
        return {
            "total_annual_cost": _valued(network.total_annual_cost, "$/y"),
            "capital_cost": _valued(network.capital_cost, "$/y"),
            "utility_cost": _valued(network.utility_cost, "$/y"),
            # The selected network's, as its costs are (Codex review of #795).
            "utility_emissions": Value(result._emissions(network), "t/y"),
            "units": network_units(network),
            # Empty for a network whose exchangers are not sized.
            "area": _valued(network.total_area() or None, "m^2"),
            "hot_utility": _valued(result.total_hot_utility, "kW"),
            "cold_utility": _valued(result.total_cold_utility, "kW"),
            "heat_recovery": _valued(result.total_heat_recovery, "kW"),
        }
    if isinstance(result, UtilitySummaryTarget):
        hours = float(result.config.costing.annual_op_time)
        metrics = {
            "hot_utility": _valued(result.hot_utility_target, "kW"),
            "cold_utility": _valued(result.cold_utility_target, "kW"),
            "heat_recovery": _valued(result.heat_recovery_target, "kW"),
            "utility_cost": _valued(
                None if result.utility_cost is None else result.utility_cost * hours,
                "$/y",
            ),
            "utility_emissions": result.utility_emissions,
        }
        if getattr(result, "area", None) is not None:
            # An area target, in a design's columns. Its ``capital_cost`` is
            # the installed $, a design's the $/y of ``annualized_capital_cost``.
            metrics |= {
                "total_annual_cost": _valued(result.total_cost, "$/y"),
                "capital_cost": _valued(result.annualized_capital_cost, "$/y"),
                "units": result.num_units,
                "area": _valued(result.area, "m^2"),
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
