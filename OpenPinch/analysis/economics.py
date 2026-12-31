"""Utility helpers for equipment costing."""

from __future__ import annotations

from typing import Any

from ..domain.configuration import tol
from ..domain.value import Value

__all__ = [
    "compute_capital_recovery_factor",
    "compute_capital_cost",
    "compute_annual_capital_cost",
    "compute_annual_energy_cost",
    "effective_price",
    "simple_payback",
]


################################################################################
# Public API
################################################################################


def compute_capital_recovery_factor(interest_rate: float, years: int) -> float:
    """Calculate the capital recovery factor, also called annualisation.

    A zero rate gives straight-line recovery, 1 / n.
    """
    i = float(interest_rate)
    n = float(years)
    if not n > 0.0:
        raise ValueError("The service life must be positive.")
    if not i > -1.0:
        raise ValueError("The discount rate must be greater than -1.")
    if abs(i) < 1e-12:
        return 1.0 / n
    return i * (1 + i) ** n / ((1 + i) ** n - 1)


def compute_capital_cost(
    area: float,
    num_units: int,
    fixed_cost_factor: float,
    variable_cost_factor: float,
    n_exp_factor: float,
) -> Value:
    """Determine capital cost from installed capacity and unit-count assumptions."""
    capacity = max(float(area), 0.0)
    if capacity <= tol:
        return Value(0.0, "$")
    num_units = max(int(num_units), 1)
    fixed_cost_factor = max(float(fixed_cost_factor), 0.0)
    variable_cost_factor = max(float(variable_cost_factor), 0.0)
    n_exp_factor = max(float(n_exp_factor), 0.0)
    return Value(
        num_units * fixed_cost_factor
        + num_units * variable_cost_factor * (capacity / num_units) ** n_exp_factor,
        "$",
    )


def compute_annual_energy_cost(
    power_kw: float,
    price_per_mwh: float,
    annual_hours: float,
) -> Value:
    """Determine annual energy cost from power, price, and operating hours.

    A negative price is a credit, and the cost of its power negative."""
    power_mw = Value(max(float(power_kw), 0.0), "kW").to("MW").value
    price = Value(float(price_per_mwh), "$/MW/h").to("$/MW/h").value
    hours = max(float(annual_hours), 0.0)
    return Value(power_mw * price * hours, "$/y")


def effective_price(
    price_per_mwh: float, emission_factor: float, carbon_price: float
) -> float:
    """A utility's cost per MWh delivered with its carbon priced in: its
    price plus the carbon price ($/t CO2) times its emission factor (kg
    CO2/kWh, which is t/MWh). A zero factor or carbon price returns the price
    exactly."""
    carbon = float(carbon_price) * float(emission_factor)
    if carbon == 0.0:
        return float(price_per_mwh)
    return float(price_per_mwh) + carbon


def effective_electricity_price(costing) -> float:
    """A heat pump's electricity price with its carbon priced in ($/MWh):
    ``COSTING_HPR_ELE_PRICE`` plus the carbon price times
    ``COSTING_ELE_EMISSION_FACTOR``."""
    return effective_price(
        costing.hpr_ele_price,
        getattr(costing, "ele_emission_factor", 0.0),
        getattr(costing, "carbon_price", 0.0),
    )


def compute_annual_capital_cost(
    capital_cost: Any,
    discount_rate: float,
    service_life: float,
) -> Value:
    """Determine the annualised capital cost."""
    capital = Value(capital_cost, "$").to("$").value
    if capital <= tol:
        return Value(0.0, "$/y")
    # Out-of-range inputs are rejected by configuration validation (rate >= 0,
    # life >= 1 year), not silently clamped here.
    discount_rate = float(discount_rate)
    service_life = float(service_life)
    if discount_rate < 0.0 or service_life < 1.0:
        raise ValueError(
            "Annualisation needs a discount rate >= 0 and a service life >= 1 "
            f"year; got {discount_rate:g} and {service_life:g}."
        )
    return Value(
        capital * compute_capital_recovery_factor(discount_rate, service_life),
        "$/y",
    )


def simple_payback(capital: float, saving: float) -> float:
    """The years ``capital`` ($) takes to come back from the annual ``saving``
    ($/y), a design's penalty already off it; infinite where nothing is left."""
    return float(capital) / float(saving) if saving > 0.0 else float("inf")
