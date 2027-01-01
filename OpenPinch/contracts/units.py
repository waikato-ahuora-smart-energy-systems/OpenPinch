"""Shared unit rules and coercion helpers for input preparation and reporting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from pint.errors import DimensionalityError, PintError

from ..domain.configuration_fields import CONFIG_FIELD_SPECS
from ..domain.value import Value, ureg

if TYPE_CHECKING:
    from ..domain.configuration import Configuration


@dataclass(frozen=True)
class InputUnitRule:
    """Canonical runtime unit and shared override groups for one input field."""

    canonical_unit: str
    unit_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class OutputUnitRule:
    """Source/runtime units, display units, and shared override groups."""

    user_unit: str | None
    default_unit: str | None
    unit_groups: tuple[str, ...] = ()


# Metrics that are temperature differences, so a temperature display unit
# resolves to its delta unit.
_TEMPERATURE_DIFFERENCE_METRICS = frozenset(
    {"heat_recovery_dt_min", "hpr_load_kink_slope"}
)

_DIMENSIONLESS_UNIT_TOKENS = {"", "-", "dimensionless", "1"}

INPUT_UNIT_RULES: dict[str, InputUnitRule] = {
    "t_supply": InputUnitRule("degC", unit_groups=("temperature",)),
    "t_target": InputUnitRule("degC", unit_groups=("temperature",)),
    "p_supply": InputUnitRule("kPa", unit_groups=("pressure",)),
    "p_target": InputUnitRule("kPa", unit_groups=("pressure",)),
    "h_supply": InputUnitRule("kJ/kg", unit_groups=("enthalpy",)),
    "h_target": InputUnitRule("kJ/kg", unit_groups=("enthalpy",)),
    "heat_flow": InputUnitRule("kW", unit_groups=("heat_flow",)),
    "heat_capacity_flowrate": InputUnitRule(
        "kW/delta_degC",
        unit_groups=("heat_capacity_flowrate",),
    ),
    "maximum_heat_flow": InputUnitRule("kW", unit_groups=("heat_flow",)),
    "dt_cont": InputUnitRule(
        "delta_degC",
        unit_groups=("delta_temperature", "temperature_difference"),
    ),
    "htc": InputUnitRule(
        "kW/m^2/delta_degC",
        unit_groups=("heat_transfer_coefficient",),
    ),
    "price": InputUnitRule("$/MWh", unit_groups=("price", "utility_price")),
    "emission_factor": InputUnitRule("kg/kWh", unit_groups=("emission_factor",)),
}

OUTPUT_UNIT_RULES: dict[str, OutputUnitRule] = {
    "Qh": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "Qc": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "Qr": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "heat_recovery_limit": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "heat_recovery_dt_min": OutputUnitRule(
        "delta_degC",
        "delta_degC",
        unit_groups=("delta_temperature", "temperature_difference", "temperature"),
    ),
    "hpr_screen_temperature": OutputUnitRule(
        "degC", "degC", unit_groups=("temperature",)
    ),
    "hpr_screen_temperature_difference": OutputUnitRule(
        "delta_degC",
        "delta_degC",
        unit_groups=("delta_temperature", "temperature_difference"),
    ),
    "hpr_screen_pressure": OutputUnitRule("Pa", "bar", unit_groups=("pressure",)),
    "hpr_screen_suction_vhc": OutputUnitRule(
        "kJ/m^3", "kJ/m^3", unit_groups=("volumetric_heating_capacity",)
    ),
    "hpr_load_kink_duty": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_load_kink_temperature": OutputUnitRule(
        "degC", "degC", unit_groups=("temperature",)
    ),
    "hpr_load_kink_slope": OutputUnitRule(
        "delta_degC",
        "delta_degC",
        unit_groups=("delta_temperature", "temperature_difference", "temperature"),
    ),
    "utility_heat_flow": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "cold_temp": OutputUnitRule("degC", "degC", unit_groups=("temperature",)),
    "hot_temp": OutputUnitRule("degC", "degC", unit_groups=("temperature",)),
    "degree_of_integration": OutputUnitRule(
        "dimensionless",
        "%",
        unit_groups=("percent", "fraction"),
    ),
    "utility_cost": OutputUnitRule("$/h", "$/h", unit_groups=("utility_cost",)),
    "work_target": OutputUnitRule("kW", "kW", unit_groups=("work_target", "heat_flow")),
    "turbine_efficiency_target": OutputUnitRule(
        "dimensionless",
        "%",
        unit_groups=("percent", "fraction"),
    ),
    "area": OutputUnitRule("m^2", "m^2", unit_groups=("area",)),
    "capital_cost": OutputUnitRule("$", "$", unit_groups=("capital_cost", "currency")),
    "annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "total_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "exergy_sources": OutputUnitRule("kW", "kW", unit_groups=("exergy", "heat_flow")),
    "exergy_sinks": OutputUnitRule("kW", "kW", unit_groups=("exergy", "heat_flow")),
    "exergy_released": OutputUnitRule("kW", "kW", unit_groups=("exergy", "heat_flow")),
    "ETE": OutputUnitRule(
        "dimensionless",
        "%",
        unit_groups=("percent", "fraction"),
    ),
    "exergy_req_min": OutputUnitRule("kW", "kW", unit_groups=("exergy", "heat_flow")),
    "exergy_des_min": OutputUnitRule("kW", "kW", unit_groups=("exergy", "heat_flow")),
    "hpr_utility_total": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_work": OutputUnitRule("kW", "kW", unit_groups=("work_target", "heat_flow")),
    "hpr_external_utility": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_ambient_hot": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_ambient_cold": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_selected_load": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_achieved_load": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "hpr_cop": OutputUnitRule(
        "dimensionless",
        "dimensionless",
        unit_groups=("dimensionless", "cop"),
    ),
    "hpr_eta_he": OutputUnitRule(
        "dimensionless",
        "%",
        unit_groups=("percent", "fraction"),
    ),
    "hpr_operating_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "hpr_capital_cost": OutputUnitRule(
        "$",
        "$",
        unit_groups=("capital_cost", "currency"),
    ),
    "hpr_annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "hpr_hot_utility_annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "hpr_refrigeration_annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "hpr_utility_annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "hpr_total_annualized_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "orc_net_power": OutputUnitRule(
        "kW", "kW", unit_groups=("work_target", "heat_flow")
    ),
    "orc_heat_in": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "orc_condenser_duty": OutputUnitRule("kW", "kW", unit_groups=("heat_flow",)),
    "orc_thermal_efficiency": OutputUnitRule(
        "dimensionless",
        "%",
        unit_groups=("percent", "fraction"),
    ),
    "orc_capital_cost": OutputUnitRule(
        "$",
        "$",
        unit_groups=("capital_cost", "currency"),
    ),
    "orc_annualized_capital_cost": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "power_value_change": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "orc_power_value": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "orc_cooling_cost_change": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
    "orc_total_annualized_cost_change": OutputUnitRule(
        "$/y",
        "$/y",
        unit_groups=("annual_cost", "currency"),
    ),
}

__all__ = [
    "INPUT_UNIT_RULES",
    "OUTPUT_UNIT_RULES",
    "coerce_output_value",
    "drops_a_word",
    "standardise_input_value",
    "without_period_ids",
]


def _config_units(
    config_or_overrides: Configuration | Mapping[str, Any] | None,
    *,
    attr_name: str,
) -> Mapping[str, Any]:
    if config_or_overrides is None:
        return {}
    if isinstance(config_or_overrides, Mapping):
        if attr_name in config_or_overrides and isinstance(
            config_or_overrides[attr_name], Mapping
        ):
            return config_or_overrides[attr_name]
        return config_or_overrides
    overrides = getattr(config_or_overrides, attr_name, None)
    return overrides if isinstance(overrides, Mapping) else {}


def _resolve_override(
    *,
    key: str,
    unit_groups: tuple[str, ...],
    overrides: Mapping[str, Any],
) -> str | None:
    for candidate in (key, *unit_groups):
        if candidate not in overrides:
            continue
        resolved = overrides[candidate]
        if resolved is None:
            continue
        text = str(resolved).strip()
        if text:
            return text
    return None


def _normalise_unit_text(unit: str | None) -> str | None:
    if unit is None:
        return None
    text = str(unit).strip()
    if not text:
        return None
    if text in {"-", "dimensionless", "1"}:
        return "dimensionless"
    return text


def _unit_from_mapping(value: Mapping[str, Any]) -> str | None:
    return _normalise_unit_text(value.get("unit"))


def _unit_from_value_like(value: Any) -> str | None:
    if isinstance(value, Value):
        return _normalise_unit_text(value.unit)
    if isinstance(value, Mapping):
        return _unit_from_mapping(value)
    if hasattr(value, "unit"):
        return _normalise_unit_text(getattr(value, "unit", None))
    return None


def _as_temperature_difference_unit(unit: str) -> str:
    """Resolve one temperature spelling and return its delta-unit equivalent."""
    canonical_unit = Value(0.0, unit=unit).unit
    resolved_unit = ureg.Unit(canonical_unit)
    reference = Value(1.0, unit="delta_degC")
    if resolved_unit.dimensionality != ureg.Unit("K").dimensionality:
        return canonical_unit
    try:
        reference.to(canonical_unit)
    except DimensionalityError:
        delta_unit = f"delta_{resolved_unit}"
        reference.to(delta_unit)
        return delta_unit
    return canonical_unit


def _has_explicit_unit(value: Any) -> bool:
    unit = _unit_from_value_like(value)
    return unit is not None and unit not in _DIMENSIONLESS_UNIT_TOKENS


def _value_like_data(value: Any) -> Any:
    if hasattr(value, "model_dump") and not isinstance(value, Mapping):
        return value.model_dump(mode="python")
    return value


def _value_magnitudes(value: Any) -> Any:
    value_data = _value_like_data(value)
    if isinstance(value_data, Value):
        return (
            value_data.period_values if value_data.num_periods > 1 else value_data.value
        )
    if isinstance(value_data, Mapping):
        if "values" in value_data:
            return value_data.get("values")
        if "value" in value_data:
            return value_data.get("value")
    if hasattr(value_data, "values"):
        return getattr(value_data, "values")
    if hasattr(value_data, "value"):
        return getattr(value_data, "value")
    return value_data


def _ensure_value(value: Any, *, user_unit: str | None) -> Value:
    value_data = _value_like_data(value)
    if isinstance(value_data, Value):
        if _has_explicit_unit(value_data):
            return Value(value_data)
        return Value(_value_magnitudes(value_data), unit=user_unit)
    if _has_explicit_unit(value_data):
        return Value(value_data)
    return Value(value_data, unit=user_unit)


def without_period_ids(value: Any) -> Any:
    """Return an id-keyed period mapping without its ids, for magnitudes only.

    ``Value`` rejects ``period_ids``; callers that read the ids themselves (a
    utility's ``maximum_heat_flow``, utility placement ``maximum_duties``) pass
    the data through this before unit standardisation.
    """
    data = value.model_dump(mode="python") if hasattr(value, "model_dump") else value
    if isinstance(data, Mapping) and "period_ids" in data:
        return {key: item for key, item in data.items() if key != "period_ids"}
    return value


def standardise_input_value(
    value: Any,
    *,
    field_name: str,
    config: Configuration | Mapping[str, Any] | None = None,
) -> Value | None:
    """Convert one input value into the canonical runtime unit for ``field_name``."""
    if value is None:
        return None

    rule = INPUT_UNIT_RULES.get(field_name)
    if rule is None:
        return Value(value)

    overrides = _config_units(config, attr_name="input_unit_overrides")
    source_value = value
    source_unit_text = _unit_from_value_like(value)
    if field_name == "dt_cont" and source_unit_text in {"degC", "K"}:
        delta_unit = "K" if source_unit_text == "K" else "delta_degC"
        source_value = Value(_value_magnitudes(value), unit=delta_unit)

    user_unit = _resolve_override(
        key=field_name,
        unit_groups=rule.unit_groups,
        overrides=overrides,
    )
    if user_unit is None and field_name == "heat_capacity_flowrate":
        # No option names its unit: a duty over a temperature difference, each
        # in the unit that the case gives it in.
        heat_flow, difference = (
            _resolve_override(
                key=field,
                unit_groups=INPUT_UNIT_RULES[field].unit_groups,
                overrides=overrides,
            )
            or INPUT_UNIT_RULES[field].canonical_unit
            for field in ("heat_flow", "dt_cont")
        )
        user_unit = f"({heat_flow})/({_as_temperature_difference_unit(difference)})"
    resolved = _ensure_value(
        source_value,
        user_unit=rule.canonical_unit if user_unit is None else user_unit,
    )
    if drops_a_word(resolved.unit):
        raise ValueError(
            f"The unit {source_unit_text or user_unit!r} holds an angle or a ratio."
        )
    return resolved.to(rule.canonical_unit)


@lru_cache(maxsize=1024)
def drops_a_word(unit: str) -> bool:
    """Whether Pint reads a word of ``unit`` as an angle or a ratio, which it
    drops from a unit: "deg" is pi/180."""
    try:
        text = Value(1.0, unit=unit).unit.replace("$", "USD")
        words = ureg.parse_units(text)._units
    except (PintError, ValueError):
        return False
    return any(ureg.Unit(word).dimensionless for word in words)


def filled_input_value(value: float, *, field_name: str) -> dict[str, Any]:
    """A value the package fills in for ``field_name``, with its canonical unit,
    so that ``INPUT_UNIT_*`` (for the bare numbers a case gives) cannot reread
    it."""
    return {
        "value": float(value),
        "unit": INPUT_UNIT_RULES[field_name].canonical_unit,
    }


def heat_flow_from_heat_capacity_flowrate(
    t_supply: Value,
    t_target: Value,
    heat_capacity_flowrate: Value,
) -> Value:
    """Return a stream's heat flow, CP x abs(T_supply - T_target), in kW."""
    values = (t_supply, t_target, heat_capacity_flowrate)
    magnitudes = heat_capacity_flowrate.to("kW/delta_degC").period_values * np.abs(
        t_supply.to("degC").period_values - t_target.to("degC").period_values
    )
    if any(np.ndim(value.value) for value in values):
        return Value({"values": magnitudes.tolist(), "unit": "kW"})
    return Value(float(magnitudes[0]), unit="kW")


def coerce_output_value(
    value: Any,
    *,
    metric_name: str,
    config: Configuration | Mapping[str, Any] | None = None,
) -> Value | None:
    """Convert one report metric into a ``Value`` using configured display units."""
    if value is None:
        return None

    rule = OUTPUT_UNIT_RULES.get(metric_name)
    if rule is None:
        return Value(value)

    overrides = _config_units(config, attr_name="output_unit_overrides")
    display_unit = _resolve_override(
        key=metric_name,
        unit_groups=rule.unit_groups,
        overrides=overrides,
    )
    resolved = _ensure_value(value, user_unit=rule.user_unit)

    target_unit = rule.default_unit if display_unit is None else display_unit
    if target_unit is None:
        return resolved
    if metric_name in _TEMPERATURE_DIFFERENCE_METRICS:
        target_unit = _as_temperature_difference_unit(target_unit)
    converted = resolved.to(target_unit)
    year_exponent_change = resolved.unit_exponent("year") - converted.unit_exponent(
        "year"
    )
    if year_exponent_change:
        # Pint's year is 8766 calendar hours; a year of cost is one operating
        # year of COSTING_ANNUAL_OP_TIME hours.
        calendar_hours = float(Value(1.0, "year").to("h").value)
        converted = (
            converted
            * (_annual_operating_hours(config) / calendar_hours) ** year_exponent_change
        )
    return converted


def _annual_operating_hours(
    config: Configuration | Mapping[str, Any] | None,
) -> float:
    if isinstance(config, Mapping):
        hours = config.get("COSTING_ANNUAL_OP_TIME")
    else:
        costing = getattr(config, "costing", None)
        hours = getattr(costing, "annual_op_time", None)
    if hours is None:
        hours = CONFIG_FIELD_SPECS["COSTING_ANNUAL_OP_TIME"].default
    return float(hours)
