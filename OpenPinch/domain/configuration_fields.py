"""Shared declarative metadata for :mod:`OpenPinch` configuration fields."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import Enum
from functools import partial
from types import UnionType
from typing import Any, List, get_args, get_origin

from .compressor_model import CustomCompressorModel
from .enums import BB_Minimiser, HeatPumpAndRefrigerationCycle, TurbineModel, ZoneType
from .fluids import is_water
from .solver_options import validate_solver_option


@dataclass(frozen=True)
class ConfigurationFieldSpec:
    """Describe one editable configuration field and its runtime config path."""

    annotation: Any
    default: Any
    group: str
    config_path: tuple[str, str]
    enum_cls: type[Enum] | None = None
    numeric_min: float | None = None
    numeric_max: float | None = None
    # When true, the value must be strictly greater than zero.
    positive: bool = False
    # When true, the value must be below numeric_max, not at it.
    below_max: bool = False
    runtime_status: str = "supported"
    validator: Callable[[str, Any], Any] | None = dataclass_field(
        default=None, compare=False, repr=False
    )


@dataclass(frozen=True)
class ConfigurationOptionStatus:
    """Classify one incoming configuration option name."""

    name: str
    runtime_status: str


HENS_OUTPUT_FORMAT_VALUES = frozenset({"json", "csv", "xlsx"})
HENS_STAGE_PACKING_VALUES = frozenset({"auto", "none", "pdm", "tdm", "all"})
# How synthesis places utility between levels: as targeting does, by
# temperature (least valuable level first), or by price; "auto" is by price
# for a design of one process zone and by temperature for a site's.
HENS_UTILITY_PLACEMENT_VALUES = frozenset({"auto", "temperature", "price"})
DIRECT_UTILITY_ORDER_VALUES = frozenset({"price", "temperature"})
# What a multiperiod HEN is synthesised from before it is fitted to every period.
HENS_DESIGN_BASIS_VALUES = frozenset({"all", "period", "median"})
# Which utility levels a total site network design uses: the case's own, or
# placed by utility placement over a sweep of level counts.
HENS_SITE_LEVELS_VALUES = frozenset({"given", "placed"})
HENS_SITE_LEVEL_HOLDS_VALUES = frozenset({"fixed", "at_least", "relaxed"})
# What ranks heat pump designs: "auto" is each cycle family's own objective
# (total annualised cost for vapour compression, operating cost for Carnot
# and Brayton).
HPR_OBJECTIVE_VALUES = frozenset(
    {"auto", "total_annualised_cost", "operating_cost", "least_work", "payback"}
)
# ORC_OBJECTIVE: what ranks ORC designs ("auto" is the total annualised
# cost change); an ORC uses no work, so there is no "least_work".
ORC_OBJECTIVE_VALUES = frozenset(
    {"auto", "total_annualised_cost", "operating_cost", "payback"}
)
# Whether network evolution of a single process keeps the utility levels
# its pinch design held. There is no "at_least" as for a site: a level held
# at or above its target does not bind, so the networks are those of "none".
HENS_EVOLUTION_LEVEL_HOLDS_VALUES = frozenset({"none", "fixed"})
# Which median-basis clusters a design is synthesised from.
HENS_BASIS_CANDIDATES_VALUES = frozenset({"dominant", "all"})
HPR_LOAD_MODE_VALUES = frozenset({"fraction", "duty", "period_values"})
HPR_COMPRESSOR_MODEL_VALUES = frozenset(
    {"constant", "pareto_front", "wang_cleland", "brendel"}
)
# Options that also take a compressor efficiency function, per call only.
HPR_COMPRESSOR_MODEL_KEYS = frozenset(
    {"HPR_COMPRESSOR_MODEL", "HPR_MVR_COMPRESSOR_MODEL"}
)
_HENS_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


# Value validators referenced by the field table below.


def _sequence(name: str, value: Any, *, allow_empty: bool) -> Sequence:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be provided as a list.")
    if not allow_empty and not value:
        raise ValueError(f"{name} must contain at least one value.")
    return value


def _name_pairs(name: str, value: Any) -> list[list[str]]:
    """A list of pairs of non-empty names, each pair as a two-item list."""
    pairs = []
    for item in _sequence(name, value, allow_empty=True):
        pair = _sequence(name, item, allow_empty=False)
        if len(pair) != 2:
            raise ValueError(f"{name} entries must be pairs of names; got {item!r}.")
        pairs.append([_non_empty_string(name, entry) for entry in pair])
    return pairs


def _positive_float_grid(name: str, value: Any) -> list[float]:
    return [
        _positive_float(name, item)
        for item in _sequence(name, value, allow_empty=False)
    ]


def _positive_float_grid_or_none(name: str, value: Any) -> list[float] | None:
    return None if value is None else _positive_float_grid(name, value)


def _solver_options(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be provided as a dict.")
    options: dict[str, Any] = {}
    for key, option_value in value.items():
        option_name = str(key).strip()
        if not option_name:
            raise ValueError(f"{name} cannot contain empty option names.")
        try:
            validate_solver_option(option_name, option_value)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        options[option_name] = option_value
    return options


def _float_mapping(
    name: str,
    value: Any,
    *,
    numeric_min: float | None,
) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be provided as a dict.")
    return {
        str(key): _check_numeric_bounds(
            name,
            _float(name, item),
            ConfigurationFieldSpec(
                float,
                None,
                "hpr",
                ("hpr", "load_period_values"),
                numeric_min=numeric_min,
            ),
        )
        for key, item in value.items()
    }


def _positive_unique_int_grid(name: str, value: Any) -> list[int]:
    stages = [
        _positive_int(name, item) for item in _sequence(name, value, allow_empty=False)
    ]
    if len(set(stages)) != len(stages):
        raise ValueError(f"{name} values must be unique.")
    return stages


def _stage_pair_or_none(name: str, value: Any) -> list[int] | None:
    """Two positive stage counts, which may be equal, or ``None``."""
    if value is None:
        return None
    stages = [
        _positive_int(name, item) for item in _sequence(name, value, allow_empty=False)
    ]
    if len(stages) != 2:
        raise ValueError(f"{name} must hold exactly two stage counts.")
    return stages


def _site_level_counts(name: str, value: Any) -> list[int]:
    """Unique level counts of at least two, in ascending order."""
    counts = _positive_unique_int_grid(name, value)
    if min(counts) < 2:
        raise ValueError(f"{name} values must be at least 2.")
    return sorted(counts)


def _string_choice_grid(
    name: str,
    value: Any,
    choices: frozenset[str],
    *,
    allow_empty: bool,
) -> list[str]:
    values = list(_sequence(name, value, allow_empty=allow_empty))
    invalid = [
        item for item in values if not isinstance(item, str) or item not in choices
    ]
    if invalid:
        choices_text = ", ".join(sorted(choices))
        raise ValueError(f"{name} values must be one of: {choices_text}.")
    return values


def _string_choice(name: str, value: Any, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        choices_text = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of: {choices_text}.")
    return value


def _compressor_model(name: str, value: Any) -> str:
    if callable(value):
        argument = name.removeprefix("HPR_").lower()
        raise ValueError(
            f"{name} takes a function only per call, as {argument}= of a "
            "problem.target HPR method; stored options take a model name."
        )
    return _string_choice(name, value, HPR_COMPRESSOR_MODEL_VALUES)


def _mvr_cascade_fluids(name: str, value: Any) -> list[str]:
    fluids = list(_sequence(name, value, allow_empty=True))
    if not all(isinstance(item, str) for item in fluids):
        raise ValueError(f"{name} values must be strings.")
    if any(is_water(item) for item in fluids):
        raise ValueError(
            f"{name} names the vapour compression fluids of an MVR cascade and "
            "must not include water: the MVR stages always run on water."
        )
    return fluids


def _non_empty_names(name: str, value: Any) -> list[str]:
    """At least one name, each a non-empty string (an empty fluid list gave
    a bare ValueError later, review finding 74)."""
    return [
        _non_empty_string(name, item)
        for item in _sequence(name, value, allow_empty=False)
    ]


def _above_absolute_zero(name: str, value: Any) -> float:
    """A temperature in degC above absolute zero (a condenser at -300 C was
    accepted, review finding 74)."""
    number = _float(name, value)
    if number <= -273.15:
        raise ValueError(f"{name} must be above absolute zero (-273.15 degC).")
    return number


def _positive_float_or_none(name: str, value: Any) -> float | None:
    return None if value is None else _positive_float(name, value)


def _positive_float(name: str, value: Any) -> float:
    numeric_value = _float(name, value)
    if numeric_value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return numeric_value


def _share_below_one(name: str, value: Any) -> float:
    numeric_value = _float(name, value)
    if not 0.0 <= numeric_value < 1.0:
        raise ValueError(f"{name} must be at least 0 and less than 1.")
    return numeric_value


def _share_in_unit_interval(name: str, value: Any) -> float:
    numeric_value = _float(name, value)
    if not 0.0 < numeric_value <= 1.0:
        raise ValueError(f"{name} must be above 0 and at most 1.")
    return numeric_value


def _overdesign_margin(name: str, value: Any) -> float | str | None:
    if value is None or value == "optimise":
        return value
    numeric_value = _float(name, value)
    if not numeric_value >= 0.0:
        raise ValueError(f"{name} must be at least 0, or 'optimise'.")
    return numeric_value


def _positive_int(name: str, value: Any) -> int:
    numeric_value = _int(name, value)
    if numeric_value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return numeric_value


def _positive_int_or_none(name: str, value: Any) -> int | None:
    if value is None:
        return None
    return _positive_int(name, value)


def _float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be a finite number.")
    return numeric_value


def _int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _check_numeric_bounds(
    name: str,
    value: float | int,
    spec: ConfigurationFieldSpec,
) -> Any:
    if spec.positive and value <= 0:
        raise ValueError(f"{name} must be greater than 0.")
    if spec.numeric_min is not None and value < spec.numeric_min:
        raise ValueError(f"{name} must be greater than or equal to {spec.numeric_min}.")
    if spec.numeric_max is not None and value > spec.numeric_max:
        raise ValueError(f"{name} must be less than or equal to {spec.numeric_max}.")
    return value


def _run_id(name: str, value: Any) -> str:
    value = _non_empty_string(name, value)
    if _HENS_RUN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{name} must start with an alphanumeric character and contain only "
            "letters, numbers, underscores, hyphens, or periods."
        )
    return value


def _string(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    return value


def _non_empty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _unit_string(name: str, value: Any, target_unit: str) -> str:
    text = _non_empty_string(name, value)
    try:
        from ..domain.value import Value

        Value(1.0, text).to(target_unit)
    except Exception as exc:
        raise ValueError(f"{name} must be compatible with {target_unit}.") from exc
    return text


def _spec(
    annotation: Any,
    default: Any,
    group: str,
    field: str,
    *,
    enum_cls: type[Enum] | None = None,
    numeric_min: float | None = None,
    numeric_max: float | None = None,
    positive: bool = False,
    below_max: bool = False,
    runtime_status: str = "supported",
    validator: Callable[[str, Any], Any] | None = None,
) -> ConfigurationFieldSpec:
    return ConfigurationFieldSpec(
        annotation=annotation,
        default=default,
        group=group,
        config_path=(group, field),
        enum_cls=enum_cls,
        numeric_min=numeric_min,
        numeric_max=numeric_max,
        positive=positive,
        below_max=below_max,
        runtime_status=runtime_status,
        validator=validator,
    )


def _unit_spec(default: str, group: str, field: str) -> ConfigurationFieldSpec:
    """Return a unit-string field whose values must convert to ``default``."""
    return _spec(
        str,
        default,
        group,
        field,
        validator=partial(_unit_string, target_unit=default),
    )


# fmt: off
# Model families a registered heat pump and refrigeration cycle names beyond
# HeatPumpAndRefrigerationCycle (analysis/heat_pumps/cycles/registry.py).
_REGISTERED_HPR_TYPES: set[str] = set()


def register_hpr_type(value: str) -> None:
    """Accept ``value`` as an ``HPR_TYPE``: a registered cycle's model family."""
    _REGISTERED_HPR_TYPES.add(str(value))


def _hpr_type(name: str, value: Any) -> Any:
    if isinstance(value, str) and value in _REGISTERED_HPR_TYPES:
        return value
    return _enum_value(name, value, HeatPumpAndRefrigerationCycle)


CONFIG_FIELD_SPECS: dict[str, ConfigurationFieldSpec] = {
    # Problem shape and state handling.
    "PROBLEM_TOP_ZONE_NAME": _spec(str, "Site", "problem", "top_zone_name"),
    "PROBLEM_TOP_ZONE_IDENTIFIER": _spec(str, ZoneType.S.value, "problem", "top_zone_identifier", enum_cls=ZoneType),
    "PROBLEM_PERIOD_IDS": _spec(List[str], ["0"], "problem", "period_ids"),
    "PROBLEM_PERIOD_WEIGHTS": _spec(List[float], [1.0], "problem", "period_weights", numeric_min=0.0),

    # Explicit input/output units.
    "INPUT_UNIT_TEMPERATURE": _unit_spec("degC", "input_units", "temperature"),
    "INPUT_UNIT_PRESSURE": _unit_spec("kPa", "input_units", "pressure"),
    "INPUT_UNIT_ENTHALPY": _unit_spec("kJ/kg", "input_units", "enthalpy"),
    "INPUT_UNIT_HEAT_FLOW": _unit_spec("kW", "input_units", "heat_flow"),
    "INPUT_UNIT_DELTA_T": _unit_spec("delta_degC", "input_units", "delta_t"),
    "INPUT_UNIT_HTC": _unit_spec("kW/m^2/delta_degC", "input_units", "htc"),
    "INPUT_UNIT_PRICE": _unit_spec("$/MWh", "input_units", "price"),
    "OUTPUT_UNIT_HEAT_FLOW": _unit_spec("kW", "output_units", "heat_flow"),
    "OUTPUT_UNIT_TEMPERATURE": _unit_spec("degC", "output_units", "temperature"),
    "OUTPUT_UNIT_PERCENT": _unit_spec("%", "output_units", "percent"),
    "OUTPUT_UNIT_UTILITY_COST": _unit_spec("$/h", "output_units", "utility_cost"),
    "OUTPUT_UNIT_WORK": _unit_spec("kW", "output_units", "work"),
    "OUTPUT_UNIT_AREA": _unit_spec("m^2", "output_units", "area"),
    "OUTPUT_UNIT_CAPITAL_COST": _unit_spec("$", "output_units", "capital_cost"),
    "OUTPUT_UNIT_ANNUAL_COST": _unit_spec("$/y", "output_units", "annual_cost"),
    "OUTPUT_UNIT_EXERGY": _unit_spec("kW", "output_units", "exergy"),
    "OUTPUT_UNIT_HPR_COP": _unit_spec("dimensionless", "output_units", "hpr_cop"),

    # General runtime controls.
    "REPORTING_DECIMAL_PLACES": _spec(int, 2, "reporting", "decimal_places", numeric_min=0.0),
    "REPORTING_DEBUG_ENABLED": _spec(bool, False, "reporting", "debug_enabled"),
    # degC; at or below absolute zero is no ambient (review finding 78).
    "ENV_TEMPERATURE": _spec(float, 15.0, "environment", "temperature", numeric_min=-273.15),
    "ENV_PRESSURE": _spec(float, 101.0, "environment", "pressure", numeric_min=0.0),
    "THERMAL_DT_CONT": _spec(float, 5.0, "thermal", "dt_cont", numeric_min=0.0),
    "THERMAL_DT_PHASE_CHANGE": _spec(float, 0.01, "thermal", "dt_phase_change", numeric_min=0.0),
    "THERMAL_HTC": _spec(float, 1.0, "thermal", "htc", numeric_min=0.0, positive=True),

    # Direct integration.
    "DIRECT_BALANCED_CC_ENABLED": _spec(bool, True, "direct", "balanced_cc_enabled"),
    "DIRECT_VERTICAL_GCC_ENABLED": _spec(bool, False, "direct", "vertical_gcc_enabled"),
    "DIRECT_ASSISTED_HT_ENABLED": _spec(bool, False, "direct", "assisted_ht_enabled"),
    "DIRECT_ASSISTED_HT_DT": _spec(float, 10.0, "direct", "assisted_ht_dt", numeric_min=0.0),
    # The order utilities are targeted in: "price" (then temperature, the
    # user's answer 3 of 2026-12-17) or "temperature" (a placed case's).
    "DIRECT_UTILITY_ORDER": _spec(str, "price", "direct", "utility_order", validator=partial(_string_choice, choices=DIRECT_UTILITY_ORDER_VALUES)),

    # Costing and economics.
    "COSTING_UTILITY_PRICE": _spec(float, 100.0, "costing", "utility_price", numeric_min=0.0),
    # Carbon pricing: a utility's cost per kWh is its price plus the carbon
    # price ($/t CO2) times its emission factor (kg CO2/kWh, so t/MWh).
    "COSTING_CARBON_PRICE": _spec(float, 0.0, "costing", "carbon_price", numeric_min=0.0),
    "COSTING_UTILITY_EMISSION_FACTOR": _spec(float, 0.0, "costing", "utility_emission_factor", numeric_min=0.0),
    # A leap year's hours at most (review finding 78).
    "COSTING_ANNUAL_OP_TIME": _spec(float, 8300.0, "costing", "annual_op_time", numeric_min=0.0, numeric_max=8784.0, positive=True),
    "COSTING_HX_UNIT_COST": _spec(float, 0.0, "costing", "hx_unit_cost", numeric_min=0.0),
    "COSTING_HX_AREA_COEFF": _spec(float, 10000.0, "costing", "hx_area_coeff", numeric_min=0.0),
    "COSTING_HX_AREA_EXP": _spec(float, 0.6, "costing", "hx_area_exp", numeric_min=0.0),
    "COSTING_DISCOUNT_RATE": _spec(float, 0.07, "costing", "discount_rate", numeric_min=0.0),
    "COSTING_SERVICE_LIFE": _spec(float, 20.0, "costing", "service_life", numeric_min=1.0),
    "COSTING_HPR_ELE_PRICE": _spec(float, 100.0, "costing", "hpr_ele_price", numeric_min=0.0),
    # Every electricity price's emission factor: the grid is one grid.
    "COSTING_ELE_EMISSION_FACTOR": _spec(float, 0.0, "costing", "ele_emission_factor", numeric_min=0.0),
    # HPR prices, relative to the electricity price.
    "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": _spec(float | None, None, "costing", "hpr_price_ratio_heat_to_ele", numeric_min=0.0),
    # None: the price and factor of the case's utility that rejects heat to
    # ambient (review 2026-12-16 finding 22).
    "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": _spec(float | None, None, "costing", "hpr_price_ratio_cooling_water_to_ele", numeric_min=0.0),
    "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": _spec(float | None, None, "costing", "hpr_cooling_water_emission_factor", numeric_min=0.0),
    # Default cold utilities: cooling water, then refrigeration below it.
    "COSTING_HPR_COOLING_WATER_TEMPERATURE": _spec(float, 25.0, "costing", "hpr_cooling_water_temperature"),
    "COSTING_HPR_COOLING_WATER_DT_MIN": _spec(float, 5.0, "costing", "hpr_cooling_water_dt_min", numeric_min=0.0),
    "COSTING_HPR_REFRIGERATION_ETA_II": _spec(float, 0.4, "costing", "hpr_refrigeration_eta_ii", numeric_min=0.0, positive=True),
    "COSTING_HPR_REFRIGERATION_DT": _spec(float, 5.0, "costing", "hpr_refrigeration_dt", numeric_min=0.0),
    "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": _spec(float, 0.0, "costing", "hpr_refrigeration_emission_factor", numeric_min=0.0),
    # Installed HPR capital is priced from its components (Ommen et al. 2015,
    # scaled to the IEA HPT Annex 68 level); see heat_pumps/common/capital.py.
    "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": _spec(bool, True, "costing", "hpr_capital_recovery_enabled"),
    # Installed capital of the default utilities the heat pump displaces, per
    # kW of capacity, annualised with the same capital recovery factor.
    "COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED": _spec(bool, False, "costing", "hpr_utility_capital_recovery_enabled"),
    "COSTING_HPR_HOT_UTILITY_CAPITAL_COST": _spec(float, 750.0, "costing", "hpr_hot_utility_capital_cost", numeric_min=0.0),
    "COSTING_HPR_REFRIGERATION_CAPITAL_COST": _spec(float, 1500.0, "costing", "hpr_refrigeration_capital_cost", numeric_min=0.0),
    # ORC prices and installed capital: C = F_inst * C_eq * (W_net / 1 MW)^exp
    # per unit, about $3,000/kW installed at 1 MW (2025 USD, +/-30 %).
    # None: COSTING_HPR_ELE_PRICE (domain/configuration.py:_build_groups).
    "COSTING_ORC_ELE_PRICE": _spec(float | None, None, "costing", "orc_ele_price", numeric_min=0.0),
    # None: the case's cooling, as the heat pump's (review finding 22).
    "COSTING_ORC_COOLING_PRICE": _spec(float | None, None, "costing", "orc_cooling_price", numeric_min=0.0),
    "COSTING_ORC_COOLING_EMISSION_FACTOR": _spec(float | None, None, "costing", "orc_cooling_emission_factor", numeric_min=0.0),
    "COSTING_ORC_EQUIPMENT_COST": _spec(float, 2.3e6, "costing", "orc_equipment_cost", numeric_min=0.0),
    "COSTING_ORC_INSTALLATION_FACTOR": _spec(float, 1.3, "costing", "orc_installation_factor", numeric_min=0.0),
    "COSTING_ORC_COST_EXP": _spec(float, 0.75, "costing", "orc_cost_exp", numeric_min=0.0),
    "COSTING_ORC_CAPITAL_RECOVERY_ENABLED": _spec(bool, True, "costing", "orc_capital_recovery_enabled"),

    # HEN synthesis.
    # None: set by the search width or depth.
    "HENS_SEARCH_WIDTH": _spec(int, 1, "hens", "search_width", numeric_min=0.0, numeric_max=3.0),
    "HENS_SEARCH_DEPTH": _spec(int, 1, "hens", "search_depth", numeric_min=0.0, numeric_max=4.0),
    "HENS_DESIGN_BASIS": _spec(str, "median", "hens", "design_basis", validator=partial(_string_choice, choices=HENS_DESIGN_BASIS_VALUES)),
    "HENS_BASIS_CLUSTERS": _spec(int, 1, "hens", "basis_clusters", numeric_min=1.0),
    "HENS_BASIS_ACTIVE_SHARE": _spec(float, 0.5, "hens", "basis_active_share", numeric_min=0.0, numeric_max=1.0, positive=True, validator=_share_in_unit_interval),
    "HENS_BASIS_CANDIDATES": _spec(str, "dominant", "hens", "basis_candidates", validator=partial(_string_choice, choices=HENS_BASIS_CANDIDATES_VALUES)),
    "HENS_OVERDESIGN_PERCENTAGE": _spec(float | str | None, None, "hens", "overdesign_percentage", validator=_overdesign_margin),
    "HENS_OVERDESIGN_MAX": _spec(float, 50.0, "hens", "overdesign_max", numeric_min=0.0),
    "HENS_DT_CONT_MULTIPLIERS": _spec(List[float] | None, None, "hens", "dt_cont_multipliers", validator=_positive_float_grid_or_none),
    "HENS_DERIVATIVE_THRESHOLDS": _spec(List[float], [0.5], "hens", "derivative_thresholds", validator=_positive_float_grid),
    "HENS_MIN_EXCHANGER_APPROACH_SHARE": _spec(float, 0.25, "hens", "min_exchanger_approach_share", numeric_min=0.0, numeric_max=1.0, below_max=True, validator=_share_below_one),
    "HENS_PDM_STAGE_PAIR_LIMIT": _spec(int | None, None, "hens", "pdm_stage_pair_limit", numeric_min=0.0, numeric_max=12.0),
    "HENS_PDM_STAGES": _spec(List[int] | None, None, "hens", "pdm_stages", validator=_stage_pair_or_none),
    "HENS_PDM_MIN_UNIT_NETWORKS": _spec(int, 0, "hens", "pdm_min_unit_networks", numeric_min=0.0),
    "HENS_PDM_EXTRA_UNIT_NETWORKS": _spec(int, 0, "hens", "pdm_extra_unit_networks", numeric_min=0.0),
    "HENS_HEURISTIC_PDM_NETWORKS": _spec(int | None, None, "hens", "heuristic_pdm_networks", numeric_min=0.0),
    "HENS_HEURISTIC_PDM_EVOLUTION_SEEDS": _spec(int | None, None, "hens", "heuristic_pdm_evolution_seeds", numeric_min=0.0),
    "HENS_PDM_MILP": _spec(bool | None, None, "hens", "pdm_milp"),
    "HENS_UTILITY_PLACEMENT": _spec(str, "auto", "hens", "utility_placement", validator=partial(_string_choice, choices=HENS_UTILITY_PLACEMENT_VALUES)),
    "HENS_UTILITY_SLICES": _spec(bool, True, "hens", "utility_slices"),
    "HENS_FORBIDDEN_MATCHES": _spec(List[List[str]], [], "hens", "forbidden_matches", validator=_name_pairs),
    "HENS_HEAT_PUMP_STREAM_EXCHANGERS": _spec(int, 2, "hens", "heat_pump_stream_exchangers", numeric_min=1.0),
    "HENS_HEAT_PUMP_FREE": _spec(bool, True, "hens", "heat_pump_free"),
    "HENS_HEAT_PUMP_TEMPERATURE_RANGE": _spec(float, 10.0, "hens", "heat_pump_temperature_range", numeric_min=0.0),
    "HENS_HEAT_PUMP_SIZE_RANGE": _spec(float, 0.25, "hens", "heat_pump_size_range", numeric_min=0.0, numeric_max=1.0, below_max=True, validator=_share_below_one),
    "HENS_HEAT_PUMP_PASSES": _spec(int, 15, "hens", "heat_pump_passes", numeric_min=1.0),
    "HENS_HEAT_PUMP_TOLERANCE_TEMPERATURE": _spec(float, 0.1, "hens", "heat_pump_tolerance_temperature", numeric_min=0.0, positive=True, validator=_positive_float),
    "HENS_HEAT_PUMP_TOLERANCE_SIZE": _spec(float, 0.001, "hens", "heat_pump_tolerance_size", numeric_min=0.0, positive=True, validator=_positive_float),
    "HENS_HEAT_PUMP_COST_TOLERANCE": _spec(float, 0.01, "hens", "heat_pump_cost_tolerance", numeric_min=0.0, numeric_max=1.0, below_max=True, validator=_share_below_one),
    "HENS_SITE_LEVELS": _spec(str, "given", "hens", "site_levels", validator=partial(_string_choice, choices=HENS_SITE_LEVELS_VALUES)),
    "HENS_SITE_LEVEL_COUNTS": _spec(List[int], [2, 3, 4, 5], "hens", "site_level_counts", validator=_site_level_counts),
    "HENS_SITE_LEVEL_EARLY_STOP": _spec(bool, False, "hens", "site_level_early_stop"),
    "HENS_SITE_LEVEL_STEP": _spec(float, 5.0, "hens", "site_level_step", numeric_min=0.0),
    "HENS_SITE_LEVEL_STEP_MIN": _spec(float, 1.0, "hens", "site_level_step_min", numeric_min=0.0, positive=True, validator=_positive_float),
    "HENS_SITE_TIME_LIMIT": _spec(float | None, None, "hens", "site_time_limit", numeric_min=0.0, positive=True, validator=_positive_float_or_none),
    "HENS_SITE_LETDOWN_PRICE": _spec(float, 0.0, "hens", "site_letdown_price", numeric_min=0.0),
    "HENS_SITE_LEVEL_HOLDS": _spec(str, "relaxed", "hens", "site_level_holds", validator=partial(_string_choice, choices=HENS_SITE_LEVEL_HOLDS_VALUES)),
    "HENS_EVOLUTION_LEVEL_HOLDS": _spec(str, "none", "hens", "evolution_level_holds", validator=partial(_string_choice, choices=HENS_EVOLUTION_LEVEL_HOLDS_VALUES)),
    "HENS_RETROFIT_LOOPS": _spec(bool, True, "hens", "retrofit_loops"),
    "HENS_TDM_PARENT_LIMIT": _spec(int | None, None, "hens", "tdm_parent_limit", numeric_min=1.0),
    "HENS_STAGE_PACKING": _spec(str, "auto", "hens", "stage_packing", validator=partial(_string_choice, choices=HENS_STAGE_PACKING_VALUES)),
    "HENS_STAGE_SELECTION": _spec(List[int], [1, 2, 3], "hens", "stage_selection", validator=_positive_unique_int_grid),
    "HENS_SOLVER_PDM": _spec(str, "highs", "hens", "solver_pdm", validator=_non_empty_string),
    "HENS_SOLVER_TDM": _spec(str, "couenne", "hens", "solver_tdm", validator=_non_empty_string),
    "HENS_SOLVER_EVM": _spec(str, "ipopt-pyomo", "hens", "solver_evm", validator=_non_empty_string),
    "HENS_SOLVER_OPTIONS_PDM": _spec(dict[str, Any], {}, "hens", "solver_options_pdm", validator=_solver_options),
    "HENS_SOLVER_OPTIONS_TDM": _spec(dict[str, Any], {}, "hens", "solver_options_tdm", validator=_solver_options),
    "HENS_SOLVER_OPTIONS_EVM": _spec(dict[str, Any], {}, "hens", "solver_options_evm", validator=_solver_options),
    "HENS_SOLVE_TOLERANCE": _spec(float, 1e-3, "hens", "solve_tolerance", numeric_min=0.0, positive=True, validator=_positive_float),
    "HENS_MAX_PARALLEL": _spec(int, 1, "hens", "max_parallel", numeric_min=1.0, validator=_positive_int),
    "HENS_EVM_N_AD_BRANCHES": _spec(int | None, None, "hens", "evm_n_ad_branches", numeric_min=1.0, validator=_positive_int_or_none),
    "HENS_EVM_N_RM_BRANCHES": _spec(int | None, None, "hens", "evm_n_rm_branches", numeric_min=1.0, validator=_positive_int_or_none),
    "HENS_EVM_BEAM_WIDTH": _spec(int, 4, "hens", "evm_beam_width", numeric_min=1.0, validator=_positive_int),
    "HENS_LOG_LEVEL": _spec(str, "INFO", "hens", "log_level", validator=_non_empty_string),
    "HENS_OUTPUT_FOLDER": _spec(str, "", "hens", "output_folder", validator=_string),
    "HENS_OUTPUT_FORMATS": _spec(List[str], [], "hens", "output_formats", validator=partial(_string_choice_grid, choices=HENS_OUTPUT_FORMAT_VALUES, allow_empty=True)),
    "HENS_RUN_ID": _spec(str, "default", "hens", "run_id", validator=_run_id),
    "HENS_BEST_SOLUTIONS_TO_SAVE": _spec(int, 1, "hens", "best_solutions_to_save", numeric_min=1.0, validator=_positive_int),
    # Heat pump and refrigeration.
    "HPR_TYPE": _spec(str, HeatPumpAndRefrigerationCycle.CascadeCarnot.value, "hpr", "type", enum_cls=HeatPumpAndRefrigerationCycle, validator=_hpr_type),
    "HPR_LOAD_MODE": _spec(str, "fraction", "hpr", "load_mode", validator=partial(_string_choice, choices=HPR_LOAD_MODE_VALUES)),
    "HPR_LOAD_FRACTION": _spec(float, 1.0, "hpr", "load_fraction", numeric_min=0.0, numeric_max=1.0),
    "HPR_LOAD_DUTY": _spec(float | None, None, "hpr", "load_duty", numeric_min=0.0),
    "HPR_LOAD_PERIOD_VALUES": _spec(dict[str, float], {}, "hpr", "load_period_values", validator=partial(_float_mapping, numeric_min=0.0)),
    "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": _spec(bool, False, "hpr", "multiperiod_optimization_enabled"),
    "HPR_ENFORCE_HEATING_DUTY": _spec(bool, False, "hpr", "enforce_heating_duty"),
    "HPR_OBJECTIVE": _spec(str, "auto", "hpr", "objective", validator=partial(_string_choice, choices=HPR_OBJECTIVE_VALUES)),
    "HPR_CAPITAL_BUDGET": _spec(float | None, None, "hpr", "capital_budget", numeric_min=0.0),
    "HPR_TURNDOWN_DUTY": _spec(float, 0.25, "hpr", "turndown_duty", numeric_min=0.0, numeric_max=1.0),
    "HPR_TURNDOWN_PRESSURE_RATIO": _spec(float, 0.25, "hpr", "turndown_pressure_ratio", numeric_min=0.0, numeric_max=1.0),
    "HPR_SIZE_SEARCH_EVALUATIONS": _spec(int, 24, "hpr", "size_search_evaluations", numeric_min=0.0),
    "HPR_U_TWO_PHASE": _spec(float, 2000.0, "hpr", "u_two_phase", numeric_min=0.0, positive=True),
    "HPR_U_LIQUID": _spec(float, 1000.0, "hpr", "u_liquid", numeric_min=0.0, positive=True),
    "HPR_U_GAS": _spec(float, 400.0, "hpr", "u_gas", numeric_min=0.0, positive=True),
    "HPR_U_AIR": _spec(float, 50.0, "hpr", "u_air", numeric_min=0.0, positive=True),
    "HPR_REFRIGERANTS": _spec(List[str], ["water", "ammonia"], "hpr", "refrigerants"),
    "HPR_REFRIGERANT_SORT_ENABLED": _spec(bool, True, "hpr", "refrigerant_sort_enabled"),
    "HPR_MVR_FLUIDS": _spec(List[str], [], "hpr", "mvr_fluids", validator=_mvr_cascade_fluids),
    "HPR_MVR_COUNT": _spec(int, 1, "hpr", "mvr_count", numeric_min=1.0),
    "HPR_MVR_ETA_COMP": _spec(float, 0.7, "hpr", "mvr_eta_comp", numeric_min=0.0, numeric_max=1.0, positive=True),
    "HPR_MVR_COMPRESSOR_MODEL": _spec(str, "constant", "hpr", "mvr_compressor_model", validator=_compressor_model),
    "HPR_MVR_ETA_MOTOR": _spec(float, 0.95, "hpr", "mvr_eta_motor", numeric_min=0.0, numeric_max=1.0, positive=True),
    "HPR_N_COND": _spec(int, 3, "hpr", "n_cond", numeric_min=0.0),
    "HPR_N_EVAP": _spec(int, 2, "hpr", "n_evap", numeric_min=0.0),
    "HPR_ETA_COMP": _spec(float, 0.7, "hpr", "eta_comp", numeric_min=0.0, numeric_max=1.0, positive=True),
    "HPR_ETA_MOTOR": _spec(float, 0.95, "hpr", "eta_motor", numeric_min=0.0, numeric_max=1.0, positive=True),
    "HPR_COMPRESSOR_MODEL": _spec(str, "constant", "hpr", "compressor_model", validator=_compressor_model),
    "HPR_ETA_EXP": _spec(float, 0.7, "hpr", "eta_exp", numeric_min=0.0, numeric_max=1.0),
    "HPR_ETA_II_CARNOT": _spec(float, 0.5, "hpr", "eta_ii_carnot", numeric_min=0.0, numeric_max=1.0, positive=True),
    "HPR_HE_ETA_II_CARNOT": _spec(float, 0.5, "hpr", "he_eta_ii_carnot", numeric_min=0.0, numeric_max=1.0),
    "HPR_INTEGRATED_EXPANDER_ENABLED": _spec(bool, False, "hpr", "integrated_expander_enabled"),
    "HPR_DT_CONT": _spec(float, 1.0, "hpr", "dt_cont", numeric_min=0.0),
    "HPR_DT_IHX": _spec(float, 5.0, "hpr", "dt_ihx", numeric_min=0.0),
    "HPR_DT_CASCADE_HX": _spec(float, 5.0, "hpr", "dt_cascade_hx", numeric_min=0.0),
    "HPR_AMBIENT_AIR_ENABLED": _spec(bool, True, "hpr", "ambient_air_enabled"),
    "HPR_DT_ENV_CONT": _spec(float, 10.0, "hpr", "dt_env_cont", numeric_min=0.0),
    "HPR_MAX_PRESSURE_RATIO": _spec(float, 15.0, "hpr", "max_pressure_ratio", numeric_min=1.0),
    "HPR_MAX_DISCHARGE_SUPERHEAT": _spec(float, 50.0, "hpr", "max_discharge_superheat", numeric_min=0.0),
    "HPR_MAX_DISCHARGE_PRESSURE": _spec(float, 60.0, "hpr", "max_discharge_pressure", numeric_min=0.0, positive=True),
    "HPR_MAX_DISCHARGE_PRESSURE_CO2": _spec(float, 140.0, "hpr", "max_discharge_pressure_co2", numeric_min=0.0, positive=True),
    "HPR_MIN_STAGE_LIFT": _spec(float, 20.0, "hpr", "min_stage_lift", numeric_min=0.0),
    "HPR_MIN_MVR_STAGE_LIFT": _spec(float, 5.0, "hpr", "min_mvr_stage_lift", numeric_min=0.0),
    "HPR_MAX_CARNOT_LIFT": _spec(float | None, 140.0, "hpr", "max_carnot_lift", numeric_min=0.0, positive=True),
    "HPR_SCREEN_MIN_SUCTION_PRESSURE": _spec(float, 0.5, "hpr", "screen_min_suction_pressure", numeric_min=0.0),
    "HPR_SCREEN_CRITICAL_MARGIN": _spec(float, 5.0, "hpr", "screen_critical_margin", numeric_min=0.0),
    "HPR_SCREEN_MAX_STAGE_LIFT": _spec(float, 70.0, "hpr", "screen_max_stage_lift", numeric_min=0.0),
    "HPR_SCREEN_LEVEL_TOLERANCE": _spec(float, 5.0, "hpr", "screen_level_tolerance", numeric_min=0.0),
    "HPR_MAX_MULTISTART": _spec(int, 5, "hpr", "max_multistart", numeric_min=0.0),
    "HPR_SEARCH_SEED": _spec(int, 0, "hpr", "search_seed", numeric_min=0.0),
    "HPR_ETA_PENALTY": _spec(float, 0.001, "hpr", "eta_penalty", numeric_min=0.0),
    "HPR_RHO_PENALTY": _spec(float, 10.0, "hpr", "rho_penalty", numeric_min=0.0),
    "HPR_BB_MINIMISER": _spec(str, BB_Minimiser.CMAES.value, "hpr", "bb_minimiser", enum_cls=BB_Minimiser),
    "HPR_INITIALISE_SIMULATED_CYCLE": _spec(bool, True, "hpr", "initialise_simulated_cycle"),

    # Organic Rankine cycle (ORC) on the surplus below the pinch.
    "ORC_MODEL": _spec(str, "carnot", "orc", "model", validator=partial(_string_choice, choices=frozenset({"carnot", "simulated"}))),
    "ORC_N_STAGES": _spec(int, 1, "orc", "n_stages", numeric_min=1.0),
    "ORC_ETA_II_CARNOT": _spec(float, 0.5, "orc", "eta_ii_carnot", numeric_min=0.0, numeric_max=1.0, positive=True),
    "ORC_DT_CONT": _spec(float, 1.0, "orc", "dt_cont", numeric_min=0.0),
    "ORC_T_COND": _spec(float, 30.0, "orc", "t_cond", validator=_above_absolute_zero),
    "ORC_MIN_LIFT": _spec(float, 10.0, "orc", "min_lift", numeric_min=0.0),
    "ORC_LOAD_FRACTION": _spec(float, 1.0, "orc", "load_fraction", numeric_min=0.0, numeric_max=1.0),
    "ORC_MAX_MULTISTART": _spec(int, 5, "orc", "max_multistart", numeric_min=1.0),
    "ORC_BB_MINIMISER": _spec(str, BB_Minimiser.DA.value, "orc", "bb_minimiser", enum_cls=BB_Minimiser),
    # Simulated (CoolProp) cycle.
    "ORC_FLUIDS": _spec(List[str], ["R1233zd(E)", "R1234ze(E)", "Isopentane", "n-Pentane", "Toluene"], "orc", "fluids", validator=_non_empty_names),
    "ORC_ETA_TURBINE": _spec(float, 0.8, "orc", "eta_turbine", numeric_min=0.0, numeric_max=1.0, positive=True),
    "ORC_ETA_PUMP": _spec(float, 0.7, "orc", "eta_pump", numeric_min=0.0, numeric_max=1.0, positive=True),
    "ORC_MAX_SUPERHEAT": _spec(float, 20.0, "orc", "max_superheat", numeric_min=0.0),
    "ORC_RECUPERATOR_ENABLED": _spec(bool, False, "orc", "recuperator_enabled"),
    "ORC_DT_RECUPERATOR": _spec(float, 10.0, "orc", "dt_recuperator", numeric_min=0.0),
    "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": _spec(bool, False, "orc", "multiperiod_optimization_enabled"),
    "ORC_OBJECTIVE": _spec(str, "auto", "orc", "objective", validator=partial(_string_choice, choices=ORC_OBJECTIVE_VALUES)),
    "ORC_CAPITAL_BUDGET": _spec(float | None, None, "orc", "capital_budget", numeric_min=0.0),

    # Direct process MVR and power cogeneration.
    "PROCESS_MVR_ETA_COMP": _spec(float, 0.7, "process_mvr", "eta_comp", numeric_min=0.0, numeric_max=1.0, positive=True),
    "PROCESS_MVR_ETA_MOTOR": _spec(float, 0.95, "process_mvr", "eta_motor", numeric_min=0.0, numeric_max=1.0, positive=True),
    "POWER_TURBINE_WORK_ENABLED": _spec(bool, False, "power", "turbine_work_enabled"),
    "POWER_TURB_T_IN": _spec(float, 450.0, "power", "turb_t_in"),
    "POWER_TURB_P_IN": _spec(float, 90.0, "power", "turb_p_in", numeric_min=0.0, positive=True),
    "POWER_MIN_EFF": _spec(float, 0.1, "power", "min_eff", numeric_min=0.0, positive=True),
    "POWER_LOAD_FRACTION": _spec(float, 1.0, "power", "load_fraction", numeric_min=0.0),
    "POWER_ETA_MECH": _spec(float, 1.0, "power", "eta_mech", numeric_min=0.0, positive=True),
    "POWER_TURB_MODEL": _spec(str, TurbineModel.MEDINA_FLORES.value, "power", "turb_model", enum_cls=TurbineModel),
    "POWER_HIGH_P_COND_FLASH_ENABLED": _spec(bool, False, "power", "high_p_cond_flash_enabled"),
    # None: COSTING_HPR_ELE_PRICE.
    "POWER_ELE_PRICE": _spec(float | None, None, "power", "ele_price", numeric_min=0.0),
}
# fmt: on

INTERNAL_METHOD_OPTION_KEYS = frozenset({"HPR_TYPE", "ORC_MODEL", "POWER_TURB_MODEL"})
# Options that are gone but that a stored case may still hold, and what holds
# instead: such a case loads without them, with a warning.
REMOVED_OPTIONS = {
    "POWER_BOILER_EFFICIENCY": (
        "the heat behind a turbine's power costs the steam's own price, "
        "which pays for the boiler already"
    ),
}
# What the price of steam reads in a case with a turbine
# (POWER_TURBINE_WORK_ENABLED), besides the options fixed when it is loaded.
STEAM_PRICE_OPTION_KEYS = frozenset(
    {
        "COSTING_ELE_EMISSION_FACTOR",
        "POWER_ELE_PRICE",
        "POWER_ETA_MECH",
        "POWER_HIGH_P_COND_FLASH_ENABLED",
        "POWER_LOAD_FRACTION",
        "POWER_MIN_EFF",
        "POWER_TURB_P_IN",
        "POWER_TURB_T_IN",
    }
)
# What a case's utilities are prepared with: what rejecting heat to ambient
# costs, whether a default cooler stands beside the given ones, and the price
# and the emission factor of one that gives none.
UTILITY_OPTION_KEYS = frozenset(
    {
        "COSTING_CARBON_PRICE",
        "COSTING_HPR_ELE_PRICE",
        "COSTING_UTILITY_EMISSION_FACTOR",
        "COSTING_UTILITY_PRICE",
        "DIRECT_UTILITY_ORDER",
        "ENV_TEMPERATURE",
    }
)
USER_CONFIG_FIELD_SPECS: dict[str, ConfigurationFieldSpec] = {
    name: spec
    for name, spec in CONFIG_FIELD_SPECS.items()
    if name not in INTERNAL_METHOD_OPTION_KEYS
}


def configuration_group(name: str) -> str:
    """Return the workspace group name for a configuration field."""
    spec = CONFIG_FIELD_SPECS.get(name)
    if spec is None:
        return "problem"
    return spec.group


def configuration_option_status(name: str) -> ConfigurationOptionStatus:
    """Classify one configuration option key by runtime support status."""
    if name in USER_CONFIG_FIELD_SPECS:
        spec = USER_CONFIG_FIELD_SPECS[name]
        return ConfigurationOptionStatus(name=name, runtime_status=spec.runtime_status)
    return ConfigurationOptionStatus(name=name, runtime_status="dead")


def configuration_field_support_level(name: str) -> str:
    """Return the frontend support level for one editable config field."""
    group = configuration_group(name)
    return (
        "stable"
        if group
        in {
            "problem",
            "input_units",
            "output_units",
            "reporting",
            "thermal",
            "targeting",
        }
        else "advanced"
    )


def validate_configuration_options(options: dict) -> dict:
    """Validate user-provided configuration option keys and values."""
    return _validate_configuration_options(options, allow_method_selectors=False)


def validate_internal_configuration_options(
    options: dict, *, stored: Mapping[str, Any] | None = None
) -> dict:
    """Validate call-local overrides, including private method selectors, over
    the ``stored`` options of the case they are for. One that names another
    HPR_LOAD_MODE than the case sets the case's own load back."""
    return _validate_configuration_options(
        options, allow_method_selectors=True, stored=stored
    )


def _validate_configuration_options(
    options: dict,
    *,
    allow_method_selectors: bool,
    stored: Mapping[str, Any] | None = None,
) -> dict:
    if not isinstance(options, dict):
        raise ValueError("Configuration options must be provided as a dict.")

    for name in REMOVED_OPTIONS.keys() & options.keys():
        warnings.warn(
            f"{name} is no longer an option and is left out: {REMOVED_OPTIONS[name]}.",
            UserWarning,
            stacklevel=2,
        )
    options = {key: v for key, v in options.items() if key not in REMOVED_OPTIONS}
    supported = (
        CONFIG_FIELD_SPECS if allow_method_selectors else USER_CONFIG_FIELD_SPECS
    )
    dead_keys = sorted(str(key) for key in options if str(key) not in supported)
    if dead_keys:
        raise ValueError(f"Unknown configuration option(s): {', '.join(dead_keys)}.")

    validated = {
        str(key): (
            CustomCompressorModel.wrap(value)
            if allow_method_selectors
            and str(key) in HPR_COMPRESSOR_MODEL_KEYS
            and callable(value)
            else _validate_configuration_option_value(str(key), value)
        )
        for key, value in options.items()
    }
    defaults = {name: spec.default for name, spec in CONFIG_FIELD_SPECS.items()}
    held = defaults | dict(stored or {})
    mode = held["HPR_LOAD_MODE"]
    if stored:
        refuse_a_fraction_beside(mode, options)
    if stored and validated.get("HPR_LOAD_MODE", mode) != mode:
        loads = ("HPR_LOAD_FRACTION", "HPR_LOAD_DUTY", "HPR_LOAD_PERIOD_VALUES")
        validated = {key: defaults[key] for key in loads} | validated
    effective_options = held | validated
    _validate_hpr_load_options(
        effective_options, provided_keys=set(validated) | set(stored or ())
    )
    _validate_period_options(effective_options)
    return validated


# The period id of the period-weighted summary row.
RESERVED_PERIOD_ID = "weighted_average"


def _validate_period_options(options: dict) -> None:
    """Require unique, non-empty period ids and one weight or one per period."""
    period_ids = [str(item) for item in options["PROBLEM_PERIOD_IDS"]]
    if not period_ids:
        raise ValueError("PROBLEM_PERIOD_IDS must list at least one period.")
    if any(not period_id.strip() for period_id in period_ids):
        raise ValueError("PROBLEM_PERIOD_IDS must not contain empty ids.")
    if RESERVED_PERIOD_ID in period_ids:
        # The summary's period-weighted row carries that id (review finding
        # 78).
        raise ValueError(
            f"PROBLEM_PERIOD_IDS: {RESERVED_PERIOD_ID!r} is reserved for the "
            "period-weighted summary row; rename that period."
        )
    duplicates = sorted({item for item in period_ids if period_ids.count(item) > 1})
    if duplicates:
        raise ValueError(
            f"PROBLEM_PERIOD_IDS must be unique; repeated: {', '.join(duplicates)}."
        )
    weights = options["PROBLEM_PERIOD_WEIGHTS"]
    if len(weights) > len(period_ids):
        raise ValueError(
            f"PROBLEM_PERIOD_WEIGHTS has {len(weights)} values for "
            f"{len(period_ids)} periods."
        )
    if 1 < len(weights) < len(period_ids):
        # One weight means equal weighting; a partial list is a mistake that
        # padding would hide (e.g. hours per year padded with 1).
        missing = ", ".join(period_ids[len(weights) :])
        raise ValueError(
            f"PROBLEM_PERIOD_WEIGHTS is missing weights for period(s): {missing}. "
            "Give a weight for every period, or a single weight to weight all "
            "periods equally."
        )


def validate_configuration_option_value(name: str, value: Any) -> Any:
    """Validate one supported configuration value."""
    if name not in USER_CONFIG_FIELD_SPECS:
        raise ValueError(f"Unknown configuration option: {name}.")
    return _validate_configuration_option_value(name, value)


def _validate_configuration_option_value(name: str, value: Any) -> Any:
    spec = CONFIG_FIELD_SPECS[name]
    if spec.validator is not None:
        return spec.validator(name, value)
    if spec.enum_cls is not None:
        value = _enum_value(name, value, spec.enum_cls)
    return _coerce_annotation_value(name, value, spec)


def input_unit_options_to_map(options: Mapping[str, Any]) -> dict[str, str]:
    """Return unit-system input overrides from flat explicit unit options."""
    return {
        "temperature": str(options["INPUT_UNIT_TEMPERATURE"]),
        "pressure": str(options["INPUT_UNIT_PRESSURE"]),
        "enthalpy": str(options["INPUT_UNIT_ENTHALPY"]),
        "heat_flow": str(options["INPUT_UNIT_HEAT_FLOW"]),
        "delta_temperature": str(options["INPUT_UNIT_DELTA_T"]),
        "temperature_difference": str(options["INPUT_UNIT_DELTA_T"]),
        "heat_transfer_coefficient": str(options["INPUT_UNIT_HTC"]),
        "utility_price": str(options["INPUT_UNIT_PRICE"]),
        "price": str(options["INPUT_UNIT_PRICE"]),
    }


def output_unit_options_to_map(options: Mapping[str, Any]) -> dict[str, str]:
    """Return unit-system output overrides from flat explicit unit options."""
    return {
        "heat_flow": str(options["OUTPUT_UNIT_HEAT_FLOW"]),
        "temperature": str(options["OUTPUT_UNIT_TEMPERATURE"]),
        "percent": str(options["OUTPUT_UNIT_PERCENT"]),
        "fraction": str(options["OUTPUT_UNIT_PERCENT"]),
        "utility_cost": str(options["OUTPUT_UNIT_UTILITY_COST"]),
        "work_target": str(options["OUTPUT_UNIT_WORK"]),
        "area": str(options["OUTPUT_UNIT_AREA"]),
        "capital_cost": str(options["OUTPUT_UNIT_CAPITAL_COST"]),
        "currency": str(options["OUTPUT_UNIT_CAPITAL_COST"]),
        "annual_cost": str(options["OUTPUT_UNIT_ANNUAL_COST"]),
        "exergy": str(options["OUTPUT_UNIT_EXERGY"]),
        "cop": str(options["OUTPUT_UNIT_HPR_COP"]),
        "dimensionless": str(options["OUTPUT_UNIT_HPR_COP"]),
    }


def _coerce_annotation_value(
    name: str,
    value: Any,
    spec: ConfigurationFieldSpec,
) -> Any:
    annotation = spec.annotation
    origin = get_origin(annotation)
    args = get_args(annotation)

    if _is_optional(annotation):
        if value is None:
            return None
        annotation = next(arg for arg in args if arg is not type(None))
        return _coerce_annotation_value(
            name,
            value,
            ConfigurationFieldSpec(
                annotation=annotation,
                default=spec.default,
                group=spec.group,
                config_path=spec.config_path,
                enum_cls=None,
                numeric_min=spec.numeric_min,
                numeric_max=spec.numeric_max,
                positive=spec.positive,
                runtime_status=spec.runtime_status,
            ),
        )

    if annotation is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean.")
        return value
    if annotation is int:
        numeric = _int(name, value)
        return _check_numeric_bounds(name, numeric, spec)
    if annotation is float:
        numeric = _float(name, value)
        return _check_numeric_bounds(name, numeric, spec)
    if annotation is str:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string.")
        return value
    if origin in {list, List} or "List" in str(annotation):
        item_type = args[0] if args else Any
        return [
            _coerce_list_item(name, item, item_type, spec)
            for item in _sequence(name, value, allow_empty=True)
        ]
    if origin is dict or str(annotation).startswith("dict"):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be provided as a dict.")
        return dict(value)
    return value


def _coerce_list_item(
    name: str,
    value: Any,
    item_type: Any,
    spec: ConfigurationFieldSpec,
) -> Any:
    if item_type is float:
        return _check_numeric_bounds(name, _float(name, value), spec)
    if item_type is int:
        return _check_numeric_bounds(name, _int(name, value), spec)
    if item_type is str:
        if not isinstance(value, str):
            raise ValueError(f"{name} values must be strings.")
        return value
    return value


def _is_optional(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return origin in {UnionType, None} and type(None) in get_args(annotation)


def _enum_value(name: str, value: Any, enum_cls: type[Enum]) -> Any:
    if isinstance(value, enum_cls):
        return value.value
    allowed = {item.value for item in enum_cls}
    if value not in allowed:
        allowed_str = ", ".join(sorted(str(item) for item in allowed))
        raise ValueError(
            f"Invalid value for configuration option {name}: {value!r}. "
            f"Allowed values are: {allowed_str}."
        )
    return value


def refuse_a_fraction_beside(mode: str, options: Mapping[str, Any]) -> None:
    """Refuse an HPR_LOAD_FRACTION of ``options``, its default 1.0 too, for a case
    or a call whose load has another ``mode``. Beside an HPR_LOAD_MODE it is part
    of all the options of a case."""
    if (
        mode != "fraction"
        and options.get("HPR_LOAD_FRACTION") is not None
        and "HPR_LOAD_MODE" not in options
    ):
        raise ValueError(
            f"HPR_LOAD_FRACTION cannot be supplied when HPR_LOAD_MODE is {mode!r}."
        )


def _validate_hpr_load_options(
    options: Mapping[str, Any],
    *,
    provided_keys: set[str],
) -> None:
    mode = options.get("HPR_LOAD_MODE")
    if mode is None:
        return
    # A load at its default is not given: a case writes every option it holds.
    provided_keys = {
        key for key in provided_keys if options[key] != CONFIG_FIELD_SPECS[key].default
    }
    if mode == "fraction" and options.get("HPR_LOAD_DUTY") is not None:
        raise ValueError(
            "HPR_LOAD_DUTY cannot be supplied when HPR_LOAD_MODE is 'fraction'."
        )
    if mode == "fraction" and options.get("HPR_LOAD_PERIOD_VALUES"):
        raise ValueError(
            "HPR_LOAD_PERIOD_VALUES cannot be supplied when HPR_LOAD_MODE "
            "is 'fraction'."
        )
    if mode == "duty" and options.get("HPR_LOAD_DUTY") is None:
        raise ValueError("HPR_LOAD_DUTY is required when HPR_LOAD_MODE is 'duty'.")
    if mode == "duty" and "HPR_LOAD_FRACTION" in provided_keys:
        raise ValueError(
            "HPR_LOAD_FRACTION cannot be supplied when HPR_LOAD_MODE is 'duty'."
        )
    if mode == "duty" and options.get("HPR_LOAD_PERIOD_VALUES"):
        warnings.warn(
            "HPR_LOAD_PERIOD_VALUES is not read while HPR_LOAD_MODE is 'duty': the "
            f"load is HPR_LOAD_DUTY, {options['HPR_LOAD_DUTY']:g} kW, in every period.",
            UserWarning,
            stacklevel=2,
        )
    if mode == "period_values" and not options.get("HPR_LOAD_PERIOD_VALUES"):
        raise ValueError(
            "HPR_LOAD_PERIOD_VALUES is required when HPR_LOAD_MODE is 'period_values'."
        )
    if mode == "period_values" and "HPR_LOAD_FRACTION" in provided_keys:
        raise ValueError(
            "HPR_LOAD_FRACTION cannot be supplied when HPR_LOAD_MODE "
            "is 'period_values'."
        )
    if mode == "period_values" and "HPR_LOAD_DUTY" in provided_keys:
        raise ValueError(
            "HPR_LOAD_DUTY cannot be supplied when HPR_LOAD_MODE is 'period_values'."
        )
