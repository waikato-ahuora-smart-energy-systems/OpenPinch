"""Shared resolution of public workflow arguments and their provenance."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from difflib import get_close_matches
from types import MappingProxyType
from typing import Any, Mapping

from ...domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    REMOVED_OPTIONS,
    STEAM_PRICE_OPTION_KEYS,
    USER_CONFIG_FIELD_SPECS,
    UTILITY_OPTION_KEYS,
    validate_internal_configuration_options,
)
from ...domain.enums import TurbineModel


class _MissingArgument:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _MissingArgument()

# Options consumed while the zone tree and its streams are built: input units,
# problem structure, the defaults filled into streams and utilities, the
# efficiencies its process components are solved with, and the switch that
# prices steam at the power it makes.
LOAD_TIME_OPTION_KEYS = frozenset(
    name
    for name, spec in CONFIG_FIELD_SPECS.items()
    if spec.group in {"problem", "input_units", "process_mvr"}
) | {
    "POWER_TURBINE_WORK_ENABLED",
    "THERMAL_DT_CONT",
    "THERMAL_DT_PHASE_CHANGE",
    "THERMAL_HTC",
}


@dataclass(frozen=True)
class ArgumentSpec:
    """Map one descriptive public argument to a flat configuration option."""

    option_key: str
    default: Any = MISSING


@dataclass(frozen=True)
class EffectiveArguments:
    """Resolved invocation values with immutable provenance labels."""

    values: Mapping[str, Any]
    provenance: Mapping[str, str]


def resolve_effective_arguments(
    specs: Mapping[str, ArgumentSpec],
    *,
    named: Mapping[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
    config_values: Mapping[str, Any] | None = None,
) -> EffectiveArguments:
    """Resolve named, advanced, configured, and default values in precedence order."""
    named = dict(named or {})
    options = dict(options or {})
    config_values = dict(config_values or {})
    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}

    for public_name, spec in specs.items():
        named_value = named.get(public_name, MISSING)
        if named_value is not MISSING:
            value, source = named_value, "named"
        elif public_name in options:
            value, source = options[public_name], "options"
        elif spec.option_key in options:
            value, source = options[spec.option_key], "options"
        elif spec.option_key in config_values:
            value, source = config_values[spec.option_key], "config"
        elif spec.default is not MISSING:
            value, source = spec.default, "default"
        else:
            continue
        values[public_name] = value
        provenance[public_name] = source

    return EffectiveArguments(
        values=MappingProxyType(values),
        provenance=MappingProxyType(provenance),
    )


def split_runtime_and_configuration_options(
    options: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate flat numerical configuration values from execution context.

    A name that is neither a configuration field nor a setting of the run
    (``RUNTIME_OPTION_KEYS``) raises ``ValueError``, with the nearest option
    there is.
    """
    from ...analysis.targeting.context import RUNTIME_OPTION_KEYS

    runtime: dict[str, Any] = {}
    configuration: dict[str, Any] = {}
    for key, value in dict(options or {}).items():
        if key in USER_CONFIG_FIELD_SPECS:
            configuration[key] = value
        elif key in CONFIG_FIELD_SPECS:
            raise ValueError(
                f"{key} is selected by a descriptive workflow method and cannot "
                "be supplied through options."
            )
        elif key in RUNTIME_OPTION_KEYS:
            runtime[key] = value
        elif key in REMOVED_OPTIONS:
            raise ValueError(f"{key} is no longer an option: {REMOVED_OPTIONS[key]}.")
        else:
            names = {
                name.upper(): name
                for name in (*USER_CONFIG_FIELD_SPECS, *sorted(RUNTIME_OPTION_KEYS))
                if not name.startswith("_")
            }
            near = get_close_matches(str(key).upper(), names, n=1)
            hint = f" Did you mean {names[near[0]]}?" if near else ""
            raise ValueError(f"{key!r} is not an option of this package.{hint}")
    return runtime, configuration


def _zones(root) -> list:
    """``root`` and every zone below it, in stable pre-order."""
    zones, stack = [], [root]
    while stack:
        zone = stack.pop()
        zones.append(zone)
        stack.extend(reversed(list(zone.subzones.values())))
    return zones


def stored_zone_settings(root) -> dict[str, tuple]:
    """What ``temporary_zone_configuration`` changes on each zone of ``root``,
    by address, for ``restore_zone_settings``."""
    return {
        zone.address: (zone.config, zone.hot_utilities, zone.cold_utilities)
        for zone in _zones(root)
    }


def restore_zone_settings(root, stored: Mapping[str, tuple]) -> None:
    """Put ``stored`` settings on the zones of ``root``: a call can leave a
    new tree, which holds the settings that it ran with."""
    for zone in _zones(root):
        zone.config, zone.hot_utilities, zone.cold_utilities = stored[zone.address]


def _utilities_for(root, overrides: Mapping[str, Any]):
    """The utilities of ``root`` prepared for ``overrides`` too, as a case that
    stores them has them, or ``None`` where none of them changes any."""
    stored = root.config
    keys = UTILITY_OPTION_KEYS
    if stored.power.turbine_work_enabled:
        keys |= STEAM_PRICE_OPTION_KEYS
    changed = {
        key: value
        for key, value in overrides.items()
        if key in keys and value != stored._values[key]
    }
    # Steam is priced with the case's turbine model: not with the one that a
    # cogeneration call names, nor with the efficiency given to that one.
    if overrides.get("POWER_TURB_MODEL") == TurbineModel.ISENTROPIC.value:
        changed.pop("POWER_MIN_EFF", None)
    if not changed or root.utility_inputs is None:
        return None
    config = deepcopy(stored)
    config.update_values(**changed)
    return root.utility_inputs.prepare(config)


@contextmanager
def temporary_zone_configuration(root, overrides: Mapping[str, Any] | None):
    """Apply validated numerical overrides to one zone tree for one invocation.

    An override that the case's utilities are prepared with has them prepared
    again for the call, from what the case gives; the zones' own are put back
    afterwards."""
    validated = validate_internal_configuration_options(
        dict(overrides or {}), stored=root.config._values
    )
    load_time = sorted(key for key in validated if key in LOAD_TIME_OPTION_KEYS)
    if load_time:
        raise ValueError(
            f"{', '.join(load_time)}: applied when the problem is loaded, its "
            "input defaults filled in and its components solved, so a per-call "
            "override cannot change it. Use update_options(...) or a workspace "
            "scenario instead."
        )
    if not validated:
        yield
        return

    zones = _zones(root)
    utilities = _utilities_for(root, validated)
    original = [
        (zone.config, zone.hot_utilities, zone.cold_utilities) for zone in zones
    ]
    try:
        for zone in zones:
            if utilities is not None:
                zone.hot_utilities = utilities.get_hot_utility_streams().copy(deep=True)
                zone.cold_utilities = utilities.get_cold_utility_streams().copy(
                    deep=True
                )
                for side in (zone.hot_utilities, zone.cold_utilities):
                    side.set_common_stream_attribute(
                        "delta_t_contribution_multiplier", zone.dt_cont_multiplier
                    )
            effective = deepcopy(zone.config)
            effective.update_values(**deepcopy(validated))
            zone.config = effective
        yield
    finally:
        for zone, (config, hot_utilities, cold_utilities) in zip(
            zones, original, strict=True
        ):
            zone.config = config
            zone.hot_utilities = hot_utilities
            zone.cold_utilities = cold_utilities


__all__ = [
    "ArgumentSpec",
    "EffectiveArguments",
    "LOAD_TIME_OPTION_KEYS",
    "MISSING",
    "resolve_effective_arguments",
    "restore_zone_settings",
    "split_runtime_and_configuration_options",
    "stored_zone_settings",
    "temporary_zone_configuration",
]
