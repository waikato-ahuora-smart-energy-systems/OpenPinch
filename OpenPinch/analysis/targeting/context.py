"""Shared helpers for service-layer orchestration."""

from __future__ import annotations

from copy import deepcopy

from ...domain.configuration_fields import STEAM_PRICE_OPTION_KEYS
from ...domain.enums import ProblemTableLabel, TargetType, ZoneType
from ...domain.stream_collection import StreamCollection
from ...domain.targets import IndirectIntegrationTarget, UtilitySummaryTarget
from ...domain.zone import Zone
from ..numerics import get_period_index
from .grand_composite import get_seperated_gcc_heat_load_profiles


def record_selected_period(zone: Zone, args: dict | None) -> tuple[int, str | None]:
    """Persist the selected period metadata on a prepared zone."""
    idx, sid = get_period_index(period_ids=getattr(zone, "period_ids", None), args=args)
    zone._selected_period_id = sid
    zone._selected_period_idx = idx
    return idx, sid


def place_name(zone: Zone, period_id: str | None) -> str:
    """``zone``'s address and, where the case has several periods, the period."""
    if period_id is None or len(zone.period_ids or {}) < 2:
        return zone.address
    return f"{zone.address} in period {period_id!r}"


def target_matches_requested_period(
    target,
    *,
    args: dict | None,
    period_ids,
    config=None,
) -> bool:
    """Return ``True`` when an existing target was solved for the requested period."""
    if target is None:
        return False
    if config is not None:
        previous = getattr(getattr(target, "config", None), "_values", {})
        current = config._values
        prefixes = (
            "THERMAL_",
            "DIRECT_",
            "INPUT_UNIT_",
            "OUTPUT_UNIT_",
            "COSTING_",
            "ENV_",
        )
        # With a turbine its settings price the steam that the target chose.
        turbine = STEAM_PRICE_OPTION_KEYS if config.power.turbine_work_enabled else ()
        if any(
            previous.get(key) != value
            for key, value in current.items()
            if key.startswith(prefixes) or key in turbine
        ):
            return False

    idx, sid = get_period_index(period_ids=period_ids, args=args)
    target_idx = getattr(target, "period_idx", None)
    if target_idx is not None:
        return int(target_idx) == idx

    target_sid = getattr(target, "period_id", None)
    if target_sid is not None or sid is not None:
        return target_sid == sid

    if not isinstance(args, dict):
        return True
    return "period_idx" not in args and "period_id" not in args


# The settings of a run, as against those of the case (the configuration
# fields): the only other names a call's ``options`` may hold.
RUNTIME_OPTION_KEYS = frozenset(
    {
        "period_idx",
        "period_id",
        "base_target_type",
        "_calculate_area_cost",
        "_free_level_counts",
        "_without_cooling_water",
        "_prepared_direct_profiles",
        "maximum_iterations",
        "maximum_evaluations",
        "simulation_backend",
    }
)


def apply_zone_config_overrides(zone: Zone, args: dict | None) -> None:
    """Reject broad runtime config overrides at service boundaries."""
    if not isinstance(args, dict):
        return

    invalid_keys = sorted(str(key) for key in args if key not in RUNTIME_OPTION_KEYS)
    if invalid_keys:
        raise ValueError(
            "Runtime options may only contain execution context keys: "
            + ", ".join(sorted(RUNTIME_OPTION_KEYS))
            + ". Invalid key(s): "
            + ", ".join(invalid_keys)
            + "."
        )


def format_selected_period_suffix(args: dict | None) -> str:
    """Render the selected period into service error messages."""
    if not isinstance(args, dict):
        return ""
    if args.get("period_id") is not None:
        return f" for period_id {str(args['period_id'])!r}"
    if args.get("period_idx") is not None:
        return f" for period_idx {int(args['period_idx'])}"
    return ""


def normalize_base_target_type(
    base_target_type: object | None,
    supported: tuple[str, ...],
    *,
    service: str,
    reason: str = "",
) -> str | None:
    """Validate an explicit base-target override against ``supported``.

    ``service`` names the calling analysis in the error message, e.g.
    ``"exergy"`` renders ``"Unsupported exergy base_target_type ..."``, and
    ``reason`` ends it with why the others do not serve.
    """
    if base_target_type is None:
        return None

    normalized = str(base_target_type)
    if normalized not in supported:
        supported_text = ", ".join(supported)
        raise ValueError(
            f"Unsupported {service} base_target_type "
            f"{normalized!r}. Supported types: {supported_text}. {reason}".rstrip()
        )
    return normalized


def default_base_target_type(zone: Zone) -> str:
    """The target a follow-up call on ``zone`` stands on when it names none:
    the Total Site target of a site, community or region of several zones, and
    the Direct target of a process, a unit operation or a zone without zones
    of its own. It does not depend on what was run before, and it is never a
    machine's target."""
    whole_sites = (ZoneType.S.value, ZoneType.C.value, ZoneType.R.value)
    if zone.subzones and zone.type in whole_sites:
        return TargetType.II.value
    return TargetType.DI.value


def add_total_site_target_without_heat(zone: Zone) -> None:
    """Give ``zone`` the Total Site target of a period in which its subzones
    exchange nothing through utilities, a shutdown for example: Total Site
    targeting makes none. It holds the figures of the zone's Direct target, as
    the reports take them for a missing Total Site row."""
    base = zone.targets[TargetType.DI.value]
    figures = {
        name: getattr(base, name)
        for name in UtilitySummaryTarget.model_fields
        if name not in ("name", "provenance", "integration_type", "target_method")
    }
    zone.add_target(
        IndirectIntegrationTarget.model_validate(
            {**figures, "type": TargetType.II.value, "pt": base.pt}
        )
    )


def prepare_enrichment_run(
    zone: Zone,
    args: dict | None,
    supported: tuple[str, ...],
    *,
    service: str,
) -> tuple[dict, dict, str | None]:
    """Validate args and record the selected period for a target-enrichment service.

    Returns ``(runtime_args, compare_args, explicit_target_type)`` where
    ``runtime_args`` carries the resolved period and ``compare_args`` is a copy of
    the caller's args used to match existing targets.
    """
    apply_zone_config_overrides(zone, args)
    runtime_args = dict(args or {})
    explicit_target_type = normalize_base_target_type(
        runtime_args.get("base_target_type"), supported, service=service
    )
    idx, sid = record_selected_period(zone, runtime_args)
    runtime_args["period_idx"] = idx
    if sid is not None:
        runtime_args["period_id"] = sid
    compare_args = dict(args or {}) if isinstance(args, dict) else {}
    return runtime_args, compare_args, explicit_target_type


def without_turbine(target):
    """The heat target that ``target`` was before cogeneration put a turbine on
    it, or itself. A cogeneration result takes the place of its base on the
    zone and bills its steam at the turbine's inlet; a machine or an aggregate
    that stands on the base pays the steam's own price."""
    return getattr(target, "_before_turbine", None) or target


def wanted_of_the_mains(target) -> tuple[StreamCollection, StreamCollection]:
    """The (hot, cold) utilities of a Total Site ``target`` at the duties its
    processes want of them, before any ``maximum_heat_flow``: a limit holds what
    is bought, not what a machine may deliver or draw on there."""
    settled = target.hot_utilities, target.cold_utilities
    return getattr(target, "_wanted", None) or settled


def without_pocket_heat(target):
    """The direct ``target`` as a heat pump or refrigerator reads it, or itself.

    With assisted heat transfer (``DIRECT_ASSISTED_HT_ENABLED``) its curve and
    profiles hold the heat that a pocket gives and takes back. Nobody is billed
    for that heat, so a machine is offered the curve without pockets instead, or
    the vertical one where that is on."""
    direct = target.config.direct
    if not direct.assisted_ht_enabled:
        return target
    pt = deepcopy(target.pt)
    pt[ProblemTableLabel.H_NET_A] = pt[
        ProblemTableLabel.H_NET_V
        if direct.vertical_gcc_enabled
        else ProblemTableLabel.H_NET_NP
    ]
    pt.update(
        **get_seperated_gcc_heat_load_profiles(
            T_col=pt[ProblemTableLabel.T], H_net=pt[ProblemTableLabel.H_NET_A]
        )
    )
    return target.model_copy(update={"pt": pt})


def clone_target_with_zone_settings(target, zone: Zone, *, prefix: str):
    """Deep-copy ``target`` (sharing its parent zone) and apply ``zone``'s config
    values whose keys start with ``prefix``.
    """
    target = deepcopy(target, {id(target.parent_zone): target.parent_zone})
    target.config.update_values(
        **{
            key: value
            for key, value in zone.config._values.items()
            if key.startswith(prefix)
        }
    )
    return target
