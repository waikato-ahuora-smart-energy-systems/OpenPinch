"""Application-owned extraction for detached utility-placement analysis."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from copy import copy
from typing import TYPE_CHECKING

import numpy as np
from pint.errors import PintError

from ...analysis.targeting.direct import (
    PreparedDirectIntegrationProfile,
    PreparedUtilityLoadProfile,
    prepare_direct_integration_profile,
    prepare_utility_load_profile,
)
from ...analysis.utility_placement.allocation import (
    AllocationAdapterResult,
)
from ...analysis.utility_placement.context import (
    PlacementPeriodInput,
    PlacementTargetSnapshot,
    ProcessEntropySlice,
    UtilityPlacementContext,
    build_utility_placement_context,
)
from ...analysis.utility_placement.errors import (
    PlacementContextError,
    PlacementRequestValidationError,
)
from ...analysis.utility_placement.normalization import (
    normalize_utility_placement_request,
    prepare_template_blueprints,
)
from ...analysis.utility_placement.profiles import (
    coordinate_bounds,
    load_profiles,
    target_snapshot,
)
from ...analysis.utility_placement.replay import (
    PreparedAggregateComposite,
    allocate_from_aggregate_profiles,
    allocation_result,
    build_aggregate_composite,
    placement_utility_collections,
)
from ...analysis.utility_placement.service import optimise_utility_placement
from ...analysis.utility_placement.units import (
    INTERNAL_TEMPERATURE,
    INTERNAL_TEMPERATURE_DIFFERENCE,
)
from ...contracts.input import UtilitySchema
from ...contracts.units import standardise_input_value, without_period_ids
from ...contracts.utility_placement import (
    DecodedPlacement,
    QuantityValue,
    TemplateBlueprintSet,
    UtilityDutyLimit,
    UtilityLevelKind,
    UtilityLevelTemplate,
    UtilityPlacementBaseTarget,
    UtilityPlacementOptions,
    UtilityPlacementRequest,
    UtilityPlacementRetargetRow,
    UtilitySide,
)
from ...domain.configuration import C_to_K, tol
from ...domain.enums import ProblemTableLabel, StreamType, TargetType, ZoneType
from ...domain.hpr import HPRResidualSnapshot
from ...domain.problem_table import ProblemTable
from ...domain.value import Value
from ...domain.value_resolution import get_scalar_value
from ...domain.zone import Zone, written_zones
from .._problem.input.construction import (
    _find_extreme_process_temperatures,
    _largest_dt_cont_multiplier,
)
from .._problem.input.utilities import (
    _get_hot_and_cold_utilities,
    _standardise_maximum_heat_flow,
)
from ..targeting import (
    direct_heat_integration_service,
    indirect_heat_integration_service,
)
from .level_prices import (
    GivenUtility,
    is_placed_for,
    level_cost,
    supply_temperature,
)

if TYPE_CHECKING:
    from ..problem import PinchProblem

# How far (K) the default utilities stand beyond the process, and at least
# beyond the farthest that a level needs to stand: any nearer, one would serve
# heat in the place of the levels.
_FALLBACK_TEMPERATURE_MARGIN = 50.0
_FALLBACK_LEVEL_MARGIN = 25.0

# The default search budget where each trial runs the target of every site,
# about 0.1 s: two or four levels end within 0.6 % of 5,000 evaluations.
_ZONE_OF_SITES_EVALUATION_LIMIT = 1_000


def _clone_zone_tree_for_target_replay(
    source: Zone,
    *,
    parent: Zone | None = None,
) -> Zone:
    """Clone mutable target state while sharing read-only process collections."""
    cloned = copy(source)
    cloned._parent_zone = parent
    cloned._subzones = {
        name: _clone_zone_tree_for_target_replay(child, parent=cloned)
        for name, child in source.subzones.items()
    }
    cloned._targets = {}
    cloned._graphs = {}
    cloned._net_hot_streams = cloned._new_stream_collection()
    cloned._net_cold_streams = cloned._new_stream_collection()
    cloned._subzone_net_hot_streams = cloned._new_stream_collection()
    cloned._subzone_net_cold_streams = cloned._new_stream_collection()
    cloned._hot_utilities = cloned._new_stream_collection()
    cloned._cold_utilities = cloned._new_stream_collection()
    return cloned


def _settles_its_own_zones(zone: Zone) -> bool:
    """Whether ``zone`` is a Site, Community or Region: only the target above
    it says what it shares with the zones beside it."""
    return zone.type not in {ZoneType.P.value, ZoneType.UO.value}


def _trading_zones(zone: Zone) -> tuple[Zone, ...]:
    """The zones below ``zone`` that meet through its utilities only: its
    children, and the zones of one that settles its own."""
    return tuple(
        part
        for child in zone.subzones.values()
        for part in (
            (_settles_its_own_zones(child) and _trading_zones(child)) or (child,)
        )
    )


def _resolved_scope(request: UtilityPlacementRequest) -> UtilityPlacementBaseTarget:
    if request.base_target is UtilityPlacementBaseTarget.AUTO:
        return UtilityPlacementBaseTarget.DIRECT
    return request.base_target


def _walk_zones(zone: Zone):
    yield zone
    for subzone in zone.subzones.values():
        yield from _walk_zones(subzone)


def _resolve_placement_zone(problem: "PinchProblem", zone: str | Zone | None) -> Zone:
    """Resolve one owned hierarchy node without relying on ambient zone state."""
    root = problem._build_execution_master_zone()
    zones = tuple(_walk_zones(root))
    if zone is None:
        return root
    if isinstance(zone, Zone):
        if any(candidate is zone for candidate in zones):
            return zone
        raise PlacementContextError(
            code="foreign_zone",
            message="The selected Zone does not belong to this PinchProblem.",
            details=(("zone", zone.address),),
        )
    if not isinstance(zone, str) or not zone.strip():
        raise PlacementContextError(
            code="invalid_zone",
            message="zone must be a non-empty name, address, or Zone object.",
        )
    selector = zone.strip()
    address_matches = tuple(
        candidate for candidate in zones if candidate.address == selector
    )
    if not address_matches:
        # An address under the root, as every other call takes one.
        address_matches = tuple(
            candidate
            for candidate in zones
            if candidate.address == f"{root.name}/{selector}"
        )
    if len(address_matches) == 1:
        return address_matches[0]
    name_matches = written_zones(
        [candidate for candidate in zones if candidate.name == selector]
    )
    if len(name_matches) == 1:
        return name_matches[0]
    if len(name_matches) > 1:
        addresses = ", ".join(candidate.address for candidate in name_matches)
        raise PlacementContextError(
            code="ambiguous_zone",
            message=f"Zone name '{selector}' is ambiguous; use one of: {addresses}.",
            details=(("zone", selector),),
        )
    raise PlacementContextError(
        code="unknown_zone",
        message=f"Zone '{selector}' was not found in this PinchProblem.",
        details=(("zone", selector),),
    )


def _scope_for_zone(zone: Zone) -> UtilityPlacementBaseTarget:
    """Map a hierarchy node to its physically compatible target profile."""
    if zone.type in {ZoneType.P.value, ZoneType.UO.value}:
        return UtilityPlacementBaseTarget.DIRECT
    if zone.type == ZoneType.S.value:
        return UtilityPlacementBaseTarget.TOTAL_SITE
    if zone.type in {ZoneType.C.value, ZoneType.R.value}:
        return UtilityPlacementBaseTarget.INDIRECT
    if zone.type == ZoneType.U.value:
        raise PlacementContextError(
            code="unsupported_zone_type",
            message="Utility Placement does not apply to a Utility Zone.",
            details=(("zone", zone.address), ("zone_type", zone.type)),
        )
    raise PlacementContextError(
        code="unsupported_zone_type",
        message=f"Utility Placement does not support zone type '{zone.type}'.",
        details=(("zone", zone.address), ("zone_type", zone.type)),
    )


def _missing_scalar(value) -> bool:
    if value is None:
        return True
    if hasattr(value, "value"):
        return value.value is None
    return False


def _utility_kind(
    utility,
    *,
    options: UtilityPlacementOptions,
    config,
) -> UtilityLevelKind:
    if utility.segments is not None or utility.profile is not None:
        return UtilityLevelKind.SENSIBLE
    if _missing_scalar(utility.t_target):
        return UtilityLevelKind.ISOTHERMAL
    supply = standardise_input_value(
        utility.t_supply,
        field_name="t_supply",
        config=config,
    )
    target = standardise_input_value(
        utility.t_target,
        field_name="t_target",
        config=config,
    )
    if supply is None or target is None:
        raise PlacementRequestValidationError(
            code="incomplete_utility_temperature",
            message=f"Existing utility '{utility.name}' has incomplete temperatures.",
            field_path=f"utilities.{utility.name}",
        )
    if len(supply.period_values) != len(target.period_values):
        raise PlacementRequestValidationError(
            code="utility_period_mismatch",
            message=(
                f"Existing utility '{utility.name}' temperatures do not align "
                "by period."
            ),
            field_path=f"utilities.{utility.name}",
        )
    maximum_span = max(
        abs(float(supply_value) - float(target_value))
        for supply_value, target_value in zip(
            supply.period_values,
            target.period_values,
            strict=True,
        )
    )
    isothermal_span = max(
        INFERRED_ISOTHERMAL_SPAN, options.default_isothermal_span.value
    )
    return (
        UtilityLevelKind.ISOTHERMAL
        if maximum_span <= isothermal_span * (1.0 + 1e-9)
        else UtilityLevelKind.SENSIBLE
    )


# An existing utility whose temperatures differ by at most this much (K) is
# inferred as an isothermal level: steam is often given a 0.1 or 1 K span to
# keep its line visible, and a 0.01 K test made the mode a knife edge.
INFERRED_ISOTHERMAL_SPAN = 1.0


def _template_for_existing_utility(
    utility,
    *,
    side: UtilitySide,
    kind: UtilityLevelKind,
    paired: bool,
    options: UtilityPlacementOptions,
) -> UtilityLevelTemplate:
    name = f"{utility.name} ({side.value})" if paired else utility.name
    return UtilityLevelTemplate(
        name=name,
        side=side,
        kind=kind,
        fixed_span=(
            options.default_isothermal_span
            if kind is UtilityLevelKind.ISOTHERMAL
            else None
        ),
        fluid=utility.fluid_name,
    )


def _infer_problem_utility_templates(
    problem: "PinchProblem",
    *,
    selected_zone: Zone,
    options: UtilityPlacementOptions,
) -> tuple[
    int,
    int,
    tuple[UtilityLevelTemplate, ...],
    tuple[UtilityLevelTemplate, ...],
]:
    utilities = tuple(
        utility
        for utility in problem.validate().utilities
        if utility.active and utility.name.strip().casefold() not in {"hu", "cu"}
    )
    if not utilities:
        raise PlacementRequestValidationError(
            code="missing_existing_utilities",
            message=(
                "Omitted counts require existing utilities other than HU/CU "
                "defaults on the PinchProblem; supply isothermal and optional "
                "sensible counts instead."
            ),
            field_path="utilities",
        )
    by_side: dict[UtilitySide, list[UtilityLevelTemplate]] = {
        UtilitySide.HOT: [],
        UtilitySide.COLD: [],
    }
    rank = _utility_rank_temperatures(problem, selected_zone)
    for utility in sorted(utilities, key=lambda item: item.name.casefold()):
        kind = _utility_kind(utility, options=options, config=selected_zone.config)
        sides = {
            StreamType.Hot.value: (UtilitySide.HOT,),
            StreamType.Cold.value: (UtilitySide.COLD,),
            StreamType.Both.value: (UtilitySide.HOT, UtilitySide.COLD),
        }.get(utility.type)
        if sides is None:
            raise PlacementRequestValidationError(
                code="invalid_utility_side",
                message=(
                    f"Existing utility '{utility.name}' has unsupported type "
                    f"'{utility.type}'."
                ),
                field_path=f"utilities.{utility.name}.type",
            )
        for side in sides:
            by_side[side].append(
                _template_for_existing_utility(
                    utility,
                    side=side,
                    kind=kind,
                    paired=len(sides) == 2,
                    options=options,
                )
            )

    counts = {
        kind: max(
            sum(template.kind is kind for template in by_side[UtilitySide.HOT]),
            sum(template.kind is kind for template in by_side[UtilitySide.COLD]),
        )
        for kind in UtilityLevelKind
    }
    if counts[UtilityLevelKind.ISOTHERMAL] < 2:
        raise PlacementRequestValidationError(
            code="insufficient_inferred_isothermal_levels",
            message=(
                "Existing utilities must infer at least 2 isothermal levels per side."
            ),
            field_path="utilities",
        )
    for side, templates in by_side.items():
        for kind in UtilityLevelKind:
            observed = sum(template.kind is kind for template in templates)
            for ordinal in range(observed + 1, counts[kind] + 1):
                kind_label = (
                    "iso" if kind is UtilityLevelKind.ISOTHERMAL else "sensible"
                )
                templates.append(
                    UtilityLevelTemplate(
                        name=f"inferred_{side.value}_{kind_label}_{ordinal}",
                        side=side,
                        kind=kind,
                        fixed_span=(
                            options.default_isothermal_span
                            if kind is UtilityLevelKind.ISOTHERMAL
                            else None
                        ),
                    )
                )
        # Hot supplies descend and cold supplies ascend in template order, so
        # rank each kind by temperature (padding levels last) and the names,
        # with their prices, keep their temperature order.
        hot = side is UtilitySide.HOT
        templates.sort(
            key=lambda item, hot=hot, side=side: (
                item.kind.value,
                _template_rank(rank, item, side=side, hot=hot),
                item.name.casefold(),
            )
        )
    return (
        counts[UtilityLevelKind.ISOTHERMAL],
        counts[UtilityLevelKind.SENSIBLE],
        tuple(by_side[UtilitySide.HOT]),
        tuple(by_side[UtilitySide.COLD]),
    )


def _utility_rank_temperatures(problem, selected_zone) -> dict:
    """Each existing utility's hottest (hot side) or coldest (cold side) degC."""
    rank = {}
    for side, attribute, pick in (
        (UtilitySide.HOT, "hot_utilities", max),
        (UtilitySide.COLD, "cold_utilities", min),
    ):
        # A subzone without its own utilities draws on the site's.
        utilities = getattr(selected_zone, attribute) or getattr(
            problem.master_zone, attribute
        )
        for utility in utilities:
            rank[(side, utility.name)] = pick(
                float(get_scalar_value(utility.supply_temperature)),
                float(get_scalar_value(utility.target_temperature)),
            )
    return rank


def _template_rank(rank, template, *, side, hot) -> float:
    name = template.name
    suffix = f" ({side.value})"
    temperature = rank.get((side, name))
    if temperature is None and name.endswith(suffix):
        temperature = rank.get((side, name[: -len(suffix)]))
    if temperature is None:
        return math.inf
    return -temperature if hot else temperature


def _build_problem_placement_request(
    problem: "PinchProblem",
    *,
    selected_zone: Zone,
    isothermal: int | None,
    sensible: int | None,
    period_ids,
    maximum_duties=None,
    options=None,
) -> UtilityPlacementRequest:
    placement_options = (
        options
        if isinstance(options, UtilityPlacementOptions)
        else UtilityPlacementOptions.model_validate(options or {})
    )
    if "evaluation_limit" not in placement_options.model_fields_set and any(
        map(_settles_its_own_zones, selected_zone.subzones.values())
    ):
        placement_options = placement_options.model_copy(
            update={"evaluation_limit": _ZONE_OF_SITES_EVALUATION_LIMIT}
        )
    from .residual_utility import residual_basis

    scope = (
        UtilityPlacementBaseTarget.DIRECT
        if residual_basis(problem) is not None
        else _scope_for_zone(selected_zone)
    )
    generated = isothermal is not None or sensible is not None
    if generated:
        if isothermal is None:
            raise PlacementRequestValidationError(
                code="missing_isothermal_count",
                message=(
                    "isothermal is required when generated level counts are supplied."
                ),
                field_path="isothermal",
            )
        inferred = (isothermal, 0 if sensible is None else sensible, None, None)
        if not maximum_duties:
            _warn_of_dropped_limits(problem, selected_zone)
    else:
        inferred = _infer_problem_utility_templates(
            problem,
            selected_zone=selected_zone,
            options=placement_options,
        )
    iso_count, sensible_count, hot_templates, cold_templates = inferred
    request = normalize_utility_placement_request(
        isothermal_level_count=iso_count,
        sensible_level_count=sensible_count,
        hot_templates=hot_templates,
        cold_templates=cold_templates,
        base_target=scope,
        zone=selected_zone.address,
        period_ids=(
            tuple(problem.period_ids) if period_ids is None else tuple(period_ids)
        ),
        options=placement_options,
    )
    selected_period_ids = _period_selection(problem, request)
    blueprints = prepare_template_blueprints(request)
    known_names = {blueprint.key.name for blueprint in blueprints.all}
    if not generated and (
        maximum_duties is None or isinstance(maximum_duties, Mapping)
    ):
        named = {str(name).strip() for name in maximum_duties or ()}
        maximum_duties = {
            name: limit
            for name, limit in _own_maximum_duties(problem, selected_zone).items()
            if name in known_names - named
        } | dict(maximum_duties or {})
    limits = _normalize_maximum_duties(
        maximum_duties,
        known_names=known_names,
        selected_period_ids=selected_period_ids,
        available_period_ids=tuple(problem.period_ids),
        config=selected_zone.config,
        heat_flow_unit=request.units.heat_flow,
    )
    return request.model_copy(update={"maximum_duties": limits})


def _own_maximum_duties(problem: "PinchProblem", zone: Zone) -> dict[str, dict]:
    """The case's own ``maximum_heat_flow`` limits (kW, one per period) by the
    name of the level each utility infers. A period its utility leaves
    unlimited takes the heat of all the streams, which no level can exceed."""
    unlimited = sum(
        float(np.max(stream.heat_flow.period_values))
        for stream in (*zone.hot_streams, *zone.cold_streams)
    )
    limits = {}
    for utility in problem.validate().utilities:
        limit = _standardise_maximum_heat_flow(utility.maximum_heat_flow, zone.config)
        if not utility.active or limit is None or np.isnan(limit.period_values).all():
            continue
        names = (
            [f"{utility.name} ({side.value})" for side in UtilitySide]
            if utility.type == StreamType.Both.value
            else [utility.name]
        )
        values = np.nan_to_num(limit.period_values, nan=unlimited).tolist()
        limits |= dict.fromkeys(names, {"values": values, "unit": "kW"})
    return limits


def _warn_of_dropped_limits(problem: "PinchProblem", zone: Zone) -> None:
    """Say which limits go with the utilities that generated levels replace."""
    limited = _own_maximum_duties(problem, zone)
    if limited:
        warnings.warn(
            "Generated levels replace the case's own utilities, and the limit of "
            f"{', '.join(limited)} goes with them; give maximum_duties to limit "
            "a generated level.",
            UserWarning,
            stacklevel=2,
        )


def _warn_of_heat_left_on_defaults(result) -> None:
    """Say which periods lean on a default utility though no limit asks it. A
    share below 0.1 % is what the search leaves of a level it found."""
    if result.request.maximum_duties:
        return
    for period in result.best.period_results:
        for name, need, left, required in (
            ("HU", "heating", period.fallback_hot_duty, period.residual_hot_duty),
            ("CU", "cooling", period.fallback_cold_duty, period.residual_cold_duty),
        ):
            if left.value > 1e-3 * required.value:
                warnings.warn(
                    f"The placed levels leave {left.value:.4g} {left.unit} of {need} "
                    f"in period {period.period_id} to the default utility {name}; "
                    "place more levels or search longer.",
                    UserWarning,
                    stacklevel=3,
                )


def _normalize_maximum_duties(
    maximum_duties,
    *,
    known_names: set[str],
    selected_period_ids: tuple[str, ...],
    available_period_ids: tuple[str, ...],
    config,
    heat_flow_unit: str,
) -> tuple[UtilityDutyLimit, ...]:
    """Normalize one public name/value mapping after template resolution."""
    if maximum_duties is None:
        return ()
    if not isinstance(maximum_duties, Mapping):
        raise PlacementRequestValidationError(
            code="invalid_maximum_duties",
            message="maximum_duties must map utility names to duty limits.",
            field_path="maximum_duties",
        )

    normalized: list[UtilityDutyLimit] = []
    observed: set[str] = set()
    for raw_name, raw_value in maximum_duties.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise PlacementRequestValidationError(
                code="invalid_maximum_duty_name",
                message="Maximum-duty utility names must be non-empty strings.",
                field_path="maximum_duties",
            )
        name = raw_name.strip()
        if name in observed:
            raise PlacementRequestValidationError(
                code="duplicate_maximum_duty",
                message="Maximum-duty utility names must be unique.",
                field_path=f"maximum_duties.{name}",
            )
        observed.add(name)
        if name not in known_names:
            raise PlacementRequestValidationError(
                code="unknown_maximum_duty_utility",
                message=f"maximum_duties contains unknown utility '{name}'.",
                field_path=f"maximum_duties.{name}",
            )
        try:
            value = standardise_input_value(
                without_period_ids(raw_value),
                field_name="heat_flow",
                config=config,
            )
        except (PintError, TypeError, ValueError) as exc:
            raise PlacementRequestValidationError(
                code="invalid_maximum_duty_unit",
                message=f"Maximum duty for '{name}' has an incompatible unit.",
                field_path=f"maximum_duties.{name}",
            ) from exc
        if value is None:
            raise PlacementRequestValidationError(
                code="missing_maximum_duty",
                message=f"Maximum duty for '{name}' requires a value.",
                field_path=f"maximum_duties.{name}",
            )

        magnitudes = tuple(float(item) for item in value.period_values)
        explicit_period_ids = None
        if isinstance(raw_value, Mapping) and raw_value.get("period_ids") is not None:
            explicit_period_ids = tuple(str(item) for item in raw_value["period_ids"])
            if len(explicit_period_ids) != len(magnitudes) or len(
                set(explicit_period_ids)
            ) != len(explicit_period_ids):
                raise PlacementRequestValidationError(
                    code="invalid_maximum_duty_periods",
                    message=(
                        f"Maximum-duty periods for '{name}' must align and be unique."
                    ),
                    field_path=f"maximum_duties.{name}.period_ids",
                )
            by_period = dict(zip(explicit_period_ids, magnitudes, strict=True))
            if any(period_id not in by_period for period_id in selected_period_ids):
                raise PlacementRequestValidationError(
                    code="missing_maximum_duty_period",
                    message=f"Maximum duty for '{name}' is missing a selected period.",
                    field_path=f"maximum_duties.{name}",
                )
            selected_values = tuple(
                by_period[period_id] for period_id in selected_period_ids
            )
        elif len(magnitudes) == 1:
            selected_values = magnitudes * len(selected_period_ids)
        elif len(magnitudes) == len(available_period_ids):
            by_period = dict(zip(available_period_ids, magnitudes, strict=True))
            selected_values = tuple(
                by_period[period_id] for period_id in selected_period_ids
            )
        elif len(magnitudes) == len(selected_period_ids):
            selected_values = magnitudes
        else:
            raise PlacementRequestValidationError(
                code="maximum_duty_period_mismatch",
                message=(
                    f"Maximum duty for '{name}' does not align with selected periods."
                ),
                field_path=f"maximum_duties.{name}",
            )
        if any(not math.isfinite(item) or item < 0.0 for item in selected_values):
            raise PlacementRequestValidationError(
                code="invalid_maximum_duty",
                message=f"Maximum duty for '{name}' must be finite and non-negative.",
                field_path=f"maximum_duties.{name}",
            )
        normalized.append(
            UtilityDutyLimit(
                name=name,
                period_ids=selected_period_ids,
                values=tuple(
                    QuantityValue(value=item, unit=heat_flow_unit)
                    for item in selected_values
                ),
            )
        )
    return tuple(sorted(normalized, key=lambda item: item.name.casefold()))


def _period_selection(
    problem: "PinchProblem", request: UtilityPlacementRequest
) -> tuple[str, ...]:
    available = tuple(problem.period_ids)
    selected = request.period_ids or available
    missing = tuple(
        period_id for period_id in selected if period_id not in problem.period_ids
    )
    if missing:
        raise PlacementContextError(
            code="unknown_period",
            message="Requested utility-placement period is not available.",
            period_id=missing[0],
        )
    return selected


def _zone_at(root: Zone, address: str | None) -> Zone | None:
    """The zone of ``root``'s tree with this full address.

    ``Zone.get_subzone`` reads a path from below ``root`` first, so a process
    that is the whole case and holds a zone of its own name gave that one.
    """
    return next(
        (zone for zone in _walk_zones(root) if zone.address == address), None
    ) or root.get_subzone(address)


def _snapshot_from_target(
    isolated: "PinchProblem",
    request: UtilityPlacementRequest,
    scope: UtilityPlacementBaseTarget,
    period_id: str,
    target,
) -> tuple[PlacementTargetSnapshot, float, float]:
    """Extract the exact target arrays and candidate-local utility totals."""
    from .residual_utility import residual_basis

    basis = residual_basis(isolated)
    if basis is not None:
        return _residual_placement_snapshot(basis.data)
    analysis_zone = _zone_at(isolated.master_zone, request.zone)
    if analysis_zone is None:
        raise PlacementContextError(
            code="unknown_zone",
            message="Requested utility-placement zone is not available.",
            details=(("zone", request.zone),),
        )
    return target_snapshot(
        target,
        scope=scope,
        zone=analysis_zone,
        period_idx=isolated.period_ids[period_id],
    )


def _bound_supports(isolated, request, scope, period_id, target, snapshot):
    """The temperatures and profiles that bound the levels' supplies.

    Beyond a process the residual profile is the existing utilities' own
    picture (``H_NET_UT``): a level allocated there can sit only where an
    existing utility sat. Generated pairs span both sides' range, but
    templates inferred from the existing utilities keep each side's own
    range, so they take it from the process profile (``H_NET``) instead.

    A site that serves itself does not show in the target of the zone above
    it, yet its processes meet through the placed levels: a zone of sites adds
    what each process needs.
    """
    from .residual_utility import residual_basis

    temperatures = snapshot.shifted_temperatures
    if (
        scope is UtilityPlacementBaseTarget.DIRECT
        or request.uses_generated_pairs
        or residual_basis(isolated) is not None
    ):
        hot, cold = snapshot.hot_load_profile, snapshot.cold_load_profile
    else:
        hot, cold = load_profiles(target.pt)
    zone = _zone_at(isolated.master_zone, request.zone)
    if scope is UtilityPlacementBaseTarget.DIRECT or not any(
        map(_settles_its_own_zones, zone.subzones.values())
    ):
        return temperatures, hot, cold
    for process in _trading_zones(zone):
        prepared = prepare_direct_integration_profile(process, {"period_id": period_id})
        table = prepare_utility_load_profile(process, prepared).pt
        needed, spare = load_profiles(table)
        temperatures += tuple(float(value) for value in table[ProblemTableLabel.T])
        # Each profile goes on from where the last one ended.
        hot += tuple(value - needed[0] + hot[-1] for value in needed)
        cold += tuple(value - spare[0] + cold[-1] for value in spare)
    return temperatures, hot, cold


def _period_weight(problem: "PinchProblem", period_id: str) -> float:
    index = problem.period_ids[period_id]
    weights = problem._master_zone.weights
    return float(weights[index]) if weights is not None else 1.0


def _target_in_period(
    problem: "PinchProblem",
    request: UtilityPlacementRequest,
    scope: UtilityPlacementBaseTarget,
    period_id: str,
):
    """A copy of ``problem`` and its target that the levels are placed on; no
    target where a site of several processes needs no utility."""
    isolated = type(problem)(
        source=_by_temperature(problem.to_problem_json()),
        project_name=problem.project_name,
    )
    kwargs = {"period_id": period_id}
    if request.zone is not None:
        kwargs["zone"] = request.zone
    if scope is UtilityPlacementBaseTarget.DIRECT:
        target = isolated.target.direct_heat_integration(**kwargs)
    elif scope is UtilityPlacementBaseTarget.TOTAL_SITE:
        target = isolated.target.total_site_heat_integration(**kwargs)
    else:
        target = isolated.target.indirect_heat_integration(**kwargs)
    return isolated, target


def _extract_period(
    problem: "PinchProblem",
    request: UtilityPlacementRequest,
    blueprints: TemplateBlueprintSet,
    scope: UtilityPlacementBaseTarget,
    period_id: str,
    isolated: "PinchProblem",
    target,
) -> PlacementPeriodInput:
    snapshot, residual_hot_duty, residual_cold_duty = _snapshot_from_target(
        isolated,
        request,
        scope,
        period_id,
        target,
    )
    temperatures, hot_support, cold_support = _bound_supports(
        isolated, request, scope, period_id, target, snapshot
    )
    level_approach = isolated.master_zone.config.thermal.dt_cont
    largest_multiplier = _largest_dt_cont_multiplier(
        _zone_at(isolated.master_zone, request.zone)
    )
    return PlacementPeriodInput(
        period_id=period_id,
        level_approach=level_approach,
        weight=_period_weight(problem, period_id),
        snapshot=snapshot,
        residual_hot_duty=residual_hot_duty,
        residual_cold_duty=residual_cold_duty,
        ambient_temperature_kelvin=(
            float(isolated.master_zone.config.environment.temperature) + C_to_K
        ),
        maximum_duties=tuple(
            (limit.name, limit.for_period(period_id).value)
            for limit in request.maximum_duties
        ),
        fallback_temperature_span=request.options.default_isothermal_span.value,
        coordinate_bounds=coordinate_bounds(
            request,
            blueprints,
            temperatures,
            hot_profile=hot_support,
            cold_profile=cold_support,
            approach=level_approach * largest_multiplier,
        ),
    )


def _process_extremes(periods) -> tuple[float, float]:
    """The hottest and coldest process stream temperatures (degC) over the
    periods. The fallback utilities sit beyond these, not beyond the case's
    utilities, which the real temperature grid also holds (review finding
    74: on the Almond zone the fallback HU was HPS 180 + 50 = 230 C where the
    process tops out at 160 C). A period with no process slices falls back to
    its temperature grid."""
    temperatures = [
        temperature - C_to_K
        for period in periods
        for item in period.snapshot.entropy_slices
        for temperature in (item.temperature_in_kelvin, item.temperature_out_kelvin)
    ]
    if not temperatures:
        temperatures = [
            temperature
            for period in periods
            for temperature in period.snapshot.real_temperatures
        ]
    return max(temperatures), min(temperatures)


def _level_reaches(problem: "PinchProblem", zone: str | None) -> tuple[float, float]:
    """The hottest and coldest temperature (degC) that a level needs to serve
    every process of ``zone``: with a large approach far beyond them."""
    from .residual_utility import residual_basis

    basis = residual_basis(problem)
    placed = _resolve_placement_zone(problem, zone)
    if basis is None:
        hottest, coldest = _find_extreme_process_temperatures(
            hot_streams=placed.hot_streams, cold_streams=placed.cold_streams
        )
    else:
        temperatures = basis.data.profile.temperatures
        hottest, coldest = max(temperatures), min(temperatures)
    approach = placed.config.thermal.dt_cont * _largest_dt_cont_multiplier(placed)
    return hottest + approach, coldest - approach


def _running_periods(
    problem: "PinchProblem",
    request: UtilityPlacementRequest,
    scope: UtilityPlacementBaseTarget,
) -> dict[str, tuple]:
    """The selected periods in which the zone needs a utility, each with its
    target (``_target_in_period``).

    A period in which nothing runs, or in which the streams serve one another,
    says nothing of where a level should lie; a warning names it. In a zone of
    sites the levels serve what each process needs, so one that runs counts. A
    residual case holds its load beside its streams, so its periods all stand.
    """
    from .residual_utility import residual_basis

    selected = _period_selection(problem, request)
    targets = {
        period_id: _target_in_period(problem, request, scope, period_id)
        for period_id in selected
    }
    if residual_basis(problem) is not None:
        return targets
    zone = _resolve_placement_zone(problem, request.zone)
    of_sites = any(map(_settles_its_own_zones, zone.subzones.values()))
    running = {
        period_id: (isolated, target)
        for period_id, (isolated, target) in targets.items()
        if target is not None
        and (
            of_sites
            or get_scalar_value(target.hot_utility_target) > tol
            or get_scalar_value(target.cold_utility_target) > tol
        )
    }
    if not running:
        raise PlacementContextError(
            code="nothing_runs",
            message=(
                f"{zone.address} needs no utility in period "
                f"{', '.join(map(repr, selected))}: there is no utility to place."
            ),
        )
    idle = [repr(period_id) for period_id in selected if period_id not in running]
    if idle:
        warnings.warn(
            f"Nothing runs in period {', '.join(idle)} of {zone.address} that needs "
            "a utility: the utilities are placed for the other periods.",
            UserWarning,
            stacklevel=2,
        )
    return running


def _over_periods(
    request: UtilityPlacementRequest,
    scope: UtilityPlacementBaseTarget,
    period_ids: tuple[str, ...],
) -> UtilityPlacementRequest:
    """``request`` for ``scope`` in ``period_ids`` alone, its duty limits too."""
    limits = []
    for limit in request.maximum_duties:
        values = dict(zip(limit.period_ids, limit.values, strict=True))
        limits.append(
            limit.model_copy(
                update={
                    "period_ids": period_ids,
                    "values": tuple(values[period_id] for period_id in period_ids),
                }
            )
        )
    return request.model_copy(
        update={
            "base_target": scope,
            "period_ids": period_ids,
            "maximum_duties": tuple(limits),
        }
    )


def build_problem_placement_context(
    problem: "PinchProblem",
    request: UtilityPlacementRequest,
) -> tuple[TemplateBlueprintSet, UtilityPlacementContext]:
    """Build a detached context by targeting only isolated problem copies."""
    scope = _resolved_scope(request)
    running = _running_periods(problem, request, scope)
    normalized = _over_periods(request, scope, tuple(running))
    blueprints = prepare_template_blueprints(normalized)
    periods = tuple(
        _extract_period(problem, normalized, blueprints, scope, period_id, *found)
        for period_id, found in running.items()
    )
    fallback_span = normalized.options.default_isothermal_span.value
    hottest, coldest = _process_extremes(periods)
    highest, lowest = _level_reaches(problem, normalized.zone)
    fallback_hot_target = (
        max(hottest + _FALLBACK_TEMPERATURE_MARGIN, highest + _FALLBACK_LEVEL_MARGIN)
        - fallback_span
    )
    fallback_cold_target = (
        min(coldest - _FALLBACK_TEMPERATURE_MARGIN, lowest - _FALLBACK_LEVEL_MARGIN)
        + fallback_span
    )
    periods = tuple(
        period.model_copy(
            update={
                "fallback_hot_target_temperature": fallback_hot_target,
                "fallback_cold_target_temperature": fallback_cold_target,
            }
        )
        for period in periods
    )
    zone_name = normalized.zone or problem.project_name or "Site"
    context = build_utility_placement_context(
        request=normalized,
        blueprints=blueprints,
        scope=scope,
        base_target_id=f"{scope.value}:{zone_name}",
        periods=periods,
    )
    return blueprints, context


def _serialized_limit(
    request: UtilityPlacementRequest,
    name: str,
    *,
    period_id: str | None = None,
):
    limit = next((item for item in request.maximum_duties if item.name == name), None)
    if limit is None:
        return None
    if period_id is not None:
        selected = limit.for_period(period_id)
        return {"value": selected.value, "unit": selected.unit}
    values = tuple(value.value for value in limit.values)
    return {
        "values": list(values),
        "period_ids": list(limit.period_ids),
        "unit": request.units.heat_flow,
    }


def _candidate_utility_input(
    request: UtilityPlacementRequest,
    placement: DecodedPlacement,
    period: PlacementPeriodInput,
) -> list[dict[str, object]]:
    utilities: list[dict[str, object]] = []
    for utility_type, levels in (("Hot", placement.hot), ("Cold", placement.cold)):
        for level in levels:
            limit = _serialized_limit(
                request,
                level.template_key.name,
                period_id=period.period_id,
            )
            utilities.append(
                {
                    "name": level.template_key.name,
                    "type": utility_type,
                    "t_supply": level.supply_temperature.model_dump(),
                    "t_target": level.target_temperature.model_dump(),
                    "heat_flow": {"value": 0.0, "unit": request.units.heat_flow},
                    **({"maximum_heat_flow": limit} if limit is not None else {}),
                    "dt_cont": {
                        "value": period.level_approach,
                        "unit": INTERNAL_TEMPERATURE_DIFFERENCE,
                    },
                    "htc": {"value": 1.0, "unit": "kW/m^2/delta_degC"},
                }
            )
    fallback_targets = (
        (
            "HU",
            "Hot",
            period.fallback_hot_target_temperature,
            1.0,
        ),
        (
            "CU",
            "Cold",
            period.fallback_cold_target_temperature,
            -1.0,
        ),
    )
    for name, utility_type, target, direction in fallback_targets:
        if target is None:
            raise PlacementContextError(
                code="missing_fallback_temperature",
                message="Exact targeting requires context-wide fallback temperatures.",
                period_id=period.period_id,
            )
        supply = target + direction * period.fallback_temperature_span
        utilities.append(
            {
                "name": name,
                "type": utility_type,
                "t_supply": {
                    "value": supply,
                    "unit": INTERNAL_TEMPERATURE,
                },
                "t_target": {
                    "value": target,
                    "unit": INTERNAL_TEMPERATURE,
                },
                "heat_flow": {"value": 0.0, "unit": request.units.heat_flow},
                "dt_cont": {
                    "value": period.level_approach,
                    "unit": INTERNAL_TEMPERATURE_DIFFERENCE,
                },
                "htc": {"value": 1.0, "unit": "kW/m^2/delta_degC"},
            }
        )
    return utilities


class _ExactTargetReplayAdapter:
    """Replay Direct candidates exactly and cache aggregate process profiles."""

    def __init__(
        self,
        *,
        source: dict,
        project_name: str | None,
        request: UtilityPlacementRequest,
        problem_type: type,
    ) -> None:
        self.source = source
        self.project_name = project_name
        self.request = request
        # The calling case's class, so this module need not import
        # PinchProblem, whose accessors call it.
        self._prepared_problem = problem_type(
            source=self.source,
            project_name=self.project_name,
        )
        selected = _resolve_placement_zone(self._prepared_problem, request.zone)
        # A zone of settled sites has no profile that the levels can be tried
        # on: each trial runs its target.
        self._replays_target = (
            request.base_target is UtilityPlacementBaseTarget.DIRECT
            or any(map(_settles_its_own_zones, selected.subzones.values()))
        )
        self._target_zone_addresses = tuple(
            zone.address for zone in self._target_zones(selected)
        )
        self._prepared_profiles = self._prepare_direct_profiles()
        self._prepared_aggregate_profiles = self._prepare_aggregate_profiles()
        self._prepared_aggregate_composites = self._prepare_aggregate_composites()
        master = self._prepared_problem._master_zone
        self._utility_temperature_extremes = _find_extreme_process_temperatures(
            hot_streams=master.hot_streams,
            cold_streams=master.cold_streams,
        )

    def _target_zones(self, selected: Zone) -> tuple[Zone, ...]:
        if self.request.base_target is UtilityPlacementBaseTarget.DIRECT:
            return (selected,)
        if self._replays_target:
            return tuple(_walk_zones(selected))
        return (selected, *selected.subzones.values())

    def _direct_profile_addresses(self) -> tuple[str, ...]:
        if self._replays_target:
            return self._target_zone_addresses
        child_addresses = self._target_zone_addresses[1:]
        return child_addresses or self._target_zone_addresses

    def _prepare_direct_profiles(
        self,
    ) -> dict[tuple[str, str], PreparedDirectIntegrationProfile]:
        profiles = {}
        for period_id in self.request.period_ids:
            args = {"period_id": period_id}
            for address in self._direct_profile_addresses():
                zone = _zone_at(self._prepared_problem._master_zone, address)
                profiles[(period_id, zone.address)] = (
                    prepare_direct_integration_profile(zone, args)
                )
        return profiles

    def _aggregate_profile_addresses(self) -> tuple[str, ...]:
        if self.request.base_target is UtilityPlacementBaseTarget.DIRECT:
            return ()
        selected_address = self._target_zone_addresses[0]
        selected = _zone_at(self._prepared_problem._master_zone, selected_address)
        addresses = tuple(zone.address for zone in _trading_zones(selected))
        return addresses or (selected_address,)

    def _prepare_aggregate_profiles(
        self,
    ) -> dict[tuple[str, str], PreparedUtilityLoadProfile]:
        profiles = {}
        for period_id in self.request.period_ids:
            for address in self._aggregate_profile_addresses():
                zone = _zone_at(self._prepared_problem._master_zone, address)
                profiles[(period_id, address)] = prepare_utility_load_profile(
                    zone,
                    self._prepared_profiles[(period_id, address)],
                )
        return profiles

    def _prepare_aggregate_composites(
        self,
    ) -> dict[str, PreparedAggregateComposite]:
        if self.request.base_target is UtilityPlacementBaseTarget.DIRECT:
            return {}
        return {
            period_id: build_aggregate_composite(
                (
                    (address, self._prepared_aggregate_profiles[(period_id, address)])
                    for address in self._aggregate_profile_addresses()
                ),
                approach=self._prepared_problem._master_zone.config.thermal.dt_cont,
            )
            for period_id in self.request.period_ids
        }

    def _candidate_utility_collections(
        self,
        utilities: list[dict[str, object]],
    ):
        master = self._prepared_problem._master_zone
        # Placement orders its levels by temperature, so they take the price
        # that preparation would fill in, without its word that the user gave
        # none.
        price = {"value": master.config.costing.utility_price, "unit": "$/MWh"}
        utility_schemas = [
            UtilitySchema.model_validate({"price": price, **item}) for item in utilities
        ]
        hu_t_min, cu_t_max = self._utility_temperature_extremes
        with warnings.catch_warnings():
            # Nor does a trial need to say which level sets the cooling price.
            warnings.filterwarnings("ignore", message="No cooling water or air is")
            prepared = _get_hot_and_cold_utilities(
                utilities=utility_schemas,
                hu_t_min=hu_t_min,
                cu_t_max=cu_t_max,
                config=master.config,
                dt_cont_multiplier=master.dt_cont_multiplier,
            )
        return (
            prepared.get_hot_utility_streams(),
            prepared.get_cold_utility_streams(),
        )

    def _candidate_problem(
        self,
        utilities: list[dict[str, object]],
    ) -> "PinchProblem":
        candidate = copy(self._prepared_problem)
        candidate._master_zone = _clone_zone_tree_for_target_replay(
            self._prepared_problem._master_zone
        )
        candidate._results = None
        candidate._last_target_run_spec = None
        candidate._period_results = {}
        candidate._period_result_states = {}
        candidate._utility_placement_result = None
        candidate._process_components = {}

        master = candidate._master_zone
        hot_utilities, cold_utilities = self._candidate_utility_collections(utilities)
        for address in self._target_zone_addresses:
            zone = _zone_at(master, address)
            zone.hot_utilities = hot_utilities.copy(deep=True)
            zone.cold_utilities = cold_utilities.copy(deep=True)
            for utilities in (zone.hot_utilities, zone.cold_utilities):
                utilities.set_common_stream_attribute(
                    "delta_t_contribution_multiplier", zone.dt_cont_multiplier
                )
        return candidate

    def _target_candidate(
        self,
        isolated: "PinchProblem",
        period_id: str,
    ):
        prepared_profiles = {
            address: profile
            for (profile_period, address), profile in self._prepared_profiles.items()
            if profile_period == period_id
        }
        options = {
            "period_id": period_id,
            "_prepared_direct_profiles": prepared_profiles,
        }
        if self.request.base_target is UtilityPlacementBaseTarget.DIRECT:
            return isolated._execute_targeting(
                target_id=TargetType.DI.value,
                application_zone=self.request.zone,
                options=options,
                include_subzones=False,
                direct_service_func=direct_heat_integration_service,
            )
        return isolated._execute_targeting(
            target_id=TargetType.II.value,
            application_zone=self.request.zone,
            options=options,
            include_subzones=False,
            indirect_service_func=indirect_heat_integration_service,
        )

    def _allocate_exact_target_replay(
        self,
        period: PlacementPeriodInput,
        placement: DecodedPlacement,
    ) -> AllocationAdapterResult:
        candidate_utilities = _candidate_utility_input(
            self.request,
            placement,
            period,
        )
        isolated = self._candidate_problem(candidate_utilities)
        target = self._target_candidate(isolated, period.period_id)

        snapshot, required_hot, required_cold = _snapshot_from_target(
            isolated,
            self.request,
            self.request.base_target,
            period.period_id,
            target,
        )
        composite = self._prepared_aggregate_composites.get(period.period_id)
        if composite is not None:
            # The target of a zone of sites draws their utilities; the second
            # law is checked on what their processes need and give.
            snapshot = snapshot.model_copy(
                update={
                    "real_temperatures": composite.temperatures,
                    "real_hot_composite": composite.hot_composite,
                    "real_cold_composite": composite.cold_composite,
                }
            )
        period_idx = isolated.period_ids[period.period_id]
        return allocation_result(
            hot_utilities=target.hot_utilities,
            cold_utilities=target.cold_utilities,
            period_idx=period_idx,
            placement=placement,
            required_hot=required_hot,
            required_cold=required_cold,
            snapshot=snapshot,
        )

    def _allocate_cached_aggregate(
        self,
        period: PlacementPeriodInput,
        placement: DecodedPlacement,
    ) -> AllocationAdapterResult:
        return allocate_from_aggregate_profiles(
            period,
            placement,
            (
                self._prepared_aggregate_profiles[(period.period_id, address)]
                for address in self._aggregate_profile_addresses()
            ),
            self._prepared_aggregate_composites[period.period_id],
        )

    def allocate(
        self,
        period: PlacementPeriodInput,
        placement: DecodedPlacement,
    ) -> AllocationAdapterResult:
        if self._replays_target:
            return self._allocate_exact_target_replay(period, placement)
        return self._allocate_cached_aggregate(period, placement)


def _placed_utilities(problem, target):
    """The utilities of ``target`` at the duties a placement gave its levels:
    in a residual case, without the heat its machine rejects to ambient, which
    is charged to the ambient cooler on top (row S2.4)."""
    from ...analysis.targeting.residual import allocate_residual_utilities
    from .residual_utility import residual_basis

    basis = residual_basis(problem)
    if basis is None or not basis.data.rejected:
        return target.hot_utilities, target.cold_utilities
    return allocate_residual_utilities(
        basis.data, target.hot_utilities, target.cold_utilities, by_price=False
    )


def _finalize_placement_case(problem, result):
    """Publish deterministic allocations for exactly the winning study periods.

    Returns each placed level beside its retargeted duty.
    """
    from copy import deepcopy

    outputs = {}
    request = result.request
    method = (
        problem.target.direct_heat_integration
        if request.base_target is UtilityPlacementBaseTarget.DIRECT
        else problem.target.indirect_heat_integration
    )
    rows_by_period: dict[str, list] = {}
    # In the case's own period order, its first period last: the state each
    # retarget leaves is the case's, so the case shows its first period, as
    # a plain problem's default does, whatever order the caller gave
    # (review finding 78).
    ordered = sorted(
        result.best.period_results,
        key=lambda period: problem.period_ids[period.period_id],
    )
    for period in (*ordered[1:], *ordered[:1]):
        rows = rows_by_period.setdefault(period.period_id, [])
        target = method(zone=request.zone, period_id=period.period_id)
        idx = problem.period_ids[period.period_id]
        hot_utilities, cold_utilities = _placed_utilities(problem, target)
        for side, utilities, levels in (
            (UtilitySide.HOT, hot_utilities, period.hot_levels),
            (UtilitySide.COLD, cold_utilities, period.cold_levels),
        ):
            actual = {
                u.name: float(get_scalar_value(u.heat_flow, period_idx=idx))
                for u in utilities
            }
            for level in levels:
                expected = level.allocated_duty.value
                retargeted = actual.get(level.template_key.name, 0.0)
                if not math.isclose(
                    retargeted,
                    expected,
                    rel_tol=1e-5,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        "Final utility allocation differs from the winning placement."
                    )
                rows.append(
                    UtilityPlacementRetargetRow(
                        period_id=period.period_id,
                        side=side,
                        utility=level.template_key.name,
                        kind=level.kind,
                        placement_rank=level.placement_rank,
                        supply_temperature=level.supply_temperature,
                        target_temperature=level.target_temperature,
                        optimizer_duty=level.allocated_duty,
                        retargeted_duty=QuantityValue(
                            value=retargeted, unit=result.units.heat_flow
                        ),
                        is_fallback=level.is_fallback,
                    )
                )
        outputs[period.period_id] = deepcopy(problem._results)
    outputs = {period.period_id: outputs[period.period_id] for period in ordered}
    problem._period_results = outputs
    # Each retarget above retained its period's solved state.
    problem._period_result_states = {
        period_id: problem._period_states[period_id] for period_id in outputs
    }
    # The rows keep the placement's period order.
    return tuple(
        row
        for period in result.best.period_results
        for row in rows_by_period[period.period_id]
    )


def run_problem_utility_placement(
    problem: "PinchProblem",
    *,
    isothermal: int | None = None,
    sensible: int | None = None,
    zone=None,
    period_ids=None,
    maximum_duties=None,
    options=None,
) -> "PinchProblem":
    """Optimize one placement and return its best utilities as a normal case."""
    selected_zone = _resolve_placement_zone(problem, zone)
    request = _build_problem_placement_request(
        problem,
        selected_zone=selected_zone,
        isothermal=isothermal,
        sensible=sensible,
        period_ids=period_ids,
        maximum_duties=maximum_duties,
        options=options,
    )
    blueprints, context = build_problem_placement_context(problem, request)
    resolved_request = _over_periods(
        request, context.scope, tuple(period.period_id for period in context.periods)
    )
    result = optimise_utility_placement(
        request=resolved_request,
        blueprints=blueprints,
        context=context,
        allocation_adapter=(
            _ResidualAllocationAdapter
            if problem._validated_data.residual_basis is not None
            else _ExactTargetReplayAdapter
        )(
            source=_by_temperature(problem.to_problem_json()),
            project_name=problem.project_name,
            request=resolved_request,
            problem_type=type(problem),
        ),
    )
    _warn_of_heat_left_on_defaults(result)
    period = result.best.period_results[0]
    levels_by_side = {
        "Hot": list(period.hot_levels),
        "Cold": list(period.cold_levels),
    }
    for period_result in result.best.period_results:
        for utility_type, levels in (
            ("Hot", period_result.hot_levels),
            ("Cold", period_result.cold_levels),
        ):
            observed = {
                level.template_key.name for level in levels_by_side[utility_type]
            }
            levels_by_side[utility_type].extend(
                level
                for level in levels
                if level.is_fallback and level.template_key.name not in observed
            )

    # The levels are placed as a temperature cascade: the case targets them in
    # that order (the user's answer of 2026-12-21), not by price.
    optimized_input = _by_temperature(problem.to_problem_json())
    sources = _utility_sources(problem, selected_zone, optimized_input["utilities"])
    optimized_input["utilities"] = [
        _optimized_utility(
            level,
            utility_type,
            _source_utility(
                sources[utility_type],
                level,
                utility_type,
                problem.master_zone.config,
                levels,
            ),
            result,
            context.periods[0].level_approach,
        )
        for utility_type, levels in levels_by_side.items()
        for level in levels
    ]
    optimized_case = type(problem)(optimized_input, project_name=problem.project_name)
    from .._problem.targeting.provenance import make_provenance

    retarget_comparison = _finalize_placement_case(optimized_case, result)
    selected = problem._resolve_target_zone(zone)
    optimized_case._utility_placement_result = result.model_copy(
        update={
            "retarget_comparison": retarget_comparison,
            "provenance": make_provenance(
                problem,
                "target.utility_placement",
                selected,
                period_ids=result.period_ids,
                settings=result.request.model_dump(mode="json"),
            ),
        }
    )
    return optimized_case


def _by_temperature(source: dict) -> dict:
    """``source`` targeting its utilities by temperature alone: utility
    placement is a temperature cascade, from the case it reads to the case it
    writes (the user's answer of 2026-12-21)."""
    return source | {
        "options": dict(source.get("options") or {})
        | {"DIRECT_UTILITY_ORDER": "temperature"}
    }


def _utility_sources(
    problem, selected_zone, raw_utilities
) -> dict[str, list[GivenUtility]]:
    """Return each side's original utilities."""
    sources = {}
    for utility_type, attribute in (
        ("Hot", "hot_utilities"),
        ("Cold", "cold_utilities"),
    ):
        # A hot and a cold utility may share a name; a "Both" utility serves
        # either side.
        raw_by_name = {
            utility["name"]: utility
            for utility in raw_utilities
            if utility.get("type") in (utility_type, StreamType.Both.value)
        }
        # A subzone without its own utilities draws on the site's.
        utilities = getattr(selected_zone, attribute) or getattr(
            problem.master_zone, attribute
        )
        sources[utility_type] = [
            GivenUtility(utility, raw_by_name[utility.name])
            for utility in utilities
            if utility.name in raw_by_name
        ]
    return sources


def _level_temperature(quantity) -> float:
    return Value(quantity.value, quantity.unit).to("degC").value


def _source_utility(sources, level, utility_type, config, others=()):
    """Return the same-named original utility, else the nearest by supply, with
    the price and emission factor that ``level`` costs beside the ``others`` of
    its side (``level_cost``)."""
    if not sources:
        return None
    name = level.template_key.name
    supply = _level_temperature(level.supply_temperature)
    target = _level_temperature(level.target_temperature)
    nearest = min(
        sources,
        key=lambda source: (
            not is_placed_for(source.prepared, name, utility_type),
            abs(supply_temperature(source.prepared) - supply),
        ),
    )
    ends = [
        (
            _level_temperature(other.supply_temperature),
            _level_temperature(other.target_temperature),
        )
        for other in others
        if other is not level
    ]
    cost = level_cost(
        sources,
        name,
        utility_type,
        supply,
        target,
        config,
        ends,
        # A fallback stands beyond the process, whatever is given.
        warn=not level.is_fallback and level.allocated_duty.value > 0.0,
    )
    return nearest._replace(given=nearest.given | cost)


def _optimized_utility(
    level, utility_type, source, result, approach
) -> dict[str, object]:
    """Serialise one placed level as it was tried: at its own temperatures with
    the contribution ``approach``, and with its source utility's price, htc and
    emission factor."""
    name = level.template_key.name
    limit = _serialized_limit(result.request, name)
    raw = {} if source is None else source[-1]
    return {
        "name": name,
        "type": utility_type,
        "t_supply": level.supply_temperature.model_dump(),
        "t_target": level.target_temperature.model_dump(),
        "heat_flow": {"value": 0.0, "unit": result.units.heat_flow},
        **({"maximum_heat_flow": limit} if limit is not None else {}),
        "dt_cont": {"value": approach, "unit": INTERNAL_TEMPERATURE_DIFFERENCE},
        **{
            key: raw[key]
            for key in ("htc", "price", "emission_factor")
            if raw.get(key) is not None
        },
    }


__all__ = ["build_problem_placement_context", "run_problem_utility_placement"]


def _residual_placement_snapshot(data):
    p = data.profile
    table = ProblemTable(
        {ProblemTableLabel.T: p.temperatures, ProblemTableLabel.H_NET: p.net}
    )
    hp, cp, _ = table.pinch_idx()
    slices = tuple(
        ProcessEntropySlice(
            interval_index=i,
            side=UtilitySide(s.side),
            temperature_in_kelvin=s.supply_temperature + C_to_K,
            temperature_out_kelvin=s.target_temperature + C_to_K,
            available_duty=s.duty,
            heat_capacity_flow=s.duty / abs(s.supply_temperature - s.target_temperature)
            if s.supply_temperature != s.target_temperature
            else 0.0,
        )
        for i, s in enumerate(data.thermal_slices)
    )
    snapshot = PlacementTargetSnapshot(
        shifted_temperatures=p.temperatures,
        real_temperatures=data.physical_temperatures,
        hot_load_profile=p.heating,
        cold_load_profile=p.cooling,
        real_hot_composite=data.physical_hot_composite,
        real_cold_composite=data.physical_cold_composite,
        hot_pinch_index=int(hp),
        cold_pinch_index=int(cp),
        entropy_slices=slices,
    )
    return snapshot, max(p.heating), max(p.cooling)


class _ResidualAllocationAdapter(_ExactTargetReplayAdapter):
    """Allocate each candidate against the exact same frozen thermal basis."""

    def __init__(self, *, source, project_name, request, problem_type):
        # Builds no case: the residual basis is frozen in the source, so
        # project_name and problem_type are not needed.
        self.data = HPRResidualSnapshot.model_validate(source["residual_basis"]).data
        self.request = request

    def allocate(self, period, placement):
        from ...analysis.targeting.residual import allocate_residual_utilities

        hot, cold = placement_utility_collections(period, placement)
        # Placement is a temperature cascade, as its residual case targets.
        hot, cold = allocate_residual_utilities(self.data, hot, cold, by_price=False)
        snapshot, required_hot, required_cold = _residual_placement_snapshot(self.data)
        return allocation_result(
            hot_utilities=hot,
            cold_utilities=cold,
            period_idx=0,
            placement=placement,
            required_hot=required_hot,
            required_cold=required_cold,
            snapshot=snapshot,
        )
