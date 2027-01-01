"""Construct validated :class:`Zone` trees and attach stream/utility data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ....analysis.targeting.cascade import net_heat_cascade
from ....analysis.targeting.utilities import mark_outside_air, outside_air_duty
from ....contracts.input import StreamSchema, UtilitySchema, ZoneTreeSchema
from ....contracts.units import (
    filled_input_value,
    heat_flow_from_heat_capacity_flowrate,
    standardise_input_value,
)
from ....domain.configuration import tol
from ....domain.enums import StreamType, ZoneType
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ....domain.value import Value
from ....domain.value_resolution import resolve_value_array
from ....domain.zone import Zone
from . import canonicalization as _canonicalization
from .segments import _create_segmented_process_stream
from .utilities import (
    UtilityInputs,
    _set_utilities_for_zone_and_subzones,
)

__all__ = ["prepare_problem"]


def prepare_problem(
    streams: Optional[List[StreamSchema]] = None,
    utilities: Optional[List[UtilitySchema]] = None,
    options: Optional[Dict[str, Any]] = None,
    project_name: str = "Site",
    zone_tree: ZoneTreeSchema = None,
) -> Zone:
    """Build the top-level zone hierarchy for analysis."""
    streams = [] if streams is None else list(streams)
    utilities = [] if utilities is None else list(utilities)

    top_zone_name, top_zone_identifier = _canonicalization._get_validated_zone_info(
        zone_tree,
        project_name,
    )
    config = _canonicalization._build_zone_config(
        options=options,
        top_zone_name=top_zone_name,
        top_zone_identifier=top_zone_identifier,
    )
    # A PROBLEM_TOP_ZONE_IDENTIFIER option overrides the tree's root type, so
    # the root is checked here as a given tree's is (review finding 32).
    if config.problem.top_zone_identifier == ZoneType.U.value:
        raise ValueError("Pinch analysis does not apply to Utility Zones.")
    zone_tree, streams, utilities, config = _canonicalization._validate_input_data(
        zone_tree=zone_tree,
        streams=streams,
        utilities=utilities,
        config=config,
    )
    master_zone = Zone(
        name=config.problem.top_zone_name,
        type=config.problem.top_zone_identifier,
        config=config,
    )
    master_zone = _canonicalization._create_nested_zones(
        parent_zone=master_zone,
        zone_tree=zone_tree,
        config=master_zone.config,
    )
    # Zone multipliers must be set before the streams are built: each stream
    # takes its zone's multiplier, and the default utilities are placed from
    # the shifted process temperatures.
    master_zone = _canonicalization._apply_zone_dt_cont_multiplier(
        parent_zone=master_zone,
        zone_tree=zone_tree,
    )
    process_streams, process_zone_paths = _build_process_stream_collection(
        master_zone=master_zone,
        streams=sorted(streams, key=lambda stream: stream.name),
    )
    master_zone = _assign_process_streams_to_subzones(
        master_zone=master_zone,
        process_streams=process_streams,
        process_zone_paths=process_zone_paths,
    )
    master_zone.import_hot_and_cold_streams_from_sub_zones()
    # After the streams: the default utilities are placed by their
    # temperatures, and heat rejection is priced by the cooling they need.
    hu_t_min, cu_t_max = _find_extreme_process_temperatures(
        hot_streams=process_streams.get_hot_process_streams(),
        cold_streams=process_streams.get_cold_process_streams(),
    )
    master_zone.utility_inputs = UtilityInputs(
        utilities=tuple(utilities),
        hu_t_min=hu_t_min,
        cu_t_max=cu_t_max,
        dt_cont_multiplier=master_zone.dt_cont_multiplier,
        placement_multiplier=_largest_dt_cont_multiplier(master_zone),
        cooling_need=tuple(
            _cooling_need(master_zone, n) for n in range(len(master_zone.period_ids))
        ),
    )
    utility_streams = master_zone.utility_inputs.prepare(master_zone.config)
    master_zone = _set_utilities_for_zone_and_subzones(
        zone=master_zone,
        hot_utilities=utility_streams.get_hot_utility_streams(),
        cold_utilities=utility_streams.get_cold_utility_streams(),
    )
    master_zone = _canonicalization._apply_zone_dt_cont_multiplier(
        parent_zone=master_zone,
        zone_tree=zone_tree,
    )
    return master_zone


def _build_process_stream_collection(
    master_zone: Zone,
    streams: List[StreamSchema],
) -> tuple[StreamCollection, Dict[str, str]]:
    """Build one canonical collection of prepared process streams, and the
    address of each one's zone by its key."""
    process_streams = StreamCollection()
    process_streams.set_period_context(
        period_ids=master_zone.period_ids,
        weights=master_zone.weights,
        num_periods=master_zone.num_periods,
    )
    process_zone_paths: Dict[str, str] = {}

    for stream_schema in streams:
        # A stream without its own dt_cont or htc uses THERMAL_DT_CONT or
        # THERMAL_HTC, as utilities do.
        thermal = master_zone.config.thermal
        filled = {
            field_name: filled_input_value(
                getattr(thermal, field_name), field_name=field_name
            )
            for field_name in ("dt_cont", "htc")
            if getattr(stream_schema, field_name) is None
        }
        if filled:
            stream_schema = stream_schema.model_copy(update=filled)
        zone = master_zone.get_subzone(stream_schema.zone)
        if zone is None:
            raise ValueError(
                f"Validated stream '{stream_schema.name}' could not resolve zone "
                f"'{stream_schema.zone}'."
            )
        stream_obj = _create_process_stream(
            stream=stream_schema,
            zone=zone,
        )
        machine = stream_schema.heat_pump
        if machine is not None and machine.role in ("ambient_source", "ambient_sink"):
            mark_outside_air(stream_obj)
        stream_key = _build_process_stream_key(
            zone_path=zone.address,
            stream_obj=stream_obj,
        )
        resolved_key = process_streams.add(
            stream=stream_obj,
            key=stream_key,
            prevent_overwrite=True,
        )
        process_zone_paths[resolved_key] = zone.address

    return process_streams, process_zone_paths


def _assign_process_streams_to_subzones(
    master_zone: Zone,
    process_streams: StreamCollection,
    process_zone_paths: Dict[str, str],
) -> Zone:
    """Attach prepared process streams to their owning zones by reference."""
    for stream_key, stream_obj in process_streams.items():
        zone_path = process_zone_paths.get(stream_key)
        if zone_path is None:
            raise RuntimeError(
                f"Prepared process stream '{stream_key}' is missing a zone mapping."
            )

        zone = master_zone.get_subzone(zone_path)
        if zone is None:
            raise ValueError(
                f"Prepared process stream '{stream_obj.name}' could not resolve zone "
                f"'{zone_path}'."
            )

        if stream_obj.stream_type == StreamType.Hot.value:
            zone.hot_streams.add(stream_obj, key=stream_key, prevent_overwrite=False)
        elif stream_obj.stream_type == StreamType.Cold.value:
            zone.cold_streams.add(
                stream_obj,
                key=stream_key,
                prevent_overwrite=False,
            )
        else:
            raise ValueError(
                f"Process stream '{stream_obj.name}' must classify as Hot or Cold, "
                f"got '{stream_obj.stream_type}'."
            )
    return master_zone


def _validate_stream_temperatures(stream: StreamSchema, config=None):
    """Validate that supply and target temperatures align with stream type."""
    # Compare in canonical units: 100 K and 100 degC are different temperatures.
    t_supply = standardise_input_value(
        stream.t_supply, field_name="t_supply", config=config
    ).period_values
    t_target = standardise_input_value(
        stream.t_target, field_name="t_target", config=config
    ).period_values
    heat_flow = _stream_heat_flow(stream, config).period_values
    undirected = _enthalpy_direction(stream, config) == 0.0
    if np.all((abs(t_supply - t_target) < tol) * (heat_flow != 0.0) * undirected):
        raise ValueError(
            f"Process stream '{stream.name}' must classify as Hot or Cold."
        )


def _enthalpy_direction(stream: StreamSchema, config=None) -> np.ndarray:
    """Per period, the sign of ``h_target - h_supply``: -1 for a stream that
    gives heat, 1 for one that takes it, 0 without both enthalpies. A stream
    that changes phase at one temperature has no other direction (review
    finding 12)."""
    if stream.h_supply is None or stream.h_target is None:
        return np.zeros(1)
    h_supply = standardise_input_value(
        stream.h_supply, field_name="h_supply", config=config
    ).period_values
    h_target = standardise_input_value(
        stream.h_target, field_name="h_target", config=config
    ).period_values
    return np.nan_to_num(np.sign(np.asarray(h_target) - np.asarray(h_supply)))


def _stream_heat_flow(stream: StreamSchema, config=None) -> Value:
    """Return the stream's heat flow, derived from its CP when not given."""
    given = resolve_value_array(stream.heat_flow)
    if given.size and not np.all(np.isnan(given)):
        return standardise_input_value(
            stream.heat_flow, field_name="heat_flow", config=config
        )
    return heat_flow_from_heat_capacity_flowrate(
        *(
            standardise_input_value(
                getattr(stream, field), field_name=field, config=config
            )
            for field in ("t_supply", "t_target", "heat_capacity_flowrate")
        )
    )


def _create_process_stream(stream: StreamSchema, zone: Zone) -> Stream:
    """Create a process :class:`Stream` from one validated schema record."""
    if stream.segments is not None or stream.profile is not None:
        return _create_segmented_process_stream(stream, zone)
    _validate_stream_temperatures(stream, zone.config)
    supply_temperature = standardise_input_value(
        stream.t_supply,
        field_name="t_supply",
        config=zone.config,
    )
    target_temperature = _widen_near_isothermal_target(
        supply_temperature,
        standardise_input_value(
            stream.t_target,
            field_name="t_target",
            config=zone.config,
        ),
        minimum_span=zone.config.thermal.dt_phase_change,
        direction=_enthalpy_direction(stream, zone.config),
    )
    stream_obj = Stream(
        name=stream.name,
        supply_temperature=supply_temperature,
        target_temperature=target_temperature,
        supply_pressure=standardise_input_value(
            stream.p_supply,
            field_name="p_supply",
            config=zone.config,
        ),
        target_pressure=standardise_input_value(
            stream.p_target,
            field_name="p_target",
            config=zone.config,
        ),
        supply_enthalpy=standardise_input_value(
            stream.h_supply,
            field_name="h_supply",
            config=zone.config,
        ),
        target_enthalpy=standardise_input_value(
            stream.h_target,
            field_name="h_target",
            config=zone.config,
        ),
        heat_flow=_stream_heat_flow(stream, zone.config),
        delta_t_contribution=standardise_input_value(
            stream.dt_cont,
            field_name="dt_cont",
            config=zone.config,
        ),
        delta_t_contribution_multiplier=zone.dt_cont_multiplier,
        heat_transfer_coefficient=standardise_input_value(
            stream.htc,
            field_name="htc",
            config=zone.config,
        ),
        is_process_stream=True,
        fluid_name=stream.fluid_name,
        fluid_phase=stream.fluid_phase,
    )
    stream_obj.is_active = stream.active
    return stream_obj


def _widen_near_isothermal_target(
    supply: Value,
    target: Value,
    *,
    minimum_span: float,
    direction: np.ndarray | None = None,
) -> Value:
    """Widen a stream's temperature span to at least ``minimum_span``.

    A near-isothermal stream (e.g. condensing steam) narrower than the problem
    table's interval tolerance would drop out of every interval and lose its
    duty. Its target moves away from the supply to ``minimum_span``
    (``THERMAL_DT_PHASE_CHANGE``); the duty is unchanged. An exactly
    isothermal one moves the way ``direction`` (per period, -1 for a stream
    that gives heat, 1 for one that takes it, 0 for none) says.
    """
    if minimum_span <= 0.0:
        return target
    supply_values = np.asarray(supply.period_values, dtype=float)
    target_values = np.asarray(target.period_values, dtype=float)
    if direction is None:
        direction = np.zeros(1)
    supply_values, target_values, direction = np.broadcast_arrays(
        supply_values, target_values, np.asarray(direction, dtype=float)
    )
    delta = target_values - supply_values
    sign = np.where(delta == 0.0, direction, np.sign(delta))
    narrow = np.isfinite(delta) & (np.abs(delta) < minimum_span) & (sign != 0.0)
    if not narrow.any():
        return target
    widened = target_values.copy()
    widened[narrow] = supply_values[narrow] + sign[narrow] * minimum_span
    unit = target.to_dict()["unit"]
    if widened.size == 1:
        return Value({"value": float(widened[0]), "unit": unit})
    return Value({"values": widened.tolist(), "unit": unit})


def _build_process_stream_key(zone_path: str, stream_obj: Stream) -> str:
    """Build a stable canonical key for one prepared process stream."""
    return ".".join([zone_path, stream_obj.name])


def _largest_dt_cont_multiplier(zone: Zone) -> float:
    """Largest ``dt_cont`` multiplier in ``zone`` and its subzones.

    Every zone gets its own copy of the utilities, shifted by that zone's
    multiplier, so the default utilities are placed for the largest one; in
    every other zone they then sit beyond the process temperatures.
    """
    return max(
        [float(zone.dt_cont_multiplier)]
        + [_largest_dt_cont_multiplier(sub) for sub in zone.subzones.values()]
    )


def _cooling_need(zone: Zone, period_idx: int) -> float:
    """The cooling (kW) the processes of ``zone`` need in a period, each on
    its own at its heat recovery, and the heat that the machines on its
    streams reject to outside air: no target of the case needs more, before
    the work of any machine is added."""
    if zone.subzones and zone.type != ZoneType.P.value:
        return sum(_cooling_need(sub, period_idx) for sub in zone.subzones.values())
    _, net_heat = net_heat_cascade(
        zone.hot_streams, zone.cold_streams, period_idx=period_idx
    )
    need = float(net_heat[-1]) if net_heat.size else 0.0
    return need + outside_air_duty(zone, period_idx, "cold")


def _find_extreme_process_temperatures(
    hot_streams: StreamCollection,
    cold_streams: StreamCollection,
) -> Tuple[float, float]:
    """Find cold-stream high and hot-stream low target temperatures."""
    hot_streams = [stream for stream in hot_streams if stream.is_active]
    cold_streams = [stream for stream in cold_streams if stream.is_active]
    if len(hot_streams) == 0 and len(cold_streams) == 0:
        return 20, 20
    hu_t_min: float = None
    cu_t_max: float = None
    stream: Stream
    for stream in hot_streams:
        thermal_segments = stream.segments or (stream,)
        for segment in thermal_segments:
            segment_min = segment.shifted_minimum_temperature.min
            if cu_t_max is None or cu_t_max > segment_min:
                cu_t_max = segment_min
    for stream in cold_streams:
        thermal_segments = stream.segments or (stream,)
        for segment in thermal_segments:
            segment_max = segment.shifted_maximum_temperature.max
            if hu_t_min is None or hu_t_min < segment_max:
                hu_t_min = segment_max
    if hu_t_min is None:
        hu_t_min = cu_t_max
    if cu_t_max is None:
        cu_t_max = hu_t_min
    return float(hu_t_min), float(cu_t_max)
