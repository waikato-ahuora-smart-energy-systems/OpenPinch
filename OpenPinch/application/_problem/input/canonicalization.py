"""Canonical problem-input and zone-tree preparation helpers."""

from __future__ import annotations

import copy
import math
import warnings
from collections import defaultdict
from typing import Any, List, Optional, Tuple

from ....contracts.input import (
    StreamSchema,
    TargetInput,
    UtilitySchema,
    ZoneTreeSchema,
)
from ....domain.configuration import Configuration
from ....domain.enums import ZoneType
from ....domain.zone import Zone


def canonical_problem_inputs(
    input_data: TargetInput,
    *,
    project_name: str,
) -> dict[str, Any]:
    """Build canonical mutable problem inputs with a normalized zone tree."""
    problem_inputs = copy.deepcopy(input_data.model_dump(mode="python"))
    stream_models = [stream.model_copy(deep=True) for stream in input_data.streams]
    zone_tree = (
        input_data.zone_tree.model_copy(deep=True)
        if input_data.zone_tree is not None
        else None
    )
    canonical_zone_tree = _validate_zone_tree_structure(
        zone_tree,
        stream_models,
        project_name,
    )
    problem_inputs["streams"] = [
        stream.model_dump(mode="python") for stream in stream_models
    ]
    problem_inputs["zone_tree"] = canonical_zone_tree.model_dump(mode="python")
    _drop_value_weights([problem_inputs["streams"], problem_inputs["utilities"]])
    return problem_inputs


def _drop_value_weights(item: Any) -> None:
    """Take out the weights beside every value in ``item``. They are those of the
    periods, which the options hold, and would refuse another year's."""
    if isinstance(item, list):
        for part in item:
            _drop_value_weights(part)
    elif isinstance(item, dict):
        if "values" in item:
            item.pop("weights", None)
        for part in item.values():
            _drop_value_weights(part)


def rename_canonical_root(problem_inputs: dict[str, Any], name: str) -> None:
    """Rename the root of canonical inputs and the stream paths that start at it."""
    old_prefix = f"{problem_inputs['zone_tree']['name']}/"
    problem_inputs["zone_tree"]["name"] = name
    for stream in problem_inputs["streams"]:
        if stream["zone"].startswith(old_prefix):
            stream["zone"] = f"{name}/{stream['zone'].removeprefix(old_prefix)}"
    # An explicit option would otherwise override the renamed root on rebuild.
    options = problem_inputs.get("options")
    if options and "PROBLEM_TOP_ZONE_NAME" in options:
        options["PROBLEM_TOP_ZONE_NAME"] = name


def _build_zone_config(
    *,
    options: Configuration | dict | None,
    top_zone_name: str,
    top_zone_identifier: str,
) -> Configuration:
    """Construct a zone config without discarding caller-provided settings.

    A ``PROBLEM_TOP_ZONE_NAME`` option names the root as ``project_name``
    does, so its dots become dashes too (review finding 56)."""
    if isinstance(options, dict) and isinstance(
        options.get("PROBLEM_TOP_ZONE_NAME"), str
    ):
        options = {
            **options,
            "PROBLEM_TOP_ZONE_NAME": _zone_label(options["PROBLEM_TOP_ZONE_NAME"]),
        }
    if options is None:
        return Configuration(
            top_zone_name=top_zone_name,
            top_zone_identifier=top_zone_identifier,
        )

    if isinstance(options, Configuration):
        config = copy.deepcopy(options)
        config.update_values(
            PROBLEM_TOP_ZONE_NAME=top_zone_name,
            PROBLEM_TOP_ZONE_IDENTIFIER=top_zone_identifier,
        )
        return config

    if isinstance(options, dict):
        return Configuration(
            options=options,
            top_zone_name=top_zone_name,
            top_zone_identifier=top_zone_identifier,
        )

    raise TypeError("options must be a Configuration, dict, or None.")


def _zone_label(name):
    """``name`` as a zone's name: its dots written as dashes.

    A stream's zone label is read that way (a dot separates a zone from a
    stream in a stream's key), so a zone named with a dot, the root named
    for the project among them, would not be the zone its own streams
    name.
    """
    if not isinstance(name, str) or "." not in name:
        return name
    changed = name.replace(".", "-")
    warnings.warn(
        f"Name {name!r} was changed to {changed!r}: dots become dashes.",
        UserWarning,
        stacklevel=2,
    )
    return changed


def _get_validated_zone_info(
    zone_tree: ZoneTreeSchema, project_name: str = None, depth: int = 0
) -> Tuple[str, str]:
    """Get from input data (zone_tree) the type for the top level zone."""
    if isinstance(zone_tree, ZoneTreeSchema):
        normalized_type = (zone_tree.type or "").strip()
        type_map = {
            "Zone": ZoneType.P.value,
            "Sub-Zone": ZoneType.P.value,
            "Process Zone": ZoneType.P.value,
            "Unit Operation": ZoneType.UO.value,
            "Site": ZoneType.S.value,
            "Community": ZoneType.C.value,
            "Region": ZoneType.R.value,
            "Utility Zone": ZoneType.U.value,
        }
        if normalized_type:
            try:
                zone_type = type_map[normalized_type]
            except KeyError as exc:
                raise ValueError(
                    "Zone name and type could not be identified correctly."
                ) from exc
        else:
            zone_type = None

        if not normalized_type or normalized_type == "Zone":
            if depth == 0:
                zone_type = ZoneType.S.value
            elif depth == 1:
                zone_type = ZoneType.P.value
            else:
                zone_type = ZoneType.UO.value

        zone_name = _zone_label(zone_tree.name)
    else:
        zone_type = ZoneType.S.value
        zone_name = _zone_label(project_name)
    return zone_name, zone_type


def _validate_input_data(
    zone_tree: ZoneTreeSchema = None,
    streams: Optional[List[StreamSchema]] = None,
    utilities: Optional[List[UtilitySchema]] = None,
    config: Optional[Configuration] = None,
):
    """Check and complete input data where safe defaults are available."""
    streams_list = [] if streams is None else list(streams)
    utilities_list = [] if utilities is None else list(utilities)
    cfg = config or Configuration()

    streams_list = _validate_streams_passed_in(streams_list)
    utilities_list = _validate_utilities_passed_in(utilities_list)
    cfg = _validate_config_data_completed(cfg)
    zone_tree = _validate_zone_tree_structure(
        zone_tree, streams_list, cfg.problem.top_zone_name
    )
    return zone_tree, streams_list, utilities_list, cfg


def _create_nested_zones(
    parent_zone: Zone, zone_tree: ZoneTreeSchema, config: Configuration
) -> Zone:
    """Recursively construct a Zone hierarchy from a ZoneTreeSchema."""
    if not zone_tree.children:
        return parent_zone

    for child_schema in zone_tree.children:
        child_zone = Zone(
            name=child_schema.name,
            type=child_schema.type,
            config=config,
            parent_zone=parent_zone,
        )
        child_zone.made_for_streams = child_schema.made_for_streams
        parent_zone.add_zone(child_zone, sub=True)
        _create_nested_zones(child_zone, child_schema, config)

    return parent_zone


def _resolve_zone_dt_cont_multiplier(
    zone_tree: ZoneTreeSchema | None,
    inherited_multiplier: float | None,
) -> float:
    """Resolve a zone's effective ``dt_cont`` multiplier with inheritance."""
    if zone_tree is None or zone_tree.dt_cont_multiplier is None:
        return 1.0 if inherited_multiplier is None else float(inherited_multiplier)
    value = float(zone_tree.dt_cont_multiplier)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("dt_cont_multiplier must be a finite non-negative value.")
    return value


def _apply_zone_dt_cont_multiplier(
    parent_zone: Zone,
    zone_tree: ZoneTreeSchema,
    inherited_multiplier: float | None = None,
) -> Zone:
    """Recursively apply dt_cont_multiplier values for zone_tree."""
    parent_zone.dt_cont_multiplier = _resolve_zone_dt_cont_multiplier(
        zone_tree=zone_tree,
        inherited_multiplier=inherited_multiplier,
    )
    if zone_tree.children is None:
        return parent_zone

    for child_schema in zone_tree.children:
        child_zone = parent_zone.get_subzone(loc=child_schema.name)
        if child_zone is None:
            continue
        _apply_zone_dt_cont_multiplier(
            parent_zone=child_zone,
            zone_tree=child_schema,
            inherited_multiplier=parent_zone.dt_cont_multiplier,
        )
    return parent_zone


def _rewrite_stream_zones_from_tree(
    zone_tree: ZoneTreeSchema, streams: Optional[List[StreamSchema]]
) -> None:
    """Rewrite stream.zone values to the fully-qualified zone-tree path."""
    if not streams:
        return

    all_paths: List[List[str]] = []
    path_to_node: dict[Tuple[str, ...], ZoneTreeSchema] = {}

    def _collect_paths(node: ZoneTreeSchema, prefix: List[str]) -> None:
        current_path = prefix + [node.name]
        all_paths.append(current_path)
        path_to_node[tuple(current_path)] = node
        for child in node.children or []:
            _collect_paths(child, current_path)

    _collect_paths(zone_tree, [])

    canonical_paths = {"/".join(path) for path in all_paths}
    if zone_tree.children is None:
        zone_tree.children = []

    for stream in streams:
        zone_label = getattr(stream, "zone", None)
        if not zone_label:
            continue
        components = [part.strip() for part in zone_label.split("/") if part.strip()]
        if not components:
            continue

        label_joined = "/".join(components)
        components_tuple = tuple(components)

        if label_joined in canonical_paths:
            stream.zone = label_joined
            continue

        candidate_paths: List[Tuple[str, ...]] = []
        for path_tuple in path_to_node.keys():
            if len(path_tuple) >= len(components_tuple) and list(path_tuple)[
                -len(components_tuple) :
            ] == list(components_tuple):
                candidate_paths.append(path_tuple)

        below_the_top = (zone_tree.name, *components_tuple)
        written = [
            path for path in candidate_paths if not path_to_node[path].made_for_streams
        ]
        if len(candidate_paths) == 1:
            stream.zone = "/".join(candidate_paths[0])
        elif below_the_top in candidate_paths:
            # Of several zones that a label fits, the one it is the address of.
            stream.zone = "/".join(below_the_top)
        elif len(written) == 1:
            # Else the case's own: a zone made for streams has a name that the
            # case did not write, which can be that of the zone above it.
            stream.zone = "/".join(written[0])

    placed: dict[str, List[StreamSchema]] = defaultdict(list)
    for stream in streams:
        placed[stream.zone].append(stream)
    _give_own_streams_a_zone(zone_tree, [zone_tree.name], placed)


def _give_own_streams_a_zone(
    zone: ZoneTreeSchema, path: List[str], placed: dict[str, List[StreamSchema]]
) -> None:
    """Give the streams placed on a zone that has zones of its own a zone below
    it, from the top zone down, since its aggregate and site rows count the
    zones below it alone.

    On a process each is a unit operation of its own. On any other zone, and
    on the top zone whatever it is, they are one process together.
    """
    own = placed.pop("/".join(path), [])
    if own and len(path) == 1:
        _gather_in_one_process(zone, path, own)
    elif own and zone.children:
        if zone.type in {ZoneType.P.value, ZoneType.UO.value}:
            for stream in sorted(own, key=lambda item: item.name):
                _give_own_operation(zone, path, stream)
        else:
            _gather_in_one_process(zone, path, own)
    for child in zone.children or []:
        _give_own_streams_a_zone(child, [*path, child.name], placed)


def _gather_in_one_process(
    zone: ZoneTreeSchema, path: List[str], streams: List[StreamSchema]
) -> None:
    """Read streams on a zone as a case without a zone tree reads those of its
    top zone: as one process with the zone's name, and a unit operation for each
    stream.

    A process that has that name already takes them in.
    """
    taken = {child.name: child for child in zone.children}
    process = taken.get(zone.name)
    if process is None or process.type != ZoneType.P.value:
        name, number = zone.name, 1
        while name in taken:
            number += 1
            name = f"{zone.name}_{number}"
        process = ZoneTreeSchema(
            name=name, type=ZoneType.P.value, made_for_streams=True
        )
        zone.children.append(process)
    for stream in sorted(streams, key=lambda item: item.name):
        _give_own_operation(process, [*path, process.name], stream)


def _give_own_operation(
    zone: ZoneTreeSchema, path: List[str], stream: StreamSchema
) -> None:
    """Give a stream a unit operation of its own (O1, O2, ...) in ``zone``."""
    if zone.children is None:
        zone.children = []
    taken = {child.name for child in zone.children}
    number = 1
    while f"O{number}" in taken:
        number += 1
    operation = ZoneTreeSchema(
        name=f"O{number}", type=ZoneType.UO.value, made_for_streams=True
    )
    zone.children.append(operation)
    stream.zone = "/".join([*path, f"O{number}"])


def _validate_zone_tree_structure(
    zone_tree: ZoneTreeSchema = None,
    streams: Optional[List[StreamSchema]] = None,
    top_zone_name: str = None,
) -> ZoneTreeSchema:
    """Normalise a provided zone tree or synthesise one from stream zone paths."""
    if isinstance(zone_tree, ZoneTreeSchema):
        if zone_tree.type == ZoneType.U.value:
            raise ValueError("Pinch analysis does not apply to Utility Zones.")

        def _check_zone_tree(
            parent_schema: ZoneTreeSchema, depth: int = 0
        ) -> ZoneTreeSchema:
            zone_name, zone_type = _get_validated_zone_info(parent_schema, depth=depth)
            parent_schema.name = zone_name
            parent_schema.type = zone_type
            if parent_schema.dt_cont_multiplier is not None:
                parent_schema.dt_cont_multiplier = _resolve_zone_dt_cont_multiplier(
                    parent_schema,
                    inherited_multiplier=None,
                )

            if not parent_schema.children:
                return parent_schema

            originals: dict[str, str] = {}
            for child_schema in parent_schema.children:
                original = child_schema.name
                _check_zone_tree(child_schema, depth + 1)
                _refuse_collision(originals, child_schema.name, original)

            return parent_schema

        zone_tree = _check_zone_tree(zone_tree, depth=0)
        _rewrite_stream_zones_from_tree(zone_tree, streams)
        return zone_tree

    if not isinstance(top_zone_name, str):
        top_zone_name = ZoneType.S.value

    root = {"name": top_zone_name, "type": ZoneType.S.value, "children": {}}
    stream_iter = [stream for stream in (streams or []) if stream.zone]

    def _split_zone_name(name: str):
        if "/" in name:
            return [z.strip() for z in name.split("/") if z.strip()]
        return [name]

    # Where every label starts with the top zone's name and names a zone after
    # it, "Site/A" is the process A of the site Site, as it is beside a zone
    # tree. Else a process may share the site's name ("Mill/Digester" beside
    # "Paper" in the project Mill), and the labels are read as written.
    top_path = [part.replace(".", "-") for part in _split_zone_name(top_zone_name)]
    paths = {stream.zone: _split_zone_name(stream.zone) for stream in stream_iter}
    below = {
        label: path[len(top_path) :]
        for label, path in paths.items()
        if len(path) > len(top_path)
        and [part.replace(".", "-") for part in path[: len(top_path)]] == top_path
    }
    if len(below) == len(paths):
        paths = below
    elif below:
        named = ", ".join(repr(label) for label in paths if label in below)
        others = ", ".join(repr(label) for label in paths if label not in below)
        warnings.warn(
            f"Zone labels {named} start with the site's own name and {others} "
            f"do not, so {top_zone_name!r} is read as a process of the site. "
            "Start every label with the site's name, or none.",
            UserWarning,
            stacklevel=2,
        )

    zone_counters = defaultdict(int)

    def _build_full_path(path_components: List[str], operation_zone_name: str) -> str:
        if path_components:
            return "/".join([root["name"], *path_components, operation_zone_name])
        return "/".join([root["name"], operation_zone_name])

    originals: dict[tuple, str] = {}
    for stream in sorted(stream_iter, key=lambda item: (item.zone, item.name)):
        z_path = paths[stream.zone]
        current = root
        path_components: List[str] = []
        for raw_name in z_path:
            # A zone's name has its dots written as dashes wherever it comes
            # from; two that become one are refused (review of #612).
            zone_name = _zone_label(raw_name)
            _refuse_collision(
                originals, (*path_components, zone_name), raw_name, zone_name
            )
            if zone_name not in current["children"]:
                current["children"][zone_name] = {
                    "name": zone_name,
                    "type": ZoneType.P.value,
                    "children": {},
                }
            current = current["children"][zone_name]
            path_components.append(zone_name)

        zone_key = tuple(path_components)
        zone_counters[zone_key] += 1

        operation_zone_name = f"O{zone_counters[zone_key]}"

        current["children"][operation_zone_name] = {
            "name": operation_zone_name,
            "type": ZoneType.UO.value,
            "children": {},
        }
        stream.zone = _build_full_path(path_components, operation_zone_name)

    def _build_tree(node_dict):
        children = [_build_tree(child) for child in node_dict["children"].values()]
        return ZoneTreeSchema(
            name=node_dict["name"],
            type=node_dict["type"],
            children=children if children else None,
        )

    return ZoneTreeSchema.model_validate(_build_tree(root))


def _refuse_collision(originals: dict, key, original: str, cleaned=None) -> None:
    """Refuse two zone names that become one when their dots become dashes
    ("Unit 1.0" and "Unit 1-0"): they would be merged into one zone
    (review finding 56)."""
    cleaned = key if cleaned is None else cleaned
    earlier = originals.setdefault(key, original)
    if earlier != original:
        raise ValueError(
            f"Zone names {earlier!r} and {original!r} both become "
            f"{cleaned!r}; rename one of them."
        )


def _validate_streams_passed_in(streams: List[StreamSchema]) -> list:
    """Raises an error if no streams are passed in."""
    if len(streams) == 0:
        raise ValueError("At least one stream is required")
    return streams


def _validate_utilities_passed_in(utilities: List[UtilitySchema]) -> list:
    """Check if any utilities are passed in."""
    return [] if utilities is None else utilities


def _validate_config_data_completed(config: Configuration) -> Configuration:
    """Validates that the configuration settings make logical sense."""
    # Option -> (value given, value taken).
    repairs: dict[str, tuple] = {}
    if (
        not isinstance(config.costing.annual_op_time, (int, float))
        or config.costing.annual_op_time == 0
    ):
        repairs["COSTING_ANNUAL_OP_TIME"] = (config.costing.annual_op_time, 365 * 24)
    if config.power.turbine_work_enabled and config.power.turb_p_in > 220:
        repairs["POWER_TURB_P_IN"] = (config.power.turb_p_in, 200)
    if config.thermal.dt_phase_change <= 0:
        repairs["THERMAL_DT_PHASE_CHANGE"] = (config.thermal.dt_phase_change, 0.01)
    if config.thermal.dt_cont < 0:
        repairs["THERMAL_DT_CONT"] = (config.thermal.dt_cont, 0.0)
    if repairs:
        config.update_values(**{key: taken for key, (_given, taken) in repairs.items()})
    # The value is kept as changed, and said (review finding 78).
    for key, (given, taken) in repairs.items():
        warnings.warn(
            f"{key} is {_shown(given)}; it is taken as {_shown(taken)}.",
            UserWarning,
            stacklevel=2,
        )
    return config


def _shown(value) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else repr(value)
