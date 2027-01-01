"""Application-owned case derivation with independent runtime ownership."""

import math
from collections.abc import Mapping
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from ...analysis.heat_exchanger_networks.solver.arrays import check_forbidden_matches
from ...analysis.heat_pumps.common.air import UTILITY_BAND_MAX_SPAN_K
from ...analysis.heat_pumps.common.streams import get_ambient_air_stream
from ...analysis.heat_pumps.design_point import design_point, period_points
from ...analysis.machine_approach import machine_multiplier
from ...contracts.units import (
    INPUT_UNIT_RULES,
    standardise_input_value,
    without_period_ids,
)
from ...domain.configuration import tol
from ...domain.configuration_fields import validate_internal_configuration_options
from ...domain.enums import StreamType, ZoneType
from ...domain.stream import Stream
from ...domain.stream_linearisation import align_temperature_heat_profiles
from ...domain.targets import (
    DirectHeatPumpTarget,
    DirectRefrigerationTarget,
    IndirectHeatPumpTarget,
    IndirectRefrigerationTarget,
)
from ...domain.zone import find_zones, is_made_below_the_top
from .._problem.input.utilities import _set_utilities_for_zone_and_subzones
from .._problem.targeting.state import snapshot_problem


def _within(address: str, ancestor: str) -> bool:
    return address == ancestor or address.startswith(ancestor + "/")


def _tree_along(tree: dict, path: list[str]) -> dict:
    """The zone tree reduced to the zones on ``path`` and the last one's subtree."""
    if len(path) == 1:
        return tree
    children = [
        _tree_along(child, path[1:])
        for child in tree.get("children") or ()
        if child["name"] == path[1]
    ]
    return tree | {"children": children}


def _ancestry(zone) -> list[str]:
    """Zone names from the root down to ``zone``; a name may contain "/"."""
    names = []
    while zone is not None:
        names.append(zone.name)
        zone = zone.parent_zone
    return names[::-1]


def own_forbidden_matches(problem, case, pairs) -> list[list[str]]:
    """The ``HENS_FORBIDDEN_MATCHES`` ``pairs`` of a zone's ``case``, by full key.

    Names are read on ``problem``, the whole one, which refuses a name that
    nothing in it has. A name that several zones share is ``case``'s own
    where it has one. A pair is ``case``'s when each process stream in it is;
    a pair across two zones is no zone's.
    """
    whole, own = problem._require_prepared_root_zone(), case.master_zone
    sides = ("hot_streams", "cold_streams")
    everywhere = [[key for key, _ in getattr(whole, side).items()] for side in sides]
    here = [[key for key, _ in getattr(own, side).items()] for side in sides]

    def full_key(name: str, side: int) -> str:
        def named(keys):
            return [key for key in keys if key.endswith("." + name)]

        shared, found = named(everywhere[side]), named(here[side])
        return found[0] if len(shared) > 1 and len(found) == 1 else name

    matched = check_forbidden_matches(
        problem, [[full_key(hot, 0), full_key(cold, 1)] for hot, cold in pairs]
    )
    others = {key for keys in everywhere for key in keys}.difference(*here)
    return [pair for pair in matched if others.isdisjoint(pair)]


def zone_options(problem, case, options):
    """A design call's ``options`` for a zone's ``case`` of ``problem``: of
    their ``HENS_FORBIDDEN_MATCHES``, the zone's own."""
    key = "HENS_FORBIDDEN_MATCHES"
    if not isinstance(options, Mapping) or not options.get(key):
        return options
    pairs = validate_internal_configuration_options({key: options[key]})[key]
    return {**options, key: own_forbidden_matches(problem, case, pairs)}


def _zone_case(problem, zone):
    """A new problem holding one zone's streams with every utility.

    The zones above it are kept, without their other subzones, so stream keys
    match the source problem's. The utilities are the source problem's
    prepared ones, defaults included: preparation places a default from the
    streams' temperatures, which the zone's streams alone would change. Plant
    profile data and any network are not carried over.
    """
    if problem._process_components:
        raise ValueError(
            "a zone case cannot be derived from a problem with process components."
        )
    source = problem.to_problem_json()
    source["streams"] = [
        record for record in source["streams"] if _within(record["zone"], zone.address)
    ]
    source["zone_tree"] = _tree_along(source["zone_tree"], _ancestry(zone))
    source["network"] = None
    source["plant_profile_data"] = []
    case = type(problem)(source, project_name=problem.project_name)
    site = problem._require_prepared_root_zone()
    if site.config.hens.forbidden_matches:
        case.update_options(
            {
                "HENS_FORBIDDEN_MATCHES": own_forbidden_matches(
                    problem, case, site.config.hens.forbidden_matches
                )
            }
        )
    _set_utilities_for_zone_and_subzones(
        case._require_prepared_root_zone(),
        deepcopy(site.hot_utilities),
        deepcopy(site.cold_utilities),
    )
    case._require_prepared_root_zone().utility_inputs = site.utility_inputs
    case._invalidate_analysis()
    return case


def _align_period_values(value, donor_ids, receiver_ids):
    if isinstance(value, list):
        return [_align_period_values(item, donor_ids, receiver_ids) for item in value]
    if not isinstance(value, dict):
        return value
    result = {
        key: _align_period_values(item, donor_ids, receiver_ids)
        for key, item in value.items()
    }
    if "values" in value and "period_ids" not in value:
        values = value["values"]
        if len(values) == len(donor_ids):
            order = [donor_ids.index(sid) for sid in receiver_ids]
            result["values"] = [values[i] for i in order]
            if value.get("weights") is not None:
                result["weights"] = [value["weights"][i] for i in order]
    return result


def _bind_implicit_units(value, donor_config, receiver_config):
    """Keep unlabelled quantities physical when case unit defaults differ."""

    if isinstance(value, list):
        return [
            _bind_implicit_units(item, donor_config, receiver_config) for item in value
        ]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        field = {"temperature": "t_supply", "cumulative_heat": "heat_flow"}.get(
            key, key
        )
        if (
            field in INPUT_UNIT_RULES
            and item is not None
            and not (isinstance(item, dict) and item.get("unit"))
        ):
            # The ids are carried over below; only magnitudes are converted.
            magnitudes = without_period_ids(item)
            source = standardise_input_value(
                magnitudes, field_name=field, config=donor_config
            )
            local = standardise_input_value(
                magnitudes, field_name=field, config=receiver_config
            )
            if source.to_dict() != local.to_dict():
                converted = source.to_dict()
                if isinstance(item, dict):
                    if "values" in item:
                        # Even a singleton vector must retain its array shape
                        # when it carries period identities or weights.
                        converted.pop("value", None)
                        converted["values"] = source.period_values.tolist()
                    for attribute in ("weights", "period_ids"):
                        if attribute in item:
                            converted[attribute] = item[attribute]
                result[key] = converted
                continue
        result[key] = _bind_implicit_units(item, donor_config, receiver_config)
    return result


def with_utilities_from(receiver, donor, *, project_name=None):
    # The receiver's own type, so this module need not import PinchProblem.
    if not isinstance(donor, type(receiver)):
        raise TypeError("other_problem must be a prepared PinchProblem.")
    receiver_ids, donor_ids = list(receiver.period_ids), list(donor.period_ids)
    if set(receiver_ids) != set(donor_ids):
        raise ValueError("Utility transfer requires matching period sets.")
    source = receiver.to_problem_json()
    source["utilities"] = _align_period_values(
        _bind_implicit_units(
            donor.to_problem_json()["utilities"],
            donor._require_prepared_root_zone().config,
            receiver._require_prepared_root_zone().config,
        ),
        donor_ids,
        receiver_ids,
    )
    prepared = type(receiver)(
        source,
        project_name=receiver.project_name if project_name is None else project_name,
    )
    if not receiver._process_components:
        return prepared
    # The connected graph preserves component stream memberships and redirects
    # component.problem in one deepcopy. Canonical preparation validates utilities.
    derived = snapshot_problem(receiver)
    derived._problem_data = deepcopy(prepared._problem_data)
    derived._validated_data = deepcopy(prepared._validated_data)
    derived._problem_filepath = None
    derived._input_source_kind = prepared._input_source_kind
    derived._validation_context = deepcopy(prepared._validation_context)
    derived._analysis_owner_id = prepared._analysis_owner_id
    derived.project_name = prepared.project_name
    _set_utilities_for_zone_and_subzones(
        derived._master_zone,
        prepared._master_zone.hot_utilities,
        prepared._master_zone.cold_utilities,
    )
    derived._master_zone.utility_inputs = prepared._master_zone.utility_inputs
    derived._invalidate_analysis()
    return derived


def _value_record(value) -> dict:
    """A value as an input record: one number, or one per period."""
    record = value.to_dict()
    if "values" in record:
        return {"values": [float(v) for v in record["values"]], "unit": record["unit"]}
    return {"value": float(record["value"]), "unit": record["unit"]}


def _air_contribution(stream, dt_env_cont: float | None, scale: float) -> dict:
    """The contribution record of an air ``stream``: ``dt_env_cont`` (K)
    times ``scale``, or without it the stream's own."""
    if dt_env_cont is None:
        return _value_record(stream.delta_t_contribution)
    return {"value": float(dt_env_cont) * scale, "unit": "delta_degC"}


def _heat_pump_stream_record(stream, *, zone: str, dt_cont: dict, mark: dict) -> dict:
    """One heat pump stream of a target as a process stream input record.

    A segmented stream (a vapour compression condenser: desuperheating,
    condensing, subcooling) keeps its segments, each with its own film
    coefficient; every segment takes the stream's contribution.
    """
    record = {"zone": zone, "name": stream.name, "dt_cont": dt_cont, "heat_pump": mark}
    if not stream.has_segments:
        return record | _thermal_record(stream)
    return record | {
        "segments": [
            {"name": segment.name} | _thermal_record(segment)
            for segment in stream.segments
        ]
    }


def _thermal_record(part) -> dict:
    """The temperatures, duty and film coefficient of a stream or segment."""
    return {
        "t_supply": _value_record(part.supply_temperature),
        "t_target": _value_record(part.target_temperature),
        "heat_flow": _value_record(part.heat_flow),
        "htc": _value_record(part.heat_transfer_coefficient),
    }


def _heat_pump_zone_address(problem, target, zone) -> str:
    """The process zone a heat pump target's streams are added to: the
    target's own zone, or the process zone under it that ``zone`` names
    (by name or address), or the only one."""
    root = problem._require_prepared_root_zone()
    zones = {z.address: z for z in problem._walk_zone_tree(root)}
    scope = target.provenance.zone_address
    if zones[scope].type == ZoneType.P.value:
        return scope
    below = [
        address
        for address, z in zones.items()
        if _within(address, scope) and z.type == ZoneType.P.value
    ]
    if zone is not None:
        found = find_zones([zones[address] for address in below], zone)
        named = [each.address for each in found]
        if not named:
            raise ValueError(
                f"The heat pump target of {scope!r} covers no process zone "
                f"{zone!r}. It covers: "
                + ", ".join(repr(address) for address in below)
                + "."
            )
        below = named
    # The case's one process takes them beside one made for a lower zone's streams.
    own = [address for address in below if not is_made_below_the_top(zones[address])]
    if len(own) == 1:
        return own[0]
    if len(below) != 1:
        raise ValueError(
            f"The heat pump target of {scope!r} covers {len(below)} process "
            "zones; say which takes its streams with zone=. They are: "
            + ", ".join(repr(address) for address in below)
            + "."
        )
    return below[0]


def with_heat_pump_streams(
    problem, target, *, zone=None, machine="HP", project_name=None
):
    """A new problem holding ``problem``'s streams and a heat pump target's.

    Each condenser stream of ``target`` is added as a hot stream and each
    evaporator stream as a cold stream, marked with ``machine`` and its
    role. They carry ``HPR_DT_CONT``, the approach the target assumed
    between the heat pump and the process, so the new case's direct
    integration targets are the heat pump target's utilities.
    """
    from .hpr_selection import validate_hpr_target

    _require_heat_pump_stream_support(problem)
    validate_hpr_target(problem, target)
    if target.no_machine_reason:
        raise ValueError(
            "The heat pump target has no machine, so no streams to add: "
            f"{target.no_machine_reason}"
        )
    if isinstance(target, IndirectHeatPumpTarget):
        if zone is not None:
            raise ValueError(
                "zone= names the process zone that takes the streams of a "
                "heat pump on the process. A heat pump on the utility system "
                "gets zones of its own under the zone it was targeted on; "
                "drop zone=."
            )
        # Several periods take a shared design, its streams in each period.
        _require_heat_pump_stream_support(problem, target)
        case = _case_with_utility_heat_pump_zones(
            problem,
            target,
            dt_cont=float(target.provenance.effective_settings["HPR_DT_CONT"]),
            machine=machine,
            project_name=project_name,
            point=_design_points(target),
        )
        _require_heat_pump_site_target(case, target)
        return case
    if not isinstance(target, (DirectHeatPumpTarget, DirectRefrigerationTarget)):
        raise ValueError(
            "with_heat_pump_streams takes a heat pump target, placed on the "
            "process or on the utility system, or a refrigeration target "
            f"placed on the process; this is a {target.type} target."
        )
    # The values the target was solved with: a per-call
    # ``minimum_approach_temperature`` or a zone's own setting can differ
    # from the problem's. They are written as given, and the zone the streams
    # join scales them as the target did.
    settings = target.provenance.effective_settings
    return _case_with_heat_pump_streams(
        problem,
        target,
        dt_cont=float(settings["HPR_DT_CONT"]),
        dt_env_cont=float(settings["HPR_DT_ENV_CONT"]),
        zone=zone,
        machine=machine,
        project_name=project_name,
        point=_design_points(target),
    )


def _zone_multiplier(problem, address: str) -> float:
    """The dt_cont multiplier of the zone at ``address``, which scales
    every stream written into it, for a heat pump whose target stood off
    at another. At a multiplier of 0 no contribution is kept, so a zone
    without a positive one raises ``ValueError``."""
    root = problem._require_prepared_root_zone()
    multiplier = float(
        next(
            zone.dt_cont_multiplier
            for zone in problem._walk_zone_tree(root)
            if zone.address == address
        )
    )
    if not multiplier > 0.0:
        raise ValueError(
            f"Zone {address!r} has a dt_cont multiplier of {multiplier:g}, so "
            "a heat pump stream written there cannot keep the approach its "
            "target stood it off by; give the zone a positive multiplier."
        )
    return multiplier


def _approach_scale(problem, target, address: str) -> float:
    """What the contributions of ``target``'s machine are written times into
    the process zone at ``address``: 1 where that zone's dt_cont multiplier
    is the one the target stood the machine off by, as it is unless the
    process zones below the target differ (``machine_multiplier``)."""
    root = problem._require_prepared_root_zone()
    zones = {zone.address: zone for zone in problem._walk_zone_tree(root)}
    wanted = machine_multiplier(zones[target.provenance.zone_address])
    if float(zones[address].dt_cont_multiplier) == wanted:
        return 1.0
    return wanted / _zone_multiplier(problem, address)


def _tree_node(tree: dict, path: list[str]) -> dict:
    """The node of the zone tree at ``path``, zone names from the root down."""
    node = tree
    for name in path[1:]:
        node = next(child for child in node["children"] if child["name"] == name)
    return node


def _require_heat_pump_site_target(case, target, options=None) -> None:
    """Raise unless ``case`` targets as the utility heat pump ``target`` did.

    The case holds the heat pump as streams that the site's utility levels
    serve. Its hot and cold utility have to be what the target left; the
    target's cold utility holds the heat it rejects to ambient air, which
    the case does not hold either. They differ when a level cannot
    exchange with the heat pump as the target assumed; the case would then
    look complete and target wrongly. The check runs on a copy, so the
    case stays unsolved.
    """
    copy = type(case)(case.to_problem_json(), project_name=case.project_name)
    site = copy.target.indirect_heat_integration(
        zone=target.provenance.zone_address,
        period_id=target.period_id,
        options=options,
    )
    wanted = (
        float(target.hot_utility_target),
        float(target.cold_utility_target),
    )
    found = (float(site.hot_utility_target), float(site.cold_utility_target))
    tolerance = 1e-6 * max(1.0, *wanted)
    if all(abs(have - want) <= tolerance for have, want in zip(found, wanted)):
        return
    raise ValueError(
        "The site's utility levels cannot exchange with the heat pump as its "
        f"target assumed: with the heat pump's zones the site needs "
        f"{found[0]:.6g} kW of hot utility and {found[1]:.6g} kW of cold, "
        f"where the target leaves {wanted[0]:.6g} and {wanted[1]:.6g} kW. A "
        "level the heat pump delivers into must take heat as well as give "
        "it, and one it draws on must give heat as well as take it (type "
        "Both); a stream part way through a wide level's temperatures, and "
        "ambient air the evaporator draws on, are not built."
    )


def _at_period(value, period: int | None) -> float:
    """``value``'s magnitude in ``period`` (its only one when it has one)."""

    return float(np.asarray(value[period].value, dtype=float).reshape(-1)[0])


def _band_move(
    stream,
    role: str,
    approach: float,
    levels,
    multiplier: float = 1.0,
    period: int | None = None,
) -> float:
    """The kelvin to move a utility heat pump stream by so that the
    utility level whose band it lies in serves all of it. ``approach`` is
    the heat pump's own contribution as the target used it; each level's
    contribution counts ``multiplier`` times, the zone's dt_cont multiplier.
    A level's temperatures and contribution are read in ``period``.

    A utility level is written as a narrow band of temperature (a steam
    main as 0.1 K), and a heat pump target places its streams against the
    heat in the band, so a stream can end inside it. A level serves a
    stream whole or not at all, and in the plant it is at one temperature.
    A condenser whose hot end, less the approaches, lies inside the band
    of a level that takes heat is moved up to the band's top; an
    evaporator whose cold end, plus the approaches, lies inside the band
    of a level that gives heat is moved down to its bottom. A segmented
    stream moves by the most any of its segments needs.
    """
    moves = [0.0]
    for level in levels:
        ends = sorted(
            _at_period(end, period)
            for end in (level.supply_temperature, level.target_temperature)
        )
        if not 0.0 < ends[1] - ends[0] <= UTILITY_BAND_MAX_SPAN_K:
            continue
        gap = approach + multiplier * _at_period(level.delta_t_contribution, period)
        for part in stream.segments or (stream,):
            end = float(part.supply_temperature.value)
            if role == "condenser" and ends[0] + gap <= end < ends[1] + gap:
                moves.append(ends[1] + gap - end)
            if role == "evaporator" and ends[0] - gap < end <= ends[1] - gap:
                moves.append(ends[0] - gap - end)
    return max(moves, key=abs)


def _moved_record(record: dict, moves: list[float]) -> dict:
    """A stream record with its temperatures, and its segments', moved by
    ``moves`` K, one per period of a record with a value per period (one
    for a record with a single value)."""

    def shifted(value: dict) -> dict:
        if "values" in value:
            return value | {"values": [v + m for v, m in zip(value["values"], moves)]}
        return value | {"value": value["value"] + moves[0]}

    def moved(part: dict) -> dict:
        return part | {key: shifted(part[key]) for key in ("t_supply", "t_target")}

    if "segments" in record:
        return record | {"segments": [moved(part) for part in record["segments"]]}
    return moved(record)


def _case_with_utility_heat_pump_zones(
    problem, target, *, dt_cont: float, machine="HP", project_name=None, point=None
):
    """``problem`` with a utility heat pump ``target``'s streams, each side
    in a process zone of its own under the zone the target was solved on.

    The condensers are the hot streams of ``"<machine> condenser"`` and
    the evaporators the cold streams of ``"<machine> evaporator"``. In one
    zone the two would recover heat from each other. With ``point``, the
    target's design point, each stream's mark names its level there
    (``_stream_level``, W12 row 12.1).
    """
    root = problem._require_prepared_root_zone()
    scope = next(
        zone
        for zone in problem._walk_zone_tree(root)
        if zone.address == target.provenance.zone_address
    )
    if scope.type == ZoneType.P.value:
        raise ValueError(
            f"The heat pump was targeted on the process zone {scope.address!r}. "
            "A heat pump on the utility system is added as process zones of "
            "a site; target it on the site that holds the process."
        )
    source = problem.to_problem_json()
    node = _tree_node(source["zone_tree"], _ancestry(scope))
    # The target stands its streams off a level by ``dt_cont`` and the
    # level's contribution, each times the zone's multiplier. The new zones
    # inherit that multiplier, which scales every stream in them.
    multiplier = float(scope.dt_cont_multiplier)
    approach = float(dt_cont) * multiplier
    dt_cont = {"value": float(dt_cont), "unit": "delta_degC"}
    periods = list(problem.period_ids)
    # A shared design over several periods: each stream in every period.
    by_period = _period_heat_pump_streams(target, periods) if len(periods) > 1 else {}
    for role, streams, levels in (
        ("condenser", target.hpr_hot_streams, scope.cold_utilities),
        ("evaporator", target.hpr_cold_streams, scope.hot_utilities),
    ):
        name = f"{machine} {role}"
        if any(child["name"] == name for child in node["children"] or ()):
            raise ValueError(
                f"Zone {scope.address!r} already has a zone named {name!r}, "
                "the name of a heat pump zone; give the heat pump another "
                "name with machine=."
            )
        node["children"] = [
            *(node["children"] or ()),
            {"name": name, "type": ZoneType.P.value, "children": None},
        ]
        named = by_period.get(role) or {
            stream.name: [stream] for _key, stream in streams.items()
        }
        for each in named.values():
            running = next(stream for stream in each if stream is not None)
            mark = {"machine": machine, "role": role, "placement": "utility"}
            if point is not None:
                at = point
                if by_period:
                    at = _first_running_point(target, point, periods, each)
                side = at.condensers if role == "condenser" else at.evaporators
                level = _stream_level(running, side)
                mark |= {} if level is None else {"level": level}
            record = _heat_pump_stream_record(
                running,
                zone=f"{scope.address}/{name}",
                dt_cont=dt_cont,
                mark=mark,
            )
            if by_period:
                record |= _period_thermal_record(each)
            # Each period's stream to the end of the band it lies in.
            # One period's stream against that period's levels; a single
            # period reads each level as it is.
            moves = [
                _band_move(
                    running if s is None else s,
                    role,
                    approach,
                    levels,
                    multiplier,
                    period=n if by_period else None,
                )
                for n, s in enumerate(each)
            ]
            source["streams"].append(_moved_record(record, moves))
    return type(problem)(
        source,
        project_name=problem.project_name if project_name is None else project_name,
    )


def _period_heat_pump_streams(target, periods) -> dict[str, dict[str, list]]:
    """A shared-design target's streams in each of ``periods``, by role and
    stream name.

    The target's own stream collections hold one period; its period
    outputs hold every period's. The air the evaporators draw on is role
    ``"ambient_source"``: the period outputs hold its duty alone
    (``Q_amb_hot``), and the air is the same stream in every period (the
    ambient temperature is one setting), so each period's is the target's
    own air stream at that period's duty.
    """
    outputs = target.hpr_details.period_outputs
    # A period the machine is off in (an off season, a load too small to
    # run for) is left out of the outputs, or is there without streams.
    each_output = [outputs.get(period) or {} for period in periods]
    drawn = [float(output.get("Q_amb_hot") or 0.0) for output in each_output]
    found = {}
    if any(q > tol for q in drawn):
        air = _air_stream(target)
        found["ambient_source"] = {
            air.name: [_at_duty(air, q) if q > tol else None for q in drawn]
        }
    # The air the condensers reject to, apart from process heat cooled to
    # air beside the machine, which the case's cold utility takes.
    rejected = [
        float(output.get("Q_amb_cold_condenser") or 0.0) for output in each_output
    ]
    if any(q > tol for q in rejected):
        air = _air_stream(target, hot=False)
        found["ambient_sink"] = {
            air.name: [_at_duty(air, q) if q > tol else None for q in rejected]
        }
    for role, group in (
        ("condenser", "hpr_hot_streams"),
        ("evaporator", "hpr_cold_streams"),
    ):
        each = [dict((output.get(group) or {}).items()) for output in each_output]
        names = list(dict.fromkeys(name for streams in each for name in streams))
        # ``None`` where the stream is off in a period.
        found[role] = {name: [streams.get(name) for streams in each] for name in names}
    return found


def _air_stream(target, *, hot: bool = True):
    """The hot air stream a heat pump target's evaporators draw on, or
    (``hot=False``) the cold air stream its condensers reject to.

    A shared design's own air stream is its selected period's, which may
    have none; the air is then built as the heat pump service builds it,
    from the target's configuration (the ambient temperature, the phase
    change span and ``HPR_DT_ENV_CONT``).
    """
    kind = StreamType.Hot.value if hot else StreamType.Cold.value
    own = next(
        (
            stream
            for _key, stream in target.hpr_details.amb_streams.items()
            if stream.stream_type == kind
        ),
        None,
    )
    if own is not None:
        return own
    config = target.config
    built = get_ambient_air_stream(
        1.0 if hot else 0.0,
        0.0 if hot else 1.0,
        SimpleNamespace(
            T_env=float(config.environment.temperature),
            dt_phase_change=float(config.thermal.dt_phase_change),
            dt_env_cont=float(config.hpr.dt_env_cont),
        ),
    )
    return next(stream for _key, stream in built.items())


def _at_duty(stream, duty: float):
    """``stream`` (one period's) at ``duty`` kW, its temperatures, film
    coefficient and contribution kept."""
    return Stream(
        name=stream.name,
        supply_temperature=float(stream.supply_temperature.value),
        target_temperature=float(stream.target_temperature.value),
        heat_flow=float(duty),
        heat_transfer_coefficient=float(stream.heat_transfer_coefficient.value),
        delta_t_contribution=float(stream.delta_t_contribution.value),
    )


def _aligned_segments(streams) -> list[dict]:
    """A segmented stream's segments in every period, cut alike.

    Segment names are positional, and periods can break a profile at
    different duties (a condenser with no subcooling in one period), so
    segments are not paired by name. Each running period's segments, in
    order, are one temperature-heat profile; the profiles are cut at the
    union of their cumulative duty fractions
    (``align_temperature_heat_profiles``), so every period has the same
    number of segments and each period's chain end to end. A period the
    stream is off in (``None``, or no duty) has no heat there, at the
    temperatures of the first period it runs in. A segment's film coefficient
    is that of the first running period's segment it lies in.
    """

    def carrying(stream) -> list:
        if stream is None:
            return []
        return [p for p in stream.segments if float(p.heat_flow.value) > 0.0]

    parts = [carrying(stream) for stream in streams]
    running = [n for n, each in enumerate(parts) if each]
    profiles = [
        np.column_stack(
            (
                np.concatenate(
                    ([0.0], np.cumsum([float(p.heat_flow.value) for p in parts[n]]))
                ),
                [float(parts[n][0].supply_temperature.value)]
                + [float(p.target_temperature.value) for p in parts[n]],
            )
        )
        for n in running
    ]
    aligned = dict(zip(running, align_temperature_heat_profiles(profiles)))
    first = parts[running[0]]
    # The first running period's segment boundaries as duty fractions.
    bounds = np.cumsum([float(p.heat_flow.value) for p in first])
    bounds = bounds / bounds[-1]
    reference = aligned[running[0]]
    fractions = reference[:, 0] / reference[-1, 0]
    name = next(stream for stream in streams if stream is not None).name
    t_unit = _value_record(first[0].supply_temperature)["unit"]
    q_unit = _value_record(first[0].heat_flow)["unit"]
    segments = []
    for k in range(1, len(fractions)):
        middle = 0.5 * (fractions[k - 1] + fractions[k])
        within = first[min(int(np.searchsorted(bounds, middle)), len(first) - 1)]

        def per_period(column: int, step: int) -> list[float]:
            return [
                float(aligned[n][k - step, column])
                if n in aligned
                else float(reference[k - step, column])
                for n in range(len(streams))
            ]

        segments.append(
            {
                "name": f"{name}.S{k}",
                "t_supply": {"values": per_period(1, 1), "unit": t_unit},
                "t_target": {"values": per_period(1, 0), "unit": t_unit},
                "heat_flow": {
                    "values": [
                        float(aligned[n][k, 0] - aligned[n][k - 1, 0])
                        if n in aligned
                        else 0.0
                        for n in range(len(streams))
                    ],
                    "unit": q_unit,
                },
                "htc": _value_record(within.heat_transfer_coefficient),
            }
        )
    return segments


def _period_thermal_record(streams) -> dict:
    """The temperatures and duty of one stream in each period, in order.

    Where the stream is off in a period (``None``) it has no duty there,
    at the temperatures of the first period it runs in: a stream needs a
    value in every period, and one with no heat flow takes no part.
    """
    running = next(stream for stream in streams if stream is not None)
    if running.has_segments:
        return {"segments": _aligned_segments(streams)}

    def values(attribute: str, off=None) -> dict:
        per_period = [
            _value_record(getattr(running if s is None else s, attribute))
            for s in streams
        ]
        return {
            "values": [
                record["value"] if s is not None or off is None else off
                for s, record in zip(streams, per_period)
            ],
            "unit": per_period[0]["unit"],
        }

    return {
        "t_supply": values("supply_temperature"),
        "t_target": values("target_temperature"),
        "heat_flow": values("heat_flow", off=0.0),
    }


def _require_heat_pump_stream_support(problem, target=None) -> None:
    """Raise for a problem, or a problem and target, heat pump streams
    cannot be built for.

    A problem with several periods needs a target solved as a shared
    design (``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``), which holds the
    heat pump's streams in every period; any other target holds one
    period's. Without ``target`` only the problem is checked.
    """
    if problem._process_components:
        raise ValueError(
            "heat pump streams cannot be added to a problem with process "
            "components: the new case is built from the input records, which "
            "do not hold them."
        )
    if (
        target is not None
        and len(problem.period_ids) > 1
        and not getattr(target, "hpr_shared_design", False)
    ):
        raise ValueError(
            f"The problem has {len(problem.period_ids)} periods and the heat "
            "pump target holds one period's streams. Solve it as a shared "
            "design, with the option HPR_MULTIPERIOD_OPTIMIZATION_ENABLED, or "
            "derive a single-period case and target the heat pump on it."
        )


def process_addresses(problem) -> dict[str, str]:
    """The address of each zone of ``problem``, and for a unit operation that of
    the zone it is in: a stream written on a process that has zones of its own
    is read into a unit operation of its own there."""
    root = problem._require_prepared_root_zone()
    return {
        zone.address: (
            zone.parent_zone if zone.type == ZoneType.UO.value else zone
        ).address
        for zone in problem._walk_zone_tree(root)
    }


def heat_pump_stream_records(case, machine: str) -> tuple[dict, ...]:
    """The stream input records of ``case`` marked as ``machine``'s: the
    streams a heat pump case added to its problem, each on the process it was
    added to."""
    marked = [
        record
        for record in case.to_problem_json()["streams"]
        if (record.get("heat_pump") or {}).get("machine") == machine
    ]
    processes = process_addresses(case) if marked else {}
    return tuple(record | {"zone": processes[record["zone"]]} for record in marked)


def _case_with_heat_pump_streams(
    problem,
    target,
    *,
    dt_cont: float,
    zone=None,
    machine="HP",
    project_name=None,
    dt_env_cont: float | None = None,
    point=None,
):
    """``problem`` with the streams of ``target`` at ``dt_cont`` (K), with no
    check that the target is this problem's own. The air is written at
    ``dt_env_cont`` (K), or without it at its own contribution. With
    ``point``, the target's design point, each condenser and evaporator's
    mark names its level there (``_stream_level``, W12 row 12.1); a
    retrofit's as-piped target has none."""
    _require_heat_pump_stream_support(problem, target)
    address = _heat_pump_zone_address(problem, target, zone)
    scale = _approach_scale(problem, target, address)
    dt_cont = {"value": float(dt_cont) * scale, "unit": "delta_degC"}
    source = problem.to_problem_json()
    processes = process_addresses(problem)
    taken = {
        record["name"]
        for record in source["streams"]
        if record["zone"] == address
        or (record.get("heat_pump") and processes[record["zone"]] == address)
    }
    # The air an evaporator draws on, and a refrigerator's condensers
    # reject to, at the air's own contribution (HPR_DT_ENV_CONT). The
    # target's cold air also takes process heat cooled to air beside the
    # machine, which the case's own cold utility takes; the sink is the
    # condensers' part alone (rows 10.7 and 10.9). A heat pump's condenser
    # air is left out, its heat taken by the case's cold utility (review
    # finding 40): a sink that runs part of the year is left out of the
    # median design basis, and no heater or cooler can fit it.
    refrigeration = _is_refrigeration(target)
    air = [
        stream
        for _key, stream in target.hpr_details.amb_streams.items()
        if stream.stream_type == StreamType.Hot.value
    ]
    rejected = float(getattr(target.hpr_details, "Q_amb_cold_condenser", 0.0) or 0.0)
    sink = [
        _at_duty(stream, rejected)
        for _key, stream in target.hpr_details.amb_streams.items()
        if stream.stream_type == StreamType.Cold.value
        and rejected > tol
        and refrigeration
    ]
    duty = "refrigeration" if refrigeration else "heat_pump"
    periods = list(problem.period_ids)
    by_period = _period_heat_pump_streams(target, periods) if len(periods) > 1 else {}
    if not refrigeration:
        by_period.pop("ambient_sink", None)
    groups = {
        "condenser": [s for _key, s in target.hpr_hot_streams.items()],
        "evaporator": [s for _key, s in target.hpr_cold_streams.items()],
        "ambient_source": air,
        "ambient_sink": sink,
    }
    if by_period:
        # A shared design: the target's own collections hold one period,
        # which may be one the machine is off in. Each stream is taken
        # from the first period it runs in. Air over several periods is
        # refused where the period outputs are read.
        groups = {
            role: [next(s for s in each if s is not None) for each in named.values()]
            for role, named in by_period.items()
        }
    for role, streams in groups.items():
        for index, stream in enumerate(streams):
            level = None
            if point is not None and role in ("condenser", "evaporator"):
                at = point
                if by_period:
                    each = list(by_period[role].values())[index]
                    at = _first_running_point(target, point, periods, each)
                side = at.condensers if role == "condenser" else at.evaporators
                level = _stream_level(stream, side)
            if stream.name in taken:
                raise ValueError(
                    f"Zone {address!r} already has a stream named "
                    f"{stream.name!r}, the name of a heat pump stream; rename "
                    "the process stream."
                )
            record = _heat_pump_stream_record(
                stream,
                zone=address,
                dt_cont=(
                    _air_contribution(stream, dt_env_cont, scale)
                    if role in ("ambient_source", "ambient_sink")
                    else dt_cont
                ),
                mark={"machine": machine, "role": role, "duty": duty}
                | ({} if level is None else {"level": level}),
            )
            if by_period:
                # A shared design: the stream's value in every period.
                record |= _period_thermal_record(by_period[role][stream.name])
            source["streams"].append(record)
    return type(problem)(
        source,
        project_name=problem.project_name if project_name is None else project_name,
    )


def _design_points(target):
    """The design point a target's stream levels are read from: its own, or
    over several periods (a shared design) one per period."""
    return period_points(target) if target.hpr_shared_design else design_point(target)


def _first_running_point(target, point, periods, each):
    """The design point of the period a stream is taken from: the first of
    ``periods`` that ``each``, the stream in every period, has it in. ``point``
    holds one per period with a load, so it is found by the period's name."""
    first = next(p for p, s in zip(periods, each) if s is not None)
    return dict(zip(target.hpr_details.period_outputs, point))[first]


def _stream_level(stream, levels) -> int | None:
    """The index in ``levels`` (one side's levels of a design point, in
    degC) of the level with duty whose temperature ``stream`` spans, the
    nearest when none lies within; ``None`` when no level has duty. Levels
    a target merged into one stream are its first (W12 row 12.1)."""
    return level_spanning(
        float(stream.supply_temperature.to("degC").value),
        float(stream.target_temperature.to("degC").value),
        levels,
    )


def level_spanning(supply: float, target: float, levels) -> int | None:
    """The index in ``levels`` (one side's levels of a design point, in
    degC) of the level with duty whose temperature a stream from
    ``supply`` to ``target`` degC spans, the nearest when none lies
    within; ``None`` when no level has duty."""
    low, high = min(supply, target), max(supply, target)
    running = [index for index, level in enumerate(levels) if level.duty > tol]
    if not running:
        return None

    def gap(index: int) -> float:
        temperature = levels[index].temperature
        return max(low - temperature, temperature - high, 0.0)

    return min(running, key=lambda index: (gap(index), index))


def _is_refrigeration(target) -> bool:
    """Whether ``target`` is a refrigerator's: its streams are marked with
    duty ``"refrigeration"``, so a condenser may reject to cold utility."""
    return isinstance(target, (DirectRefrigerationTarget, IndirectRefrigerationTarget))


def with_periods(problem, scales, *, weights=None, project_name=None):
    """A new problem of the periods ``scales`` names, in its order: each
    process stream's heat flow is its own times the period's scale, and the
    periods are weighted by ``weights`` (by period id; each 1.0 without)."""
    if len(problem.period_ids) > 1:
        raise ValueError(
            "the problem already has periods "
            + ", ".join(repr(period_id) for period_id in problem.period_ids)
            + "; with_periods starts from a problem of one period."
        )
    if problem._process_components:
        raise ValueError(
            "a problem with process components cannot be made into periods."
        )
    for period_id, scale in scales.items():
        if not (math.isfinite(float(scale)) and float(scale) > 0.0):
            raise ValueError(
                f"period {period_id!r} has scale {scale!r}; a period's scale "
                "must be finite and positive."
            )
    source = problem.to_problem_json()
    for stream in source["streams"]:
        if stream.get("segments") or stream.get("profile"):
            raise ValueError(
                f"stream {stream['name']!r} is given by segments or a profile, "
                "whose heat flows with_periods does not scale."
            )
    period_ids = [str(period_id) for period_id in scales]
    source["options"] = source.get("options") or {}
    source["options"]["PROBLEM_PERIOD_IDS"] = period_ids
    source["options"]["PROBLEM_PERIOD_WEIGHTS"] = [
        1.0 if weights is None else float(weights[period_id])
        for period_id in period_ids
    ]
    for stream in source["streams"]:
        # Scale the heat flow, or the heat capacity flowrate given alone.
        key = (
            "heat_flow" if stream["heat_flow"] is not None else "heat_capacity_flowrate"
        )
        quantity = stream[key]
        if not isinstance(quantity, dict):
            quantity = {"value": quantity, "unit": None}
        # A one-period problem may give the quantity as its one period's value.
        value = quantity["value"] if "value" in quantity else quantity["values"][0]
        stream["heat_flow"] = stream["heat_capacity_flowrate"] = None
        stream[key] = {
            "values": [float(scale) * value for scale in scales.values()],
            "unit": quantity.get("unit"),
        }
    return type(problem)(
        source,
        project_name=problem.project_name if project_name is None else project_name,
    )


def single_period_case(problem, period_id, *, project_name=None):
    """A new single-period problem holding ``period_id``'s data alone.

    Every per-period quantity takes that period's value; the period keeps its
    id and a weight of one. Synthesis and targeting run on it unchanged.
    """
    period_ids = list(problem.period_ids)
    period_id = str(period_id)
    if period_id not in period_ids:
        raise ValueError(
            f"unknown period {period_id!r}; the problem has periods "
            + ", ".join(repr(item) for item in period_ids)
            + "."
        )
    if problem._process_components:
        raise ValueError(
            "a single-period case cannot be derived from a problem with "
            "process components."
        )
    from ...analysis.heat_exchanger_networks.basis.synthetic_case import (
        period_source,
        without_segments_at_rest,
    )

    source = period_source(
        problem.to_problem_json(), period_ids.index(period_id), period_id
    )
    source["streams"] = [
        without_segments_at_rest(record) for record in source["streams"]
    ]
    source["options"] |= {
        "PROBLEM_PERIOD_IDS": [period_id],
        "PROBLEM_PERIOD_WEIGHTS": [1.0],
    }
    return type(problem)(
        source,
        project_name=problem.project_name if project_name is None else project_name,
    )
