"""Whether a seed's stream data are the case's.

A sweep over a supply temperature, a film coefficient or a steam level keeps
every stream's duty, so a design of one of its cases brings the streams of
the next to their duties, but at temperatures or with areas that are not
that case's. Its duties do not tell it apart; its stream data do.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from ....domain.enums import HeatExchangerKind
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ...targeting.utilities import is_default_utility
from ..reporting.verification import (
    _check_area_consistency,
    _check_exchanger_duty_balances,
    _check_stream_continuity,
    _close,
    _duty_tolerance,
    _period_stream_value_map,
    _terminal_approaches,
    _terminal_lmtd,
)
from ..site.levels import COLD_PREFIX, HOT_PREFIX
from ..solver.utility_slices import (
    slice_label,
    slice_labels,
    slice_parent,
    with_named_slices,
)

_TEMPERATURE_K = 0.01
# Each side's letter in the solver arrays, its end of an exchanger, and which
# of the inlets on a stream is the supply's.
_SIDES = (("hot", "h", "source", max), ("cold", "c", "sink", min))
# What a design records of its streams, with its solver array.
_RECORDS = {
    "stream_supply_temperatures": "T_{}_in_period",
    "stream_target_temperatures": "T_{}_out_period",
    "stream_heat_capacity_flowrates": "f_{}_period",
    "stream_heat_transfer_coefficients": "htc_{}_period",
    "utility_heat_transfer_coefficients": "htc_{}u_period",
}


def other_stream_data(network: HeatExchangerNetwork, arrays, zone) -> str | None:
    """The first of ``network``'s stream data that is not the case's, in
    words; ``None`` when they agree.

    ``network`` has the case's periods, streams and duties. Compared are the
    temperatures its exchangers take the streams and utilities at, and the
    film coefficients it records of those it uses. The exchangers are then
    checked on the case's stream data, as a design's are on its own; match by
    match for a pinch design or thermal derivative too, whose matches mix
    isothermally: each leaves at its stage's temperature. That finds what a
    network read from JSON does not record.

    Not found are the temperatures of a default utility of ``zone``, which
    move with the dt_cont multiplier a network is designed at; those of an
    exchanger written by hand without any; and, for a network read from JSON,
    film coefficients of streams without segments at which its areas are
    ample: higher ones, or a little lower where a unit has area to spare.
    """
    return next(_differences(network, arrays, zone), None)


def _differences(network: HeatExchangerNetwork, arrays, zone) -> Iterator[str]:
    moving = _default_utilities(zone)
    yield from _temperature_differences(network, arrays, moving)
    yield from _segment_differences(network, arrays, moving)
    yield from _coefficient_differences(network, arrays)
    yield from _failures_on_the_case(network, arrays)


def _coefficient_differences(network, arrays) -> Iterator[str]:
    """The film coefficients ``network`` records of the streams and
    utilities it uses that are not the case's; a network read from JSON
    records none. What it records of a utility with segments is the mean
    over all of them, also those it does not reach."""
    used = {
        (stream, state.period_id)
        for exchanger in network.exchangers
        for state in exchanger.period_states
        if state.active
        for stream in (exchanger.source_stream, exchanger.sink_stream)
    }
    for side, letter, *_ in _SIDES:
        segmented = arrays.arrays[f"{side}_utility_parent_segmented"]
        for axis, item, name in (
            (f"{side}_process_streams", "stream", f"htc_{letter}_period"),
            (f"{side}_utilities", "utility", f"htc_{letter}u_period"),
        ):
            for period_id in network.period_ids:
                recorded = _period_stream_value_map(
                    network,
                    axis,
                    metadata=network.source_metadata,
                    period_id=period_id,
                    scalar_key="",
                    period_key=f"{side}_{item}_heat_transfer_coefficients_by_period",
                )
                row = arrays.arrays[name][arrays.axis_maps["periods"][period_id]]
                for stream, own in recorded.items():
                    index = arrays.axis_maps[axis].get(stream)
                    if item == "utility" and index is not None and segmented[index]:
                        continue  # Compared slice by slice.
                    if index is not None and (stream, period_id) in used:
                        yield from _unlike_coefficient(stream, own, row[index])


def _segment_differences(network, arrays, moving) -> Iterator[str]:
    """The slices of segmented streams that do not lie on the case's
    segments, have other film coefficients, or carry other heat than the
    case's stream gives over their temperatures."""
    data = arrays.arrays
    for exchanger in network.exchangers:
        for side, _letter, end, _supply_end in _SIDES:
            on_utility = exchanger.kind is HeatExchangerKind[f"{side.upper()}_UTILITY"]
            prefix = f"{side}_utility_segment" if on_utility else f"{side}_segment"
            drawn: dict[str, float] = {}
            for piece in exchanger.segment_area_contributions:
                identity = getattr(piece, f"{side}_segment_identity")
                found = np.argwhere(data[f"{prefix}_identities"] == identity)
                if not len(found):
                    # Not a segment's name, but that of a utility without
                    # segments, or of a slice of it, or of the stream itself.
                    kind = "utilities" if on_utility else "process_streams"
                    names = arrays.axis_maps[f"{side}_{kind}"]
                    parent = getattr(exchanger, f"{end}_stream")
                    if on_utility:
                        parent = slice_parent(identity, names)
                    if parent not in names:
                        yield f"{identity} is not a segment of this problem"
                        continue
                    row = (arrays.axis_maps["periods"][piece.period], names[parent])
                    lies_on = _segment_at(piece, side, data, prefix, row)
                    found = [(names[parent], lies_on)]
                at = (arrays.axis_maps["periods"][piece.period], *found[0])
                own = getattr(piece, f"{side}_htc")
                yield from _unlike_coefficient(
                    identity, own, data[f"{prefix}_htc_period"][at]
                )
                if getattr(exchanger, f"{end}_stream") in moving:
                    continue
                ends = [data[f"{prefix}_t_{way}_period"][at] for way in ("in", "out")]
                for name in ("inlet", "outlet"):
                    own = getattr(piece, f"{side}_{name}_temperature")
                    nearest = min(max(own, min(ends)), max(ends))
                    yield from _unlike("temperature", identity, own, nearest)
                share = getattr(exchanger.state(piece.period), f"{end}_split_fraction")
                heat = data[f"{prefix}_cp_period"][at] * abs(
                    getattr(piece, f"{side}_inlet_temperature")
                    - getattr(piece, f"{side}_outlet_temperature")
                )
                own = piece.duty
                if on_utility:
                    if not heat:  # not a segmented utility
                        continue
                    # Drawn at one share of its flow, on every segment.
                    share = drawn.setdefault(piece.period, own / heat)
                heat *= 1.0 if share is None else share
                load = data[f"{prefix}_duty_period"][at[:2]].sum()
                if not _close(heat, own, abs_tol=_duty_tolerance(load)):
                    yield f"its heat on {identity} is {own:.6g}, not {heat:.6g} kW"


def _segment_at(piece, side: str, data, prefix: str, row: tuple[int, int]) -> int:
    """Which segment of the stream at ``row`` (period, stream) the middle of
    a slice lies on, or is nearest to."""
    ends = [data[f"{prefix}_t_{way}_period"][row] for way in ("in", "out")]
    low, high = np.sort(ends, axis=0)
    middle = 0.5 * (
        getattr(piece, f"{side}_inlet_temperature")
        + getattr(piece, f"{side}_outlet_temperature")
    )
    return int(np.maximum(low - middle, middle - high).argmin())


def _default_utilities(zone) -> set[str]:
    """The identities of the utilities the case did not name."""
    return {
        prefix + utility.name
        for prefix, utilities in (
            (HOT_PREFIX, zone.hot_utilities),
            (COLD_PREFIX, zone.cold_utilities),
        )
        for utility in utilities
        if is_default_utility(utility)
    }


def _temperature_differences(network, arrays, moving) -> Iterator[str]:
    data, axes = arrays.arrays, arrays.axis_maps
    for side, letter, end, supply_end in _SIDES:
        utility_kind = HeatExchangerKind[f"{side.upper()}_UTILITY"]
        supplies: dict[tuple[str, int], float] = {}
        for exchanger in network.exchangers:
            stream = getattr(exchanger, f"{end}_stream")
            if stream in moving:
                continue
            on_utility = exchanger.kind is utility_kind
            if on_utility:
                # It may lie on a slice of its utility. Each is cut for itself: the
                # processes of a joined site network cut one utility differently.
                sliced = with_named_slices(arrays, slice_labels([exchanger]))
                data, axes = sliced.arrays, sliced.axis_maps
            for state in exchanger.period_states:
                inlet = getattr(state, f"{end}_inlet_temperature")
                outlet = getattr(state, f"{end}_outlet_temperature")
                if not state.active or inlet is None or outlet is None:
                    continue
                n = axes["periods"][state.period_id]
                if not on_utility:
                    known = supplies.get((stream, n), inlet)
                    supplies[stream, n] = supply_end(inlet, known)
                    continue
                axis = axes[f"{side}_utilities"]
                label = slice_label(exchanger)
                index = axis.get(label if label in axis else stream)
                if index is None:
                    yield f"{stream!r} is not a {side} utility of this problem"
                    continue
                segmented = data[f"{side}_utility_parent_segmented"][index]
                if segmented and not exchanger.segment_area_contributions:
                    yield f"its {stream} has no segments, and this problem's has"
                for what, own, name in (
                    ("supply temperature", inlet, "in"),
                    ("target temperature", outlet, "out"),
                ):
                    if segmented and name == "out":
                        continue  # It leaves where its duty ends.
                    case = data[f"T_{letter}u_{name}_period"][n][index]
                    yield from _unlike(what, stream, own, case)
        axis = axes[f"{side}_process_streams"]
        for (stream, n), own in supplies.items():
            if stream in axis:
                case = data[f"T_{letter}_in_period"][n][axis[stream]]
                yield from _unlike("supply temperature", stream, own, case)


def _unlike(what: str, stream: str, own: float, case: float) -> Iterator[str]:
    if abs(own - case) > _TEMPERATURE_K:
        own, case = own - 273.15, case - 273.15
        yield f"its {what} of {stream} is {own:.6g}, not {case:.6g} degC"


def _unlike_coefficient(stream: str, own: float, case: float) -> Iterator[str]:
    if not math.isclose(own, case, rel_tol=1e-3):
        yield f"its film coefficient of {stream} is {own:g}, not {case:g} kW/m2/K"


def _failures_on_the_case(network, arrays) -> Iterator[str]:
    """The feasibility checks a design passes on its own stream data, made
    on the case's."""
    rows = [arrays.axis_maps["periods"][period] for period in network.period_ids]
    records = {
        f"{side}_{record}_by_period": [
            list(arrays.arrays[name.format(letter)][n]) for n in rows
        ]
        for side, letter, *_ in _SIDES
        for record, name in _RECORDS.items()
    }
    on_the_case = network.model_copy(
        update={
            "source_metadata": {
                **records,
                "rating_area_allowances": _area_allowances(network),
            },
            "solver_axis_metadata": {"axis_maps": arrays.axis_maps},
        }
    )
    for period_id in network.period_ids:
        for check in (
            _check_stream_continuity,
            _check_exchanger_duty_balances,
            _check_area_consistency,
        ):
            for failure in check(on_the_case, period_id):
                yield f"with this problem's stream data, {failure}"


def _area_allowances(network) -> dict[str | None, float]:
    """How far short of exact sizing each exchanger's area may fall, as a
    factor on it.

    A network keeps its largest allowance only. With inserts in a unit that
    holds their factor, so each unit is then allowed no more than its rating
    can have given it: its own factor, the area tolerance, and Underwood's
    cube-root mean, which a rating's cap uses, over the exact one.
    """
    metrics = network.summary_metrics
    largest = metrics.get("rating_area_allowance") or 1.0
    enhanced = any(e.enhancement_factor != 1.0 for e in network.exchangers)
    allowances = {}
    for exchanger in network.exchangers:
        own = largest
        if enhanced:
            means = [1.0]
            for state in exchanger.period_states:
                exact = _terminal_lmtd(state) if state.active else None
                if exact:
                    roots = [end ** (1 / 3) for end in _terminal_approaches(state)]
                    means.append((sum(roots) / 2) ** 3 / exact)
            tolerance = 1.0 + (metrics.get("area_tolerance") or 0.0)
            own = exchanger.enhancement_factor * tolerance * max(means)
        allowances[exchanger.exchanger_id] = min(largest, own)
    return allowances
