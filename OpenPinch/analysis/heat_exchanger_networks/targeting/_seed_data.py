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

from ....domain.enums import HeatExchangerKind, HeatExchangerNetworkDesignMethod
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ...targeting.utilities import is_default_utility
from ..reporting.verification import (
    _check_area_consistency,
    _check_exchanger_duty_balances,
    _check_stream_continuity,
    _close,
    _duty_tolerance,
    _period_stream_value_map,
)
from ..site.levels import COLD_PREFIX, HOT_PREFIX
from ..solver.utility_slices import slice_label, slice_labels, with_named_slices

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
# These designs record the temperatures between stages, not each match's
# outlet, so their matches are not checked one by one.
_STAGED_METHODS = {
    HeatExchangerNetworkDesignMethod.PinchDesign.value: "PDM",
    HeatExchangerNetworkDesignMethod.ThermalDerivative.value: "TDM",
}


def other_stream_data(network: HeatExchangerNetwork, arrays, zone) -> str | None:
    """The first of ``network``'s stream data that is not the case's, in
    words; ``None`` when they agree.

    ``network`` has the case's periods, streams and duties. Compared are the
    temperatures its exchangers take the streams and utilities at, except a
    default utility's of ``zone``: these move with the dt_cont multiplier a
    network is designed at, and the film coefficients it records. The
    exchangers are then checked on the case's stream data, as a design's are
    on its own. That finds what a network read from JSON does not record,
    but for higher film coefficients (its areas are then ample) and, on a
    MILP design (``_STAGED_METHODS``), any film coefficient.
    """
    return next(_differences(network, arrays, zone), None)


def _differences(network: HeatExchangerNetwork, arrays, zone) -> Iterator[str]:
    moving = _default_utilities(zone)
    yield from _temperature_differences(network, arrays, moving)
    yield from _segment_differences(network, arrays, moving)
    yield from _coefficient_differences(network, arrays)
    yield from _failures_on_the_case(network, arrays)


def _coefficient_differences(network, arrays) -> Iterator[str]:
    """The film coefficients ``network`` records that are not the case's; a
    network read from JSON records none."""
    for side, letter, *_ in _SIDES:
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
                    if index is not None:
                        yield from _unlike_coefficient(stream, own, row[index])


def _segment_differences(network, arrays, moving) -> Iterator[str]:
    """The slices of segmented streams that do not lie on the case's
    segments, have other film coefficients, or carry other heat than the
    case's stream gives over their temperatures."""
    data = arrays.arrays
    for exchanger in network.exchangers:
        for side, _letter, end, _supply_end in _SIDES:
            if getattr(exchanger, f"{end}_stream") in moving:
                continue
            on_utility = exchanger.kind is HeatExchangerKind[f"{side.upper()}_UTILITY"]
            prefix = f"{side}_utility_segment" if on_utility else f"{side}_segment"
            for piece in exchanger.segment_area_contributions:
                identity = getattr(piece, f"{side}_segment_identity")
                found = np.argwhere(data[f"{prefix}_identities"] == identity)
                if not len(found):
                    continue
                at = (arrays.axis_maps["periods"][piece.period], *found[0])
                own = getattr(piece, f"{side}_htc")
                yield from _unlike_coefficient(
                    identity, own, data[f"{prefix}_htc_period"][at]
                )
                ends = [data[f"{prefix}_t_{way}_period"][at] for way in ("in", "out")]
                for name in ("inlet", "outlet"):
                    own = getattr(piece, f"{side}_{name}_temperature")
                    nearest = min(max(own, min(ends)), max(ends))
                    yield from _unlike("temperature", identity, own, nearest)
                if on_utility:
                    continue
                share = getattr(exchanger.state(piece.period), f"{end}_split_fraction")
                heat = data[f"{prefix}_cp_period"][at] * abs(
                    getattr(piece, f"{side}_inlet_temperature")
                    - getattr(piece, f"{side}_outlet_temperature")
                )
                heat *= 1.0 if share is None else share
                load = data[f"{prefix}_duty_period"][at[:2]].sum()
                own = piece.duty
                if not _close(heat, own, abs_tol=_duty_tolerance(load)):
                    yield f"its heat on {identity} is {own:.6g}, not {heat:.6g} kW"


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
    # A heater or cooler may lie on a slice of its utility.
    sliced = with_named_slices(arrays, slice_labels(network.exchangers))
    data, axes = sliced.arrays, sliced.axis_maps
    for side, letter, end, supply_end in _SIDES:
        utility_kind = HeatExchangerKind[f"{side.upper()}_UTILITY"]
        supplies: dict[tuple[str, int], float] = {}
        for exchanger in network.exchangers:
            stream = getattr(exchanger, f"{end}_stream")
            if stream in moving:
                continue
            for state in exchanger.period_states:
                inlet = getattr(state, f"{end}_inlet_temperature")
                outlet = getattr(state, f"{end}_outlet_temperature")
                if not state.active or inlet is None or outlet is None:
                    continue
                n = axes["periods"][state.period_id]
                if exchanger.kind is not utility_kind:
                    known = supplies.get((stream, n), inlet)
                    supplies[stream, n] = supply_end(inlet, known)
                    continue
                axis = axes[f"{side}_utilities"]
                label = slice_label(exchanger)
                index = axis.get(label if label in axis else stream)
                if index is None:
                    yield f"{stream!r} is not a {side} utility of this problem"
                    continue
                for what, own, name in (
                    ("supply temperature", inlet, "in"),
                    ("target temperature", outlet, "out"),
                ):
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
    framework = _STAGED_METHODS.get(network.method or "")
    # A rating's areas may fall this much short of exact sizing.
    allowance = network.summary_metrics.get("rating_area_allowance") or 1.0
    on_the_case = network.model_copy(
        update={
            "source_metadata": {
                **records,
                "solver_framework": framework,
                "solver_non_isothermal_model": framework is None,
                "rating_area_allowances": {
                    exchanger.exchanger_id: allowance
                    for exchanger in network.exchangers
                },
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
