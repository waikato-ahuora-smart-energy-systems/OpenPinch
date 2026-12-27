"""Validation shell for accepted heat exchanger network synthesis design data."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable

from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
from ....domain.enums import HeatExchangerKind
from ....domain.heat_exchanger import HeatExchanger
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ...heat_transfer import log_mean_temperature_difference
from ...numerics import is_finite_number, optional_float
from ..indexing import ordered_mapping_keys
from ..models.thermal_profiles import SMOOTHING_K

_DUTY_ABS_TOL = 1.0
_DUTY_REL_TOL = 1e-4
_COST_ABS_TOL = 1.0
_COST_REL_TOL = 1e-4
_TEMPERATURE_ABS_TOL = 1e-3
_AREA_ABS_TOL = 1e-3
_AREA_REL_TOL = 1e-4
# A duty check on a stream allows this share of the stream's own load, at
# least _DUTY_ABS_FLOOR (kW) and at most _DUTY_ABS_TOL, so a stream of a few
# kW is checked as closely as a large one (review finding 44).
_DUTY_STREAM_SHARE = 1e-3
_DUTY_ABS_FLOOR = 1e-3


def _duty_tolerance(load: float | None) -> float:
    """The absolute duty tolerance (kW) on a stream of ``load`` kW."""
    if load is None or not is_finite_number(load):
        return _DUTY_ABS_TOL
    return min(_DUTY_ABS_TOL, max(_DUTY_ABS_FLOOR, _DUTY_STREAM_SHARE * abs(load)))


def verify_synthesis_result(
    result: HeatExchangerNetworkSynthesisResult,
) -> tuple[str, ...]:
    """Return contract failures for an accepted design result."""
    failures: list[str] = []
    if not result.network.exchangers:
        failures.append(
            "accepted heat exchanger network design must contain at least one exchanger"
        )
    if result.network.run_id != result.run_id:
        failures.append("network run_id must match the enclosing design result")
    if result.task_id is not None and result.network.task_id != result.task_id:
        failures.append("network task_id must match the accepted task id")
    if (
        result.network.total_annual_cost is None
        and "total_annual_cost" not in result.objective_values
    ):
        failures.append(
            "accepted heat exchanger network design must include total annual "
            "cost metadata"
        )
    failures.extend(
        f"accepted network infeasible: {reason}"
        for reason in verify_network_feasibility(
            result.network, warn_without_stream_data=False
        )
    )
    for outcome in result.ranked_networks:
        if outcome.status == "success" and outcome.network is None:
            failures.append(
                f"successful task {outcome.task.task_id} is missing network output"
            )
        if outcome.status == "success" and outcome.network is not None:
            failures.extend(
                f"successful task {outcome.task.task_id} infeasible: {reason}"
                for reason in verify_network_feasibility(
                    outcome.network, warn_without_stream_data=False
                )
            )
    return tuple(failures)


def verify_network_feasibility(
    network: HeatExchangerNetwork | None,
    *,
    warn_without_stream_data: bool = True,
) -> tuple[str, ...]:
    """Return feasibility failures for one extracted HEN candidate.

    The checks intentionally operate on the service-boundary network data,
    not the private solver model. They catch heat-balance, temperature,
    approach and area inconsistencies after solution extraction and before
    ranking/selection. Costs are checked for consistency only: the total
    annual cost must equal utility plus capital, and, when every exchanger
    records its own capital cost, the network's capital must be their sum.
    The cost law and the utility prices are not on the network (and differ
    between the process, site, retrofit and multiperiod cost models), so
    capital is not recomputed from the areas nor utility cost from the duties.
    """

    if network is None:
        return ("network output is missing",)
    if warn_without_stream_data:
        _warn_without_stream_data(network)

    failures: list[str] = []
    period_ids = network.period_ids
    if len(period_ids) <= 1:
        failures.extend(_check_summary_totals(network))
    failures.extend(_check_cost_consistency(network))
    failures.extend(_check_exchanger_capital(network))
    for period_id in period_ids:
        failures.extend(_check_temperature_order(network, period_id))
        failures.extend(_check_minimum_approach(network, period_id))
        failures.extend(_check_exchanger_duty_balances(network, period_id))
        failures.extend(_check_area_presence(network, period_id))
        failures.extend(_check_area_consistency(network, period_id))
        failures.extend(_check_stream_continuity(network, period_id))
    if len(period_ids) <= 1:
        failures.extend(_check_stream_heat_balances(network))
    else:
        for period_id in period_ids:
            failures.extend(_check_stream_heat_balances(network, period_id))
    return tuple(failures)


_STREAM_DATA_KEYS = (
    "hot_stream_total_duties",
    "cold_stream_total_duties",
    "hot_stream_total_duties_by_period",
    "cold_stream_total_duties_by_period",
    # The older form the checks also read: heat capacity flowrates with
    # supply and target temperatures.
    "hot_stream_heat_capacity_flowrates",
    "cold_stream_heat_capacity_flowrates",
    "hot_stream_heat_capacity_flowrates_by_period",
    "cold_stream_heat_capacity_flowrates_by_period",
)


def _warn_without_stream_data(network: HeatExchangerNetwork) -> None:
    """Warn when ``network`` carries no stream data for the checks that
    compare against it: a network read from JSON keeps none."""
    metadata = network.source_metadata or {}
    if network.exchangers and not any(metadata.get(k) for k in _STREAM_DATA_KEYS):
        warnings.warn(
            "the network carries no stream data (a network read from JSON "
            "keeps none), so its stream heat balances, approaches and areas "
            "are not checked; rate it on its problem with "
            "design.optimise_duties to check it.",
            UserWarning,
            stacklevel=3,
        )


def is_network_feasible(network: HeatExchangerNetwork | None) -> bool:
    """Return whether one extracted HEN candidate passes feasibility checks."""

    return not verify_network_feasibility(network, warn_without_stream_data=False)


def _check_summary_totals(network: HeatExchangerNetwork) -> list[str]:
    failures: list[str] = []
    metrics = network.summary_metrics
    checks = {
        "hot_utility_load": network.total_duty(kind=HeatExchangerKind.HOT_UTILITY),
        "cold_utility_load": network.total_duty(kind=HeatExchangerKind.COLD_UTILITY),
        "recovery_load": network.total_duty(kind=HeatExchangerKind.RECOVERY),
        "hot_utility_units": _count_active(
            network.exchangers, HeatExchangerKind.HOT_UTILITY
        ),
        "cold_utility_units": _count_active(
            network.exchangers, HeatExchangerKind.COLD_UTILITY
        ),
        "recovery_units": _count_active(network.exchangers, HeatExchangerKind.RECOVERY),
        "total_units": _count_active(network.exchangers, None),
    }
    # The totals are checked on the network's whole process load: the larger
    # of its hot and its cold streams' summed loads, where both are known.
    loads = [
        sum(_stream_loads(network, side, period_id, {}).values())
        for side in ("hot", "cold")
        for period_id in network.period_ids[:1]
    ]
    tolerance = _duty_tolerance(max(loads) if any(loads) else None)
    for metric_name, observed in checks.items():
        expected = metrics.get(metric_name)
        if expected is None:
            continue
        if metric_name.endswith("units"):
            if int(expected) != int(observed):
                failures.append(
                    f"{metric_name} summary {expected} does not match active "
                    f"network count {observed}"
                )
        elif not _close(float(expected), float(observed), abs_tol=tolerance):
            failures.append(
                f"{metric_name} summary {float(expected):.6g} does not match "
                f"exchanger duty total {float(observed):.6g}"
            )
    return failures


def _check_cost_consistency(network: HeatExchangerNetwork) -> list[str]:
    if (
        network.total_annual_cost is None
        or network.utility_cost is None
        or network.capital_cost is None
    ):
        return []
    # A machine's electricity is in the utility cost; its capital is apart.
    heat_pumps = sum(machine.annual_capital_cost for machine in network.heat_pumps)
    component_total = network.utility_cost + network.capital_cost + heat_pumps
    if _close(
        network.total_annual_cost,
        component_total,
        rel_tol=_COST_REL_TOL,
        abs_tol=_COST_ABS_TOL,
    ):
        return []
    parts = "utility + capital" + (" + heat pump" if network.heat_pumps else "")
    return [
        "total annual cost "
        f"{network.total_annual_cost:.6g} does not match {parts} "
        f"{component_total:.6g}"
    ]


def _check_exchanger_capital(network: HeatExchangerNetwork) -> list[str]:
    """The network's capital against its exchangers' own capital costs,
    when every exchanger records one."""
    costs = [exchanger.capital_cost for exchanger in network.exchangers]
    if network.capital_cost is None or not costs or None in costs:
        return []
    exchanger_total = math.fsum(costs)
    if _close(
        network.capital_cost,
        exchanger_total,
        rel_tol=_COST_REL_TOL,
        abs_tol=_COST_ABS_TOL,
    ):
        return []
    return [
        f"capital cost {network.capital_cost:.6g} does not match the "
        f"exchangers' capital costs {exchanger_total:.6g}"
    ]


def _check_temperature_order(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    failures: list[str] = []
    load = _exchanger_loads(network, period_id)
    for exchanger in network.exchangers:
        state = exchanger.state(period_id)
        if not state.active or state.duty <= _duty_tolerance(load(exchanger)):
            continue
        if (
            state.source_inlet_temperature is not None
            and state.source_outlet_temperature is not None
        ):
            if (
                state.source_outlet_temperature
                > state.source_inlet_temperature + _TEMPERATURE_ABS_TOL
            ):
                failures.append(
                    f"{exchanger.exchanger_id or exchanger.kind.value} source "
                    "temperature increases across a heat source"
                )
        if (
            state.sink_inlet_temperature is not None
            and state.sink_outlet_temperature is not None
        ):
            if (
                state.sink_outlet_temperature + _TEMPERATURE_ABS_TOL
                < state.sink_inlet_temperature
            ):
                failures.append(
                    f"{exchanger.exchanger_id or exchanger.kind.value} sink "
                    "temperature decreases across a heat sink"
                )
        if (
            state.source_inlet_temperature is not None
            and state.sink_outlet_temperature is not None
            and state.source_inlet_temperature + _TEMPERATURE_ABS_TOL
            < state.sink_outlet_temperature
        ):
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} hot inlet "
                "is colder than cold outlet"
            )
        if (
            state.source_outlet_temperature is not None
            and state.sink_inlet_temperature is not None
            and state.source_outlet_temperature + _TEMPERATURE_ABS_TOL
            < state.sink_inlet_temperature
        ):
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} hot outlet "
                "is colder than cold inlet"
            )
    return failures


def _check_minimum_approach(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    """Check each match against its own required approach.

    The solver requires each pair (i, j) to keep its own approach dT_r, the
    sum of the two streams' contributions, not one global approach. A network
    with a low-dt_cont stream at its own approach is valid; a pair below its
    own approach is not, even when that is above the others'. Heaters and
    coolers are checked against their utility's approach when the network
    records it. A recovery match without its own falls back to
    ``minimum_recovery_approach`` when the network records one.
    """
    metadata = network.source_metadata
    d_tmin = optional_float(metadata.get("minimum_recovery_approach"))
    required = {
        HeatExchangerKind.RECOVERY: _pair_minimum_approaches(network, period_id),
        HeatExchangerKind.HOT_UTILITY: _pair_minimum_approaches(
            network,
            period_id,
            metadata_key="hot_utility_minimum_approach_by_period",
            hot_axis="hot_utilities",
        ),
        HeatExchangerKind.COLD_UTILITY: _pair_minimum_approaches(
            network,
            period_id,
            metadata_key="cold_utility_minimum_approach_by_period",
            cold_axis="cold_utilities",
        ),
    }
    if d_tmin is None and not any(required.values()):
        return []

    failures: list[str] = []
    for exchanger in network.exchangers:
        state = exchanger.state(period_id)
        if not state.active:
            continue
        default = d_tmin if exchanger.kind is HeatExchangerKind.RECOVERY else None
        limit = required[exchanger.kind].get(
            (exchanger.source_stream, exchanger.sink_stream), default
        )
        if limit is None:
            continue
        # The recorded approaches and those of the recorded temperatures: a
        # record that no longer matches its temperatures does not hide a
        # match below its approach (review finding 76).
        approaches = (
            *(state.approach_temperatures or ()),
            *_terminal_approaches(state),
        )
        # On a segmented stream each slice's ends are the approaches at the
        # segment boundaries inside the exchanger, on the exact profiles. The
        # model holds them on profiles rounded at the boundaries, which
        # displaces up to SMOOTHING_K / 2 of a partner's temperature at an
        # ordinary step, so they are allowed SMOOTHING_K.
        checked = [(value, _TEMPERATURE_ABS_TOL) for value in approaches] + [
            (value, SMOOTHING_K) for value in _slice_approaches(exchanger, period_id)
        ]
        if any(value + allowance < limit for value, allowance in checked):
            lowest = min(value for value, _ in checked)
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} minimum "
                f"approach {lowest:.6g} is below its required "
                f"approach {limit:.6g}"
            )
    return failures


def _pair_minimum_approaches(
    network: HeatExchangerNetwork,
    period_id: str,
    *,
    metadata_key: str = "recovery_minimum_approach_by_period",
    hot_axis: str = "hot_process_streams",
    cold_axis: str = "cold_process_streams",
) -> dict[tuple[str, str], float]:
    """Return each (hot, cold) pair's required approach for one period."""
    by_period = network.source_metadata.get(metadata_key)
    if not isinstance(by_period, list | tuple) or not by_period:
        return {}
    try:
        period_idx = network.period_ids.index(period_id)
    except ValueError:
        period_idx = 0
    matrix = by_period[min(period_idx, len(by_period) - 1)]
    hot_order = _stream_order(network, hot_axis)
    cold_order = _stream_order(network, cold_axis)
    pairs: dict[tuple[str, str], float] = {}
    for i, hot in enumerate(hot_order):
        row = matrix[i] if i < len(matrix) else []
        for j, cold in enumerate(cold_order):
            if j < len(row):
                pairs[(hot, cold)] = float(row[j])
    return pairs


def _check_exchanger_duty_balances(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    metadata = network.source_metadata
    segment_failures = _check_segment_contribution_balances(
        network.exchangers,
        period_id,
    )
    if _uses_isothermal_stage_boundaries(metadata):
        return segment_failures
    hot_cp = _period_stream_value_map(
        network,
        "hot_process_streams",
        metadata=metadata,
        period_id=period_id,
        scalar_key="hot_stream_heat_capacity_flowrates",
        period_key="hot_stream_heat_capacity_flowrates_by_period",
    )
    cold_cp = _period_stream_value_map(
        network,
        "cold_process_streams",
        metadata=metadata,
        period_id=period_id,
        scalar_key="cold_stream_heat_capacity_flowrates",
        period_key="cold_stream_heat_capacity_flowrates_by_period",
    )
    if not hot_cp and not cold_cp:
        return segment_failures
    hot_loads = _stream_loads(network, "hot", period_id, hot_cp)
    cold_loads = _stream_loads(network, "cold", period_id, cold_cp)

    failures: list[str] = list(segment_failures)
    for exchanger in network.exchangers:
        state = exchanger.state(period_id)
        if not state.active:
            continue
        if exchanger.segment_area_contributions:
            continue
        if exchanger.kind in {
            HeatExchangerKind.RECOVERY,
            HeatExchangerKind.COLD_UTILITY,
        }:
            cp = hot_cp.get(exchanger.source_stream)
            if cp is not None:
                expected = _heat_removed(
                    cp
                    * (
                        state.source_split_fraction
                        if state.source_split_fraction is not None
                        else 1.0
                    ),
                    state.source_inlet_temperature,
                    state.source_outlet_temperature,
                )
                failures.extend(
                    _duty_failure(
                        exchanger,
                        state,
                        "source",
                        expected,
                        load=hot_loads.get(exchanger.source_stream),
                    )
                )
        if exchanger.kind in {
            HeatExchangerKind.RECOVERY,
            HeatExchangerKind.HOT_UTILITY,
        }:
            cp = cold_cp.get(exchanger.sink_stream)
            if cp is not None:
                expected = _heat_added(
                    cp
                    * (
                        state.sink_split_fraction
                        if state.sink_split_fraction is not None
                        else 1.0
                    ),
                    state.sink_inlet_temperature,
                    state.sink_outlet_temperature,
                )
                failures.extend(
                    _duty_failure(
                        exchanger,
                        state,
                        "sink",
                        expected,
                        load=cold_loads.get(exchanger.sink_stream),
                    )
                )
    return failures


def _check_stream_heat_balances(
    network: HeatExchangerNetwork,
    period_id: str | None = None,
) -> list[str]:
    """Check each process stream's heat load against its exchanger duties.

    With ``period_id``, the check uses that period's stream data and duties.
    Networks without per-period stream data (saved before it was exported)
    are not checked per period: the single-period values would not match.
    """
    metadata = network.source_metadata
    if period_id is None:
        period_idx = None
    else:
        period_idx = network.period_ids.index(period_id)

    def values(axis_name: str, key: str) -> dict[str, float]:
        if period_idx is None:
            return _stream_value_map(network, axis_name, metadata.get(key))
        by_period = metadata.get(f"{key}_by_period")
        if not isinstance(by_period, list | tuple) or period_idx >= len(by_period):
            return {}
        return _stream_value_map(network, axis_name, by_period[period_idx])

    hot_cp = values("hot_process_streams", "hot_stream_heat_capacity_flowrates")
    cold_cp = values("cold_process_streams", "cold_stream_heat_capacity_flowrates")
    hot_total_duties = values("hot_process_streams", "hot_stream_total_duties")
    cold_total_duties = values("cold_process_streams", "cold_stream_total_duties")
    hot_supply = values("hot_process_streams", "hot_stream_supply_temperatures")
    hot_target = values("hot_process_streams", "hot_stream_target_temperatures")
    cold_supply = values("cold_process_streams", "cold_stream_supply_temperatures")
    cold_target = values("cold_process_streams", "cold_stream_target_temperatures")
    if period_idx is not None and not (
        hot_total_duties or cold_total_duties or hot_supply or cold_supply
    ):
        # No per-period loads or temperatures to check against.
        return []
    if not hot_cp and not cold_cp and not hot_total_duties and not cold_total_duties:
        return []

    suffix = "" if period_id is None else f" in period {period_id!r}"
    failures: list[str] = []
    for stream in hot_cp.keys() | hot_total_duties.keys():
        expected = hot_total_duties.get(stream)
        if expected is None:
            cp = hot_cp.get(stream)
            if cp is None:
                continue
            expected = _heat_removed(cp, hot_supply.get(stream), hot_target.get(stream))
        if expected is None:
            continue
        observed = network.total_duty(
            stream=stream,
            kind=HeatExchangerKind.RECOVERY,
            period_id=period_id,
        ) + network.total_duty(
            stream=stream,
            kind=HeatExchangerKind.COLD_UTILITY,
            period_id=period_id,
        )
        if not _close(expected, observed, abs_tol=_duty_tolerance(expected)):
            failures.append(
                f"hot stream {stream} heat removed {observed:.6g} does not "
                f"match required heat load {expected:.6g}{suffix}"
            )

    for stream in cold_cp.keys() | cold_total_duties.keys():
        expected = cold_total_duties.get(stream)
        if expected is None:
            cp = cold_cp.get(stream)
            if cp is None:
                continue
            expected = _heat_added(cp, cold_supply.get(stream), cold_target.get(stream))
        if expected is None:
            continue
        observed = network.total_duty(
            stream=stream,
            kind=HeatExchangerKind.RECOVERY,
            period_id=period_id,
        ) + network.total_duty(
            stream=stream,
            kind=HeatExchangerKind.HOT_UTILITY,
            period_id=period_id,
        )
        if not _close(expected, observed, abs_tol=_duty_tolerance(expected)):
            failures.append(
                f"cold stream {stream} heat added {observed:.6g} does not "
                f"match required heat load {expected:.6g}{suffix}"
            )
    return failures


def _check_stream_continuity(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    """Walk each process stream of constant heat capacity flowrate from its
    supply temperature through its exchangers (review finding 76).

    Exchangers whose inlets agree are parallel branches; each group's inlet
    must be where the stream is, and the stream then moves on by the
    group's duty over its heat capacity flowrate, whatever the branches'
    outlets (they mix). A stream with segment slices, or without its heat
    capacity flowrate and supply temperature, is not walked.
    """
    metadata = network.source_metadata
    failures: list[str] = []
    for side, kinds, inlet, sign in (
        (
            "hot",
            {HeatExchangerKind.RECOVERY, HeatExchangerKind.COLD_UTILITY},
            "source_inlet_temperature",
            -1.0,
        ),
        (
            "cold",
            {HeatExchangerKind.RECOVERY, HeatExchangerKind.HOT_UTILITY},
            "sink_inlet_temperature",
            1.0,
        ),
    ):
        axis = f"{side}_process_streams"
        cp = _period_stream_value_map(
            network,
            axis,
            metadata=metadata,
            period_id=period_id,
            scalar_key=f"{side}_stream_heat_capacity_flowrates",
            period_key=f"{side}_stream_heat_capacity_flowrates_by_period",
        )
        supply = _period_stream_value_map(
            network,
            axis,
            metadata=metadata,
            period_id=period_id,
            scalar_key=f"{side}_stream_supply_temperatures",
            period_key=f"{side}_stream_supply_temperatures_by_period",
        )
        attribute = "source_stream" if side == "hot" else "sink_stream"
        on_stream: dict[str, list[tuple[float, float]]] = {}
        sliced: set[str] = set()
        for exchanger in network.exchangers:
            if exchanger.kind not in kinds:
                continue
            stream = getattr(exchanger, attribute)
            if exchanger.segment_area_contributions:
                sliced.add(stream)
            state = exchanger.state(period_id)
            temperature = getattr(state, inlet)
            if not state.active or temperature is None or not state.duty > 0.0:
                continue
            on_stream.setdefault(stream, []).append((float(temperature), state.duty))
        for stream, items in on_stream.items():
            heat_capacity = cp.get(stream)
            start = supply.get(stream)
            if stream in sliced or heat_capacity is None or start is None:
                continue
            if not heat_capacity > 0.0:
                continue
            load = sum(duty for _, duty in items)
            tolerance = max(
                10.0 * _TEMPERATURE_ABS_TOL, _duty_tolerance(load) / heat_capacity
            )
            # From the supply end: hottest inlets first on a hot stream.
            items.sort(key=lambda item: sign * item[0])
            position = float(start)
            index = 0
            while index < len(items):
                group_inlet = items[index][0]
                duty = 0.0
                while (
                    index < len(items)
                    and abs(items[index][0] - group_inlet) <= tolerance
                ):
                    duty += items[index][1]
                    index += 1
                if abs(group_inlet - position) > tolerance:
                    failures.append(
                        f"{side} stream {stream} reaches an exchanger at "
                        f"{group_inlet:.6g} where it is at {position:.6g}"
                    )
                    break
                position = group_inlet + sign * duty / heat_capacity
    return failures


def _check_area_presence(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    failures = []
    load = _exchanger_loads(network, period_id)
    for exchanger in network.exchangers:
        state = exchanger.state(period_id)
        if not state.active or state.duty <= _duty_tolerance(load(exchanger)):
            continue
        if exchanger.area is None or exchanger.area <= 0.0:
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} has positive "
                "duty but no positive area"
            )
    return failures


def _check_area_consistency(
    network: HeatExchangerNetwork,
    period_id: str,
) -> list[str]:
    metadata = network.source_metadata
    failures = _check_segment_contribution_areas(
        network.exchangers,
        period_id,
        allowances=metadata.get("rating_area_allowances"),
    )
    if _uses_isothermal_stage_boundaries(metadata):
        return failures
    period_idx = (
        network.period_ids.index(period_id) if period_id in network.period_ids else None
    )

    def htc(axis_name: str, key: str) -> dict[str, float]:
        # Each period's coefficients when recorded, else the scalar ones.
        by_period = metadata.get(f"{key}_by_period")
        if (
            period_idx is not None
            and isinstance(by_period, list | tuple)
            and period_idx < len(by_period)
        ):
            return _stream_value_map(network, axis_name, by_period[period_idx])
        return _stream_value_map(network, axis_name, metadata.get(key))

    # A rated network's installed areas are judged as its rating capped them
    # (``rating_area_allowances``: exact over calibrated Chen sizing).
    allowances = metadata.get("rating_area_allowances") or {}
    hot_htc = htc("hot_process_streams", "hot_stream_heat_transfer_coefficients")
    cold_htc = htc("cold_process_streams", "cold_stream_heat_transfer_coefficients")
    hot_utility_htc = htc("hot_utilities", "hot_utility_heat_transfer_coefficients")
    cold_utility_htc = htc("cold_utilities", "cold_utility_heat_transfer_coefficients")
    if not any((hot_htc, cold_htc, hot_utility_htc, cold_utility_htc)):
        return failures

    load = _exchanger_loads(network, period_id)
    for exchanger in network.exchangers:
        state = exchanger.state(period_id)
        if (
            not state.active
            or state.duty <= _duty_tolerance(load(exchanger))
            or exchanger.area is None
        ):
            continue
        if exchanger.segment_area_contributions:
            continue
        overall_htc = _overall_heat_transfer_coefficient(
            exchanger,
            hot_htc=hot_htc,
            cold_htc=cold_htc,
            hot_utility_htc=hot_utility_htc,
            cold_utility_htc=cold_utility_htc,
        )
        terminal_lmtd = _terminal_lmtd(state)
        if overall_htc is None or terminal_lmtd is None:
            continue
        required_area = state.duty / overall_htc / terminal_lmtd
        area = exchanger.area * float(allowances.get(exchanger.exchanger_id, 1.0))
        if area + _AREA_ABS_TOL < required_area and not _close(
            required_area,
            area,
            rel_tol=_AREA_REL_TOL,
            abs_tol=_AREA_ABS_TOL,
        ):
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} area "
                f"{exchanger.area:.6g} is below required area "
                f"{required_area:.6g}"
            )
    return failures


def _check_segment_contribution_balances(
    exchangers: Iterable[HeatExchanger],
    period_id: str,
) -> list[str]:
    failures = []
    for exchanger in exchangers:
        state = exchanger.state(period_id)
        contributions = exchanger.segment_area_contributions
        if not state.active or not contributions:
            continue
        period_duties = exchanger.segment_duty_by_period
        if period_id in period_duties:
            contribution_duty = period_duties[period_id]
            if not _close(
                contribution_duty,
                state.duty,
                rel_tol=_DUTY_REL_TOL,
                abs_tol=_DUTY_ABS_TOL,
            ):
                failures.append(
                    f"{exchanger.exchanger_id or exchanger.kind.value} segment "
                    f"duty {contribution_duty:.6g} does not match parent duty "
                    f"{state.duty:.6g} in period {period_id!r}"
                )
    return failures


def _check_segment_contribution_areas(
    exchangers: Iterable[HeatExchanger],
    period_id: str,
    allowances=None,
) -> list[str]:
    failures = []
    for exchanger in exchangers:
        state = exchanger.state(period_id)
        contributions = exchanger.segment_area_contributions
        if not state.active or not contributions or exchanger.area is None:
            continue
        for contribution in contributions:
            if contribution.period != period_id:
                continue
            required = contribution.duty / contribution.overall_htc / contribution.lmtd
            if not _close(
                required,
                contribution.area,
                rel_tol=_AREA_REL_TOL,
                abs_tol=_AREA_ABS_TOL,
            ):
                failures.append(
                    f"{exchanger.exchanger_id or exchanger.kind.value} segment "
                    f"area {contribution.area:.6g} does not match local duty/U/LMTD "
                    f"{required:.6g}"
                )
        design_area = exchanger.segment_design_area
        if design_area is None:
            continue
        # As for single-segment exchangers, spare area (an installed unit
        # running below its area) is fine; only too little fails. A rated
        # unit's area is widened by its rating allowance.
        area = exchanger.area * float(
            (allowances or {}).get(exchanger.exchanger_id, 1.0)
        )
        if area + _AREA_ABS_TOL < design_area and not _close(
            design_area,
            area,
            rel_tol=_AREA_REL_TOL,
            abs_tol=_AREA_ABS_TOL,
        ):
            failures.append(
                f"{exchanger.exchanger_id or exchanger.kind.value} area "
                f"{exchanger.area:.6g} is below maximum period-total "
                f"segment area {design_area:.6g}"
            )
    return failures


def _overall_heat_transfer_coefficient(
    exchanger: HeatExchanger,
    *,
    hot_htc: dict[str, float],
    cold_htc: dict[str, float],
    hot_utility_htc: dict[str, float],
    cold_utility_htc: dict[str, float],
) -> float | None:
    if exchanger.kind is HeatExchangerKind.RECOVERY:
        source_htc = hot_htc.get(exchanger.source_stream)
        sink_htc = cold_htc.get(exchanger.sink_stream)
    elif exchanger.kind is HeatExchangerKind.HOT_UTILITY:
        source_htc = hot_utility_htc.get(exchanger.source_stream)
        sink_htc = cold_htc.get(exchanger.sink_stream)
    elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
        source_htc = hot_htc.get(exchanger.source_stream)
        sink_htc = cold_utility_htc.get(exchanger.sink_stream)
    else:
        return None
    if source_htc is None or sink_htc is None or source_htc <= 0.0 or sink_htc <= 0.0:
        return None
    return 1.0 / (1.0 / source_htc + 1.0 / sink_htc)


def _terminal_lmtd(state) -> float | None:
    approaches = _terminal_approaches(state)
    if len(approaches) != 2:
        return None
    delta_1, delta_2 = approaches
    return log_mean_temperature_difference(
        delta_1,
        delta_2,
        crossed=None,
        rel_tol=_DUTY_REL_TOL,
        abs_tol=_TEMPERATURE_ABS_TOL,
    )


def _count_active(
    exchangers: Iterable[HeatExchanger],
    kind: HeatExchangerKind | None,
) -> int:
    return sum(
        1
        for exchanger in exchangers
        if any(state.active for state in exchanger.period_states)
        and (kind is None or exchanger.kind is kind)
    )


def _stream_value_map(
    network: HeatExchangerNetwork,
    axis_name: str,
    values,
) -> dict[str, float]:
    stream_order = _stream_order(network, axis_name)
    if not stream_order or not isinstance(values, list | tuple):
        return {}
    return {
        stream: float(values[index])
        for index, stream in enumerate(stream_order)
        if index < len(values) and is_finite_number(values[index])
    }


def _period_stream_value_map(
    network: HeatExchangerNetwork,
    axis_name: str,
    *,
    metadata: dict,
    period_id: str,
    scalar_key: str,
    period_key: str,
) -> dict[str, float]:
    period_values = metadata.get(period_key)
    if isinstance(period_values, list | tuple):
        period_idx = network.period_ids.index(period_id)
        if period_idx < len(period_values):
            return _stream_value_map(network, axis_name, period_values[period_idx])
    return _stream_value_map(network, axis_name, metadata.get(scalar_key))


def _stream_order(
    network: HeatExchangerNetwork,
    axis_name: str,
) -> tuple[str, ...]:
    axis_map = network.solver_axis_metadata.get("axis_maps", {}).get(axis_name, {})
    if not axis_map:
        return ()
    # A utility slice's exchangers carry its parent's name; slices share
    # their parent's approach and film coefficient.
    parents = network.solver_axis_metadata.get("utility_parents") or {}
    return tuple(parents.get(name, name) for name in ordered_mapping_keys(axis_map))


def _stream_loads(
    network: HeatExchangerNetwork,
    side: str,
    period_id: str,
    heat_capacity_flowrates: dict[str, float],
) -> dict[str, float]:
    """Each ``side`` ("hot" or "cold") process stream's load (kW) in
    ``period_id``: its recorded total duty, else its heat capacity flowrate
    times its supply-to-target span."""

    metadata = network.source_metadata
    axis = f"{side}_process_streams"

    def values(key: str) -> dict[str, float]:
        return _period_stream_value_map(
            network,
            axis,
            metadata=metadata,
            period_id=period_id,
            scalar_key=key,
            period_key=f"{key}_by_period",
        )

    loads = values(f"{side}_stream_total_duties")
    supply = values(f"{side}_stream_supply_temperatures")
    target = values(f"{side}_stream_target_temperatures")
    for stream, cp in heat_capacity_flowrates.items():
        if stream not in loads and stream in supply and stream in target:
            loads[stream] = abs(cp * (supply[stream] - target[stream]))
    return loads


def _exchanger_loads(network: HeatExchangerNetwork, period_id: str):
    """A function giving an exchanger's process stream load in
    ``period_id``: the larger of its streams' loads, ``None`` when neither is
    known."""

    metadata = network.source_metadata

    def heat_capacity_flowrates(side: str) -> dict[str, float]:
        key = f"{side}_stream_heat_capacity_flowrates"
        return _period_stream_value_map(
            network,
            f"{side}_process_streams",
            metadata=metadata,
            period_id=period_id,
            scalar_key=key,
            period_key=f"{key}_by_period",
        )

    hot = _stream_loads(network, "hot", period_id, heat_capacity_flowrates("hot"))
    cold = _stream_loads(network, "cold", period_id, heat_capacity_flowrates("cold"))

    def load(exchanger: HeatExchanger) -> float | None:
        known = [
            value
            for value in (
                hot.get(exchanger.source_stream),
                cold.get(exchanger.sink_stream),
            )
            if value is not None
        ]
        return max(known) if known else None

    return load


def _uses_isothermal_stage_boundaries(metadata: dict) -> bool:
    """Return whether extraction lacks per-match outlet temperatures.

    PDM and TDM use the source OpenHENS isothermal stage-wise seed model. Those
    intermediate networks expose stage-boundary temperatures, not unique outlet
    temperatures for every match inside a mixed stage. Stream-level heat
    balances still apply, while per-exchanger duty and LMTD checks are reserved
    for non-isothermal EVM candidates or hand-built network data.
    """

    if metadata.get("solver_non_isothermal_model", True):
        return False
    return metadata.get("solver_framework") in {"PDM", "TDM"}


def _heat_removed(
    heat_capacity_flowrate: float,
    inlet_temperature: float | None,
    outlet_temperature: float | None,
) -> float | None:
    if inlet_temperature is None or outlet_temperature is None:
        return None
    return heat_capacity_flowrate * (inlet_temperature - outlet_temperature)


def _heat_added(
    heat_capacity_flowrate: float,
    inlet_temperature: float | None,
    outlet_temperature: float | None,
) -> float | None:
    if inlet_temperature is None or outlet_temperature is None:
        return None
    return heat_capacity_flowrate * (outlet_temperature - inlet_temperature)


def _slice_approaches(exchanger, period_id: str) -> tuple[float, ...]:
    """Counter-current approaches at both ends of each of a segmented
    exchanger's slices in one period."""
    values: list[float] = []
    for piece in getattr(exchanger, "segment_area_contributions", None) or ():
        if str(piece.period) != str(period_id):
            continue
        values.append(piece.hot_inlet_temperature - piece.cold_outlet_temperature)
        values.append(piece.hot_outlet_temperature - piece.cold_inlet_temperature)
    return tuple(values)


def _terminal_approaches(state) -> tuple[float, ...]:
    values = (
        _temperature_difference(
            getattr(state, "source_inlet_temperature", None),
            getattr(state, "sink_outlet_temperature", None),
        ),
        _temperature_difference(
            getattr(state, "source_outlet_temperature", None),
            getattr(state, "sink_inlet_temperature", None),
        ),
    )
    return tuple(value for value in values if value is not None)


def _temperature_difference(
    hot_temperature: float | None,
    cold_temperature: float | None,
) -> float | None:
    if hot_temperature is None or cold_temperature is None:
        return None
    return hot_temperature - cold_temperature


def _duty_failure(
    exchanger: HeatExchanger,
    state,
    side: str,
    expected: float | None,
    *,
    load: float | None,
) -> list[str]:
    if expected is None:
        return []
    if _close(expected, state.duty, abs_tol=_duty_tolerance(load)):
        return []
    return [
        f"{exchanger.exchanger_id or exchanger.kind.value} {side} heat balance "
        f"{expected:.6g} does not match duty {state.duty:.6g}"
    ]


def _close(
    expected: float,
    observed: float,
    *,
    rel_tol: float = _DUTY_REL_TOL,
    abs_tol: float,
) -> bool:
    return math.isclose(expected, observed, rel_tol=rel_tol, abs_tol=abs_tol)


__all__ = [
    "is_network_feasible",
    "verify_network_feasibility",
    "verify_synthesis_result",
]
