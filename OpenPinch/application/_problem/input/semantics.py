"""Semantic validation for schema-valid problem input records."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Optional

import numpy as np
from pint.errors import PintError

from ....contracts.input import TargetInput
from ....contracts.units import (
    heat_flow_from_heat_capacity_flowrate,
    standardise_input_value,
    without_period_ids,
)
from ....contracts.workspace import ValidationIssue
from ....domain.configuration import tol
from ....domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    input_unit_options_to_map,
)
from ....domain.enums import StreamType
from ....domain.fluids import validate_coolprop_fluid_name
from ....domain.value import Value

ValidationContext = dict[str, list[dict[str, Any]]]
_TEMPERATURE_EQUAL_TOL = tol
_STREAM_VALUE_FIELDS = (
    "t_supply",
    "t_target",
    "p_supply",
    "p_target",
    "h_supply",
    "h_target",
    "heat_flow",
    "heat_capacity_flowrate",
    "dt_cont",
    "htc",
)
_STREAM_OPTIONAL_VALUE_FIELDS = _STREAM_VALUE_FIELDS
_UTILITY_VALUE_FIELDS = (
    "t_supply",
    "t_target",
    "p_supply",
    "p_target",
    "h_supply",
    "h_target",
    "heat_flow",
    "maximum_heat_flow",
    "dt_cont",
    "htc",
    "price",
)
_UTILITY_OPTIONAL_VALUE_FIELDS = (
    "t_target",
    "p_supply",
    "p_target",
    "h_supply",
    "h_target",
    "heat_flow",
    "maximum_heat_flow",
    "dt_cont",
    "htc",
    "price",
)


# Validated temperatures are in degC.
_ABSOLUTE_ZERO_DEGC = -273.15


def semantic_issues(
    problem_inputs: TargetInput,
    *,
    context: ValidationContext,
    of_a_zone: bool = False,
) -> list[ValidationIssue]:
    """Return semantic validation issues for one validated problem definition.

    The periods of a case derived for one zone, ``of_a_zone``, may be alike: they
    differ elsewhere on the site.
    """
    from .validation import validation_record_label

    issues: list[ValidationIssue] = []
    options = problem_inputs.options if isinstance(problem_inputs.options, dict) else {}
    input_unit_config = input_unit_options_to_map(
        {name: spec.default for name, spec in CONFIG_FIELD_SPECS.items()} | options
    )
    period_ids = _problem_period_ids(options)
    period_weights = options.get("PROBLEM_PERIOD_WEIGHTS") or [1.0]
    if len(period_weights) == 1:
        # One weight, as none, is that of every period.
        period_weights = [1.0] * len(period_ids or ("0",))

    if len(problem_inputs.streams) == 0 and problem_inputs.residual_basis is None:
        issues.append(
            ValidationIssue(
                severity="error",
                path="streams",
                message="At least one stream must be provided.",
            )
        )

    several = len(period_ids or ()) > 1 and not of_a_zone
    if several and not _periods_differ(problem_inputs, options):
        first, second, *_ = period_ids
        issues.append(
            ValidationIssue(
                severity="warning",
                path="options.PROBLEM_PERIOD_IDS",
                message=(
                    f"Names the periods {', '.join(period_ids)}, but no stream, "
                    "utility or load differs between them, so each has the same "
                    "answer. Give a value in each period: as {'values': [1500, 1800], "
                    "'unit': 'kW'}, or in a table as the columns "
                    f"'Duty [{first}]' and 'Duty [{second}]'."
                ),
            )
        )

    # Repeated names are common in published data (one stream given in
    # segments) and are renamed either way, so they are reported only in
    # debug mode.
    report_repeated_names = bool(options.get("REPORTING_DEBUG_ENABLED", False))
    seen_stream_names: set[tuple[str, str]] = set()
    for index, stream in enumerate(problem_inputs.streams):
        label = validation_record_label("streams", index, context)
        stream_key = (str(stream.zone), str(stream.name))
        if report_repeated_names and stream_key in seen_stream_names:
            issues.append(
                _build_issue(
                    severity="warning",
                    section="streams",
                    record_index=index,
                    record_label=label,
                    path_field="name",
                    field="name",
                    message=(
                        f"Stream name {stream.name!r} is used more than once in "
                        f"zone {stream.zone!r}; this stream will be renamed with "
                        "a numeric suffix."
                    ),
                )
            )
        seen_stream_names.add(stream_key)
        stream_values, stream_value_issues = _coerce_validation_values(
            stream,
            section="streams",
            record_index=index,
            record_label=label,
            field_names=_STREAM_VALUE_FIELDS,
            optional_field_names=_STREAM_OPTIONAL_VALUE_FIELDS,
            config=input_unit_config,
        )
        issues.extend(stream_value_issues)
        issues.extend(
            _validate_stream_record_states(
                stream_values,
                section="streams",
                record_index=index,
                record_label=label,
                period_ids=period_ids,
            )
        )
        issues.extend(
            _nested_period_length_issues(
                stream,
                section="streams",
                record_index=index,
                record_label=label,
                period_ids=period_ids,
            )
        )
        issues.extend(
            _value_weight_issues(
                stream,
                section="streams",
                record_index=index,
                record_label=label,
                weights=period_weights,
            )
        )
        issues.extend(
            segmented_record_issues(
                stream,
                section="streams",
                record_index=index,
                record_label=label,
                config=input_unit_config,
            )
        )

    for index, utility in enumerate(problem_inputs.utilities):
        label = validation_record_label("utilities", index, context)
        utility_values, utility_value_issues = _coerce_validation_values(
            utility,
            section="utilities",
            record_index=index,
            record_label=label,
            field_names=_UTILITY_VALUE_FIELDS,
            optional_field_names=_UTILITY_OPTIONAL_VALUE_FIELDS,
            config=input_unit_config,
            period_ids=period_ids,
        )
        issues.extend(utility_value_issues)
        issues.extend(
            _validate_utility_record_states(
                utility_values,
                section="utilities",
                record_index=index,
                record_label=label,
                period_ids=period_ids,
                credit_price=(
                    utility.type in (StreamType.Cold.value, StreamType.Both.value)
                    and utility.segments is None
                    and utility.profile is None
                ),
            )
        )
        issues.extend(
            _nested_period_length_issues(
                utility,
                section="utilities",
                record_index=index,
                record_label=label,
                period_ids=period_ids,
            )
        )
        issues.extend(
            _value_weight_issues(
                utility,
                section="utilities",
                record_index=index,
                record_label=label,
                weights=period_weights,
            )
        )
        heat_flow = utility_values.get("heat_flow")
        if (
            heat_flow is not None
            and utility.segments is None
            and utility.profile is None
            and any(duty > 0.0 for duty in heat_flow.period_values)
        ):
            issues.append(
                _build_issue(
                    severity="warning",
                    section="utilities",
                    record_index=index,
                    record_label=label,
                    path_field="heat_flow",
                    field="heat_flow",
                    message=(
                        "A utility's heat flow is not read: the targets set its "
                        "duty. Give maximum_heat_flow to limit it."
                    ),
                )
            )
        nested_issues = segmented_record_issues(
            utility,
            section="utilities",
            record_index=index,
            record_label=label,
            config=input_unit_config,
        )
        issues.extend(nested_issues)
        if not any(issue.severity == "error" for issue in nested_issues):
            utility_values |= {
                field_name: standardise_input_value(
                    raw_value, field_name=field_name, config=input_unit_config
                )
                for field_name, raw_value in _nested_end_temperatures(utility).items()
            }
        issues.extend(
            _validate_utility_direction(
                utility_values,
                utility_type=utility.type,
                section="utilities",
                record_index=index,
                record_label=label,
                period_ids=period_ids,
            )
        )

    for section in ("streams", "utilities"):
        for index, record in enumerate(getattr(problem_inputs, section)):
            try:
                if record.fluid_name:
                    validate_coolprop_fluid_name(record.fluid_name)
            except ValueError as error:
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=index,
                        record_label=validation_record_label(section, index, context),
                        path_field="fluid_name",
                        field="fluid_name",
                        message=str(error),
                    )
                )

    return issues


def segmented_record_issues(
    record,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    config,
) -> list[ValidationIssue]:
    """Return the shared semantic findings for one nested thermal record."""
    if record.segments is not None:
        issues = _validate_segmented_stream_states(
            record,
            section=section,
            record_index=record_index,
            record_label=record_label,
            config=config,
        )
    elif record.profile is not None:
        issues = _validate_temperature_heat_profile_states(
            record,
            section=section,
            record_index=record_index,
            record_label=record_label,
            config=config,
        )
    else:
        return []
    if not any(issue.severity == "error" for issue in issues):
        issues.extend(
            _validate_supplied_parent_aggregate_states(
                record,
                section=section,
                record_index=record_index,
                record_label=record_label,
                config=config,
            )
        )
    return issues


def _coerce_validation_values(
    record: Any,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    field_names: tuple[str, ...],
    optional_field_names: tuple[str, ...] = (),
    config: dict[str, dict[str, Any]] | None = None,
    period_ids: Sequence[str] | None = None,
) -> tuple[
    dict[str, Value | None],
    dict[str, tuple[list[str] | None, np.ndarray | None]],
    list[ValidationIssue],
]:
    values: dict[str, Value | None] = {}
    issues: list[ValidationIssue] = []

    for field_name in field_names:
        raw_value = getattr(record, field_name, None)
        if raw_value is None:
            values[field_name] = None
            continue
        if field_name in optional_field_names and _raw_value_is_missing(raw_value):
            values[field_name] = None
            continue
        if field_name == "maximum_heat_flow":
            raw_value = _in_every_period(raw_value, period_ids)
        try:
            values[field_name] = standardise_input_value(
                raw_value,
                field_name=field_name,
                config=config,
            )
        except (TypeError, ValueError, PintError) as exc:
            values[field_name] = None
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=field_name,
                    field=field_name,
                    message=str(exc),
                )
            )

    return values, issues


def _in_every_period(limit: Any, period_ids: Sequence[str] | None) -> Any:
    """``limit``, which may name the periods it holds in, with a value in each of
    ``period_ids``: a period that it does not name takes its largest."""
    named = getattr(limit, "period_ids", None)
    if named is None or not period_ids:
        return without_period_ids(limit)
    values = dict(zip(named, limit.values, strict=True))
    largest = max(limit.values)
    return {
        "values": [values.get(period_id, largest) for period_id in period_ids],
        "unit": limit.unit,
    }


def _raw_value_is_missing(raw_value: Any) -> bool:
    if raw_value is None:
        return True
    if hasattr(raw_value, "model_dump"):
        raw_value = raw_value.model_dump(mode="python")
    if not isinstance(raw_value, dict):
        return False
    if "value" in raw_value and "values" not in raw_value:
        return raw_value.get("value") is None
    if "values" in raw_value:
        magnitudes = raw_value.get("values")
        if magnitudes is None:
            return True
        return all(value is None for value in magnitudes)
    return False


# Relative tolerance for heat_flow against CP x abs(T_supply - T_target): wide
# enough for values rounded to four significant figures in a spreadsheet.
_HEAT_CAPACITY_FLOWRATE_RTOL = 1e-4


def _validate_heat_capacity_flowrate_agreement(
    values: dict[str, Value | None],
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
) -> list[ValidationIssue]:
    heat_flow = values.get("heat_flow")
    heat_capacity_flowrate = values.get("heat_capacity_flowrate")
    if heat_flow is None or heat_capacity_flowrate is None:
        return []
    derived = heat_flow_from_heat_capacity_flowrate(
        values["t_supply"], values["t_target"], heat_capacity_flowrate
    )
    given, expected = np.broadcast_arrays(
        heat_flow.period_values, derived.period_values
    )
    if np.allclose(given, expected, rtol=_HEAT_CAPACITY_FLOWRATE_RTOL, atol=0.0):
        return []
    return [
        _build_issue(
            severity="error",
            section=section,
            record_index=record_index,
            record_label=record_label,
            path_field="heat_capacity_flowrate",
            field="heat_capacity_flowrate",
            message=(
                "heat_flow "
                f"{np.round(heat_flow.period_values, 6).tolist()} kW disagrees "
                "with heat_capacity_flowrate x abs(t_supply - t_target) = "
                f"{np.round(derived.period_values, 6).tolist()} kW."
            ),
        )
    ]


def _validate_stream_record_states(
    values: dict[str, Value | None],
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for field_name in _STREAM_VALUE_FIELDS:
        issues.extend(
            _validate_value_finiteness(
                values.get(field_name),
                section=section,
                record_index=record_index,
                record_label=record_label,
                field_name=field_name,
                period_ids=period_ids,
            )
        )
    issues.extend(
        _validate_non_negative_states(
            values.get("heat_flow"),
            section=section,
            record_index=record_index,
            record_label=record_label,
            field_name="heat_flow",
            severity="error",
            message="Value must be non-negative.",
            period_ids=period_ids,
        )
    )
    issues.extend(
        _validate_non_negative_states(
            values.get("heat_capacity_flowrate"),
            section=section,
            record_index=record_index,
            record_label=record_label,
            field_name="heat_capacity_flowrate",
            severity="error",
            message="Value must be non-negative.",
            period_ids=period_ids,
        )
    )
    issues.extend(
        _validate_non_negative_states(
            values.get("dt_cont"),
            section=section,
            record_index=record_index,
            record_label=record_label,
            field_name="dt_cont",
            severity="warning",
            message=_NEGATIVE_DT_CONT_MESSAGE,
            period_ids=period_ids,
        )
    )
    issues.extend(
        _validate_positive_states(
            values.get("htc"),
            section=section,
            record_index=record_index,
            record_label=record_label,
            field_name="htc",
            severity="error",
            message="Value must be positive.",
            period_ids=period_ids,
        )
    )
    issues.extend(
        _validate_above_absolute_zero(
            values,
            section=section,
            record_index=record_index,
            record_label=record_label,
            period_ids=period_ids,
        )
    )

    length_issues = _validate_period_lengths(
        values,
        section=section,
        record_index=record_index,
        record_label=record_label,
        period_ids=period_ids,
    )
    issues.extend(length_issues)

    t_supply = values.get("t_supply")
    t_target = values.get("t_target")
    if t_supply is None or t_target is None or length_issues:
        return issues

    issues.extend(
        _validate_heat_capacity_flowrate_agreement(
            values,
            section=section,
            record_index=record_index,
            record_label=record_label,
        )
    )

    classifications: dict[str, list[str]] = {
        StreamType.Hot.value: [],
        StreamType.Cold.value: [],
        StreamType.Neutral.value: [],
    }

    num_periods = 1
    for value in values.values():
        if isinstance(value, Value):
            num_periods = max(num_periods, len(value))

    for idx in range(num_periods):
        t_supply_value = t_supply[idx]
        t_target_value = t_target[idx]
        if t_supply_value is None or t_target_value is None:
            continue
        if not (math.isfinite(t_supply_value) and math.isfinite(t_target_value)):
            continue

        isothermal = math.isclose(
            t_supply_value,
            t_target_value,
            rel_tol=0.0,
            abs_tol=_TEMPERATURE_EQUAL_TOL,
        )
        enthalpy_direction = _enthalpy_direction(values, idx) if isothermal else 0.0
        if enthalpy_direction < 0.0:
            classifications[StreamType.Hot.value].append(_period_label(idx, period_ids))
        elif enthalpy_direction > 0.0:
            classifications[StreamType.Cold.value].append(
                _period_label(idx, period_ids)
            )
        elif isothermal:
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field="t_supply",
                    field="t_supply/t_target",
                    message=_with_period_suffix(
                        "Supply and target temperatures must differ.",
                        idx,
                        period_ids,
                    )
                    + _ISOTHERMAL_STREAM_HINT,
                )
            )
        elif t_supply_value > t_target_value:
            classifications[StreamType.Hot.value].append(_period_label(idx, period_ids))
        elif t_supply_value < t_target_value:
            classifications[StreamType.Cold.value].append(
                _period_label(idx, period_ids)
            )

    active_classes = {
        stream_type: period_group
        for stream_type, period_group in classifications.items()
        if period_group
    }
    if len(active_classes) > 1:
        issues.append(
            _build_issue(
                severity="error",
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field="t_supply",
                field="t_supply/t_target",
                message=(
                    "Stream states must classify consistently. "
                    f"Hot={classifications[StreamType.Hot.value]}, "
                    f"Cold={classifications[StreamType.Cold.value]}, "
                    f"Neutral={classifications[StreamType.Neutral.value]}."
                ),
            )
        )

    return issues


_ISOTHERMAL_STREAM_HINT = (
    " A stream that changes phase at one temperature is accepted when "
    "h_supply and h_target say which way it runs: falling as it gives heat, "
    "rising as it takes it."
)


def _enthalpy_direction(values: dict[str, Value | None], idx: int) -> float:
    """The sign of ``h_target - h_supply`` in period ``idx``: negative for a
    stream that gives heat, positive for one that takes it, 0 when either is
    missing or they are equal. A stream that changes phase at one
    temperature has no other direction (review finding 12)."""
    h_supply = values.get("h_supply")
    h_target = values.get("h_target")
    if h_supply is None or h_target is None:
        return 0.0
    supply = float(h_supply[idx])
    target = float(h_target[idx])
    if not (math.isfinite(supply) and math.isfinite(target)):
        return 0.0
    return float(np.sign(target - supply))


def _periods_off(heats: Sequence[np.ndarray], num_periods: int) -> np.ndarray:
    """The periods a profile's stream is off in: of several, those in which
    no point adds to its cumulative ``heats``."""
    if num_periods == 1 or any(len(row) not in {1, num_periods} for row in heats):
        return np.zeros(num_periods, dtype=bool)
    rows = np.array([np.broadcast_to(row, num_periods) for row in heats])
    return np.all(np.diff(rows, axis=0) == 0.0, axis=0)


def _validate_segmented_stream_states(
    stream,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    config: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    """Validate ordered child states with precise nested input paths."""
    issues: list[ValidationIssue] = []
    parsed: list[tuple[Value, Value, Value, Value, Value]] = []
    for index, segment in enumerate(stream.segments):
        values = []
        for field_name in (
            "t_supply",
            "t_target",
            "heat_flow",
            "htc",
            "dt_cont",
        ):
            try:
                raw_value = getattr(segment, field_name)
                if field_name == "htc" and raw_value is None:
                    raw_value = stream.htc
                if field_name == "dt_cont" and raw_value is None:
                    raw_value = stream.dt_cont
                # Unset values take defaults when the problem is built; use
                # neutral stand-ins so the segment checks still run.
                if raw_value is None and field_name in {"htc", "dt_cont"}:
                    raw_value = 1.0 if field_name == "htc" else 0.0
                values.append(
                    standardise_input_value(
                        raw_value,
                        field_name=field_name,
                        config=config,
                    )
                )
            except (TypeError, ValueError, PintError) as exc:
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=record_index,
                        record_label=record_label,
                        path_field=f"segments[{index}].{field_name}",
                        field=f"segments[{index}].{field_name}",
                        message=str(exc),
                    )
                )
                values.append(None)
        if all(isinstance(value, Value) for value in values):
            parsed.append(tuple(values))

    if len(parsed) != len(stream.segments):
        return issues
    num_periods = max(value.num_periods for row in parsed for value in row)

    def states(value: Value) -> np.ndarray:
        if value.num_periods == 1:
            return np.full(num_periods, float(value.value), dtype=float)
        if value.num_periods != num_periods:
            raise ValueError("Segment values must use a consistent period count.")
        return value.period_values

    direction = None
    for index, values in enumerate(parsed):
        supply_value, target_value, duty_value, htc_value, dt_cont_value = values
        try:
            supply = states(supply_value)
            target = states(target_value)
            duty = states(duty_value)
            htc = states(htc_value)
            dt_cont = states(dt_cont_value)
        except ValueError as exc:
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}]",
                    field=f"segments[{index}]",
                    message=str(exc),
                )
            )
            continue
        delta = target - supply
        if not np.isfinite(supply).all() or not np.isfinite(target).all():
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].t_supply",
                    field=f"segments[{index}].t_supply/t_target",
                    message="Segment temperatures must be finite.",
                )
            )
        elif np.any(supply < _ABSOLUTE_ZERO_DEGC) or np.any(
            target < _ABSOLUTE_ZERO_DEGC
        ):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].t_supply",
                    field=f"segments[{index}].t_supply/t_target",
                    message="Segment temperature is below absolute zero.",
                )
            )
        # Of several periods, a stream's segment may rest in some. A utility's
        # duties are its shape, which it needs in every period.
        may_rest = section == "streams" and num_periods > 1
        if not np.isfinite(duty).all() or np.any(
            duty < 0.0 if may_rest else duty <= 0.0
        ):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].heat_flow",
                    field=f"segments[{index}].heat_flow",
                    message=(
                        "Segment heat flow must be finite and positive, or zero "
                        "in some of several periods for a stream."
                    ),
                )
            )
        if not np.isfinite(htc).all() or np.any(htc <= 0.0):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].htc",
                    field=f"segments[{index}].htc",
                    message="Segment HTC must be finite and positive.",
                )
            )
        if not np.isfinite(dt_cont).all() or np.any(dt_cont < 0.0):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].dt_cont",
                    field=f"segments[{index}].dt_cont",
                    message="Segment dt_cont must be finite and non-negative.",
                )
            )
        signs = np.sign(delta)
        if np.any(np.abs(delta) <= _TEMPERATURE_EQUAL_TOL) or not np.all(
            signs == signs[0]
        ):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].t_target",
                    field=f"segments[{index}].t_supply/t_target",
                    message="Segment temperatures must have one non-zero direction.",
                )
            )
        elif direction is None:
            direction = signs[0]
        elif signs[0] != direction:
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"segments[{index}].t_target",
                    field=f"segments[{index}].t_target",
                    message="All segments must preserve the parent thermal direction.",
                )
            )
        if index:
            previous_target = states(parsed[index - 1][1])
            if not np.allclose(
                previous_target,
                supply,
                atol=_TEMPERATURE_EQUAL_TOL,
                rtol=0.0,
            ):
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=record_index,
                        record_label=record_label,
                        path_field=f"segments[{index}].t_supply",
                        field=f"segments[{index}].t_supply",
                        message=(
                            "Supply temperature must match the previous segment "
                            "target temperature in every period."
                        ),
                    )
                )
    return issues


def _nested_end_temperatures(record) -> dict[str, Any]:
    """The temperatures a record given in segments or as a profile runs
    between; empty for a plain one."""
    if record.segments is not None:
        return {
            "t_supply": record.segments[0].t_supply,
            "t_target": record.segments[-1].t_target,
        }
    if record.profile is not None:
        return {
            "t_supply": record.profile.points[0].temperature,
            "t_target": record.profile.points[-1].temperature,
        }
    return {}


def _validate_supplied_parent_aggregate_states(
    record,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    config,
) -> list[ValidationIssue]:
    """Compare supplied parent fields with the authoritative nested profile."""
    raw_expected = _nested_end_temperatures(record)
    if record.segments is not None:
        heat_values = [
            standardise_input_value(
                segment.heat_flow,
                field_name="heat_flow",
                config=config,
            )
            for segment in record.segments
        ]
        expected_heat = heat_values[0]
        for heat_value in heat_values[1:]:
            expected_heat = expected_heat + heat_value
    else:
        first_heat = standardise_input_value(
            record.profile.points[0].cumulative_heat,
            field_name="heat_flow",
            config=config,
        )
        last_heat = standardise_input_value(
            record.profile.points[-1].cumulative_heat,
            field_name="heat_flow",
            config=config,
        )
        expected_heat = last_heat - first_heat

    expected = {
        field_name: standardise_input_value(
            raw_value,
            field_name=field_name,
            config=config,
        )
        for field_name, raw_value in raw_expected.items()
    }
    expected["heat_flow"] = expected_heat

    issues: list[ValidationIssue] = []
    for field_name, expected_value in expected.items():
        supplied = getattr(record, field_name)
        if supplied is None:
            continue
        supplied_value = standardise_input_value(
            supplied,
            field_name=field_name,
            config=config,
        ).to(expected_value.unit)
        supplied_states = supplied_value.period_values
        expected_states = expected_value.period_values
        if supplied_states.size == 1 and expected_states.size > 1:
            supplied_states = np.full(expected_states.size, supplied_states[0])
        if expected_states.size == 1 and supplied_states.size > 1:
            expected_states = np.full(supplied_states.size, expected_states[0])
        if supplied_states.size != expected_states.size or not np.allclose(
            supplied_states,
            expected_states,
            atol=tol,
            rtol=0.0,
        ):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=field_name,
                    field=field_name,
                    message=(
                        f"Segmented stream {record.name!r} supplied {field_name} "
                        "does not match the authoritative profile."
                    ),
                )
            )
    return issues


def _validate_temperature_heat_profile_states(
    stream,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    config: dict[str, dict[str, Any]],
) -> list[ValidationIssue]:
    """Validate authoritative cumulative-heat profiles before linearisation."""
    issues: list[ValidationIssue] = []
    parsed: list[tuple[Value, Value]] = []
    for index, point in enumerate(stream.profile.points):
        values = []
        for schema_field, unit_field in (
            ("cumulative_heat", "heat_flow"),
            ("temperature", "t_supply"),
        ):
            try:
                values.append(
                    standardise_input_value(
                        getattr(point, schema_field),
                        field_name=unit_field,
                        config=config,
                    )
                )
            except (TypeError, ValueError, PintError) as exc:
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=record_index,
                        record_label=record_label,
                        path_field=f"profile.points[{index}].{schema_field}",
                        field=f"profile.points[{index}].{schema_field}",
                        message=str(exc),
                    )
                )
                values.append(None)
        if all(isinstance(value, Value) for value in values):
            parsed.append(tuple(values))

    if len(parsed) != len(stream.profile.points):
        return issues
    num_periods = max(value.num_periods for row in parsed for value in row)

    def states(value: Value) -> np.ndarray:
        if value.num_periods == 1:
            return np.full(num_periods, float(value.value), dtype=float)
        if value.num_periods != num_periods:
            raise ValueError("Profile values must use a consistent period count.")
        return value.period_values

    off = _periods_off(
        [heat.period_values for heat, _temperature in parsed], num_periods
    ) & (section == "streams")
    directions = np.zeros(num_periods, dtype=float)
    previous_heat: np.ndarray | None = None
    previous_temperature: np.ndarray | None = None
    for index, (heat_value, temperature_value) in enumerate(parsed):
        try:
            heat = states(heat_value)
            temperature = states(temperature_value)
        except ValueError as exc:
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"profile.points[{index}]",
                    field=f"profile.points[{index}]",
                    message=str(exc),
                )
            )
            continue
        if not np.isfinite(heat).all() or not np.isfinite(temperature).all():
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"profile.points[{index}]",
                    field=f"profile.points[{index}]",
                    message="Profile heat and temperature values must be finite.",
                )
            )
        elif np.any(temperature < _ABSOLUTE_ZERO_DEGC):
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"profile.points[{index}].temperature",
                    field=f"profile.points[{index}].temperature",
                    message="Profile temperature is below absolute zero.",
                )
            )
        if previous_heat is not None and previous_temperature is not None:
            heat_step = heat - previous_heat
            temperature_step = temperature - previous_temperature
            if np.any((heat_step <= tol) & ~off):
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=record_index,
                        record_label=record_label,
                        path_field=f"profile.points[{index}].cumulative_heat",
                        field=f"profile.points[{index}].cumulative_heat",
                        message=(
                            "Profile cumulative heat must increase strictly in "
                            "every period but one the stream is off in, where "
                            "no point adds any."
                        ),
                    )
                )
            nonzero = np.abs(temperature_step) > tol
            signs = np.sign(temperature_step)
            conflicts = nonzero & (directions != 0.0) & (signs != directions)
            if np.any(conflicts):
                issues.append(
                    _build_issue(
                        severity="error",
                        section=section,
                        record_index=record_index,
                        record_label=record_label,
                        path_field=f"profile.points[{index}].temperature",
                        field=f"profile.points[{index}].temperature",
                        message=("Profile temperatures must preserve one direction."),
                    )
                )
            directions[(directions == 0.0) & nonzero] = signs[
                (directions == 0.0) & nonzero
            ]
        previous_heat = heat
        previous_temperature = temperature
    if np.any(directions == 0.0):
        issues.append(
            _build_issue(
                severity="error",
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field="profile.points[-1].temperature",
                field="profile.points[-1].temperature",
                message=(
                    "Profile temperatures must span a non-zero range in every period."
                ),
            )
        )
    elif not np.all(directions == directions[0]):
        issues.append(
            _build_issue(
                severity="error",
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field="profile.points[-1].temperature",
                field="profile.points[-1].temperature",
                message="Profile thermal direction must match across all periods.",
            )
        )
    return issues


def _validate_utility_record_states(
    values: dict[str, Value | None],
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None = None,
    credit_price: bool = False,
) -> list[ValidationIssue]:
    """Issues with a utility's values. ``credit_price`` (a cold utility or a
    main, without segments or a profile, whose piecewise form takes no
    negative price) accepts a negative price: a credit for the heat it takes,
    such as steam raised."""
    issues: list[ValidationIssue] = _validate_period_lengths(
        values,
        section=section,
        record_index=record_index,
        record_label=record_label,
        period_ids=period_ids,
    )
    for field_name in _UTILITY_VALUE_FIELDS:
        issues.extend(
            _validate_value_finiteness(
                values.get(field_name),
                section=section,
                record_index=record_index,
                record_label=record_label,
                field_name=field_name,
                period_ids=period_ids,
            )
        )

    for field_name in ("dt_cont", "price", "heat_flow", "maximum_heat_flow"):
        if credit_price and field_name == "price":
            continue
        issues.extend(
            _validate_non_negative_states(
                values.get(field_name),
                section=section,
                record_index=record_index,
                record_label=record_label,
                field_name=field_name,
                severity="warning",
                message=(
                    _NEGATIVE_DT_CONT_MESSAGE
                    if field_name == "dt_cont"
                    else "Value should be non-negative."
                ),
                period_ids=period_ids,
            )
        )

    issues.extend(
        _validate_positive_states(
            values.get("htc"),
            section=section,
            record_index=record_index,
            record_label=record_label,
            field_name="htc",
            severity="error",
            message="Value must be positive.",
            period_ids=period_ids,
        )
    )
    issues.extend(
        _validate_above_absolute_zero(
            values,
            section=section,
            record_index=record_index,
            record_label=record_label,
            period_ids=period_ids,
        )
    )
    return issues


def _validate_utility_direction(
    values: dict[str, Value | None],
    *,
    utility_type: str,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None,
) -> list[ValidationIssue]:
    """Refuse a Hot utility that warms or a Cold utility that cools.

    Preparation would turn its temperatures round, so it would serve the
    other side of the problem, or nothing. A ``Both`` utility runs either
    way and is not checked.
    """
    t_supply = values.get("t_supply")
    t_target = values.get("t_target")
    if t_supply is None or t_target is None:
        return []
    if utility_type == StreamType.Hot.value:
        sign, runs = 1.0, "cools"
    elif utility_type == StreamType.Cold.value:
        sign, runs = -1.0, "warms"
    else:
        return []
    supply_values = np.atleast_1d(np.asarray(t_supply.period_values, dtype=float))
    target_values = np.atleast_1d(np.asarray(t_target.period_values, dtype=float))
    if 1 not in (supply_values.size, target_values.size) and (
        supply_values.size != target_values.size
    ):
        # Unequal period lengths are their own issue, and cannot be compared.
        return []
    supply_values, target_values = np.broadcast_arrays(supply_values, target_values)
    issues: list[ValidationIssue] = []
    for idx, (supply, target) in enumerate(zip(supply_values, target_values)):
        if not (math.isfinite(supply) and math.isfinite(target)):
            continue
        if sign * (supply - target) >= -_TEMPERATURE_EQUAL_TOL:
            continue
        issues.append(
            _build_issue(
                severity="error",
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field="t_supply",
                field="t_supply/t_target",
                message=_with_period_suffix(
                    f"A {utility_type} utility {runs} from t_supply to "
                    "t_target (swap them, or change its type); this one "
                    f"runs from {supply:g} to {target:g}.",
                    idx,
                    period_ids,
                ),
            )
        )
    return issues


def _validate_above_absolute_zero(
    values: dict[str, Value | None],
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None,
) -> list[ValidationIssue]:
    """Reject temperatures below absolute zero (values are in degC here)."""
    issues: list[ValidationIssue] = []
    for field_name in ("t_supply", "t_target"):
        issues.extend(
            _validate_period_states(
                values.get(field_name),
                section=section,
                record_index=record_index,
                record_label=record_label,
                field_name=field_name,
                severity="error",
                message="Temperature is below absolute zero.",
                reject=lambda magnitude: magnitude < _ABSOLUTE_ZERO_DEGC,
                period_ids=period_ids,
            )
        )
    return issues


def _validate_period_lengths(
    values: dict[str, Value | None],
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None,
) -> list[ValidationIssue]:
    """Require a record's per-period arrays to agree on the number of periods.

    A value is either one number for every period or one per period, and
    ``PROBLEM_PERIOD_IDS`` declares the periods. Per-period values without it
    would silently use only the first period, and any other length would
    change the problem's period model or index out of range.
    """
    lengths = {
        field_name: len(value)
        for field_name, value in values.items()
        if isinstance(value, Value) and len(value) > 1
    }
    issues: list[ValidationIssue] = []
    for field_name, count in lengths.items():
        message = _period_length_message(count, period_ids)
        if message is None:
            continue
        issues.append(
            _build_issue(
                severity="error",
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field=field_name,
                field=field_name,
                message=message,
            )
        )
    return issues


def _period_length_message(count: int, period_ids: Sequence[str] | None) -> str | None:
    """Return why ``count`` period values disagree with the declared periods."""
    if period_ids and count == len(period_ids):
        return None
    if period_ids:
        return (
            f"Has {count} period values, but PROBLEM_PERIOD_IDS declares "
            f"{len(period_ids)} periods."
        )
    return (
        f"Has {count} period values, but PROBLEM_PERIOD_IDS is not set. "
        "Declare one id per period in the options."
    )


def _nested_records(record) -> list[tuple[str, Any]]:
    """A record's segments and profile points, each with its path."""
    nested: list[tuple[str, Any]] = []
    for idx, segment in enumerate(getattr(record, "segments", None) or []):
        nested.append((f"segments[{idx}]", segment))
    profile = getattr(record, "profile", None)
    if profile is not None:
        for idx, point in enumerate(profile.points):
            nested.append((f"profile.points[{idx}]", point))
    return nested


def _nested_period_length_issues(
    record,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    period_ids: Sequence[str] | None,
) -> list[ValidationIssue]:
    """Apply the period-length rule to a record's segment and profile values."""
    issues: list[ValidationIssue] = []
    for prefix, item in _nested_records(record):
        data = item.model_dump(mode="python") if hasattr(item, "model_dump") else item
        for field_name, raw in data.items():
            magnitudes = raw.get("values") if isinstance(raw, dict) else None
            if not isinstance(magnitudes, list) or len(magnitudes) <= 1:
                continue
            message = _period_length_message(len(magnitudes), period_ids)
            if message is None:
                continue
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"{prefix}.{field_name}",
                    field=field_name,
                    message=message,
                )
            )
    return issues


def _value_weight_issues(
    record,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    weights: Sequence[float],
) -> list[ValidationIssue]:
    """Require the weights beside a record's values, its segments' and profile's
    too, to be the ``weights`` of the periods: nothing reads them."""
    total = math.fsum(weights)
    issues: list[ValidationIssue] = []
    for prefix, item in [("", record), *_nested_records(record)]:
        for field_name in type(item).model_fields:
            given = getattr(getattr(item, field_name), "weights", None)
            # Another number of weights is refused where the value is read.
            if given is None or len(given) != len(weights):
                continue
            shares = np.asarray(given) * total
            if np.allclose(shares, np.asarray(weights) * math.fsum(given), rtol=1e-6):
                continue
            issues.append(
                _build_issue(
                    severity="error",
                    section=section,
                    record_index=record_index,
                    record_label=record_label,
                    path_field=f"{prefix}.{field_name}" if prefix else field_name,
                    field=field_name,
                    message=(
                        f"Has the weights {given}, but the periods have "
                        f"{list(weights)}. Every value takes the weights of the "
                        "periods: give them once, as PROBLEM_PERIOD_WEIGHTS."
                    ),
                )
            )
    return issues


def _validate_period_states(
    value: Value | None,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    field_name: str,
    severity: str,
    message: str,
    reject: Callable[[float], bool],
    period_ids: Sequence[str] | None = None,
) -> list[ValidationIssue]:
    """Return one issue per defined period magnitude for which ``reject`` holds."""
    issues: list[ValidationIssue] = []
    if value is None:
        return issues

    for idx in range(len(value.period_values)):
        magnitude = value[idx]
        if magnitude is None or not reject(magnitude):
            continue
        issues.append(
            _build_issue(
                severity=severity,
                section=section,
                record_index=record_index,
                record_label=record_label,
                path_field=field_name,
                field=field_name,
                message=_with_period_suffix(message, idx, period_ids),
            )
        )
    return issues


def _validate_value_finiteness(
    value: Value | None,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    field_name: str,
    period_ids: Sequence[str] | None = None,
) -> list[ValidationIssue]:
    return _validate_period_states(
        value,
        section=section,
        record_index=record_index,
        record_label=record_label,
        field_name=field_name,
        severity="error",
        message="Value must be finite.",
        reject=lambda magnitude: not math.isfinite(magnitude),
        period_ids=period_ids,
    )


# A negative dt_cont stays a warning, but it lets the shifted hot and cold
# curves overlap, so the targets are no longer bounded by thermodynamics.
_NEGATIVE_DT_CONT_MESSAGE = (
    "Value should be non-negative: with a negative dt_cont the reported heat "
    "recovery can exceed the thermodynamic limit."
)


def _validate_non_negative_states(
    value: Value | None,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    field_name: str,
    severity: str,
    message: str,
    period_ids: Sequence[str] | None = None,
) -> list[ValidationIssue]:
    return _validate_period_states(
        value,
        section=section,
        record_index=record_index,
        record_label=record_label,
        field_name=field_name,
        severity=severity,
        message=message,
        reject=lambda magnitude: math.isfinite(magnitude) and magnitude < 0.0,
        period_ids=period_ids,
    )


def _validate_positive_states(
    value: Value | None,
    *,
    section: str,
    record_index: int,
    record_label: Optional[str],
    field_name: str,
    severity: str,
    message: str,
    period_ids: Sequence[str] | None = None,
) -> list[ValidationIssue]:
    return _validate_period_states(
        value,
        section=section,
        record_index=record_index,
        record_label=record_label,
        field_name=field_name,
        severity=severity,
        message=message,
        reject=lambda magnitude: math.isfinite(magnitude) and magnitude <= 0.0,
        period_ids=period_ids,
    )


def _build_issue(
    *,
    severity: str,
    section: str,
    record_index: int,
    record_label: Optional[str],
    path_field: str,
    field: str,
    message: str,
) -> ValidationIssue:
    return ValidationIssue(
        severity=severity,
        path=f"{section}[{record_index}].{path_field}",
        message=message,
        section=section,
        record_index=record_index,
        field=field,
        record_label=record_label,
    )


def _periods_differ(problem_inputs: TargetInput, options: dict[str, Any]) -> bool:
    """Whether an input has one value in a period and another in the next."""

    def differs(data: Any) -> bool:
        if isinstance(data, list):
            return any(map(differs, data))
        if not isinstance(data, dict):
            return False
        values = data.get("values")
        # A limit may be given for some of the periods.
        if isinstance(values, list):
            return bool(data.get("period_ids")) or len(set(map(str, values))) > 1
        return any(map(differs, data.values()))

    inputs = problem_inputs.model_dump(
        include={"streams", "utilities", "plant_profile_data", "process_components"}
    )
    loads = options.get("HPR_LOAD_PERIOD_VALUES") or {}
    return len(set(loads.values())) > 1 or differs(inputs)


def _problem_period_ids(options: dict[str, Any]) -> tuple[str, ...] | None:
    """Return the declared ``PROBLEM_PERIOD_IDS`` in period-index order, if any."""
    raw = options.get("PROBLEM_PERIOD_IDS")
    if not isinstance(raw, (list, tuple)):
        return None
    return tuple(str(period_id) for period_id in raw)


def _period_label(idx: int, period_ids: Sequence[str] | None) -> str:
    """Return the declared period id at ``idx``, falling back to the index."""
    if period_ids is not None and 0 <= idx < len(period_ids):
        return str(period_ids[idx])
    return str(idx)


def _period_suffix(period_id: str | None) -> str:
    if period_id is None:
        return ""
    return f" for period_id '{period_id}'"


def _with_period_suffix(
    message: str,
    idx: int | None,
    period_ids: Sequence[str] | None = None,
) -> str:
    if idx is None:
        return message
    trimmed = message[:-1] if message.endswith(".") else message
    return trimmed + _period_suffix(_period_label(idx, period_ids)) + "."
