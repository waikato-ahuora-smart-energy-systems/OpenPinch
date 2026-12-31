"""Helpers for multi-period target summary aggregation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ....analysis.economics import effective_price, simple_payback
from ....contracts.output import TargetOutput
from ....contracts.report_metrics import AggregationPolicy, metric_specifications
from ....contracts.report_units import split_report_value
from ....contracts.reporting import HeatUtility, PinchTemp, TargetResults
from ....domain.configuration_fields import RESERVED_PERIOD_ID
from ....domain.stream_value_state import resolve_period_weights
from ....domain.value import Value

if TYPE_CHECKING:
    from ...problem import PinchProblem

WEIGHTED_AVERAGE_PERIOD_ID = RESERVED_PERIOD_ID
SUMMARY_PERIOD_MODES = frozenset(
    {"selected", "all", "weighted_average", "all_with_weighted_average"}
)


@dataclass(frozen=True)
class _TargetRunSpec:
    """Immutable targeting intent used for explicit period replay."""

    surface: str
    options: dict[str, object]
    zone_name: str | None = None
    include_subzones: bool = False


def record_target_run(
    problem: "PinchProblem",
    surface: str,
    *,
    options: dict[str, Any] | None = None,
    zone_name: str | None = None,
    include_subzones: bool = False,
) -> None:
    """Remember immutable targeting intent for later period replay."""
    if problem._suspend_target_run_recording:
        return
    problem._last_target_run_spec = _TargetRunSpec(
        surface=surface,
        options=deepcopy(dict(options or {})),
        zone_name=zone_name,
        include_subzones=bool(include_subzones),
    )


def target_run_spec_for_summary(problem: "PinchProblem") -> _TargetRunSpec:
    """Return recorded explicit targeting intent for report replay."""
    if problem._last_target_run_spec is None:
        raise RuntimeError(
            "No target analysis is available. Run a problem.target.<method>() "
            "workflow before requesting multi-period summaries."
        )
    return problem._last_target_run_spec


def period_options_for_replay(
    spec: _TargetRunSpec,
    *,
    period_id: str,
) -> dict[str, Any]:
    """Overlay one canonical period identity onto replay options."""
    runtime_options = deepcopy(dict(spec.options or {}))
    runtime_options.pop("period_id", None)
    runtime_options.pop("period_idx", None)
    runtime_options["period_id"] = period_id
    return runtime_options


def target_outputs_for_recorded_periods(
    problem: "PinchProblem",
) -> list[TargetOutput]:
    """Replay targeting against isolated zone copies and restore parent state."""
    period_ids = list(problem.period_ids)
    if not period_ids:
        raise ValueError("This problem has no canonical period_ids to target.")

    spec = target_run_spec_for_summary(problem)
    original_master_zone = problem._require_prepared_root_zone()
    previous_results = problem._results
    previous_recording_state = problem._suspend_target_run_recording
    previous_spec = problem._last_target_run_spec
    outputs: list[TargetOutput] = []
    try:
        problem._suspend_target_run_recording = True
        baseline_zone = deepcopy(original_master_zone)
        for period_id in period_ids:
            problem._master_zone = deepcopy(baseline_zone)
            outputs.append(problem._target_output_for_recorded_period(spec, period_id))
    finally:
        problem._master_zone = original_master_zone
        problem._suspend_target_run_recording = previous_recording_state
        problem._last_target_run_spec = previous_spec
        problem._results = previous_results
    return outputs


def target_output_for_recorded_period(
    problem: "PinchProblem",
    spec: _TargetRunSpec,
    period_id: str,
) -> TargetOutput:
    """Replay one recorded targeting surface for a selected period."""
    runtime_options = period_options_for_replay(spec, period_id=period_id)
    target_method = getattr(problem.target, spec.surface)
    target_method(
        zone=spec.zone_name,
        options=runtime_options,
        include_subzones=spec.include_subzones,
    )
    if problem._results is None:
        raise RuntimeError(
            f"Target accessor {spec.surface!r} did not produce report results."
        )
    return TargetOutput.model_validate(problem._results.model_dump(mode="python"))


def period_weights_for_summary(
    problem: "PinchProblem", period_ids: Sequence[str] | None = None
) -> list[float]:
    """Return the weights of ``period_ids``, all periods by default, by identity."""
    master_zone = problem._require_prepared_root_zone()
    if period_ids is None:
        period_ids = list(master_zone.period_ids)
    resolved = resolve_period_weights(
        master_zone.period_ids,
        getattr(master_zone, "weights", None),
    )
    return [
        float(resolved[master_zone.period_ids[period_id]]) for period_id in period_ids
    ]


def summary_results(
    problem: "PinchProblem",
    *,
    periods: str,
) -> TargetOutput:
    """Resolve existing selected or explicitly generated all-period results."""
    if periods not in SUMMARY_PERIOD_MODES:
        raise ValueError(
            "periods must be one of: " + ", ".join(sorted(SUMMARY_PERIOD_MODES)) + "."
        )
    if periods == "selected":
        if problem._results is None:
            raise RuntimeError(
                "No target analysis is available. Run a problem.target.<method>() "
                "workflow before requesting results."
            )
        # A copy, so editing a returned report never changes the cached one.
        return _deep_copy(problem._results)

    if not problem._period_results:
        raise RuntimeError(
            "No all-period analysis is available. Run the matching "
            "problem.target.all_periods.<method>() workflow first."
        )
    # Canonical period order, whatever order the results were published in; a
    # placement case may hold only a subset of the periods.
    period_ids = [
        period_id
        for period_id in problem._require_prepared_root_zone().period_ids
        if period_id in problem._period_results
    ]
    outputs = [problem._period_results[period_id] for period_id in period_ids]
    weights = period_weights_for_summary(problem, period_ids)
    root = problem._require_prepared_root_zone()
    return output_for_period_mode(
        outputs,
        weights,
        periods=periods,
        annual_op_time=float(root.config.costing.annual_op_time),
    )


def _deep_copy(value: Any) -> Any:
    """Return a deep copy of a pydantic model or any other object."""
    copier = getattr(value, "model_copy", None)
    if callable(copier):
        return copier(deep=True)
    return deepcopy(value)


def combine_period_outputs(outputs: Sequence[TargetOutput]) -> TargetOutput:
    """Return one output with period-specific target rows concatenated."""
    ordered_outputs = list(outputs)
    if not ordered_outputs:
        raise ValueError("At least one period output is required.")
    targets = [
        _deep_copy(target)
        for output in ordered_outputs
        for target in list(getattr(output, "targets", []) or [])
    ]
    return TargetOutput(name=ordered_outputs[0].name, period_id=None, targets=targets)


def weighted_average_output(
    outputs: Sequence[TargetOutput],
    weights: Sequence[float],
    annual_op_time: float = 0.0,
) -> TargetOutput:
    """Return weighted-average target rows for aligned period outputs.

    ``annual_op_time`` is the operating hours a year, over which a period
    without a heat pump load pays for its utilities.
    """
    ordered_outputs = list(outputs)
    resolved_weights = _normalise_weights(weights, expected_len=len(ordered_outputs))
    grouped_targets = _aligned_target_groups(ordered_outputs, annual_op_time)
    targets = []
    for group in grouped_targets:
        answered = [index for index, target in enumerate(group) if target is not None]
        gap = None
        if len(answered) < len(group):
            gap = _gap_of(group, ordered_outputs)
            warnings.warn(gap, UserWarning, stacklevel=2)
            if not resolved_weights[answered].any():
                continue
        year = _weighted_average_target(
            [group[index] for index in answered], resolved_weights[answered]
        )
        targets.append(year.model_copy(update={"periods_left_out": gap}))
    return TargetOutput(
        name=ordered_outputs[0].name,
        period_id=WEIGHTED_AVERAGE_PERIOD_ID,
        targets=targets,
    )


def _gap_of(
    group: Sequence[TargetResults | None], outputs: Sequence[TargetOutput]
) -> str:
    """Which periods a zone's year leaves out, its target having failed there."""
    row = next(target for target in group if target is not None)
    gaps = [
        repr(output.period_id)
        for output, target in zip(outputs, group, strict=True)
        if target is None
    ]
    return (
        f"{row.scope}: the weighted average of its {row.target_method} target "
        f"leaves out period {', '.join(gaps)}, which had no answer in the last "
        "all_periods call. A period solved alone enters with the next "
        "target.all_periods call."
    )


def output_for_period_mode(
    outputs: Sequence[TargetOutput],
    weights: Sequence[float],
    *,
    periods: str,
    annual_op_time: float,
) -> TargetOutput:
    """Build a report output for one multi-period summary mode."""
    if periods == "all":
        return combine_period_outputs(outputs)
    weighted = weighted_average_output(outputs, weights, annual_op_time)
    if periods == "weighted_average":
        return weighted
    if periods == "all_with_weighted_average":
        combined = combine_period_outputs(outputs)
        return TargetOutput(
            name=combined.name,
            period_id=None,
            targets=[*combined.targets, *weighted.targets],
        )
    raise ValueError(
        "periods must be one of: " + ", ".join(sorted(SUMMARY_PERIOD_MODES))
    )


def _normalise_weights(weights: Sequence[float], *, expected_len: int) -> np.ndarray:
    return resolve_period_weights(
        [str(period_idx) for period_idx in range(expected_len)],
        weights,
    )


_HPR_TARGET_METHODS = frozenset({"Heat Pump", "Refrigeration"})
_HPR_ZERO_NONE_FIELDS = (
    "hpr_cop",
    "hpr_eta_he",
    "hpr_success",
    "hpr_target_simulation_record",
    "hpr_hot_streams",
    "hpr_cold_streams",
)


def _with_idle_machines(
    outputs: Sequence[TargetOutput], annual_op_time: float
) -> list[TargetOutput]:
    """``outputs`` with each heat pump, refrigerator or ORC row without a machine
    whose target has one in another period written as that machine standing idle:
    the period's own row, with the machine's own fields."""
    machines: dict[tuple, TargetResults] = {}
    for output in outputs:
        for target in output.targets:
            if (
                target.target_method in (_ORC_TARGET_METHOD, *_HPR_TARGET_METHODS)
                and target.no_machine_reason is None
            ):
                machines.setdefault(_target_key(target), target)

    def with_the_machine(target: TargetResults) -> TargetResults:
        machine = machines.get(_target_key(target))
        if machine is None or target.no_machine_reason is None:
            return target
        if target.target_method == _ORC_TARGET_METHOD:
            if target.orc_evaporating_temperatures:
                # It holds the machine that the periods share, and its costs.
                return target.model_copy(update={"no_machine_reason": None})
            return _idle_orc_row(target, machine)
        return _zero_load_hpr_row(target, machine, annual_op_time)

    return [
        output.model_copy(
            update={"targets": [with_the_machine(target) for target in output.targets]}
        )
        for output in outputs
    ]


def _fill_zero_load_hpr_rows(
    outputs: Sequence[TargetOutput], annual_op_time: float
) -> list[TargetOutput]:
    """Add a no-heat-pump row for each period whose HPR load was zero.

    A period whose HPR load is below the tolerance produces no HPR row, which
    would break every weighted summary. Its row is the period's own base
    (heat-exchange) row relabelled as the HPR row, with zero HPR duty, work
    and capital, so the period counts as running no heat pump. Its operating
    cost is the utilities the process still buys, as in the other periods.
    """
    templates = {
        key: template
        for key, template in _templates(outputs).items()
        if template.target_method in _HPR_TARGET_METHODS
    }
    if not templates:
        return list(outputs)

    filled = []
    for output in outputs:
        present = {_target_key(target) for target in output.targets}
        additions = []
        for key, template in templates.items():
            if key in present or _is_unanswered(output, key):
                continue
            base = next(
                (
                    target
                    for target in output.targets
                    if target.scope == template.scope
                    and target.zone_type == template.zone_type
                    and target.integration_type == template.integration_type
                    and target.target_method not in _HPR_TARGET_METHODS
                ),
                None,
            )
            if base is not None:
                additions.append(_zero_load_hpr_row(base, template, annual_op_time))
        if additions:
            output = output.model_copy(
                update={"targets": [*output.targets, *additions]}
            )
        filled.append(output)
    return filled


# What a period was asked for, and the boiler or chiller it needs, though no
# machine serves it.
_KEPT_WITHOUT_A_MACHINE = (
    "hpr_selected_load",
    "hpr_hot_utility_annualized_capital_cost",
    "hpr_refrigeration_annualized_capital_cost",
    "hpr_utility_annualized_capital_cost",
)


def _zero_load_hpr_row(
    base: TargetResults, template: TargetResults, annual_op_time: float
) -> TargetResults:
    """``base`` as the row of the ``template``'s machine standing idle: the
    period's own row without a machine, or, for want of one, its direct row."""
    data = base.model_dump(mode="python")
    if base.no_machine_reason is None:
        data |= _not_held_by(template)
    data["no_machine_reason"] = None
    for field in (
        "integration_type",
        "target_method",
        "row_type",
        "hpr_cycle",
        "hpr_simulation_backend",
        "hpr_shared_design",
    ):
        data[field] = getattr(template, field, None)
    metadata = {"hpr_cycle", "hpr_simulation_backend", "hpr_shared_design"}
    specifications = metric_specifications(type(template))
    for field in type(template).model_fields:
        if not field.startswith("hpr_") or field in metadata:
            continue
        value = getattr(template, field, None)
        spec = specifications.get(field)
        if spec is not None and spec.aggregation is AggregationPolicy.CONSENSUS:
            # Shared-design values (design vector, period ids and weights,
            # weighted objective) describe the machine, not this period's
            # load, and the machine still exists while it is idle.
            data[field] = value
        elif field in _HPR_ZERO_NONE_FIELDS:
            data[field] = None
        elif isinstance(value, Value):
            data[field] = Value({"value": 0.0, "unit": value.to_dict()["unit"]})
        elif isinstance(value, tuple):
            data[field] = (
                tuple(0.0 for _ in value)
                if all(_is_number(item) for item in value)
                else value
            )
        elif _is_number(value):
            data[field] = 0.0
        else:
            data[field] = None
    if isinstance(base.utility_cost, Value):
        hourly = float(base.utility_cost.to("$/h").value)
        # The hours the machine's row was solved at: a call may set its own.
        made_with = getattr(template.provenance, "effective_settings", {})
        hours = float(made_with.get("COSTING_ANNUAL_OP_TIME", annual_op_time))
        utilities = Value(hourly * hours, "$/y")
        for field in ("hpr_operating_cost", "hpr_total_annualized_cost"):
            if isinstance(data[field], Value):
                data[field] = _in_unit_of(utilities, data[field])
    if isinstance(base.utility_emissions, Value) and isinstance(
        data["hpr_emissions"], Value
    ):
        data["hpr_emissions"] = _in_unit_of(
            base.utility_emissions, data["hpr_emissions"]
        )
    if base.no_machine_reason is not None:
        data |= {
            field: value
            for field in _KEPT_WITHOUT_A_MACHINE
            if (value := getattr(base, field)) is not None
            and getattr(template, field) is not None
        }
    return type(template).model_validate(data)


def _fill_shutdown_rows(outputs: Sequence[TargetOutput]) -> list[TargetOutput]:
    """Add a zero row for each target row a period lacks.

    A zone with no heat in a period (a shutdown or a seasonal unit) produces
    no Total Site row, and a site with no heat none at all. That period
    counts as running nothing: its row is a copy of another period's row
    with every duty, cost and capital zero.
    """
    templates = _templates(outputs)
    filled = []
    for output in outputs:
        present = {_target_key(target) for target in output.targets}
        missing = [
            template
            for key, template in templates.items()
            if key not in present and not _is_unanswered(output, key)
        ]
        if missing:
            period_idx = next((target.period_idx for target in output.targets), None)
            output = output.model_copy(
                update={
                    "targets": [
                        *output.targets,
                        *(
                            _site_aggregate_row(template, output)
                            or _no_orc_row(template, output)
                            or _shutdown_row(template, output.period_id, period_idx)
                            for template in missing
                        ),
                    ]
                }
            )
        filled.append(output)
    return filled


def _site_aggregate_row(
    template: TargetResults, output: TargetOutput
) -> TargetResults | None:
    """A missing Total Site row as its zone's aggregate of its subzones.

    Total Site targeting has nothing to integrate when no subzone needs a
    utility in the period, so it makes no row; the zone's utility use and
    recovery are then its subzones' together, its Process row. ``None``
    when the period has no such row.
    """
    if template.integration_type != "Utility":
        return None
    base = next(
        (
            target
            for target in output.targets
            if target.scope == template.scope
            and target.zone_type == template.zone_type
            and target.integration_type == "Process"
            and target.target_method == template.target_method
        ),
        None,
    )
    if base is None:
        return None
    return base.model_copy(
        update={
            "integration_type": template.integration_type,
            "row_type": template.row_type,
            **_not_held_by(template),
        }
    )


def _no_orc_row(template: TargetResults, output: TargetOutput) -> TargetResults | None:
    """A missing ORC row as the period's own base row with no ORC.

    A period with no surplus below the pinch has no ORC target, but its
    process still heats and recovers; only its ORC duties, power and costs
    are zero, as a zero-load heat pump row's are. ``None`` when the row is
    not an ORC row or the period has no base row.
    """
    if template.target_method != _ORC_TARGET_METHOD:
        return None
    base = next(
        (
            target
            for target in output.targets
            if target.scope == template.scope
            and target.zone_type == template.zone_type
            and target.integration_type == template.integration_type
            and target.target_method not in (_ORC_TARGET_METHOD, *_HPR_TARGET_METHODS)
        ),
        None,
    )
    return None if base is None else _idle_orc_row(base, template)


def _idle_orc_row(base: TargetResults, template: TargetResults) -> TargetResults:
    """``base`` as the row of the ``template``'s ORC standing idle, as
    ``_zero_load_hpr_row`` gives a heat pump's."""
    zero = _shutdown_row(template, base.period_id, base.period_idx)
    return base.model_copy(
        update={
            "target_method": template.target_method,
            "row_type": template.row_type,
            "no_machine_reason": None,
            **({} if base.no_machine_reason else _not_held_by(template)),
            **{
                field: getattr(zero, field)
                for field in type(template).model_fields
                if field.startswith("orc_")
            },
        }
    )


_ORC_TARGET_METHOD = "Organic Rankine Cycle"


def _shutdown_row(
    template: TargetResults, period_id: str | None, period_idx: int | None
) -> TargetResults:
    data: dict[str, Any] = {}
    for field, spec in metric_specifications(type(template)).items():
        value = getattr(template, field, None)
        if field == "period_id":
            data[field] = period_id
        elif field == "period_idx":
            data[field] = period_idx
        elif spec.aggregation is AggregationPolicy.CONSENSUS or isinstance(value, str):
            data[field] = value
        elif field in ("hot_utilities", "cold_utilities"):
            data[field] = [
                HeatUtility(
                    name=utility.name,
                    heat_flow=Value(0.0, utility.heat_flow.to_dict()["unit"]),
                )
                for utility in value or []
            ]
        elif field == "pinch_temp":
            data[field] = PinchTemp(cold_temp=None, hot_temp=None)
        elif field in _HPR_ZERO_NONE_FIELDS or field in _RATIO_FIELDS:
            data[field] = None
        elif isinstance(value, Value):
            data[field] = Value(0.0, value.to_dict()["unit"])
        elif isinstance(value, tuple) and all(_is_number(item) for item in value):
            data[field] = tuple(0.0 for _ in value)
        elif _is_number(value):
            data[field] = 0.0
        elif isinstance(value, list):
            data[field] = []
        else:
            data[field] = None
    return type(template).model_validate(data)


# A period that runs nothing has no ratio of its own; the year's ratio is
# a ratio of totals, to which it adds nothing.
_RATIO_FIELDS = frozenset(
    {
        "degree_of_integration",
        "ETE",
        "turbine_efficiency_target",
        "orc_thermal_efficiency",
    }
)


# Exergy is asked for by itself, so a period may lack it; the year then does too.
_EXERGY_FIELDS = frozenset(
    {
        "exergy_sources",
        "exergy_sinks",
        "exergy_released",
        "exergy_req_min",
        "exergy_des_min",
    }
)


# What an area, a turbine or an exergy call adds to the rows it covers.
_ADDED_FIELDS = (
    "area",
    "num_units",
    "capital_cost",
    "annualized_capital_cost",
    "total_cost",
    "work_target",
    "turbine_efficiency_target",
    "turbine_converged",
    "turbine_diagnostics",
    "turbine_result",
    "power_value_change",
    "power_emissions_change",
    "ETE",
    *sorted(_EXERGY_FIELDS),
)


def _not_held_by(template: TargetResults) -> dict[str, Any]:
    """The added fields that no period's row of the template's target holds,
    empty: a row made from another target's holds the figures of that one's own
    network and turbine. A period's own row keeps all of its fields."""
    values = {field: getattr(template, field) for field in _ADDED_FIELDS}
    return {
        field: value
        for field, value in values.items()
        if value is None or (isinstance(value, list) and not value)
    }


def _templates(outputs: Sequence[TargetOutput]) -> dict[tuple, TargetResults]:
    """One row for each target: the first period's, with every added field that
    the row of any period holds, since a turbine may stand still in the first."""
    templates: dict[tuple, TargetResults] = {}
    for output in outputs:
        for target in output.targets:
            row = templates.setdefault(_target_key(target), target)
            templates[_target_key(target)] = row.model_copy(
                update={field: getattr(target, field) for field in _not_held_by(row)}
            )
    return templates


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _aligned_target_groups(
    outputs: Sequence[TargetOutput], annual_op_time: float
) -> list[list[TargetResults | None]]:
    """Each target's rows over the periods, ``None`` in one where it failed."""
    if not outputs:
        raise ValueError("At least one period output is required.")
    outputs = _with_idle_machines(outputs, annual_op_time)
    outputs = _fill_shutdown_rows(_fill_zero_load_hpr_rows(outputs, annual_op_time))

    rows = []
    for output in outputs:
        target_by_key = {_target_key(target): target for target in output.targets}
        if len(target_by_key) != len(output.targets):
            raise ValueError(
                "Cannot aggregate duplicate target metadata and row types."
            )
        rows.append(target_by_key)
    # The filling above leaves a period without a row only where it failed.
    keys = dict.fromkeys(key for target_by_key in rows for key in target_by_key)
    return [[target_by_key.get(key) for target_by_key in rows] for key in keys]


def _is_unanswered(output: TargetOutput, key: tuple) -> bool:
    """Whether the target of this row failed in the output's period."""
    scope, _, integration_type, method, _ = key
    return (scope, integration_type, method) in output._unanswered


def _target_key(target: TargetResults) -> tuple[str, str, str, str, str | None]:
    return (
        target.scope,
        target.zone_type,
        target.integration_type,
        target.target_method,
        getattr(target, "row_type", None),
    )


def _weighted_average_target(
    targets: Sequence[TargetResults],
    weights: np.ndarray,
) -> TargetResults:
    targets = _with_idle_turbines(targets)
    first = targets[0]
    data = first.model_dump(mode="python")
    data["period_id"] = WEIGHTED_AVERAGE_PERIOD_ID
    data["period_idx"] = None
    for field, spec in metric_specifications(type(first)).items():
        if field in _EXERGY_FIELDS:
            data[field] = _weighted_report_value(
                targets, field, weights, allow_partial_missing=True
            )
        elif spec.aggregation is AggregationPolicy.WEIGHTED_MEAN:
            aggregate = (
                _weighted_numeric_attr
                if spec.representation == "scalar"
                else _weighted_report_value
            )
            data[field] = aggregate(targets, field, weights)
        elif spec.aggregation is AggregationPolicy.MAXIMUM:
            data[field] = _max_report_value(targets, field)
        elif spec.aggregation is AggregationPolicy.CONSENSUS:
            data[field] = _consensus_value(
                getattr(target, field, None) for target in targets
            )
        elif spec.aggregation is AggregationPolicy.EXCLUDE:
            data[field] = None
        elif field not in {
            "period_id",
            "total_cost",
            "degree_of_integration",
            "ETE",
            "hpr_cop",
            "hpr_eta_he",
            "hpr_success",
            "hpr_utility_annualized_capital_cost",
            "hpr_machine_capital_costs",
            "hpr_machine_annualized_capital_costs",
            "hpr_total_annualized_cost",
            "orc_thermal_efficiency",
            "orc_total_annualized_cost_change",
            "turbine_efficiency_target",
            "turbine_converged",
            "turbine_diagnostics",
            "pinch_temp",
            "hot_utilities",
            "cold_utilities",
            "no_machine_reason",
        }:
            raise ValueError(f"No derived aggregation implementation for {field!r}.")
    # The year has no machine where no period has one.
    reasons = [target.no_machine_reason for target in targets]
    data["no_machine_reason"] = (
        " ".join(dict.fromkeys(reasons)) if all(reasons) else None
    )
    data["total_cost"] = _year_total_cost(targets, weights, data)
    # Ratios over a year are ratios of totals, not averages of ratios.
    data["degree_of_integration"] = _ratio_of_totals(
        targets,
        "degree_of_integration",
        "heat_recovery_limit",
        weights,
        basis_is_numerator=False,
    )
    _, _, without_exergy = _collect_report_values(targets, "exergy_released")
    data["ETE"] = (
        None
        if 0 < without_exergy < len(targets)
        else _ratio_of_totals(
            targets, "ETE", "exergy_released", weights, basis_is_numerator=False
        )
    )
    data["hpr_cop"] = _ratio_of_totals(
        targets, "hpr_cop", "hpr_work", weights, basis_is_numerator=False
    )
    # eta_he is heat-engine work over its condenser heat; the rows carry
    # neither (hpr_work is the net cycle work), so take the weighted mean.
    data["hpr_eta_he"] = _ratio_of_totals(
        targets, "hpr_eta_he", None, weights, basis_is_numerator=True
    )
    ran = [
        t.hpr_success for t in targets if getattr(t, "hpr_success", None) is not None
    ]
    data["hpr_success"] = all(ran) if ran else None
    data["hpr_utility_annualized_capital_cost"] = _hpr_utility_annualized_capital(
        targets, data
    )
    _apply_peak_machine_capital(targets, data)
    data["hpr_total_annualized_cost"] = _total_hpr_annualized_cost(data)
    if data.get("hpr_weighted_objective") is None:
        data["hpr_weighted_objective"] = _per_period_year_objective(
            targets, weights, data
        )
    # Turbine efficiency is work over isentropic work, so the yearly value is
    # total work over total isentropic work; an idle period adds neither.
    data["turbine_efficiency_target"] = _ratio_of_totals(
        targets,
        "turbine_efficiency_target",
        "work_target",
        weights,
        basis_is_numerator=True,
    )
    # A weighted row is not a solve of its own: it is flagged if any period was,
    # and says which period each message came from.
    solved = [
        t.turbine_converged
        for t in targets
        if getattr(t, "turbine_converged", None) is not None
    ]
    data["turbine_converged"] = all(solved) if solved else None
    data["turbine_diagnostics"] = [
        f"Period {t.period_id}: {message}"
        for t in targets
        for message in getattr(t, "turbine_diagnostics", [])
    ]
    data["orc_thermal_efficiency"] = _ratio_of_totals(
        targets,
        "orc_thermal_efficiency",
        "orc_heat_in",
        weights,
        basis_is_numerator=False,
    )
    data["orc_total_annualized_cost_change"] = _total_orc_annualized_cost_change(data)
    # A weighted mean of pinch temperatures is not a temperature any period
    # pinches at, so the summary row leaves it empty; each period row has its own.
    data["pinch_temp"] = PinchTemp(cold_temp=None, hot_temp=None)
    data["hot_utilities"] = _weighted_utilities(targets, "hot_utilities", weights)
    data["cold_utilities"] = _weighted_utilities(targets, "cold_utilities", weights)
    return type(first).model_validate(data)


# What a turbine adds up to over a year, and what says that one was solved.
_TURBINE_TOTALS = ("work_target", "power_value_change", "power_emissions_change")
_TURBINE_SOLVE = ("turbine_converged", "turbine_efficiency_target")


def _with_idle_turbines(targets: Sequence[TargetResults]) -> list[TargetResults]:
    """``targets`` with zero turbine totals in each period without turbine work.

    A cogeneration call leaves every turbine figure empty in a period whose
    steam drives no turbine (a shutdown, or cooling alone). Where another
    period has work, that one makes 0 kW. A row that holds some of the figures
    lacks the rest for another reason, and is left as it is.
    """
    units = {}
    for field in _TURBINE_TOTALS:
        values, unit, _missing = _collect_report_values(targets, field)
        if values:
            units[field] = unit
    return [
        target.model_copy(
            update={
                field: 0.0 if unit is None else Value(0.0, unit)
                for field, unit in units.items()
            }
        )
        if all(
            getattr(target, field) is None
            for field in (*_TURBINE_TOTALS, *_TURBINE_SOLVE)
        )
        else target
        for target in targets
    ]


def _collect_report_values(
    targets: Sequence[TargetResults],
    attr_path: str,
) -> tuple[list[float], str | None, int]:
    """Return ``(values, unit, missing)`` for the scalar report values of targets."""
    values: list[float] = []
    unit = None
    missing = 0
    for target in targets:
        raw_value = _target_attr(target, attr_path)
        value, value_unit = split_report_value(
            raw_value,
            period_idx=getattr(target, "period_idx", None),
        )
        if value is None:
            missing += 1
            continue
        if isinstance(value, list):
            raise ValueError(f"Cannot aggregate array-valued field {attr_path!r}.")
        if value_unit is not None:
            if unit is None:
                unit = value_unit
            elif value_unit != unit:
                value = Value(value, value_unit).to(unit).value
        values.append(float(value))
    return values, unit, missing


def _weighted_report_value(
    targets: Sequence[TargetResults],
    attr_path: str,
    weights: np.ndarray,
    *,
    allow_partial_missing: bool = False,
) -> Value | float | None:
    values, unit, missing = _collect_report_values(targets, attr_path)
    if missing == len(targets):
        return None
    if missing:
        if allow_partial_missing:
            return None
        raise ValueError(f"Cannot aggregate partially missing field {attr_path!r}.")
    weighted = _weighted_average(values, weights)
    return Value(weighted, unit) if unit is not None else weighted


def _year_total_cost(
    targets: Sequence[TargetResults],
    weights: np.ndarray,
    data: Mapping[str, Any],
) -> Value | float | None:
    """Return the installed (peak) annualised capital plus weighted utility cost.

    Each period's total is its annualised capital plus its annual utility cost;
    the year buys the equipment once, sized for its peak period, and pays each
    period's utility at that period's weight.
    """
    totals, unit, missing = _collect_report_values(targets, "total_cost")
    if missing == len(targets):
        return None
    if missing:
        raise ValueError("Cannot aggregate partially missing field 'total_cost'.")
    capital, capital_unit, _missing = _collect_report_values(
        targets, "annualized_capital_cost"
    )
    capital = [_in_unit(value, capital_unit, unit)[0] for value in capital]
    utility = [total - annual for total, annual in zip(totals, capital)]
    year = max(capital) + _weighted_average(utility, weights)
    return Value(year, unit) if unit is not None else year


def _max_report_value(
    targets: Sequence[TargetResults],
    attr_path: str,
) -> Value | float | None:
    values, unit, missing = _collect_report_values(targets, attr_path)
    if missing == len(targets):
        return None
    if missing:
        raise ValueError(f"Cannot aggregate partially missing field {attr_path!r}.")
    maximum = max(values)
    return Value(maximum, unit) if unit is not None else maximum


def _in_unit(
    value: float, value_unit: str | None, unit: str | None
) -> tuple[float, str | None]:
    """Return ``value`` converted to ``unit`` (adopting ``value_unit`` if unset)."""
    if value_unit is None:
        return value, unit
    if unit is None:
        return value, value_unit
    if value_unit != unit:
        value = Value(value, value_unit).to(unit).value
    return float(value), unit


def _ratio_of_totals(
    targets: Sequence[TargetResults],
    ratio_field: str,
    basis_field: str | None,
    weights: np.ndarray,
    *,
    basis_is_numerator: bool,
) -> Value | float | None:
    """Aggregate a ratio as weighted total numerator over total denominator.

    ``basis_field`` is the numerator (``basis_is_numerator``) or denominator of
    the ratio, e.g. COP = Q / W with basis ``hpr_work`` as denominator, so the
    seasonal COP is sum(w * COP * W) / sum(w * W). Periods without the ratio
    contribute nothing. Falls back to the weighted mean when the totals are 0
    or there is no ``basis_field``.
    """
    numerator = denominator = 0.0
    unit = basis_unit = None
    ratios: list[tuple[float, float]] = []
    without_basis: list[str] = []
    for target, weight in zip(targets, weights):
        period_idx = getattr(target, "period_idx", None)
        ratio, ratio_unit = split_report_value(
            _target_attr(target, ratio_field), period_idx=period_idx
        )
        basis = this_basis_unit = None
        if basis_field is not None:
            basis, this_basis_unit = split_report_value(
                _target_attr(target, basis_field), period_idx=period_idx
            )
        if ratio is None or isinstance(ratio, list):
            continue
        # Express every period in the first period's units before summing.
        ratio, unit = _in_unit(float(ratio), ratio_unit, unit)
        ratios.append((ratio, float(weight)))
        if basis is None or isinstance(basis, list):
            if basis_field is not None:
                without_basis.append(str(getattr(target, "period_id", period_idx)))
            continue
        basis, basis_unit = _in_unit(float(basis), this_basis_unit, basis_unit)
        basis = abs(basis)
        if basis_is_numerator:
            numerator += weight * basis
            denominator += weight * basis / ratio if abs(ratio) > 0.0 else 0.0
        else:
            numerator += weight * ratio * basis
            denominator += weight * basis
    if not ratios:
        return None
    if without_basis and denominator > 0.0:
        warnings.warn(
            f"{ratio_field} for period(s) {', '.join(without_basis)} has no "
            f"{basis_field} and is left out of the weighted-average ratio.",
            UserWarning,
            stacklevel=2,
        )
    if denominator > 0.0:
        value = numerator / denominator
    else:
        total_weight = sum(weight for _ratio, weight in ratios)
        value = (
            sum(ratio * weight for ratio, weight in ratios) / total_weight
            if total_weight > 0.0
            else ratios[0][0]
        )
    return Value(value, unit) if unit is not None else value


def _apply_peak_machine_capital(
    targets: Sequence[TargetResults],
    data: dict[str, Any],
) -> None:
    """Size each heat-pump machine for its own peak period.

    Parallel machines can peak in different periods, so the peak of the period
    totals would undersize them. When every period comes from one shared design
    and carries the per-machine breakdown, each machine takes its own maximum
    and the HPR capital fields become the sum of those peaks. Independently
    optimised periods may number their machines differently, so they keep the
    peak of the totals.
    """
    capital = [getattr(target, "hpr_machine_capital_costs", None) for target in targets]
    annualized = [
        getattr(target, "hpr_machine_annualized_capital_costs", None)
        for target in targets
    ]
    shared = all(getattr(target, "hpr_shared_design", None) for target in targets)
    if (
        (not shared)
        or any(not value for value in (*capital, *annualized))
        or (len({len(value) for value in (*capital, *annualized)}) != 1)
    ):
        data["hpr_machine_capital_costs"] = None
        data["hpr_machine_annualized_capital_costs"] = None
        return
    peak_capital = tuple(float(v) for v in np.max(np.asarray(capital), axis=0))
    peak_annualized = tuple(float(v) for v in np.max(np.asarray(annualized), axis=0))
    data["hpr_machine_capital_costs"] = peak_capital
    data["hpr_machine_annualized_capital_costs"] = peak_annualized
    # The per-machine tuples are canonical $ and $/y; the target fields may
    # already be in a configured display unit, such as k$, so keep theirs.
    data["hpr_capital_cost"] = _in_unit_of(
        Value(sum(peak_capital), "$"), data.get("hpr_capital_cost")
    )
    data["hpr_annualized_capital_cost"] = _in_unit_of(
        Value(sum(peak_annualized), "$/y"), data.get("hpr_annualized_capital_cost")
    )


def _in_unit_of(value: Value, reference: Any) -> Value:
    """Return ``value`` in the unit of ``reference`` when that is a ``Value``."""
    if isinstance(reference, Value):
        return value.to(reference.unit)
    return value


def _hpr_utility_annualized_capital(
    targets: Sequence[TargetResults],
    data: Mapping[str, Any],
) -> Value | float | None:
    """Sum each default utility's peak capital across periods.

    The hot utility and the refrigeration plant are separate assets, each sized
    for its own peak period, so their maxima are taken separately and added.
    Results without the split fall back to the peak of the combined value.
    """
    parts = [
        data.get(field)
        for field in (
            "hpr_hot_utility_annualized_capital_cost",
            "hpr_refrigeration_annualized_capital_cost",
        )
    ]
    parts = [part for part in parts if part is not None]
    if not parts:
        return _max_report_value(targets, "hpr_utility_annualized_capital_cost")
    if all(isinstance(part, Value) for part in parts):
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total
    if any(isinstance(part, Value) for part in parts):
        raise ValueError("HPR utility capital fields must use compatible units.")
    return float(sum(float(part) for part in parts))


def _total_orc_annualized_cost_change(
    data: Mapping[str, Any],
) -> Value | float | None:
    """Peak annualised ORC capital, less mean power value, plus mean cooling."""
    parts = (
        data.get("orc_annualized_capital_cost"),
        data.get("orc_power_value"),
        data.get("orc_cooling_cost_change"),
    )
    if all(part is None for part in parts):
        return None
    if any(part is None for part in parts):
        raise ValueError(
            "Cannot recompute the ORC annual cost change from a partial breakdown."
        )
    capital, power, cooling = parts
    if all(isinstance(part, Value) for part in parts):
        return capital - power + cooling
    if any(isinstance(part, Value) for part in parts):
        raise ValueError("ORC annual cost fields must use compatible units.")
    return float(capital) - float(power) + float(cooling)


def _per_period_year_objective(
    targets: Sequence[TargetResults],
    weights: np.ndarray,
    data: Mapping[str, Any],
) -> float | None:
    """The year objective of per-period heat pump designs (each period its
    own machine, not one shared design), as a shared design's is summed
    (adoption plan row 16, gap 15):

    - "total_annualised_cost": the row's own total annualised cost, its
      weighted operation plus its peak capital;
    - "payback": the row's peak capital over the year's saving, each
      period's (its capital over its payback) at its weight, a period with
      no heat pump saving nothing; none when the year saves nothing;
    - "operating_cost" and "least_work": each period's per-kW objective times
      its targeted duty, at its weight, over the weighted targeted duty (not
      a mean of the periods' ratios, decided 2026-12-14).
    """
    if any(getattr(t, "hpr_shared_design", None) is not False for t in targets):
        return None
    objective = data.get("hpr_objective_name")
    if objective == "total_annualised_cost":
        total = _dollars_per_year(data.get("hpr_total_annualized_cost"))
        # The search never saw the process components' electricity.
        return None if total is None else total - _component_bill(targets, data)
    if objective == "payback":
        shares = np.asarray(weights, dtype=float) / float(np.sum(weights))
        saving = sum(
            float(share) * _saving(target) for target, share in zip(targets, shares)
        )
        capital = _dollars(data.get("hpr_capital_cost"))
        if capital is None:
            return None
        # Report values are finite (decided 2026-12-05): a year that saves
        # nothing has no payback to report.
        return simple_payback(capital, saving) if saving > 0.0 else None
    if objective in ("operating_cost", "least_work"):
        duty = obj = 0.0
        for target, weight in zip(targets, np.asarray(weights, dtype=float)):
            ratio = getattr(target, "hpr_objective", None)
            load = getattr(target, "hpr_selected_load", None)
            # No machine, no objective: a period without one was not ranked.
            if ratio is None or load is None or target.hpr_success is None:
                continue
            kw = float(load.to("kW").value) if isinstance(load, Value) else float(load)
            duty += float(weight) * kw
            obj += float(weight) * kw * float(ratio)
        return obj / duty if duty > 0.0 else None
    return None


def _component_bill(targets: Sequence[TargetResults], data: Mapping[str, Any]) -> float:
    """The process components' electricity ($/y) in the year's heat pump
    costs, at the prices and hours the rows were solved at."""
    work = data.get("process_component_work_target")
    made_with = next(
        (t.provenance.effective_settings for t in targets if t.provenance), None
    )
    if work is None or made_with is None:
        return 0.0
    price = effective_price(
        made_with["COSTING_HPR_ELE_PRICE"],
        made_with["COSTING_ELE_EMISSION_FACTOR"],
        made_with["COSTING_CARBON_PRICE"],
    )
    kw = float(work.to("kW").value) if isinstance(work, Value) else float(work)
    return kw * price * float(made_with["COSTING_ANNUAL_OP_TIME"]) / 1000.0


def _saving(target: TargetResults) -> float:
    """A payback design's annual saving ($/y): its capital over its payback."""
    payback = getattr(target, "hpr_objective", None)
    capital = _dollars(getattr(target, "hpr_capital_cost", None))
    if payback is None or capital is None or not 0.0 < float(payback) < math.inf:
        return 0.0
    return capital / float(payback)


def _dollars(value: Value | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, Value):
        return float(value.to("$").value)
    return float(value)


def _dollars_per_year(value: Value | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, Value):
        return float(value.to("$/y").value)
    return float(value)


def _total_hpr_annualized_cost(data: Mapping[str, Any]) -> Value | float | None:
    operating = data.get("hpr_operating_cost")
    annualized_capital = data.get("hpr_annualized_capital_cost")
    if operating is None and annualized_capital is None:
        return None
    if operating is None or annualized_capital is None:
        raise ValueError(
            "Cannot recompute HPR total annualized cost from a partial cost breakdown."
        )
    # Default-utility capital is optional: older results do not carry it.
    utility_capital = data.get("hpr_utility_annualized_capital_cost")
    parts = [operating, annualized_capital]
    if utility_capital is not None:
        parts.append(utility_capital)
    if all(isinstance(part, Value) for part in parts):
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total
    if any(isinstance(part, Value) for part in parts):
        raise ValueError("HPR annualized cost fields must use compatible units.")
    return float(sum(float(part) for part in parts))


def _weighted_numeric_attr(
    targets: Sequence[TargetResults],
    attr_name: str,
    weights: np.ndarray,
) -> float | None:
    values = []
    missing = 0
    for target in targets:
        value = getattr(target, attr_name, None)
        if value is None:
            missing += 1
            values.append(None)
            continue
        values.append(float(value))
    if missing == len(targets):
        return None
    if missing:
        raise ValueError(f"Cannot aggregate partially missing field {attr_name!r}.")
    return _weighted_average(values, weights)


def _weighted_utilities(
    targets: Sequence[TargetResults],
    attr_name: str,
    weights: np.ndarray,
) -> list[HeatUtility]:
    ordered_names: list[str] = []
    per_target_maps = []
    unit_by_name: dict[str, str | None] = {}
    for target in targets:
        utility_map: dict[str, tuple[float, str | None]] = {}
        for utility in getattr(target, attr_name, []) or []:
            value, unit = split_report_value(
                utility.heat_flow,
                period_idx=getattr(target, "period_idx", None),
            )
            if value is None:
                continue
            if isinstance(value, list):
                raise ValueError(
                    f"Cannot aggregate array-valued utility {utility.name!r}."
                )
            name = str(utility.name)
            if name not in ordered_names:
                ordered_names.append(name)
            preferred_unit = unit_by_name.get(name)
            if unit is not None:
                if preferred_unit is None:
                    unit_by_name[name] = unit
                    preferred_unit = unit
                elif unit != preferred_unit:
                    value = Value(value, unit).to(preferred_unit).value
            previous_value, previous_unit = utility_map.get(name, (0.0, preferred_unit))
            utility_map[name] = (previous_value + float(value), previous_unit or unit)
        per_target_maps.append(utility_map)

    utilities = []
    for name in ordered_names:
        unit = unit_by_name.get(name)
        values = []
        for utility_map in per_target_maps:
            value, value_unit = utility_map.get(name, (0.0, unit))
            if unit is None and value_unit is not None:
                unit = value_unit
            values.append(float(value))
        weighted = _weighted_average(values, weights)
        utilities.append(
            HeatUtility(
                name=name,
                heat_flow=Value(weighted, unit) if unit is not None else weighted,
            )
        )
    return utilities


def _weighted_average(values: Sequence[float], weights: np.ndarray) -> float:
    return float(np.average(np.asarray(values, dtype=float), weights=weights))


def _target_attr(target: TargetResults, path: str) -> Any:
    current: Any = target
    for part in path.split("."):
        if isinstance(current, Mapping):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
    return current


def _consensus_value(values) -> Any:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return None
    first = non_null[0]
    try:
        return first if all(value == first for value in non_null[1:]) else None
    except Exception:
        return first if all(value is first for value in non_null[1:]) else None
