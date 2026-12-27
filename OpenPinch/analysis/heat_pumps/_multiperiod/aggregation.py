"""Evaluate and aggregate one shared HPR design across prepared periods."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ....contracts.hpr import HPREvaluationMode
from ....domain.stream_collection import StreamCollection
from ....domain.value import Value
from ..common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetOutputs,
    HPRBackendResult,
    HPRPeriodCase,
    HPRThermoArtifacts,
    MultiPeriodHPRTargetInputs,
)
from ..optimisation_adapter import (
    aggregate_hpr_period_results,
    evaluate_hpr_candidate,
)


def evaluate_multiperiod_candidate(
    point: Sequence[float] | np.ndarray,
    args: MultiPeriodHPRTargetInputs,
    *,
    period_objective: Callable,
    debug: bool = False,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    """Evaluate one design vector in every period and apply shared policies."""
    if not args.period_cases:
        return HPRBackendResult.failure(reason="No period cases were prepared.")

    period_outputs: dict[str, HPRBackendResult] = {}
    idle_cases: list[HPRPeriodCase] = []
    zero_duty_failure: HPRBackendResult | None = None
    for case in args.period_cases:
        result = evaluate_hpr_candidate(
            objective=period_objective,
            point=point,
            args=case.args,
            debug=debug,
            artifact_mode=artifact_mode,
        )
        if result.failure_reason == ZERO_USEFUL_DUTY_REASON:
            # Keep evaluating: the shared design is "no heat pump" only when it
            # delivers zero useful duty in every period.
            zero_duty_failure = zero_duty_failure or result
            idle_cases.append(case)
            continue
        failure = _period_failure(case, result)
        if failure is not None:
            return failure
        period_outputs[str(case.period_id)] = result

    if zero_duty_failure is not None and not period_outputs:
        # Preserve the sentinel unwrapped so the solver can stop and report
        # the typed "no beneficial heat pump" outcome.
        return HPRBackendResult.failure(
            reason=ZERO_USEFUL_DUTY_REASON,
            Q_amb_hot=zero_duty_failure.Q_amb_hot,
            Q_amb_cold=zero_duty_failure.Q_amb_cold,
        )
    for case in idle_cases:
        # An installed heat pump can be off in a period (an off season or a
        # zero load). The final pass reports that as zero useful duty; the
        # search-mode accounting prices the period with the machine idle.
        result = evaluate_hpr_candidate(
            objective=period_objective,
            point=point,
            args=case.args,
            debug=debug,
            artifact_mode=HPREvaluationMode.SEARCH,
        )
        failure = _period_failure(case, result)
        if failure is not None:
            return failure
        period_outputs[str(case.period_id)] = _as_idle_period(result)
    # Keep the period order of the prepared cases.
    period_outputs = {
        str(case.period_id): period_outputs[str(case.period_id)]
        for case in args.period_cases
    }

    weights = np.asarray([case.weight for case in args.period_cases], dtype=float)
    weighted, shared_objective = aggregate_hpr_period_results(
        period_outputs,
        weights,
        idle_weight=args.idle_period_weight,
        # A per-kW year is its cost over its targeted duty (decided
        # 2026-12-14).
        duties=[float(case.args.Q_hpr_target) for case in args.period_cases],
    )
    selected = _with_installed_capital(
        period_outputs[str(selected_period_case(args).period_id)], weighted
    )
    return selected.with_updates(
        obj=shared_objective,
        period_outputs=period_outputs,
        weighted_output=weighted,
        design_vector=np.asarray(point, dtype=float),
        period_ids=[str(case.period_id) for case in args.period_cases],
        period_weights=[float(case.weight) for case in args.period_cases],
    )


_INSTALLED_CAPITAL_FIELDS = (
    "hpr_capital_cost",
    "hpr_annualized_capital_cost",
    "hpr_hot_utility_annualized_capital_cost",
    "hpr_refrigeration_annualized_capital_cost",
    "hpr_utility_annualized_capital_cost",
    "hpr_machine_capital_costs",
    "hpr_machine_annualized_capital_costs",
    "hpr_machine_internal_capital_costs",
)


def _with_installed_capital(
    period: HPRBackendResult, weighted: HPRBackendResult
) -> HPRBackendResult:
    """``period`` with the capital of the machine installed for every period.

    The period's operation stays its own; its capital is the shared design's
    (``weighted``, sized for the peak), and its total annualised cost is its
    operation plus that capital (review finding 19).
    """
    updates = {
        field: getattr(weighted, field)
        for field in _INSTALLED_CAPITAL_FIELDS
        if getattr(weighted, field, None) is not None
    }
    operating = period.hpr_operating_cost
    capital = updates.get("hpr_annualized_capital_cost")
    if operating is not None and capital is not None:
        total = operating + capital
        utility_capital = updates.get("hpr_utility_annualized_capital_cost")
        if utility_capital is not None:
            total = total + utility_capital
        updates["hpr_total_annualized_cost"] = total
    return period.with_updates(**updates)


def with_idle_period_utilities(
    output: HeatPumpTargetOutputs, *, operating_cost: float, emissions: float
) -> HeatPumpTargetOutputs:
    """``output``'s year with what the periods without a load, which take no
    part in the shared design, pay for their utilities (``operating_cost``,
    $/y) and emit with them (``emissions``, t/y), at their share of the
    schedule."""
    weighted = dict(output.weighted_output)
    if weighted.get("hpr_emissions") is not None:
        weighted["hpr_emissions"] = weighted["hpr_emissions"] + Value(emissions, "t/y")
    for field in ("hpr_operating_cost", "hpr_total_annualized_cost"):
        if weighted.get(field) is not None:
            weighted[field] = weighted[field] + Value(operating_cost, "$/y")
    updates = {"weighted_output": weighted}
    if output.objective == "total_annualised_cost":
        updates["obj"] = weighted["obj"] = float(output.obj) + operating_cost
    return output.model_copy(update=updates)


def _as_idle_period(result: HPRBackendResult) -> HPRBackendResult:
    """Give an idle period's search-mode result the artifacts of an off machine.

    Search mode strips artifacts, but an idle period can be the selected one
    and its result is then translated as the public target, which needs the
    HPR and ambient stream collections. A machine that is off has no streams.
    """
    return result.with_updates(
        artifacts=HPRThermoArtifacts(hpr_streams=StreamCollection()),
        amb_streams=(
            result.amb_streams if result.amb_streams is not None else StreamCollection()
        ),
    )


def _period_failure(
    case: HPRPeriodCase, result: HPRBackendResult
) -> HPRBackendResult | None:
    """Return the shared-design failure for one failed period, else ``None``."""
    if result.success and np.isfinite(float(result.obj)):
        return None
    reason = result.failure_reason or "candidate failed"
    return HPRBackendResult.failure(
        reason=f"HPR period {case.period_id!r} failed: {reason}",
        Q_amb_hot=result.Q_amb_hot,
        Q_amb_cold=result.Q_amb_cold,
    )


def selected_period_case(args: MultiPeriodHPRTargetInputs) -> HPRPeriodCase:
    """Resolve the selected solver case by stable id, then by numeric index."""
    for case in args.period_cases:
        if str(case.period_id) == str(args.selected_period_id):
            return case
    for case in args.period_cases:
        if int(case.period_idx) == int(args.selected_period_idx):
            return case
    raise ValueError(
        "Selected period is not present in the prepared multi-period HPR cases."
    )


__all__ = ["evaluate_multiperiod_candidate", "selected_period_case"]
