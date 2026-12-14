"""Execute one shared HPR design across all prepared periods."""

from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np

from ....domain.enums import HeatPumpAndRefrigerationCycle
from ..common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetOutputs,
    HPRBackendResult,
    MultiPeriodHPRTargetInputs,
)
from ..optimisation_adapter import (
    _alternative_designs,
    evaluate_hpr_candidate,
    no_design_message,
    normalise_initial_points,
    raise_hpr_targeting_error,
    reject_penalised_design,
    run_hpr_candidate_search,
    search_exhausted,
    translate_hpr_output,
    translate_hpr_result,
)
from ..performance_maps.targeting import preflight_tespy_hpr_targeting
from .aggregation import evaluate_multiperiod_candidate, selected_period_case
from .carnot import design_and_operate_carnot
from .design_and_operate import design_and_operate
from .preparation import period_case_by_id
from .setup import get_multiperiod_hpr_optimisation_setup, multiperiod_idle_point
from .state import _PreparedHPRPeriodCase

# Carnot cycles have no components: their machine is each level's duty and
# the work (``carnot.py``).
_CARNOT_CYCLES = frozenset(
    {
        HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        HeatPumpAndRefrigerationCycle.ParallelCarnot.value,
    }
)


def _setup_over_periods(solver_cases):
    """Starts and bounds of the shared design built from every period, so
    the design does not depend on the period reported (review finding 8).

    Each period's setup gives its warm starts; they are joined, the largest
    heat pump duty's first (the first period on a tie), and the bounds are
    the box that holds every period's. The objective and whether the design
    is operated per period do not depend on the period.
    """
    ordered = [
        case
        for _index, case in sorted(
            enumerate(solver_cases),
            key=lambda item: (-float(item[1].args.Q_hpr_target), item[0]),
        )
    ]
    # The first setup preflights every period's fluids and state; the
    # others would repeat it for every period (N squared checks).
    setups = [
        get_multiperiod_hpr_optimisation_setup(
            solver_cases, selected_case=case, preflight=index == 0
        )
        for index, case in enumerate(ordered)
    ]
    starts: list[tuple[float, ...]] = []
    own: dict[str, list[tuple[float, ...]]] = {}
    for case, (initial_points, *_rest) in zip(ordered, setups, strict=True):
        own[str(case.period_id)] = normalise_initial_points(initial_points)
        for point in own[str(case.period_id)]:
            if point not in starts:
                starts.append(point)
    boxes = np.asarray([np.asarray(bounds, dtype=float) for _x, bounds, *_ in setups])
    bounds = [
        (float(lower), float(upper))
        for lower, upper in zip(boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0))
    ]
    _x0, _bounds, period_objective, operated = setups[0]
    joined = np.asarray(starts) if starts else None
    return joined, bounds, period_objective, operated, own


def get_multiperiod_hpr_targets(
    *,
    period_cases: list[_PreparedHPRPeriodCase],
    selected_period_id: str,
    selected_period_idx: int,
    idle_period_weight: float = 0.0,
) -> HeatPumpTargetOutputs:
    """Solve a shared HPR design and project it into the output contract.

    ``idle_period_weight`` is the weight of the periods left out for having no
    HPR load; it still counts in the weighted operation.
    """
    solver_cases = [case.solver_case for case in period_cases]
    selected_case = period_case_by_id(period_cases, selected_period_id).solver_case
    args = MultiPeriodHPRTargetInputs(
        search_budget=selected_case.args.search_budget,
        period_cases=solver_cases,
        idle_period_weight=idle_period_weight,
        selected_period_id=selected_period_id,
        selected_period_idx=selected_period_idx,
        hpr_type=selected_case.args.hpr_type,
        max_multi_start=selected_case.args.max_multi_start,
        search_seed=selected_case.args.search_seed,
        bb_minimiser=selected_case.args.bb_minimiser,
        simulation_backend=selected_case.args.simulation_backend,
        debug=selected_case.args.debug,
    )
    if args.simulation_backend == "tespy":
        preflight_tespy_hpr_targeting(args)
    if (
        getattr(selected_case.args, "carnot_objective_enabled", False)
        and args.hpr_type not in _CARNOT_CYCLES
    ):
        # The year is priced on the installed machine's capital, which the
        # Carnot objective leaves out.
        raise ValueError(
            "HPR_CARNOT_OBJECTIVE_ENABLED scores single-period vapour "
            "compression targets only; a shared multi-period design is priced "
            "on its installed capital."
        )
    if (
        getattr(selected_case.args, "objective", "auto") == "operating_cost"
        and args.hpr_type not in _CARNOT_CYCLES
    ):
        # The year is priced on the installed machine's capital, which the
        # operating cost leaves out.
        raise ValueError(
            "HPR_OBJECTIVE 'operating_cost' scores single-period vapour "
            "compression targets only; a shared multi-period design is priced "
            "on its installed capital."
        )
    initial_points, bounds, period_objective, operated, own_starts = (
        _setup_over_periods(solver_cases)
    )
    if operated:
        # One installed machine, operated per period: sized component by
        # component (vapour compression) or level by level (Carnot).
        result = solve_design_and_operate(
            f_obj=period_objective,
            x0_ls=initial_points,
            bnds=bounds,
            args=args,
            idle_point=multiperiod_idle_point(args.hpr_type),
            period_starts=own_starts,
            designer=(
                design_and_operate_carnot
                if args.hpr_type in _CARNOT_CYCLES
                else design_and_operate
            ),
        )
    else:
        result = solve_hpr_multiperiod_placement(
            f_obj=period_objective, x0_ls=initial_points, bnds=bounds, args=args
        )
    return translate_hpr_output(result)


def solve_design_and_operate(
    f_obj: Callable,
    x0_ls: list | np.ndarray | float | None,
    bnds: list,
    args: MultiPeriodHPRTargetInputs,
    idle_point: Callable | None = None,
    period_starts: dict | None = None,
    designer: Callable = design_and_operate,
) -> HPRBackendResult:
    """Design one installed machine for every period and operate it in each
    (``designer``: ``design_and_operate``, or ``design_and_operate_carnot``
    for a Carnot cycle), checked and translated as a shared design.
    ``period_starts`` holds each period's own warm starts, by period id."""
    result = reject_penalised_periods(
        designer(
            f_obj=f_obj,
            x0_ls=x0_ls,
            bnds=bnds,
            args=args,
            idle_point=idle_point,
            period_starts=period_starts,
        ),
        args,
    )
    if result.success and np.isfinite(float(result.obj)):
        return translate_hpr_result(
            result, ambient_args=selected_period_case(args).args
        )
    failures = [(0, result)]
    raise_hpr_targeting_error(
        args=args,
        message=no_design_message(args, failures, multiperiod=True),
        failures=failures,
        evaluated_count=1,
        warm_start_evaluated=bool(normalise_initial_points(x0_ls)),
    )


def solve_hpr_multiperiod_placement(
    f_obj: Callable,
    x0_ls: list | np.ndarray | float | None,
    bnds: list,
    args: MultiPeriodHPRTargetInputs,
) -> HPRBackendResult:
    """Optimise one shared HPR vector against every prepared period case."""
    objective = partial(evaluate_multiperiod_candidate, period_objective=f_obj)
    candidates = run_hpr_candidate_search(
        objective=objective,
        initial_points=x0_ls,
        bounds=bnds,
        args=args,
    )
    if not candidates:
        raise_hpr_targeting_error(
            args=args,
            message=(
                "Multi-period heat pump and refrigeration targeting "
                f"({args.hpr_type}) failed to return any local minima."
            ),
            failures=(),
            evaluated_count=0,
            warm_start_evaluated=bool(normalise_initial_points(x0_ls)),
            search_diagnostics=getattr(candidates, "diagnostics", None),
        )

    selected_case = selected_period_case(args)
    failures: list[tuple[int, HPRBackendResult]] = []
    for candidate in candidates:
        result = reject_penalised_periods(
            evaluate_hpr_candidate(
                objective=objective,
                point=candidate.point,
                args=args,
            ),
            args,
        )
        if result.success and np.isfinite(float(result.obj)):
            result = result.with_updates(
                alternatives=_alternative_designs(
                    objective,
                    args,
                    result,
                    getattr(candidates, "designs", ()),
                    reject=reject_penalised_periods,
                ),
                search_budget_exhausted=search_exhausted(candidates),
            )
            return translate_hpr_result(result, ambient_args=selected_case.args)
        failures.append((len(failures), result))
        if result.failure_reason == ZERO_USEFUL_DUTY_REASON:
            # Candidates are ranked by shared objective: the best valid design
            # is no heat pump in any period, so a worse heat pump is no target.
            break

    raise_hpr_targeting_error(
        args=args,
        message=no_design_message(args, failures, multiperiod=True),
        failures=failures,
        evaluated_count=len(candidates),
        warm_start_evaluated=bool(normalise_initial_points(x0_ls)),
        search_diagnostics=getattr(candidates, "diagnostics", None),
    )


def reject_penalised_periods(
    result: HPRBackendResult,
    args: MultiPeriodHPRTargetInputs,
) -> HPRBackendResult:
    """Return a failure for a shared design still penalised in any period.

    Each period is judged on its own result and inputs, so a penalty in a
    lightly weighted period is not diluted by the others, and the failure
    reports that period's own duties. A period the machine is off in is no
    failure unless it is off in all of them.
    """
    if not result.success:
        return result
    outputs = result.period_outputs or {}
    idle, running = None, 0
    for case in args.period_cases:
        period = outputs.get(str(case.period_id))
        if period is None:
            continue
        checked = reject_penalised_design(period, case.args)
        if checked.success:
            running += 1
        elif checked.failure_reason == ZERO_USEFUL_DUTY_REASON:
            # A machine off in this period (a Carnot design that serves no
            # duty there): no heat pump only if it is off in every period.
            idle = checked
        else:
            return checked
    return idle if idle is not None and not running else result


__all__ = [
    "get_multiperiod_hpr_targets",
    "reject_penalised_periods",
    "solve_hpr_multiperiod_placement",
]
