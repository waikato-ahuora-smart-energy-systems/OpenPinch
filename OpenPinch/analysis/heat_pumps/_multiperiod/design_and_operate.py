"""Design a shared heat pump once and operate it in each period.

Design-and-operate for shared multiperiod designs (review finding 19,
decided 2026-11-28). The installed machine starts as each period solved
alone, each component at its peak, which every period's own operation
fits. Each period then runs that machine at its cheapest operation within
its sizes (``operate_installed_machine``). The sizes are then searched from
that machine and from each period's own, and the cheapest year is kept
(decided 2026-12-25).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from ....contracts.hpr import HPREvaluationMode
from ....domain.value import Value
from ..common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetInputs,
    HPRBackendResult,
    MultiPeriodHPRTargetInputs,
)
from ..common.capital import (
    MachineComponents,
    installed_capital,
    installed_machine,
    internal_capital,
)
from ..common.shared import no_heat_pump_operating_cost
from ..optimisation_adapter import (
    aggregate_hpr_period_results,
    evaluate_hpr_candidate,
    search_exhausted,
)
from .aggregation import _as_idle_period, _with_installed_capital, selected_period_case
from .carnot import _running_cost, cheaper_of
from .operation import _PER_KW_OBJECTIVES, operate_installed_machine
from .setup import period_design_search
from .size_search import search_sizes, trial_args
from .stage_fluids import keep_stage_fluids, machine_fluids

__all__ = ["design_and_operate"]


def design_and_operate(
    *,
    f_obj: Callable,
    x0_ls: Sequence[float] | np.ndarray | None,
    bnds: Sequence[Sequence[float]],
    args: MultiPeriodHPRTargetInputs,
    idle_point: Callable | None = None,
    period_starts: dict | None = None,
    same_duty_point: Callable | None = None,
) -> HPRBackendResult:
    """Return the selected period's result of the designed and operated machine.

    ``period_outputs`` hold each period's operation and ``weighted_output``
    the year's figures with the installed machine's capital. ``idle_point``
    (``x, args -> x``) turns a period's own design into the machine off;
    without it the machine off is the cycle at its lower bounds.
    """
    cases = args.period_cases

    def solve_alone(case):
        # Each period's own design search starts from its own warm starts, then
        # the others': on a tight budget the joined list, largest duty first,
        # could leave a smaller period no evaluations for its own.
        return _solve_alone(
            f_obj,
            _own_first((period_starts or {}).get(str(case.period_id)), x0_ls),
            bnds,
            case.args,
        )

    def design_from(alone):
        return _design_from(
            alone,
            f_obj=f_obj,
            x0_ls=x0_ls,
            bnds=bnds,
            args=args,
            idle_point=idle_point,
            same_duty_point=same_duty_point,
        )

    own = [solve_alone(case) for case in cases]
    designs = {}
    # One machine for each list of stage fluids the periods choose alone. The
    # largest period comes first, so it names the fluid of a stage that no
    # period runs: the machine is sized at its peak.
    by_load = sorted(
        range(len(cases)), key=lambda i: cases[i].args.Q_hpr_target, reverse=True
    )
    for fluids in machine_fluids([own[i] for i in by_load]):
        keep_stage_fluids(cases, fluids)
        designs[fluids] = design_from(
            [
                solve_alone(case)
                if result.success and tuple(result.refrigerants or ()) != fluids
                else (point, result)
                for case, (point, result) in zip(cases, own, strict=True)
            ]
        )
    if not designs:
        return design_from(own)
    # The first of equals, and a failure only when every machine is one.
    fluids = min(
        designs, key=lambda key: (not designs[key].success, float(designs[key].obj))
    )
    keep_stage_fluids(cases, fluids)
    return designs[fluids]


def _no_machine(searched: Iterable[HPRBackendResult]) -> HPRBackendResult:
    """No heat pump for the year, saying whether any of the ``searched``
    periods stopped at its evaluation budget: a design may lie beyond it."""
    return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON).with_updates(
        search_budget_exhausted=any(
            result.search_budget_exhausted for result in searched
        )
    )


def _design_from(
    alone: Sequence[tuple[np.ndarray, HPRBackendResult]],
    *,
    f_obj: Callable,
    x0_ls: Sequence[float] | np.ndarray | None,
    bnds: Sequence[Sequence[float]],
    args: MultiPeriodHPRTargetInputs,
    idle_point: Callable | None,
    same_duty_point: Callable | None,
) -> HPRBackendResult:
    """The machine that every period's design ``alone`` fits, resized and
    operated in each period (``design_and_operate``)."""
    cases = args.period_cases
    weights = np.asarray([case.weight for case in cases], dtype=float)
    # Periods whose own best is no heat pump size nothing.
    sized = [
        result.hpr_machine_components
        for _, result in alone
        if result.success and result.hpr_machine_components
    ]
    if not sized:
        return _no_machine(result for _, result in alone)
    capital_budget = getattr(cases[0].args, "capital_budget", None)
    peak = _within_budget(
        tuple(installed_machine(periods) for periods in zip(*sized)), capital_budget
    )
    points = [point for point, _ in alone]
    starts = [
        _starts(index, points, x0_ls, _carried(index, points, cases, same_duty_point))
        for index in range(len(cases))
    ]
    off = [
        _off_point(point, bnds, case.args, idle_point)
        for point, case in zip(points, cases, strict=True)
    ]
    # Priced once: no size changes what a period costs with the machine off.
    idle = [
        _idle(f_obj, point, case.args) for case, point in zip(cases, off, strict=True)
    ]
    own = [result for _, result in alone]
    # A per-kW objective (decided 2026-12-14): the year is summed over the
    # periods' targeted duties and leaves capital out.
    per_kw = getattr(cases[0].args, "objective", "auto") in _PER_KW_OBJECTIVES
    duties = [float(case.args.Q_hpr_target) for case in cases]
    # Payback: each period's operating cost with no heat pump, which its
    # saving is measured against.
    payback = getattr(cases[0].args, "objective", "auto") == "payback"
    baselines = [
        float(no_heat_pump_operating_cost(case.args).to("$/y").value)
        for case in cases
        if payback
    ]

    def year(machines, trial: bool = False):
        """Every period run on ``machines``, or idle where no operation fits
        or running costs more, and the year priced on the machines installed."""
        operated = [
            operate_installed_machine(
                machines,
                objective=f_obj,
                initial_points=starts[index],
                bounds=bnds,
                # A trial re-operates with a small search (row 10.6).
                args=trial_args(case.args) if trial else case.args,
            )
            for index, case in enumerate(cases)
        ]
        outputs = {
            str(case.period_id): _or_idle(operation, stopped, case.args)
            for case, operation, stopped in zip(cases, operated, idle, strict=True)
        }
        weighted, objective = aggregate_hpr_period_results(
            outputs, weights, idle_weight=args.idle_period_weight
        )
        weighted, priced = _priced_on(machines, weighted, objective, own)
        if per_kw or not _costed(outputs.values()):
            # Ranked as a Carnot year is: the year's cost over its targeted
            # duty, with no capital; the installed capital is still reported.
            objective = _per_kw_year(outputs.values(), weights, duties)
            weighted = weighted.with_updates(obj=objective)
        elif payback:
            # The installed machine's capital over the year's saving; a period
            # that cannot run it leaves its fixed load unserved, so the year
            # does not pay back (Codex review of #765).
            objective = (
                _payback_year(
                    weighted,
                    outputs.values(),
                    weights,
                    baselines,
                    args.idle_period_weight,
                )
                if all(operation.success for operation in operated)
                else float("inf")
            )
            weighted = weighted.with_updates(obj=objective)
        else:
            objective = priced
        return operated, outputs, weighted, objective

    def resized_from(start):
        """The cheapest year found resizing from the machines ``start`` (row
        10.6), with its machines; ``None`` where no period can run them."""
        first = year(start)
        if not any(operation.success for operation in first[0]):
            return None
        tried = {}

        def resized_year(multipliers):
            resized = _scaled(start, multipliers)
            if capital_budget is not None and sum(
                installed_capital(machine) for machine in resized
            ) > float(capital_budget) * (1.0 + 1e-6):
                # The search may grow sizes past the budget (Codex review of
                # #764).
                return float("inf")
            result = year(resized, trial=True)
            if not any(operation.success for operation in result[0]):
                # A machine no period can run is no heat pump.
                return float("inf")
            tried[multipliers] = result
            return result[3]

        if budget > 0:
            multipliers, _ = search_sizes(
                resized_year, _size_count(start), start_cost=first[3], budget=budget
            )
            if multipliers in tried:
                return _scaled(start, multipliers), *tried[multipliers]
        return start, *first

    # The peak machine can be far from the cheapest: a search from there found
    # no heat pump on the crude preheat train, and one from its base period's
    # own machine a year 7 % cheaper than none (VC+MVR). So the sizes are
    # searched from each period's own machine too; the peak is first of equals.
    budget = int(getattr(cases[0].args, "size_search_evaluations", 0) or 0)
    from_machines = [peak]
    for machines in sized if budget > 0 else ():
        machines = _within_budget(tuple(machines), capital_budget)
        if machines not in from_machines:
            from_machines.append(machines)
    years = [found for start in from_machines if (found := resized_from(start))]
    if not years:
        # A machine no period can run is no heat pump.
        return _no_machine(result for _, result in alone)
    machines, operated, outputs, weighted, objective = min(
        years, key=lambda found: float(found[4])
    )
    _, without = aggregate_hpr_period_results(
        {str(case.period_id): stopped for case, stopped in zip(cases, idle)},
        weights,
        idle_weight=args.idle_period_weight,
    )
    if per_kw or not _costed(outputs.values()):
        # On the year's own basis: its cost over its targeted duty.
        without = _per_kw_year(idle, weights, duties)
    elif payback:
        # No machine never pays back; a year with no saving is infinite.
        without = float("inf")
    if objective >= without:
        # The year costs no less with the machine than without one.
        return _no_machine([*(result for _, result in alone), *operated])
    # One machine is installed for the year, so every period's row carries
    # its capital (answer 5 of 2026-12-17); each runs its own operation.
    outputs = {
        period: _with_installed_capital(output, weighted)
        for period, output in outputs.items()
    }
    selected = outputs[str(selected_period_case(args).period_id)]
    return selected.with_updates(
        obj=objective,
        period_outputs=outputs,
        weighted_output=weighted,
        design_vector=np.asarray(
            [
                size
                for machine in machines
                for size in (
                    *(
                        value
                        for compressor in machine.compressors
                        for value in (compressor.volume_flow, compressor.shaft_power)
                    ),
                    *machine.exchanger_areas,
                )
            ],
            dtype=float,
        ),
        period_ids=[str(case.period_id) for case in cases],
        period_weights=[float(case.weight) for case in cases],
        # Any period's design or operation search stopped at its budget.
        search_budget_exhausted=any(
            result.search_budget_exhausted
            for result in [*(result for _, result in alone), *operated]
        ),
    )


def _within_budget(
    machines: tuple[MachineComponents, ...], budget: float | None
) -> tuple[MachineComponents, ...]:
    """``machines``, every size scaled down alike until their installed
    capital is within ``budget`` (HPR_CAPITAL_BUDGET, $); as they are when
    already within it or with no budget."""
    if budget is None or sum(installed_capital(m) for m in machines) <= budget:
        return machines
    count = _size_count(machines)
    low, high = 0.0, 1.0
    # Capital rises with every size, so bisect on one factor for them all.
    for _ in range(60):
        middle = 0.5 * (low + high)
        scaled = _scaled(machines, [middle] * count)
        if sum(installed_capital(m) for m in scaled) <= budget:
            low = middle
        else:
            high = middle
    return _scaled(machines, [low] * count)


def _payback_year(
    weighted: HPRBackendResult,
    results,
    weights: np.ndarray,
    baselines: Sequence[float],
    idle_weight: float,
) -> float:
    """The simple payback of a shared machine, in years: its installed
    capital (``weighted``) over the year's saving, each period's saving on
    its operating cost with no heat pump at its weight (periods with no load
    save nothing), less its $/y penalty, so load left unserved is no saving;
    infinite when the year saves nothing."""
    weights = np.asarray(weights, dtype=float)
    savings = np.asarray(baselines, dtype=float) - np.asarray(
        [
            float(result.hpr_operating_cost.to("$/y").value)
            + float(result.feasibility_penalty)
            for result in results
        ]
    )
    saving = float(np.sum(weights * savings) / (np.sum(weights) + float(idle_weight)))
    if saving <= 0.0:
        return float("inf")
    return float(weighted.hpr_capital_cost.to("$").value) / saving


def _costed(results) -> bool:
    """Whether any of ``results`` carries a cost breakdown; a year without
    one is scored per kW, as the shared-vector path scores it (gap 14)."""
    return any(
        result.hpr_operating_cost is not None
        or result.hpr_annualized_capital_cost is not None
        for result in results
    )


def _per_kw_year(results, weights: np.ndarray, duties: Sequence[float]) -> float:
    """The year of a per-kW objective: each period's objective times its
    targeted duty, at its weight, over the weighted targeted duty."""
    duty = np.asarray(duties, dtype=float) * np.asarray(weights, dtype=float)
    objectives = np.asarray([float(result.obj) for result in results])
    return float(np.sum(objectives * duty) / np.sum(duty))


def _size_count(machines: Sequence[MachineComponents]) -> int:
    """The installed machines' sizes: each compressor's volume flow and shaft
    power, then each exchanger's area, machine by machine."""
    return sum(
        2 * len(machine.compressors) + len(machine.exchanger_areas)
        for machine in machines
    )


def _scaled(
    machines: Sequence[MachineComponents], multipliers
) -> tuple[MachineComponents, ...]:
    """``machines`` with each size times its multiplier, in ``_size_count``'s
    order; a compressor's design pressure ratio is kept."""
    factors = iter(multipliers)
    scaled = []
    for machine in machines:
        compressors = tuple(
            dataclasses.replace(
                compressor,
                volume_flow=compressor.volume_flow * next(factors),
                shaft_power=compressor.shaft_power * next(factors),
            )
            for compressor in machine.compressors
        )
        areas = tuple(area * next(factors) for area in machine.exchanger_areas)
        scaled.append(MachineComponents(compressors=compressors, exchanger_areas=areas))
    return tuple(scaled)


def _priced_on(
    machines: Sequence[MachineComponents],
    weighted: HPRBackendResult,
    objective: float,
    alone: Sequence[HPRBackendResult],
) -> tuple[HPRBackendResult, float]:
    """The year's figures with the capital of the machines installed.

    The aggregation sizes each component for the most any period used; the
    year pays for what is installed, which can be more. Each machine is
    annualised at its periods' own ratio of annualised to installed capital.
    """
    capital = [installed_capital(machine) for machine in machines]
    annualized = [
        cost * _annualising_ratio(alone, index) for index, cost in enumerate(capital)
    ]
    before = weighted.hpr_annualized_capital_cost
    added = sum(annualized) - (0.0 if before is None else float(before.to("$/y").value))
    total = weighted.hpr_total_annualized_cost
    return (
        weighted.with_updates(
            hpr_machine_components=tuple(machines),
            hpr_machine_capital_costs=tuple(capital),
            hpr_machine_annualized_capital_costs=tuple(annualized),
            # Without the process and air exchangers, which a network prices:
            # what a network records the installed machine at (Codex review
            # of #804).
            hpr_machine_internal_capital_costs=tuple(
                internal_capital(machine) for machine in machines
            ),
            hpr_capital_cost=Value(sum(capital), "$"),
            hpr_annualized_capital_cost=Value(sum(annualized), "$/y"),
            hpr_total_annualized_cost=(
                None if total is None else total + Value(added, "$/y")
            ),
            obj=objective + added,
        ),
        objective + added,
    )


def _annualising_ratio(results: Sequence[HPRBackendResult], index: int) -> float:
    """A machine's annualised over installed capital, from its periods."""
    return next(
        (
            result.hpr_machine_annualized_capital_costs[index]
            / result.hpr_machine_capital_costs[index]
            for result in results
            if result.hpr_machine_capital_costs
            and result.hpr_machine_annualized_capital_costs
            and result.hpr_machine_capital_costs[index] > 0.0
        ),
        0.0,
    )


def _off_point(
    own: np.ndarray, bnds, args: HeatPumpTargetInputs, idle_point: Callable | None
) -> np.ndarray:
    """The point at which a period's machine is off: its own design with no
    duty (``idle_point``), else the cycle at its lower bounds."""
    if idle_point is not None:
        return idle_point(own, args)
    return np.asarray(bnds, dtype=float)[:, 0]


def _or_idle(
    operated: HPRBackendResult, idle: HPRBackendResult, args: HeatPumpTargetInputs
) -> HPRBackendResult:
    """A period's operation, or the machine off there (``idle``) when none
    fits or when running costs more than standing still (``cheaper_of``).

    The installed capital is sunk, so a costed period is compared on its
    operating cost and its $/y penalty: a fixed load left unserved is never
    cheap. Under payback every period serves its fixed load, so a machine
    that can run there does.
    """
    objective = getattr(args, "objective", "auto")
    if objective == "payback":
        return operated if operated.success else idle
    if objective in _PER_KW_OBJECTIVES or not _costed((operated, idle)):
        return cheaper_of(operated, idle)
    return cheaper_of(operated, idle, _running_cost)


def _idle(f_obj, off: np.ndarray, args: HeatPumpTargetInputs) -> HPRBackendResult:
    """A period with the machine off (the cycle at ``off``, which carries no
    duty), priced as an idle period on its utilities. Under payback, which
    scores a machine that saves nothing as no target, it is priced on its
    costs with its load still fixed."""
    if getattr(args, "objective", "auto") == "payback":
        args = args.model_copy(
            update={"objective": "total_annualised_cost", "enforce_heating_duty": True}
        )
    idle = evaluate_hpr_candidate(
        objective=f_obj,
        point=off,
        args=args,
        artifact_mode=HPREvaluationMode.SEARCH,
    )
    return _as_idle_period(idle)


def _solve_alone(
    f_obj, x0_ls, bnds, args: HeatPumpTargetInputs
) -> tuple[np.ndarray, HPRBackendResult]:
    """One period's own best design and its point; the result says whether
    its search stopped at the evaluation budget."""
    candidates = period_design_search(args.hpr_type)(
        objective=f_obj, initial_points=x0_ls, bounds=bnds, args=args
    )
    if not candidates:
        # As one period's own target: a failure, not the minimum of nothing.
        return np.asarray(bnds, dtype=float)[:, 0], HPRBackendResult.failure(
            reason="The period's own design search returned no candidate."
        )
    best = min(candidates, key=lambda candidate: candidate.objective)
    point = np.asarray(best.point, dtype=float)
    result = evaluate_hpr_candidate(objective=f_obj, point=point, args=args)
    return point, result.with_updates(
        search_budget_exhausted=search_exhausted(candidates)
    )


def _own_first(own, joined):
    """``own`` starts, then the rest of ``joined``; ``joined`` alone without
    ``own``."""
    if not own:
        return joined
    rows = [tuple(float(v) for v in point) for point in own]
    if joined is not None:
        for point in np.atleast_2d(np.asarray(joined, dtype=float)):
            row = tuple(float(v) for v in point)
            if row not in rows:
                rows.append(row)
    return np.asarray(rows, dtype=float)


def _carried(
    index: int, points: Sequence[np.ndarray], cases, same_duty_point: Callable | None
) -> list[np.ndarray | None] | None:
    """Each other period's design carried into period ``index`` at the
    duties it serves in its own period (``same_duty_point``), by period;
    ``None`` without ``same_duty_point``."""
    if same_duty_point is None:
        return None
    return [
        None
        if other == index
        else same_duty_point(point, cases[other].args, cases[index].args)
        for other, point in enumerate(points)
    ]


def _starts(
    index: int,
    points: Sequence[np.ndarray],
    x0_ls,
    carried: Sequence[np.ndarray | None] | None = None,
) -> np.ndarray:
    """A period's operation starts from its own design, then each other
    period's design: first carried at the duties it serves in its own period
    (``carried``, which runs its compressors as installed where the periods'
    levels match), then as its duty fractions read here; then the warm
    starts.

    A design holds each stage's duty as a fraction of the duty its period
    has available there, so another period's design read here as it is
    serves this period's share of it, which is more than installed where
    this period has more heat to serve (the two-period VC retrofit's peak
    served 734 of its 1500 kW).
    """
    rows = [np.atleast_2d(points[index])]
    for other, point in enumerate(points):
        if other == index:
            continue
        if carried is not None:
            rows.append(np.atleast_2d(carried[other]))
        rows.append(np.atleast_2d(point))
    if x0_ls is not None:
        rows.append(np.atleast_2d(np.asarray(x0_ls, dtype=float)))
    return np.vstack(rows)
