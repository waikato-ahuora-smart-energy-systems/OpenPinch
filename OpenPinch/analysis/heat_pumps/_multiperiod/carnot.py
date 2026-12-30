"""Design a shared Carnot heat pump once and operate it in each period.

A Carnot target has no components to size, so its machine is each level's
duty and its work, run in each period within those sizes, each level between
``HPR_TURNDOWN_DUTY`` of its size and its size, or idle (review finding 34,
decided 2026-12-08, row 10.5). It is first sized twice, at the peak any
period's own design needs and as the middle period's own (``medoid_machine``),
and each is then improved period by period on the year's cost, the sizes
following the operations (decided 2026-12-25). It replaces the shared vector,
which tied the periods to one design: 289.3 against 275.8 kW of weighted work
on the crude preheat train (1x1).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import wraps

import numpy as np

from ...economics import simple_payback
from ..common.bundles import (
    LONGEST_PAYBACK,
    HeatPumpTargetInputs,
    HPRBackendResult,
    MultiPeriodHPRTargetInputs,
)
from ..common.capital import MachineComponents, installed_capital, installed_machine
from ..common.shared import hpr_penalty_cost_scale, no_heat_pump_operating_cost
from ..optimisation_adapter import (
    _peak_utility_capital,
    aggregate_hpr_period_results,
    evaluate_hpr_candidate,
    reject_penalised_design,
    run_hpr_candidate_search,
)
from .aggregation import _with_installed_capital, selected_period_case
from .operation import operate_within
from .size_search import DESCENT_EVALUATIONS, descend_periods, trial_args

__all__ = [
    "CARNOT_DOES_NOT_FIT_REASON",
    "CarnotMachine",
    "carnot_shortfall",
    "cheaper_of",
    "installed_carnot_machine",
    "design_and_operate_carnot",
    "medoid_machine",
    "operate_installed_carnot",
    "runs_a_machine",
]

CARNOT_DOES_NOT_FIT_REASON = (
    "No operation of the installed Carnot heat pump found in this period fits "
    "its levels' duties and work, and its levels' turndown."
)


@dataclass(frozen=True)
class CarnotMachine:
    """A Carnot machine's installed sizes (kW): each condenser and
    evaporator level's duty, and its work. ``components`` price it where
    its capital counts: its motor and its exchangers' areas."""

    condenser_duties: tuple[float, ...]
    evaporator_duties: tuple[float, ...]
    work: float
    components: MachineComponents | None = None


def installed_carnot_machine(results: Sequence[HPRBackendResult]) -> CarnotMachine:
    """The machine every successful period's own design fits: each level at
    its peak duty over those periods, and the peak work. Where every such
    design is priced, its components are the motor at the peak work and
    each exchanger at its peak area (``installed_machine``)."""
    sized = [result for result in results if result.success]
    priced = [result.hpr_machine_components for result in sized]
    return CarnotMachine(
        condenser_duties=_peaks(_levels(result, "cond") for result in sized),
        evaporator_duties=_peaks(_levels(result, "evap") for result in sized),
        # A design that recovers heat at no work, or gives work at a negative
        # lift, installs no compressor work.
        work=max((max(float(result.w_net), 0.0) for result in sized), default=0.0),
        components=(
            installed_machine([machines[0] for machines in priced])
            if priced and all(priced)
            else None
        ),
    )


def medoid_machine(
    machines: Sequence[CarnotMachine], weights: Sequence[float]
) -> CarnotMachine:
    """The machine whose sizes, each in shares of its largest, lie nearest to
    the others' at their ``weights`` (Euclidean; the first of equals)."""
    sizes = np.array(
        [
            [*machine.condenser_duties, *machine.evaporator_duties, machine.work]
            for machine in machines
        ],
        dtype=float,
    )
    largest = np.max(sizes, axis=0)
    shares = sizes / np.where(largest > 0.0, largest, 1.0)
    distances = np.linalg.norm(shares[:, None, :] - shares[None, :, :], axis=2)
    return machines[int(np.argmin(distances @ np.asarray(weights, dtype=float)))]


def cheaper_of(
    operated: HPRBackendResult,
    idle: HPRBackendResult,
    cost: Callable[[HPRBackendResult], float] = lambda result: float(result.obj),
) -> HPRBackendResult:
    """A period's operation of the machine where it succeeded and costs
    less than the period idle, else the period idle. An operation that fits
    but costs more than leaving the machine off was kept because it
    succeeded, and only the whole year was compared with every period idle,
    so one period's saving could hide another's loss (Codex review of
    #710). ``cost`` is the period's objective, or its operating cost where
    the installed capital is sunk."""
    if operated.success and cost(operated) < cost(idle):
        return operated
    return idle


def _running_cost(result: HPRBackendResult) -> float:
    """A period's operating cost and its $/y penalty: its objective once the
    machine's capital is installed and sunk."""
    return float(result.hpr_operating_cost.to("$/y").value) + float(
        result.feasibility_penalty
    )


# HPR_OBJECTIVE values that price a shared machine's installed capital.
_PRICED_OBJECTIVES = frozenset({"total_annualised_cost", "payback"})

# A descent ranks a year on its cost, plus this many times its scale (the
# year with no heat pump) for each reason its machine cannot be run so,
_UNWORKABLE = 1e3
# and guides a period's search with this many times the scale per unit of the
# gap (``carnot_shortfall``) its operation leaves, at most this when it fits.
_GAP_PENALTY = 10.0
_FIT_TOLERANCE = 1e-6
# The scale of a payback's descent: ``LONGEST_PAYBACK`` years, or none, is no
# payback.
_PAYBACK_SCALE = 1e2


def runs_a_machine(result: HPRBackendResult) -> bool:
    """Whether a period's design runs a machine: it succeeds and serves
    duty. Not whether it draws work: a parallel Carnot cycle recovers heat
    at no net work, and a Carnot cycle at a negative lift gives work (Codex
    review of #710)."""
    return bool(result.success) and any(
        float(np.sum(np.atleast_1d(np.asarray(duty, dtype=float)))) > 0.0
        for duty in (_levels(result, "cond"), _levels(result, "evap"))
    )


def _size_count(machine: CarnotMachine) -> int:
    """A Carnot machine's sizes: each level's duty, and the work."""
    return len(machine.condenser_duties) + len(machine.evaporator_duties) + 1


def _scaled(machine: CarnotMachine, multipliers) -> CarnotMachine:
    """``machine`` with each size times its multiplier (condenser levels,
    evaporator levels, then the work). Its motor follows the work, and the
    condenser and air cooler areas (the evaporator and air heater areas)
    follow the condenser (evaporator) levels' summed duty."""
    n_cond = len(machine.condenser_duties)
    n_evap = len(machine.evaporator_duties)
    condensers = tuple(
        duty * m for duty, m in zip(machine.condenser_duties, multipliers)
    )
    evaporators = tuple(
        duty * m for duty, m in zip(machine.evaporator_duties, multipliers[n_cond:])
    )
    work_multiplier = multipliers[n_cond + n_evap]
    components = machine.components
    if components is not None:
        sides = (
            _ratio(condensers, machine.condenser_duties),
            _ratio(evaporators, machine.evaporator_duties),
        )
        components = MachineComponents(
            compressors=tuple(
                dataclasses.replace(
                    compressor, shaft_power=compressor.shaft_power * work_multiplier
                )
                for compressor in components.compressors
            ),
            # Condenser, evaporator, air cooler, air heater.
            exchanger_areas=tuple(
                area * sides[index % 2]
                for index, area in enumerate(components.exchanger_areas)
            ),
        )
    return CarnotMachine(
        condenser_duties=condensers,
        evaporator_duties=evaporators,
        work=machine.work * work_multiplier,
        components=components,
    )


def _within_budget(machine: CarnotMachine, budget: float | None) -> CarnotMachine:
    """``machine``, every size scaled down alike until its installed capital
    is within ``budget`` (HPR_CAPITAL_BUDGET, $); as it is when already
    within it, with no budget, or when it is not priced."""
    if (
        budget is None
        or machine.components is None
        or installed_capital(machine.components) <= budget
    ):
        return machine
    count = _size_count(machine)
    low, high = 0.0, 1.0
    # Capital rises with every size, so bisect on one factor for them all.
    for _ in range(60):
        middle = 0.5 * (low + high)
        if installed_capital(_scaled(machine, [middle] * count).components) <= budget:
            low = middle
        else:
            high = middle
    return _scaled(machine, [low] * count)


def _ratio(resized: Sequence[float], installed: Sequence[float]) -> float:
    """A side's resized summed duty over its installed one (1 for none)."""
    total = float(sum(installed))
    return float(sum(resized)) / total if total > 0.0 else 1.0


def _levels(result: HPRBackendResult, side: str) -> np.ndarray:
    """Each condenser (``"cond"``) or evaporator (``"evap"``) level's duty:
    its heat pumping plus, for a cascade, the recovery and heat engine duty
    on it (``Q_cond_he``, ``Q_evap_he``), which the streams carry too (Codex
    review of #710)."""
    pumping = getattr(result, f"Q_{side}")
    duty = np.atleast_1d(np.asarray(0.0 if pumping is None else pumping, dtype=float))
    engine = getattr(result, f"Q_{side}_he")
    if engine is not None:
        duty = duty + np.atleast_1d(np.asarray(engine, dtype=float))
    return duty


def _peaks(duties) -> tuple[float, ...]:
    rows = [np.atleast_1d(np.asarray(row, dtype=float)) for row in duties]
    if not rows:
        return ()
    return tuple(float(value) for value in np.max(np.vstack(rows), axis=0))


def carnot_shortfall(
    result: HPRBackendResult, installed: CarnotMachine, *, turndown: float
) -> float:
    """How far a period's operation is from fitting ``installed``.

    Each level's duty and the work over their installed sizes, as relative
    excesses (1 plus the need where nothing is installed); and each running
    level inside its turndown, as its distance, in shares of its installed
    duty, to the nearer of off and ``turndown``, so a level switched off is
    never penalised; and, for a priced machine, each exchanger area over its
    installed area (``_area_excess``).
    """
    pairs = [
        *zip(
            _levels(result, "cond"),
            installed.condenser_duties,
            strict=True,
        ),
        *zip(
            _levels(result, "evap"),
            installed.evaporator_duties,
            strict=True,
        ),
    ]
    gap = 0.0
    for need, have in [*pairs, (float(result.w_net), installed.work)]:
        if need > have:
            gap += need / have - 1.0 if have > 0.0 else 1.0 + need
    for need, have in pairs:
        if have <= 0.0 or turndown <= 0.0:
            continue
        share = need / have
        if 0.0 < share < turndown:
            gap += min(share, turndown - share)
    return float(gap + _area_excess(result, installed))


def _area_excess(result: HPRBackendResult, installed: CarnotMachine) -> float:
    """A priced machine's exchanger areas the operation needs over those
    installed, as relative excesses: at another period's temperatures an
    operation within the duties and work can need more area (Codex review
    of #781)."""
    if installed.components is None or not result.hpr_machine_components:
        return 0.0
    gap = 0.0
    for need, have in zip(
        result.hpr_machine_components[0].exchanger_areas,
        installed.components.exchanger_areas,
        strict=True,
    ):
        if need > have:
            gap += need / have - 1.0 if have > 0.0 else 1.0 + need
    return gap


def _operating_args(args: HeatPumpTargetInputs) -> HeatPumpTargetInputs:
    """A period's inputs to operate an installed machine on. Under payback
    the capital is sunk in operation: a period runs on its costs, its load
    still fixed, and the year is judged on its summed saving."""
    if getattr(args, "objective", "auto") != "payback":
        return args
    return args.model_copy(
        update={"objective": "total_annualised_cost", "enforce_heating_duty": True}
    )


def _cheaper_operations(
    operated: Sequence[HPRBackendResult],
    *,
    idle: Sequence[HPRBackendResult],
    own_points: Sequence[np.ndarray],
    objective: Callable,
    bounds: Sequence[Sequence[float]],
    period_args: Sequence[HeatPumpTargetInputs],
    value: Callable[[Sequence[HPRBackendResult], CarnotMachine | None], float],
    scale: float,
    budget: int,
) -> list[HPRBackendResult] | None:
    """The periods' operations of a cheaper year, from ``operated``, or
    ``None`` where no year found is workable.

    The machine is always the one the running periods' operations need at
    their peak (``installed_carnot_machine``), so a period that grows it pays
    for that and size none uses is dropped. Each period in turn is searched
    on the year (``value``), the others held (``descend_periods``); it may
    also idle, but not under payback, which fixes its load. A year whose
    machine leaves a level inside its turndown, goes over its capital budget
    or has an operation that is no target is dearer than any workable one.
    """
    turndown = float(getattr(period_args[0], "turndown_duty", 0.0) or 0.0)
    capital_budget = getattr(period_args[0], "capital_budget", None)
    may_idle = getattr(period_args[0], "objective", "auto") != "payback"
    search_args = [
        trial_args(_operating_args(args), DESCENT_EVALUATIONS) for args in period_args
    ]

    def cost_and_gap(results: Sequence[HPRBackendResult]) -> tuple[float, float]:
        used = [result for result, off in zip(results, idle) if result is not off]
        if not used:
            return value(results, None), 0.0
        machine = installed_carnot_machine(used)
        gap = sum(
            carnot_shortfall(result, machine, turndown=turndown) for result in used
        )
        if capital_budget is not None and machine.components is not None:
            over = installed_capital(machine.components) - float(capital_budget)
            # The budget may be 0.
            gap += max(over, 0.0) / max(float(capital_budget), 1.0)
        return value(results, machine), gap

    def is_target(index: int, result: HPRBackendResult) -> bool:
        return (
            result is idle[index]
            or reject_penalised_design(result, search_args[index]).success
        )

    def year(results: Sequence[HPRBackendResult]) -> float:
        cost, gap = cost_and_gap(results)
        faults = sum(
            not is_target(index, result) for index, result in enumerate(results)
        )
        return cost + _UNWORKABLE * scale * (faults + (gap > _FIT_TOLERANCE))

    def options(index: int, results: Sequence[HPRBackendResult]):
        def with_period(result: HPRBackendResult) -> list[HPRBackendResult]:
            return [*results[:index], result, *results[index + 1 :]]

        @wraps(objective)
        def on_the_year(x, args, **kwargs) -> HPRBackendResult:
            result = objective(x, args, **kwargs)
            if not result.success or (
                getattr(args, "objective", "auto") in _PRICED_OBJECTIVES
                and not result.hpr_machine_components
            ):
                return result
            cost, gap = cost_and_gap(with_period(result))
            return result.with_updates(obj=cost + _GAP_PENALTY * scale * gap)

        order = [index, *(other for other in range(len(results)) if other != index)]
        starts = [
            results[other].design_vector
            for other in order
            if results[other] is not idle[other]
        ]
        candidates = run_hpr_candidate_search(
            objective=on_the_year,
            initial_points=np.vstack([*starts, own_points[index]]),
            bounds=bounds,
            args=search_args[index],
            keep_start_order=True,
        )
        found = [idle[index]] if may_idle else []
        for candidate in sorted(candidates, key=lambda candidate: candidate.objective):
            result = evaluate_hpr_candidate(
                objective=objective, point=candidate.point, args=search_args[index]
            )
            if is_target(index, result) and (
                cost_and_gap(with_period(result))[1] <= _FIT_TOLERANCE
            ):
                return [result, *found]
        return found

    results, cost = descend_periods(operated, year, options, budget=budget)
    return results if cost < _UNWORKABLE * scale else None


def operate_installed_carnot(
    installed: CarnotMachine,
    *,
    objective,
    initial_points: Sequence[float] | np.ndarray | None,
    bounds: Sequence[Sequence[float]],
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Return the period's cheapest operation of the installed Carnot machine.

    Candidates are ranked on the Carnot objective (work and external
    utilities, power-equivalent per kW of the target, its feasibility
    penalty included) plus a penalty for each level or work over its size
    and each running level inside ``HPR_TURNDOWN_DUTY``, at the objective's
    no-heat-pump value (``carnot_shortfall``). Where the objective prices
    capital, the installed capital is sunk: candidates are ranked on their
    operating cost and $/y penalty, at the service's no-heat-pump cost.
    """
    turndown = float(getattr(args, "turndown_duty", 0.0) or 0.0)
    args = _operating_args(args)
    if getattr(args, "objective", "auto") in _PRICED_OBJECTIVES:
        cost, scale = _running_cost, hpr_penalty_cost_scale(args)
    else:
        service = (
            getattr(args, "heat_to_power_ratio", 0.0)
            if getattr(args, "is_heat_pumping", True)
            else getattr(args, "refrigeration_to_power_ratio", 0.0)
        )
        cost, scale = (
            (lambda result: float(result.obj)),
            max(float(service or 0.0), 1.0),
        )
    return operate_within(
        objective=objective,
        initial_points=initial_points,
        bounds=bounds,
        args=args,
        cost=cost,
        shortfall=lambda result: carnot_shortfall(result, installed, turndown=turndown),
        scale=scale,
        reason=CARNOT_DOES_NOT_FIT_REASON,
    )


def design_and_operate_carnot(
    *,
    f_obj: Callable,
    x0_ls: Sequence[float] | np.ndarray | None,
    bnds: Sequence[Sequence[float]],
    args: MultiPeriodHPRTargetInputs,
    idle_point: Callable | None = None,
    period_starts: dict | None = None,
    same_duty_point: Callable | None = None,
) -> HPRBackendResult:
    """Return the selected period's result of the installed Carnot machine.

    Each period is solved alone. Two machines are tried: each level's peak
    duty and the peak work of the periods whose own design runs one
    (``installed_carnot_machine``), and the middle one of those periods' own
    machines (``medoid_machine``). Each period runs a machine at its cheapest
    operation within those sizes (``operate_installed_carnot``), or is
    idle where none fits or where running costs more than idling
    (``cheaper_of``). From each, ``_cheaper_operations`` then looks for a
    cheaper year, searching at most ``size_search_evaluations`` periods (0
    installs the peak machine); the cheapest year of them all is kept, so it
    is never dearer than the peak machine's. ``period_outputs`` hold each
    period's operation, ``weighted_output`` the year's, and ``design_vector``
    the installed sizes: each condenser level's duty, each evaporator
    level's, then the work. Unless its capital is priced, the year is its
    operation; it is no heat pump when no period runs one, or when the year
    costs no less than with every period idle.
    """
    from .design_and_operate import (
        _annualising_ratio,
        _carried,
        _idle,
        _no_machine,
        _off_point,
        _own_first,
        _payback_year,
        _per_kw_year,
        _priced_on,
        _solve_alone,
        _starts,
    )

    cases = args.period_cases
    weights = np.asarray([case.weight for case in cases], dtype=float)
    alone = [
        _solve_alone(
            f_obj,
            _own_first((period_starts or {}).get(str(case.period_id)), x0_ls),
            bnds,
            case.args,
        )
        for case in cases
    ]
    running = [result for _, result in alone if runs_a_machine(result)]
    if not running:
        return _no_machine(result for _, result in alone)
    capital_budget = getattr(cases[0].args, "capital_budget", None)
    peak = _within_budget(installed_carnot_machine(running), capital_budget)
    points = [point for point, _ in alone]
    starts = [
        _starts(index, points, x0_ls, _carried(index, points, cases, same_duty_point))
        for index in range(len(cases))
    ]
    off = [
        _off_point(point, bnds, case.args, idle_point)
        for point, case in zip(points, cases, strict=True)
    ]
    idle = [_idle(f_obj, point, case.args) for case, point in zip(cases, off)]
    # The year is its cost over its targeted duty, not an average of each
    # period's per-kW ratio (decided 2026-12-14).
    duties = [float(case.args.Q_hpr_target) for case in cases]
    # Where capital is priced it is sunk once installed: a period runs where
    # its operation costs less than leaving the machine off.
    priced = getattr(cases[0].args, "objective", "auto") in _PRICED_OBJECTIVES
    period_cost = _running_cost if priced else (lambda result: float(result.obj))
    # Payback: each period's operating cost with no heat pump, which its
    # saving is measured against.
    payback = getattr(cases[0].args, "objective", "auto") == "payback"
    baselines = [
        float(no_heat_pump_operating_cost(case.args).to("$/y").value)
        for case in cases
        if payback
    ]
    own = [result for _, result in alone]
    # Annualised over installed capital, as ``_priced_on`` takes it.
    ratio = _annualising_ratio(own, 0) if priced else 0.0
    charges_utilities = getattr(cases[0].args, "utility_capital_recovery", True)

    budget = int(getattr(cases[0].args, "size_search_evaluations", 0) or 0)

    @wraps(f_obj)
    def pointed(x, period_args, **kwargs) -> HPRBackendResult:
        """The period objective, its result keeping the point it is at."""
        return f_obj(x, period_args, **kwargs).with_updates(
            design_vector=np.asarray(x, dtype=float)
        )

    def operate(machine: CarnotMachine, evaluations: int | None = None):
        """Every period's cheapest operation of ``machine``, searched within
        ``evaluations`` where given."""
        return [
            operate_installed_carnot(
                machine,
                objective=pointed,
                initial_points=starts[index],
                bounds=bnds,
                args=(
                    case.args
                    if evaluations is None
                    else trial_args(case.args, evaluations)
                ),
            )
            for index, case in enumerate(cases)
        ]

    def cost_of(results, machine: CarnotMachine | None) -> float:
        """The objective ``year`` gives ``results`` on ``machine``, in plain
        floats: a descent asks for it at every point it tries."""
        costs = np.asarray([period_cost(result) for result in results])
        if not priced:
            targeted = weights * np.asarray(duties)
            return float(np.sum(costs * targeted) / np.sum(targeted))
        year_weight = float(np.sum(weights)) + float(args.idle_period_weight)
        capital = 0.0 if machine is None else installed_capital(machine.components)
        if not payback:
            # The default utilities' capacity, where it is charged.
            utilities = (
                _peak_utility_capital(list(results)) if charges_utilities else None
            )
            return (
                float(np.sum(weights * costs)) / year_weight
                + capital * ratio
                + (0.0 if utilities is None else float(utilities.to("$/y").value))
            )
        saving = float(np.sum(weights * (np.asarray(baselines) - costs))) / year_weight
        if saving <= 0.0:
            return LONGEST_PAYBACK * (1.0 - saving / max(sum(baselines), 1.0))
        return min(simple_payback(capital, saving), LONGEST_PAYBACK)

    def descend(operated: Sequence[HPRBackendResult]):
        """The machine and operations of a cheaper year, from ``operated``
        (``_cheaper_operations``), or ``None``. A period that cannot run the
        machine starts idle; under payback, which fixes its load, on its own
        design."""
        begun = [
            (
                operation
                if operation.success
                else evaluate_hpr_candidate(
                    objective=pointed, point=point, args=_operating_args(case.args)
                )
            )
            if payback
            else cheaper_of(operation, off_result, period_cost)
            for operation, off_result, point, case in zip(
                operated, idle, points, cases, strict=True
            )
        ]
        found = _cheaper_operations(
            begun,
            idle=idle,
            own_points=points,
            objective=pointed,
            bounds=bnds,
            period_args=[case.args for case in cases],
            value=cost_of,
            scale=_PAYBACK_SCALE if payback else max(cost_of(idle, None), 1.0),
            budget=budget,
        )
        used = [
            result
            for result, off_result in zip(found or [], idle)
            if result is not off_result
        ]
        return (installed_carnot_machine(used), found) if used else None

    def year(machine: CarnotMachine, operated: Sequence[HPRBackendResult]):
        """``operated`` on ``machine``, each period only where that costs less
        than idling: the period outputs and the year."""
        outputs = {
            str(case.period_id): cheaper_of(
                operation, idle[index], period_cost
            ).with_updates(design_vector=None)
            for index, (case, operation) in enumerate(zip(cases, operated, strict=True))
        }
        weighted, objective = aggregate_hpr_period_results(
            outputs, weights, idle_weight=args.idle_period_weight, duties=duties
        )
        if priced:
            # The year pays for the machine installed.
            weighted, objective = _priced_on(
                (machine.components,), weighted, objective, own
            )
        elif machine.components is not None:
            # Priced only to hold a budget: the installed capital is
            # reported, and the year stays its cost over its targeted duty.
            weighted, _ = _priced_on((machine.components,), weighted, objective, own)
            objective = _per_kw_year(outputs.values(), weights, duties)
            weighted = weighted.with_updates(obj=objective)
        if payback:
            # The installed capital over the year's saving; a period that
            # cannot run the machine leaves its fixed load unserved, so the
            # year does not pay back.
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
        return outputs, weighted, objective

    # The peak machine keeps each period's whole search: with the descent's
    # smaller one a dairy refrigerator started, and stayed, 6 % dearer.
    operated = operate(peak)
    begun = [(peak, operated)]
    if budget > 0:
        medoid = _within_budget(
            medoid_machine(
                [installed_carnot_machine([result]) for result in running],
                [
                    weight
                    for weight, result in zip(weights, own, strict=True)
                    if runs_a_machine(result)
                ],
            ),
            capital_budget,
        )
        if medoid != peak:
            begun.append((medoid, operate(medoid, DESCENT_EVALUATIONS)))
        begun += [found for _, start in list(begun) if (found := descend(start))]
    years = [
        (machine, *year(machine, results))
        for machine, results in begun
        if any(result.success for result in results)
    ]
    if not years:
        return _no_machine(result for _, result in alone)
    machine, outputs, weighted, objective = min(
        years, key=lambda found: float(found[3])
    )
    _, without = aggregate_hpr_period_results(
        {str(case.period_id): idle[index] for index, case in enumerate(cases)},
        weights,
        idle_weight=args.idle_period_weight,
        duties=duties,
    )
    if payback:
        # No machine never pays back.
        without = float("inf")
    elif not priced and machine.components is not None:
        # On the year's own basis: its cost over its targeted duty.
        without = _per_kw_year(idle, weights, duties)
    if objective >= without:
        # The year costs no less with the machine than without one.
        return _no_machine([*(result for _, result in alone), *operated])
    if machine.components is not None:
        # One machine is installed for the year, so every period's row
        # carries its capital (answer 5 of 2026-12-17).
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
            [*machine.condenser_duties, *machine.evaporator_duties, machine.work],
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
