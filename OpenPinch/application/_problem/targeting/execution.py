"""Private targeting replay state and execution support."""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from itertools import count
from typing import TYPE_CHECKING, Any, Callable, Optional

from ....analysis.economics import effective_electricity_price
from ....analysis.numerics import get_period_index
from ....contracts.output import TargetOutput
from ....domain.enums import TargetType
from ....domain.stream_value_state import resolve_period_weights
from ....domain.targets import (
    BaseTargetModel,
    base_settings,
    target_classification,
)
from ....domain.value import Value
from ....domain.zone import Zone, written_zones
from ..output.result_extraction import extract_results
from .batch import Batch, answers_of_one_call
from .dispatch import run_targeting_for_zone_and_subzones

if TYPE_CHECKING:
    from ...problem import PinchProblem

ZoneService = Callable[[Zone, Optional[dict[str, Any]]], Zone]


def resolve_target_zone(
    problem: "PinchProblem",
    application_zone: str | Zone | None = None,
    *,
    master_zone: Zone | None = None,
) -> Zone:
    """Resolve a target application zone against one execution root."""
    selected_master_zone = master_zone or problem._master_zone
    if selected_master_zone is None:
        raise RuntimeError("Load problem source data first before targeting.")
    if isinstance(application_zone, Zone):
        application_zone = application_zone.address
    if application_zone is None:
        return selected_master_zone
    if not isinstance(application_zone, str) or not application_zone.strip():
        raise ValueError("Target zone must be a non-empty local address.")
    selector = application_zone.strip()
    zones = list(walk_zone_tree(selected_master_zone))
    # A full address, then an address under the root, then a name: so a
    # process holding a zone of its own name is found by that name.
    for wanted in (
        lambda zone: zone.address == selector,
        lambda zone: zone.address == f"{selected_master_zone.name}/{selector}",
        lambda zone: zone.name == selector,
    ):
        matches = [zone for zone in zones if wanted(zone)]
        if matches:
            break
    matches = written_zones(matches)
    if len(matches) > 1:
        addresses = ", ".join(zone.address for zone in matches)
        raise ValueError(
            f"Target zone {selector!r} is ambiguous; use one of: {addresses}."
        )
    if not matches:
        raise ValueError(f"Target zone {selector!r} was not found.")
    return matches[0]


@contextmanager
def scratch_child_targets(zone: Zone):
    """Keep child prerequisite products private to one selected-zone operation."""
    children = list(walk_zone_tree(zone))[1:]
    previous = [(child, child._targets, child._graphs) for child in children]
    root = zone
    while isinstance(root.parent_zone, Zone):
        root = root.parent_zone
    memo = {id(current): current for current in walk_zone_tree(root)}
    for child in children:
        child._targets, child._graphs = deepcopy((child._targets, child._graphs), memo)
    try:
        yield
    finally:
        for child, targets, graphs in previous:
            child._targets = targets
            child._graphs = graphs


def walk_zone_tree(zone: Zone):
    """Yield one zone hierarchy in stable pre-order."""
    yield zone
    for subzone in zone.subzones.values():
        yield from walk_zone_tree(subzone)


def process_component_work_for_zone(
    problem: "PinchProblem",
    zone: Zone,
    *,
    period_id: str | None,
    period_idx: int | None,
) -> float:
    """Sum all attached component work applicable to one zone."""
    total = 0.0
    for component in problem._process_components.values():
        work_for_zone = getattr(component, "work_for_zone", None)
        if work_for_zone is not None:
            total += float(
                work_for_zone(zone, period_id=period_id, period_idx=period_idx)
            )
    return total


def attach_process_component_work_targets(
    problem: "PinchProblem",
    zone: Zone,
    runtime_options: dict[str, Any] | None,
) -> None:
    """Attach process-component work to every generated target transactionally."""
    if not problem._process_components:
        return
    period_id = (runtime_options or {}).get("period_id")
    period_idx = (runtime_options or {}).get("period_idx")
    # Whether a total cost is charged here: it leaves the compressors out.
    total_cost_charged = False
    for current_zone in walk_zone_tree(zone):
        component_work = process_component_work_for_zone(
            problem,
            current_zone,
            period_id=period_id,
            period_idx=period_idx,
        )
        for target in current_zone.targets.values():
            if (
                period_idx is not None
                and getattr(target, "period_idx", None) != period_idx
            ):
                continue
            if hasattr(target, "process_component_work_target"):
                if getattr(target, "total_cost", None) is not None:
                    recorded = target.process_component_work_target or 0.0
                    total_cost_charged |= component_work > recorded
                charge_process_component_work(target, component_work)
            if getattr(getattr(target, "hpr_details", None), "weighted_output", None):
                _charge_shared_design(problem, current_zone, target)
    if total_cost_charged:
        warn_compressor_capital_not_priced(problem)


def warn_compressor_capital_not_priced(problem: "PinchProblem") -> None:
    """Say that a total cost holds the active process components' electricity
    and not their compressors, whose capital is not priced yet."""
    names = [
        repr(name)
        for name, component in problem._process_components.items()
        if getattr(component, "active", True)
    ]
    if names:
        warnings.warn(
            f"the total cost holds the electricity of process component "
            f"{', '.join(names)}; its compressor's capital is not priced.",
            UserWarning,
            stacklevel=2,
        )


def charge_process_component_work(target, work: float) -> None:
    """Record ``work`` (kW) on ``target`` with its electricity in the costs.

    The electricity is priced as a heat pump target's machine is
    (``effective_electricity_price``), and its CO2 is counted in the
    emissions; an area target's total cost holds it over the year. The work
    a target already records is in them, so only the difference is added: a
    second call charges nothing, nor does a sum over subzones that hold it.
    ``work_target`` stays the work a turbine makes.
    """
    costing = target.config.costing
    added = work - float(target.process_component_work_target or 0.0)
    target.process_component_work_target = work
    electricity = added * effective_electricity_price(costing) / 1000.0
    target.utility_cost += electricity
    target.machine_electricity_cost += electricity
    hours = float(costing.annual_op_time)
    if getattr(target, "utility_emissions", None) is not None:
        co2 = added * float(costing.ele_emission_factor) * hours / 1000.0
        target.utility_emissions += Value(co2, "t/y")
    if getattr(target, "total_cost", None) is not None:
        target.total_cost += electricity * hours
    # A heat pump's yearly bill is the process's, as utility_cost is; its
    # objective, work and capital stay the machine's own.
    costs = {field: getattr(target, field, None) for field in _HPR_YEARLY_BILL}
    for field, value in _with_component_electricity(costs, added, costing).items():
        setattr(target, field, value)
    details = getattr(target, "hpr_details", None)
    costs = {field: getattr(details, field, None) for field in _HPR_YEARLY_BILL}
    charged = _with_component_electricity(costs, added, costing)
    if charged:
        target.hpr_details = details.model_copy(update=charged)


_HPR_YEARLY_BILL = {
    "hpr_operating_cost": "$/y",
    "hpr_total_annualized_cost": "$/y",
    "hpr_emissions": "t/y",
}


def _with_component_electricity(costs, work: float, costing) -> dict[str, Value]:
    """The heat pump's yearly bill in ``costs`` (``_HPR_YEARLY_BILL``, those
    given) with the electricity and CO2 of ``work`` kW over the year."""
    mwh = work * float(costing.annual_op_time) / 1000.0
    added = {
        "$/y": mwh * effective_electricity_price(costing),
        "t/y": mwh * float(costing.ele_emission_factor),
    }
    return {
        field: costs[field] + Value(added[unit], unit)
        for field, unit in _HPR_YEARLY_BILL.items()
        if costs.get(field) is not None
    }


def _charge_shared_design(problem: "PinchProblem", zone: Zone, target) -> None:
    """Charge the zone's component work in a shared heat pump's periods and
    year (``hpr_details.period_outputs`` and ``weighted_output``): each
    period's own, and in the year each at its weight, a period without a
    load too. Each records the work it holds: as for the target's own
    costs, a second call adds only the difference."""

    def charged(output, work: float) -> dict[str, Any]:
        added = work - float(output.get("process_component_work_target") or 0.0)
        return {
            **output,
            **_with_component_electricity(output, added, target.config.costing),
            "process_component_work_target": work,
        }

    works = {
        str(period_id): process_component_work_for_zone(
            problem, zone, period_id=period_id, period_idx=idx
        )
        for period_id, idx in zone.period_ids.items()
    }
    weights = resolve_period_weights(zone.period_ids, getattr(zone, "weights", None))
    year = sum(
        float(weights[idx]) * works[str(period_id)]
        for period_id, idx in zone.period_ids.items()
    ) / float(sum(weights))
    details = target.hpr_details
    target.hpr_details = details.model_copy(
        update={
            "period_outputs": {
                period_id: charged(output, works[period_id])
                for period_id, output in (details.period_outputs or {}).items()
            },
            "weighted_output": charged(details.weighted_output, year),
        }
    )


def build_execution_master_zone(problem: "PinchProblem") -> Zone:
    """Return the prepared root zone, loading existing inputs when necessary."""
    if problem._problem_data is None and problem._master_zone is None:
        raise RuntimeError("No input loaded. Call load(...) first.")
    if problem._master_zone is None:
        problem.load(problem._problem_data)
    return problem._master_zone


def resolve_runtime_period_options(
    options: dict[str, Any] | None,
    *,
    zone: Zone,
) -> tuple[dict[str, Any], str | None]:
    """Normalize runtime period selectors to canonical id/index values."""
    runtime_options = dict(options or {})
    idx, sid = get_period_index(period_ids=zone.period_ids, args=runtime_options)
    if sid is None:
        sid = next(
            (name for name, index in zone.period_ids.items() if index == idx), None
        )
    runtime_options["period_idx"] = idx
    if sid is not None:
        runtime_options["period_id"] = sid
    return runtime_options, sid


# The package's own files, which a warning to its caller skips.
_PACKAGE = __file__.rpartition("application")[0]


# Counts the period warnings of the running call; None outside such a call.
_PERIOD_WARNINGS: ContextVar[Iterator[int] | None] = ContextVar(
    "period_warnings", default=None
)


@contextmanager
def one_period_warning():
    """A call that solves several targets, which warns once of their period."""
    token = _PERIOD_WARNINGS.set(_PERIOD_WARNINGS.get() or count())
    try:
        yield
    finally:
        _PERIOD_WARNINGS.reset(token)


def warn_of_unnamed_period(options: dict[str, Any], *, zone: Zone) -> None:
    """Say which period a call that names none answers for, when there are more."""
    periods = zone.period_ids or {}
    if len(periods) < 2 or any(
        options.get(key) is not None for key in ("period_id", "period_idx")
    ):
        return
    if next(_PERIOD_WARNINGS.get() or count()) > 0:
        return
    _, sid = resolve_runtime_period_options(options, zone=zone)
    share = float(zone.weights[periods[sid]]) / float(sum(zone.weights))
    warnings.warn(
        f"This target is for period {sid!r}, 1 of {len(periods)} and "
        f"{100 * share:.3g} % of the year. Name period_id= to choose the period, "
        "or use target.all_periods for each period and the year.",
        UserWarning,
        # contextlib wraps the methods decorated with a context manager. Python
        # 3.12 and 3.13 never match a prefix that is the whole file name.
        skip_file_prefixes=(_PACKAGE, contextlib.__file__.removesuffix(".py")),
    )


def _solved_results(zone: Zone, sid: str | None, extract_func) -> TargetOutput:
    """The results of ``zone`` and those below it, which name the targets
    whose last run failed: later calls keep them out of the year too."""
    output = TargetOutput.model_validate(extract_func(zone, period_id=sid))
    unanswered = frozenset(
        (current.address, *target_classification(target_type))
        for current in walk_zone_tree(zone)
        for target_type in current.unanswered
    )
    if unanswered:
        output._unanswered = unanswered
    return output


def run_problem_targeting(
    problem: "PinchProblem",
    *,
    zone: Optional[Zone] = None,
    direct_service_func: Optional[ZoneService] = None,
    indirect_service_func: Optional[ZoneService] = None,
    options: Optional[dict[str, Any]] = None,
    sid: str | None = None,
    dispatch_func=run_targeting_for_zone_and_subzones,
    extract_func=extract_results,
) -> TargetOutput:
    """Run targeting against a prepared parent problem and cache the output."""
    if not isinstance(zone, Zone):
        zone = build_execution_master_zone(problem)
    runtime_options, sid = resolve_runtime_period_options(options, zone=zone)
    dispatch_func(
        zone=zone,
        direct_service_func=direct_service_func,
        indirect_service_func=indirect_service_func,
        args=runtime_options,
    )
    attach_process_component_work_targets(problem, zone, runtime_options)
    problem._results = _solved_results(zone, sid, extract_func)
    return problem._results


def execute_targeting(
    problem: "PinchProblem",
    *,
    target_id: str,
    application_zone: Optional[str | Zone],
    options: Optional[dict[str, Any]],
    include_subzones: bool,
    direct_service_func: Optional[ZoneService] = None,
    indirect_service_func: Optional[ZoneService] = None,
    sid: str | None = None,
    extract_func=extract_results,
) -> BaseTargetModel:
    """Execute one selected target family for a parent problem."""
    master = build_execution_master_zone(problem)
    runtime_options, sid = resolve_runtime_period_options(options, zone=master)
    zone = resolve_target_zone(problem, application_zone, master_zone=master)
    _require_subzones_for_indirect_target(zone, target_id)
    if target_id != "Energy Transfer Analysis":
        parent = zone.parent_zone
        while isinstance(parent, Zone):
            # What a zone above has stays when this run repeats its settings.
            base = parent.targets.get(TargetType.DI.value)
            if (
                base is None
                or base.period_idx != runtime_options["period_idx"]
                or base_settings(base.config) != base_settings(zone.config)
            ):
                parent.targets.clear()
                parent.graphs.clear()
            parent = parent.parent_zone
    with answers_of_one_call() as answers:
        batch = Batch(target_id, answers)
        services = direct_service_func, indirect_service_func
        direct_service_func = batch.attempt(direct_service_func)
        indirect_service_func = batch.attempt(indirect_service_func)
        if include_subzones:
            run_problem_targeting(
                problem,
                zone=zone,
                direct_service_func=direct_service_func,
                indirect_service_func=indirect_service_func,
                options=runtime_options,
                sid=sid,
                extract_func=extract_func,
            )
        else:
            with scratch_child_targets(zone):
                if direct_service_func is not None:
                    direct_service_func(zone, runtime_options)
                if indirect_service_func is not None:
                    indirect_service_func(zone, runtime_options)
            attach_process_component_work_targets(problem, master, runtime_options)
            problem._results = _solved_results(master, sid, extract_func)
        batch.settle()
        # A machine that the periods share is reported at the first period in
        # which it runs, where the call names no period, and the zones below
        # with it.
        runs_in = getattr(zone.targets.get(target_id), "_shared_runs_in", None)
        named = {(options or {}).get(key) for key in ("period_id", "period_idx")}
        if runs_in is not None and named == {None}:
            batch.withdraw()
            answers.notes.append(
                f"{zone.address} has nothing to serve in period {sid!r} with a "
                f"machine that the periods share: this target is for period "
                f"{runs_in!r}, the first that has."
            )
            return execute_targeting(
                problem,
                target_id=target_id,
                application_zone=zone.address,
                options={**(options or {}), "period_id": runs_in},
                include_subzones=include_subzones,
                direct_service_func=services[0],
                indirect_service_func=services[1],
                extract_func=extract_func,
            )
    try:
        return zone.targets[target_id]
    except KeyError as exc:
        # The warning gives the reason of a zone that failed while zones below
        # it were answered. A site with no heat in the period (a shutdown) has
        # no Total Site target; reports count that period as zero.
        if zone.address in batch.unanswered or target_id == TargetType.II.value:
            return None
        raise RuntimeError(
            f"Targeting did not produce target {target_id!r} for zone {zone.name!r}."
        ) from exc


# Utility heat pumps and refrigeration (IHP, IR) also build an indirect
# target, but are valid on a single zone, so only these two are checked.
_INDIRECT_TARGET_IDS = frozenset({TargetType.SA.value, TargetType.II.value})


def _require_subzones_for_indirect_target(zone: Zone, target_id: str) -> None:
    """Reject indirect (Total Site) targeting on a zone with no subzones.

    Indirect targeting integrates subzones through utilities. On a single zone
    it has nothing to integrate and would report zero utility and no pinch.
    """
    if target_id in _INDIRECT_TARGET_IDS and not zone.subzones:
        raise ValueError(
            f"Zone {zone.name!r} has no subzones, so indirect (Total Site) "
            "targeting has nothing to integrate. Use direct heat integration "
            "(target.direct_heat_integration()) for a single zone, or the "
            "direct heat pump and refrigeration methods."
        )


def _selected_cogeneration(zone: Zone) -> str | None:
    """The target of ``zone`` that its cogeneration run put a turbine on."""
    return getattr(zone, "_selected_cogeneration_target_type", None)


def execute_cogeneration_targeting(
    problem: "PinchProblem",
    *,
    application_zone: Optional[str | Zone],
    options: Optional[dict[str, Any]],
    include_subzones: bool,
    service_func: Optional[ZoneService] = None,
    sid: str | None = None,
    extract_func=extract_results,
) -> BaseTargetModel:
    """Run cogeneration and return the runtime-selected target family."""
    master = build_execution_master_zone(problem)
    runtime_options, sid = resolve_runtime_period_options(options, zone=master)
    zone = resolve_target_zone(problem, application_zone, master_zone=master)
    with answers_of_one_call() as answers:
        batch = Batch(_selected_cogeneration, answers)
        service_func = batch.attempt(service_func)
        if include_subzones:
            run_problem_targeting(
                problem,
                zone=zone,
                direct_service_func=service_func,
                options=runtime_options,
                sid=sid,
                # Every zone type has a turbine target, a region or community too.
                dispatch_func=lambda *, zone, direct_service_func, args, **_: (
                    run_exergy_targeting_for_zone_and_subzones(
                        zone=zone, service_func=direct_service_func, options=args
                    )
                ),
                extract_func=extract_func,
            )
        else:
            with scratch_child_targets(zone):
                if service_func is not None:
                    service_func(zone, runtime_options)
            attach_process_component_work_targets(problem, master, runtime_options)
            problem._results = _solved_results(master, sid, extract_func)
        batch.settle()
    selected = _selected_cogeneration(zone)
    if not isinstance(selected, str):
        raise RuntimeError(
            f"Cogeneration did not select a compatible target for zone {zone.name!r}."
        )
    try:
        return zone.targets[selected]
    except KeyError as exc:
        raise RuntimeError(
            f"Cogeneration selected target {selected!r} for zone {zone.name!r}, "
            "but that target was not available on the zone."
        ) from exc


def run_exergy_targeting_for_zone_and_subzones(
    *,
    zone: Zone,
    service_func: Optional[ZoneService],
    options: Optional[dict[str, Any]],
) -> None:
    """Run exergy targeting in post-order across one zone tree."""
    child_options = dict(options or {})
    child_options.pop("base_target_type", None)
    for subzone in zone.subzones.values():
        run_exergy_targeting_for_zone_and_subzones(
            zone=subzone,
            service_func=service_func,
            options=child_options,
        )
    if service_func is not None:
        service_func(zone, options)


def execute_exergy_targeting(
    problem: "PinchProblem",
    *,
    application_zone: Optional[str | Zone],
    options: Optional[dict[str, Any]],
    include_subzones: bool,
    service_func: Optional[ZoneService] = None,
    sid: str | None = None,
    extract_func=extract_results,
) -> BaseTargetModel:
    """Apply exergy targeting and return the runtime-selected target family."""
    master = build_execution_master_zone(problem)
    runtime_options, sid = resolve_runtime_period_options(options, zone=master)
    zone = resolve_target_zone(problem, application_zone, master_zone=master)
    if include_subzones:
        run_exergy_targeting_for_zone_and_subzones(
            zone=zone,
            service_func=service_func,
            options=runtime_options,
        )
    elif service_func is not None:
        service_func(zone, runtime_options)
    attach_process_component_work_targets(problem, master, runtime_options)
    problem._results = _solved_results(master, sid, extract_func)
    selected = getattr(zone, "_selected_exergy_target_type", None)
    if not isinstance(selected, str):
        raise RuntimeError(
            "Exergy targeting did not select a compatible target "
            f"for zone {zone.name!r}."
        )
    try:
        return zone.targets[selected]
    except KeyError as exc:
        raise RuntimeError(
            f"Exergy targeting selected target {selected!r} for zone {zone.name!r}, "
            "but that target was not available on the zone."
        ) from exc
