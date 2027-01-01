"""Descriptive targeting workflows owned by :class:`PinchProblem`."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from functools import wraps
from itertools import count
from typing import TYPE_CHECKING, Any, Iterator, Mapping, overload

from pydantic import ValidationError

from ....analysis.heat_pumps.cycles.registry import (
    cycle_spec,
    family_handlers,
    family_value,
    registered_cycles,
)
from ....analysis.heat_pumps.performance_maps.generation import (
    generate_hpr_performance_map,
)
from ....analysis.heat_pumps.performance_maps.target_basis import (
    build_hpr_target_map_basis,
)
from ....analysis.heat_pumps.performance_maps.targeting import (
    normalize_hpr_simulation_backend,
)
from ....analysis.parallelism import supported_workers
from ....analysis.targeting.utilities import (
    warn_on_cooling_water_without_duty,
    warn_on_default_utility_duty,
)
from ....contracts.hpr import (
    BraytonCycleOptions,
    CarnotCycleOptions,
    HprCycleCatalog,
    HprCycleInfo,
    HprLevels,
    HprLoad,
    HPRSearchBudget,
    HprSearchLimits,
    HprTargetRequest,
    MvrCycleOptions,
    VapourCompressionCycleOptions,
)
from ....contracts.hpr_performance_map import (
    HprPerformanceMap,
    HprPerformanceMapRequest,
)
from ....contracts.output import TargetOutput
from ....contracts.units import standardise_input_value
from ....domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    USER_CONFIG_FIELD_SPECS,
    refuse_a_fraction_beside,
)
from ....domain.enums import (
    HeatPumpAndRefrigerationCycle,
    TargetType,
    TurbineModel,
    ZoneType,
)
from ....domain.progress import scope as progress_scope
from ....domain.targets import BaseTargetModel
from ...targeting import (
    area_cost_targeting_service,
    direct_heat_integration_service,
    direct_heat_pump_service,
    direct_orc_service,
    direct_refrigeration_service,
    energy_transfer_analysis_service,
    exergy_targeting_service,
    indirect_heat_integration_service,
    indirect_heat_pump_service,
    indirect_refrigeration_service,
    power_cogeneration_service,
)
from ...workflows.hpr_fluid_set_runs import (
    is_screened,
    plan_fluid_set_runs,
    run_fluid_sets,
)
from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from ..targeting.batch import answers_of_one_call, for_every_period
from ..targeting.catalog import install_catalog_forwarders, require_available
from ..targeting.execution import one_period_warning, resolve_target_zone
from ..targeting.provenance import (
    canonical_json,
    resolve_hpr_residual_case,
    resolve_target_selection,
    validate_base_target,
)
from ..targeting.state import (
    commit_problem,
    prepared_period_state,
    snapshot_problem,
    target_transaction,
)

if TYPE_CHECKING:
    from ....contracts.heat_recovery_dt_min import HeatRecoveryDtMinResult
    from ....contracts.hpr_fluid_set_runs import HprFluidSetRunsResult
    from ....contracts.hpr_load_kinks import HprLoadKinksResult
    from ....contracts.hpr_refrigerant_screen import HprRefrigerantScreenResult
    from ....domain.zone import Zone
    from ...problem import PinchProblem


def _load_options(
    *,
    load_fraction: float | None,
    load_duty: float | None,
    period_loads: Mapping[str, float] | None,
) -> dict[str, Any]:
    supplied = {
        "load_fraction": load_fraction,
        "load_duty": load_duty,
        "period_loads": period_loads,
    }
    selected = [name for name, value in supplied.items() if value is not None]
    if len(selected) > 1:
        raise ValueError(
            "Supply only one of load_fraction, load_duty, or period_loads; "
            f"received {', '.join(selected)}."
        )
    if load_fraction is not None:
        return {"HPR_LOAD_MODE": "fraction", "HPR_LOAD_FRACTION": load_fraction}
    if load_duty is not None:
        return {"HPR_LOAD_MODE": "duty", "HPR_LOAD_DUTY": load_duty}
    if period_loads is not None:
        return {
            "HPR_LOAD_MODE": "period_values",
            "HPR_LOAD_PERIOD_VALUES": dict(period_loads),
        }
    return {}


def _set_if_not_none(options: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        options[key] = value


# The settings of a search from random restarts.
_RESTART_SETTINGS = ("HPR_MAX_MULTISTART", "HPR_SEARCH_SEED", "HPR_BB_MINIMISER")


def _refuse_restart_settings(maximum_restarts, options) -> None:
    """Refuse the settings of a search with restarts, given in a call, for a
    target searched from kink to kink (user decision 2026-12-24)."""
    given = [] if maximum_restarts is None else ["maximum_restarts"]
    given += [key for key in _RESTART_SETTINGS if key in (options or {})]
    if given:
        raise ValueError(
            f"{', '.join(given)} cannot be given here: a cascade vapour "
            "compression or MVR target is searched from kink to kink, with no "
            "restarts, seed or optimiser to set. maximum_evaluations bounds "
            "the search."
        )


# Counts the targets run so far by one call that runs several.
_CALL_TARGETS: ContextVar[Iterator[int] | None] = ContextVar(
    "call_targets", default=None
)


@contextmanager
def _one_call():
    """One call that runs a target for each period or fluid set, so what holds
    for them all is warned of once. Threads share its counter."""
    token = _CALL_TARGETS.set(_CALL_TARGETS.get() or count())
    try:
        with one_period_warning():
            yield
    finally:
        _CALL_TARGETS.reset(token)


def _warn_of_restart_settings(case_options) -> None:
    """Warn, once a call, that a case's own settings of a search with restarts
    do nothing for a kink-searched target. Its Carnot targets may use them, so
    they are not refused as they are in a call (user decision 2026-12-25)."""
    given = [key for key in _RESTART_SETTINGS if key in (case_options or {})]
    if given and next(_CALL_TARGETS.get() or count()) == 0:
        warnings.warn(
            f"{', '.join(given)} in the case's options has no effect on this "
            "target: a cascade vapour compression or MVR target is searched "
            "from kink to kink, with no restarts, seed or optimiser to set.",
            UserWarning,
            stacklevel=3,
        )


# A recorded gateway run keeps the request's cycle, duty, topology and
# placement under this key of its recorded options, for replay.
_GATEWAY_REPLAY_KEY = "hpr_gateway"

# The named method each registered cycle and duty had before the gateway: a
# gateway run records it as its surface, so recorded runs replay through it.
_LEGACY_HPR_SURFACES = {
    ("carnot", "heat_pump"): "carnot_heat_pump",
    ("carnot", "refrigeration"): "carnot_refrigeration",
    ("vapour_compression", "heat_pump"): "vapour_compression_heat_pump",
    ("vapour_compression", "refrigeration"): "vapour_compression_refrigeration",
    ("mvr", "heat_pump"): "mvr_heat_pump",
    ("brayton", "heat_pump"): "brayton_heat_pump",
    ("brayton", "refrigeration"): "brayton_refrigeration",
}


def _field(record, name: str):
    """``name`` of a result held as an object or as a mapping."""
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _warn_of_idle_levels(target) -> None:
    """Warn when a Carnot target leaves a requested level without duty.

    The search has then stopped at a design a level short of the best one
    for the levels asked for, and the target reports success all the same.
    """
    details = getattr(target, "hpr_details", None)
    # A design shared by several periods reports one period's duties at the
    # top and every period's beneath: a level is idle only if no period
    # uses it.
    periods = [details, *(getattr(details, "period_outputs", None) or {}).values()]
    idle = []
    for name, field in (("condenser", "Q_cond"), ("evaporator", "Q_evap")):
        by_period = [
            duties
            for duties in (_field(period, field) for period in periods)
            if duties is not None
        ]
        if not by_period or len(by_period[0]) < 2:
            continue
        levels = [
            max(abs(float(duties[level])) for duties in by_period)
            for level in range(len(by_period[0]))
        ]
        floor = 1e-6 * max(1.0, max(levels))
        unused = sum(duty <= floor for duty in levels)
        if unused:
            idle.append(f"{unused} of its {len(levels)} {name} levels")
    if idle:
        warnings.warn(
            "the Carnot target leaves "
            + " and ".join(idle)
            + " without duty, so it is not the best design for the levels "
            "asked for: the search stopped a level short. Ask for fewer "
            "levels, or try another HPR_SEARCH_SEED or more restarts.",
            UserWarning,
            stacklevel=3,
        )


def _warn_of_exhausted_budget(target, evaluations) -> None:
    """Warn when the search stopped at its evaluation budget: the design may
    be well short of the best in the search space (review finding 27)."""
    details = getattr(target, "hpr_details", None)
    if not getattr(details, "search_budget_exhausted", False):
        return
    budget = "its" if evaluations is None else f"its {int(evaluations)}"
    warnings.warn(
        f"the heat pump search stopped at {budget} evaluation budget, so its "
        "design may be short of the best in the search space; raise "
        "maximum_evaluations to search further.",
        UserWarning,
        stacklevel=3,
    )


def _warn_of_reject_below_ambient(target) -> None:
    """Warn when a refrigerator's reject to ambient lands on a utility below
    ambient (review finding 75, G-HPT-12).

    The heat a refrigeration target's condensers cannot give the process is
    left to the cold utilities as rejection to ambient. With no cold
    utility at ambient (one starting within ``HPR_DT_ENV_CONT`` of the
    ambient temperature or above it), it lands on the utilities below
    ambient the machine was meant to relieve.
    """
    load = getattr(target, "hpr_load", None)
    if load is None or getattr(load, "mode", None) != "refrigeration":
        return
    reject = float(getattr(target, "hpr_ambient_cold", 0.0) or 0.0)
    if reject <= 1e-6 * max(1.0, float(load.cycle_heating)):
        return
    config = target.config
    ambient = float(config.environment.temperature) - float(config.hpr.dt_env_cont)
    idx = int(getattr(target, "period_idx", None) or 0)
    utilities = list(target.cold_utilities)
    if any(float(u.supply_temperature[idx]) >= ambient for u in utilities):
        return
    names = ", ".join(u.name for u in utilities if float(u.heat_flow[idx]) > 0.0)
    warnings.warn(
        f"the refrigeration target rejects {reject:.4g} {load.heat_flow_unit} "
        "to ambient, but the case has no cold utility at ambient: it lands on "
        f"{names or 'the cold utilities'}, below ambient, which the machine "
        "was meant to relieve. Add an ambient cold utility (cooling water or "
        "air).",
        UserWarning,
        stacklevel=3,
    )


def _warn_of_unserved_cooling(target) -> None:
    """Warn when a Carnot refrigeration target serves part of its duty.

    A Carnot target serves what its model can reach and reports success; a
    vapour compression refrigerator that cannot serve its cooling raises.
    """
    load = getattr(target, "hpr_load", None)
    if load is None or getattr(load, "mode", None) != "refrigeration":
        return
    selected, achieved = float(load.selected), float(load.achieved)
    # A search stops a little short of the last watt.
    if achieved >= selected * (1.0 - 1e-3):
        return
    warnings.warn(
        f"the Carnot refrigeration target serves {achieved:.4g} of the "
        f"{selected:.4g} {load.heat_flow_unit} of cooling asked for "
        f"({100.0 * achieved / selected:.1f} %): the rest is left to the cold "
        "utilities. A vapour compression refrigeration target of the same "
        "case must serve its whole duty and raises when it cannot.",
        UserWarning,
        stacklevel=3,
    )


def _legacy_load(load_fraction, load_duty, period_loads):
    """An ``HprLoad`` from a named method's load arguments, or ``None``."""
    _load_options(
        load_fraction=load_fraction, load_duty=load_duty, period_loads=period_loads
    )
    if load_fraction is None and load_duty is None and period_loads is None:
        return None
    return HprLoad(fraction=load_fraction, duty=load_duty, period_loads=period_loads)


# Each flat heat pump argument: the typed argument and field that hold it.
_FLAT_HPR_FIELDS = {
    "load_fraction": ("load", "fraction"),
    "load_duty": ("load", "duty"),
    "period_loads": ("load", "period_loads"),
    "condensers": ("levels", "condensers"),
    "evaporators": ("levels", "evaporators"),
    "minimum_approach_temperature": ("levels", "minimum_approach_temperature"),
    "maximum_restarts": ("search", "restarts"),
    "maximum_iterations": ("search", "iterations"),
    "maximum_evaluations": ("search", "evaluations"),
}


def _hpr_models(
    load,
    levels,
    search,
    *,
    load_fraction,
    load_duty,
    period_loads,
    condensers,
    evaporators,
    minimum_approach_temperature,
    maximum_restarts,
    maximum_iterations,
    maximum_evaluations,
):
    """A named method's load, levels and search: each typed one (a model or a
    mapping of its fields) as given, else built from its flat arguments.
    A typed argument given with any of its flat ones raises ``ValueError``."""
    flat = {
        "load": {
            "load_fraction": load_fraction,
            "load_duty": load_duty,
            "period_loads": period_loads,
        },
        "levels": {
            "condensers": condensers,
            "evaporators": evaporators,
            "minimum_approach_temperature": minimum_approach_temperature,
        },
        "search": {
            "maximum_restarts": maximum_restarts,
            "maximum_iterations": maximum_iterations,
            "maximum_evaluations": maximum_evaluations,
        },
    }
    for name, typed in (("load", load), ("levels", levels), ("search", search)):
        given = [key for key, value in flat[name].items() if value is not None]
        if typed is not None and given:
            raise ValueError(
                f"Supply {name}, or {', '.join(given)}, not both: {name} "
                f"holds {', '.join(flat[name])}."
            )
    if load is None:
        load = _legacy_load(load_fraction, load_duty, period_loads)
    if levels is None:
        levels = HprLevels(
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
        )
    if search is None:
        search = HprSearchLimits(
            restarts=maximum_restarts,
            iterations=maximum_iterations,
            evaluations=maximum_evaluations,
        )
    return load, levels, search


def _refusing_unused(options_model):
    """A target method that refuses the options its cycle never read, with
    the message ``options_model`` gives for them in ``cycle_options``. One
    given as ``None`` is left out, as it is there."""

    def decorate(method):
        @wraps(method)
        def call(self, **arguments):
            options_model.refuse_unused(arguments)
            for name in options_model.unused_options:
                arguments.pop(name, None)
            return method(self, **arguments)

        return call

    return decorate


def _legacy_hpr_arguments(request, topology, cycle_options, zone) -> dict[str, Any]:
    """A gateway request as its named method's keyword arguments."""
    load = request.load or None
    levels = request.levels or HprLevels()
    limits = request.search or HprSearchLimits()
    utility_flag = (
        "is_utility_heat_pump"
        if request.duty == "heat_pump"
        else "is_utility_refrigeration"
    )
    arguments = {
        utility_flag: request.placement == "utility",
        "zone": zone,
        "include_subzones": request.include_subzones,
        "period_id": request.period_id,
        "options": request.options,
        "load_fraction": None if load is None else load.fraction,
        "load_duty": None if load is None else load.duty,
        "period_loads": None if load is None else load.period_loads,
        "condensers": levels.condensers,
        "evaporators": levels.evaporators,
        "minimum_approach_temperature": levels.minimum_approach_temperature,
        "maximum_restarts": limits.restarts,
        "maximum_iterations": limits.iterations,
        "maximum_evaluations": limits.evaluations,
    }
    if request.cycle in ("carnot", "vapour_compression"):
        arguments["is_cascade_cycle"] = topology == "cascade"
    arguments |= cycle_options.model_dump(exclude={"cycle"})
    return arguments


class AllPeriodsTargetAccessor:
    """Mirror supported target methods over canonical operating periods."""

    def __init__(self, target: "TargetAccessor") -> None:
        self._target = target

    @_one_call()
    def _run(
        self, method_name: str, *, workers: int, kwargs: dict[str, Any]
    ) -> dict[str, TargetOutput]:
        if kwargs.get("base_target") is not None:
            raise ValueError(
                "all_periods cannot broadcast base_target; use per-period calls."
            )
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer.")
        problem = self._target._problem
        period_ids = list(problem.period_ids)
        if "period_id" in kwargs:
            raise ValueError("all_periods selects every canonical period itself.")

        def solve(period_id: str):
            isolated = snapshot_problem(problem, problem._period_states.get(period_id))
            method = getattr(isolated.target, method_name)
            with progress_scope(period_id):
                method(period_id=period_id, **kwargs)
            return deepcopy(isolated._results), prepared_period_state(isolated)

        with answers_of_one_call() as answers:
            answers.all_periods = True
            if supported_workers(workers) == 1:
                solved = [solve(period_id) for period_id in period_ids]
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    # Each period runs in a copy of the caller's context, so it
                    # reports progress to the caller's reporter.
                    contexts = [copy_context() for _ in period_ids]
                    solved = list(
                        executor.map(
                            lambda context, period_id: context.run(solve, period_id),
                            contexts,
                            period_ids,
                        )
                    )
            failures = {
                sid: error
                for sid, error in answers.errors.items()
                if sid not in answers.answered
            }
            if len(failures) == len(period_ids):
                raise failures[period_ids[0]]
        outputs = {sid: item[0] for sid, item in zip(period_ids, solved, strict=True)}
        states = {sid: item[1] for sid, item in zip(period_ids, solved, strict=True)}
        # A period without an answer is not returned, but what it had before
        # stays among the results.
        detached = deepcopy(
            {sid: output for sid, output in outputs.items() if sid not in failures}
        )
        problem._period_results = outputs
        problem._period_states = states
        problem._period_result_states = dict(states)
        problem._last_run_all_periods = True
        return detached

    def heat_recovery_dt_min(
        self,
        *,
        heat_recovery,
        zone=None,
        workers=1,
    ) -> dict[str, "HeatRecoveryDtMinResult"]:
        """``target.heat_recovery_dt_min`` for each operating period, by
        ``period_id``: the minimum approach temperature at which ``zone``
        recovers ``heat_recovery``. ``workers`` periods are solved at once."""
        from ...workflows.heat_recovery_dt_min import (
            calculate_all_period_heat_recovery_dt_min,
        )

        return calculate_all_period_heat_recovery_dt_min(
            self._target._problem,
            heat_recovery=heat_recovery,
            zone=zone,
            workers=workers,
        )

    def hpr_load_kinks(
        self,
        *,
        zone=None,
        is_refrigeration=False,
        steepening=2.0,
        workers=1,
    ) -> dict[str, "HprLoadKinksResult"]:
        """``target.hpr_load_kinks`` for each operating period, by ``period_id``:
        the net load profile's kinks and the logical heat pump (or, with
        ``is_refrigeration``, refrigeration) load fractions."""
        from ...workflows.hpr_load_kinks import calculate_all_period_hpr_load_kinks

        return calculate_all_period_hpr_load_kinks(
            self._target._problem,
            zone=zone,
            is_refrigeration=is_refrigeration,
            steepening=steepening,
            workers=workers,
        )

    def utility_placement(self, **kwargs) -> PinchProblem:
        """Optimize one shared placement over every canonical period."""
        if kwargs.get("base_target") is not None:
            raise ValueError(
                "all_periods cannot broadcast base_target; use per-period calls."
            )
        kwargs.pop("period_ids", None)
        return self._target.utility_placement(
            period_ids=tuple(self._target._problem.period_ids),
            **kwargs,
        )


def _all_periods_forwarder(method_name: str):
    def forward(self, *, workers: int = 1, **kwargs) -> dict[str, TargetOutput]:
        return self._run(method_name, workers=workers, kwargs=kwargs)

    forward.__doc__ = (
        f"Run ``problem.target.{method_name}`` once per canonical period.\n\n"
        "Returns detached per-period outputs keyed by ``period_id``; "
        "``workers`` sets how many periods are solved concurrently."
    )
    return forward


install_catalog_forwarders(
    AllPeriodsTargetAccessor,
    surface="target",
    factory=_all_periods_forwarder,
    exclude=(
        "brayton_heat_pump",
        "brayton_refrigeration",
        "cogeneration_models",
        "hpr_cycles",
        "hpr_performance_map",
        "hpr_refrigerant_screen",
    ),
)


class TargetAccessor:
    """Explicit, discoverable targeting workflows for one problem."""

    def __init__(self, problem: "PinchProblem") -> None:
        self._problem = problem

    @property
    def all_periods(self) -> AllPeriodsTargetAccessor:
        """The same target methods run once per operating period, by ``period_id``."""
        return AllPeriodsTargetAccessor(self)

    def hpr_performance_map(
        self,
        *,
        target: BaseTargetModel,
        request: HprPerformanceMapRequest,
    ) -> HprPerformanceMap:
        """Generate one explicit map from a compatible scalar HPR target."""
        basis = build_hpr_target_map_basis(target)
        if not isinstance(request, HprPerformanceMapRequest):
            raise TypeError("request must be an HprPerformanceMapRequest")
        if "motor_efficiency" not in request.model_fields_set:
            # A map made from a target reports the target's electric power.
            request = request.model_copy(
                update={"motor_efficiency": basis.motor_efficiency}
            )
        result = generate_hpr_performance_map(basis, request)
        if target.provenance is not None:
            provenance = target.provenance.model_copy(
                update={
                    "method_id": "target.hpr_performance_map",
                    "effective_settings_json": canonical_json(
                        {
                            "target": dict(target.provenance.effective_settings),
                            "request": request.model_dump(mode="json"),
                        }
                    ),
                    "prerequisite_ids": (target.provenance.identity,),
                }
            )
            result = result.model_copy(
                update={
                    "provenance": {
                        **result.provenance,
                        "analysis": provenance.model_dump(mode="json"),
                    }
                }
            )
        return result

    def _runtime(
        self,
        *,
        options: Mapping[str, Any] | None,
        period_id: str | None,
        configuration: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        runtime, option_config = split_runtime_and_configuration_options(options)
        option_config.update(dict(configuration or {}))
        if period_id is not None:
            runtime["period_id"] = period_id
        return runtime, option_config

    @target_transaction
    def _execute(
        self,
        *,
        surface: str,
        target_id: str,
        zone: str | Zone | None,
        options: Mapping[str, Any] | None,
        configuration: Mapping[str, Any] | None,
        include_subzones: bool,
        period_id: str | None,
        direct_service=None,
        indirect_service=None,
        record_options: Mapping[str, Any] | None = None,
        base_target: BaseTargetModel | None = None,
    ) -> BaseTargetModel:
        """Run one target. The transaction puts a ``base_target`` back."""
        from ...workflows.residual_utility import (
            residual_basis,
            residual_utility_service,
        )

        basis = residual_basis(self._problem)
        if basis is not None:
            if surface != "direct_heat_integration" or include_subzones:
                raise ValueError(
                    "This analysis requires original physical streams; "
                    "the case contains a frozen HPR residual."
                )
            if options:
                raise ValueError(
                    "Residual allocation uses the frozen temperature basis; "
                    "edit utility definitions instead."
                )
            direct_service = residual_utility_service(basis.data)
        runtime, config_overrides = self._runtime(
            options=options,
            period_id=period_id,
            configuration=configuration,
        )
        root = self._problem._build_execution_master_zone()
        with temporary_zone_configuration(root, config_overrides):
            result = self._problem._execute_targeting(
                target_id=target_id,
                application_zone=zone,
                options=runtime,
                include_subzones=include_subzones,
                direct_service_func=direct_service,
                indirect_service_func=indirect_service,
            )
        zones = {item.address: item for item in self._problem._walk_zone_tree(root)}
        warn_on_default_utility_duty([result], zones=zones)
        warn_on_cooling_water_without_duty([result])
        # Options the method selects itself (HPR_TYPE, ORC_MODEL and
        # _free_level_counts) cannot be passed back to it, so a replay leaves
        # them to the method.
        recorded = {
            key: value
            for key, value in {**config_overrides, **runtime}.items()
            if key != "_free_level_counts"
            and not (key in CONFIG_FIELD_SPECS and key not in USER_CONFIG_FIELD_SPECS)
        }
        self._problem._record_target_run(
            surface,
            options=recorded | dict(record_options or {}),
            zone_name=zone.name if hasattr(zone, "name") else zone,
            include_subzones=include_subzones,
        )
        return result

    def direct_heat_integration(
        self,
        *,
        zone: str | Zone | None = None,
        include_subzones: bool = False,
        period_id: str | None = None,
        options: Mapping[str, Any] | None = None,
        base_target: BaseTargetModel | None = None,
    ) -> BaseTargetModel:
        """Target direct heat integration of ``zone`` (default: the problem's root)
        and, with ``include_subzones``, of each zone below it: the minimum hot and
        cold utility, heat recovery, pinch and problem tables of its streams
        exchanging heat directly. ``period_id`` picks one period of a multiperiod
        problem; without it the target is the first period's, and a warning says
        so. ``all_periods`` gives every period and the year. ``options`` override
        configuration for this call. With ``base_target`` (a heat pump target), it
        targets the residual case that target leaves.
        """
        if base_target is not None:
            residual = resolve_hpr_residual_case(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                include_subzones=include_subzones,
                options=options,
            )
            return residual.target.direct_heat_integration()
        return self._execute(
            surface="direct_heat_integration",
            target_id=TargetType.DI.value,
            zone=zone,
            options=options,
            configuration=None,
            include_subzones=include_subzones,
            period_id=period_id,
            direct_service=direct_heat_integration_service,
        )

    def heat_recovery_dt_min(
        self,
        *,
        heat_recovery,
        zone=None,
        period_id=None,
    ) -> "HeatRecoveryDtMinResult":
        """Return the global dt_min corresponding to requested process recovery."""
        from ...workflows.heat_recovery_dt_min import calculate_heat_recovery_dt_min

        return calculate_heat_recovery_dt_min(
            self._problem,
            heat_recovery=heat_recovery,
            zone=zone,
            period_id=period_id,
        )

    def hpr_refrigerant_screen(
        self,
        *,
        target=None,
        T_evap=None,
        T_cond=None,
        topology=None,
        is_refrigeration=None,
        refrigerants=None,
        options=None,
    ) -> "HprRefrigerantScreenResult":
        """Screen candidate fluids on every layout of the saturation levels.

        The levels come from a Carnot heat pump or refrigeration ``target``,
        which also sets the topology (parallel or cascade), or from explicit
        ``T_evap`` and ``T_cond`` with ``topology`` and, for refrigeration,
        ``is_refrigeration=True``. ``refrigerants`` defaults to the natural
        refrigerants; ``"all"`` screens every CoolProp fluid.
        """
        from ...workflows.hpr_refrigerant_screen import calculate_hpr_refrigerant_screen

        return calculate_hpr_refrigerant_screen(
            self._problem,
            target=target,
            T_evap=T_evap,
            T_cond=T_cond,
            topology=topology,
            is_refrigeration=is_refrigeration,
            refrigerants=refrigerants,
            options=options,
        )

    def hpr_load_kinks(
        self,
        *,
        zone=None,
        period_id=None,
        is_refrigeration=False,
        steepening=2.0,
    ) -> "HprLoadKinksResult":
        """Return the net load profile kinks and the logical HPR load fractions."""
        from ...workflows.hpr_load_kinks import calculate_hpr_load_kinks

        return calculate_hpr_load_kinks(
            self._problem,
            zone=zone,
            period_id=period_id,
            is_refrigeration=is_refrigeration,
            steepening=steepening,
        )

    def indirect_heat_integration(self, **kwargs) -> BaseTargetModel:
        """Run focused utility-mediated heat integration."""
        return self._indirect("indirect_heat_integration", **kwargs)

    def total_site_heat_integration(self, **kwargs) -> BaseTargetModel:
        """Run indirect heat integration for a Site Zone."""
        root = self._problem._build_execution_master_zone()
        selected = self._problem._resolve_target_zone(
            kwargs.get("zone"),
            master_zone=root,
        )
        if selected.type != ZoneType.S.value:
            raise ValueError(
                "total_site_heat_integration requires a Zone of type 'Site'; "
                "use indirect_heat_integration for other aggregate Zone types."
            )
        return self._indirect("total_site_heat_integration", **kwargs)

    def _indirect(
        self,
        surface: str,
        *,
        zone: str | Zone | None = None,
        include_subzones: bool = False,
        period_id: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> BaseTargetModel:
        return self._execute(
            surface=surface,
            target_id=TargetType.II.value,
            zone=zone,
            options=options,
            configuration=None,
            include_subzones=include_subzones,
            period_id=period_id,
            indirect_service=indirect_heat_integration_service,
        )

    def all_heat_integration(
        self,
        *,
        zone: str | Zone | None = None,
        include_subzones: bool | None = None,
        period_id: str | None = None,
        options: Mapping[str, Any] | None = None,
        base_target: BaseTargetModel | None = None,
    ) -> TargetOutput:
        """Run integration, or allocate utilities on an explicit frozen HPR basis."""
        from ...workflows.residual_utility import residual_basis

        if base_target is not None:
            residual = resolve_hpr_residual_case(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                include_subzones=include_subzones,
                options=options,
            )
            return residual.target.all_heat_integration()
        is_residual = residual_basis(self._problem) is not None
        if include_subzones is None:
            include_subzones = not is_residual
        if is_residual:
            self.direct_heat_integration(
                zone=zone,
                include_subzones=include_subzones,
                period_id=period_id,
                options=options,
            )
            return deepcopy(self._problem._results)
        return self._all_heat_integration(
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    @target_transaction
    def _all_heat_integration(
        self,
        *,
        zone: str | Zone | None = None,
        include_subzones: bool = True,
        period_id: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> TargetOutput:
        runtime, config_overrides = self._runtime(
            options=options,
            period_id=period_id,
        )
        root = self._problem._build_execution_master_zone()
        selected = self._problem._resolve_target_zone(zone, master_zone=root)
        with temporary_zone_configuration(root, config_overrides):
            if include_subzones:
                result = self._problem._run_targeting_for_zone_and_subzones(
                    zone=selected,
                    direct_service_func=direct_heat_integration_service,
                    indirect_service_func=indirect_heat_integration_service,
                    options=runtime,
                )
            else:
                self._problem._execute_targeting(
                    target_id=TargetType.DI.value,
                    application_zone=selected,
                    options=runtime,
                    include_subzones=False,
                    direct_service_func=direct_heat_integration_service,
                    indirect_service_func=indirect_heat_integration_service,
                )
                result = self._problem._results
        # Its aggregate target sums the zones below, so they need no word.
        warn_on_default_utility_duty(
            selected.targets.values(), zones={selected.address: selected}
        )
        warn_on_cooling_water_without_duty(selected.targets.values())
        self._problem._record_target_run(
            "all_heat_integration",
            options={**config_overrides, **runtime},
            zone_name=zone.name if hasattr(zone, "name") else zone,
            include_subzones=include_subzones,
        )
        return result

    def _hpr(
        self,
        *,
        surface: str,
        cycle: HeatPumpAndRefrigerationCycle | str,
        is_heat_pump: bool,
        is_utility: bool,
        zone: str | Zone | None = None,
        include_subzones: bool = False,
        period_id: str | None = None,
        options: Mapping[str, Any] | None = None,
        load_fraction: float | None = None,
        load_duty: float | None = None,
        period_loads: Mapping[str, float] | None = None,
        condensers: int | None = None,
        evaporators: int | None = None,
        minimum_approach_temperature: float | None = None,
        maximum_restarts: int | None = None,
        maximum_iterations: int | None = None,
        maximum_evaluations: int | None = None,
        extra_configuration: Mapping[str, Any] | None = None,
        simulation_backend: str | None = None,
        record_options: Mapping[str, Any] | None = None,
    ) -> BaseTargetModel:
        require_available(f"target.{surface}")
        normalized_backend = (
            None
            if simulation_backend is None
            else normalize_hpr_simulation_backend(simulation_backend)
        )
        family = family_value(cycle)
        # A TESPy target keeps the search from restarts.
        if normalized_backend != "tespy" and family_handlers(family).kink_searched:
            _refuse_restart_settings(maximum_restarts, options)
            _warn_of_restart_settings(self._problem.to_problem_json().get("options"))
        configuration = {"HPR_TYPE": family}

        # A duty typed in a call is in the case's heat flow unit, as its
        # streams' are; HPR_LOAD_DUTY is in kW. Every public call comes here
        # once with the duty as it was typed.
        def in_kilowatts(duty):
            config = self._problem._require_prepared_root_zone().config
            return float(
                standardise_input_value(duty, field_name="heat_flow", config=config)
            )

        named = _load_options(
            load_fraction=load_fraction,
            load_duty=None if load_duty is None else in_kilowatts(load_duty),
            period_loads=None
            if period_loads is None
            else {key: in_kilowatts(duty) for key, duty in period_loads.items()},
        )
        if named:
            refuse_a_fraction_beside(named["HPR_LOAD_MODE"], options or {})
        configuration.update(named)
        for key, value in (
            ("HPR_N_COND", condensers),
            ("HPR_N_EVAP", evaporators),
            ("HPR_DT_CONT", minimum_approach_temperature),
            ("HPR_MAX_MULTISTART", maximum_restarts),
        ):
            _set_if_not_none(configuration, key, value)
        configuration.update(dict(extra_configuration or {}))
        direct_service = (
            direct_heat_pump_service if is_heat_pump else direct_refrigeration_service
        )
        indirect_service = (
            indirect_heat_pump_service
            if is_heat_pump
            else indirect_refrigeration_service
        )
        target_id = (
            TargetType.IHP.value
            if is_heat_pump and is_utility
            else TargetType.IR.value
            if not is_heat_pump and is_utility
            else TargetType.DHP.value
            if is_heat_pump
            else TargetType.DR.value
        )
        runtime_options = dict(options or {})
        if maximum_iterations is not None:
            runtime_options["maximum_iterations"] = maximum_iterations
        if maximum_evaluations is not None:
            runtime_options["maximum_evaluations"] = maximum_evaluations
        if {
            "maximum_iterations",
            "maximum_evaluations",
        } & runtime_options.keys():
            budget = HPRSearchBudget(
                maximum_iterations=runtime_options.get("maximum_iterations", 300),
                maximum_evaluations=runtime_options.get(
                    "maximum_evaluations", 1_000_000
                ),
            )
            runtime_options.update(
                maximum_iterations=budget.maximum_iterations,
                maximum_evaluations=budget.maximum_evaluations,
            )
        if normalized_backend is not None:
            runtime_options["simulation_backend"] = normalized_backend
        # The search may lower a count that neither the call nor the case's
        # options, which hold only the keys set, give.
        free = {
            name: key
            for name, count, key in (
                ("condensers", condensers, "HPR_N_COND"),
                ("evaporators", evaporators, "HPR_N_EVAP"),
            )
            if count is None and key not in runtime_options
        }
        if free:
            given = self._problem.to_problem_json().get("options") or {}
            free = {name: key for name, key in free.items() if key not in given}
        if free:
            runtime_options["_free_level_counts"] = tuple(free)
        return self._execute(
            surface=surface,
            target_id=target_id,
            zone=zone,
            options=runtime_options,
            configuration=configuration,
            include_subzones=include_subzones,
            period_id=period_id,
            direct_service=None if is_utility else direct_service,
            indirect_service=indirect_service if is_utility else None,
            record_options=record_options,
        )

    def _fluid_set_runs(
        self,
        surface: str,
        arguments: Mapping[str, Any],
        *,
        methods,
        is_heat_pumping: bool,
    ):
        """Run ``surface`` once per fluid set the screened refrigerants propose."""
        arguments = {k: v for k, v in arguments.items() if k != "self"}
        # Typed load, levels and search run as their flat arguments.
        load, levels, search = _hpr_models(
            arguments.pop("load"),
            arguments.pop("levels"),
            arguments.pop("search"),
            **{key: arguments.pop(key) for key in _FLAT_HPR_FIELDS},
        )
        load = None if load is None else HprLoad.model_validate(load)
        levels = HprLevels.model_validate(levels)
        search = HprSearchLimits.model_validate(search)
        for key, (model, field) in _FLAT_HPR_FIELDS.items():
            source = {"load": load, "levels": levels, "search": search}[model]
            arguments[key] = None if source is None else getattr(source, field)
        if arguments.get("mvr_fluids") is not None:
            raise ValueError(
                "mvr_fluids names the vapour compression fluids, which the "
                "screened fluid sets choose; drop mvr_fluids."
            )
        plan = plan_fluid_set_runs(
            arguments.pop("refrigerants"),
            methods=methods,
            is_heat_pumping=is_heat_pumping,
            condensers=arguments.pop("condensers"),
            evaporators=arguments.pop("evaporators"),
            mvr_stages=arguments.pop("mvr_stages", None),
        )
        method = getattr(self, surface)

        # A screened set names each stage's fluid, so it runs unsorted: a
        # sorted list is a set of candidates each stage chooses from.
        if "sort_refrigerants" in arguments:
            arguments["sort_refrigerants"] = False

        def run(fluids, condensers, evaporators, mvr_stages):
            if mvr_stages is not None:
                arguments["mvr_stages"] = mvr_stages
            return method(
                **arguments,
                refrigerants=fluids,
                condensers=condensers,
                evaporators=evaporators,
            )

        return self._run_fluid_sets(plan, run, arguments.get("zone"))

    @_one_call()
    def _run_fluid_sets(self, plan, run, zone):
        """Run each planned fluid set for ``zone`` with ``run(fluids,
        condensers, evaporators, mvr_stages)``, then hold the state of the run the
        result reports ``best`` (adoption row 6), or the state before any
        run when none succeeded; in a call for every period, that of the last
        run."""
        start = (snapshot_problem(self._problem), dict(self._problem._period_states))
        # Each successful run's state, by its target, to go back to the best.
        states = {}

        def solve(item):
            target = run(
                list(item.fluids), item.condensers, item.evaporators, item.mvr_stages
            )
            if target is None:
                # Only zones below have an answer.
                own = resolve_target_zone(self._problem, zone)
                raise next(reversed(own.unanswered.values()))
            if target.hpr_success:
                states[id(target)] = (
                    snapshot_problem(self._problem),
                    dict(self._problem._period_states),
                )
            return target

        result = run_fluid_sets(plan, solve)
        best = result.best
        if best is None and for_every_period():
            # The year reads from the period's state why it has no machine.
            return result
        snapshot, period_states = (
            start if best is None else states.get(id(best.target), start)
        )
        commit_problem(self._problem, snapshot)
        self._problem._last_run_all_periods = snapshot._last_run_all_periods
        self._problem._period_states = period_states
        return result

    def heat_pump_and_refrigeration(
        self,
        cycle: str = "carnot",
        *,
        duty: str = "heat_pump",
        topology: str | None = None,
        placement: str = "process",
        load=None,
        levels=None,
        cycle_options=None,
        search=None,
        zone=None,
        include_subzones: bool = False,
        period_id: str | None = None,
        options=None,
        request=None,
    ) -> BaseTargetModel | HprFluidSetRunsResult:
        """Target a heat pump or refrigeration cycle of any registered kind.

        ``cycle`` is a registered cycle id (``target.hpr_cycles``):
        ``"carnot"``, ``"vapour_compression"``, ``"mvr"`` or ``"brayton"``.
        ``duty`` is ``"heat_pump"`` or ``"refrigeration"``; ``topology``
        (``"cascade"`` or ``"parallel"``) defaults to the cycle's own;
        ``placement`` is ``"process"`` (direct) or ``"utility"`` (indirect).
        ``load`` (``HprLoad``: exactly one of ``fraction``, ``duty`` or
        ``period_loads``), ``levels`` (``HprLevels``), ``cycle_options`` (the
        cycle's own options model) and ``search`` (``HprSearchLimits``) take
        the models or mappings of their fields. ``request`` passes all of it
        as one ``HprTargetRequest`` instead. Screened refrigerants run once
        per proposed fluid set, as the named methods do.
        """
        if options is not None and _GATEWAY_REPLAY_KEY in options:
            # A recorded run replayed: its cycle, duty, topology and placement.
            options = dict(options)
            recorded = options.pop(_GATEWAY_REPLAY_KEY)
            cycle, duty = recorded["cycle"], recorded["duty"]
            topology, placement = recorded["topology"], recorded["placement"]
        if request is None:
            request = HprTargetRequest.model_validate(
                {
                    "cycle": cycle,
                    "duty": duty,
                    "topology": topology,
                    "placement": placement,
                    "load": load,
                    "levels": levels,
                    "cycle_options": cycle_options,
                    "search": search,
                    "include_subzones": include_subzones,
                    "period_id": period_id,
                    "options": None if options is None else dict(options),
                }
            )
        else:
            request = HprTargetRequest.model_validate(request)
            zone = request.zone
            # all_periods passes each period as period_id beside the request.
            if period_id is not None:
                if request.period_id not in (None, period_id):
                    raise ValueError(
                        f"the request targets period {request.period_id!r}, but the "
                        f"call targets period {period_id!r}."
                    )
                request = request.model_copy(update={"period_id": period_id})
        spec = cycle_spec(request.cycle)
        legacy = _LEGACY_HPR_SURFACES.get((spec.id, request.duty))
        if not spec.available:
            if legacy is not None:
                require_available(f"target.{legacy}")
            raise NotImplementedError(f"The {spec.id} cycle is not available.")
        if request.duty not in spec.duties:
            raise ValueError(
                f"the {spec.id} cycle serves {', '.join(sorted(spec.duties))} only; "
                f"got duty {request.duty!r}."
            )
        topology = request.topology or spec.default_topology
        if topology not in spec.topologies:
            raise ValueError(
                f"the {spec.id} cycle's topologies are "
                f"{', '.join(spec.topologies)}; got {topology!r}."
            )
        chosen = request.cycle_options or spec.options_model()
        if not isinstance(chosen, spec.options_model):
            try:
                # The request already checked the options name this cycle.
                fields = chosen if isinstance(chosen, dict) else chosen.model_dump()
                chosen = spec.options_model.model_validate(
                    {key: value for key, value in fields.items() if key != "cycle"}
                )
            except ValidationError as error:
                raise ValueError(
                    f"invalid options for the {spec.id} cycle: {error}"
                ) from error
        backend = getattr(chosen, "simulation_backend", None)
        if backend is not None:
            backend = normalize_hpr_simulation_backend(backend)
        if is_screened(getattr(chosen, "refrigerants", None)):
            if legacy is not None:
                return getattr(self, legacy)(
                    **_legacy_hpr_arguments(request, topology, chosen, zone)
                )
            return self._gateway_fluid_set_runs(spec, request, topology, chosen, zone)
        load = request.load
        levels = request.levels or HprLevels()
        limits = request.search or HprSearchLimits()
        target = self._hpr(
            surface=legacy or "heat_pump_and_refrigeration",
            cycle=spec.topologies[topology],
            is_heat_pump=request.duty == "heat_pump",
            is_utility=request.placement == "utility",
            zone=zone,
            include_subzones=request.include_subzones,
            period_id=request.period_id,
            options=request.options,
            load_fraction=None if load is None else load.fraction,
            load_duty=None if load is None else load.duty,
            period_loads=None if load is None else load.period_loads,
            condensers=levels.condensers,
            evaporators=levels.evaporators,
            minimum_approach_temperature=levels.minimum_approach_temperature,
            maximum_restarts=limits.restarts,
            maximum_iterations=limits.iterations,
            maximum_evaluations=limits.evaluations,
            extra_configuration=spec.to_configuration(chosen),
            simulation_backend=backend,
            # A recorded run replays through its surface, the gateway reading
            # its cycle, duty, topology and placement back from here.
            record_options={
                _GATEWAY_REPLAY_KEY: {
                    "cycle": spec.id,
                    "duty": request.duty,
                    "topology": topology,
                    "placement": request.placement,
                }
            },
        )
        if spec.id == "carnot":
            _warn_of_idle_levels(target)
            _warn_of_unserved_cooling(target)
        _warn_of_reject_below_ambient(target)
        _warn_of_exhausted_budget(target, limits.evaluations)
        return target

    def _gateway_fluid_set_runs(self, spec, request, topology, cycle_options, zone):
        """Run a cycle with no named method once per screened fluid set."""
        methods = spec.screening_methods.get(topology)
        if not methods:
            raise ValueError(
                f"the {spec.id} cycle has no fluid-set screening for the "
                f"{topology} topology; pass a list of refrigerants."
            )
        if getattr(cycle_options, "mvr_fluids", None) is not None:
            raise ValueError(
                "mvr_fluids names the vapour compression fluids, which the "
                "screened fluid sets choose; drop mvr_fluids."
            )
        levels = request.levels or HprLevels()
        plan = plan_fluid_set_runs(
            cycle_options.refrigerants,
            methods=methods,
            is_heat_pumping=request.duty == "heat_pump",
            condensers=levels.condensers,
            evaporators=levels.evaporators,
            mvr_stages=getattr(cycle_options, "mvr_stages", None),
        )

        def run(fluids, condensers, evaporators, mvr_stages):
            update = {"refrigerants": fluids}
            # Each screened set names each stage's fluid, so it runs unsorted.
            if "sort_refrigerants" in type(cycle_options).model_fields:
                update["sort_refrigerants"] = False
            if mvr_stages is not None:
                update["mvr_stages"] = mvr_stages
            return self.heat_pump_and_refrigeration(
                spec.id,
                duty=request.duty,
                topology=topology,
                placement=request.placement,
                load=request.load,
                levels=levels.model_copy(
                    update={"condensers": condensers, "evaporators": evaporators}
                ),
                cycle_options=cycle_options.model_copy(update=update),
                search=request.search,
                zone=zone,
                include_subzones=request.include_subzones,
                period_id=request.period_id,
                options=request.options,
            )

        return self._run_fluid_sets(plan, run, zone)

    def hpr_cycles(self) -> HprCycleCatalog:
        """Every registered heat pump and refrigeration cycle.

        Each entry gives the cycle's id and label, the duties it serves, its
        topologies and default, whether it is available and runs across all
        periods, its optional dependencies, and the JSON Schema of its
        options model, from which a client can build the cycle's form.
        """
        return HprCycleCatalog(
            cycles=tuple(
                HprCycleInfo(
                    id=spec.id,
                    label=spec.label,
                    duties=tuple(sorted(spec.duties)),
                    topologies=tuple(spec.topologies),
                    default_topology=spec.default_topology,
                    available=spec.available,
                    all_periods=spec.all_periods,
                    dependencies=spec.dependencies,
                    options_schema=spec.options_model.model_json_schema(),
                )
                for spec in registered_cycles()
            )
        )

    @_refusing_unused(CarnotCycleOptions)
    def carnot_heat_pump(
        self,
        *,
        is_utility_heat_pump: bool = False,
        is_cascade_cycle: bool = True,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        period_loads=None,
        condensers=None,
        evaporators=None,
        second_law_efficiency=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
        load=None,
        levels=None,
        search=None,
    ) -> BaseTargetModel:
        """Target a heat pump of ideal (Carnot) cycles.

        A shortcut for ``heat_pump_and_refrigeration("carnot", duty="heat_pump")``:
        on the process, or on the utility system with ``is_utility_heat_pump``; a
        cascade of cycles, or parallel ones with ``is_cascade_cycle=False``. It
        serves ``load_fraction`` (``HPR_LOAD_FRACTION``, default 1.0) of the
        available heating, or ``load_duty``, or ``period_loads`` (each in
        ``INPUT_UNIT_HEAT_FLOW`` unless it carries a unit), with
        ``condensers`` and ``evaporators`` levels. Counts that neither the call
        nor the case (``HPR_N_COND``, ``HPR_N_EVAP``) gives are at most 3 and 2:
        fewer are searched as well and the cheapest machine is kept.
        ``maximum_*`` bound the search at each count.
        ``load`` (``HprLoad``), ``levels`` (``HprLevels``) and ``search``
        (``HprSearchLimits``, for example ``HprSearchLimits.screening()``)
        take the same as models or mappings, in place of their flat arguments.
        """
        load, levels, search = _hpr_models(
            load,
            levels,
            search,
            load_fraction=load_fraction,
            load_duty=load_duty,
            period_loads=period_loads,
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
            maximum_restarts=maximum_restarts,
            maximum_iterations=maximum_iterations,
            maximum_evaluations=maximum_evaluations,
        )
        return self.heat_pump_and_refrigeration(
            "carnot",
            duty="heat_pump",
            topology="cascade" if is_cascade_cycle else "parallel",
            placement="utility" if is_utility_heat_pump else "process",
            load=load,
            levels=levels,
            cycle_options=CarnotCycleOptions(
                second_law_efficiency=second_law_efficiency,
            ),
            search=search,
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    @_refusing_unused(CarnotCycleOptions)
    def carnot_refrigeration(
        self,
        *,
        is_utility_refrigeration: bool = False,
        is_cascade_cycle: bool = True,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        period_loads=None,
        condensers=None,
        evaporators=None,
        second_law_efficiency=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
        load=None,
        levels=None,
        search=None,
    ) -> BaseTargetModel:
        """Target refrigeration of ideal (Carnot) cycles.

        A shortcut for ``heat_pump_and_refrigeration("carnot",
        duty="refrigeration")``, with the arguments of ``carnot_heat_pump``; the
        load is a share of the cooling below ambient, taken from its cold end.
        """
        load, levels, search = _hpr_models(
            load,
            levels,
            search,
            load_fraction=load_fraction,
            load_duty=load_duty,
            period_loads=period_loads,
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
            maximum_restarts=maximum_restarts,
            maximum_iterations=maximum_iterations,
            maximum_evaluations=maximum_evaluations,
        )
        return self.heat_pump_and_refrigeration(
            "carnot",
            duty="refrigeration",
            topology="cascade" if is_cascade_cycle else "parallel",
            placement="utility" if is_utility_refrigeration else "process",
            load=load,
            levels=levels,
            cycle_options=CarnotCycleOptions(
                second_law_efficiency=second_law_efficiency,
            ),
            search=search,
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    @_refusing_unused(VapourCompressionCycleOptions)
    def vapour_compression_heat_pump(
        self,
        *,
        is_utility_heat_pump: bool = False,
        is_cascade_cycle: bool = True,
        refrigerants=None,
        initialize_from_carnot=None,
        sort_refrigerants=None,
        simulation_backend="coolprop",
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        period_loads=None,
        condensers=None,
        evaporators=None,
        compressor_efficiency=None,
        compressor_model=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
        load=None,
        levels=None,
        search=None,
    ) -> BaseTargetModel | HprFluidSetRunsResult:
        """Target a heat pump of vapour-compression cycles.

        A shortcut for ``heat_pump_and_refrigeration("vapour_compression",
        duty="heat_pump")``: CoolProp (or ``simulation_backend="tespy"``) cycles of
        ``refrigerants`` (``HPR_REFRIGERANTS``, default water and ammonia), a
        cascade or, with ``is_cascade_cycle=False``, parallel, started from the
        Carnot design unless ``initialize_from_carnot`` is False. Load and levels
        are as for ``carnot_heat_pump``; parallel cycles are searched with fewer
        levels only when the most find no machine, and a TESPy target takes one
        condenser and one evaporator. A screen of several refrigerants returns
        an ``HprFluidSetRunsResult``.
        """
        if is_screened(refrigerants):
            return self._fluid_set_runs(
                "vapour_compression_heat_pump",
                locals(),
                methods=cycle_spec("vapour_compression").screening_methods[
                    "cascade" if is_cascade_cycle else "parallel"
                ],
                is_heat_pumping=True,
            )
        simulation_backend = normalize_hpr_simulation_backend(simulation_backend)
        load, levels, search = _hpr_models(
            load,
            levels,
            search,
            load_fraction=load_fraction,
            load_duty=load_duty,
            period_loads=period_loads,
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
            maximum_restarts=maximum_restarts,
            maximum_iterations=maximum_iterations,
            maximum_evaluations=maximum_evaluations,
        )
        return self.heat_pump_and_refrigeration(
            "vapour_compression",
            duty="heat_pump",
            topology="cascade" if is_cascade_cycle else "parallel",
            placement="utility" if is_utility_heat_pump else "process",
            load=load,
            levels=levels,
            cycle_options=VapourCompressionCycleOptions(
                compressor_efficiency=compressor_efficiency,
                refrigerants=refrigerants,
                initialize_from_carnot=initialize_from_carnot,
                sort_refrigerants=sort_refrigerants,
                compressor_model=compressor_model,
                simulation_backend=simulation_backend,
            ),
            search=search,
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    @_refusing_unused(VapourCompressionCycleOptions)
    def vapour_compression_refrigeration(
        self,
        *,
        is_utility_refrigeration: bool = False,
        is_cascade_cycle: bool = True,
        refrigerants=None,
        initialize_from_carnot=None,
        sort_refrigerants=None,
        simulation_backend="coolprop",
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        period_loads=None,
        condensers=None,
        evaporators=None,
        compressor_efficiency=None,
        compressor_model=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
        load=None,
        levels=None,
        search=None,
    ) -> BaseTargetModel | HprFluidSetRunsResult:
        """Target vapour-compression refrigeration.

        A shortcut for ``heat_pump_and_refrigeration("vapour_compression",
        duty="refrigeration")``, with the arguments of
        ``vapour_compression_heat_pump``; ``refrigerants`` defaults to
        ``HPR_REFRIGERANTS``, and a screen of several returns an
        ``HprFluidSetRunsResult``.
        """
        if is_screened(refrigerants):
            return self._fluid_set_runs(
                "vapour_compression_refrigeration",
                locals(),
                methods=cycle_spec("vapour_compression").screening_methods[
                    "cascade" if is_cascade_cycle else "parallel"
                ],
                is_heat_pumping=False,
            )
        simulation_backend = normalize_hpr_simulation_backend(simulation_backend)
        load, levels, search = _hpr_models(
            load,
            levels,
            search,
            load_fraction=load_fraction,
            load_duty=load_duty,
            period_loads=period_loads,
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
            maximum_restarts=maximum_restarts,
            maximum_iterations=maximum_iterations,
            maximum_evaluations=maximum_evaluations,
        )
        return self.heat_pump_and_refrigeration(
            "vapour_compression",
            duty="refrigeration",
            topology="cascade" if is_cascade_cycle else "parallel",
            placement="utility" if is_utility_refrigeration else "process",
            load=load,
            levels=levels,
            cycle_options=VapourCompressionCycleOptions(
                compressor_efficiency=compressor_efficiency,
                refrigerants=refrigerants,
                initialize_from_carnot=initialize_from_carnot,
                sort_refrigerants=sort_refrigerants,
                compressor_model=compressor_model,
                simulation_backend=simulation_backend,
            ),
            search=search,
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    def brayton_heat_pump(
        self,
        *,
        is_utility_heat_pump: bool = False,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        compressor_efficiency=None,
        expander_efficiency=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
    ) -> BaseTargetModel:
        """Target a heat pump of Brayton (gas) cycles: a shortcut for
        ``heat_pump_and_refrigeration("brayton", duty="heat_pump")``. Under
        development: it raises ``NotImplementedError`` until the Brayton solver
        is complete.
        """
        return self.heat_pump_and_refrigeration(
            "brayton",
            duty="heat_pump",
            placement="utility" if is_utility_heat_pump else "process",
            load=_legacy_load(load_fraction, load_duty, None),
            levels=HprLevels(minimum_approach_temperature=minimum_approach_temperature),
            cycle_options=BraytonCycleOptions(
                compressor_efficiency=compressor_efficiency,
                expander_efficiency=expander_efficiency,
            ),
            search=HprSearchLimits(
                restarts=maximum_restarts,
                iterations=maximum_iterations,
                evaluations=maximum_evaluations,
            ),
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    def brayton_refrigeration(
        self,
        *,
        is_utility_refrigeration: bool = False,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        compressor_efficiency=None,
        expander_efficiency=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
    ) -> BaseTargetModel:
        """Target refrigeration of Brayton (gas) cycles: a shortcut for
        ``heat_pump_and_refrigeration("brayton", duty="refrigeration")``. Under
        development: it raises ``NotImplementedError`` until the Brayton solver
        is complete.
        """
        return self.heat_pump_and_refrigeration(
            "brayton",
            duty="refrigeration",
            placement="utility" if is_utility_refrigeration else "process",
            load=_legacy_load(load_fraction, load_duty, None),
            levels=HprLevels(minimum_approach_temperature=minimum_approach_temperature),
            cycle_options=BraytonCycleOptions(
                compressor_efficiency=compressor_efficiency,
                expander_efficiency=expander_efficiency,
            ),
            search=HprSearchLimits(
                restarts=maximum_restarts,
                iterations=maximum_iterations,
                evaluations=maximum_evaluations,
            ),
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    def mvr_heat_pump(
        self,
        *,
        is_utility_heat_pump: bool = False,
        refrigerants=None,
        mvr_fluids=None,
        mvr_compressor_efficiency=None,
        mvr_compressor_model=None,
        compressor_model=None,
        mvr_stages=None,
        motor_efficiency=None,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        load_fraction=None,
        load_duty=None,
        period_loads=None,
        condensers=None,
        evaporators=None,
        minimum_approach_temperature=None,
        maximum_restarts=None,
        maximum_iterations=None,
        maximum_evaluations=None,
        load=None,
        levels=None,
        search=None,
    ) -> BaseTargetModel | HprFluidSetRunsResult:
        """Target a heat pump with mechanical vapour recompression stages.

        A shortcut for ``heat_pump_and_refrigeration("mvr")``: closed cycles of
        ``refrigerants`` lift heat to the MVR stages of ``mvr_fluids``, with load
        and levels as for ``carnot_heat_pump``, but fewer levels are searched
        only when the most find no machine. A screen of several refrigerants
        returns an ``HprFluidSetRunsResult``.
        """
        if is_screened(refrigerants):
            return self._fluid_set_runs(
                "mvr_heat_pump",
                locals(),
                methods=cycle_spec("mvr").screening_methods["cascade"],
                is_heat_pumping=True,
            )
        load, levels, search = _hpr_models(
            load,
            levels,
            search,
            load_fraction=load_fraction,
            load_duty=load_duty,
            period_loads=period_loads,
            condensers=condensers,
            evaporators=evaporators,
            minimum_approach_temperature=minimum_approach_temperature,
            maximum_restarts=maximum_restarts,
            maximum_iterations=maximum_iterations,
            maximum_evaluations=maximum_evaluations,
        )
        return self.heat_pump_and_refrigeration(
            "mvr",
            placement="utility" if is_utility_heat_pump else "process",
            load=load,
            levels=levels,
            cycle_options=MvrCycleOptions(
                refrigerants=refrigerants,
                mvr_fluids=mvr_fluids,
                mvr_compressor_efficiency=mvr_compressor_efficiency,
                mvr_compressor_model=mvr_compressor_model,
                compressor_model=compressor_model,
                mvr_stages=mvr_stages,
                motor_efficiency=motor_efficiency,
            ),
            search=search,
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
        )

    def _orc(
        self,
        *,
        surface: str,
        model: str,
        zone,
        include_subzones,
        period_id,
        options,
        configuration: dict[str, Any],
        maximum_iterations,
    ):
        require_available(f"target.{surface}")
        runtime_options = dict(options or {})
        configuration = {"ORC_MODEL": model, **configuration}
        if maximum_iterations is not None:
            if int(maximum_iterations) < 1:
                raise ValueError("maximum_iterations must be at least 1.")
            runtime_options["maximum_iterations"] = int(maximum_iterations)
        return self._execute(
            surface=surface,
            target_id=TargetType.DORC.value,
            zone=zone,
            options=runtime_options,
            configuration=configuration,
            include_subzones=include_subzones,
            period_id=period_id,
            direct_service=direct_orc_service,
        )

    @staticmethod
    def _orc_configuration(**values) -> dict[str, Any]:
        keys = {
            "stages": "ORC_N_STAGES",
            "second_law_efficiency": "ORC_ETA_II_CARNOT",
            "condensing_temperature": "ORC_T_COND",
            "minimum_lift": "ORC_MIN_LIFT",
            "minimum_approach_temperature": "ORC_DT_CONT",
            "load_fraction": "ORC_LOAD_FRACTION",
            "maximum_restarts": "ORC_MAX_MULTISTART",
            "fluids": "ORC_FLUIDS",
            "turbine_efficiency": "ORC_ETA_TURBINE",
            "pump_efficiency": "ORC_ETA_PUMP",
            "maximum_superheat": "ORC_MAX_SUPERHEAT",
            "recuperator": "ORC_RECUPERATOR_ENABLED",
            "recuperator_approach_temperature": "ORC_DT_RECUPERATOR",
        }
        configuration: dict[str, Any] = {}
        for name, value in values.items():
            if name == "fluids" and isinstance(value, str):
                value = [value]
            _set_if_not_none(configuration, keys[name], value)
        return configuration

    def carnot_orc(
        self,
        *,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        stages=None,
        second_law_efficiency=None,
        condensing_temperature=None,
        minimum_lift=None,
        minimum_approach_temperature=None,
        load_fraction=None,
        maximum_restarts=None,
        maximum_iterations=None,
    ) -> BaseTargetModel:
        """Target an organic Rankine cycle on the surplus below the pinch.

        Parallel ORC units (``stages``, default 1) take heat from the
        process's grand composite curve below the pinch and condense at
        ``condensing_temperature`` (degC). Each unit's power is
        ``second_law_efficiency`` times its Carnot power. The design
        minimises the total annual cost change: annualised ORC capital, less
        the value of the power, plus the change in cooling. Hot utility is
        unchanged. Where there is no surplus below the pinch, or one too cold,
        or no ORC pays, the target is the case without one, with a warning and
        the reason in ``no_machine_reason``.

        On a multiperiod problem with ``ORC_MULTIPERIOD_OPTIMIZATION_ENABLED``
        one machine serves every period: each unit evaporates at one
        temperature and is sized to its peak duty. The target for
        ``period_id`` reports that period's operation of it, the installed
        capital, and the year's cost (power and cooling weighted by the
        period weights). Otherwise each period is a machine of its own.
        """
        return self._orc(
            surface="carnot_orc",
            model="carnot",
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
            configuration=self._orc_configuration(
                stages=stages,
                second_law_efficiency=second_law_efficiency,
                condensing_temperature=condensing_temperature,
                minimum_lift=minimum_lift,
                minimum_approach_temperature=minimum_approach_temperature,
                load_fraction=load_fraction,
                maximum_restarts=maximum_restarts,
            ),
            maximum_iterations=maximum_iterations,
        )

    def organic_rankine_cycle(
        self,
        *,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        fluids=None,
        stages=None,
        turbine_efficiency=None,
        pump_efficiency=None,
        maximum_superheat=None,
        recuperator=None,
        recuperator_approach_temperature=None,
        condensing_temperature=None,
        minimum_lift=None,
        minimum_approach_temperature=None,
        load_fraction=None,
        maximum_restarts=None,
        maximum_iterations=None,
    ) -> BaseTargetModel:
        """Target a simulated (CoolProp) ORC on the surplus below the pinch.

        Like :meth:`carnot_orc`, but each unit is a subcritical Rankine cycle
        with a pump, an evaporator that preheats, evaporates and optionally
        superheats, a turbine, an optional ``recuperator`` and a condenser.
        Each of ``fluids`` (default ``ORC_FLUIDS``) is searched in turn, all
        units using it, starting from the Carnot design, and the cheapest is
        kept. Evaporation stays 5 K below the fluid's critical temperature.

        With ``ORC_MULTIPERIOD_OPTIMIZATION_ENABLED`` on a multiperiod
        problem, one machine serves every period as for :meth:`carnot_orc`:
        each unit's cycle (fluid, evaporating temperature, superheat) is fixed
        and runs at part load where a period offers less.
        """
        return self._orc(
            surface="organic_rankine_cycle",
            model="simulated",
            zone=zone,
            include_subzones=include_subzones,
            period_id=period_id,
            options=options,
            configuration=self._orc_configuration(
                fluids=fluids,
                stages=stages,
                turbine_efficiency=turbine_efficiency,
                pump_efficiency=pump_efficiency,
                maximum_superheat=maximum_superheat,
                recuperator=recuperator,
                recuperator_approach_temperature=recuperator_approach_temperature,
                condensing_temperature=condensing_temperature,
                minimum_lift=minimum_lift,
                minimum_approach_temperature=minimum_approach_temperature,
                load_fraction=load_fraction,
                maximum_restarts=maximum_restarts,
            ),
            maximum_iterations=maximum_iterations,
        )

    def heat_exchanger_area_and_cost(
        self,
        *,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        annual_operating_hours=None,
        exchanger_fixed_cost=None,
        area_cost_coefficient=None,
        area_cost_exponent=None,
        discount_rate=None,
        service_life_years=None,
    ) -> BaseTargetModel:
        """Target the heat exchanger area and capital cost of direct integration.

        The keyword arguments override ``COSTING_*`` options for this call: the
        annual operating hours, an exchanger's fixed and area cost (coefficient
        and exponent), the discount rate and the service life.

        On a site the target pools the streams of every zone as if they could
        all exchange heat directly. For zones that do not, target each zone and
        add their areas up instead.
        """
        configuration = {}
        for key, value in (
            ("COSTING_ANNUAL_OP_TIME", annual_operating_hours),
            ("COSTING_HX_UNIT_COST", exchanger_fixed_cost),
            ("COSTING_HX_AREA_COEFF", area_cost_coefficient),
            ("COSTING_HX_AREA_EXP", area_cost_exponent),
            ("COSTING_DISCOUNT_RATE", discount_rate),
            ("COSTING_SERVICE_LIFE", service_life_years),
        ):
            _set_if_not_none(configuration, key, value)
        runtime = dict(options or {})
        runtime["_calculate_area_cost"] = True
        return self._execute(
            surface="heat_exchanger_area_and_cost",
            target_id=TargetType.DI.value,
            zone=zone,
            options=runtime,
            configuration=configuration,
            include_subzones=include_subzones,
            period_id=period_id,
            direct_service=area_cost_targeting_service,
        )

    @target_transaction
    def _cogeneration(
        self,
        surface,
        model,
        *,
        efficiency=None,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        base_target=None,
    ):
        configuration = {"POWER_TURB_MODEL": model.value}
        _set_if_not_none(configuration, "POWER_MIN_EFF", efficiency)
        runtime = dict(options or {})
        if base_target is not None:
            runtime["base_target_type"] = validate_base_target(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                options=options,
            )
        root = self._problem._build_execution_master_zone()
        runtime, option_config = self._runtime(
            options=runtime, period_id=period_id, configuration=configuration
        )
        with temporary_zone_configuration(root, option_config):
            if base_target is not None:
                # The base stands as it was made; the call's own cost options
                # value the turbine on it.
                selected, _period = resolve_target_selection(self._problem, base_target)
                selected.targets[base_target.type].config.update_values(
                    **{
                        key: value
                        for key, value in option_config.items()
                        if key.startswith("COSTING_")
                    }
                )
            result = self._problem._execute_cogeneration_targeting(
                application_zone=zone,
                options=runtime,
                include_subzones=include_subzones,
                service_func=power_cogeneration_service,
            )
        self._problem._record_target_run(
            surface,
            options={**option_config, **runtime},
            zone_name=zone.name if hasattr(zone, "name") else zone,
            include_subzones=include_subzones,
        )
        return result

    def cogeneration(self, **kwargs) -> BaseTargetModel:
        """Target cogeneration from the utility system's steam levels with the
        Medina-Flores et al. (2010) turbine model. Keywords: ``zone``,
        ``include_subzones``, ``period_id``, ``options`` and ``base_target``.
        With no ``base_target`` the turbine stands on the zone's own heat
        target, solved when missing: Total Site for a site, community or
        region of several zones, Direct for a process or a unit operation. A
        heat pump's or refrigerator's target counts only when it is named.
        """
        return self._cogeneration("cogeneration", TurbineModel.MEDINA_FLORES, **kwargs)

    def sun_smith_cogeneration(self, **kwargs) -> BaseTargetModel:
        """Target cogeneration with the Sun and Smith (2015) turbine model; keywords
        as for ``cogeneration``. ``POWER_LOAD_FRACTION`` applies to this model only.
        """
        return self._cogeneration(
            "sun_smith_cogeneration", TurbineModel.SUN_SMITH, **kwargs
        )

    def varbanov_small_turbine_cogeneration(self, **kwargs) -> BaseTargetModel:
        """Target cogeneration with the Varbanov et al. (2004) correlation for
        turbines up to 2 MW a stage; keywords as for ``cogeneration``.
        """
        return self._cogeneration(
            "varbanov_small_turbine_cogeneration",
            TurbineModel.VARBANOV_SMALL,
            **kwargs,
        )

    def varbanov_large_turbine_cogeneration(self, **kwargs) -> BaseTargetModel:
        """Target cogeneration with the Varbanov et al. (2004) correlation for
        turbines above 2 MW a stage; keywords as for ``cogeneration``.
        """
        return self._cogeneration(
            "varbanov_large_turbine_cogeneration",
            TurbineModel.VARBANOV_LARGE,
            **kwargs,
        )

    def isentropic_cogeneration(self, *, efficiency, **kwargs) -> BaseTargetModel:
        """Target cogeneration with turbines of a fixed isentropic ``efficiency``
        (above 0, at most 1); other keywords as for ``cogeneration``.
        """
        if not 0.0 < float(efficiency) <= 1.0:
            raise ValueError("efficiency must be greater than 0 and at most 1.")
        return self._cogeneration(
            "isentropic_cogeneration",
            TurbineModel.ISENTROPIC,
            efficiency=efficiency,
            **kwargs,
        )

    @_one_call()
    def cogeneration_models(
        self, *, efficiency: float = 0.8, **kwargs
    ) -> dict[str, BaseTargetModel]:
        """Every turbine model's cogeneration target, by model: Medina-Flores
        (``cogeneration``), Sun-Smith, Varbanov small and large, and
        isentropic at ``efficiency``. The other keywords (``base_target``,
        ``zone``, ``period_id``, ``options``) go to each, so every model runs
        on the same base target. ``PinchProblem.compare`` tabulates them.
        """
        return {
            "Medina-Flores": self.cogeneration(**kwargs),
            "Sun-Smith": self.sun_smith_cogeneration(**kwargs),
            "Varbanov small": self.varbanov_small_turbine_cogeneration(**kwargs),
            "Varbanov large": self.varbanov_large_turbine_cogeneration(**kwargs),
            "isentropic": self.isentropic_cogeneration(efficiency=efficiency, **kwargs),
        }

    @target_transaction
    def exergy(
        self,
        *,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        base_target=None,
    ) -> BaseTargetModel:
        """Target the exergy of ``zone``'s streams and utilities, relative to
        ``ENV_TEMPERATURE``: the exergy each side supplies and takes, and the
        destruction of its heat recovery. With ``base_target``, on the case that
        target leaves: a heat pump's, a refrigerator's and an ORC's count the
        machine's own streams too. Without, on the zone's own heat target, as
        ``cogeneration``.
        """
        runtime = dict(options or {})
        if base_target is not None:
            runtime["base_target_type"] = validate_base_target(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                options=options,
            )
        runtime, config = self._runtime(options=runtime, period_id=period_id)
        root = self._problem._build_execution_master_zone()
        with temporary_zone_configuration(root, config):
            result = self._problem._execute_exergy_targeting(
                application_zone=zone,
                options=runtime,
                include_subzones=include_subzones,
                service_func=exergy_targeting_service,
            )
        self._problem._record_target_run(
            "exergy",
            options={**config, **runtime},
            zone_name=zone.name if hasattr(zone, "name") else zone,
            include_subzones=include_subzones,
        )
        return result

    def energy_transfer(
        self,
        *,
        zone=None,
        include_subzones=False,
        period_id=None,
        options=None,
        base_target=None,
    ) -> BaseTargetModel:
        """Build the energy transfer diagram of ``zone``: each operation's grand
        composite cascade on one temperature grid, stacked, with its heat surplus
        and deficit table. The base target is Indirect Integration, else Direct
        Integration, unless ``base_target`` picks one.
        """
        runtime = dict(options or {})
        if base_target is not None:
            selected, period_id = resolve_target_selection(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                options=options,
            )
            zone = selected.address
            runtime["base_target_type"] = validate_base_target(
                self._problem,
                base_target,
                zone=zone,
                period_id=period_id,
                options=options,
            )
        return self._execute(
            surface="energy_transfer",
            target_id=TargetType.ET.value,
            zone=zone,
            options=runtime,
            configuration=None,
            include_subzones=include_subzones,
            period_id=period_id,
            direct_service=energy_transfer_analysis_service,
            base_target=base_target,
        )

    def utility_placement(
        self,
        *,
        isothermal: int | None = None,
        sensible: int | None = None,
        zone=None,
        period_ids=None,
        maximum_duties=None,
        options=None,
        base_target: BaseTargetModel | None = None,
    ) -> PinchProblem:
        """Return a solved detached case containing the best utility set."""
        from ...workflows.utility_placement import run_problem_utility_placement

        if base_target is not None:
            residual = resolve_hpr_residual_case(
                self._problem,
                base_target,
                zone=zone,
                period_ids=period_ids,
            )
            return residual.target.utility_placement(
                isothermal=isothermal,
                sensible=sensible,
                maximum_duties=maximum_duties,
                options=options,
            )
        return run_problem_utility_placement(
            self._problem,
            isothermal=isothermal,
            sensible=sensible,
            zone=zone,
            period_ids=period_ids,
            maximum_duties=maximum_duties,
            options=options,
        )


class _TargetAccessorDescriptor:
    """Non-data descriptor exposing the explicit target accessor on instances."""

    @overload
    def __get__(
        self, obj: None, owner: type | None = None
    ) -> _TargetAccessorDescriptor: ...
    @overload
    def __get__(
        self, obj: PinchProblem, owner: type | None = None
    ) -> TargetAccessor: ...
    def __get__(
        self, obj: PinchProblem | None, owner: type | None = None
    ) -> TargetAccessor | _TargetAccessorDescriptor:
        if obj is None:
            return self
        return TargetAccessor(obj)
