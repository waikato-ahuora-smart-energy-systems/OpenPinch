"""Cases for designing a heat exchanger network with a heat pump in it."""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Any

import numpy as np

from ...analysis.economics import simple_payback
from ...analysis.heat_exchanger_networks.costing import rejected_heat_on
from ...analysis.heat_exchanger_networks.errors import WorkflowContractError
from ...analysis.heat_exchanger_networks.heat_pump_cost import (
    heat_pump_record,
    network_with_heat_pumps,
    with_exchanger_capital,
)
from ...analysis.heat_exchanger_networks.reporting.ranking import (
    HEAT_PUMP_OBJECTIVE,
    RANKED_AFTER_HEAT_PUMPS,
)
from ...analysis.heat_exchanger_networks.solver.arrays import heat_pump_stream_roles
from ...analysis.heat_pumps.cycles.registry import cycle_spec
from ...analysis.heat_pumps.design_point import design_point, period_points
from ...analysis.machine_approach import machine_multiplier
from ...analysis.targeting.context import without_pocket_heat
from ...analysis.targeting.utilities import AmbientRates, ambient_rates
from ...contracts.hpr import (
    HPRFailureSummary,
    HprLevels,
    HprLoad,
    HPRSearchBudget,
    HPRTargetingError,
)
from ...contracts.units import standardise_input_value
from ...domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    STEAM_PRICE_OPTION_KEYS,
    UTILITY_OPTION_KEYS,
)
from ...domain.enums import ProblemTableLabel
from .._problem.arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from .._problem.input.validation import InputValidationError
from .._problem.targeting.batch import answers_of_one_call
from .._problem.targeting.provenance import canonical_json
from .case_derivation import (
    _case_with_heat_pump_streams,
    _case_with_utility_heat_pump_zones,
    _require_heat_pump_site_target,
    _require_heat_pump_stream_support,
    heat_pump_stream_records,
    process_addresses,
)


@dataclass(frozen=True)
class HeatPumpDesignCase:
    """The case a heat pump network is designed on at one dt_cont multiplier.

    ``target`` is the heat pump target solved for that multiplier and
    ``case`` the problem with its streams. ``cooling`` is the cooling the process
    needs at that multiplier (kW), in each period from its coldest end up to each
    temperature; empty for a machine on the utility system.
    """

    multiplier: float
    target: Any
    case: Any
    record: Any = None
    cooling: tuple = ()


HEAT_PUMP_SNAP_K = 1e-4
"""How far (K) a heat pump stream may start or end from a process
temperature and be moved onto it."""


def _process_temperatures(problem) -> list[np.ndarray]:
    """The shifted temperatures (degC) the process streams of ``problem``,
    and their segments, start or end at, in each period in order."""
    root = problem._require_prepared_root_zone()
    found: list[list[float]] = [[] for _ in range(max(1, len(problem.period_ids)))]
    for group in (root.hot_streams, root.cold_streams):
        for _key, stream in group.items():
            for part in (stream, *(stream.segments if stream.has_segments else ())):
                for value in (
                    part.shifted_minimum_temperature,
                    part.shifted_maximum_temperature,
                ):
                    each = np.atleast_1d(np.asarray(value.value, dtype=float))
                    for period, temperatures in enumerate(found):
                        # One value holds in every period.
                        temperatures.append(float(each[period % each.size]))
    return [np.unique(np.asarray(values, dtype=float)) for values in found]


def _on_process_temperatures(case, process, *, approach: float):
    """``case`` with its heat pump streams on the process temperatures
    they lie beside.

    A converged target puts a level at a kink of the composite curves, a
    temperature a process stream starts or ends at, to the search's
    tolerance: 1e-5 K under it on the basic pinch case. A condenser that
    far under the temperature a cold stream ends at leaves that stream's
    last 1e-5 K to the hot utility, a second pinch at the condenser, and
    the case has no network. Each temperature of a condenser or evaporator
    stream within ``HEAT_PUMP_SNAP_K`` of a shifted temperature of
    ``process`` (the problem as the design sees it, without the heat pump)
    is moved onto it; ``approach`` (K) is the heat pump's own contribution
    there. The air's streams are left: they sit at the ambient temperature.
    """

    grids = _process_temperatures(process)
    if not all(grid.size for grid in grids):
        return case
    source = case.to_problem_json()

    def offset(temperature: float, sign: float, grid: np.ndarray) -> float | None:
        """The move that puts ``temperature`` on the temperature of ``grid``
        it lies beside (0 when it is on it); ``None`` when it lies beside
        none."""
        shifted = temperature + sign * approach
        nearest = float(grid[np.argmin(np.abs(grid - shifted))])
        return nearest - shifted if abs(nearest - shifted) <= HEAT_PUMP_SNAP_K else None

    for record in source["streams"]:
        role = (record.get("heat_pump") or {}).get("role")
        if role not in ("condenser", "evaporator"):
            continue
        # A condenser is a hot stream, shifted down by its contribution; an
        # evaporator a cold one, shifted up.
        sign = -1.0 if role == "condenser" else 1.0
        ends = [
            (part, key)
            for part in (record, *(record.get("segments") or ()))
            for key in ("t_supply", "t_target")
            if part.get(key) is not None
        ]
        if not ends:
            continue
        # The stream moves whole, each period by its own amount: the first
        # of its temperatures that lies beside a process temperature sets
        # the move. Moving one end of a 0.01 K stream alone would change the
        # span the problem table reads its duty over.
        periods = [
            [float(v) for v in part[key].get("values", [part[key].get("value")])]
            for part, key in ends
        ]
        # Each period against its own process temperatures; a stream given
        # one value for every period, against those of every period.
        own = (
            grids
            if len(periods[0]) == len(grids)
            else [np.unique(np.concatenate(grids))] * len(periods[0])
        )
        moves = [
            next(
                (m for m in (offset(t, sign, grid) for t in each) if m is not None),
                0.0,
            )
            for each, grid in zip(zip(*periods), own)
        ]
        for (part, key), values in zip(ends, periods):
            placed = [t + move for t, move in zip(values, moves)]
            part[key] = (
                {**part[key], "values": placed}
                if "values" in part[key]
                else {**part[key], "value": placed[0]}
            )
    return type(case)(source, project_name=case.project_name)


# The costing fields a target prices its electricity on.
_ELECTRICITY_KEYS = {
    "COSTING_HPR_ELE_PRICE": "hpr_ele_price",
    "COSTING_ELE_EMISSION_FACTOR": "ele_emission_factor",
}


def _at_the_designs_electricity(options, *, stored, costing) -> dict:
    """``options`` with the electricity price and emission factor of
    ``costing``, the design's own costing group, where they differ from the
    problem's ``stored`` ones. The heat pump call's own ``options`` win.

    The target bills every level at its utility's own price, as the networks
    are ranked, so nothing else is the design's to set.
    """
    out = dict(options or {})
    for key, field in _ELECTRICITY_KEYS.items():
        price = getattr(costing, field)
        if key not in out and price != getattr(stored, field):
            out[key] = float(price)
    return out


def _scaled(problem, multiplier: float):
    """A copy of ``problem`` as a design at ``multiplier`` sees it: its root
    zone multiplier scaled, and so every stream's and utility's contribution."""
    root = problem._require_prepared_root_zone()
    scaled = type(problem)(problem.to_problem_json(), project_name=problem.project_name)
    scaled.set_dt_cont_multiplier(float(root.dt_cont_multiplier) * float(multiplier))
    return scaled


def heat_pump_design_case(
    problem,
    multiplier: float,
    *,
    cycle: str = "carnot",
    duty: str = "heat_pump",
    load=None,
    levels=None,
    cycle_options=None,
    search=None,
    options=None,
    machine: str = "HP",
    cost_per_kw: float = 0.0,
    costing=None,
    placement: str = "process",
    asked=None,
) -> HeatPumpDesignCase:
    """The case for a heat pump design at ``multiplier``.

    The heat pump is targeted on a copy of ``problem`` whose root zone
    multiplier is scaled by ``multiplier``. The target scales the heat
    pump's own approach (``levels``' ``minimum_approach_temperature``, else
    ``HPR_DT_CONT``) and the air's by it, as every stream's contribution.
    Its streams go into ``problem`` itself at the approach as given, which
    the design at that multiplier then scales with every other
    stream's. ``duty``, ``load``, ``levels``, ``cycle_options``,
    ``search`` and ``options`` are those of
    ``target.heat_pump_and_refrigeration``: with ``duty`` "refrigeration"
    the machine is a refrigerator on the process, its streams marked so
    (row 10.9). A smaller try at the load that ``asked``, another machine's
    record, was asked for names that load as its own.
    """
    _require_heat_pump_stream_support(problem)
    if duty == "refrigeration" and placement != "process":
        # As with_heat_pump_streams: a refrigerator's streams are written
        # into a process zone; one on the utility system is not built.
        raise ValueError(
            "A design takes a refrigerator on the process only; drop "
            "placement='utility' or design a heat pump there."
        )
    multiplier = float(multiplier)
    root = problem._require_prepared_root_zone()
    levels = HprLevels.model_validate(levels or {})
    # The target's own precedence: the levels' argument, then its options,
    # then the problem's setting.
    approach = levels.minimum_approach_temperature
    if approach is None:
        approach = float((options or {}).get("HPR_DT_CONT", root.config.hpr.dt_cont))
    scaled = _scaled(problem, multiplier)
    if len(problem.period_ids) > 1:
        # One machine over every period, as the network is one network:
        # the only target that holds the heat pump's streams in each period.
        options = dict(options or {}) | {"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}
    # The heat pump is sized on the prices the networks are ranked on.
    stored = root.config.costing
    options = _at_the_designs_electricity(
        options, stored=stored, costing=stored if costing is None else costing
    )
    # From the first period with a load: a target in one without has no machine,
    # whatever load the machine has in the others.
    reasons = []
    with answers_of_one_call() as answers:
        for period_id in sorted(problem.period_ids, key=problem.period_ids.get):
            target = scaled.target.heat_pump_and_refrigeration(
                cycle,
                duty=duty,
                placement=placement,
                load=load,
                # At its own approach: the target scales it by the copy's multiplier.
                levels=levels.model_copy(
                    update={"minimum_approach_temperature": approach}
                ),
                cycle_options=cycle_options,
                search=search,
                period_id=period_id,
                options=options,
            )
            if target.no_machine_reason is None:
                break
            reasons.append(target.no_machine_reason)
            if target.hpr_load.selected > 0.0:
                # Its search found none for the periods together.
                reasons = reasons[-1:]
                break
        # Said below where no period has a machine, and of no interest else.
        answers.no_machine.clear()
    if target.no_machine_reason is not None:
        raise HPRTargetingError(
            f"No {'heat pump' if duty == 'heat_pump' else 'refrigerator'} to design "
            f"with: {' '.join(reasons)}",
            # No design was found, so none is reported on.
            diagnostics=HPRFailureSummary(
                simulation_backend="coolprop",
                cycle=str(cycle),
                evaluated_count=0,
                category_counts={},
                budget=HPRSearchBudget(),
                warm_start_evaluated=False,
                warm_start_viable=False,
            ),
        )
    record = heat_pump_record(
        target,
        machine=machine,
        # The costing group of the design this case is for, when that
        # design's options differ from the problem's stored ones.
        costing=root.config.costing if costing is None else costing,
        cost_per_kw=cost_per_kw,
        # Each period's share of the year, for a machine over several.
        # The zone's weights: the raw list holds one value when the weights
        # are left out or given once.
        period_weights=dict(zip(problem.period_ids, root.weights, strict=True)),
        refrigeration=duty == "refrigeration",
        ambient=ambient_year(problem, costing, options)[1],
    )
    share = None if load is None else HprLoad.model_validate(load).fraction
    if share is not None:
        record = record.model_copy(update={"asked_load_fraction": float(share)})
    if record.load_fraction is None and share is not None:
        # A target with no load summary: the share asked is the best known.
        record = record.model_copy(update={"load_fraction": float(share)})
    if asked is not None:
        record = record.model_copy(
            update={
                "asked_load": asked.asked_load,
                "asked_load_fraction": asked.asked_load_fraction,
            }
        )
    # Each stream's level of the design point (W12 row 12.1): over several
    # periods, of each period's.
    point = period_points(target) if target.hpr_shared_design else design_point(target)
    if placement == "utility":
        # The heat pump's zones of the site, at its own approach.
        case = _case_with_utility_heat_pump_zones(
            problem,
            target,
            dt_cont=approach,
            machine=machine,
            point=point,
        )
        # As with_heat_pump_streams does: the case at the design's multiplier
        # must target as the heat pump did.
        _require_heat_pump_site_target(_scaled(case, multiplier), target, options)
    else:
        # The zone multiplier scales the heat pump's streams too.
        case = _case_with_heat_pump_streams(
            problem,
            target,
            dt_cont=approach,
            machine=machine,
            # The air at its contribution as given too: the design scales it
            # as the target did.
            dt_env_cont=float(
                (options or {}).get("HPR_DT_ENV_CONT", root.config.hpr.dt_env_cont)
            ),
            point=point,
        )
        case = _without_traces(case, machine)
        # A level the search left a hair off a process temperature goes on
        # it: the design at this multiplier sees the heat pump's streams
        # shifted by the approach the target stood them off by.
        case = _on_process_temperatures(
            case,
            scaled,
            approach=approach
            * machine_multiplier(scaled._require_prepared_root_zone()),
        )
        # The streams the case added go with the machine, so a network of
        # the case can be solved again from the problem and itself alone.
        record = record.model_copy(
            update={"streams": heat_pump_stream_records(case, machine)}
        )
    run = HeatPumpDesignCase(
        multiplier=multiplier, target=target, case=case, record=record
    )
    if placement == "utility":
        return run
    # A copy of its own: this one holds the machine's target.
    return _at_the_cooling_served(run, _scaled(problem, multiplier), options)


_DUTY_TRACE = 1e-5
"""The share of a duty that its rounding or its search can leave it off by."""


def _at_the_cooling_served(run, scaled, options=None):
    """``run`` at exactly the cooling and heating of ``scaled``, the problem at
    the design's multiplier, that it serves (``at_exact_duties``)."""
    _runtime, configuration = split_runtime_and_configuration_options(options)
    cooling, heating = [], []
    for name in scaled.period_ids:
        direct = without_pocket_heat(
            scaled.target.direct_heat_integration(period_id=name, options=configuration)
        )
        # From the pinch down to the coldest end, where the duty is counted from.
        profile = direct.pt[ProblemTableLabel.H_NET_HOT]
        cooling.append(profile - profile[-1])
        heating.append(direct.pt[ProblemTableLabel.H_NET_COLD])
    return at_exact_duties(replace(run, cooling=tuple(cooling)), heating=heating)


def at_exact_duties(run: HeatPumpDesignCase, *, heating=()) -> HeatPumpDesignCase:
    """``run`` with its evaporators at exactly the ``cooling`` they serve.

    A size stands for a duty at which that cooling bends or ends. The
    evaporators come out a trace off it, 400.0004 kW of 400, from a load rounded
    to six digits or from the search, and a solver finds no network that gives
    them the rest.
    Each level is brought to its own bend (``_levels_served``) and the rest of
    the machine is scaled by their total, in each period by its own trace, but
    for its air: what the evaporators draw on is no cooling they serve and
    stays, and what a refrigerator rejects to takes the difference. The heat the
    process has of the condensers is brought in the same way to a bend of the
    ``heating`` it needs in each period (kW), from its pinch up to each
    temperature. A machine moved with its network is given none: there that heat
    is the network's own choice.
    """
    if not run.cooling:
        return run
    duties, temperatures = _machine_duties(run, len(run.cooling))
    if "evaporator" not in duties:
        return run
    evaporators = duties["evaporator"]
    taken = np.array(list(evaporators.values()))
    levels = np.array([temperatures[name] for name in evaporators])
    drawn = duties.get("ambient_source", {})
    exact = taken.copy()
    for period, served in enumerate(run.cooling):
        coldest_first = np.argsort(levels[:, period])
        exact[coldest_first, period] = _levels_served(
            taken[coldest_first, period],
            served,
            air=sum(duty[period] for duty in drawn.values()),
        )
    condensed = sum(duties["condenser"].values())
    rejected = duties.get("ambient_sink", {})
    given = condensed - sum(rejected.values())
    used = given.copy()
    if rejected:
        for period, needed in enumerate(heating):
            used[period] = _at_a_bend(given[period], needed)
    if (exact == taken).all() and (used == given).all():
        return run
    scale = _shares(exact.sum(axis=0), taken.sum(axis=0))
    own = {
        name: _shares(new, old)
        for name, new, old in zip(evaporators, exact, taken, strict=True)
    }
    own |= {name: np.ones_like(scale) for name in drawn}
    more = (scale - 1.0) * condensed - (used - given)
    for name, duty in rejected.items():
        own[name] = _shares(duty + more, duty)
    return _trimmed(run, scale, own)


def _levels_served(taken, served, *, air: float) -> list[float]:
    """``taken``, what each evaporator takes (kW) from the coldest up, with
    each running sum at the duty of ``served``, the cooling there is from the
    coldest end up to each temperature, that it lies within ``_DUTY_TRACE``
    of. The first of it is the ``air`` (kW) they draw on."""
    exact = []
    reached = -air
    for duty in taken:
        bend = _at_a_bend(reached + duty, served)
        if reached < bend != reached + duty:
            duty = bend - reached
        exact.append(duty)
        reached += duty
    return exact


def _at_a_bend(duty: float, profile) -> float:
    """``duty`` (kW), or the duty of ``profile`` within ``_DUTY_TRACE`` of it."""
    nearest = profile[np.argmin(np.abs(profile - duty))]
    return nearest if abs(nearest - duty) < _DUTY_TRACE * duty else duty


def _shares(new, old):
    """``new`` over ``old`` in each period, 1 where ``old`` is nothing."""
    return np.divide(new, old, out=np.ones_like(old), where=old > 0.0)


def _machine_duties(run, periods: int):
    """What each stream of ``run``'s machine carries (kW) in each of its
    ``periods``, by the stream's role and name, and the temperature (degC)
    each is supplied at, by its name."""

    def each(quantity):
        if isinstance(quantity, Mapping):
            quantity = quantity.get("values", quantity.get("value"))
        return np.array(np.broadcast_to(quantity, periods), dtype=float)

    duties: dict[str, dict[str, np.ndarray]] = {}
    temperatures = {}
    for stream in run.case.to_problem_json()["streams"]:
        mark = stream.get("heat_pump") or {}
        if mark.get("machine") != run.record.machine:
            continue
        parts = stream.get("segments") or (stream,)
        duties.setdefault(mark["role"], {})[stream["name"]] = sum(
            each(part["heat_flow"]) for part in parts
        )
        temperatures[stream["name"]] = each(parts[0]["t_supply"])
    return duties, temperatures


_TRACE = 1e-3
"""The duty (kW) under which a machine's stream is left out of a design case."""


def _without_traces(case, machine: str):
    """``case`` without the streams of ``machine`` that carry less than
    ``_TRACE`` in every period. A search can leave a level at 19 mW beside one
    of 582 kW: no network serves it, and the design would lose the machine."""
    source = case.to_problem_json()

    def most(stream) -> float:
        flows = [part["heat_flow"] for part in stream.get("segments") or (stream,)]
        heats = [np.abs(flow.get("values", flow.get("value"))) for flow in flows]
        return float(np.max(np.sum(heats, axis=0)))

    duties = {
        stream["name"]: most(stream)
        for stream in source["streams"]
        if (stream.get("heat_pump") or {}).get("machine") == machine
    }
    traces = {name for name, duty in duties.items() if duty < _TRACE}
    if not traces or len(traces) == len(duties):
        return case
    source["streams"] = [
        stream
        for stream in source["streams"]
        if stream["name"] not in traces
        or (stream.get("heat_pump") or {}).get("machine") != machine
    ]
    return type(case)(source, project_name=case.project_name)


_REQUEST_KEYS = (
    "cycle",
    "duty",
    "load",
    "levels",
    "cycle_options",
    "search",
    "options",
    "machine",
)


def heat_pump_request(heat_pump) -> dict[str, Any]:
    """The ``heat_pump=`` argument of a design as keyword arguments.

    A cycle name (``"carnot"``), or a mapping with any of ``cycle``
    (``"carnot"`` when left out), ``duty`` (``"heat_pump"`` when left out,
    or ``"refrigeration"`` for a refrigerator on the process), ``load``,
    ``levels``, ``cycle_options``, ``search`` and ``options`` as
    ``target.heat_pump_and_refrigeration`` takes them, and ``machine``, the
    name the heat pump's streams and record carry.
    """
    if isinstance(heat_pump, str):
        heat_pump = {"cycle": heat_pump}
    if not isinstance(heat_pump, Mapping):
        raise TypeError(
            "heat_pump must be a cycle name or a mapping with 'cycle' and the "
            "arguments of target.heat_pump_and_refrigeration."
        )
    unknown = sorted(set(heat_pump) - set(_REQUEST_KEYS))
    if unknown:
        raise ValueError(
            f"heat_pump does not take {', '.join(map(repr, unknown))}; it takes "
            + ", ".join(_REQUEST_KEYS)
            + "."
        )
    request = {"cycle": "carnot"} | dict(heat_pump)
    # Refused here: a site design takes a refused target for a size that has no
    # network, and leaves the machine out.
    cycle_spec(request["cycle"]).to_configuration(request.get("cycle_options"))
    return request


def _load_in_options(problem, options: Mapping) -> dict[str, Any] | None:
    """The ``load`` that the ``HPR_LOAD_*`` options of ``problem`` ask for, with
    those of ``options`` over them; ``None`` when they ask for none in
    particular: a full load is the default, in the case and in a call."""
    root = problem._require_prepared_root_zone()
    given = {k: v for k, v in options.items() if k.startswith("HPR_LOAD_")}
    with temporary_zone_configuration(root, given):
        hpr = copy(root.config.hpr)
    if hpr.load_mode == "duty":
        return {"duty": {"value": hpr.load_duty, "unit": "kW"}}
    if hpr.load_mode == "period_values":
        return {
            "period_loads": {
                period: {"value": duty, "unit": "kW"}
                for period, duty in hpr.load_period_values.items()
            }
        }
    if hpr.load_fraction == 1.0:
        return None
    return {"fraction": hpr.load_fraction}


# The shares of its full load a utility heat pump is tried at without a
# load, as a retrofit tries its heat pump sizes.
_UTILITY_LOADS = (1.0, 0.75, 0.5)


def _load_fractions(problem, *, refrigeration=False, options=None) -> list[float]:
    """The heat pump sizes worth trying on ``problem``: the logical load
    fractions of its net load profile, over every period; a refrigerator's
    (``refrigeration``) of its cooling profile.

    The profile, and so its kinks, differs from period to period; a size
    is tried over all of them, so the kinks of every period are taken.
    """
    root = problem._require_prepared_root_zone()
    with temporary_zone_configuration(root, options):
        kinks = problem.target.all_periods.hpr_load_kinks(
            is_refrigeration=refrigeration
        )
    fractions = {
        round(float(fraction), 6)
        for result in kinks.values()
        for fraction in result.logical_load_fractions
    }
    return sorted(fractions)


def design_with_heat_pump(
    problem,
    heat_pump,
    *,
    cost_per_kw: float,
    multipliers,
    arguments: Mapping,
    max_exchangers: int | None = None,
    placement: str = "process",
):
    """Design ``problem`` without a heat pump and, at each of
    ``multipliers``, with one, and rank every network together.

    ``heat_pump`` is a cycle name or a mapping of the keyword arguments of
    ``heat_pump_design_case``; ``arguments`` are those of
    ``design.heat_exchanger_network``, or with ``placement`` "utility" of
    ``design.total_site_heat_exchanger_network``: the heat pump then heats
    and cools the site's utility levels, and without a load it is tried at
    each of ``_UTILITY_LOADS`` of its full load.
    """
    site = placement == "utility"

    def design(case, multiplier=None):
        if not site:
            at = {} if multiplier is None else {"dt_cont_multipliers": [multiplier]}
            return case.design.heat_exchanger_network(**dict(arguments) | at)
        options = dict(arguments.get("options") or {})
        if multiplier is not None:
            # The site design takes its multipliers from its options.
            options["HENS_DT_CONT_MULTIPLIERS"] = [multiplier]
        return case.design.total_site_heat_exchanger_network(
            **dict(arguments) | {"options": options}
        )

    request = heat_pump_request(heat_pump)
    # The heat pump's settings: its own options over the call's, both over
    # the problem's. The target, the free heat pump's loop and the ranking
    # all read them.
    config = problem._require_prepared_root_zone().config
    hpr = config.hpr
    # Those the utilities are prepared with too, and with a turbine its
    # settings: they price the steam and the cooling a machine saves.
    priced = UTILITY_OPTION_KEYS
    if config.power.turbine_work_enabled:
        priced |= STEAM_PRICE_OPTION_KEYS
    asked_options = {
        key: value
        for key, value in (arguments.get("options") or {}).items()
        if key.startswith(("HPR_", "COSTING_", "DIRECT_", "ENV_")) or key in priced
    } | dict(request.get("options") or {})
    # Refused here: below, a ValueError leaves a size or a multiplier out.
    _runtime, configuration = split_runtime_and_configuration_options(asked_options)
    root = problem._require_prepared_root_zone()
    with temporary_zone_configuration(root, configuration):
        pass
    asked = request.pop("load", None)
    if asked is None:
        asked = _load_in_options(problem, asked_options)
        # It names the load from here on.
        asked_options = {
            k: v for k, v in asked_options.items() if not k.startswith("HPR_LOAD_")
        }
    request["options"] = asked_options
    # The machine's record is priced on them too, the exchangers on its
    # streams at the networks' own, the call's.
    costing = _costing(problem, asked_options)
    network_costing = _costing(problem, arguments.get("options") or {})
    objective = asked_options.get("HPR_OBJECTIVE", hpr.objective)
    capital_budget = asked_options.get("HPR_CAPITAL_BUDGET", hpr.capital_budget)
    # Before any design runs its solvers or replaces the stored design.
    _require_heat_pump_stream_support(problem)
    if not cost_per_kw:
        warnings.warn(
            "heat_pump_cost is 0, so the heat pump designs are ranked with a "
            "free compressor: on electricity and their exchangers alone. Give "
            "heat_pump_cost in $ per kW of condenser capacity.",
            UserWarning,
            stacklevel=2,
        )
    plain = design(problem)
    # A case refused as input leaves its size out, not the design. A site's
    # is refused too when its levels cannot hold the heat pump as its target
    # assumed.
    refused = (ValueError,) if site else (InputValidationError,)
    # A heat pump's size is chosen outside the design: each is its own
    # target and its own networks. Without a load, every size worth trying.
    levels = HprLevels.model_validate(request.pop("levels", None) or {})
    # One approach: the one given, else HPR_DT_CONT. Only the dt_cont
    # multiplier varies the approach the machine stands off by.
    approaches = [levels.minimum_approach_temperature]
    runs = []
    skipped = 0
    for multiplier in multipliers:
        # The kinks of the profile as the design at this multiplier sees it:
        # scaling the contributions moves the pinch and the profile's kinks.
        # The kinks are the process profile's, not the site utilities'.
        if asked is not None:
            loads = [asked]
        elif site:
            loads = [{"fraction": fraction} for fraction in _UTILITY_LOADS]
        else:
            try:
                loads = [
                    {"fraction": fraction}
                    for fraction in _load_fractions(
                        _scaled(problem, multiplier),
                        refrigeration=request.get("duty") == "refrigeration",
                        options=configuration,
                    )
                ]
            except ValueError as error:
                # Nothing for the machine to serve at this multiplier.
                warnings.warn(
                    f"No heat pump network at dt_cont multiplier {multiplier:g}: "
                    f"{error}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
        # A load designed over the budget is followed by a smaller one, once: each
        # load to try, with the runs over the budget that it is tried after.
        tried = [(load, []) for load in loads]
        for load, over in tried:
            for approach in approaches:
                if _past_deadline():
                    # A site design's time limit (HENS_SITE_TIME_LIMIT) bounds
                    # its variants too: none starts past it.
                    skipped += 1
                    continue
                targeted = partial(
                    heat_pump_design_case,
                    problem,
                    multiplier,
                    load=load,
                    levels=levels.model_copy(
                        update={"minimum_approach_temperature": approach}
                    ),
                    cost_per_kw=cost_per_kw,
                    costing=costing,
                    placement=placement,
                    asked=over[0][0].record if over else None,
                )
                designed_as = partial(
                    _designed,
                    design,
                    multiplier=multiplier,
                    arguments=arguments,
                    capital_budget=capital_budget,
                    refrigeration=request.get("duty") == "refrigeration",
                )
                try:
                    run = targeted(**request)
                    if site:
                        # The utility machine freed in site evolution (W12
                        # row 12.12).
                        designed = [
                            _freed(
                                run,
                                design(run.case, multiplier),
                                arguments=arguments,
                                capital_budget=capital_budget,
                                site=True,
                            )
                        ]
                    elif request.get("duty") == "refrigeration":
                        from .refrigerator_design import designed_off_the_water

                        off_the_water = asked_options | {"_without_cooling_water": True}
                        designed = designed_off_the_water(
                            designed_as,
                            run,
                            partial(targeted, **request | {"options": off_the_water}),
                            arguments,
                        )
                    else:
                        designed = designed_as(run)
                except (HPRTargetingError, WorkflowContractError, *refused) as error:
                    # No target at this multiplier and size, no network
                    # around its streams, or (on a site) a case that would
                    # not target as the heat pump did.
                    warnings.warn(
                        f"No heat pump network at dt_cont multiplier "
                        f"{multiplier:g} and load {load}: {error}",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                runs.extend(designed)
                if capital_budget is None:
                    continue
                cheapest = _cheapest_to_install(
                    designed, network_costing, max_exchangers
                )
                if cheapest is None:
                    continue
                if cheapest.installed_capital_cost <= float(capital_budget):
                    # The machine of the load asked for: the larger is not one
                    # left out.
                    runs = [run for run in runs if not any(run is one for one in over)]
                elif not over:
                    smaller = _load_within_budget(
                        load,
                        cheapest,
                        float(capital_budget),
                        asked=_asked_loads(run.target, problem.period_ids),
                        config=config,
                    )
                    tried.append((smaller, designed))
    if skipped:
        warnings.warn(
            f"{skipped} heat pump design{'s were' if skipped > 1 else ' was'} "
            "not started: the time limit (HENS_SITE_TIME_LIMIT) ran out; the "
            "best design so far is returned.",
            UserWarning,
            stacklevel=2,
        )
    return heat_pump_design_view(
        problem,
        plain,
        runs,
        max_exchangers=max_exchangers,
        objective=objective,
        capital_budget=capital_budget,
        refrigeration=request.get("duty") == "refrigeration",
        settings=asked_options,
        costing=network_costing,
        options=arguments.get("options"),
    )


def _cheapest_to_install(designed, costing, max_exchangers: int | None = None):
    """The machine that costs the least with the exchangers on its streams at
    ``costing``, of every heat pump network of the ``(run, view)`` pairs
    ``designed`` that ``max_exchangers`` allows (``heat_pump_design_view``);
    ``None`` where there is no network."""
    from ...analysis.heat_exchanger_networks.results.selection import ranked_networks

    machines = [
        with_exchanger_capital(outcome.network, (run.record,), costing)[0]
        for run, view in designed
        for outcome in ranked_networks(view.result)
        if max_exchangers is None
        or _most_exchangers(outcome.network, capped_heat_pump_streams(run.case))
        <= max_exchangers
    ]
    return min(
        machines, key=lambda machine: machine.installed_capital_cost, default=None
    )


def _load_within_budget(
    load, machine, capital_budget: float, *, asked: Mapping[str, float], config
) -> dict:
    """The load to design once more at where ``machine``, designed at ``load``,
    is over ``capital_budget``: the share of what it serves that would cost the
    budget, its cost taken as going with its size. A ``duty`` or
    ``period_loads`` stays one, in its own units, and is made smaller from what
    its target was really ``asked`` for (kW, by period), which is no more than
    the plant takes; a bare one is in the heat flow unit of ``config``."""
    given = HprLoad.model_validate(load).model_dump(exclude_none=True)
    serves = (
        machine.evaporator_duty if machine.refrigeration else machine.condenser_duty
    )
    most = max(asked.values())
    # Rounded as a design's own sizes are: a cost ends in a solver's noise.
    share = round(
        float(
            capital_budget / machine.installed_capital_cost * min(serves / most, 1.0)
        ),
        6,
    )

    def smaller(duty, taken: float):
        kilowatts = float(
            standardise_input_value(duty, field_name="heat_flow", config=config)
        )
        at = share * min(taken / kilowatts, 1.0) if kilowatts > 0.0 else 0.0
        if isinstance(duty, Mapping):
            return {**duty, "value": duty["value"] * at}
        return duty * at

    if "fraction" in given:
        return {"fraction": given["fraction"] * share}
    if "duty" in given:
        return {"duty": smaller(given["duty"], most)}
    return {
        "period_loads": {
            period: smaller(duty, asked.get(period, 0.0))
            for period, duty in given["period_loads"].items()
        }
    }


def _asked_loads(target, period_ids: Mapping[str, int]) -> dict[str, float]:
    """The load (kW) that ``target`` was asked for in each period with one, by
    its name and by its index, as loads by period may be given."""
    details = target.hpr_details
    periods = getattr(details, "period_outputs", None) or (target.period_id,)
    asked = dict(zip(periods, details.asked_loads, strict=True))
    return {
        str(index): asked[period]
        for period, index in period_ids.items()
        if period in asked
    } | asked


def _costing(problem, options: Mapping):
    """``problem``'s costing group with the ``COSTING_*`` keys of ``options``."""
    root = problem._require_prepared_root_zone()
    with temporary_zone_configuration(
        root, {k: v for k, v in options.items() if k.startswith("COSTING_")}
    ):
        return copy(root.config.costing)


HEAT_PUMP_TRIM = 1e-4
"""The share a heat pump case's machine is trimmed by when the case has no
network: its condenser, evaporator, ambient source and ambient sink
streams and its record's duties, work and costs."""


def _design_or_trimmed(design, run, multiplier, options=None):
    """``(run, view)``: the design of ``run``'s case at ``multiplier``, or
    when that has no network, of the case with a refrigerator larger by the
    trace of the cooling it left (``with_the_rest``), by that alone or else by a
    millionth at least, or with the machine trimmed by ``HEAT_PUMP_TRIM``."""
    try:
        return run, design(run.case, multiplier)
    except WorkflowContractError:
        if design_point(run.target).duty == "refrigeration":
            from .refrigerator_design import with_the_rest

            # A network need not show less than a millionth, and one larger by
            # that takes more than there is where a hair less was left.
            for least in (0.0, 1e-6):
                whole = with_the_rest(run, multiplier, least, options)
                if whole is None:
                    break
                try:
                    return whole, design(whole.case, multiplier)
                except WorkflowContractError:
                    # Not for want of that trace: trimmed, as any machine.
                    pass
        trimmed = _trimmed(run, 1.0 - HEAT_PUMP_TRIM)
        return trimmed, design(trimmed.case, multiplier)


def _designed(
    design,
    run,
    multiplier,
    *,
    arguments,
    capital_budget=None,
    refrigeration=False,
):
    """The ``(run, view)`` pairs of ``run``'s design at ``multiplier``: its
    own, freed (``_freed``), then each network whose fit to every period
    could not keep its design approach and that the free heat pump fits by
    moving the machine (``heat_pump_free.rescue_heat_pump``, W12 row 12.0).
    The case collects those networks only where the loop applies."""
    from . import heat_pump_free

    rescuing = _fixed_because(run, arguments) is None

    def collecting(case, at):
        if rescuing:
            case._period_fit_failures = []
        return design(case, at)

    first = run
    try:
        run, view = _design_or_trimmed(
            collecting, run, multiplier, arguments.get("options")
        )
        if refrigeration:
            from .refrigerator_design import join_coolers

            join_coolers(run, view, arguments)
        designed = [
            _freed(run, view, arguments=arguments, capital_budget=capital_budget)
        ]
        failed = None
    except WorkflowContractError as error:
        # No network fitted: those the rescue fits may still be ranked.
        designed, failed = [], error
    # The first case's networks: a trimmed case (``_design_or_trimmed``) is
    # designed only when that one has none. Like the free heat pump's loop,
    # which frees the cheapest network, the rescue keeps the cheapest it
    # fits: each rescue is a run of the outer loop. A rescue whose networks
    # are all over the exchanger cap would be left out of the view, so the
    # next is tried.
    failures = first.case._period_fit_failures if rescuing else []
    for failure in sorted(failures, key=lambda one: one.network.total_annual_cost):
        rescued = heat_pump_free.rescue_heat_pump(
            first, failure, arguments=arguments, capital_budget=capital_budget
        )
        if rescued is not None and heat_pump_free.within_exchanger_cap(
            rescued[0], rescued[1], arguments
        ):
            designed.append(rescued[:2])
            break
    if failed is not None and not designed:
        raise failed
    return designed


def _fixed_because(run, arguments) -> str | None:
    """Why the free heat pump's loop does not apply to ``run``'s design
    with ``arguments``: ``""`` with ``HENS_HEAT_PUMP_FREE`` off, a reason
    for a gate it fails, or ``None`` when it applies."""
    from . import heat_pump_free

    hens = heat_pump_free.design_hens(run.case, arguments)
    if not hens.heat_pump_free:
        return ""
    from ...analysis.heat_exchanger_networks.execution.search import resolve_search

    if not resolve_search(hens).level.evolution:
        return (
            "moves the machine in network evolution, which this design's "
            "depth does not run"
        )
    if (
        run.case.design._overdesign_margin(arguments.get("overdesign_percentage"), hens)
        is not None
    ):
        # The loop's check sizes areas afresh, without the margin.
        return "does not apply an overdesign margin (HENS_OVERDESIGN_PERCENTAGE)"
    if hens.evolution_level_holds != "none":
        # The loop's solves do not carry the levels' held duties.
        return "does not hold utility levels (HENS_EVOLUTION_LEVEL_HOLDS)"
    if not heat_pump_free.freeable(run):
        return _FREEABLE_MACHINES
    return None


_FREEABLE_MACHINES = (
    "takes a Carnot heat pump or a vapour compression cascade of any levels, or "
    "another with one condenser and one evaporator, running in every period"
)


def _freed(run, view, *, arguments, capital_budget=None, site=False):
    """``(run, view)``, or with ``HENS_HEAT_PUMP_FREE`` on (the default) in
    the design's ``arguments`` the run and view the free heat pump's outer
    loop keeps (``heat_pump_free.free_heat_pump``; on a site,
    ``free_site_heat_pump``, W12 row 12.12). A machine the loop
    cannot free keeps its streams; the design says why only when the call
    asked for ``HENS_HEAT_PUMP_FREE`` in its options."""
    from . import heat_pump_free

    reason = _fixed_because(run, arguments)
    if site and reason:
        # A site design always evolves, and holds its levels its own way.
        reason = None if heat_pump_free.freeable(run) else _FREEABLE_MACHINES
    if reason == "":
        return run, view
    if reason is not None:
        if "HENS_HEAT_PUMP_FREE" in (arguments.get("options") or {}):
            warnings.warn(
                f"The free heat pump (HENS_HEAT_PUMP_FREE) {reason}; machine "
                f"{run.record.machine} keeps its streams fixed.",
                UserWarning,
                stacklevel=2,
            )
        return run, view
    free = heat_pump_free.free_site_heat_pump if site else heat_pump_free.free_heat_pump
    freed_run, freed_view, _outcome = free(
        run, view, arguments=arguments, capital_budget=capital_budget
    )
    return freed_run, freed_view


def _trimmed(run, scale, own=MappingProxyType({})):
    """``run`` with its machine's condenser, evaporator, ambient source and
    ambient sink streams at ``scale`` of their duty, a number or one for each
    period, each segment alike; a stream that ``own`` names at that scale
    instead. Another machine's streams are left as they are. The machine is
    recorded and priced at the largest, its heat to air at its air stream's."""
    source = run.case.to_problem_json()
    air = scale
    for record in source["streams"]:
        marked = record.get("heat_pump") or {}
        # The air the evaporators draw on may heat only them, and the air a
        # refrigerator's condensers reject to may cool only them: each is
        # trimmed with them.
        if marked.get("machine") != run.record.machine or marked.get("role") not in (
            "condenser",
            "evaporator",
            "ambient_source",
            "ambient_sink",
        ):
            continue
        share = own.get(record["name"], scale)
        if marked["role"] == "ambient_sink":
            air = share
        for part in (record, *(record.get("segments") or ())):
            flow = part.get("heat_flow")
            if flow is None:
                continue
            part["heat_flow"] = (
                {**flow, "values": (np.asarray(flow["values"]) * share).tolist()}
                if "values" in flow
                else {**flow, "value": flow["value"] * float(np.max(share))}
            )
    case = type(run.case)(source, project_name=run.case.project_name)
    # The machine at its levels, smaller: its duties, work and costs scale
    # alike and its COP is unchanged.
    record = run.record.model_copy(
        update={
            field: getattr(run.record, field)
            * float(np.max(air if field in _REJECTED else scale))
            for field in _SIZED
        }
        | {
            field: tuple(
                (
                    np.asarray(getattr(run.record, field))
                    * (air if field in _REJECTED else scale)
                ).tolist()
                if getattr(run.record, field)
                else ()
            )
            for field in ("work_by_period", "duty_by_period", "rejected_by_period")
        }
        | {"streams": heat_pump_stream_records(case, run.record.machine)}
    )
    return replace(run, case=case, record=record)


_REJECTED = ("rejected_heat", "rejected_heat_cost", "rejected_by_period")

_SIZED = (
    "condenser_duty",
    "evaporator_duty",
    "work",
    "electricity_cost",
    "capital_cost",
    "annual_capital_cost",
    "rejected_heat",
    "rejected_heat_cost",
)


def _past_deadline() -> bool:
    """Whether the site design's evolution deadline, if any, has passed."""
    from ...analysis.heat_exchanger_networks.execution.executor import (
        current_evolution_deadline,
    )

    deadline = current_evolution_deadline()
    return deadline is not None and time.time() >= deadline


def capped_heat_pump_streams(case) -> set[str]:
    """The keys of the streams ``HENS_HEAT_PUMP_STREAM_EXCHANGERS`` caps:
    the condensers and evaporators of ``case``, as its networks name them.

    An ambient source is not capped: one air stream can feed several
    evaporators. A machine on the utility system is capped as one on the
    process is.
    """
    return {
        key
        for key, role in heat_pump_stream_roles(case, ("process", "utility")).items()
        if role in ("condenser", "evaporator")
    }


def _most_exchangers(network, keys: set[str]) -> int:
    """The most exchangers with duty that one stream of ``keys`` has.

    ``keys`` are stream keys as the network names them: a stream of the
    same name in another zone is another stream.
    """
    counts = dict.fromkeys(keys, 0)
    for exchanger in network.exchangers:
        if max(state.duty for state in exchanger.period_states) <= 0.0:
            continue
        for key in (exchanger.source_stream, exchanger.sink_stream):
            if key in counts:
                counts[key] += 1
    return max(counts.values(), default=0)


# HPR_OBJECTIVE values a design ranks its heat pump networks on; "auto" and
# "total_annualised_cost" rank every network on its total annual cost.
_NETWORK_OBJECTIVES = frozenset({"payback", "operating_cost", "least_work"})
# The unit of each one's network value.
_NETWORK_OBJECTIVE_UNITS = {
    "payback": "y",
    "operating_cost": "$/y",
    "least_work": "kW/kW",
}


def network_objective(
    objective: str,
    network,
    record,
    *,
    baseline_operating: float,
    refrigeration: bool = False,
) -> float:
    """A heat pump network's value on ``objective``: under "operating_cost"
    its operating cost a year (``utility_cost``, the machine's electricity
    included; user 2026-12-27); under "payback" the machine's installed
    capital, the exchangers on its streams in it, over the network's annual
    saving on that cost against ``baseline_operating``, the network without a
    heat pump; under "least_work" the machine's work over its duty (its
    condenser's, a refrigerator's evaporator's)."""
    operating = float(network.utility_cost)
    duty = float(record.evaporator_duty if refrigeration else record.condenser_duty)
    if objective == "operating_cost":
        return operating
    if objective == "least_work":
        return float(record.work) / duty
    return simple_payback(
        record.installed_capital_cost, float(baseline_operating) - operating
    )


def _ranked_on(objective: str, network, value: float | None):
    """``network`` with its ``value`` on ``objective``, that objective's name
    and its unit in its ``summary_metrics``; with no value, marked to rank
    after the networks that have one."""
    ranked = (
        {RANKED_AFTER_HEAT_PUMPS: True}
        if value is None
        else {
            HEAT_PUMP_OBJECTIVE: float(value),
            "heat_pump_objective_name": objective,
            "heat_pump_objective_unit": _NETWORK_OBJECTIVE_UNITS[objective],
        }
    )
    return network.model_copy(
        update={"summary_metrics": dict(network.summary_metrics) | ranked}
    )


def heat_pump_design_view(
    problem,
    plain,
    runs,
    *,
    max_exchangers: int | None = None,
    objective: str = "auto",
    capital_budget: float | None = None,
    refrigeration: bool = False,
    settings: Mapping | None = None,
    costing=None,
    options: Mapping | None = None,
):
    """One view ranking the designs without the heat pump and with it.

    ``plain`` is the problem's design without a heat pump and ``runs`` pairs
    each heat pump case with the view of its design. Every network of a
    heat pump design takes the case's machine record and its annual cost
    (``network_with_heat_pumps``), its heat to outside air in the room that
    network leaves (``rejecting_on``), and is ranked on that total among the
    rest. The view is ``plain``, its result holding them all and the
    cheapest selected.

    A network that serves a heat pump stream through more than
    ``max_exchangers`` exchangers (``HENS_HEAT_PUMP_STREAM_EXCHANGERS``) is
    left out, and a warning says how many were.

    A machine that costs more than ``capital_budget`` ($,
    ``HPR_CAPITAL_BUDGET``) in a network leaves that network out, under any
    objective, with a warning. As in a target, the condensers and evaporators
    count: the exchangers on the machine's streams, at the networks' own
    ``costing``.

    ``settings`` are the options the heat pump ran with over the problem's
    own: the result's provenance names them all under ``HEAT_PUMP_OPTIONS``,
    and its ``HPR_*`` values are theirs. (A ``COSTING_*`` one prices the
    machine alone, so the provenance's own stays the networks'.) ``options``
    are those the networks ran with.
    """
    from ...analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
        select_network,
    )

    result = plain.result
    if settings:
        result.provenance = result.provenance.model_copy(
            update={
                "effective_settings_json": canonical_json(
                    dict(result.provenance.effective_settings)
                    | {k: v for k, v in settings.items() if k.startswith("HPR_")}
                    | {"HEAT_PUMP_OPTIONS": dict(settings)}
                )
            }
        )
    ranked = list(ranked_networks(result))
    plain_count = len(ranked)
    # Under payback, operating cost or least work, a heat pump network ranks
    # on that value, and only if it costs less to run than every network
    # without one.
    on_objective = objective in _NETWORK_OBJECTIVES
    baseline = min(
        (
            float(outcome.network.utility_cost)
            for outcome in ranked
            if outcome.network.utility_cost is not None
        ),
        default=float("inf"),
    )
    kept = dropped = unsaving = 0
    for run, view in runs:
        over_budget = []
        capped = capped_heat_pump_streams(run.case)
        for outcome in ranked_networks(view.result):
            if (
                max_exchangers is not None
                and _most_exchangers(outcome.network, capped) > max_exchangers
            ):
                dropped += 1
                continue
            network = network_with_heat_pumps(
                outcome.network,
                rejecting_on(outcome.network, (run.record,), costing, problem, options),
                costing=costing,
            )
            (machine,) = network.heat_pumps
            if capital_budget is not None and machine.installed_capital_cost > float(
                capital_budget
            ):
                over_budget.append(machine.installed_capital_cost)
                continue
            if on_objective and float(network.utility_cost) >= baseline:
                # It saves nothing to run: it does not compete (row 3, asked
                # 2026-12-15).
                unsaving += 1
                continue
            kept += 1
            if on_objective:
                network = _ranked_on(
                    objective,
                    network,
                    network_objective(
                        objective,
                        network,
                        machine,
                        baseline_operating=baseline,
                        refrigeration=refrigeration,
                    ),
                )
            ranked.append(
                outcome.model_copy(
                    update={
                        "network": network,
                        "objective_value": network.total_annual_cost,
                    }
                )
            )
        if over_budget:
            # Under any objective (decision 3 of 2026-12-15).
            warnings.warn(
                f"Heat pump {run.record.machine} costs {min(over_budget):,.0f} $ "
                "with the exchangers on its streams, over the capital budget of "
                f"{float(capital_budget):,.0f} $ (HPR_CAPITAL_BUDGET); "
                f"{len(over_budget)} of its networks are left out. A smaller load "
                "in heat_pump may fit.",
                UserWarning,
                stacklevel=2,
            )
    if unsaving:
        warnings.warn(
            f"{unsaving} heat pump network(s) cost no less to run than the "
            "cheapest network without a heat pump, so they do not save and are "
            f"left out of the ranking on HPR_OBJECTIVE '{objective}'; {kept} "
            "are ranked.",
            UserWarning,
            stacklevel=2,
        )
    to_run = objective == "operating_cost"
    if to_run or (on_objective and len(ranked) > plain_count):
        # A network without a heat pump costs something to run too. It has no
        # value on the other objectives: it ranks after every heat pump
        # network, on its own cost.
        ranked[:plain_count] = [
            outcome.model_copy(
                update={
                    "network": _ranked_on(
                        objective,
                        outcome.network,
                        outcome.network.utility_cost if to_run else None,
                    )
                }
            )
            for outcome in ranked[:plain_count]
        ]
    if dropped:
        warnings.warn(
            f"{dropped} heat pump network(s) put more than {max_exchangers} "
            "exchanger(s) on a heat pump stream "
            f"(HENS_HEAT_PUMP_STREAM_EXCHANGERS) and were left out; {kept} "
            "are ranked.",
            UserWarning,
            stacklevel=2,
        )
    result.ranked_networks = tuple(ranked)
    select_network(result)
    return plain


def _in_order_of(periods, value, given):
    """``value``, a stream record whose period values stand in the order of
    ``given``, with them in the order of ``periods``, the same ids listed
    another way. One of other ids is as it is: its periods meet the case's
    by their place."""
    given, periods = list(given), list(periods)
    if given == periods or sorted(given) != sorted(periods):
        return value
    if isinstance(value, dict):
        return {
            key: [each[given.index(period)] for period in periods]
            if key == "values"
            else _in_order_of(periods, each, given)
            for key, each in value.items()
        }
    if isinstance(value, list | tuple):
        return [_in_order_of(periods, each, given) for each in value]
    return value


def heat_pump_network_case(problem, network):
    """The case ``network`` was designed on: ``problem`` with the streams
    its heat pumps carry (``NetworkHeatPump.streams``), each period's values
    at the period of its id where ``problem`` lists its periods in another
    order.

    ``None`` for a network whose machines carry none, and for one whose
    streams ``problem`` already holds (the case itself).
    """
    carried = [
        _in_order_of(problem.period_ids, stream, machine.period_ids)
        for machine in network.heat_pumps
        for stream in machine.streams
    ]
    if not carried:
        return None
    # A zone's address starts at the root zone, named for the project: the
    # streams join the same zones under this problem's root.
    root = problem._require_prepared_root_zone().address
    carried = [
        stream | {"zone": root + "".join(stream["zone"].partition("/")[1:])}
        for stream in carried
    ]
    source = problem.to_problem_json()
    # The machines' streams on the process they were written on.
    processes = process_addresses(problem)
    held = {
        (
            processes[record["zone"]] if record.get("heat_pump") else record["zone"],
            record["name"],
        )
        for record in source["streams"]
    }
    missing = [s for s in carried if (s["zone"], s["name"]) not in held]
    if not missing:
        return None
    source["streams"].extend(missing)
    return type(problem)(source, project_name=problem.project_name)


def ambient_year(
    problem, costing=None, options: Mapping | None = None
) -> tuple[dict[str, float], tuple[AmbientRates, ...]]:
    """The weight of each period of ``problem`` by its id, and what heat to
    outside air costs in each, as its targets book it (``ambient_rates``), at
    the prices of ``costing``, a design's own, and the weather of its
    ``options``, or of ``problem``."""
    root = problem._require_prepared_root_zone()
    weights = dict(zip(problem.period_ids, root.weights, strict=True))
    prices = {
        key: getattr(costing, CONFIG_FIELD_SPECS[key].config_path[1])
        for key in UTILITY_OPTION_KEYS
        if costing is not None and key.startswith("COSTING_")
    } | {
        key: value
        for key, value in (options or {}).items()
        if key in UTILITY_OPTION_KEYS and not key.startswith("COSTING_")
    }
    with temporary_zone_configuration(root, prices):
        return weights, ambient_rates(root.cold_utilities, root.config, len(weights))


def rejecting_on(network, heat_pumps, costing, problem, options=None):
    """``heat_pumps`` with their heat to outside air at what it costs beside
    ``network``'s own coolers, in the room they leave under the limits of
    ``problem``'s ambient coolers (``costing.rejected_heat_on``) at the
    design's ``options``; as they are recorded without a ``problem``."""
    machines = tuple(heat_pumps)
    if problem is None or not any(one.rejected_by_period for one in machines):
        return machines
    return rejected_heat_on(
        network, machines, costing, *ambient_year(problem, costing, options)
    )


def with_heat_pumps(view, heat_pumps, *, costing=None, problem=None):
    """``view`` with ``heat_pumps`` recorded on every network of it, their
    annual cost in its total and, at its ``costing``, what the exchangers on
    their streams cost installed (``network_with_heat_pumps``); at the
    ``problem`` it was designed on, their heat to outside air costs what it
    does beside each network's own coolers (``rejecting_on``)."""
    from ...analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
        select_network,
    )

    result = view.result
    ranked = []
    for outcome in ranked_networks(result):
        machines = rejecting_on(outcome.network, heat_pumps, costing, problem)
        network = network_with_heat_pumps(outcome.network, machines, costing=costing)
        ranked.append(
            outcome.model_copy(
                update={
                    "network": network,
                    "objective_value": network.total_annual_cost,
                }
            )
        )
    result.ranked_networks = tuple(ranked)
    select_network(result)
    return view


__all__ = [
    "HeatPumpDesignCase",
    "ambient_year",
    "at_exact_duties",
    "capped_heat_pump_streams",
    "design_with_heat_pump",
    "heat_pump_design_case",
    "heat_pump_design_view",
    "heat_pump_network_case",
    "heat_pump_request",
    "rejecting_on",
    "with_heat_pumps",
]
