"""Cases for designing a heat exchanger network with a heat pump in it."""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np

from ...analysis.economics import effective_electricity_price
from ...analysis.heat_exchanger_networks.errors import WorkflowContractError
from ...analysis.heat_exchanger_networks.heat_pump_cost import (
    heat_pump_record,
    network_with_heat_pumps,
)
from ...analysis.heat_exchanger_networks.reporting.ranking import (
    HEAT_PUMP_OBJECTIVE,
    RANKED_AFTER_HEAT_PUMPS,
)
from ...analysis.heat_exchanger_networks.solver.arrays import heat_pump_stream_roles
from ...analysis.heat_pumps.common.prices import drawn_emission_factor
from ...analysis.heat_pumps.common.prices import drawn_price as _drawn_price
from ...analysis.heat_pumps.cycles.registry import cycle_spec
from ...analysis.heat_pumps.design_point import design_point, period_points
from ...analysis.machine_approach import machine_multiplier
from ...analysis.targeting.utilities import accounted_emission_factor, ambient_rates
from ...contracts.hpr import (
    HPRFailureSummary,
    HprLevels,
    HprLoad,
    HPRSearchBudget,
    HPRTargetingError,
)
from ...domain.configuration_fields import STEAM_PRICE_OPTION_KEYS
from ...domain.value import Value
from .._problem.arguments import temporary_zone_configuration
from .._problem.input.validation import InputValidationError
from .._problem.targeting.provenance import canonical_json
from .case_derivation import (
    _case_with_heat_pump_streams,
    _case_with_utility_heat_pump_zones,
    _require_heat_pump_site_target,
    _require_heat_pump_stream_support,
    heat_pump_stream_records,
)


@dataclass(frozen=True)
class HeatPumpDesignCase:
    """The case a heat pump network is designed on at one dt_cont multiplier.

    ``target`` is the heat pump target solved for that multiplier and
    ``case`` the problem with its streams.
    """

    multiplier: float
    target: Any
    case: Any
    record: Any = None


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


_PRICE_RATIO_KEYS = {
    "hot": "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE",
    "cold": "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE",
}

# The costing fields a target prices a period's drawn heat against.
_HEAT_PRICE_BASIS_KEYS = {
    "COSTING_HPR_ELE_PRICE": "hpr_ele_price",
    "COSTING_ELE_EMISSION_FACTOR": "ele_emission_factor",
}


def _at_drawn_utility_prices(
    problem, scaled, options, costing=None, *, placement: str = "process"
):
    """``options`` with the heat pump's price ratios at the utilities the
    targets of ``scaled``, one per period, draw: its direct integration
    targets, or for a heat pump on the utility system (``placement``
    ``"utility"``) its Total Site ones, the steam that machine saves.

    The heat pump target prices heat and cooling as ratios of the
    electricity price (``COSTING_HPR_PRICE_RATIO_*``, heat at the
    electricity price by default); the design ranks its networks at the
    utilities' own prices. Each side's ratio is its drawn utilities' price,
    weighted by their duties, over the electricity price of ``costing``, the
    design's own costing group (the problem's when ``None``). Both prices
    are effective ones, their carbon at ``costing``'s carbon price priced
    in, as the target takes a ratio it is given. A ratio the
    call's ``options`` or the problem's own options name is kept, as is
    every ratio when electricity has no price.

    Over more than one period the heat ratio is left unset: the multiperiod
    target prices each period's heat at the hot utility drawn in it, and one
    year-blended ratio would price every period alike. Its electricity price
    and emission factor are then ``costing``'s, unless the call's
    ``options`` name them.
    """
    costing = scaled.master_zone.config.costing if costing is None else costing
    # The ratios are taken as carbon included, so both sides carry it.
    electricity = effective_electricity_price(costing)
    if electricity <= 0.0:
        return options
    named = set(options or {}) | set((problem.to_problem_json().get("options") or {}))
    # A site's pooled streams buy other steam than the site does.
    drawn_by = (
        scaled.target.indirect_heat_integration
        if placement == "utility"
        else scaled.target.direct_heat_integration
    )
    # A target holds one period's duty: target each period.
    # Their steam is priced for the call's turbine, in a case with one.
    turbine = {k: v for k, v in (options or {}).items() if k in STEAM_PRICE_OPTION_KEYS}
    targets = [
        drawn_by(period_id=period_id, options=turbine)
        for period_id in scaled.period_ids
    ]
    out = dict(options or {})
    if len(targets) > 1:
        # Each period's heat is priced by the target itself, against its
        # own electricity price and carbon: those of the design's costing.
        # (The carbon price is fixed when a problem loads.)
        stored = scaled.master_zone.config.costing
        for key, field in _HEAT_PRICE_BASIS_KEYS.items():
            # Only the heat pump call's own options outrank the design's:
            # the problem's stored ones are what the design's costing
            # already overrides.
            asked = key in (options or {})
            if not asked and getattr(costing, field) != getattr(stored, field):
                out[key] = float(getattr(costing, field))
    weights = tuple(float(weight) for weight in scaled.master_zone.weights)
    for side, key in _PRICE_RATIO_KEYS.items():
        if key in named:
            continue
        if side == "hot" and len(targets) > 1:
            # The multiperiod target prices each period's heat at the hot
            # utility drawn in that period: one year-blended ratio would
            # price every period alike.
            continue
        drawn = _drawn_in_each_period(targets, side)
        price = _drawn_price(
            drawn, weights=weights, carbon_price=float(costing.carbon_price)
        )
        if price is None:
            continue
        # A credit (a negative price) makes the heat pump's heat or
        # cooling on that side worth nothing to it, not a cost.
        price = max(price, 0.0)
        if side == "hot":
            out[key] = price / electricity
            continue
        # The cooling ratio is one of prices before carbon, which the
        # target prices at the cooling water factor: so the cooling goes in
        # at its price before carbon, with the drawn utilities' own factor.
        # Free electricity leaves it nothing to be a ratio of.
        if float(costing.hpr_ele_price) <= 0.0:
            continue
        factor = drawn_emission_factor(
            drawn, weights=weights, carbon_price=float(costing.carbon_price)
        )
        base = price - float(costing.carbon_price) * factor
        if factor < 0.0:
            # An export's carbon credit (decision 5) floors with its price:
            # the cooling is priced at the floored price, with no carbon.
            base, factor = price, 0.0
        elif base < 0.0:
            # A credit before carbon cannot be a ratio: the ratio is 0 and
            # the factor the one that carbon prices the cooling at its
            # effective price with.
            base, factor = 0.0, price / float(costing.carbon_price)
        out[key] = base / float(costing.hpr_ele_price)
        out["COSTING_HPR_COOLING_WATER_EMISSION_FACTOR"] = factor
    return out


def _drawn_in_each_period(targets, side: str) -> list:
    """``side``'s utilities, each with the duty drawn in period ``n`` taken
    from ``targets[n]``, the target of that period: a period's target holds
    its own period's duty alone."""
    utilities = getattr(targets[0], f"{side}_utilities", None) or []
    drawn = []
    for utility in utilities:
        duties = []
        for period, target in enumerate(targets):
            same = next(
                (
                    each
                    for each in getattr(target, f"{side}_utilities", None) or []
                    if each.name == utility.name
                ),
                None,
            )
            flow = np.atleast_1d(
                np.asarray(0.0 if same is None else same.heat_flow.value, float)
            )
            duties.append(float(flow[min(period, flow.size - 1)]))
        drawn.append(
            SimpleNamespace(
                price=utility.price,
                heat_flow=Value(duties, utility.heat_flow.unit),
                # Each period's factor as its duty is accounted: a utility
                # rejecting through the ambient sink emits as that sink.
                emission_factor=tuple(
                    accounted_emission_factor(utility, period)
                    for period in range(len(targets))
                ),
            )
        )
    return drawn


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
    (row 10.9).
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
    options = _at_drawn_utility_prices(
        problem, scaled, options, costing, placement=placement
    )
    target = scaled.target.heat_pump_and_refrigeration(
        cycle,
        duty=duty,
        placement=placement,
        load=load,
        # At its own approach: the target scales it by the copy's multiplier.
        levels=levels.model_copy(update={"minimum_approach_temperature": approach}),
        cycle_options=cycle_options,
        search=search,
        options=options,
    )
    if target is None:
        # The target found no load: the zone needs none of the duty the
        # machine would serve, so there is no machine to design around.
        heating = duty == "heat_pump"
        where = "the site's utility system" if placement == "utility" else "the process"
        raise HPRTargetingError(
            f"No {'heat pump' if heating else 'refrigerator'} target: "
            f"{where} needs no {'hot' if heating else 'cold'} utility "
            "in the period targeted, so the machine has nothing to serve.",
            # Nothing was searched: no load, so no candidate to evaluate.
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
        ambient=ambient_rates(
            root.cold_utilities, root.config, len(problem.period_ids) or 1
        ),
    )
    asked = None if load is None else HprLoad.model_validate(load).fraction
    if asked is not None:
        record = record.model_copy(update={"asked_load_fraction": float(asked)})
    if record.load_fraction is None and asked is not None:
        # A target with no load summary: the share asked is the best known.
        record = record.model_copy(update={"load_fraction": float(asked)})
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
        _require_heat_pump_site_target(_scaled(case, multiplier), target)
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
    return HeatPumpDesignCase(
        multiplier=multiplier, target=target, case=case, record=record
    )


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


# The shares of its full load a utility heat pump is tried at without a
# load, as a retrofit tries its heat pump sizes.
_UTILITY_LOADS = (1.0, 0.75, 0.5)


def _load_fractions(problem, *, refrigeration: bool = False) -> list[float]:
    """The heat pump sizes worth trying on ``problem``: the logical load
    fractions of its net load profile, over every period; a refrigerator's
    (``refrigeration``) of its cooling profile.

    The profile, and so its kinks, differs from period to period; a size
    is tried over all of them, so the kinks of every period are taken.
    """
    kinks = problem.target.all_periods.hpr_load_kinks(is_refrigeration=refrigeration)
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
    # With a turbine, its settings too: they price the steam a machine saves.
    turbine = STEAM_PRICE_OPTION_KEYS if config.power.turbine_work_enabled else ()
    asked_options = {
        key: value
        for key, value in (arguments.get("options") or {}).items()
        if key.startswith(("HPR_", "COSTING_")) or key in turbine
    } | dict(request.get("options") or {})
    request["options"] = asked_options
    # The machine's record is priced on them too.
    with temporary_zone_configuration(
        problem._require_prepared_root_zone(),
        {k: v for k, v in asked_options.items() if k.startswith("COSTING_")},
    ):
        costing = copy(problem._require_prepared_root_zone().config.costing)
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
    asked = request.pop("load", None)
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
            loads = [
                {"fraction": fraction}
                for fraction in _load_fractions(
                    _scaled(problem, multiplier),
                    refrigeration=request.get("duty") == "refrigeration",
                )
            ]
        for load in loads:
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
    )


HEAT_PUMP_TRIM = 1e-4
"""The share a heat pump case's machine is trimmed by when the case has no
network: its condenser, evaporator, ambient source and ambient sink
streams and its record's duties, work and costs."""


def _design_or_trimmed(design, run, multiplier):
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
                whole = with_the_rest(run, multiplier, least)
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
        run, view = _design_or_trimmed(collecting, run, multiplier)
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
        return (
            "takes a Carnot heat pump or a vapour compression cascade of any "
            "levels, or another with one condenser and one evaporator, "
            "running in every period"
        )
    return None


def _freed(run, view, *, arguments, capital_budget=None, site=False):
    """``(run, view)``, or with ``HENS_HEAT_PUMP_FREE`` on (the default) in
    the design's ``arguments`` the run and view the free heat pump's outer
    loop keeps (``heat_pump_free.free_heat_pump``; on a site,
    ``free_site_heat_pump``, W12 row 12.12). A machine the loop
    cannot free keeps its streams; the design says why only when the call
    asked for ``HENS_HEAT_PUMP_FREE`` in its options."""
    from . import heat_pump_free

    reason = _fixed_because(run, arguments)
    if site and reason is not None and reason != "":
        reason = None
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


def _trimmed(run, scale):
    """``run`` with its machine's condenser, evaporator, ambient source and
    ambient sink streams at ``scale`` of their duty, a number or one for each
    period, each segment alike; another machine's streams are left as they are.
    The machine is recorded and priced at the largest."""
    source = run.case.to_problem_json()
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
        for part in (record, *(record.get("segments") or ())):
            flow = part.get("heat_flow")
            if flow is None:
                continue
            part["heat_flow"] = (
                {**flow, "values": (np.asarray(flow["values"]) * scale).tolist()}
                if "values" in flow
                else {**flow, "value": flow["value"] * float(np.max(scale))}
            )
    case = type(run.case)(source, project_name=run.case.project_name)
    # The machine at its levels, smaller: its duties, work and costs scale
    # alike and its COP is unchanged.
    record = run.record.model_copy(
        update={
            field: getattr(run.record, field) * float(np.max(scale)) for field in _SIZED
        }
        | {
            field: tuple(
                (np.asarray(getattr(run.record, field)) * scale).tolist()
                if getattr(run.record, field)
                else ()
            )
            for field in ("work_by_period", "duty_by_period", "rejected_by_period")
        }
        | {"streams": heat_pump_stream_records(case, run.record.machine)}
    )
    return replace(run, case=case, record=record)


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
    "operating_cost": "$/(kW y)",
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
    """A heat pump network's value on ``objective`` (Q2 of the adoption
    work plan): under "payback" the machine's record capital over the
    network's annual saving on its operating cost (``utility_cost``, the
    machine's electricity included) against ``baseline_operating``, the
    network without a heat pump; under "operating_cost" that operating cost
    over the machine's duty (its condenser's, a refrigerator's
    evaporator's); under "least_work" its work over that duty."""
    operating = float(network.utility_cost)
    duty = float(record.evaporator_duty if refrigeration else record.condenser_duty)
    if objective == "operating_cost":
        return operating / duty
    if objective == "least_work":
        return float(record.work) / duty
    return float(record.capital_cost) / (float(baseline_operating) - operating)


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
):
    """One view ranking the designs without the heat pump and with it.

    ``plain`` is the problem's design without a heat pump and ``runs`` pairs
    each heat pump case with the view of its design. Every network of a
    heat pump design takes the case's machine record and its annual cost
    (``network_with_heat_pumps``) and is ranked on that total among the
    rest. The view is ``plain``, its result holding them all and the
    cheapest selected.

    A network that serves a heat pump stream through more than
    ``max_exchangers`` exchangers (``HENS_HEAT_PUMP_STREAM_EXCHANGERS``) is
    left out, and a warning says how many were.

    ``settings`` are the options the heat pump ran with over the problem's
    own: the result's provenance names them all under ``HEAT_PUMP_OPTIONS``,
    and its ``HPR_*`` values are theirs. (A ``COSTING_*`` one prices the
    machine alone, so the provenance's own stays the networks'.)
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
    # on that value against the cheapest network to run without one.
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
        if capital_budget is not None and float(run.record.capital_cost) > float(
            capital_budget
        ):
            # Over HPR_CAPITAL_BUDGET under any objective (decision 3 of
            # 2026-12-15): none of its networks is designed.
            warnings.warn(
                f"Heat pump {run.record.machine} costs "
                f"{float(run.record.capital_cost):,.0f} $, over the capital "
                f"budget of {float(capital_budget):,.0f} $ "
                "(HPR_CAPITAL_BUDGET); its networks are left out.",
                UserWarning,
                stacklevel=2,
            )
            continue
        capped = capped_heat_pump_streams(run.case)
        for outcome in ranked_networks(view.result):
            if (
                max_exchangers is not None
                and _most_exchangers(outcome.network, capped) > max_exchangers
            ):
                dropped += 1
                continue
            network = network_with_heat_pumps(outcome.network, (run.record,))
            if on_objective and float(network.utility_cost) >= baseline:
                # It saves nothing to run: it does not compete (row 3, asked
                # 2026-12-15).
                unsaving += 1
                continue
            kept += 1
            if on_objective:
                network = network.model_copy(
                    update={
                        "summary_metrics": dict(network.summary_metrics)
                        | {
                            HEAT_PUMP_OBJECTIVE: network_objective(
                                objective,
                                network,
                                run.record,
                                baseline_operating=baseline,
                                refrigeration=refrigeration,
                            ),
                            "heat_pump_objective_name": objective,
                            "heat_pump_objective_unit": _NETWORK_OBJECTIVE_UNITS[
                                objective
                            ],
                        }
                    }
                )
            ranked.append(
                outcome.model_copy(
                    update={
                        "network": network,
                        "objective_value": network.total_annual_cost,
                    }
                )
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
    if on_objective and len(ranked) > plain_count:
        # A network without a heat pump has no value on the objective: it
        # ranks after every heat pump network, on its own cost.
        ranked[:plain_count] = [
            outcome.model_copy(
                update={
                    "network": outcome.network.model_copy(
                        update={
                            "summary_metrics": dict(outcome.network.summary_metrics)
                            | {RANKED_AFTER_HEAT_PUMPS: True}
                        }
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
    held = {(record["zone"], record["name"]) for record in source["streams"]}
    missing = [s for s in carried if (s["zone"], s["name"]) not in held]
    if not missing:
        return None
    source["streams"].extend(missing)
    return type(problem)(source, project_name=problem.project_name)


def with_heat_pumps(view, heat_pumps):
    """``view`` with ``heat_pumps`` recorded on every network of it and
    their annual cost in its total (``network_with_heat_pumps``)."""
    from ...analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
        select_network,
    )

    result = view.result
    ranked = []
    for outcome in ranked_networks(result):
        network = network_with_heat_pumps(outcome.network, heat_pumps)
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
    "capped_heat_pump_streams",
    "design_with_heat_pump",
    "heat_pump_design_case",
    "heat_pump_design_view",
    "heat_pump_network_case",
    "heat_pump_request",
    "with_heat_pumps",
]
