"""Heat pump targets for a retrofit, by the HPR service.

The as-piped target serves only the existing network's heaters from only
its coolers, so a heat pump that meets it needs no process-side repiping:
each evaporator goes in series with a cooler, each condenser with a heater.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ....contracts.synthesis.retrofit import (
    RetrofitHeatPumpPeriodTargets,
    RetrofitHeatPumpTarget,
    RetrofitHeatPumpTargets,
)
from ....domain.enums import (
    HeatExchangerKind,
    HeatPumpAndRefrigerationCycle,
    ProblemTableLabel,
)
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ....domain.value_resolution import get_period_value
from ...economics import effective_electricity_price
from ...heat_pumps.service import (
    aligned_direct_profiles,
    compute_profile_heat_pump_target,
    compute_shared_profile_heat_pump_target,
)
from ...machine_approach import machine_multiplier, scaled_approaches
from ...targeting.cascade import get_process_heat_cascade
from ...targeting.utilities import accounted_emission_factor
from ..solver.arrays import (
    annual_cost_scales,
    named_streams,
    problem_to_solver_arrays,
)
from .processes import own_process_zones, process_zones
from .search import RetrofitSettings, _existing_names, run_retrofit_search

# Solved network states carry temperatures in K; problem tables in degC.
_KELVIN = 273.15


def _relieved_price(
    problem,
    network,
    result,
    side: str,
    *,
    dt_cont_multiplier: float = 1.0,
    approach=None,
    factor: bool = False,
    period: int = 0,
) -> float | None:
    """The price ($/kW/y) of the utility the as-piped heat pump ``result``
    relieves on ``side``: ``"hot"``, the heaters its condensers reach,
    ``"cold"``, the coolers its evaporators reach, the dearest relieved
    first, as far as its heat delivered (or process heat absorbed) goes.
    With ``factor``, the emission factor (kg/kWh) of what it relieves, so
    weighted, in place of the price. The heaters, coolers, prices and
    factors are those of the period of index ``period``.

    A condenser level at ``T`` reaches the part of a heater's shifted range
    below ``T - HPR_DT_CONT``; an evaporator at ``T``, the part of a
    cooler's above ``T + HPR_DT_CONT``. Both are read as the target saw
    them: the ranges shifted by each stream's contribution and the heat
    pump standing off by its own, each times the zone's multiplier and
    ``dt_cont_multiplier``; or the ranges not shifted at all with an
    ``approach``, which is then the heat pump's own. ``None`` when it
    reaches none, which prices it at the side's blend.
    """

    hot = side == "hot"
    config = problem.master_zone.config
    if approach is None:
        approach = (
            float(config.hpr.dt_cont)
            * machine_multiplier(problem.master_zone)
            * dt_cont_multiplier
        )
    else:
        approach, dt_cont_multiplier = float(approach), 0.0
    arrays = problem_to_solver_arrays(
        problem, 2.0 * config.thermal.dt_cont, keep=named_streams(network)
    )
    costs = arrays.arrays["hu_cost_period" if hot else "cu_cost_period"][period]
    weights = _utility_factors(problem, arrays, side, period) if factor else costs
    stage = (
        (result.Q_heat if result.Q_cond is None else result.Q_cond)
        if hot
        else (result.Q_cool if result.Q_evap is None else result.Q_evap)
    )
    duties = np.atleast_1d(np.asarray(stage, dtype=float))
    levels = np.atleast_1d(
        np.asarray(result.T_cond if hot else result.T_evap, dtype=float)
    )
    running = [
        (float(t), float(q))
        for t, q in zip(levels, np.resize(duties, levels.shape))
        if q > 0.0
    ]
    total = sum(q for _t, q in running)
    if total <= 0.0:
        return None
    # The process part of each level's duty: evaporators draw the air's
    # share pro rata.
    process = (total - (0.0 if hot else float(result.Q_amb_hot))) / total
    sources, sinks = _as_piped_segments(problem, network, period, dt_cont_multiplier)
    by_id = {str(e.exchanger_id): e for e in network.exchangers}
    segments = []
    for _key, segment in (sinks if hot else sources).items():
        exchanger = by_id.get(segment.name)
        index = None if exchanger is None else _utility_index(arrays, exchanger, side)
        if index is not None:
            segments.append(
                (
                    float(costs[index]),
                    float(segment.shifted_minimum_temperature.value),
                    float(segment.shifted_maximum_temperature.value),
                    float(segment.heat_flow.value),
                    float(weights[index]),
                )
            )

    def reach(lo: float, hi: float, duty: float, limit: float) -> float:
        """The duty of a segment a level at ``limit`` reaches: below it for
        a condenser, above it for an evaporator."""
        if hi - lo <= 0.0:
            share = 1.0 if (lo <= limit if hot else hi >= limit) else 0.0
        else:
            share = (limit - lo) / (hi - lo) if hot else (hi - limit) / (hi - lo)
        return min(max(share, 0.0), 1.0) * duty

    # Each level relieves only what it reaches, the dearest first; the level
    # that reaches least goes first (a colder condenser, a hotter
    # evaporator), its reach a part of every other's.
    taken = [0.0] * len(segments)
    relieved = cost = 0.0
    for temperature, duty in sorted(running, reverse=not hot):
        limit = temperature - approach if hot else temperature + approach
        need = duty * process
        for i in sorted(range(len(segments)), key=lambda i: -segments[i][0]):
            _price, lo, hi, segment_duty, weight = segments[i]
            part = min(max(reach(lo, hi, segment_duty, limit) - taken[i], 0.0), need)
            taken[i] += part
            need -= part
            relieved += part
            cost += part * weight
    return cost / relieved if relieved > 0.0 else None


def _relieved_prices(
    problem,
    network,
    result,
    *,
    dt_cont_multiplier: float = 1.0,
    approach=None,
    period: int = 0,
) -> dict:
    """``RetrofitHeatPumpTarget``'s relieved prices for ``result``, on the
    coolers and heaters shifted as the target saw them, in the period of
    index ``period``; none for no result."""
    if result is None:
        return {}
    shifts = {
        "dt_cont_multiplier": dt_cont_multiplier,
        "approach": approach,
        "period": period,
    }
    return {
        "relieved_heat_price": _relieved_price(
            problem, network, result, "hot", **shifts
        ),
        "relieved_cooling_price": _relieved_price(
            problem, network, result, "cold", **shifts
        ),
        # Also what the machine sized at that relief rejects its cooling at.
        "relieved_cooling_emission_factor": _relieved_price(
            problem, network, result, "cold", factor=True, **shifts
        ),
        "relieved_heat_emission_factor": _relieved_price(
            problem, network, result, "hot", factor=True, **shifts
        ),
    }


# A relieved price within this share of the blend sizes the machine as is.
_RELIEVED_PRICE_SHARE = 0.01


# Re-solves at the relieved prices at most, after the solve at the blends.
_RELIEVED_PRICE_PASSES = 3


def _sized_on_relief(prices: dict, solve, relieve):
    """``solve(prices)``, solved again at the prices of the utilities the
    machine relieves (``relieve(result)``) until those agree with the prices
    it was solved at to ``_RELIEVED_PRICE_SHARE``, at most
    ``_RELIEVED_PRICE_PASSES`` times. Returns the last result and what it
    relieves."""

    basis = prices
    result = solve(basis)
    relieved = relieve(result)
    for _pass in range(_RELIEVED_PRICE_PASSES):
        nxt = _relieved_basis(prices, relieved)
        if _agrees(nxt, basis):
            break
        basis = nxt
        result = solve(basis)
        relieved = relieve(result)
    return result, relieved


def _sized_on_period_relief(prices: dict, solve, relieve):
    """``_sized_on_relief`` for a shared design: ``prices`` and what
    ``relieve(result)`` gives are by period id, and the machine is solved
    again until every period's relieved prices agree with its own."""

    basis = prices
    result = solve(basis)
    relieved = relieve(result)
    for _pass in range(_RELIEVED_PRICE_PASSES):
        # A period the machine does not run in keeps its blends.
        nxt = {
            period: _relieved_basis(blends, relieved.get(period, {}))
            for period, blends in prices.items()
        }
        if all(_agrees(nxt[period], basis[period]) for period in prices):
            break
        basis = nxt
        result = solve(basis)
        relieved = relieve(result)
    return result, relieved


def _relieved_basis(prices: dict, relieved: dict) -> dict:
    """``prices`` with each blend the machine relieves something of in
    place of the blend; a side it relieves nothing on keeps its blend."""
    return prices | {
        blend: relieved[key]
        for key, blend in (
            ("relieved_heat_price", "hot_utility_price"),
            ("relieved_cooling_price", "cold_utility_price"),
            ("relieved_cooling_emission_factor", "cold_emission_factor"),
        )
        if relieved.get(key) is not None
    }


def _agrees(nxt: dict, basis: dict) -> bool:
    """Whether the prices ``nxt`` agree with those solved at, ``basis``,
    to ``_RELIEVED_PRICE_SHARE``. The cooling factor too: relieved coolers
    at the blend's price may emit otherwise, and the machine is accounted
    at what it relieves."""

    def agree(a: float, b: float) -> bool:
        return abs(a - b) <= _RELIEVED_PRICE_SHARE * abs(b)

    return all(
        agree(nxt[k], basis[k]) for k in ("hot_utility_price", "cold_utility_price")
    ) and nxt.get("cold_emission_factor") == basis.get("cold_emission_factor")


def retrofit_heat_pumps(
    problem,
    network: HeatExchangerNetwork,
    *,
    args: dict | None = None,
    settings: RetrofitSettings = RetrofitSettings(),
) -> RetrofitHeatPumpTargets:
    """The HPR service's heat pump targets for ``problem`` (its master
    zone's direct-integration cascade, already targeted) and for
    ``network``'s solved coolers and heaters (``as_piped_profiles``), with
    the zone's HPR configuration. A ``network`` whose heaters and coolers
    have no solved temperatures is solved first, as the retrofit search's
    existing design, held as ``settings`` hold it: ``design.retrofit`` and
    ``design.retrofit_heat_pumps`` read them off the network alike.
    ``args`` takes the HPR search budget keys."""

    _require_every_stream(problem, network)
    if not _solved(network):
        network = (
            run_retrofit_search(
                problem, network, replace(settings, max_modifications=0)
            )
            .frontier[0]
            .network
        )
    if len(problem.period_ids) > 1:
        return _shared_targets(problem, network, args, settings.dt_cont_multiplier)
    (ideal_profile,) = _ideal_profiles(problem).values()
    profiles = {
        "ideal": ideal_profile,
        # Shifted as the retrofit's model holds the network's contributions.
        "as_piped": as_piped_profiles(
            problem, network, dt_cont_multiplier=settings.dt_cont_multiplier
        ),
    }
    prices = _network_prices(problem, network)
    # The ideal's heat could go anywhere a new design puts it: the blends.
    results = {"ideal": _profile_target(problem, profiles["ideal"], prices, args)}
    # The as-piped heat pump relieves only the network's own heaters and
    # coolers it can reach: it is sized on what it saves there, solved again
    # at the utilities it relieves, and priced at what that one relieves.
    results["as_piped"], relieved = _sized_on_relief(
        prices,
        lambda basis: _profile_target(
            problem,
            profiles["as_piped"],
            basis,
            args,
            dt_cont_multiplier=settings.dt_cont_multiplier,
        ),
        lambda result: _relieved_prices(
            problem, network, result, dt_cont_multiplier=settings.dt_cont_multiplier
        ),
    )
    return RetrofitHeatPumpTargets(
        ideal=_summary(results["ideal"], *profiles["ideal"][1:], prices),
        as_piped=_summary(
            results["as_piped"], *profiles["as_piped"][1:], prices | relieved
        ),
    )


def _ideal_profiles(problem) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """What ``problem``'s streams still need after heat recovery, by period
    id: the shifted temperatures (degC, hottest first) and the net hot and
    cold heat flows, on one temperature grid.

    Over several process zones it is the sum of what each still needs after
    its own recovery: a retrofit adds matches only within a process."""

    # A copy: targeting a process writes its utility loads on it.
    zone = deepcopy(problem.master_zone)
    if len(own_process_zones(zone)) < 2:
        return aligned_direct_profiles(zone)
    parts = [aligned_direct_profiles(process) for process in process_zones(zone)]
    grid = np.unique(np.concatenate([T for p in parts for T, _, _ in p.values()]))
    return {
        period: (
            grid[::-1],
            *(
                sum(
                    np.interp(grid, part[period][0][::-1], part[period][side][::-1])
                    for part in parts
                )[::-1]
                for side in (1, 2)
            ),
        )
        for period in parts[0]
    }


def _shared_targets(
    problem, network, args, dt_cont_multiplier: float
) -> RetrofitHeatPumpTargets:
    """``retrofit_heat_pumps`` over a network's several periods: the ideal
    and the as-piped target each one machine shared by every period, each
    period's operation at its own network prices (and the as-piped one at
    what it relieves then), and the year of each on top (``_year``). The
    as-piped one takes each stream's contribution times
    ``dt_cont_multiplier``."""

    zone = problem.master_zone
    weights = {
        period: float(zone.weights[index])
        for period, index in problem.period_ids.items()
    }
    prices = {
        period: _network_prices(problem, network, int(index))
        for period, index in problem.period_ids.items()
    }
    ideal_profiles = _ideal_profiles(problem)
    # The ideal's heat could go anywhere a new design puts it: the blends.
    ideal = compute_shared_profile_heat_pump_target(
        profiles=ideal_profiles,
        period_ids=problem.period_ids,
        weights=weights,
        config={
            period: _target_config(problem, blends) for period, blends in prices.items()
        },
        args=args,
    )
    as_piped, relieved, as_piped_profiles_ = _shared_as_piped(
        problem, network, args=args, dt_cont_multiplier=dt_cont_multiplier
    )
    periods = {
        period: RetrofitHeatPumpPeriodTargets(
            ideal=_summary(
                _period_output(ideal, period),
                *ideal_profiles[period][1:],
                prices[period],
            ),
            as_piped=_summary(
                _period_output(as_piped, period),
                *as_piped_profiles_[period][1:],
                prices[period] | relieved.get(period, {}),
            ),
        )
        for period in problem.period_ids
    }
    return RetrofitHeatPumpTargets(
        ideal=_shared_year(ideal, {p: t.ideal for p, t in periods.items()}, weights),
        as_piped=_shared_year(
            as_piped, {p: t.as_piped for p, t in periods.items()}, weights
        ),
        periods=periods,
    )


def _shared_year(result, targets: dict, weights: dict) -> RetrofitHeatPumpTarget:
    """The year (``_year``) of the shared design ``result``, whose period
    targets are ``targets``, with its objective over the year (``obj``),
    that objective's name and unit and its total annualised cost."""
    weighted = getattr(result, "weighted_output", None) or {}
    return _year(targets, weights).model_copy(
        update={
            "objective": _objective_value(getattr(result, "obj", None)),
            "objective_name": getattr(result, "objective", None),
            "objective_unit": getattr(result, "objective_unit", None),
            "total_annualized_cost": weighted.get("hpr_total_annualized_cost"),
        }
    )


def _period_output(result, period: str):
    """``period``'s operation of the shared design ``result``, read as a
    result, named by the design's objective and unit; ``None`` where there
    is no design or it does not run then."""
    outputs = getattr(result, "period_outputs", None) or {}
    if period not in outputs:
        return None
    named = {
        "objective": getattr(result, "objective", None),
        "objective_unit": getattr(result, "objective_unit", None),
    }
    return _period_result(named | dict(outputs[period]))


def _shared_as_piped(
    problem,
    network: HeatExchangerNetwork,
    *,
    args=None,
    load_fraction=None,
    cycle: str | None = None,
    dt_cont_multiplier: float = 1.0,
    approach: float | None = None,
):
    """``as_piped_heat_pump``'s machine shared by ``network``'s periods,
    with what each period's operation relieves (by period id) and each
    period's as-piped profiles."""

    profiles = as_piped_period_profiles(
        problem, network, dt_cont_multiplier=dt_cont_multiplier
    )
    weights = {
        period: float(problem.master_zone.weights[index])
        for period, index in problem.period_ids.items()
    }

    def solve(basis: dict):
        # Each period sized at its own prices (adoption row 7).
        return compute_shared_profile_heat_pump_target(
            profiles=profiles,
            period_ids=problem.period_ids,
            weights=weights,
            config={
                period: _target_config(
                    problem, prices, load_fraction, cycle, approach, dt_cont_multiplier
                )
                for period, prices in basis.items()
            },
            args=args,
        )

    def relieve(result) -> dict:
        # Each period's operation relieves its own heaters and coolers.
        outputs = getattr(result, "period_outputs", None) or {}
        return {
            period: _relieved_prices(
                problem,
                network,
                _period_result(output),
                dt_cont_multiplier=dt_cont_multiplier,
                approach=approach,
                period=int(problem.period_ids[period]),
            )
            for period, output in outputs.items()
        }

    result, relieved = _sized_on_period_relief(
        {
            period: _network_prices(problem, network, int(index))
            for period, index in problem.period_ids.items()
        },
        solve,
        relieve,
    )
    return result, relieved, profiles


def as_piped_heat_pump(
    problem,
    network: HeatExchangerNetwork,
    *,
    args=None,
    load_fraction=None,
    cycle: str | None = None,
    dt_cont_multiplier: float = 1.0,
    approach: float | None = None,
):
    """The as-piped heat pump target of ``network`` as the heat pump
    service solved it (``HeatPumpTargetOutputs``), with its condenser
    streams (``hpr_hot_streams``), evaporator streams
    (``hpr_cold_streams``) and work; ``None`` when the network's heaters
    carry no load. It is the solve ``retrofit_heat_pumps`` summarises as
    its as-piped target, at the same prices. ``network`` is a solved one:
    its heaters and coolers carry their temperatures. ``cycle``
    ("carnot" or "vapour_compression") solves a cascade of that cycle
    whatever the zone's ``HPR_TYPE``; ``None`` takes ``HPR_TYPE``.
    ``dt_cont_multiplier`` scales each cooler's and heater's stream
    contribution once more, as a retrofit of a designed network holds them
    (``RetrofitSettings.dt_cont_multiplier``).

    With several periods the machine is designed once for the coolers and
    heaters of every period (``as_piped_period_profiles``), each period's
    load its own heaters', weighted by the period's share of the year; its
    ``period_outputs`` hold each period's streams and work. Each period is
    priced at its own network prices (``_network_prices`` in that period),
    and the machine is solved again at what each period's operation
    relieves there (``_sized_on_period_relief``), as one period's is."""

    if approach is not None:
        # The retrofit holds every match to the approach in place of the
        # streams' contributions: the coolers and heaters are taken as
        # they are and the heat pump stands the whole approach off them.
        dt_cont_multiplier = 0.0
    if len(problem.period_ids) > 1:
        result, _relieved, _profiles = _shared_as_piped(
            problem,
            network,
            args=args,
            load_fraction=load_fraction,
            cycle=cycle,
            dt_cont_multiplier=dt_cont_multiplier,
            approach=approach,
        )
        return result
    profile = as_piped_profiles(problem, network, dt_cont_multiplier=dt_cont_multiplier)
    # Sized on what it saves: solved again at the utilities it relieves.
    result, _relieved = _sized_on_relief(
        _network_prices(problem, network),
        lambda prices: _profile_target(
            problem,
            profile,
            prices,
            args,
            load_fraction=load_fraction,
            cycle=cycle,
            approach=approach,
            dt_cont_multiplier=dt_cont_multiplier,
        ),
        lambda result: _relieved_prices(
            problem,
            network,
            result,
            dt_cont_multiplier=dt_cont_multiplier,
            approach=approach,
        ),
    )
    return result


# A detached period output leaves out its fields that are None: a vapour
# compression one has Q_heat and Q_cool, its Q_cond and Q_evap None, and
# a machine without capital no total annualised cost.
_OPTIONAL_PERIOD_FIELDS = (
    "Q_cond",
    "Q_evap",
    "Q_heat",
    "Q_cool",
    "hpr_total_annualized_cost",
)


def _period_result(output) -> SimpleNamespace:
    """A shared design's period output (a detached mapping) read as a
    result, its optional duty fields ``None`` where it leaves them out."""
    return SimpleNamespace(**(dict.fromkeys(_OPTIONAL_PERIOD_FIELDS) | dict(output)))


# The cycle model a retrofit heat pump's cycle name solves.
_CYCLE_TYPES = {
    "carnot": HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
    "vapour_compression": HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
}


def _network_prices(problem, network: HeatExchangerNetwork, period: int = 0) -> dict:
    """Prices in $/kW/y as the retrofit's: each side at the utilities the
    network's heaters (or coolers) use, duty-weighted, in ``period`` (an
    index, the first by default); and the HPR electricity price."""

    config = problem.master_zone.config
    arrays = problem_to_solver_arrays(
        problem,
        2.0 * config.thermal.dt_cont,
        keep=named_streams(network),
    )
    price_scale, _capital = annual_cost_scales(config.costing)
    return {
        "hot_utility_price": _utility_price(arrays, network, "hot", period),
        "cold_utility_price": _utility_price(arrays, network, "cold", period),
        "hot_emission_factor": _utility_factor(problem, arrays, network, "hot", period),
        "cold_emission_factor": _utility_factor(
            problem, arrays, network, "cold", period
        ),
        # Effective, as the arrays' utility prices are.
        "electricity_price": effective_electricity_price(config.costing) * price_scale,
        "electricity_emission_factor": float(config.costing.ele_emission_factor),
        "annual_op_time": float(config.costing.annual_op_time),
    }


def _profile_target(
    problem,
    profile,
    prices: dict,
    args,
    load_fraction=None,
    cycle=None,
    approach=None,
    dt_cont_multiplier=1.0,
):
    """The heat pump service's result on ``profile`` (shifted temperatures,
    source and sink) at ``prices``, in the first period, whose states the
    as-piped profiles and prices take. ``load_fraction`` caps the load at
    that share of the sink's, ``cycle`` sets the cycle model and
    ``approach`` the heat pump's own contribution, on a copy of the
    configuration; ``dt_cont_multiplier`` is the one ``profile`` was
    shifted at."""

    T_vals, H_hot, H_cold = profile
    return compute_profile_heat_pump_target(
        T_vals=T_vals,
        H_hot=H_hot,
        H_cold=H_cold,
        config=_target_config(
            problem, prices, load_fraction, cycle, approach, dt_cont_multiplier
        ),
        args=args,
        period_id=min(problem.period_ids.items(), key=lambda item: item[1])[0],
        period_idx=0,
    )


def _target_config(
    problem,
    prices: dict,
    load_fraction=None,
    cycle=None,
    approach=None,
    dt_cont_multiplier=1.0,
):
    """The master zone's configuration at ``prices``, its load capped at
    ``load_fraction`` of the sink's, its cycle model ``cycle`` and the heat
    pump's own contribution ``approach`` (K), as copies. Without an
    ``approach`` its contributions are the configuration's times the zone's
    multiplier and ``dt_cont_multiplier``, as the streams'."""

    config = scaled_approaches(
        _at_network_prices(problem.master_zone.config, prices),
        machine_multiplier(problem.master_zone) * dt_cont_multiplier,
    )
    if approach is not None:
        # The approach replaces every contribution: the heat pump's own, the
        # air's (added where it meets air) and the process streams' (added
        # back where it sizes a process exchanger on shifted profiles).
        config = deepcopy(config)
        config.update_values(
            HPR_DT_CONT=float(approach), HPR_DT_ENV_CONT=0.0, THERMAL_DT_CONT=0.0
        )
    if load_fraction is not None and not 0.0 <= float(load_fraction) <= 1.0:
        # update_values does not check the field's bounds; NaN fails here.
        raise ValueError(
            "load_fraction is a share of the heaters' load, between 0 and 1; "
            f"got {load_fraction!r}."
        )
    if load_fraction is not None:
        config = deepcopy(config)
        config.update_values(
            HPR_LOAD_MODE="fraction", HPR_LOAD_FRACTION=float(load_fraction)
        )
    if cycle is not None:
        config = deepcopy(config)
        config.update_values(HPR_TYPE=_CYCLE_TYPES[cycle])
    return config


def _at_network_prices(config, prices: dict):
    """A copy of ``config`` whose HPR price ratios are ``prices``' own.

    The HPR search prices heat and cooling as ratios of the electricity
    price (``COSTING_HPR_PRICE_RATIO_*``). The targets are reported at the
    network's utility prices, so the search is given those: a machine sized
    for other prices is not the best one at these. Cooling left below the
    cooling water level is refrigeration to the search, priced from a
    default machine's COP; the targets report it at the cold utility price
    too, so that machine is switched off (an efficiency of 0 prices
    refrigeration as cooling water,
    ``default_refrigeration_to_power_ratio``). With no electricity price
    there is no ratio and ``config`` is returned as it is.
    """

    electricity = prices["electricity_price"]
    price_scale, _capital = annual_cost_scales(config.costing)
    base_electricity = float(config.costing.hpr_ele_price) * price_scale
    if electricity <= 0.0:
        return config
    priced = deepcopy(config)
    # The heat ratio is taken as given, carbon in.
    priced.update_values(
        COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE=prices["hot_utility_price"] / electricity,
        COSTING_HPR_REFRIGERATION_ETA_II=0.0,
    )
    if base_electricity <= 0.0:
        # Free electricity leaves the cooling ratio nothing to be a ratio of.
        return priced
    # The cooling ratio is a ratio of prices before carbon, which the target
    # prices at the cooling factor: so the cooling goes in at its price
    # before carbon, with the cold utilities' own factor (refrigeration's
    # too, priced as cooling).
    factor = float(prices.get("cold_emission_factor", 0.0))
    carbon = float(config.costing.carbon_price) * factor * price_scale
    priced.update_values(
        COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE=(
            (prices["cold_utility_price"] - carbon) / base_electricity
        ),
        COSTING_HPR_COOLING_WATER_EMISSION_FACTOR=factor,
        COSTING_HPR_REFRIGERATION_EMISSION_FACTOR=factor,
    )
    return priced


def _utility_index(arrays, exchanger, side: str):
    """The index of the utility ``exchanger`` (a heater for ``"hot"``, a
    cooler for ``"cold"``) uses on the solver arrays' axis; ``None`` when
    it is not there."""

    hot = side == "hot"
    axis = arrays.axis_maps["hot_utilities" if hot else "cold_utilities"]
    name = exchanger.source_stream if hot else exchanger.sink_stream
    index = axis.get(name)
    if index is None:
        index = next(
            (u for key, u in axis.items() if key.rsplit(".", 1)[-1] == name), None
        )
    return index


def _utility_shares(
    arrays, network: HeatExchangerNetwork, side: str, period: int = 0
) -> dict:
    """Each utility's share of a side, by its index on the solver arrays'
    axis: its heaters' (``"hot"``) or coolers' duties in ``period`` (an
    index); with none in use, all of it the side's cheapest utility then."""

    hot = side == "hot"
    costs = arrays.arrays["hu_cost_period" if hot else "cu_cost_period"][period]
    kind = HeatExchangerKind.HOT_UTILITY if hot else HeatExchangerKind.COLD_UTILITY
    duty: dict[int, float] = {}
    for exchanger in network.exchangers:
        if exchanger.kind != kind:
            continue
        index = _utility_index(arrays, exchanger, side)
        if index is None:
            continue
        duty[index] = duty.get(index, 0.0) + max(
            0.0, float(exchanger.period_states[period].duty)
        )
    total = sum(duty.values())
    if total <= 0.0:
        return {int(np.argmin(costs)): 1.0}
    return {u: q / total for u, q in duty.items()}


def _utility_price(
    arrays, network: HeatExchangerNetwork, side: str, period: int = 0
) -> float:
    """A side's utility price, $/kW/y, in ``period`` (an index): its
    utilities at that period's prices and shares (``_utility_shares``)."""

    costs = arrays.arrays["hu_cost_period" if side == "hot" else "cu_cost_period"][
        period
    ]
    shares = _utility_shares(arrays, network, side, period)
    return float(sum(float(costs[u]) * share for u, share in shares.items()))


def _utility_factors(problem, arrays, side: str, period: int = 0) -> list[float]:
    """The emission factor (kg/kWh) of each of a side's utilities on the
    solver arrays' axis, in ``period`` (an index), as its price accounts
    it."""

    zone = problem.master_zone
    streams = dict(
        (zone.hot_utilities if side == "hot" else zone.cold_utilities).items()
    )
    return [
        accounted_emission_factor(streams[key], period)
        for key in arrays.utility_identities[f"{side}_utilities"]
    ]


def _utility_factor(
    problem, arrays, network: HeatExchangerNetwork, side: str, period: int = 0
) -> float:
    """A side's emission factor (kg/kWh) in ``period`` (an index): its
    utilities' then at their shares (``_utility_shares``), as
    ``_utility_price`` weights their prices."""

    factors = _utility_factors(problem, arrays, side, period)
    shares = _utility_shares(arrays, network, side, period)
    return float(sum(factors[u] * share for u, share in shares.items()))


def _require_every_stream(problem, network: HeatExchangerNetwork) -> None:
    """Raise ``ValueError`` when a process stream of ``problem`` has no
    exchanger in ``network``, as a rating does: the ideal target is the whole
    problem's, which the network of one process of a site has no part in."""

    thermal = problem.master_zone.config.thermal
    axes = problem_to_solver_arrays(problem, 2.0 * thermal.dt_cont).axis_maps
    process = {
        side: axes[side] for side in ("hot_process_streams", "cold_process_streams")
    }
    used = {n for e in network.exchangers for n in (e.source_stream, e.sink_stream)}
    names = _existing_names(process, network)
    unserved = [key for key, name in names.items() if name not in used]
    if unserved:
        raise ValueError(
            "every process stream needs at least one exchanger in the existing "
            "network; no exchanger serves: " + ", ".join(unserved) + ". For the "
            "network of one process of a site, name that process with zone=."
        )


def _solved(network: HeatExchangerNetwork) -> bool:
    """Whether every heater and cooler of ``network`` has solved process-side
    temperatures in its first period."""

    for exchanger in network.exchangers:
        state = exchanger.period_states[0]
        if exchanger.kind == HeatExchangerKind.COLD_UTILITY:
            temperatures = (
                state.source_inlet_temperature,
                state.source_outlet_temperature,
            )
        elif exchanger.kind == HeatExchangerKind.HOT_UTILITY:
            temperatures = (state.sink_inlet_temperature, state.sink_outlet_temperature)
        else:
            continue
        if None in temperatures:
            return False
    return True


def _summary(result, H_hot, H_cold, prices: dict) -> RetrofitHeatPumpTarget:
    """``result`` against the utility its profiles carry, at ``prices``;
    with no result (no load), a heat pump that delivers nothing."""

    # The prices also carry what sizes the machine (the cold side's
    # emission factor), which the summary does not report.
    prices = {
        key: value
        for key, value in prices.items()
        if key in RetrofitHeatPumpTarget.model_fields
    }
    if result is None:
        return RetrofitHeatPumpTarget(
            hot_utility_before=float(np.abs(H_cold).max()),
            cold_utility_before=float(np.abs(H_hot).max()),
            heat_delivered=0.0,
            process_heat_absorbed=0.0,
            ambient_heat=0.0,
            work=0.0,
            cop=0.0,
            condensing_temperatures=(),
            condenser_duties=(),
            evaporating_temperatures=(),
            evaporator_duties=(),
            **prices,
        )
    # A Carnot result carries its levels' duties as Q_cond and Q_evap; a
    # vapour compression result its stages' heating and cooling as Q_heat
    # and Q_cool, with the Carnot fields None.
    condenser = np.atleast_1d(
        np.asarray(
            result.Q_heat if result.Q_cond is None else result.Q_cond, dtype=float
        )
    )
    evaporator = np.atleast_1d(
        np.asarray(
            result.Q_cool if result.Q_evap is None else result.Q_evap, dtype=float
        )
    )
    # Air heat the evaporators take (the service's ambient source); the
    # ambient sink is source heat left to air, not taken by the heat pump.
    ambient = float(result.Q_amb_hot)
    return RetrofitHeatPumpTarget(
        hot_utility_before=float(np.abs(H_cold).max()),
        cold_utility_before=float(np.abs(H_hot).max()),
        heat_delivered=float(condenser.sum()),
        process_heat_absorbed=float(evaporator.sum()) - ambient,
        ambient_heat=ambient,
        work=float(result.w_net),
        cop=float(result.cop_h),
        condensing_temperatures=tuple(float(t) for t in np.atleast_1d(result.T_cond)),
        condenser_duties=tuple(float(q) for q in condenser),
        evaporating_temperatures=tuple(float(t) for t in np.atleast_1d(result.T_evap)),
        evaporator_duties=tuple(float(q) for q in evaporator),
        total_annualized_cost=result.hpr_total_annualized_cost,
        objective=_objective_value(getattr(result, "obj", None)),
        objective_name=getattr(result, "objective", None),
        objective_unit=getattr(result, "objective_unit", None),
        **prices,
    )


def _year(periods: dict, weights: dict) -> RetrofitHeatPumpTarget:
    """The year of one machine over ``periods`` (each period's target, by
    period id), at the shares of ``weights``. Each duty and the work are
    their means over the year, and each price and emission factor the mean
    weighted by what it prices, so the year costs and emits each period's
    at its share. The levels and their duties are those of the period the
    machine delivers most in, its design point."""

    total = float(sum(weights[period] for period in periods))
    share = {period: float(weights[period]) / total for period in periods}

    def mean(duty) -> float:
        return sum(share[p] * duty(t) for p, t in periods.items())

    def priced(duty, price) -> float:
        # A price weighted by the duty it prices; with no duty, its mean.
        weight = mean(duty)
        if weight <= 0.0:
            return mean(price)
        return mean(lambda t: duty(t) * price(t)) / weight

    def relieved(duty, relief, blend) -> float | None:
        # What the machine relieves, at its own price where it has one.
        if mean(duty) <= 0.0:
            return None
        return priced(duty, lambda t: blend(t) if relief(t) is None else relief(t))

    def hot(t):
        return t.hot_utility_before

    def cold(t):
        return t.cold_utility_before

    def delivered(t):
        return t.heat_delivered

    def absorbed(t):
        return t.process_heat_absorbed

    def work(t):
        return t.work

    design = max(periods.values(), key=delivered)
    heat, power = mean(delivered), mean(work)
    return RetrofitHeatPumpTarget(
        hot_utility_before=mean(hot),
        cold_utility_before=mean(cold),
        heat_delivered=heat,
        process_heat_absorbed=mean(absorbed),
        ambient_heat=mean(lambda t: t.ambient_heat),
        work=power,
        cop=heat / power if power > 0.0 else 0.0,
        condensing_temperatures=design.condensing_temperatures,
        condenser_duties=design.condenser_duties,
        evaporating_temperatures=design.evaporating_temperatures,
        evaporator_duties=design.evaporator_duties,
        hot_utility_price=priced(hot, lambda t: t.hot_utility_price),
        cold_utility_price=priced(cold, lambda t: t.cold_utility_price),
        electricity_price=priced(work, lambda t: t.electricity_price),
        relieved_heat_price=relieved(
            delivered, lambda t: t.relieved_heat_price, lambda t: t.hot_utility_price
        ),
        relieved_cooling_price=relieved(
            absorbed,
            lambda t: t.relieved_cooling_price,
            lambda t: t.cold_utility_price,
        ),
        hot_emission_factor=priced(hot, lambda t: t.hot_emission_factor),
        cold_emission_factor=priced(cold, lambda t: t.cold_emission_factor),
        relieved_heat_emission_factor=relieved(
            delivered,
            lambda t: t.relieved_heat_emission_factor,
            lambda t: t.hot_emission_factor,
        ),
        relieved_cooling_emission_factor=relieved(
            absorbed,
            lambda t: t.relieved_cooling_emission_factor,
            lambda t: t.cold_emission_factor,
        ),
        electricity_emission_factor=priced(
            work, lambda t: t.electricity_emission_factor
        ),
        annual_op_time=design.annual_op_time,
    )


def _objective_value(value) -> float | None:
    return None if value is None else float(value)


def as_piped_profiles(
    problem,
    network: HeatExchangerNetwork,
    *,
    period: int = 0,
    grid_periods: tuple[int, ...] = (),
    dt_cont_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shifted temperatures (degC, hottest first) and the source and
    sink profiles of ``network``'s coolers and heaters, in the period of
    index ``period`` (the first by default).

    Each cooler is a hot segment and each heater a cold one, between the
    process stream's solved inlet and outlet temperatures (K) at the
    exchanger's duty, shifted by that stream's temperature contribution
    and its multiplier, times ``dt_cont_multiplier`` (the multiplier a
    retrofit of a designed network holds its contributions at).
    The sources and sinks are cascaded apart, so none recovers heat from
    another. The temperatures of the periods of index ``grid_periods``
    join the grid too, carrying no duty.
    """

    sources, sinks = _as_piped_segments(problem, network, period, dt_cont_multiplier)
    every = sources + sinks
    for other in grid_periods:
        # Fresh segments: a collection renames a stream it adds whose name
        # it already holds.
        more_sources, more_sinks = _as_piped_segments(
            problem, network, other, dt_cont_multiplier
        )
        every = every + more_sources + more_sinks
    source = get_process_heat_cascade(
        hot_streams=sources,
        cold_streams=StreamCollection(),
        all_streams=every,
        is_shifted=True,
        is_full_analysis=True,
    )
    sink = get_process_heat_cascade(
        hot_streams=StreamCollection(),
        cold_streams=sinks,
        all_streams=every,
        is_shifted=True,
        is_full_analysis=True,
    )
    return (
        np.asarray(source[ProblemTableLabel.T], dtype=float),
        np.asarray(source[ProblemTableLabel.H_NET_HOT], dtype=float),
        np.asarray(sink[ProblemTableLabel.H_NET_COLD], dtype=float),
    )


def as_piped_heater_load(network: HeatExchangerNetwork, *, period: int = 0) -> float:
    """The duty (kW) ``network``'s heaters carry in the period of index
    ``period``: the load an as-piped heat pump's share is of."""

    return sum(
        float(exchanger.period_states[period].duty)
        for exchanger in network.exchangers
        if exchanger.kind == HeatExchangerKind.HOT_UTILITY
        and exchanger.period_states[period].active
    )


def _as_piped_segments(
    problem, network: HeatExchangerNetwork, period: int, dt_cont_multiplier: float
) -> tuple[StreamCollection, StreamCollection]:
    """``network``'s coolers as hot segments and heaters as cold ones, in
    the period of index ``period``, each stream's contribution scaled once
    more by ``dt_cont_multiplier``; see ``as_piped_profiles``."""

    zone = problem.master_zone
    sources = StreamCollection()
    sinks = StreamCollection()
    for exchanger in network.exchangers:
        if exchanger.kind == HeatExchangerKind.COLD_UTILITY:
            name, side = exchanger.source_stream, "source"
            segments, process = sources, zone.hot_streams
        elif exchanger.kind == HeatExchangerKind.HOT_UTILITY:
            name, side = exchanger.sink_stream, "sink"
            segments, process = sinks, zone.cold_streams
        else:
            continue
        state = exchanger.period_states[period]
        if not state.active or None in (
            getattr(state, f"{side}_inlet_temperature"),
            getattr(state, f"{side}_outlet_temperature"),
        ):
            # Off in this period: no duty, and its temperatures may be unset.
            continue
        stream = _process_stream(process, name)
        segments.add(
            Stream(
                str(exchanger.exchanger_id or name),
                getattr(state, f"{side}_inlet_temperature") - _KELVIN,
                getattr(state, f"{side}_outlet_temperature") - _KELVIN,
                heat_flow=state.duty,
                # The segment is one period wide, so it takes that period's.
                delta_t_contribution=get_period_value(
                    stream.delta_t_contribution, period_idx=period
                ),
                delta_t_contribution_multiplier=(
                    stream.delta_t_contribution_multiplier * dt_cont_multiplier
                ),
            )
        )
    return sources, sinks


def as_piped_period_profiles(
    problem, network: HeatExchangerNetwork, *, dt_cont_multiplier: float = 1.0
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``as_piped_profiles`` in each of the problem's periods, by period id,
    all on one temperature grid, as a shared heat pump design needs."""

    indices = tuple(problem.period_ids.values())
    return {
        period: as_piped_profiles(
            problem,
            network,
            period=index,
            grid_periods=indices,
            dt_cont_multiplier=dt_cont_multiplier,
        )
        for period, index in problem.period_ids.items()
    }


def _process_stream(streams: StreamCollection, name: str) -> Stream:
    """The process stream ``name`` names, as is or without its zone prefix
    (``H1`` for ``Process A.H1``); a bare name several zones share raises
    ``ValueError``."""

    exact = [stream for key, stream in streams.items() if key == name]
    if exact:
        return exact[0]
    matches = [
        (str(key), stream)
        for key, stream in streams.items()
        if str(key).endswith("." + name)
    ]
    if not matches:
        raise ValueError(f"the problem has no process stream {name!r}.")
    if len(matches) > 1:
        raise ValueError(
            f"stream {name!r} could be "
            + " or ".join(sorted(key for key, _ in matches))
            + "; name it with its zone."
        )
    return matches[0][1]
