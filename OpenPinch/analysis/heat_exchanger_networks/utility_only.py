"""Networks for problems with only hot or only cold process streams.

With one side alone there is nothing to recover, so the network is heaters
(or coolers) alone and no solver is needed. Each utility level takes the
duty targeting gives it: the composite curve is cascaded from its pinch end,
the least valuable level first, with targeting's own algorithm. The
composite is then cut where one level's duty ends and the next begins, and
each stream's heat between two cuts goes to that level, so a stream spanning
several levels has utility exchangers in series, the least valuable first.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ...contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from ...domain.configuration import tol
from ...domain.enums import (
    HeatExchangerKind,
    HeatExchangerNetworkDesignMethod,
    StreamID,
)
from ...domain.heat_exchanger import HeatExchanger
from ...domain.heat_exchanger_network import HeatExchangerNetwork
from ...domain.zone import Zone
from ..targeting.utilities import (
    _calculate_assigned_utility_duties,
    accounted_emission_factor,
    is_default_utility,
)
from .costing import area_cost, utility_cost, weighted_mean
from .execution.settings import SynthesisWorkflowSettings
from .prepared_problem import PreparedProblem
from .results.assembly import (
    SynthesisWorkflowResult,
    build_synthesis_result,
    demote_infeasible_outcomes,
)
from .results.record import admit
from .solver.arrays import (
    _default_duties,
    _ordered_stream_items,
    _ordered_utility_items,
    _period_ids_and_weights,
    _segment_identity,
    _segments_for_solver,
    _utility_solver_target,
    _value,
    annual_cost_scales,
    nominal_approach_temperature,
)
from .solver.piecewise import (
    PiecewiseThermalProfile,
    duty_aligned_area_contributions,
    utility_thermal_profile,
)

UTILITY_ONLY_TASK_ID = "hens-task-utility-only"


def is_one_sided(zone: Zone) -> bool:
    """Whether ``zone`` has process streams on one side only."""
    return bool(len(zone.hot_streams)) != bool(len(zone.cold_streams))


@dataclass(frozen=True)
class _Piece:
    """One stream segment in one period: real and shifted ends, in K."""

    identity: str
    t_in: float
    t_out: float
    duty: float
    cp: float
    htc: float
    contribution: float


@dataclass(frozen=True)
class _Side:
    """The present side: heaters (cold streams) or coolers (hot streams)."""

    heating: bool

    @property
    def stream_kind(self) -> str:
        return "cold" if self.heating else "hot"

    def shifted(self, temperature: float, contribution: float) -> float:
        return (
            temperature + contribution if self.heating else temperature - contribution
        )


def checked_given_network(
    problem: PreparedProblem,
    network: HeatExchangerNetwork,
    *,
    area_tolerance: float = 0.0,
    max_hot_utility: float | None = None,
    max_cold_utility: float | None = None,
    min_approach_temperature: float | None = None,
    exchanger_approach_temperatures: Mapping[str, float] | None = None,
) -> tuple[HeatExchangerNetwork, tuple[str, ...]]:
    """``network``, a one-sided problem's, checked against ``problem``.

    With nothing to recover, its duties are the problem's own: its utility
    network (``utility_only_network``) is the reference. ``network`` must
    have its exchangers (by kind and streams), with their duties in every
    period, and each installed area, widened by ``area_tolerance``, must
    cover the area the reference needs; its utility loads must keep to the
    caps and its approaches to the minimum asked. Returns ``network`` with
    the reference's stream data, so verification checks it against this
    problem whatever it was read from, and the failures (review of #695).
    """
    reference = utility_only_network(
        problem,
        held=bool((network.source_metadata or {}).get("utility_level_targets")),
    )

    def pair(exchanger) -> tuple:
        return (exchanger.kind, exchanger.source_stream, exchanger.sink_stream)

    given = {}
    for exchanger in network.exchangers:
        given.setdefault(pair(exchanger), exchanger)
    failures: list[str] = []
    if tuple(network.period_ids) != tuple(reference.period_ids):
        # Each period's duties are compared: a network of other periods
        # leaves some unchecked, and would be returned without them.
        return network, (
            f"the network has periods {tuple(network.period_ids)!r}, the "
            f"problem {tuple(reference.period_ids)!r}",
        )
    rebuilt = []
    for exchanger in reference.exchangers:
        name = exchanger.exchanger_id
        found = given.pop(pair(exchanger), None)
        if found is None:
            failures.append(f"no exchanger carries {name}'s duty")
            continue
        # The problem's own operating states and slices, at the given id
        # and installed area (or the slices' area, within the tolerance):
        # the given network's states may be of other temperatures.
        rebuilt.append(
            exchanger.model_copy(
                update={
                    "exchanger_id": found.exchanger_id,
                    "area": max(
                        float(found.area or 0.0),
                        float(exchanger.segment_design_area or 0.0),
                    ),
                    "capital_cost": found.capital_cost,
                }
            )
        )
        for wanted, held in zip(
            exchanger.period_states, found.period_states, strict=True
        ):
            if abs(wanted.duty - held.duty) > max(1e-3, 1e-4 * abs(wanted.duty)):
                failures.append(
                    f"{name} carries {held.duty:.6g} kW where the problem needs "
                    f"{wanted.duty:.6g} kW in period {wanted.period_id!r}"
                )
        needed = float(exchanger.area or 0.0)
        installed = float(found.area or 0.0) * (1.0 + float(area_tolerance))
        if installed < needed * (1.0 - 1e-6):
            failures.append(
                f"{name} has area {float(found.area or 0.0):.6g} m2, below the "
                f"{needed:.6g} m2 its duty needs"
            )
        limit = (exchanger_approach_temperatures or {}).get(
            str(found.exchanger_id), min_approach_temperature
        )
        if limit is not None:
            for state in exchanger.period_states:
                # Both ends, and both ends of every area slice: on a segmented
                # stream against a sliding utility the closest approach can
                # be inside the exchanger.
                ends = (
                    (state.source_inlet_temperature, state.sink_outlet_temperature),
                    (state.source_outlet_temperature, state.sink_inlet_temperature),
                    *(
                        pair
                        for piece in exchanger.segment_area_contributions
                        if piece.period == state.period_id
                        for pair in (
                            (
                                piece.hot_inlet_temperature,
                                piece.cold_outlet_temperature,
                            ),
                            (
                                piece.hot_outlet_temperature,
                                piece.cold_inlet_temperature,
                            ),
                        )
                    ),
                )
                closest = min(
                    (hot - cold for hot, cold in ends if None not in (hot, cold)),
                    default=None,
                )
                if state.active and closest is not None and closest < limit - 1e-6:
                    failures.append(
                        f"{name} approaches to {closest:.6g} K, below the "
                        f"{float(limit):.6g} K asked"
                    )
                    break
    for leftover in given.values():
        if any(state.duty > 0.0 for state in leftover.period_states):
            failures.append(
                f"{leftover.exchanger_id} carries duty the problem gives no "
                "exchanger of its streams"
            )
    for kind, cap in (
        (HeatExchangerKind.HOT_UTILITY, max_hot_utility),
        (HeatExchangerKind.COLD_UTILITY, max_cold_utility),
    ):
        if cap is None:
            continue
        for period_id in reference.period_ids:
            load = reference.total_duty(kind=kind, period_id=period_id)
            if load > float(cap) + max(1e-3, 1e-4 * abs(float(cap))):
                failures.append(
                    f"its {kind.value} load {load:.6g} kW is above the "
                    f"{float(cap):.6g} kW asked in period {period_id!r}"
                )
    loads = ("hot_utility_load", "cold_utility_load")
    capital = float(network.capital_cost or 0.0)
    utility = float(reference.utility_cost or 0.0)
    checked = network.model_copy(
        update={
            "exchangers": tuple(rebuilt) if not failures else network.exchangers,
            # The problem's utility cost; the installed units' capital.
            "utility_cost": utility,
            "total_annual_cost": utility + capital,
            "objective_value": utility + capital,
            # That cost holds no process component's electricity: a design
            # call adds it to its result.
            "process_component_work": 0.0,
            "process_component_electricity_cost": 0.0,
            # The period-weighted loads the problem gives.
            "summary_metrics": {
                # A given minimum replaces the recorded one and any mark that
                # it was only a hand-written network's guard.
                **{
                    key: value
                    for key, value in (network.summary_metrics or {}).items()
                    if min_approach_temperature is None or key != "approach_is_guard"
                },
                **{key: reference.summary_metrics[key] for key in loads},
                # A given minimum is recorded, as a solved network records
                # it, for later ratings to hold.
                **(
                    {}
                    if min_approach_temperature is None
                    else {"approach_temperature": float(min_approach_temperature)}
                ),
            },
            "source_metadata": {
                **(network.source_metadata or {}),
                **reference.source_metadata,
            },
            "solver_axis_metadata": reference.solver_axis_metadata,
        }
    )
    return checked, tuple(failures)


def utility_only_workflow(
    problem: PreparedProblem,
    settings: SynthesisWorkflowSettings,
    *,
    network: HeatExchangerNetwork | None = None,
    failures: Sequence[str] = (),
) -> SynthesisWorkflowResult:
    """The one network a one-sided problem has, as a synthesis workflow result.

    With ``network`` (a rating, a duty optimisation or a retrofit's base of
    a one-sided problem's network, checked by ``checked_given_network``),
    that network as it stands: with nothing to recover its duties are its
    streams'. ``failures`` fail its outcome (review finding 76).
    """
    start = perf_counter()
    task = HeatExchangerNetworkSynthesisTask(
        task_id=UTILITY_ONLY_TASK_ID,
        run_id=settings.run_id,
        method=HeatExchangerNetworkDesignMethod.PinchDesign,
        dt_cont_multiplier=1.0,
        problem_id=settings.problem_id,
        workspace_variant=settings.workspace_variant,
        period_id=settings.period_id,
    )
    network = (
        utility_only_network(problem) if network is None else network
    ).model_copy(
        update={
            "run_id": settings.run_id,
            "task_id": task.task_id,
            "method": task.method,
        }
    )
    _refuse_forbidden_pairs(problem, network)
    outcome = (
        HeatExchangerNetworkSynthesisTaskOutcome(
            task=task,
            status="failed",
            error="; ".join(failures),
        )
        if failures
        else HeatExchangerNetworkSynthesisTaskOutcome(
            task=task,
            status="success",
            network=network,
            objective_value=network.total_annual_cost,
            solver_status="optimal",
        )
    )
    admit(outcome)
    outcomes = demote_infeasible_outcomes((outcome,))
    return SynthesisWorkflowResult(
        tasks=(task,),
        outcomes=outcomes,
        accepted_result=build_synthesis_result(settings, (task,), outcomes),
        total_run_time=perf_counter() - start,
    )


def _refuse_forbidden_pairs(
    problem: PreparedProblem, network: HeatExchangerNetwork
) -> None:
    """Raise when ``network`` uses a pair ``HENS_FORBIDDEN_MATCHES`` names.

    A one-sided problem's network is set by its utility targets: each level
    carries the duty targeting gives it, on the streams it reaches. There is
    no other match to move a forbidden pair's duty to, so the design is
    refused rather than returned with it.
    """

    def named(name: str, key: str) -> bool:
        return key == name or key.endswith("." + name)

    used = [
        (hot, cold)
        for hot, cold in problem.master_zone.config.hens.forbidden_matches
        if any(
            named(hot, str(e.source_stream)) and named(cold, str(e.sink_stream))
            for e in network.exchangers
        )
    ]
    if used:
        pairs = ", ".join(f"{hot} to {cold}" for hot, cold in used)
        raise ValueError(
            "HENS_FORBIDDEN_MATCHES cannot be honoured: a problem with only "
            "hot or only cold streams has one network, set by its utility "
            f"targets, and it needs {pairs}. Change the utilities the "
            "targets may use (a utility's maximum heat flow, say) instead."
        )


def utility_only_network(
    problem: PreparedProblem, *, held: bool | None = None
) -> HeatExchangerNetwork:
    """Heaters or coolers serving every stream at the targeted utility levels.

    The levels go in the case's own order, as its targets (Codex review of
    #818). ``held`` takes the least valuable level first whatever the prices
    (``None``: when ``HENS_UTILITY_PLACEMENT`` is "temperature"). The network
    then records the levels it uses (``utility_level_targets``), as a pinch
    design records those it holds, so a site design takes it for its
    process's level-held one.
    """
    from .site.seeds import process_level_duties

    zone = problem.master_zone
    side = _Side(heating=bool(len(zone.cold_streams)))
    streams = _ordered_stream_items(
        problem,
        (zone.cold_streams if side.heating else zone.hot_streams).items(),
    )
    utilities = _ordered_utility_items(
        problem,
        (zone.hot_utilities if side.heating else zone.cold_utilities).items(),
        _default_duties(problem, nominal_approach_temperature(zone.config, 1.0)),
    )
    if any(utility.has_segments for _, utility, _ in utilities):
        raise ValueError(
            "a network for only hot or only cold streams needs unsegmented utilities."
        )
    period_ids, weights = _period_ids_and_weights(zone)
    costing = zone.config.costing
    price_scale, capital_scale = annual_cost_scales(costing)
    if held is None:
        held = zone.config.hens.utility_placement == "temperature"
    by_price = zone.config.direct.utility_order == "price" and not held

    # states[(utility, stream)][n]: the exchanger's duty, slices and temperatures.
    states: dict[tuple[int, int], dict[int, tuple]] = {}
    utility_cost_by_period = []
    load_by_period = []
    for n in range(len(period_ids)):
        pieces = [_pieces(key, stream, n) for key, stream, _ in streams]
        levels = _level_duties(
            side,
            pieces,
            utilities,
            n,
            by_price=by_price,
            carbon_price=costing.carbon_price,
        )
        bands = _bands(side, pieces, utilities, levels, n)
        load_by_period.append(sum(levels))
        utility_cost_by_period.append(
            sum(
                utility_cost(
                    duty,
                    price=_effective_price(utilities[u][1], n, costing) * price_scale,
                )
                for u, duty in enumerate(levels)
            )
        )
        for u, (low, high) in bands.items():
            for s, stream_pieces in enumerate(pieces):
                exchanger = _band_exchanger(
                    side, stream_pieces, low, high, utilities[u], zone, n, period_ids
                )
                if exchanger is not None:
                    states.setdefault((u, s), {})[n] = exchanger

    exchangers = [
        _exchanger(side, streams[s][0], utilities[u][0], states[(u, s)], period_ids)
        for u, s in sorted(states, key=lambda pair: (pair[1], pair[0]))
    ]
    weight_sum = float(sum(weights))
    annual_utility_cost = weighted_mean(weights, utility_cost_by_period)
    capital_cost = float(costing.hx_unit_cost) * capital_scale * len(
        exchangers
    ) + area_cost(
        float(costing.hx_area_coeff) * capital_scale,
        float(costing.hx_area_exp),
        (exchanger.area for exchanger in exchangers),
    )
    load = sum(w * q for w, q in zip(weights, load_by_period)) / weight_sum
    kind = "hot" if side.heating else "cold"
    network = HeatExchangerNetwork(
        exchangers=tuple(exchangers),
        objective_value=annual_utility_cost + capital_cost,
        total_annual_cost=annual_utility_cost + capital_cost,
        utility_cost=annual_utility_cost,
        capital_cost=capital_cost,
        summary_metrics={
            "total_units": len(exchangers),
            "recovery_units": 0,
            "hot_utility_units": len(exchangers) if side.heating else 0,
            "cold_utility_units": 0 if side.heating else len(exchangers),
            "hot_utility_load": load if side.heating else 0.0,
            "cold_utility_load": 0.0 if side.heating else load,
            "recovery_load": 0.0,
            "dt_cont_multiplier": 1.0,
        },
        solver_axis_metadata={
            "axis_maps": {
                f"{side.stream_kind}_process_streams": {
                    key: index for index, (key, _, _) in enumerate(streams)
                },
                f"{kind}_utilities": {
                    key: index for index, (key, _, _) in enumerate(utilities)
                },
            }
        },
        source_metadata={
            "solver_framework": "utility only",
            "solver_non_isothermal_model": True,
            "dt_cont_multiplier": 1.0,
            f"{side.stream_kind}_stream_total_duties": [
                sum(piece.duty for piece in _pieces(key, stream, 0))
                for key, stream, _ in streams
            ],
            f"{side.stream_kind}_stream_total_duties_by_period": [
                [
                    sum(piece.duty for piece in _pieces(key, stream, n))
                    for key, stream, _ in streams
                ]
                for n in range(len(period_ids))
            ],
        },
    )
    if not held:
        return network
    levels = {"utility_level_targets": process_level_duties(network)}
    return network.model_copy(
        update={"source_metadata": network.source_metadata | levels}
    )


def _effective_price(utility, n: int, costing) -> float:
    """``utility``'s price ($/MWh) in period ``n``, its carbon priced in."""
    price = _value(utility.price, "$/MW/h", period_idx=n)
    carbon = float(getattr(costing, "carbon_price", 0.0))
    if carbon:
        price += carbon * accounted_emission_factor(utility, n)
    return price


def _pieces(key: str, stream, n: int) -> list[_Piece]:
    """A stream's segments in period ``n``, from supply to target."""
    pieces = []
    for index, segment in enumerate(_segments_for_solver(stream)):
        duty = _value(segment.heat_flow, "kW", period_idx=n)
        if duty <= tol:
            continue
        t_in = _value(segment.supply_temperature, "K", period_idx=n)
        t_out = _value(segment.target_temperature, "K", period_idx=n)
        pieces.append(
            _Piece(
                identity=_segment_identity(key, index),
                t_in=t_in,
                t_out=t_out,
                duty=duty,
                cp=duty / abs(t_out - t_in),
                htc=_value(
                    segment.heat_transfer_coefficient,
                    "kW/m^2/delta_degC",
                    period_idx=n,
                ),
                contribution=_value(
                    segment.effective_delta_t_contribution,
                    "delta_degC",
                    period_idx=n,
                ),
            )
        )
    return pieces


def _shifted_span(side: _Side, piece: _Piece) -> tuple[float, float]:
    low, high = sorted((piece.t_in, piece.t_out))
    return (
        side.shifted(low, piece.contribution),
        side.shifted(high, piece.contribution),
    )


def _composite(
    side: _Side, pieces: Sequence[Sequence[_Piece]], levels: Sequence[float] = ()
):
    """Shifted temperatures, descending, and the heat from the pinch end to each.

    ``levels`` (shifted, K) add rows, as utility levels add problem-table
    intervals: targeting reads the heat a utility can supply at those rows.
    """
    spans = [(_shifted_span(side, p), p.cp) for row in pieces for p in row]
    temperatures = np.array(
        sorted(
            {t for (low, high), _ in spans for t in (low, high)} | set(levels),
            reverse=True,
        )
    )

    def heat_below(t: float) -> float:
        return sum(cp * max(0.0, min(high, t) - low) for (low, high), cp in spans)

    below = np.array([heat_below(t) for t in temperatures])
    # Heaters fill from the cold end, coolers from the hot end; a period in
    # which nothing runs has no heat at all.
    heat = below if side.heating or not below.size else below[0] - below
    return temperatures, heat


def _level_duties(
    side: _Side,
    pieces,
    utilities,
    n: int,
    *,
    by_price: bool = True,
    carbon_price: float = 0.0,
) -> list[float]:
    """Each utility's duty in period ``n``, as targeting assigns it, in the
    case's order (``by_price``, carbon at ``carbon_price`` in $/t priced in,
    else by temperature)."""
    levels = [
        _value(getattr(utility, name), "K", period_idx=n)
        for _, utility, _ in utilities
        for name in ("shifted_minimum_temperature", "shifted_maximum_temperature")
    ]
    temperatures, heat = _composite(side, pieces, levels)
    # Targeting reads each utility's level in the unit it is stored in.
    reference = utilities[0][1].shifted_maximum_temperature
    offset = float(reference[n]) - _value(reference, "K", period_idx=n)
    return list(
        _calculate_assigned_utility_duties(
            T_vals=temperatures + offset,
            H_vals=heat,
            u_ls=[utility for _, utility, _ in utilities],
            pinch_row=len(temperatures) - 1 if side.heating else 0,
            is_hot_ut=side.heating,
            is_real_temperatures=False,
            idx=n,
            by_price=by_price,
            carbon_price=carbon_price,
        )
    )


def _bands(
    side: _Side, pieces, utilities, levels: Sequence[float], n: int
) -> dict[int, tuple]:
    """Each used utility's shifted temperature band on the composite.

    Levels are cut from the pinch end in targeting's order: the coldest hot
    utility (or hottest cold utility) first, a default utility last.
    """
    temperatures, heat = _composite(side, pieces)
    order = sorted(
        (u for u, duty in enumerate(levels) if duty > tol),
        key=lambda u: _assignment_rank(side, utilities[u][1], n),
    )
    # np.interp needs ascending heat: from the pinch end.
    ascending_heat = heat[::-1] if side.heating else heat
    ascending_t = temperatures[::-1] if side.heating else temperatures
    bands = {}
    assigned = 0.0
    for u in order:
        start, end = assigned, assigned + levels[u]
        bounds = np.interp([start, end], ascending_heat, ascending_t)
        bands[u] = (min(bounds), max(bounds))
        assigned = end
    return bands


def _assignment_rank(side: _Side, utility, n: int) -> tuple:
    """Targeting's order: least valuable shifted level first, a default last."""
    low = _value(utility.shifted_minimum_temperature, "K", period_idx=n)
    high = _value(utility.shifted_maximum_temperature, "K", period_idx=n)
    level = (high, low) if side.heating else (-low, -high)
    return (is_default_utility(utility), *level)


def _band_exchanger(side, stream_pieces, low, high, utility_item, zone, n, period_ids):
    """The duty and slices of one stream's exchanger in a shifted band, if any."""
    key, utility, _ = utility_item
    duty = 0.0
    real_low, real_high = None, None
    shifted_low, shifted_high = None, None
    for piece in stream_pieces:
        span_low, span_high = _shifted_span(side, piece)
        overlap_low, overlap_high = max(span_low, low), min(span_high, high)
        if overlap_high - overlap_low <= tol:
            continue
        duty += piece.cp * (overlap_high - overlap_low)
        offset = piece.contribution if side.heating else -piece.contribution
        pieces_low, pieces_high = overlap_low - offset, overlap_high - offset
        real_low = pieces_low if real_low is None else min(real_low, pieces_low)
        real_high = pieces_high if real_high is None else max(real_high, pieces_high)
        shifted_low = (
            overlap_low if shifted_low is None else min(shifted_low, overlap_low)
        )
        shifted_high = (
            overlap_high if shifted_high is None else max(shifted_high, overlap_high)
        )
    if duty <= tol:
        return None
    utility_in = _value(utility.supply_temperature, "K", period_idx=n)
    utility_out = _utility_solver_target(utility, zone, period_idx=n)
    # A sliding utility with a fixed outlet may face, on the composite, a
    # stream that enters near that outlet (review finding 52): it then leaves
    # this heater (cooler) where the composite meets the stream's inlet, its
    # shifted temperature there plus (less) its own contribution, not at its
    # outlet, which would cross the stream.
    if side.heating:
        contribution = utility_in - _value(
            utility.shifted_maximum_temperature, "K", period_idx=n
        )
        utility_out = min(utility_in, max(utility_out, shifted_low + contribution))
    else:
        contribution = (
            _value(utility.shifted_minimum_temperature, "K", period_idx=n) - utility_in
        )
        utility_out = max(utility_in, min(utility_out, shifted_high - contribution))
    utility_profile = utility_thermal_profile(
        identity=key,
        inlet_temperature=utility_in,
        outlet_temperature=utility_out,
        duty=duty,
        heat_transfer_coefficient=_value(
            utility.heat_transfer_coefficient, "kW/m^2/delta_degC", period_idx=n
        ),
    )
    stream_profile = _profile(stream_pieces)
    if side.heating:
        slices = duty_aligned_area_contributions(
            utility_profile,
            stream_profile,
            duty=duty,
            hot_inlet_temperature=utility_in,
            cold_inlet_temperature=real_low,
            period=period_ids[n],
        )
        stream_in, stream_out = real_low, real_high
    else:
        slices = duty_aligned_area_contributions(
            stream_profile,
            utility_profile,
            duty=duty,
            hot_inlet_temperature=real_high,
            cold_inlet_temperature=utility_in,
            period=period_ids[n],
        )
        stream_in, stream_out = real_high, real_low
    return duty, slices, utility_in, utility_out, stream_in, stream_out


def _profile(pieces: Sequence[_Piece]) -> PiecewiseThermalProfile:
    return PiecewiseThermalProfile(
        identities=tuple(piece.identity for piece in pieces),
        temperatures_in=np.array([piece.t_in for piece in pieces]),
        temperatures_out=np.array([piece.t_out for piece in pieces]),
        duties=np.array([piece.duty for piece in pieces]),
        heat_capacity_flowrates=np.array([piece.cp for piece in pieces]),
        heat_transfer_coefficients=np.array([piece.htc for piece in pieces]),
        temperature_contributions=np.array([piece.contribution for piece in pieces]),
    )


def _exchanger(side, stream_key, utility_key, by_period, period_ids):
    from ...domain.heat_exchanger_period_state import HeatExchangerPeriodState

    period_states = []
    slices = []
    for n, period_id in enumerate(period_ids):
        if n not in by_period:
            period_states.append(
                HeatExchangerPeriodState(
                    period_id=period_id, period_idx=n, duty=0.0, active=False
                )
            )
            continue
        duty, period_slices, utility_in, utility_out, stream_in, stream_out = by_period[
            n
        ]
        slices.extend(period_slices)
        if side.heating:
            temperatures = dict(
                source_inlet_temperature=utility_in,
                source_outlet_temperature=utility_out,
                sink_inlet_temperature=stream_in,
                sink_outlet_temperature=stream_out,
            )
        else:
            temperatures = dict(
                source_inlet_temperature=stream_in,
                source_outlet_temperature=stream_out,
                sink_inlet_temperature=utility_in,
                sink_outlet_temperature=utility_out,
            )
        period_states.append(
            HeatExchangerPeriodState(
                period_id=period_id, period_idx=n, duty=duty, **temperatures
            )
        )
    if side.heating:
        return HeatExchanger(
            exchanger_id=f"hot-utility:{utility_key}->{stream_key}",
            kind=HeatExchangerKind.HOT_UTILITY,
            source_stream=utility_key,
            sink_stream=stream_key,
            source_stream_role=StreamID.Utility,
            sink_stream_role=StreamID.Process,
            period_states=tuple(period_states),
            segment_area_contributions=tuple(slices),
        )
    return HeatExchanger(
        exchanger_id=f"cold-utility:{stream_key}->{utility_key}",
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream=stream_key,
        sink_stream=utility_key,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Utility,
        period_states=tuple(period_states),
        segment_area_contributions=tuple(slices),
    )


__all__ = [
    "UTILITY_ONLY_TASK_ID",
    "is_one_sided",
    "utility_only_network",
    "utility_only_workflow",
]
