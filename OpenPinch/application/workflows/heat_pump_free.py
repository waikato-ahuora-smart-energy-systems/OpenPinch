"""The free heat pump in network evolution, on a heat pump design case.

Review row 10.10, the 2026-11-25 plan's row 6.6. A heat pump design case
holds one machine's condenser and evaporator as process streams at the
point its target was solved at. The outer loop
(``analysis.heat_pumps.outer_loop``) moves that point; each point it
checks is a case whose streams sit there on the actual cycle.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from functools import cmp_to_key

from ...analysis.heat_exchanger_networks.costing import marginal_rates
from ...analysis.heat_exchanger_networks.errors import WorkflowContractError
from ...analysis.heat_exchanger_networks.heat_pump_cost import (
    rejected_heat_terms,
    rejection_prices,
    with_exchanger_capital,
)
from ...analysis.heat_exchanger_networks.models.free_heat_pump import (
    free_heat_pump_point,
    site_duty_network,
)
from ...analysis.heat_exchanger_networks.results.selection import ranked_networks
from ...analysis.heat_exchanger_networks.solver.arrays import (
    heat_pump_stream_levels,
    heat_pump_stream_machines,
    heat_pump_stream_roles,
)
from ...analysis.heat_pumps.design_point import (
    circuit_condensing_temperatures,
    circuit_evaporating_temperatures,
    design_point,
    evaluate_design_point,
    level_offsets,
    machine_capital,
    period_points,
    turndown_gap,
    with_level_offsets,
)
from ...analysis.heat_pumps.local_model import (
    VAPOUR_COMPRESSION_CASCADE_RANGE_SHARE,
    LocalLevelsModel,
)
from ...analysis.heat_pumps.outer_loop import (
    FixedSolve,
    OuterLoopOutcome,
    OuterLoopSettings,
    run_outer_loop,
)
from ...contracts.hpr_design_point import HeatPumpDesignLevel
from ...domain.configuration import Configuration, tol
from ...domain.enums import HeatExchangerKind, HeatPumpAndRefrigerationCycle
from ...domain.heat_exchanger_network import FreeHeatPumpRecord
from ...domain.value import Value
from .._problem.arguments import temporary_zone_configuration
from .case_derivation import heat_pump_stream_records, level_spanning
from .heat_pump_design import (
    HeatPumpDesignCase,
    _costing,
    _most_exchangers,
    ambient_year,
    at_exact_duties,
    capped_heat_pump_streams,
    rejecting_on,
)
from .site_levels import site_cost

__all__ = [
    "design_hens",
    "evaluated",
    "free_heat_pump",
    "freeable",
    "rescue_heat_pump",
    "run_at_point",
    "within_exchanger_cap",
]

# What a machine may sit under its turndown and still hold, as its target's
# operation may (``_multiperiod.operation``).
_TURNDOWN_TOLERANCE = 1e-6

# The design's arguments that set its configuration
# (``design.heat_exchanger_network``'s ``_arguments``).
_CONFIGURING = (
    "options",
    "period_id",
    "width",
    "depth",
    "dt_cont_multipliers",
    "derivative_thresholds",
    "stages",
    "pack_stages",
    "solver",
    "max_parallel",
    "best_solutions",
    "solve_tolerance",
)


def _configuration(case, arguments) -> dict:
    """The configuration a design of ``case`` with ``arguments`` runs with."""
    _runtime, configuration = case.design._arguments(
        **{"period_id": None} | {key: arguments.get(key) for key in _CONFIGURING}
    )
    return configuration


def design_hens(case, arguments):
    """The HENS configuration group a design of ``case`` with ``arguments``
    (``design.heat_exchanger_network``'s keywords) runs with."""
    return case.design._effective_hens(_configuration(case, arguments))


# What each $ a machine costs over HPR_CAPITAL_BUDGET adds to a network's
# yearly cost in the loop alone ($/y): more than any network saves by it.
_OVER_BUDGET_PRICE = 100.0
# The share of its budget a machine over it is shrunk towards in a pass.
_BUDGET_AIM = 0.98
# The least scale a free evaporator's box goes down to: its duty must stay
# above zero, whatever the lift a pass allows.
_LEAST_EVAPORATOR_SCALE = 1e-3


def evaluated(point, *, within_limits: bool = True):
    """The machine at ``point`` (``evaluate_design_point``, refusing one
    past the machine's limits when ``within_limits``); ``ValueError``
    when it does no work there, a lift of zero, which is no heat pump and
    which its record cannot price per kW of work."""
    performance = evaluate_design_point(point, within_limits=within_limits)
    if not performance.work > 0.0:
        raise ValueError("The machine does no work at this design point.")
    return performance


def freeable(run: HeatPumpDesignCase) -> bool:
    """Whether the loop can free ``run``'s machine: a heat pump or a
    refrigerator whose levels the evaluator takes, a Carnot machine or a
    vapour compression cascade of any levels (W12 row 12.4, R11) or another
    with one condenser and one evaporator; over several periods, one that runs in
    each (plan row 6.8: it moves at its own point in each period; a period
    it is off in is not modelled yet). The air a heat pump's evaporator
    draws on, or a refrigerator's condenser rejects to, if any, is freed
    with it."""
    point = design_point(run.target)
    periods = len(run.case.period_ids)
    if periods > 1:
        # A period with no load is left out of the shared solve: the
        # target then holds fewer points than the case has periods.
        points = period_points(run.target)
        if len(points) != periods or not all(
            _duty(one.condensers) > 0.0 and _takes_levels(one) for one in points
        ):
            return False
    return _takes_levels(point)


def _air_role(point) -> str:
    """The role of the machine's air: the source a heat pump's evaporators
    draw on, or the sink a refrigerator's condensers reject to."""
    return "ambient_sink" if point.duty == "refrigeration" else "ambient_source"


def _cascade(start) -> bool:
    """Whether the machine at ``start`` (a point, or one per period) is a
    vapour compression cascade of more than one stage."""
    point = start[0] if isinstance(start, tuple) else start
    return (
        point.cycle == HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
        and len(point.condensers) + len(point.evaporators) > 2
    )


def _takes_levels(point) -> bool:
    """Whether the evaluator takes ``point``'s levels: any for a Carnot
    machine or a vapour compression cascade (R11), one condenser and one
    evaporator for another."""
    any_levels = (
        HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        HeatPumpAndRefrigerationCycle.ParallelCarnot.value,
        HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
    )
    return point.cycle in any_levels or (
        len(point.condensers) == 1 and len(point.evaporators) == 1
    )


def free_heat_pump(
    run: HeatPumpDesignCase, view, *, arguments, capital_budget: float | None = None
) -> tuple[HeatPumpDesignCase, object, OuterLoopOutcome | None]:
    """``run``'s machine freed on the topology of ``view``'s best network
    within the cap on exchangers per heat pump stream
    (``HENS_HEAT_PUMP_STREAM_EXCHANGERS``, as the ranking applies it).

    ``view`` is the design of ``run.case`` at ``run.multiplier`` with
    ``arguments`` (``design.heat_exchanger_network``'s keywords), whose
    configuration's ``HENS_HEAT_PUMP_*`` keys set the loop. Each
    pass solves that topology with the machine's condenser and evaporator
    free (``free_heat_pump_point``), and each point it reaches is checked
    by optimising the topology's duties for cost on the case at that point
    (``run_at_point``), at the approach the design held. The first
    incumbent is that network with ``run``'s machine; the run and view
    returned are those of the network kept, with the outcome. With no
    network within the cap, ``run`` and ``view`` are returned with no
    outcome.
    """
    configuration = _configuration(run.case, arguments)
    hens = run.case.design._effective_hens(configuration)
    # The cheapest network the ranking keeps: one within the cap on
    # exchangers per heat pump stream (HENS_HEAT_PUMP_STREAM_EXCHANGERS).
    capped = capped_heat_pump_streams(run.case)
    eligible = [
        outcome.network
        for outcome in ranked_networks(view.result)
        if _most_exchangers(outcome.network, capped) <= hens.heat_pump_stream_exchangers
    ]
    if not eligible:
        return run, view, None
    topology = eligible[0]
    if _staged_utilities(topology, run, arguments):
        return run, view, None
    moved = _moved(
        run,
        topology,
        topology,
        None,
        FixedSolve(
            network=(run, view),
            cost=topology.total_annual_cost + run.record.annual_cost,
        ),
        arguments=arguments,
        capital_budget=capital_budget,
    )
    return moved if moved is not None else (run, view, None)


def free_site_heat_pump(run, view, *, arguments, capital_budget=None):
    """``run``'s utility machine freed on ``view``'s best site network (W12
    row 12.12), as ``free_heat_pump`` frees a process machine, with
    ``arguments`` those of ``design.total_site_heat_exchanger_network``.

    The machine heats and cools the site's levels, so each level's
    temperature stays at its level and its duty alone is free (user
    2026-12-17). The first incumbent is that network with ``run``'s
    machine at its site cost. With placed levels the network names the
    placed case's utilities: the loop moves the machine on the case the
    view says its network was designed on (``designed_case``)."""
    designed = getattr(view, "designed_case", None)
    if designed is not None:
        run = replace(run, case=designed)
    topology = ranked_networks(view.result)[0].network
    moved = _moved(
        run,
        topology,
        topology,
        None,
        FixedSolve(
            network=(run, view),
            cost=site_cost(topology) + run.record.annual_cost,
        ),
        arguments=arguments,
        capital_budget=capital_budget,
        site=True,
    )
    return moved if moved is not None else (run, view, None)


def rescue_heat_pump(
    run: HeatPumpDesignCase, unfitted, *, arguments, capital_budget: float | None = None
):
    """``run``'s machine moved until ``unfitted`` (an ``UnfittedNetwork``
    of ``run.case``: a network whose fit to every period could not keep its
    design approach) fits there: the run, view and outcome of the cheapest
    point the loop reaches where the network the fit started from fits at
    that approach, or ``None`` when it reaches none (W12 row 12.0).

    As ``free_heat_pump``, but from no incumbent: each pass solves the
    synthesised network's topology with the machine free, and checks the
    padded network at the design approach on the case at the point.
    """
    if _staged_utilities(unfitted.network, run, arguments):
        return None
    return _moved(
        run,
        unfitted.network,
        unfitted.start,
        unfitted.approach,
        FixedSolve(network=None, cost=math.inf),
        arguments=arguments,
        capital_budget=capital_budget,
        free_approach=unfitted.approach,
    )


def within_exchanger_cap(run: HeatPumpDesignCase, view, arguments) -> bool:
    """Whether ``view`` holds a network the design's view keeps: one within
    the cap on exchangers per heat pump stream of ``run``'s case
    (``HENS_HEAT_PUMP_STREAM_EXCHANGERS``, as ``heat_pump_design_view``
    applies it)."""
    limit = design_hens(run.case, arguments).heat_pump_stream_exchangers
    capped = capped_heat_pump_streams(run.case)
    return any(
        _most_exchangers(outcome.network, capped) <= limit
        for outcome in ranked_networks(view.result)
    )


def _meets_utility(topology) -> set[str]:
    """The streams ``topology`` heats or cools with a stream-end utility
    in some period."""
    return {
        exchanger.sink_stream
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY
        else exchanger.source_stream
        for exchanger in topology.exchangers
        if exchanger.kind is not HeatExchangerKind.RECOVERY
        and any(state.active for state in exchanger.period_states)
    }


def _held_range(keys, meets: set[str], temperature_range: float) -> float:
    """A side's temperature range: 0 when the network meets one of its
    streams with a utility (user 2026-12-17), since a free stream that
    shifts may not meet one; its duty stays free."""
    keys = (keys,) if isinstance(keys, str) else keys
    return 0.0 if any(key in meets for key in keys) else temperature_range


def _staged_utilities(topology, run, arguments) -> bool:
    """Whether ``topology`` has a heater or cooler between stages, which
    the free solve does not offer (it says so when asked to free)."""
    if any(
        exchanger.kind is not HeatExchangerKind.RECOVERY and exchanger.stage is not None
        for exchanger in topology.exchangers
    ):
        # The free solve offers stream-end heaters and coolers alone.
        _say(
            arguments,
            "does not take a network with heaters or coolers between stages; "
            f"machine {run.record.machine} keeps its streams fixed.",
        )
        return True
    return False


def _moved(
    run,
    topology,
    check,
    approach,
    incumbent,
    *,
    arguments,
    capital_budget=None,
    free_approach=None,
    site=False,
):
    """The outer loop from ``incumbent``: each pass frees the machine on
    ``topology`` and checks ``check`` at ``approach`` (duty optimisation
    arguments) on the case at the point reached. The kept run, view and
    outcome, or ``None`` when no check fitted and there was no incumbent.
    With ``approach`` ``None``, ``check``'s own design approach. With
    ``free_approach`` (a design approach: each pair's contributions at its
    ``dt_cont_multiplier``), the free solve holds it, at that multiplier
    over the evolution share (``HENS_MIN_EXCHANGER_APPROACH_SHARE``, which
    the evolution task floors each pair by); otherwise the evolution floor
    at ``run``'s multiplier."""
    configuration = _configuration(run.case, arguments)
    hens = run.case.design._effective_hens(configuration)
    settings = OuterLoopSettings(
        temperature_range=float(hens.heat_pump_temperature_range),
        size_range=float(hens.heat_pump_size_range),
        passes=int(hens.heat_pump_passes),
        tolerance_temperature=float(hens.heat_pump_tolerance_temperature),
        tolerance_size=float(hens.heat_pump_tolerance_size),
        cost_tolerance=float(hens.heat_pump_cost_tolerance),
    )
    if run.target.hpr_simulation_backend == "tespy":
        warnings.warn(
            f"The heat pump {run.record.machine} was targeted on TESPy and is "
            "moved on CoolProp's cycle, the one the free heat pump has.",
            UserWarning,
            stacklevel=2,
        )
    placements = ("process", "utility") if site else ("process",)
    # A machine shared over periods starts at its target's point in each
    # (plan row 6.8, per-period temperatures).
    start = (
        period_points(run.target)
        if len(run.case.period_ids) > 1
        else design_point(run.target)
    )
    if _cascade(start):
        # A vapour compression cascade's levels model holds over half the
        # range (R11 step 3, ``VAPOUR_COMPRESSION_CASCADE_RANGE_SHARE``).
        settings = replace(
            settings,
            temperature_range=settings.temperature_range
            * VAPOUR_COMPRESSION_CASCADE_RANGE_SHARE,
        )
    if site:
        # A site machine's levels stay at the site's levels: their duties
        # alone are free (user 2026-12-17).
        settings = replace(settings, temperature_range=0.0)

    costing = _costing(run.case, configuration)
    # Each solved check's network, the start a failed check is tried again
    # from.
    solved_checks = []

    def installed(record, network):
        """``record`` with what the exchangers of ``network`` on its streams
        cost, which HPR_CAPITAL_BUDGET holds too (user 2026-12-27), and its
        heat to outside air at what it costs beside that network's coolers."""
        (machine,) = rejecting_on(network, (record,), costing, run.case, configuration)
        if capital_budget is None:
            return machine
        return with_exchanger_capital(network, (machine,), costing)[0]

    def ranked_cost(cost, record, network):
        """``cost`` ($/y), which holds ``record``'s annual cost, at what the
        machine costs on ``network`` (``installed``) and with what it is over
        the budget by priced out of reach: the design leaves such a machine
        out, so the loop takes any network that fits before it."""
        machine = installed(record, network)
        cost += machine.annual_cost - record.annual_cost
        if capital_budget is None:
            return cost
        over = machine.installed_capital_cost - float(capital_budget)
        return cost + _OVER_BUDGET_PRICE * max(over, 0.0)

    def is_over(record, network) -> bool:
        """Whether the machine is over the budget on ``network``."""
        return capital_budget is not None and installed(
            record, network
        ).installed_capital_cost > float(capital_budget)

    incumbent = replace(
        incumbent,
        cost=ranked_cost(incumbent.cost, run.record, check),
        over_budget=is_over(run.record, check),
    )

    def placed(point, performance):
        """``run`` with its machine at ``point``, costed as the design is."""
        return run_at_point(
            run, start, point, performance, costing=costing, options=configuration
        )

    def solve_free(point, performance, model, temperature_range, size_range):
        moved = placed(point, performance)
        on_network = solved_checks[-1] if solved_checks else check
        record = installed(moved.record, on_network)
        # A machine shared over periods moves one point per period.
        shared = isinstance(point, tuple)
        points, performances, models = (
            (point, performance, model)
            if shared
            else ((point,), (performance,), (model,))
        )
        # This machine's streams alone: the case may hold another's. A site
        # machine is placed on the utility system.
        machines = heat_pump_stream_machines(moved.case, placements)
        roles = {
            key: role
            for key, role in heat_pump_stream_roles(moved.case, placements).items()
            if machines.get(key) == record.machine
        }
        # Each side's streams hottest first, and each one's level in each
        # period (W12b): a machine shared over periods names its streams in
        # the order of the levels running in each, so a stream may carry
        # one level in one period and another in the next; its mark gives
        # the level of the first period it runs in.
        marks = heat_pump_stream_levels(moved.case, placements)
        spans = _period_spans(moved.case, tuple(roles))

        def side(of_role, levels_of):
            return _side_levels(
                tuple(key for key, role in roles.items() if role == of_role),
                spans,
                tuple(levels_of(one) for one in points),
                marks,
            )

        condensers, condenser_levels = side("condenser", lambda one: one.condensers)
        evaporators, evaporator_levels = side("evaporator", lambda one: one.evaporators)
        # A side of one is its key.
        condenser = condensers[0] if len(condensers) == 1 else condensers
        evaporator = evaporators[0] if len(evaporators) == 1 else evaporators

        def chosen(levels, n):
            return tuple(level for level, _runs in levels[n])

        # The network frees each level by its stream (user 2026-12-18), so
        # it gets in each period the model of the levels the streams carry.
        period_models = tuple(
            one.levels(chosen(condenser_levels, n), chosen(evaporator_levels, n))
            for n, one in enumerate(models)
        )
        spread = max(_spread(one, temperature_range) for one in models)
        refrigerator = points[0].duty == "refrigeration"
        upper, evaporator_upper = _largest_sizes(
            record,
            size_range,
            spread,
            capital_budget=capital_budget,
            refrigeration=refrigerator,
        )
        # The air a heat pump's evaporator draws on, or a refrigerator's
        # condenser rejects to, at ambient temperature: free to take
        # anything up to all its side's heat at the most that side may.
        airs = [key for key, role in roles.items() if role == _air_role(points[0])]
        air = airs[0] if len(airs) == 1 else None
        air_box = None
        if air is not None and any(one.air_duty > 0.0 for one in points):
            air_box = (
                air,
                (
                    _LEAST_EVAPORATOR_SCALE,
                    (upper if refrigerator else evaporator_upper)
                    * max(
                        _duty(one.condensers if refrigerator else one.evaporators)
                        / one.air_duty
                        for one in performances
                        if one.air_duty > 0.0
                    ),
                ),
            )
        meets = _meets_utility(topology)
        root = moved.case._require_prepared_root_zone()
        multiplier = run.multiplier
        if free_approach is not None and hens.min_exchanger_approach_share > 0.0:
            # The evolution task floors each pair at multiplier x share.
            multiplier = float(
                free_approach.get("dt_cont_multiplier", multiplier)
            ) / float(hens.min_exchanger_approach_share)
        # Each condenser level's subcooling and each evaporator level's
        # superheat free (R12): one machine's own point; a shared or a site
        # machine keeps them.
        tails = (
            None
            if shared or site
            else {
                **(
                    _tails(
                        points[0],
                        period_models[0],
                        condensers,
                        condenser_levels[0],
                        meets,
                    )
                    or {}
                ),
                **(
                    _superheated_tails(
                        points[0],
                        period_models[0],
                        evaporators,
                        evaporator_levels[0],
                        meets,
                        start,
                    )
                    or {}
                ),
            }
            or None
        )

        def free(tails):
            return free_heat_pump_point(
                moved.case,
                topology,
                dt_cont_multiplier=multiplier,
                condenser=(
                    condenser,
                    _held_range(condenser, meets, temperature_range),
                    (1.0 - size_range, upper),
                ),
                evaporator=(
                    evaporator,
                    _held_range(evaporator, meets, temperature_range),
                    (
                        max(
                            (1.0 - size_range) * (1.0 - spread),
                            _LEAST_EVAPORATOR_SCALE,
                        ),
                        evaporator_upper,
                    ),
                ),
                model=period_models if shared else period_models[0],
                electricity_price=record.electricity_cost / record.work,
                capital_price=record.annual_capital_cost / record.condenser_duty,
                air=air_box,
                rejection_prices=(
                    rejection_prices(
                        marginal_rates(
                            on_network,
                            (record,),
                            *ambient_year(moved.case, costing, configuration),
                        ),
                        costing,
                    )
                    if record.rejected_heat > 0.0
                    else ()
                ),
                # Each running period draws at least the turndown share
                # of the one machine (HPR_TURNDOWN_DUTY), as its target
                # was designed and operated under.
                turndown=_turndown(points[0]) if shared else 0.0,
                # No stage lifts less than HPR_MIN_STAGE_LIFT, or than
                # it does now if already less (user, 2026-12-18).
                period_stages=_period_stages(
                    points, condenser_levels, evaporator_levels
                ),
                site_processes=(
                    _site_processes(moved.case, multiplier, roles) if site else None
                ),
                tails=tails,
                # The pass's range, apart from each side's shift, which a
                # level meeting a utility holds at 0 (Codex review of #827).
                tail_reach=temperature_range,
            )

        try:
            with temporary_zone_configuration(root, configuration):
                solved = free(tails)
                if solved is None and tails is not None:
                    # The tails' variables can leave Ipopt at a locally
                    # infeasible point where the model without them solves
                    # (user 2026-12-23): solved again without them, the
                    # model before R12.
                    solved = free(None)
        except ValueError as error:
            # The model refuses to move the machine on this network (one of
            # its streams may meet a segmented stream, say): it stays put.
            _say(
                arguments,
                f"cannot move machine {record.machine} on this network: "
                f"{error} It keeps its streams fixed.",
            )
            return None
        if solved is None:
            return None

        # Each level its own move (user 2026-12-18), the move of the stream
        # running at it in that period (``_level_moves``).
        moved_points = tuple(
            _solved_point(
                one,
                performances[n],
                _level_moves(
                    condensers, condenser_levels[n], solved, n, len(one.condensers)
                ),
                _level_moves(
                    evaporators,
                    evaporator_levels[n],
                    solved,
                    n,
                    len(one.evaporators),
                ),
                solved[air][n] if air_box is not None else None,
            )
            for n, one in enumerate(points)
        )
        return moved_points if shared else moved_points[0]

    def over_budget(record, network):
        return _over_budget(
            installed(record, network), installed(run.record, check), capital_budget
        )

    def solve_fixed(point, performance):
        moved = placed(point, performance)
        if _over_budget(moved.record, run.record, capital_budget):
            # Without its exchangers already: no network is solved.
            return None
        if turndown_gap(*_by_period(point, performance)) > _TURNDOWN_TOLERANCE:
            return None
        at = moved.case.design
        if site:
            # The site network's duties re-solved at the point, each
            # process's levels re-targeted there, priced by the site balance
            # (user 2026-12-18, "Yes, evolve once"): the site is evolved
            # once, from the point kept, after the loop.
            try:
                with temporary_zone_configuration(
                    moved.case._require_prepared_root_zone(), configuration
                ):
                    network = site_duty_network(
                        moved.case,
                        check,
                        dt_cont_multiplier=run.multiplier,
                        site_processes=_site_processes(
                            moved.case,
                            run.multiplier,
                            tuple(
                                key
                                for key, machine in heat_pump_stream_machines(
                                    moved.case, placements
                                ).items()
                                if machine == moved.record.machine
                            ),
                        ),
                    )
            except (WorkflowContractError, ValueError):
                return None
            if network is None:
                return None
            # The next pass sizes the machine by what this network makes it
            # cost, whether or not it is within the budget.
            solved_checks.append(network)
            if over_budget(moved.record, network):
                return None
            return FixedSolve(
                network=(moved, network),
                cost=ranked_cost(
                    site_cost(network) + moved.record.annual_cost, moved.record, network
                ),
                over_budget=is_over(moved.record, network),
            )

        def optimised(start_network):
            return at._optimise_duties(
                start_network,
                objective="cost",
                options=configuration,
                **(approach or at._design_approach(check, hens)),
            )

        try:
            fixed = optimised(check)
        except (WorkflowContractError, ValueError):
            if not solved_checks:
                return None
            # The check starts from the incumbent's duties, which the moved
            # streams may not run at (Ipopt "Restoration Phase Failed"):
            # tried once more from the last solved check's (user
            # 2026-12-23).
            try:
                fixed = optimised(_with_duties(check, solved_checks[-1]))
            except (WorkflowContractError, ValueError):
                return None
        network = ranked_networks(fixed.result)[0].network
        solved_checks.append(network)
        if over_budget(moved.record, network):
            return None
        # Solved at the multiplier times the approach share, which it records
        # for a later rating; the ranking shows the call's (G-HENS-4).
        network.source_metadata["design_dt_cont_multiplier"] = float(run.multiplier)
        return FixedSolve(
            network=(moved, fixed),
            cost=ranked_cost(
                network.total_annual_cost + moved.record.annual_cost,
                moved.record,
                network,
            ),
            over_budget=is_over(moved.record, network),
        )

    outcome = run_outer_loop(
        start,
        incumbent,
        evaluate=evaluated,
        # A target sits on a limit as often as not: the point the loop
        # stands at, and its model's differences, are solved past them.
        model_evaluate=lambda point: evaluated(point, within_limits=False),
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=settings,
    )
    if outcome.network is None:
        return None
    if site and outcome.network is not incumbent.network:
        # The site task once, at the point kept (user 2026-12-18): evolved
        # from the network's seed, each process's levels re-targeted there.
        outcome = _evolved_once(outcome, check, arguments)
        # It starts from the network's seed, not from the duty re-solve
        # that kept the point, so it may cost more than the start: then
        # the start is kept (Codex review of #823).
        if outcome is None:
            return None
        moved, evolved = outcome.network
        network = ranked_networks(evolved.result)[0].network
        if ranked_cost(outcome.cost, moved.record, network) >= incumbent.cost:
            return None
    kept_run, kept_view = outcome.network
    if outcome.reason is not None and outcome.passes <= 1:
        warnings.warn(
            f"The heat pump {run.record.machine} was not freed: {outcome.reason} "
            "Its network keeps the target's streams.",
            UserWarning,
            stacklevel=2,
        )
    # The machine kept records where the loop moved it from and to.
    free = FreeHeatPumpRecord(
        start=_point_json(start),
        point=_point_json(outcome.point),
        passes=outcome.passes,
        converged=outcome.converged,
        dropped=outcome.dropped,
        reason=outcome.reason,
    )
    kept_run = replace(
        kept_run, record=kept_run.record.model_copy(update={"free": free})
    )
    return kept_run, kept_view, outcome


def _with_duties(network, source):
    """``network`` with each exchanger's period duties taken from the
    exchanger of ``source`` that makes the same match (kind, streams,
    stage); an exchanger ``source`` lacks keeps its own."""

    def match(exchanger):
        return (
            exchanger.kind,
            exchanger.source_stream,
            exchanger.sink_stream,
            exchanger.stage,
        )

    solved = {match(exchanger): exchanger for exchanger in source.exchangers}
    exchangers = []
    for exchanger in network.exchangers:
        other = solved.get(match(exchanger))
        if other is not None and len(other.period_states) == len(
            exchanger.period_states
        ):
            exchanger = exchanger.model_copy(
                update={
                    "period_states": tuple(
                        state.model_copy(
                            update={"duty": float(theirs.duty), "active": theirs.active}
                        )
                        for state, theirs in zip(
                            exchanger.period_states, other.period_states, strict=True
                        )
                    )
                }
            )
        exchangers.append(exchanger)
    return network.model_copy(update={"exchangers": tuple(exchangers)})


def _evolved_once(outcome: OuterLoopOutcome, check, arguments):
    """``outcome`` with the site task at its point in place of the duty
    re-solve that kept it: the site evolved from ``check``'s seed with each
    process's levels re-targeted there (``move_seed``), at the design's
    width and depth, and its site cost with the machine's; ``None`` when
    that task fails."""
    from .site_level_moves import move_seed

    moved, _network = outcome.network
    try:
        fixed = moved.case.design.network_evolution(
            [move_seed(moved.case, check)],
            options=arguments.get("options"),
            width=arguments.get("width"),
            depth=arguments.get("depth"),
        )
    except (WorkflowContractError, ValueError):
        return None
    network = ranked_networks(fixed.result)[0].network
    return replace(
        outcome,
        network=(moved, fixed),
        cost=site_cost(network) + moved.record.annual_cost,
    )


def run_at_point(
    run: HeatPumpDesignCase, start, point, performance, *, costing=None, options=None
) -> HeatPumpDesignCase:
    """``run`` with its machine moved from ``start`` to ``point``, the
    design point ``performance`` evaluates; for a machine shared over
    periods, each a tuple with one per period (plan row 6.8).

    Each condenser stream shifts by the move of the condensing level it
    carries and each evaporator stream by its evaporating level's,
    segments and all, and scales to that level's duty there, keeping its
    shape, period by period: over several periods a stream may carry a
    different level in each (W12b). The record keeps the machine's prices
    per kW: its electricity on the cycle's work (period-weighted), its
    compressor on the condenser duty (the largest over periods). The heat a
    refrigerator rejects to air costs each period's own rate at ``costing``,
    the design's costing group, and its ``options`` (the case's own when not
    given).
    The evaporators come out at exactly the cooling they serve
    (``at_exact_duties``), as in the case they are moved from. ``run.target``
    stays the target at ``start``.
    """
    shared = isinstance(point, tuple)
    starts, points, performances = (
        (start, point, performance) if shared else ((start,), (point,), (performance,))
    )
    machine = run.record.machine

    # By level, then period: in each period a stream follows the level it
    # carries there (``_record_levels``; W12 rows 12.1 and 12.4, W12b).
    def scales(side) -> list[list[float]]:
        return [
            [
                _ratio(getattr(new, side)[level].duty, getattr(old, side)[level].duty)
                for old, new in zip(starts, performances, strict=True)
            ]
            for level in range(len(getattr(starts[0], side)))
        ]

    def moves_of(side) -> list[list[float]]:
        return [
            [
                getattr(new, side)[level].temperature
                - getattr(old, side)[level].temperature
                for old, new in zip(starts, points, strict=True)
            ]
            for level in range(len(getattr(starts[0], side)))
        ]

    moves = {
        "condenser": (
            moves_of("condensers"),
            scales("condensers"),
            [_duty(one.condensers) for one in starts],
            () if shared else performance.condenser_streams,
        ),
        "evaporator": (
            moves_of("evaporators"),
            scales("evaporators"),
            [_duty(one.evaporators) for one in starts],
            () if shared else performance.evaporator_streams,
        ),
    }
    if any(one.air_duty > 0.0 for one in starts):
        # The air a heat pump's evaporator draws on, or a refrigerator's
        # condenser rejects to, stays at ambient temperature and carries
        # the cycle's air duty.
        moves[_air_role(starts[0])] = (
            [[0.0] * len(starts)],
            [
                [
                    _ratio(new.air_duty, old.air_duty)
                    for old, new in zip(starts, performances, strict=True)
                ]
            ],
            [one.air_duty for one in starts],
            (),
        )
    source = run.case.to_problem_json()
    for role, (by_level_shifts, by_level_scales, at_start, profiles) in moves.items():
        records = [
            record
            for record in source["streams"]
            if (record.get("heat_pump") or {}).get("machine") == machine
            and record["heat_pump"].get("role") == role
        ]
        heats = [_record_heats(record, len(starts)) for record in records]
        # What the streams carry in the case over the start's duty, in kW, a
        # ratio free of the units the case writes its heat flows in: a trimmed
        # run's hold less than its target, and one at exact duties a trace
        # more or less, its air a trace of its own.
        held = [
            _ratio(sum(heat[n] for heat in heats), duty)
            for n, duty in enumerate(at_start)
        ]
        side = f"{role}s"
        taken = (
            _profiles_by_record(
                records, profiles, getattr(starts[0], side), getattr(performance, side)
            )
            if profiles
            else {}
        )
        for record, heat in zip(records, heats, strict=True):
            if id(record) in taken:
                # A segmented stream's shape changes with the point (a vapour
                # compression condenser's desuperheat): the cycle's profile.
                _take_profile(record, taken[id(record)])
                continue
            # Each period, the level the stream carries there (W12b); the
            # air has one "level", its own.
            levels = (
                _record_levels(record, [getattr(one, f"{role}s") for one in starts])
                if role in ("condenser", "evaporator")
                else [0] * len(starts)
            )
            shifts = [by_level_shifts[level][n] for n, level in enumerate(levels)]
            # A period the stream is off in keeps the duty it has there.
            runs = _runs(heat)
            scale = [
                by_level_scales[level][n] / held[n] if runs[n] else 1.0
                for n, level in enumerate(levels)
            ]
            for part in (record, *(record.get("segments") or ())):
                for end in ("t_supply", "t_target"):
                    if part.get(end) is not None:
                        part[end] = _mapped(
                            part[end],
                            [lambda value, s=s: value + s for s in shifts],
                        )
                if part.get("heat_flow") is not None:
                    part["heat_flow"] = _mapped(
                        part["heat_flow"],
                        [lambda value, f=f: value * f for f in scale],
                    )
    case = type(run.case)(source, project_name=run.case.project_name)
    moved = replace(
        run,
        case=case,
        record=_record_at(
            run.record,
            performances,
            heat_pump_stream_records(case, machine),
            _period_shares(run.case, len(performances)),
            # Another evaluator may size no compressor.
            priced=_target_prices(run.target)
            and all(one.compressors for one in performances),
            refrigeration=starts[0].duty == "refrigeration",
            rejected=tuple(one.air_duty for one in points),
            air=(
                tuple(
                    rates.rate(one.air_duty)
                    for rates, one in zip(
                        ambient_year(run.case, costing, options)[1],
                        points,
                        strict=True,
                    )
                ),
                run.case._require_prepared_root_zone().config.costing
                if costing is None
                else costing,
            ),
        ),
    )
    return at_exact_duties(moved)


def _by_period(point, performance) -> tuple[tuple, tuple]:
    """A machine's points and performances as one of each a period."""
    if isinstance(point, tuple):
        return point, performance
    return (point,), (performance,)


def _over_budget(record, start, capital_budget) -> bool:
    """Whether a checked point's machine costs more than ``capital_budget``,
    the exchangers on its streams in it where ``record`` holds their cost,
    and is no cheaper than the ``start``'s, which a start already over the
    budget moves away from."""
    installed = record.installed_capital_cost
    if capital_budget is None or installed <= float(capital_budget):
        return False
    return installed >= start.installed_capital_cost


def _largest_sizes(
    record, size_range, spread, *, capital_budget, refrigeration
) -> tuple[float, float]:
    """The most a pass may grow a machine's condensers and evaporators to,
    as shares of what they are at ``record``.

    Its useful side, the condensers or a refrigerator's evaporators, grows
    by ``size_range``, never above the full load, nor over
    ``capital_budget`` with its capital, the exchangers on its streams in it,
    taken as going with its size. The
    other side follows it and the work, whose share of the heat moves with
    the temperatures by up to ``spread``."""
    useful = 1.0 + size_range
    if record.load_fraction:
        useful = min(useful, 1.0 / record.load_fraction)
    if capital_budget is not None and record.installed_capital_cost > 0.0:
        within = float(capital_budget) / record.installed_capital_cost
        # An exchanger costs less than in proportion to its size, so a machine
        # shrunk by as much as it is over would still be over.
        useful = min(useful, within if within >= 1.0 else _BUDGET_AIM * within)
        # Below its smallest size the box closes there; the design leaves
        # out a machine still over the budget.
        useful = max(useful, 1.0 - size_range)
    other = useful * (1.0 + spread)
    return (other, useful) if refrigeration else (useful, other)


def _target_prices(target) -> bool:
    """Whether ``target`` priced its machine, and so its record holds that
    price; one of a Carnot target under "auto" holds ``heat_pump_cost`` per
    kW of condenser instead."""
    details = getattr(target, "hpr_details", None)
    return bool(getattr(details, "hpr_machine_internal_capital_costs", None))


def _per_period(quantity, unit: str, periods: int) -> list[float]:
    """A stream record's ``quantity`` in ``unit``, one value per period. A
    bare number is in ``unit``, the one a case writes its heat pump streams
    in."""
    if isinstance(quantity, dict):
        values = quantity.get("values") or [quantity["value"]]
        given = quantity.get("unit")
    else:
        values, given = [quantity], None
    converted = [
        float(value) if given is None else float(Value(value, given).to(unit).value)
        for value in values
    ]
    return [converted[n % len(converted)] for n in range(periods)]


def _record_heats(record: dict, periods: int) -> list[float]:
    """A machine stream ``record``'s heat (kW) in each period, its segments'
    together."""
    parts = record.get("segments") or [record]
    heats = [
        _per_period(part["heat_flow"], "kW", periods)
        for part in parts
        if part.get("heat_flow") is not None
    ]
    return [sum(abs(heat[n]) for heat in heats) for n in range(periods)]


def _record_levels(record: dict, sides) -> list[int]:
    """A machine stream ``record``'s level in each period's ``sides`` (one
    side's levels of each period's design point): the level whose
    temperature its ends there span (``level_spanning``, over its segments'
    ends for a segmented stream), or its mark's ``level`` (0 when it names
    none) in a period it is off in (``_runs``). A machine shared over periods
    names its streams in the order of the levels running in each, so a
    stream may carry another level than its mark's (W12b). A bare number
    is in degC, the unit a case writes its heat pump streams in."""
    periods = len(sides)
    parts = record.get("segments") or [record]
    ends = [
        _per_period(part[end], "degC", periods)
        for part in parts
        for end in ("t_supply", "t_target")
        if part.get(end) is not None
    ]
    runs = _runs(_record_heats(record, periods))
    mark = (record.get("heat_pump") or {}).get("level") or 0
    levels = []
    for n, side in enumerate(sides):
        temperatures = [end[n] for end in ends]
        level = (
            level_spanning(min(temperatures), max(temperatures), side)
            if runs[n] and temperatures
            else None
        )
        levels.append(mark if level is None else level)
    return levels


def _say(arguments, message: str) -> None:
    """Warn that the machine keeps its streams fixed, and why, when the
    design asked for ``HENS_HEAT_PUMP_FREE`` in its options; on by default,
    freeing is otherwise quiet where it cannot apply (plan row 6.9)."""
    if "HENS_HEAT_PUMP_FREE" in (arguments.get("options") or {}):
        warnings.warn(
            f"The free heat pump (HENS_HEAT_PUMP_FREE) {message}",
            UserWarning,
            stacklevel=3,
        )


def _point_json(point) -> dict:
    """A design point's JSON form, or ``{"periods": [...]}`` with one per
    period for a machine shared over periods."""
    if isinstance(point, tuple):
        return {"periods": [one.model_dump(mode="json") for one in point]}
    return point.model_dump(mode="json")


def _site_processes(case, multiplier: float, machine_streams) -> dict:
    """Each process's level duties as the site task holds them
    (``site_level_moves.level_duties``), with none held for the zones of
    the machine's ``machine_streams``: its duties are free whatever the
    site holds (user 2026-12-17)."""
    from .site_level_moves import level_duties

    return {
        process: (
            {}
            if any(key.startswith(f"{process}.") for key in machine_streams)
            else levels
        )
        for process, levels in level_duties(case, multiplier).items()
    }


def _spread(model: LocalLevelsModel, temperature_range: float) -> float:
    """How far the evaporators' share of the heat may move when the
    temperatures move ``temperature_range``: the work's slopes over the
    heat the evaporators carry. With each level free (W12 row 12.8), every
    level's slope and the largest work per unit heat."""
    slopes = sum(map(abs, (*model.d_condensing, *model.d_evaporating)))
    return slopes * temperature_range / (1.0 - max(model.work_per_heat))


def _runs(heats) -> list[bool]:
    """Whether a machine's stream of ``heats`` (kW, one per period) runs in
    each period."""
    return [heat > tol for heat in heats]


def _side_levels(keys, spans, sides, marks):
    """``keys`` (one side's streams of a machine) hottest first, and in
    each period each one's ``(level, runs)`` in that period's ``sides``:
    the level whose temperature its ``spans`` there (supply and target
    degC, heat kW, one per period) reaches (``level_spanning``). One that
    carries no heat in a period takes there the hottest level no running
    stream takes, so the period's model has no level twice. Of two
    streams, the hotter is the one at the hotter level in the first period
    both run in; by their marks when none."""

    runs = {key: _runs([heat for *_ends, heat in spans[key]]) for key in keys}

    def running(key, n, side):
        supply, target, _heat = spans[key][n]
        return level_spanning(supply, target, side) if runs[key][n] else None

    found = {
        key: [running(key, n, side) for n, side in enumerate(sides)] for key in keys
    }

    def hotter(a, b):
        for at_a, at_b in zip(found[a], found[b], strict=True):
            if at_a is not None and at_b is not None and at_a != at_b:
                return at_a - at_b
        return marks.get(a, 0) - marks.get(b, 0)

    ordered = tuple(sorted(keys, key=cmp_to_key(hotter)))
    periods = []
    for n, side in enumerate(sides):
        here = [found[key][n] for key in ordered]
        free = iter(sorted(set(range(len(side))) - set(here)))
        periods.append(
            tuple(
                (level, True) if level is not None else (next(free), False)
                for level in here
            )
        )
    return ordered, tuple(periods)


def _turndown(point) -> float:
    """The turndown share of capacity (``HPR_TURNDOWN_DUTY``) the machine
    at ``point`` was targeted under: its options', else the default."""
    return float(Configuration.from_options(point.options).hpr.turndown_duty)


def _period_stages(points, condensers, evaporators):
    """Each period's stages between the machine's levels running there, as
    ``(upper, lower, slack)``: places in the chain (its condenser and then
    its evaporator streams, each hottest first; ``condensers`` and
    ``evaporators`` give each period's ``(level, runs)`` of each, as
    ``_side_levels`` does), and how far that stage may close before it
    lifts less than ``HPR_MIN_STAGE_LIFT`` (that period's options, else the
    default) in that period; a stage already below it may not close. A
    stream that does not run in a period is in none of its stages, so the
    running levels on either side hold their own minimum lift (W12b)."""
    stages = []
    for n, one in enumerate(points):
        chain = [
            (place, one.condensers[level].temperature)
            for place, (level, runs) in enumerate(condensers[n])
            if runs
        ] + [
            (len(condensers[n]) + place, one.evaporators[level].temperature)
            for place, (level, runs) in enumerate(evaporators[n])
            if runs
        ]
        floor = float(Configuration.from_options(one.options).hpr.min_stage_lift)
        stages.append(
            tuple(
                (upper, lower, max(hot - cold - floor, 0.0))
                for (upper, hot), (lower, cold) in zip(chain, chain[1:])
            )
        )
    return tuple(stages)


def _period_spans(case, keys):
    """Each of ``keys``' (process streams of ``case``'s master zone)
    supply and target temperatures (degC) and heat (kW) in each period."""
    master = case.master_zone
    streams = dict(master.hot_streams.items()) | dict(master.cold_streams.items())
    periods = range(len(getattr(case, "period_ids", None) or ()) or 1)

    def at(value, unit: str, n: int) -> float:
        converted = value.to(unit)
        if getattr(converted, "num_periods", 1) > 1:
            return float(converted[n].value)
        return float(converted.value)

    return {
        key: tuple(
            (
                at(streams[key].supply_temperature, "degC", n),
                at(streams[key].target_temperature, "degC", n),
                at(streams[key].heat_flow, "kW", n),
            )
            for n in periods
        )
        for key in keys
    }


def _level_moves(keys, levels, solved, n: int, count: int):
    """Each of a side's ``count`` levels' solved ``(shift, scale)`` in
    period ``n``: the move of the stream of ``keys`` running at it there
    (``levels``, that period's ``(level, runs)`` of each key, as
    ``_side_levels`` gives them). A level no stream runs at follows its
    nearest running level on its side, carrying no heat, with its shift
    and scale alone: it has no tail, so its subcooling or superheat stays
    (R12). With no stream running in the period, every stream's level
    counts."""
    by_level = {
        level: solved[key][n]
        for key, (level, runs) in zip(keys, levels, strict=True)
        if runs
    } or {level: solved[key][n] for key, (level, _runs) in zip(keys, levels)}
    return [
        by_level[index]
        if index in by_level
        else tuple(by_level[min(by_level, key=lambda k: (abs(k - index), k))][:2])
        for index in range(count)
    ]


def _tails(point, model, condensers, levels, meets):
    """Each running process condenser level's subcooled tail for the free
    solve, by its stream's key (R12): its heat capacity flowrate per unit
    of its level's duty (the levels ``model``'s, ``model`` the model of the
    levels ``condensers`` carry, in their order) and how far its outlet
    sits above its circuit's evaporating temperature. A level whose stream
    meets a utility keeps its target, and so its tail; a point without
    subcooling, or a refrigerator, frees none (``None``)."""
    if (
        point.duty != "heat_pump"
        or "subcooling" not in point.state
        or not model.subcooled_capacity
    ):
        return None
    circuits = circuit_evaporating_temperatures(point)
    subcooling = level_offsets(point, "subcooling")
    tails = {}
    for place, (key, (level, runs)) in enumerate(zip(condensers, levels, strict=True)):
        if not runs or key in meets:
            continue
        outlet = point.condensers[level].temperature - subcooling[level]
        tails[key] = (model.subcooled_capacity[place], outlet - circuits[level])
    return tails or None


def _superheated_tails(point, model, evaporators, levels, meets, start):
    """Each running process evaporator level's superheated tail for the
    free solve, by its stream's key (R12 step 4), the mirror of ``_tails``:
    its heat capacity flowrate per unit of its level's duty, how far its
    outlet sits below its circuit's condensing temperature, and its fluid's
    least superheat (the ``start`` point's at that level: the target's). A
    level whose stream meets a utility keeps its target; a point without
    superheat, or a refrigerator, frees none (``None``)."""
    if (
        point.duty != "heat_pump"
        or "superheat" not in point.state
        or not model.superheated_capacity
    ):
        return None
    circuits = circuit_condensing_temperatures(point)
    superheat = level_offsets(point, "superheat")
    least = level_offsets(start, "superheat")
    tails = {}
    for place, (key, (level, runs)) in enumerate(zip(evaporators, levels, strict=True)):
        if not runs or key in meets:
            continue
        outlet = point.evaporators[level].temperature + superheat[level]
        tails[key] = (
            model.superheated_capacity[place],
            circuits[level] - outlet,
            least[level],
        )
    return tails or None


def _solved_point(point, performance, condensers, evaporators, air):
    """``point`` moved by one period's solved ``(shift, scale)`` of each of
    its condensers and evaporators, and its air's (``None`` for a machine
    on no air). Tied sides give every level its side's move (W12 row 12.4);
    with each level free, each its own (row 12.8). The scales apply to the
    case at ``point``, whose streams carry ``performance``'s duties. A
    condenser whose tail was free (R12) moves ``(shift, scale,
    subcooling)``: its level is subcooled that much more; an evaporator's
    ``(shift, scale, superheat)``, superheated that much more."""
    delivered = tuple(
        level.duty * move[1]
        for level, move in zip(performance.condensers, condensers, strict=True)
    )
    offset = point
    for key, moves in (("subcooling", condensers), ("superheat", evaporators)):
        if any(len(move) > 2 for move in moves):
            offset = with_level_offsets(
                offset,
                key,
                tuple(
                    max(at_point + (move[2] if len(move) > 2 else 0.0), 0.0)
                    for at_point, move in zip(
                        level_offsets(point, key), moves, strict=True
                    )
                ),
            )
    update = {"state": offset.state} if offset.state != point.state else {}
    duty = sum(delivered)
    # The evaporators may draw up to the condensers' duty, in the split
    # the network solved them to: the cycle sets what they draw. One
    # evaporator takes the condensers' duty itself, as before.
    drew = tuple(
        level.duty * move[1]
        for level, move in zip(performance.evaporators, evaporators, strict=True)
    )
    drawn = sum(drew)
    if point.duty == "refrigeration":
        # A refrigerator's evaporators hold their duties, its condensers
        # following: each evaporator is at its solved duty.
        duty = drawn
    return point.model_copy(
        update={
            **update,
            "air_duty": point.air_duty * air[1] if air is not None else point.air_duty,
            "condensers": tuple(
                HeatPumpDesignLevel(temperature=level.temperature + move[0], duty=one)
                for level, move, one in zip(
                    point.condensers, condensers, delivered, strict=True
                )
            ),
            "evaporators": tuple(
                HeatPumpDesignLevel(
                    temperature=level.temperature + move[0],
                    duty=(
                        one * duty / drawn
                        if len(point.evaporators) > 1 and drawn > 0.0
                        else duty
                    ),
                )
                for level, move, one in zip(
                    point.evaporators, evaporators, drew, strict=True
                )
            ),
        }
    )


def _ratio(new: float, old: float) -> float:
    """``new`` over ``old``, or 1 where ``old`` is 0 (a period the machine
    is off in stays off)."""
    return new / old if old > 0.0 else 1.0


def _period_shares(case, periods: int) -> list[float]:
    """Each period's share of the year in ``case`` (one period: 1)."""
    if periods == 1:
        return [1.0]
    weights = [float(weight) for weight in case._require_prepared_root_zone().weights]
    total = sum(weights)
    return [weight / total for weight in weights]


def _profiles_by_record(records, profiles, old, new) -> dict[int, object]:
    """The cycle's profile each segmented machine stream of ``records``
    takes at the point, by ``id`` of the record: the one profile at the
    level the record sits at among ``old`` (the start's levels), where no
    other record sits there. A stream sits at the running level nearest
    its segment of most heat: a condenser condenses, an evaporator boils,
    at its level's temperature, where a lower stage's desuperheat may
    reach past the level above. Each stage of a cascade changes shape with
    its own lift (Codex review of #825)."""

    def level_of(parts, levels) -> int | None:
        supply, target, _heat = max(parts, key=lambda part: abs(part[2]))
        middle = (supply + target) / 2.0
        return min(
            (n for n, level in enumerate(levels) if level.duty > tol),
            key=lambda n: abs(middle - levels[n].temperature),
            default=None,
        )

    by_level: dict[int | None, list] = {}
    for profile in profiles:
        if profile.segments:
            parts = [
                (part.supply_temperature, part.target_temperature, part.heat_flow)
                for part in profile.segments
            ]
            by_level.setdefault(level_of(parts, new), []).append(profile)
    levels = [
        level_of(
            [
                (
                    _first(part["t_supply"], "degC"),
                    _first(part["t_target"], "degC"),
                    _first(part["heat_flow"], "kW"),
                )
                for part in record["segments"]
            ],
            old,
        )
        if record.get("segments")
        else None
        for record in records
    ]
    return {
        id(record): by_level[level][0]
        for record, level in zip(records, levels, strict=True)
        if level is not None
        and levels.count(level) == 1
        and len(by_level.get(level, ())) == 1
    }


def _first(quantity, unit: str) -> float:
    """A case record's quantity, its first period's, in ``unit``: a bare
    number is in ``unit``, the unit a case writes its heat pump streams
    in."""
    if not isinstance(quantity, dict):
        return float(quantity)
    value = (quantity.get("values") or [quantity["value"]])[0]
    return float(Value(value, quantity["unit"]).to(unit).value)


def _take_profile(record: dict, profile) -> None:
    """``record``'s segments made ``profile``'s, in order: each segment's
    temperatures and heat flow, written in the profile's degC and kW (a
    case reads bare numbers in its own input units), its other fields
    those of the record's first segment."""
    template = record["segments"][0]
    record["segments"] = [
        {
            **template,
            "t_supply": {"value": segment.supply_temperature, "unit": "degC"},
            "t_target": {"value": segment.target_temperature, "unit": "degC"},
            "heat_flow": {"value": segment.heat_flow, "unit": "kW"},
        }
        for segment in profile.segments
    ]


def _record_at(
    record,
    performances,
    streams,
    shares,
    *,
    priced=False,
    refrigeration=False,
    rejected=(),
    air=((), None),
):
    """``record``'s machine at ``performances`` (one per period, with
    their ``shares`` of the year): its work the period-weighted mean, its
    duties the largest of any period, as a shared design's record holds them
    (``heat_pump_cost.heat_pump_record``). Its COP and load share are those
    of its useful side, the condensers or a refrigerator's evaporators
    (``refrigeration``). A machine its target ``priced`` costs what the
    target's cost law gives it here (``machine_capital``); another keeps its
    price per kW of condenser. The heat it ``rejected`` to air, one duty (kW)
    per period, costs each period's own rate, ``air``: the case's ambient
    rates and costing group (``rejected_heat_terms``)."""
    work = sum(share * float(one.work) for share, one in zip(shares, performances))
    condenser = max(_duty(one.condensers) for one in performances)
    evaporator = max(_duty(one.evaporators) for one in performances)
    useful = tuple(
        _duty(one.evaporators if refrigeration else one.condensers)
        for one in performances
    )
    delivered = sum(share * duty for share, duty in zip(shares, useful))
    size = (
        evaporator / record.evaporator_duty
        if refrigeration
        else condenser / record.condenser_duty
    )
    capital = (
        machine_capital(performances) / record.capital_cost
        if priced
        else condenser / record.condenser_duty
    )
    return record.model_copy(
        update={
            "condenser_duty": condenser,
            "evaporator_duty": evaporator,
            "work": work,
            "cop": delivered / work,
            "electricity_cost": record.electricity_cost * work / record.work,
            "capital_cost": record.capital_cost * capital,
            "annual_capital_cost": record.annual_capital_cost * capital,
            "load_fraction": (
                None if record.load_fraction is None else record.load_fraction * size
            ),
            "streams": streams,
        }
        | (
            {
                "rejected_heat": 0.0,
                "rejected_by_period": tuple(rejected),
                "rejected_heat_cost": 0.0,
            }
            | rejected_heat_terms(rejected, shares, *air)
            if any(record.rejected_by_period)
            else {}
        )
        | (
            {
                "work_by_period": tuple(float(one.work) for one in performances),
                "duty_by_period": useful,
            }
            if record.period_ids
            else {}
        )
    )


def _duty(levels) -> float:
    """A side's duty (kW): its levels' duties."""
    return sum(level.duty for level in levels)


def _mapped(quantity, functions):
    """``quantity`` (a bare number, or ``value`` or per-period ``values``)
    mapped by ``functions``, one per period, in its own unit: a shift of
    temperature is the same in K and degC, and a scale of heat flow in any
    unit. A single value moved differently by period becomes per-period
    values."""
    if not isinstance(quantity, dict):
        if len(functions) == 1:
            return functions[0](float(quantity))
        return [function(float(quantity)) for function in functions]
    if "values" in quantity:
        values = quantity["values"]
        return {
            **quantity,
            "values": [
                functions[n % len(functions)](value) for n, value in enumerate(values)
            ],
        }
    if len(functions) == 1:
        return {**quantity, "value": functions[0](quantity["value"])}
    values = [function(quantity["value"]) for function in functions]
    return {key: item for key, item in quantity.items() if key != "value"} | {
        "values": values
    }
