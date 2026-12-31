"""A retrofit search that also tries a heat pump added as streams."""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

from ...analysis.economics import effective_electricity_price
from ...analysis.heat_exchanger_networks.retrofit.frontier import mark_dominated
from ...analysis.heat_exchanger_networks.retrofit.heat_pump_streams import HeatPumpStep
from ...analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    as_piped_heat_pump,
    as_piped_heater_load,
)
from ...analysis.heat_exchanger_networks.retrofit.search import (
    HeatPumpOverBudgetError,
    run_retrofit_search,
)
from ...analysis.heat_exchanger_networks.solver.arrays import annual_cost_scales
from ...analysis.heat_pumps.common.no_machine import nothing_to_serve
from ...contracts.synthesis.retrofit import HeatExchangerNetworkRetrofitResult
from ...domain.enums import StreamType
from ...domain.heat_exchanger_network import NetworkHeatPump
from .._problem.arguments import temporary_zone_configuration
from .._problem.targeting.state import snapshot_problem
from .case_derivation import (
    _case_with_heat_pump_streams,
    _period_heat_pump_streams,
    heat_pump_stream_records,
)


def heat_pump_machine(
    solved,
    *,
    name: str,
    cycle: str,
    cost_per_kw: float,
    costing,
    period_weights=None,
) -> NetworkHeatPump:
    """The as-piped heat pump target ``solved`` as the machine a retrofit
    search starts from.

    Its duties are those of its condenser and evaporator streams (kW).
    The electricity is its work at ``COSTING_HPR_ELE_PRICE`` over the
    year's operating hours; the compressor costs ``cost_per_kw`` ($) per
    kW of condenser capacity, annualised as exchanger capital is. A
    "vapour_compression" machine costs what the HPR service installs it
    at without its process and air exchangers instead
    (``hpr_machine_internal_capital_costs``: compressors, motors, cascade
    exchangers and IHXs): its condensers and evaporators are the
    network's exchangers, priced there. So does a Carnot machine whose
    target priced it (its motor).

    With ``period_weights`` (by period id) and a shared design's
    ``period_outputs``, the duties are the largest of any period, the work
    each period's at its share of the weights (none where the machine is
    off) and the COP the heat so delivered over that work; a
    "vapour_compression" machine costs the internal capital of the machine
    installed for every period, which each period output carries.
    """

    def duty(streams) -> float:
        return sum(float(stream.heat_flow.value) for _key, stream in streams.items())

    _, capital_scale = annual_cost_scales(costing)
    capacity = duty(solved.hpr_hot_streams)
    evaporator = duty(solved.hpr_cold_streams)
    work = float(solved.w_net)
    cop = float(solved.cop_h)
    internal = tuple(getattr(solved, "hpr_machine_internal_capital_costs", None) or ())
    outputs = getattr(solved, "period_outputs", None)
    periods: dict[str, tuple] = {}
    if period_weights and outputs:
        # A shared design: sized for the period it delivers most in, each
        # period's work drawn for its share of the year. A period the
        # machine is off in has no output and draws nothing.
        total = float(sum(period_weights.values()))
        running = {p: outputs[p] for p in period_weights if p in outputs}
        delivered = {p: duty(o["hpr_hot_streams"]) for p, o in running.items()}
        work = sum(
            float(period_weights[p]) / total * float(o["w_net"])
            for p, o in running.items()
        )
        periods = {
            "period_ids": tuple(period_weights),
            "work_by_period": tuple(
                float(running[p]["w_net"]) if p in running else 0.0
                for p in period_weights
            ),
            "duty_by_period": tuple(delivered.get(p, 0.0) for p in period_weights),
        }
        heat = sum(float(period_weights[p]) / total * q for p, q in delivered.items())
        cop = heat / work if work else cop
        capacity = max(delivered.values(), default=0.0)
        evaporator = max(
            (duty(o["hpr_cold_streams"]) for o in running.values()), default=0.0
        )
        # A shared design's period outputs carry the installed machine's
        # internal capital, each component at its peak (Codex review of
        # #804); the largest guards an output that does not.
        each = [internal] + [
            tuple(o.get("hpr_machine_internal_capital_costs") or ())
            for o in running.values()
        ]
        internal = tuple(
            max(float(costs[n]) for costs in each if n < len(costs))
            for n in range(max(map(len, each)))
        )
    # A priced Carnot machine (under "total_annualised_cost", "payback" or a
    # budget) costs its motor too; one unpriced, its capacity at $/kW.
    capital = (
        sum(float(c) for c in internal)
        if cycle == "vapour_compression" or internal
        else float(cost_per_kw) * capacity
    )
    return NetworkHeatPump(
        machine=name,
        cycle=cycle,
        condenser_duty=capacity,
        evaporator_duty=evaporator,
        work=work,
        cop=cop,
        # Multiplied in the order ``priced_heat_pumps`` multiplies: a machine
        # read again at these settings keeps its cost to the last digit.
        electricity_cost=(
            work
            * effective_electricity_price(costing)
            * float(costing.annual_op_time)
            / 1e3
        ),
        capital_cost=capital,
        annual_capital_cost=capital * capital_scale,
        asked_load=max(getattr(solved, "asked_loads", None) or (), default=None),
        **periods,
    )


def heat_pump_case(problem, solved, *, machine: str):
    """A copy of ``problem`` holding the streams of the as-piped heat pump
    target ``solved``.

    Each condenser is a hot stream and each evaporator a cold stream of
    the problem's process zone, marked with ``machine`` and its role, at
    ``HPR_DT_CONT``, and the air at ``HPR_DT_ENV_CONT``: the zone they
    join and the retrofit's model scale them as they scale every stream's
    contribution, and the as-piped target stood the machine off alike. A
    shared design over several periods (``period_outputs``) writes each
    stream in every period, with no duty where it is off; a level without
    duty in any period is no stream.
    """

    root = problem._require_prepared_root_zone()
    outputs = getattr(solved, "period_outputs", None)
    target = SimpleNamespace(
        provenance=SimpleNamespace(zone_address=root.address),
        # The air a period draws on is built from it when the solve's own
        # period draws none.
        config=root.config,
        # A shared design over several periods: the case writes each
        # stream in every period from its period outputs, a level without
        # duty in a period off there.
        hpr_shared_design=bool(outputs),
        hpr_details=SimpleNamespace(
            amb_streams=solved.amb_streams,
            period_outputs={
                period: output
                | {
                    group: {s.name: s for s in _carrying(output.get(group) or {})}
                    for group in ("hpr_hot_streams", "hpr_cold_streams")
                }
                for period, output in (outputs or {}).items()
            },
        ),
        # Only the levels that carry duty, as in the step.
        hpr_hot_streams={s.name: s for s in _carrying(solved.hpr_hot_streams)},
        hpr_cold_streams={s.name: s for s in _carrying(solved.hpr_cold_streams)},
    )
    return _case_with_heat_pump_streams(
        problem,
        target,
        dt_cont=float(root.config.hpr.dt_cont),
        dt_env_cont=float(root.config.hpr.dt_env_cont),
        machine=machine,
    )


LEVEL_DUTY_FLOOR = 1e-5
"""The share of its side's duty under which a level's duty is round-off."""


def _carrying(streams) -> tuple:
    """The streams of ``streams`` that carry duty.

    A search leaves a level it does not use at round-off, not at 0 (0.0003
    of 1,500 kW, 0.0011 of 675 kW): one that carries under ``LEVEL_DUTY_FLOOR`` of the
    streams' duty together is no stream, as one at 0 is not.
    """

    duties = [
        (stream, float(stream.heat_flow.value)) for _key, stream in streams.items()
    ]
    floor = LEVEL_DUTY_FLOOR * sum(max(duty, 0.0) for _stream, duty in duties)
    return tuple(stream for stream, duty in duties if duty > floor)


def _name_streams_for(solved, machine: str, taken) -> None:
    """Rename the streams of the target ``solved`` after ``machine`` where
    one of their names is among ``taken``, the stream names the problem
    already holds.

    Every heat pump target names its streams alike (``HP_H1``, ``HP_C1``,
    ``AIR_H1``), so the step of a network that already holds a machine
    would write streams the existing machine's already name. They become
    ``<machine>_H1``, ``<machine>_C1`` and ``<machine>_AIR_H1``, in every
    period's outputs too; with no clash the names stay.
    """
    streams = [
        stream
        for group in (solved.hpr_hot_streams, solved.hpr_cold_streams)
        for _key, stream in group.items()
    ]
    streams += [stream for _key, stream in solved.amb_streams.items()]
    for output in (getattr(solved, "period_outputs", None) or {}).values():
        for group in ("hpr_hot_streams", "hpr_cold_streams"):
            streams += [s for _key, s in ((output or {}).get(group) or {}).items()]
    if not any(stream.name in taken for stream in streams):
        return
    for stream in streams:
        if not stream.name.startswith(f"{machine}_"):
            stream.name = f"{machine}_{stream.name.removeprefix('HP_')}"


def heat_pump_step(
    problem,
    base,
    settings,
    *,
    limits=None,
    machine: str = "HP",
    load_fraction=None,
    taken=frozenset(),
):
    """The heat pump step a second retrofit search starts from, and the
    as-piped heat pump target it was built from.

    ``base`` is the existing network's design from the search without the
    heat pump; the target is solved on its coolers and heaters (``limits``
    bounds that search) and the machine priced at
    ``settings.heat_pump_cost`` per kW of condenser capacity.
    """

    solved = as_piped_heat_pump(
        problem,
        base.network,
        args=dict(limits) if limits else None,
        load_fraction=load_fraction,
        cycle=settings.heat_pump_cycle,
        # The coolers and heaters shifted as the retrofit's model holds them.
        dt_cont_multiplier=settings.dt_cont_multiplier,
        # A given (or recorded) approach replaces the contributions for
        # every match, the heat pump's among them; a hand-written network's
        # guard holds only its installed units.
        approach=(
            None
            if getattr(settings, "approach_is_guard", False)
            else getattr(settings, "approach", None)
        ),
    )
    if solved is None:
        # The heaters carry no load: no heat pump to add.
        return None, None
    _name_streams_for(solved, machine, taken)
    # A level the target left without duty is not a stream: it would need
    # a match it may not be able to have.
    condensers = _carrying(solved.hpr_hot_streams)
    evaporators = _carrying(solved.hpr_cold_streams)
    # The air the evaporators draw on; air that takes heat the heat pump
    # leaves is not a stream of the case.
    ambient_sources = tuple(
        stream
        for _key, stream in solved.amb_streams.items()
        if stream.stream_type == StreamType.Hot.value
    )
    in_periods = weights = None
    if getattr(solved, "period_outputs", None):
        # A shared design: a level is a stream if it carries duty in any
        # period, taken from the first it runs in.
        periods = sorted(problem.period_ids, key=problem.period_ids.get)
        weights = {
            period: float(problem.master_zone.weights[problem.period_ids[period]])
            for period in periods
        }
        in_periods, levels = {}, []
        for group in ("hpr_hot_streams", "hpr_cold_streams"):
            each = [
                {
                    stream.name: stream
                    for stream in _carrying(
                        (solved.period_outputs.get(period) or {}).get(group) or {}
                    )
                }
                for period in periods
            ]
            names = list(dict.fromkeys(name for streams in each for name in streams))
            for name in names:
                in_periods[name] = tuple(streams.get(name) for streams in each)
            levels.append(
                tuple(
                    next(s for s in in_periods[name] if s is not None) for name in names
                )
            )
        condensers, evaporators = levels
        # The air of any period, each period's at that period's duty: the
        # solve's own air is the selected period's, which may draw none.
        air = _period_heat_pump_streams(
            SimpleNamespace(
                config=problem.master_zone.config,
                hpr_details=SimpleNamespace(
                    amb_streams=solved.amb_streams,
                    period_outputs=solved.period_outputs,
                ),
            ),
            periods,
        ).get("ambient_source", {})
        in_periods |= air
        ambient_sources = tuple(
            next(s for s in each if s is not None) for each in air.values()
        )
    record = heat_pump_machine(
        solved,
        name=machine,
        cycle=str(settings.heat_pump_cycle),
        cost_per_kw=settings.heat_pump_cost,
        costing=problem.master_zone.config.costing,
        period_weights=weights,
    )
    # The share achieved, which a search can fall short of, beside the one
    # asked. A shared design's load is each period's own heaters', weighted:
    # it records the share asked.
    heaters = None if weights else as_piped_heater_load(base.network)
    achieved = record.condenser_duty / heaters if heaters else load_fraction
    step = HeatPumpStep(
        record=record.model_copy(
            update={"load_fraction": achieved, "asked_load_fraction": load_fraction}
        ),
        condensers=condensers,
        evaporators=evaporators,
        in_periods=in_periods,
        base=base,
        ambient_sources=ambient_sources,
    )
    return step, solved


def retrofit_objective(objective: str, design) -> float:
    """A retrofit design's value on ``objective`` (adoption row 5): under
    "payback" its own payback, its capital over its savings against the
    existing network (infinite where it saves nothing); under
    "operating_cost" its utility cost a year (a heat pump's electricity
    included; user 2026-12-27); under "least_work" its heat pumps' work over
    their condenser duty."""
    if objective == "payback":
        years = design.payback_years
        return float("inf") if years is None else float(years)
    if objective == "operating_cost":
        return float(design.utility_cost)
    machines = design.network.heat_pumps
    duty = sum(float(machine.condenser_duty) for machine in machines)
    return sum(float(machine.work) for machine in machines) / duty


# HPR_OBJECTIVE values that keep another design at a step than the best net
# annual benefit.
_HEAT_PUMP_OBJECTIVES = frozenset({"payback", "operating_cost", "least_work"})


def _best(designs, objective: str):
    """The design one number of steps keeps: under "payback" the one that
    pays back soonest (a design that saves nothing never does); under
    "operating_cost" the one that costs least to run; under "least_work",
    which a design without a heat pump has no value on, the heat pump design
    best on it among those that cost less to run than every design without
    one (row 3's rule, asked 2026-12-15); otherwise, or with none, the best
    net annual benefit.
    Scores alike to nine significant digits tie, as in the ranking of
    designs (``outcome_ranking_key``): the better net annual benefit wins."""

    def score(design):
        value = retrofit_objective(objective, design)
        return float(f"{value:.9g}"), -design.net_annual_benefit

    if objective in ("payback", "operating_cost"):
        return min(designs, key=score)
    if objective == "least_work":
        plain = [d for d in designs if not d.network.heat_pumps]
        cheapest = min((float(d.utility_cost) for d in plain), default=float("inf"))
        saving = [
            d
            for d in designs
            if d.network.heat_pumps and float(d.utility_cost) < cheapest
        ]
        if saving:
            return min(saving, key=score)
    return max(designs, key=lambda design: design.net_annual_benefit)


def joined(base, *sized, objective: str = "auto") -> HeatExchangerNetworkRetrofitResult:
    """One result from the search without the heat pump (``base``) and the
    searches started from a heat pump step (``sized``, one per size).

    A heat pump step is its search's first step, so that search's design
    after ``n`` further steps stands at step ``n + 1``. Each number of
    steps keeps the design best on ``objective`` (``_best``) and, under an
    objective other than cost, the base search's own design after it where
    that is another; the candidates of all are counted and their failed
    solves added step by step.
    """

    results = ((base, 0), *((result, 1) for result in sized))
    steps = max(len(result.frontier) + offset for result, offset in results)
    frontier = [base.frontier[0]]
    for step in range(1, steps):
        designs = [
            result.frontier[step - offset]
            for result, offset in results
            if step - offset < len(result.frontier)
        ]
        kept = _best(designs, objective)
        frontier.append(kept.model_copy(update={"steps": step}))
        if objective in _HEAT_PUMP_OBJECTIVES and step < len(base.frontier):
            # The objective may keep a design that loses money where the
            # search without the heat pump found one that does not.
            plain = base.frontier[step]
            if plain is not kept:
                frontier.append(plain.model_copy(update={"steps": step}))
    # A search that ran out of candidates also counts the failures of the
    # last depth it tried, which gave no design: its failed solves can run
    # one step past its frontier.
    failed = [0] * max(
        [steps - 1, *(len(r.failed_solves) + offset for r, offset in results)]
    )
    for result, offset in results:
        for index, count in enumerate(result.failed_solves):
            failed[index + offset] += int(count)
    return HeatExchangerNetworkRetrofitResult(
        objective=objective,
        frontier=mark_dominated(frontier),
        evaluated_designs=sum(result.evaluated_designs for result, _ in results),
        failed_solves=tuple(failed),
    )


# The share of its budget a heat pump over it is targeted within again, as a
# free heat pump over its budget is shrunk towards.
_BUDGET_AIM = 0.98


def _target_within(problem, budget: float | None):
    """``problem``'s heat pump targets held to a capital ``budget`` of their
    own, or to the problem's with ``None``."""
    if budget is None:
        return nullcontext()
    return temporary_zone_configuration(
        problem._require_prepared_root_zone(), {"HPR_CAPITAL_BUDGET": budget}
    )


def _lower_budget(
    solved, capital_budget: float, over: HeatPumpOverBudgetError
) -> float:
    """What the target ``solved`` is held to so that its machine, ``over`` the
    ``capital_budget`` with the exchangers the retrofit gives it, comes within
    it. A target spends up to the budget by its own estimate of them, whatever
    its load, so a smaller load alone would cost about as much."""
    budget = float(capital_budget)
    estimated = getattr(solved, "hpr_capital_cost", None)
    spent = budget if estimated is None else float(estimated.to("$").value)
    return _BUDGET_AIM * min(spent, budget) * budget / over.installed_capital_cost


def retrofit_with_heat_pump(
    problem,
    existing,
    settings,
    *,
    configuration=None,
    limits=None,
    machine: str = "HP",
    sizes=(None,),
    capital_budget: float | None = None,
    objective: str = "auto",
) -> HeatExchangerNetworkRetrofitResult:
    """The retrofit search of ``existing``, and a second search started
    from its as-piped heat pump added as streams, as one result.

    The second search runs on ``heat_pump_case`` under ``configuration``,
    as the first runs on ``problem``, from ``heat_pump_step``.
    """

    if settings.heat_pump_cycle not in ("carnot", "vapour_compression"):
        # Checked here: the plain search below runs with no cycle, so its
        # own check of the cycle would not see this one.
        raise ValueError(
            "the heat pump stream step takes heat_pump_cycle='carnot' or "
            f"'vapour_compression' only; got {settings.heat_pump_cycle!r}."
        )
    # The stream step replaces the linked heat pump move: the plain search
    # offers none of its own.
    base = run_retrofit_search(
        problem, existing, replace(settings, heat_pump_cycle=None)
    )
    if int(settings.max_modifications) < 1:
        # The heat pump step is a modification.
        return base
    sized = []
    # The names the existing network's machines hold for their streams:
    # the step's streams take others.
    taken = frozenset(
        record["name"]
        for held in getattr(existing, "heat_pumps", ())
        for record in held.streams
    )
    # A size over the budget is followed by the same one targeted within a lower
    # budget, once; where that is searched, the size is not left out.
    tried = [(size, None) for size in sizes]
    left_out = {}
    for size, target_budget in tried:
        # A target with no machine (none the cycle can model pays), a case
        # that refuses the streams (process components, several process
        # zones) or a network that cannot serve them is a heat pump this
        # retrofit cannot use, not a failed retrofit.
        try:
            with _target_within(problem, target_budget):
                step, solved = heat_pump_step(
                    problem,
                    base.frontier[0],
                    settings,
                    limits=limits,
                    machine=machine,
                    load_fraction=size,
                    taken=taken,
                )
            if step is None:
                raise ValueError(
                    nothing_to_serve("the existing network", is_heat_pumping=True)
                )
            if capital_budget is not None and float(step.record.capital_cost) > float(
                capital_budget
            ):
                # Over HPR_CAPITAL_BUDGET (adoption row 5): not searched.
                raise HeatPumpOverBudgetError(
                    f"it costs {float(step.record.capital_cost):,.0f} $, over the "
                    f"capital budget of {float(capital_budget):,.0f} $ "
                    "(HPR_CAPITAL_BUDGET).",
                    float(step.record.capital_cost),
                )
            derived = heat_pump_case(
                problem,
                solved,
                machine=machine,
            )
            # The streams the case added go with the machine, as a designed
            # heat pump network's do: its networks can then be read again
            # from the problem and themselves alone. The step's own only:
            # the problem may hold a machine of the same name already,
            # whose streams its own record carries.
            own = {
                stream.name
                for stream in (
                    *step.condensers,
                    *step.evaporators,
                    *step.ambient_sources,
                )
            }
            step = replace(
                step,
                capital_budget=(
                    None if capital_budget is None else float(capital_budget)
                ),
                record=step.record.model_copy(
                    update={
                        "streams": tuple(
                            record
                            for record in heat_pump_stream_records(derived, machine)
                            if record["name"] in own
                        )
                    }
                ),
            )
            case = snapshot_problem(derived)
            with temporary_zone_configuration(
                case._build_execution_master_zone(), configuration
            ):
                sized.append(
                    run_retrofit_search(
                        case,
                        existing,
                        replace(settings, heat_pump_cycle=None),
                        heat_pump=step,
                    )
                )
            left_out.pop(size, None)
        except ValueError as error:
            label = "" if size is None else f" at size {size:g}"
            hint = ""
            if isinstance(error, HeatPumpOverBudgetError):
                hint = " A smaller size in heat_pump_sizes may fit."
                if target_budget is None:
                    tried.append((size, _lower_budget(solved, capital_budget, error)))
            left_out.setdefault(size, []).append(
                f"the heat pump step{label} was left out of the retrofit: {error}{hint}"
            )
    for reason in (text for texts in left_out.values() for text in texts):
        warnings.warn(reason, UserWarning, stacklevel=2)
    if not sized and objective not in _HEAT_PUMP_OBJECTIVES:
        return base
    return joined(base, *sized, objective=objective)
