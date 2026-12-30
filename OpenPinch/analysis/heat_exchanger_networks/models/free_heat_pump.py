"""A network's topology solved with a heat pump's streams free.

Review row 10.10, the 2026-11-25 plan's row 6.6. The free heat pump's outer
loop moves a machine on the topology network evolution adopted: that
topology is solved as an evolution task would solve it, with the machine's
condenser and evaporator free inside their boxes and its heat pump block
in the cost, and the point the network moves them to is read back.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

from ....contracts.synthesis.task import HeatExchangerNetworkSynthesisTask
from ....domain.enums import HeatExchangerKind, HeatExchangerNetworkDesignMethod
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ...heat_pumps.local_model import LocalLevelsModel
from ..execution.executor import LocalSynthesisExecutor
from ..execution.task_builders import (
    stage_count_from_network,
    topology_restrictions_from_network,
)
from ..targeting.topology import site_stages
from ._stagewise.free_streams import FreeStream, solved_point
from ._stagewise.heat_pump_block import HeatPumpBlock
from .problem import _cleanup_model
from .stagewise import StageWiseModel

__all__ = ["free_heat_pump_point", "free_stream_point", "site_duty_network"]

_EVOLUTION = HeatExchangerNetworkDesignMethod.NetworkEvolution


def free_heat_pump_point(
    problem,
    network: HeatExchangerNetwork,
    *,
    dt_cont_multiplier: float,
    condenser: tuple[str | tuple[str, ...], float, tuple[float, float]],
    evaporator: tuple[str | tuple[str, ...], float, tuple[float, float]],
    model: LocalLevelsModel | tuple[LocalLevelsModel, ...],
    electricity_price: float,
    capital_price: float,
    air: tuple[str, tuple[float, float]] | None = None,
    rejection_prices: tuple[float, ...] = (),
    turndown: float = 0.0,
    site_processes=None,
    stage_slack: tuple[float, ...] = (),
    period_stages: tuple[tuple[tuple[int, int, float], ...], ...] = (),
    tails: Mapping[str, tuple[float, ...]] | None = None,
    tail_reach: float | None = None,
) -> dict[str, tuple[tuple[float, ...], ...]] | None:
    """One machine freed on ``network``'s topology: its condenser and
    evaporator, each ``(stream key, shift K, (least scale, most scale))``
    (a tuple of each level's key for a side of several levels, each level
    in that box of its own), in a heat pump block with the levels
    ``model`` (one per period for a machine shared over periods), the
    prices of its electricity ($/y per kW of
    work) and annualised compressor ($/y per kW of condenser capacity) and
    its ``turndown``; and the air its evaporator draws on, ``(stream key,
    (least scale, most scale))``, which stays at ambient temperature (plan
    row 6.8); a refrigerator's condensers reject to it, at each period's of
    ``rejection_prices`` ($/y per kW; none for a heat pump's air).
    Each stream's solved ``(shift, scale)`` in each period by key
    (``(0.0, 1.0)`` for one whose box has zero width), or ``None`` when the
    model did not solve. With ``site_processes`` the machine is freed on
    its site's task (``free_stream_point``). ``stage_slack`` holds each
    neighbouring pair of the chain (the condensers, then the evaporators)
    in every period; ``period_stages``, when given, holds instead each
    period's own ``(upper, lower, slack)`` stages by place in the chain
    (``HeatPumpBlock``). ``tails`` frees a condenser level's subcooled
    tail or an evaporator level's superheated one, ``(capacity share,
    gap)`` by its stream's key (``FreeStream.tail``, R12), an evaporator's
    with its fluid's least superheat a third entry (``FreeStream.least``);
    such a stream's solved move is ``(shift, scale, subcooling or
    superheat more)``. A tail's outlet moves no further than ``tail_reach``
    K, the outer loop's pass range (its side's shift when not given): a
    side held for a level that meets a utility shifts 0 while its other
    levels' tails still move."""
    # A side of several levels names each level's stream, and each level
    # moves on its own over the whole range (user 2026-12-18), the minimum
    # lift (the block's stage slack) keeping neighbouring levels apart.
    boxes = {}
    for keys, shift, scale in (condenser, evaporator):
        for key in (keys,) if isinstance(keys, str) else keys:
            tail = (tails or {}).get(key)
            boxes[key] = FreeStream(
                shift=shift,
                scale=scale,
                tail=None if tail is None else tuple(tail[:2]),
                least=0.0 if tail is None or len(tail) < 3 else float(tail[2]),
                # The outer loop's step, as the level's temperatures'.
                reach=(
                    float("inf")
                    if tail is None
                    else float(shift if tail_reach is None else tail_reach)
                ),
            )
    if air is not None:
        boxes[air[0]] = FreeStream(shift=0.0, scale=air[1])
    solved = free_stream_point(
        problem,
        network,
        dt_cont_multiplier=dt_cont_multiplier,
        free_streams=boxes,
        heat_pumps=(
            HeatPumpBlock(
                condenser=condenser[0],
                evaporator=evaporator[0],
                model=model,
                electricity_price=electricity_price,
                capital_price=capital_price,
                turndown=turndown,
                stage_slack=tuple(stage_slack),
                period_stages=tuple(tuple(period) for period in period_stages),
                rejected=air[0] if air is not None and any(rejection_prices) else None,
                rejection_prices=tuple(rejection_prices),
            ),
        ),
        site_processes=site_processes,
    )
    if solved is None:
        return None
    # A box of zero width is left out of the model: that stream stands
    # where it is, unshifted at its own scale, in every period.
    periods = len(getattr(problem, "period_ids", None) or ()) or 1
    return {
        key: tuple(solved[key]) if key in solved else ((0.0, 1.0),) * periods
        for key in boxes
    }


def free_stream_point(
    problem,
    network: HeatExchangerNetwork,
    *,
    dt_cont_multiplier: float,
    free_streams: Mapping[str, FreeStream],
    heat_pumps: Sequence[HeatPumpBlock],
    site_processes: Mapping | None = None,
) -> dict[str, list[tuple[float, float]]] | None:
    """Each free stream's solved shift and scale per period, by key, on
    ``network``'s recovery topology over ``problem`` at
    ``dt_cont_multiplier``; ``None`` when the model did not solve.

    The model is the one an evolution task builds for that topology
    (its approach, objective and solver), cold started. With
    ``site_processes`` (each process's level duties, W12 row 12.11) it is a
    site seed's task: each process's levels and the site utility system,
    utilities between stages and an empty stage at each end, as
    ``targeting._stage.build_seeded_quality_tasks`` builds one.
    """
    return _solved_task(
        problem,
        network,
        dt_cont_multiplier=dt_cont_multiplier,
        model_factory=partial(
            StageWiseModel, free_streams=free_streams, heat_pumps=heat_pumps
        ),
        site_processes=site_processes,
        read=lambda internal, model: solved_point(model),
    )


def site_duty_network(
    problem,
    network: HeatExchangerNetwork,
    *,
    dt_cont_multiplier: float,
    site_processes: Mapping,
) -> HeatExchangerNetwork | None:
    """``network``'s topology with its duties re-solved on ``problem``, a
    site, at ``dt_cont_multiplier``: the site seed's task
    ``free_stream_point`` builds with ``site_processes``, every stream
    fixed, and the network it solves to, priced by the site balance
    (``site_total_annual_cost``); ``None`` when the model did not solve.
    The free heat pump checks a site machine's pass by it (review row
    R10, user 2026-12-18)."""
    return _solved_task(
        problem,
        network,
        dt_cont_multiplier=dt_cont_multiplier,
        model_factory=StageWiseModel,
        site_processes=site_processes,
        read=lambda internal, model: internal.extract_candidate_network(
            model, run_id="free-heat-pump-check"
        ),
    )


def _solved_task(
    problem, network, *, dt_cont_multiplier, model_factory, site_processes, read
):
    """``read(internal problem, solved model)`` of the evolution task on
    ``network``'s topology (a site seed's with ``site_processes``), built
    with ``model_factory``, or ``None`` when the model did not solve."""
    restrictions = topology_restrictions_from_network(
        network, downstream_method=_EVOLUTION
    )
    stage_count = stage_count_from_network(network, downstream_method=_EVOLUTION)
    settings = {}
    if site_processes is not None:
        restrictions, stage_count = site_stages(network, restrictions)
        restrictions = tuple(
            restriction.model_copy(update={"stage": restriction.stage + 1})
            for restriction in restrictions
        )
        stage_count += 2
        settings = {"site_processes": dict(site_processes)}
    task = HeatExchangerNetworkSynthesisTask(
        run_id="free-heat-pump",
        method=_EVOLUTION,
        dt_cont_multiplier=dt_cont_multiplier,
        stage_count=stage_count,
        topology_restrictions=restrictions,
        settings=settings,
    )
    internal = LocalSynthesisExecutor()._build_problem(
        task, problem=problem, parent_outcomes={}
    )
    if site_processes is None:
        # The topology's heaters and coolers too, as an evolution child
        # keeps its parent's: a unit the network does not have is not
        # offered. A site task places its utilities itself.
        internal.z_restriction = [
            internal.z_restriction[0],
            *_utility_restriction(network, internal.solver_arrays.axis_maps),
        ]
    internal.load_model(model_factories={"stagewise": model_factory})
    model = internal.case
    try:
        model.optimise(False)
        if getattr(model, "mSuccess", 0) != 1:
            return None
        return read(internal, model)
    finally:
        _cleanup_model(model)


def _utility_restriction(network: HeatExchangerNetwork, axes) -> list[list]:
    """``network``'s stream-end heaters (``[cold stream][hot utility]``)
    and coolers (``[hot stream][cold utility]``) as 0/1 flags. One on a
    utility that the moved case has no use for, as a default utility that gave
    ``network`` a trace of heat, is left out."""
    hot, cold = axes["hot_utilities"], axes["cold_utilities"]
    heaters = [[0.0] * len(hot) for _ in axes["cold_process_streams"]]
    coolers = [[0.0] * len(cold) for _ in axes["hot_process_streams"]]
    for exchanger in network.exchangers:
        if not any(state.active for state in exchanger.period_states):
            continue
        source, sink = exchanger.source_stream, exchanger.sink_stream
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY and source in hot:
            heaters[axes["cold_process_streams"][sink]][hot[source]] = 1.0
        elif exchanger.kind is HeatExchangerKind.COLD_UTILITY and sink in cold:
            coolers[axes["hot_process_streams"][source]][cold[sink]] = 1.0
    return [heaters, coolers]
