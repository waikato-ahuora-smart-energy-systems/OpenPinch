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
from ...heat_pumps.local_model import LocalHeatPumpModel, LocalLevelsModel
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

__all__ = ["free_heat_pump_point", "free_stream_point"]

_EVOLUTION = HeatExchangerNetworkDesignMethod.NetworkEvolution


def free_heat_pump_point(
    problem,
    network: HeatExchangerNetwork,
    *,
    dt_cont_multiplier: float,
    condenser: tuple[str | tuple[str, ...], float, tuple[float, float]],
    evaporator: tuple[str | tuple[str, ...], float, tuple[float, float]],
    model: LocalHeatPumpModel | tuple[LocalHeatPumpModel, ...],
    electricity_price: float,
    capital_price: float,
    air: tuple[str, tuple[float, float]] | None = None,
    turndown: float = 0.0,
    site_processes=None,
    stage_slack: tuple[float, ...] = (),
) -> dict[str, tuple[tuple[float, float], ...]] | None:
    """One machine freed on ``network``'s topology: its condenser and
    evaporator, each ``(stream key, shift K, (least scale, most scale))``
    (a tuple of each level's key for a side of several levels, which moves
    as one group), in a heat pump block with ``model`` (one per period for a machine
    shared over periods), the prices of its electricity ($/y per kW of
    work) and annualised compressor ($/y per kW of condenser capacity) and
    its ``turndown``; and the air its evaporator draws on, ``(stream key,
    (least scale, most scale))``, which stays at ambient temperature (plan
    row 6.8). Each stream's solved ``(shift, scale)`` in each period by key
    (``(0.0, 1.0)`` for one whose box has zero width), or ``None`` when the
    model did not solve. With ``site_processes`` the machine is freed on
    its site's task (``free_stream_point``)."""
    # A side of several levels names each level's stream: they form one
    # group that moves as one (W12 row 12.4); a side of one is as before.
    boxes = {}
    models = model if isinstance(model, tuple) else (model,)
    each = isinstance(models[0], LocalLevelsModel)
    for keys, shift, scale, group, side in (
        (*condenser, "condensers", "condensing_temperatures"),
        (*evaporator, "evaporators", "evaporating_temperatures"),
    ):
        if isinstance(keys, str):
            boxes[keys] = FreeStream(shift=shift, scale=scale)
            continue
        if each:
            # Each level free (W12 row 12.7): no level moves more than half
            # its gap to a neighbour on its side, so none can cross.
            for k, key in enumerate(keys):
                boxes[key] = FreeStream(
                    shift=min(shift, *(_half_gaps(one, side, k) for one in models)),
                    scale=scale,
                )
            continue
        for key in keys:
            boxes[key] = FreeStream(shift=shift, scale=scale, group=group)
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
    internal.load_model(
        model_factories={
            "stagewise": partial(
                StageWiseModel, free_streams=free_streams, heat_pumps=heat_pumps
            )
        }
    )
    model = internal.case
    try:
        model.optimise(False)
        if getattr(model, "mSuccess", 0) != 1:
            return None
        return solved_point(model)
    finally:
        _cleanup_model(model)


def _half_gaps(model: LocalLevelsModel, side: str, k: int) -> float:
    """Half the smallest gap from level ``k`` to a neighbour on its side of
    ``model`` (``inf`` for a level alone on its side)."""
    temperatures = getattr(model, side)
    gaps = [
        abs(temperatures[k] - temperatures[m]) / 2.0
        for m in (k - 1, k + 1)
        if 0 <= m < len(temperatures)
    ]
    return min(gaps, default=float("inf"))


def _utility_restriction(network: HeatExchangerNetwork, axes) -> list[list]:
    """``network``'s stream-end heaters (``[cold stream][hot utility]``)
    and coolers (``[hot stream][cold utility]``) as 0/1 flags."""
    heaters = [[0.0] * len(axes["hot_utilities"]) for _ in axes["cold_process_streams"]]
    coolers = [[0.0] * len(axes["cold_utilities"]) for _ in axes["hot_process_streams"]]
    for exchanger in network.exchangers:
        if not any(state.active for state in exchanger.period_states):
            continue
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
            j = axes["cold_process_streams"][exchanger.sink_stream]
            heaters[j][axes["hot_utilities"][exchanger.source_stream]] = 1.0
        elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
            i = axes["hot_process_streams"][exchanger.source_stream]
            coolers[i][axes["cold_utilities"][exchanger.sink_stream]] = 1.0
    return [heaters, coolers]
