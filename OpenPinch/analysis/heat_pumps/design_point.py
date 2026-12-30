"""A heat pump's design point, and the default evaluator behind it.

``design_point`` reads the point a heat pump target was solved at;
``evaluate_design_point`` solves the machine at a point with the cycle the
target used. The machine is solved alone: the process availability that
capped a target's duties is not applied, since in network evolution the
network decides what the process takes (review row 10.10, the 2026-11-25
plan's row 6.1). Point and performance are plain values
(``contracts.hpr_design_point``), so another evaluator can stand behind
the same interface.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from ...contracts.hpr_design_point import (
    HeatPumpCompressor,
    HeatPumpDesignLevel,
    HeatPumpDesignPoint,
    HeatPumpPerformance,
    HeatPumpStreamProfile,
)
from ...domain.configuration import Configuration
from ...domain.configuration_fields import (
    USER_CONFIG_FIELD_SPECS,
    validate_internal_configuration_options,
)
from ...domain.enums import HeatPumpAndRefrigerationCycle, StreamType
from ...domain.targets import (
    DirectRefrigerationTarget,
    IndirectRefrigerationTarget,
)
from ._multiperiod.operation import compressors_turndown_gap
from .common.capital import (
    CompressorDuty,
    MachineComponents,
    installed_capital,
    installed_machine,
)
from .common.encoding import DutyAllocationRequest, StageDutyRequest
from .common.machine_capital import machine_components
from .common.preprocessing import machine_inputs
from .common.shared import _CARNOT_MOTOR_FLUID, _model_stages, cycle_limits
from .common.streams import get_ambient_air_stream, get_carnot_hpr_cycle_streams
from .cycles.carnot_cycles import CascadeCarnotCycle, ParallelCarnotCycles
from .cycles.cascade_vapour_compression_cycle import (
    CascadeVapourCompressionCycle,
    cascade_link_approaches,
)
from .cycles.vapour_compression_mvr_cascade import VapourCompressionMvrCascade

__all__ = [
    "circuit_condensing_temperatures",
    "circuit_evaporating_temperatures",
    "design_point",
    "evaluate_design_point",
    "level_offsets",
    "machine_capital",
    "period_points",
    "turndown_gap",
    "with_level_offsets",
]

_CARNOT = {
    HeatPumpAndRefrigerationCycle.CascadeCarnot.value: CascadeCarnotCycle,
    HeatPumpAndRefrigerationCycle.ParallelCarnot.value: ParallelCarnotCycles,
}
_MVR = HeatPumpAndRefrigerationCycle.VapourCompMVR.value
_VAPOUR_COMPRESSION = {
    HeatPumpAndRefrigerationCycle.CascadeVapourComp.value: (
        CascadeVapourCompressionCycle
    ),
}


def design_point(target) -> HeatPumpDesignPoint:
    """The point a heat pump target was solved at: its levels' temperatures
    and duties, the air its evaporators draw on, and the configuration it
    was targeted under."""
    details = target.hpr_details
    # A Carnot result reports its levels' duties as Q_cond and Q_evap, a
    # vapour compression one as the process heat and cooling of each level.
    Q_cond = details.Q_cond if details.Q_cond is not None else details.Q_heat
    Q_evap = details.Q_evap if details.Q_evap is not None else details.Q_cool
    if str(target.hpr_cycle) in _VAPOUR_COMPRESSION:
        # A cascade reports one duty per stage, hottest first: the
        # condensers are the top stages and the evaporators the bottom ones.
        Q_cond, Q_evap = _process_levels(details.T_cond, details.T_evap, Q_cond, Q_evap)
    state = {}
    if details.refrigerants is not None:
        state = {
            "refrigerants": list(details.refrigerants),
            "subcooling": _floats(details.dT_subcool),
            "ihx_gas_rise": _floats(details.dT_ihx_gas_side),
            # Recorded by a TESPy-backed target (5 K); a CoolProp one runs
            # without.
            "superheat": _floats(
                0.0 if details.dT_superheat is None else details.dT_superheat
            ),
        }
    if details.mvr_source_split is not None:
        state |= {
            "source_split": float(details.mvr_source_split),
            "process_split": _floats(
                [] if details.mvr_process_split is None else details.mvr_process_split
            ),
        }
    refrigeration = isinstance(
        target, (DirectRefrigerationTarget, IndirectRefrigerationTarget)
    )
    return HeatPumpDesignPoint(
        cycle=str(target.hpr_cycle),
        duty="refrigeration" if refrigeration else "heat_pump",
        condensers=_levels(details.T_cond, Q_cond),
        evaporators=_levels(details.T_evap, Q_evap),
        # Air is one side of a machine only: a heat pump's evaporators draw
        # on it, a refrigerator's condensers reject to it.
        air_duty=float(
            (details.Q_amb_cold_condenser if refrigeration else details.Q_amb_hot)
            or 0.0
        ),
        state=state,
        # The user's configuration keys that differ from their defaults:
        # provenance also records settings that are not options (the
        # simulation backend) and the method selectors (the cycle, which the
        # point names itself), and a default given explicitly can fail a
        # check across keys that the default passes.
        options={
            key: value
            for key, value in target.provenance.effective_settings.items()
            if key in USER_CONFIG_FIELD_SPECS
            and value != USER_CONFIG_FIELD_SPECS[key].default
        },
    )


def period_points(target) -> tuple[HeatPumpDesignPoint, ...]:
    """A shared design's point in each of its periods, in its periods'
    order: ``design_point`` with each period's own levels and air, as its
    period outputs hold them (plan row 6.8). A target of one period gives
    its one point."""
    point = design_point(target)
    outputs = getattr(target.hpr_details, "period_outputs", None) or {}
    if not outputs:
        return (point,)
    vapour_compression = str(target.hpr_cycle) in _VAPOUR_COMPRESSION
    air = "Q_amb_cold_condenser" if point.duty == "refrigeration" else "Q_amb_hot"
    points = []
    for output in outputs.values():
        Q_cond = output.get("Q_cond")
        Q_evap = output.get("Q_evap")
        Q_cond = Q_cond if Q_cond is not None else output.get("Q_heat")
        Q_evap = Q_evap if Q_evap is not None else output.get("Q_cool")
        if vapour_compression:
            Q_cond, Q_evap = _process_levels(
                output["T_cond"], output["T_evap"], Q_cond, Q_evap
            )
        points.append(
            point.model_copy(
                update={
                    "condensers": _levels(output["T_cond"], Q_cond),
                    "evaporators": _levels(output["T_evap"], Q_evap),
                    "air_duty": float(output.get(air) or 0.0),
                    "state": _period_state(point.state, output),
                }
            )
        )
    return tuple(points)


# A period output's operating state, by the point's state key it sets.
_PERIOD_STATE = {
    "refrigerants": "refrigerants",
    "subcooling": "dT_subcool",
    "ihx_gas_rise": "dT_ihx_gas_side",
    "superheat": "dT_superheat",
    "source_split": "mvr_source_split",
    "process_split": "mvr_process_split",
}


def _period_state(state: dict, output: dict) -> dict:
    """``state`` with each key it holds set from the period's own
    operating state where the period's output records it: a shared vapour
    compression design operates each period on its own."""
    period = dict(state)
    for key, field in _PERIOD_STATE.items():
        value = output.get(field)
        if key not in state or value is None:
            continue
        if key == "refrigerants":
            period[key] = list(value)
        elif key == "source_split":
            period[key] = float(value)
        else:
            period[key] = _floats(value)
    return period


def evaluate_design_point(
    point: HeatPumpDesignPoint, *, within_limits: bool = True
) -> HeatPumpPerformance:
    """The machine at ``point``, solved with its cycle.

    ``ValueError`` for a VC+MVR refrigerator or a cycle without an
    evaluator yet, and, ``within_limits``, for a vapour compression
    machine past its pressure, pressure ratio or wet discharge limits
    (R11); without, such a point is solved as the cycle runs there, as the
    levels model's differences about a target on a limit are (#825).
    """
    if point.duty != "heat_pump" and point.cycle not in (
        *_CARNOT,
        *_VAPOUR_COMPRESSION,
    ):
        raise ValueError(
            "evaluate_design_point evaluates a refrigerator on a Carnot or "
            "vapour compression cycle only."
        )
    if point.cycle not in (*_CARNOT, *_VAPOUR_COMPRESSION, _MVR):
        raise ValueError(f"evaluate_design_point cannot evaluate {point.cycle!r}.")
    args = machine_inputs(_configuration(point))
    # A Carnot machine takes any levels (W12 row 12.4): each condenser at
    # its duty, the evaporators capped at theirs; so does a vapour
    # compression cascade (R11), its stages and links following its process
    # levels. A VC+MVR machine has one condenser and one evaporator besides
    # its MVR stages, which are its own.
    internal = int(args.n_mvr) if point.cycle == _MVR else 0
    if point.cycle == _MVR and (
        len(point.condensers) - internal,
        len(point.evaporators) - internal,
    ) != (1, 1):
        raise ValueError(
            "evaluate_design_point evaluates a machine with one condenser and "
            "one evaporator only."
        )
    T_cond = np.array([level.temperature for level in point.condensers], float)
    T_evap = np.array([level.temperature for level in point.evaporators], float)
    if point.cycle in _VAPOUR_COMPRESSION:
        top, bottom = _dead_stages(point)
        if top or bottom:
            live = evaluate_design_point(
                _live(point, top, bottom), within_limits=within_limits
            )
            return _with_dead_stages(point, live, top, bottom)
        return _vapour_compression(
            point, args, T_cond, T_evap, within_limits=within_limits
        )
    if point.cycle == _MVR:
        return _vapour_compression_mvr(point, args, T_cond, T_evap)
    cycle = _carnot(point, args, T_cond, T_evap)
    if point.duty == "refrigeration":
        # A refrigerator's evaporators are held at their duties, its
        # condensers following: the cycle takes the condensers' duties and
        # caps each evaporator at its own, so the condensers are scaled
        # once until every evaporator reaches its own: by the most any
        # falls short, the others held at their caps. At fixed temperatures
        # the machine is linear in its condensers' duty below the caps.
        held = np.array([level.duty for level in point.evaporators], float)
        drawn = np.asarray(cycle.Q_evap, float)
        short = np.divide(held, drawn, out=np.zeros_like(held), where=drawn > 0.0)
        if short.max(initial=0.0) > 1.0:
            cycle = _carnot(point, args, T_cond, T_evap, scale=float(short.max()))
    # The excess is a duty times its lift past the limit over the limit; up
    # to 1e-6 K past, a machine is at the limit to rounding.
    limit = args.max_carnot_lift or 0.0
    allowed = 1e-6 * float(np.sum(cycle.Q_cond))
    if within_limits and cycle.lift_excess * limit > allowed:
        # Targeting refuses such a design (``reject_penalised_design``).
        raise ValueError(
            "The Carnot machine lifts past HPR_MAX_CARNOT_LIFT at this design point."
        )
    streams = get_carnot_hpr_cycle_streams(
        T_cond, cycle.Q_cond, T_evap, cycle.Q_evap, args
    )
    return HeatPumpPerformance(
        work=float(cycle.work),
        condensers=_levels(T_cond, cycle.Q_cond),
        evaporators=_levels(T_evap, cycle.Q_evap),
        condenser_streams=_profiles(streams, StreamType.Hot),
        evaporator_streams=_profiles(streams, StreamType.Cold),
        air_duty=float(point.air_duty),
        air_streams=_air_streams(point, args),
        # No fluid to size a compressor on: its motor.
        compressors=(
            HeatPumpCompressor(
                fluid=_CARNOT_MOTOR_FLUID,
                volume_flow=0.0,
                shaft_power=max(float(cycle.work), 0.0),
            ),
        ),
    )


def machine_capital(performances: Sequence[HeatPumpPerformance]) -> float:
    """The installed capital ($) of the one machine that runs at each of
    ``performances``, one per period: its compressors, motors and internal
    exchangers, each at the most any period asks of it. Its process and air
    exchangers are not in it: a network prices them as its own."""
    return installed_capital(
        installed_machine([_installed(performance) for performance in performances])
    )


def turndown_gap(
    points: Sequence[HeatPumpDesignPoint], performances: Sequence[HeatPumpPerformance]
) -> float:
    """How far under its turndown the one machine that runs at each of
    ``performances`` sits, summed over its compressors and the periods, as
    shares of what is installed: the rule its target ran it by
    (``HPR_TURNDOWN_DUTY`` and ``HPR_TURNDOWN_PRESSURE_RATIO`` of its
    ``points``' options). 0 where it holds."""
    hpr = Configuration.from_options(points[0].options).hpr
    periods = [[_installed(one)] for one in performances]
    installed = [installed_machine([machine for (machine,) in periods])]
    return sum(
        compressors_turndown_gap(
            needed, installed, hpr.turndown_duty, hpr.turndown_pressure_ratio
        )
        for needed in periods
    )


def _installed(performance: HeatPumpPerformance) -> MachineComponents:
    """What a machine at ``performance`` alone would install."""
    return MachineComponents(
        compressors=tuple(
            CompressorDuty(**one.model_dump()) for one in performance.compressors
        ),
        exchanger_areas=performance.internal_areas,
    )


def _components(cycle, args) -> dict[str, tuple]:
    """A solved cycle's compressors and internal exchanger areas (m2), as
    its target prices them; its process and air exchangers, a network's, at 0."""
    (machine,) = machine_components(
        [_model_stages(cycle)], process_areas=(0.0, 0.0, 0.0, 0.0), args=args
    )
    return {
        "compressors": tuple(
            HeatPumpCompressor(**asdict(one)) for one in machine.compressors
        ),
        "internal_areas": machine.exchanger_areas,
    }


def _vapour_compression(
    point, args, T_cond, T_evap, *, within_limits: bool
) -> HeatPumpPerformance:
    """A vapour compression machine at ``point``: the cycle the target
    solved, with the fluids, subcooling and internal heat exchanger of
    ``state``: a heat pump's condensers at their duties and its evaporators
    following, a refrigerator's evaporators at theirs and its condensers
    following.

    A cascade's warmer evaporators draw their share of what the machine
    draws, the share of the point's evaporator duties, and the coldest the
    rest (R11): the loop's points cap the evaporators in their split of the
    condensers' heat, as a Carnot machine's (W12 row 12.4); at a target's
    own point the duties are what it draws. A refrigerator's lower
    condensers likewise reject their share of what it rejects, the top one
    the rest."""
    heat_pump = point.duty == "heat_pump"
    following = point.evaporators if heat_pump else point.condensers
    caps = np.array([level.duty for level in following], float)
    # The levels whose process duties the cycle takes: a heat pump's warmer
    # evaporators, a refrigerator's lower condensers.
    controlled = caps[:-1] if heat_pump else caps[1:]
    shares = controlled / caps.sum() if caps.sum() > 0.0 else controlled * 0.0

    def solved(duties) -> CascadeVapourCompressionCycle:
        request = _duty_request(duties) if duties.size else StageDutyRequest()
        allocation = (
            DutyAllocationRequest(heat=_request(point.condensers), cool=request)
            if heat_pump
            else DutyAllocationRequest(heat=request, cool=_request(point.evaporators))
        )
        cycle = _VAPOUR_COMPRESSION[point.cycle]()
        cycle.solve(
            T_evap=T_evap,
            T_cond=T_cond,
            dtcont=args.dtcont_hp,
            duty_allocation=allocation,
            dT_subcool=np.array(point.state["subcooling"], float),
            dT_superheat=np.array(point.state.get("superheat", 0.0), float),
            dT_ihx_gas_side=np.array(point.state["ihx_gas_rise"], float),
            dt_ihx=args.dt_hp_ihx,
            limits=cycle_limits(args),
            eta_comp=args.eta_comp,
            eta_motor=args.eta_motor,
            refrigerant=list(point.state["refrigerants"]),
            dt_cascade_hx=args.dt_cascade_hx,
            is_heat_pump=heat_pump,
        )
        if not cycle.solved:
            raise ValueError(f"The {point.cycle} did not solve at this design point.")
        # Each stage holds its fluid (user 2026-12-18, R11): one run past
        # what its fluid can, as targeting refuses such a design. A stage's
        # lift is the network's to hold (HPR_MIN_STAGE_LIFT).
        breaches = sorted(
            {
                breach
                for stage in cycle.subcycles
                for breach in stage.limit_breaches
                if breach != "lift"
            }
        )
        if within_limits and breaches:
            raise ValueError(
                f"The {point.cycle} breaks its {', '.join(breaches)} limit at "
                "this design point."
            )
        return cycle

    def total(cycle) -> float:
        """What the following side carries: a heat pump's draw, a
        refrigerator's rejected heat."""
        Q_heat, Q_cool = _process_levels(
            T_cond, T_evap, cycle.Q_heat_arr, cycle.Q_cool_arr
        )
        return float((Q_cool if heat_pump else Q_heat).sum())

    cycle = (
        _in_shares(solved, total, shares, float(caps.sum()))
        if shares.size
        else solved(shares)
    )
    Q_heat, Q_cool = _process_levels(T_cond, T_evap, cycle.Q_heat_arr, cycle.Q_cool_arr)
    streams = cycle.build_stream_collection(
        include_cond=True,
        include_evap=True,
        is_process_stream=False,
        dtcont=args.dtcont_hp,
    )
    return HeatPumpPerformance(
        work=float(cycle.work),
        condensers=_levels(T_cond, Q_heat),
        evaporators=_levels(T_evap, Q_cool),
        condenser_streams=_profiles(streams, StreamType.Hot),
        evaporator_streams=_profiles(streams, StreamType.Cold),
        air_duty=float(point.air_duty),
        air_streams=_air_streams(point, args),
        **_components(cycle, args),
    )


def _dead_stages(point) -> tuple[int, int]:
    """How many of a cascade's top condensers and bottom evaporators carry
    no duty, its last on each side aside: the stages beyond the hottest
    condenser and the coldest evaporator with duty carry nothing, whatever
    their levels (a target often leaves its top levels idle at about the
    next one's temperature)."""
    top = 0
    while top < len(point.condensers) - 1 and point.condensers[top].duty <= 0.0:
        top += 1
    bottom = 0
    while (
        bottom < len(point.evaporators) - 1
        and point.evaporators[-1 - bottom].duty <= 0.0
    ):
        bottom += 1
    return top, bottom


def _live(point, top: int, bottom: int):
    """``point`` without its ``top`` condensers and ``bottom`` evaporators,
    and the state of the stages they ran: a state value per stage, per
    condenser or per evaporator is cut alike, a single one kept. Subcooling
    per condenser and superheat per evaporator are cut as the cycle reads
    them, per stage with none past their levels, so one left still means
    one stage's and not every stage's."""
    n_cond, n_evap = len(point.condensers), len(point.evaporators)
    n_stages = n_cond + n_evap - 1
    per_stage = {
        "subcooling": (n_cond, lambda values: values + [0.0] * (n_evap - 1)),
        "superheat": (n_evap, lambda values: [0.0] * (n_cond - 1) + values),
    }

    def cut(key, values):
        if not isinstance(values, list) or len(values) == 1:
            return values
        size, spread = per_stage.get(key, (None, None))
        if len(values) == size and size != n_stages:
            values = spread(list(values))
        if len(values) == n_stages:
            return values[top : n_stages - bottom]
        if len(values) == n_cond:
            return values[top:]
        if len(values) == n_evap:
            return values[: n_evap - bottom]
        return values

    return point.model_copy(
        update={
            "condensers": point.condensers[top:],
            "evaporators": point.evaporators[: n_evap - bottom],
            "state": {key: cut(key, value) for key, value in point.state.items()},
        }
    )


def _with_dead_stages(point, performance, top: int, bottom: int):
    """``performance`` of the live cascade with ``point``'s dead levels
    back at no duty."""

    def idle(levels):
        return tuple(level.model_copy(update={"duty": 0.0}) for level in levels)

    def off(stages: list[int]):
        """The dead ``stages``' compressors, which run no fluid here."""
        fluids = point.state["refrigerants"]
        return tuple(
            HeatPumpCompressor(
                fluid=str(fluids[min(stage, len(fluids) - 1)]),
                volume_flow=0.0,
                shaft_power=0.0,
            )
            for stage in stages
        )

    n_evap = len(point.evaporators)
    n_stages = len(point.condensers) + n_evap - 1
    # An internal heat exchanger and a cascade exchanger a stage.
    above, below = (0.0, 0.0) * top, (0.0, 0.0) * bottom
    return performance.model_copy(
        update={
            "condensers": idle(point.condensers[:top]) + performance.condensers,
            "evaporators": performance.evaporators
            + idle(point.evaporators[n_evap - bottom :]),
            "compressors": off(list(range(top)))
            + performance.compressors
            + off(list(range(n_stages - bottom, n_stages))),
            "internal_areas": above + performance.internal_areas + below,
        }
    )


# How closely a cascade's draw settles, relative to it, and in how many
# steps at most.
_DRAW_TOLERANCE = 1e-10
_DRAW_STEPS = 20


def _in_shares(solved, drawn, shares, guess: float):
    """``solved(shares * D)``, the cycle whose warmer evaporators draw
    ``shares`` of its draw ``D = drawn(cycle)``: secant steps on ``D`` from
    ``guess``. At fixed temperatures the machine is linear in its duties,
    so the second step lands on it."""
    previous = None
    for _step in range(_DRAW_STEPS):
        cycle = solved(shares * guess)
        gap = drawn(cycle) - guess
        if abs(gap) <= _DRAW_TOLERANCE * max(abs(guess), 1.0):
            return cycle
        step = gap
        if previous is not None and guess != previous[0]:
            slope = (gap - previous[1]) / (guess - previous[0])
            step = -gap / slope if slope != 0.0 else gap
        previous = (guess, gap)
        guess += step
    raise ValueError("The cascade's draw did not settle at this design point.")


def _vapour_compression_mvr(point, args, T_cond, T_evap) -> HeatPumpPerformance:
    """A VC+MVR machine at ``point``: its levels ordered MVR stages first,
    then vapour compression stages, as a target reports them.

    The vapour compression condensers' heat feeds the MVR stages (the
    ``source_split`` of the top one) and the process; at fixed temperatures
    and splits the machine is linear in that heat, so it is set from the
    vapour compression levels' process duties and scaled once so the
    process takes the condensers' total. How that total divides between
    the levels follows from the splits.
    """
    n_mvr = int(args.n_mvr)
    state = point.state
    split = float(state["source_split"])
    direct = np.array([level.duty for level in point.condensers[n_mvr:]], float)
    Q_heat_vc = direct.copy()
    Q_heat_vc[0] = direct[0] / (1.0 - split) if split < 1.0 - 1e-9 else 1.0
    wanted = sum(level.duty for level in point.condensers)
    subcooling = np.array(state["subcooling"], float)

    def solved(Q_heat_vc) -> VapourCompressionMvrCascade:
        cycle = VapourCompressionMvrCascade()
        cycle.solve(
            T_evap_vc=T_evap[n_mvr:],
            T_cond_vc=T_cond[n_mvr:],
            dT_lift_mvr=T_cond[:n_mvr] - T_evap[:n_mvr],
            Q_heat_vc=Q_heat_vc,
            mvr_source_split=split,
            mvr_process_split=np.array(state["process_split"], float),
            dT_subcool_vc=subcooling[n_mvr:],
            dT_subcool_mvr=subcooling[:n_mvr],
            dT_ihx_gas_side_vc=np.array(state["ihx_gas_rise"], float),
            dt_ihx=args.dt_hp_ihx,
            limits=cycle_limits(args),
            eta_comp=args.eta_comp,
            eta_mvr_comp=args.eta_mvr_comp,
            eta_motor=args.eta_mvr_motor,
            eta_vc_motor=args.eta_motor,
            refrigerant=list(state["refrigerants"]),
            dt_cascade_hx=args.dt_cascade_hx,
            dtcont=args.dtcont_hp,
        )
        if not cycle.solved:
            raise ValueError(f"The {point.cycle} did not solve at this design point.")
        return cycle

    cycle = solved(Q_heat_vc)
    if not np.isclose(cycle.Q_heat, wanted, rtol=1e-9, atol=0.0):
        cycle = solved(Q_heat_vc * wanted / cycle.Q_heat)
    streams = cycle.build_stream_collection(
        include_cond=True,
        include_evap=True,
        is_process_stream=False,
        dtcont=args.dtcont_hp,
    )
    n_vc = T_cond.size - n_mvr
    air = get_ambient_air_stream(point.air_duty, 0.0, args)
    return HeatPumpPerformance(
        work=float(cycle.work),
        condensers=_levels(
            T_cond, np.concatenate([cycle.Q_heat_arr[n_vc:], cycle.Q_heat_arr[:n_vc]])
        ),
        evaporators=_levels(
            T_evap, np.concatenate([cycle.Q_cool_arr[n_vc:], cycle.Q_cool_arr[:n_vc]])
        ),
        condenser_streams=_profiles(streams, StreamType.Hot),
        evaporator_streams=_profiles(streams, StreamType.Cold),
        air_duty=float(point.air_duty),
        air_streams=_profiles(air, StreamType.Hot),
        **_components(cycle, args),
    )


def _carnot(point, args, T_cond, T_evap, scale: float = 1.0):
    """The point's Carnot cycle solved with each condenser at its duty
    times ``scale`` and each evaporator capped at its duty."""
    cycle = _CARNOT[point.cycle]()
    cycle.solve(
        T_cond=T_cond,
        T_evap=T_evap,
        duty_allocation=DutyAllocationRequest(
            heat=_request(point.condensers, scale),
            cool=_request(point.evaporators),
        ),
        eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
        eta_ii_he_carnot=args.eta_ii_he_carnot,
        args=args,
    )
    return cycle


def _air_streams(point, args) -> tuple[HeatPumpStreamProfile, ...]:
    """The point's air, on one side of the machine only: the hot air a heat
    pump's evaporators draw on, or the cold air a refrigerator's condensers
    reject to."""
    if point.duty == "refrigeration":
        air = get_ambient_air_stream(0.0, point.air_duty, args)
        return _profiles(air, StreamType.Cold)
    return _profiles(get_ambient_air_stream(point.air_duty, 0.0, args), StreamType.Hot)


def circuit_evaporating_temperatures(point: HeatPumpDesignPoint) -> tuple[float, ...]:
    """The evaporating temperature of each process condenser level's own
    circuit of a vapour compression point (degC), the floor its subcooled
    liquid may reach (R12): the next condenser level less its link's
    approach (0 K between stages of one fluid, user 2026-12-18), the
    lowest the warmest evaporator; as the cascade's target places them."""
    args = machine_inputs(_configuration(point))
    T_cond = [level.temperature for level in point.condensers]
    links = cascade_link_approaches(
        list(point.state["refrigerants"]), float(args.dt_cascade_hx)
    )
    return tuple(
        float(lower - link) for lower, link in zip(T_cond[1:], links, strict=False)
    ) + (float(point.evaporators[0].temperature),)


def circuit_condensing_temperatures(point: HeatPumpDesignPoint) -> tuple[float, ...]:
    """The condensing temperature of each process evaporator level's own
    circuit of a vapour compression point (degC), the ceiling its
    superheated vapour may reach (R12 step 4): the coldest condenser level
    for the warmest evaporator, each colder one the evaporator level above
    plus its link's approach (0 K between stages of one fluid); as the
    cascade's target places them (``cascade_stage_levels``)."""
    args = machine_inputs(_configuration(point))
    T_evap = [level.temperature for level in point.evaporators]
    links = cascade_link_approaches(
        list(point.state["refrigerants"]), float(args.dt_cascade_hx)
    )
    below = links[len(point.condensers) - 1 :]
    return (float(point.condensers[-1].temperature),) + tuple(
        float(upper + link) for upper, link in zip(T_evap[:-1], below, strict=False)
    )


def _stage_offsets(point: HeatPumpDesignPoint, key: str) -> list[float]:
    """A vapour compression point's ``key`` offset at each stage, whichever
    the state holds: one value for every stage, one per stage, or one per
    level (subcooling the top stages', superheat the bottom ones', the
    others none), as the cascade reads them."""
    n_cond, n_evap = len(point.condensers), len(point.evaporators)
    n_stages = n_cond + n_evap - 1
    values = [float(value) for value in point.state.get(key, ())]
    if not values:
        return []
    if len(values) == 1:
        return values * n_stages
    if len(values) == n_stages:
        return values
    if key == "subcooling" and len(values) == n_cond:
        return values + [0.0] * (n_evap - 1)
    if key == "superheat" and len(values) == n_evap:
        return [0.0] * (n_cond - 1) + values
    raise ValueError(f"A state's {key} fits neither its stages nor its levels.")


def level_offsets(point: HeatPumpDesignPoint, key: str) -> tuple[float, ...]:
    """Each process level's ``key`` offset from saturation (K, R12): each
    condenser level's subcooling, the top stages', or each evaporator
    level's superheat, the bottom ones'; none for a point without it."""
    stages = _stage_offsets(point, key)
    if not stages:
        return ()
    if key == "subcooling":
        return tuple(stages[: len(point.condensers)])
    return tuple(stages[len(point.condensers) - 1 :])


def with_level_offsets(
    point: HeatPumpDesignPoint, key: str, values: tuple[float, ...]
) -> HeatPumpDesignPoint:
    """``point`` with each process level's ``key`` offset ``values``, held
    per stage: the stages past those levels keep theirs (R12)."""
    stages = _stage_offsets(point, key) or [0.0] * (
        len(point.condensers) + len(point.evaporators) - 1
    )
    first = 0 if key == "subcooling" else len(point.condensers) - 1
    stages[first : first + len(values)] = [float(value) for value in values]
    return point.model_copy(update={"state": {**point.state, key: stages}})


def _configuration(point: HeatPumpDesignPoint) -> Configuration:
    """The point's options with its cycle: the cycle is a method selector,
    not a user option, and it chooses the compressor model a vapour
    compression machine applies."""
    config = Configuration.from_options(point.options)
    config.update_values(
        **validate_internal_configuration_options({"HPR_TYPE": point.cycle})
    )
    return config


def _process_levels(T_cond, T_evap, Q_heat, Q_cool):
    """A cascade's per-stage process duties cut to its condensing and
    evaporating levels: the first stages heat the condensers' process, the
    last cool the evaporators'."""
    n_cond, n_evap = np.atleast_1d(T_cond).size, np.atleast_1d(T_evap).size
    return np.atleast_1d(Q_heat)[:n_cond], np.atleast_1d(Q_cool)[-n_evap:]


def _floats(values) -> list[float]:
    return [float(value) for value in np.atleast_1d(values)]


def _levels(temperatures, duties) -> tuple[HeatPumpDesignLevel, ...]:
    return tuple(
        HeatPumpDesignLevel(temperature=float(T), duty=float(Q))
        for T, Q in zip(np.atleast_1d(temperatures), np.atleast_1d(duties))
    )


def _request(levels, scale: float = 1.0) -> StageDutyRequest:
    """Each level at its whole duty, times ``scale``."""
    return _duty_request(np.array([level.duty for level in levels], float) * scale)


def _duty_request(duties) -> StageDutyRequest:
    """Each stage at its whole duty of ``duties``."""
    return StageDutyRequest(
        Q_base=float(duties.sum()), x_split=np.ones_like(duties), Q_available=duties
    )


def _profiles(collection, kind: StreamType) -> tuple[HeatPumpStreamProfile, ...]:
    return tuple(
        _profile(stream)
        for _key, stream in collection.items()
        if stream.stream_type == kind.value
    )


def _profile(stream: Any) -> HeatPumpStreamProfile:
    return HeatPumpStreamProfile(
        name=stream.name,
        supply_temperature=float(stream.supply_temperature.value),
        target_temperature=float(stream.target_temperature.value),
        heat_flow=float(stream.heat_flow.value),
        heat_transfer_coefficient=float(stream.heat_transfer_coefficient.value),
        contribution=float(stream.delta_t_contribution.value),
        segments=tuple(_profile(segment) for segment in stream.segments)
        if stream.has_segments
        else (),
    )
