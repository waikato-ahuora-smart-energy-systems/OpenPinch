"""A heat pump block: one machine's streams linked in the network model.

The free heat pump in evolution (review row 10.10, the 2026-11-25 plan's row
6.4) links a machine's condenser and evaporator streams: the condenser's
heat is the evaporator's plus the work, the work is the condenser duty times
the machine's local model at the streams' shifts, and the machine's
electricity and compressor capital are in the total-cost goals.
"""

from __future__ import annotations

from dataclasses import dataclass

from ....heat_pumps.local_model import LocalHeatPumpModel
from .._base import approach as _approach
from . import free_streams as _free


@dataclass(frozen=True)
class HeatPumpBlock:
    """One machine in the network model: its condenser and evaporator
    stream keys, its local model about the streams' given point (or one
    per period, for a machine running at its own point in each, plan row
    6.8), the price of its electricity ($/y per kW of work) and of its
    compressor capital ($/y per kW of condenser capacity, annualised)."""

    condenser: str
    evaporator: str
    model: LocalHeatPumpModel | tuple[LocalHeatPumpModel, ...]
    electricity_price: float
    capital_price: float
    # The least share of its capacity the machine runs at in a period it
    # runs in (HPR_TURNDOWN_DUTY); 0 adds no constraint.
    turndown: float = 0.0


def annual_cost(owner):
    """The model's machines' annual cost: each one's electricity, its work
    averaged over the periods by their weights, and its compressor capital
    on the largest condenser duty of any period. Without machines it is 0,
    which adds nothing to an objective."""
    blocks = getattr(owner, "heat_pumps", ())
    if not blocks:
        return 0.0
    total = 0.0
    for block in blocks:
        mean_work = _approach._weighted_state_average(
            owner, [work(owner, block, n) for n in range(owner.N_periods)]
        )
        total = (
            total
            + block.electricity_price * mean_work
            + block.capital_price * capacity(owner, block)
        )
    return total


def create_capacity_variables(owner) -> None:
    """A capacity variable for each machine whose condenser duty scales, in
    ``heat_pump_capacity`` by machine: one compressor covers every period,
    so it is at least the condenser duty in each (``set_block_equations``).
    A block whose condenser is not a hot process stream, or whose
    evaporator is not a cold one, raises ``ValueError``."""
    maps = owner.solver_arrays.axis_maps if getattr(owner, "heat_pumps", ()) else {}
    for block in getattr(owner, "heat_pumps", ()):
        for key, side in ((block.condenser, "hot"), (block.evaporator, "cold")):
            if key not in maps[f"{side}_process_streams"]:
                raise ValueError(f"{key} is not a {side} process stream.")
    owner.heat_pump_capacity = {}
    for block in getattr(owner, "heat_pumps", ()):
        condenser = _condenser(owner, block)
        if condenser not in owner.free_scale_h[0]:
            continue
        given = [owner.Qtot_sh_period[n][condenser] for n in range(owner.N_periods)]
        owner.heat_pump_capacity[block] = owner.m.Var(
            value=max(given),
            lb=0.0,
            ub=max(given) * owner.free_hot[condenser].scale[1],
        )


def capacity(owner, block: HeatPumpBlock):
    """A machine's compressor capacity (kW of condenser): its variable when
    its condenser duty scales, else its largest condenser duty."""
    variables = getattr(owner, "heat_pump_capacity", {})
    if block in variables:
        return variables[block]
    condenser = _condenser(owner, block)
    return max(owner.Qtot_sh_period[n][condenser] for n in range(owner.N_periods))


def _condenser(owner, block: HeatPumpBlock) -> int:
    return owner.solver_arrays.axis_maps["hot_process_streams"][block.condenser]


def set_block_equations(owner) -> None:
    """Each machine's energy balance per period: its condenser's heat is
    its evaporator's plus its work, and its capacity covers its condenser
    duty. With both streams fixed the balance holds in the given data and
    is not added."""
    maps = owner.solver_arrays.axis_maps
    for block in getattr(owner, "heat_pumps", ()):
        condenser = maps["hot_process_streams"][block.condenser]
        evaporator = maps["cold_process_streams"][block.evaporator]
        if block in owner.heat_pump_capacity:
            owner.m.Equations(
                [
                    owner.heat_pump_capacity[block]
                    >= _free.duty(owner, "hot", n, condenser)
                    for n in range(owner.N_periods)
                ]
            )
            if block.turndown > 0.0:
                # Each period it runs in (a given condenser duty above 0)
                # draws at least the turndown share of the one capacity.
                owner.m.Equations(
                    [
                        _free.duty(owner, "hot", n, condenser)
                        >= block.turndown * owner.heat_pump_capacity[block]
                        for n in range(owner.N_periods)
                        if owner.Qtot_sh_period[n][condenser] > 0.0
                    ]
                )
        if condenser not in owner.free_hot and evaporator not in owner.free_cold:
            continue
        owner.m.Equations(
            [
                _free.duty(owner, "hot", n, condenser)
                == _free.duty(owner, "cold", n, evaporator) + work(owner, block, n)
                for n in range(owner.N_periods)
            ]
        )


def work(owner, block: HeatPumpBlock, n: int):
    """A machine's work (kW) in period ``n``: its condenser duty times its
    local model's work per unit heat at the shifts of its condenser and
    evaporator streams (the model's point is the streams' given one; with
    a model per period, that period's)."""
    maps = owner.solver_arrays.axis_maps
    condenser = maps["hot_process_streams"][block.condenser]
    evaporator = maps["cold_process_streams"][block.evaporator]
    local = block.model[n] if isinstance(block.model, tuple) else block.model
    return _free.duty(owner, "hot", n, condenser) * (
        local.work_per_heat
        + local.d_condensing * _free.shift(owner, "hot", n, condenser)
        + local.d_evaporating * _free.shift(owner, "cold", n, evaporator)
    )
