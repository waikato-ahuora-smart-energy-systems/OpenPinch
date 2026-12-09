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
    stream keys, its local model about the streams' given point, the price
    of its electricity ($/y per kW of work) and of its compressor capital
    ($/y per kW of condenser capacity, annualised)."""

    condenser: str
    evaporator: str
    model: LocalHeatPumpModel
    electricity_price: float
    capital_price: float


def annual_cost(owner):
    """The model's machines' annual cost: each one's electricity, its work
    averaged over the periods by their weights, and its compressor capital
    on the largest condenser duty of any period. Without machines it is 0,
    which adds nothing to an objective."""
    blocks = getattr(owner, "heat_pumps", ())
    if not blocks:
        return 0.0
    maps = owner.solver_arrays.axis_maps
    total = 0.0
    for block in blocks:
        condenser = maps["hot_process_streams"][block.condenser]
        duties = [
            _free.duty(owner, "hot", n, condenser) for n in range(owner.N_periods)
        ]
        work = _approach._weighted_state_average(
            owner, [duty * block.model.work_per_heat for duty in duties]
        )
        total = (
            total + block.electricity_price * work + block.capital_price * max(duties)
        )
    return total
