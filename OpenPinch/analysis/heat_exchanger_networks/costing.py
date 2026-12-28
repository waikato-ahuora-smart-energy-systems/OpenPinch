"""The costing law of a heat exchanger network.

One place for what a network costs a year: each exchanger's unit cost plus
its area cost (both annualised in the solver arrays), each utility's cost
from its duty in a period (its segment prices when it is segmented), and the
period-weighted mean of the periods' utility costs. The models value their
solved networks with it, and a stored network is priced with it at the
costing of the call that ranks it: a thermal derivative ranked its seeds at
the cost they were designed at, a 1,000 h/y seed winning a 4,000 h/y call
(review finding 41).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...domain.configuration import tol
from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger_network import HeatExchangerNetwork, NetworkHeatPump
from ..economics import effective_electricity_price
from .models.thermal_profiles import ThermalProfile
from .solver.arrays import PreparedSolverArrays, annual_cost_scales
from .solver.piecewise import PiecewiseThermalProfile, profile_from_solver_arrays

__all__ = [
    "NetworkCosts",
    "area_cost",
    "network_costs",
    "priced_heat_pumps",
    "priced_network",
    "traversal_cost",
    "utility_cost",
    "weighted_mean",
]


# Each exchanger kind's unit cost, area cost coefficient and exponent in the
# solver arrays (annualised there).
_CAPITAL_PARAMETERS = {
    HeatExchangerKind.RECOVERY: ("unit_cost", "A_coeff", "A_exp"),
    HeatExchangerKind.HOT_UTILITY: ("hu_unit_cost", "hu_coeff", "hu_exp"),
    HeatExchangerKind.COLD_UTILITY: ("cu_unit_cost", "cu_coeff", "cu_exp"),
}


@dataclass(frozen=True)
class NetworkCosts:
    """A network's annual costs ($/y): utilities (with any heat pump's
    electricity), its exchangers' capital, and its heat pumps' capital."""

    utility_cost: float
    capital_cost: float
    heat_pump_capital_cost: float = 0.0

    @property
    def total_annual_cost(self) -> float:
        return self.utility_cost + self.capital_cost + self.heat_pump_capital_cost


def area_cost(coefficient: float, exponent: float, *area_groups: Iterable[Any]):
    """``coefficient`` times the sum of each area to ``exponent``.

    The areas may come in several groups (a model's stream-end and staged
    heaters); each group is summed, then the groups. An empty place, whose
    area is the number 0, is no unit and costs nothing whatever the exponent
    (0 to the power 0 is 1); a model's expression is priced as it stands.
    """
    return coefficient * sum(
        sum(area**exponent for area in group if not _is_empty(area))
        for group in area_groups
    )


def _is_empty(area: Any) -> bool:
    return isinstance(area, int | float) and area == 0


def utility_cost(
    duty: float,
    *,
    price: float,
    profile: PiecewiseThermalProfile | None = None,
    tolerance: float = 0.0,
) -> float:
    """One utility's annual cost for its duty (kW) in a period.

    ``price`` is in $/y per kW; a segmented utility (``profile``) pays its
    segments' prices up to the duty instead.
    """
    duty = max(float(duty), 0.0)
    if profile is None:
        return float(price) * duty
    if duty > profile.total_duty + tolerance:
        raise ValueError("Utility duty exceeds its segmented profile capacity.")
    return profile.cost_at_heat(duty)


def traversal_cost(
    profile: ThermalProfile,
    outlet: float,
    *,
    fraction: float | None = None,
    duty: float | None = None,
) -> float:
    """A share of a segmented utility's flow taken from its supply to
    ``outlet``: the share times the full flow's cost there.

    The share is ``fraction``, or ``duty`` over the full flow's heat there.
    """
    cost = profile.cost(outlet, smooth=False)
    if fraction is None:
        heat = profile.heat(outlet, smooth=False)
        fraction = float(duty) / heat if heat > 0.0 else 0.0
    return fraction * cost


def weighted_mean(
    weights: Sequence[float],
    values: Sequence[float],
    *,
    total: float | None = None,
) -> float:
    """The period-weighted mean of ``values``; ``total`` is the weights' sum
    when the caller holds it."""
    if total is None:
        total = sum(float(weight) for weight in weights)
    return float(
        sum(float(weight) * float(value) for weight, value in zip(weights, values))
        / total
    )


def network_costs(
    network: HeatExchangerNetwork,
    arrays: PreparedSolverArrays,
    costing: Any,
) -> NetworkCosts:
    """``network`` priced at the costing ``arrays`` and ``costing`` hold.

    Each exchanger is a unit; recovery, heaters and coolers take their own
    unit cost and area cost coefficients. Each utility's duty in a period is
    the sum of its exchangers' duties there. A heat pump machine adds its
    electricity (its work at ``COSTING_HPR_ELE_PRICE`` over the annual
    operating time) to the utility cost and its annualised capital to the
    total, as ``network_with_heat_pumps`` records them.
    """
    values = arrays.arrays
    capital = 0.0
    for kind, (unit, coefficient, exponent) in _CAPITAL_PARAMETERS.items():
        exchangers = [e for e in network.exchangers if e.kind == kind]
        capital += float(values[unit][0]) * len(exchangers)
        capital += area_cost(
            float(values[coefficient][0]),
            float(values[exponent][0]),
            [float(e.area or 0.0) for e in exchangers],
        )
    period_index = arrays.axis_maps["periods"]
    per_period = [0.0] * len(period_index)
    # A fixed-structure network gives each utility exchanger a share of a
    # segmented utility's flow from its supply to the exchanger's outlet;
    # the other models price a segmented utility by its total duty.
    traversed = bool(network.summary_metrics.get("fixed_structure"))
    for side, kind, axis, name_of, outlet_of in (
        (
            "hot",
            HeatExchangerKind.HOT_UTILITY,
            "hot_utilities",
            "source_stream",
            "source_outlet_temperature",
        ),
        (
            "cold",
            HeatExchangerKind.COLD_UTILITY,
            "cold_utilities",
            "sink_stream",
            "sink_outlet_temperature",
        ),
    ):
        utilities = arrays.axis_maps[axis]
        prices = values["hu_cost_period" if side == "hot" else "cu_cost_period"]
        segmented = values.get(f"{side}_utility_parent_segmented")

        def profile(n: int, u: int, side=side, segmented=segmented):
            if segmented is None or not bool(np.asarray(segmented)[u]):
                return None
            return profile_from_solver_arrays(
                arrays, side=f"{side}_utility", parent_index=u, period_index=n
            )

        duties = np.zeros((len(period_index), len(utilities)))
        for exchanger in network.exchangers:
            if exchanger.kind != kind:
                continue
            name = getattr(exchanger, name_of)
            if name not in utilities:
                raise ValueError(
                    f"Network utility {name!r} is not a {side} utility of the "
                    "problem it is priced on."
                )
            u = utilities[name]
            for state in exchanger.period_states:
                n = period_index[state.period_id]
                own = profile(n, u) if traversed else None
                if own is None:
                    duties[n, u] += state.duty
                else:
                    per_period[n] += traversal_cost(
                        ThermalProfile.from_piecewise(side, own),
                        getattr(state, outlet_of),
                        duty=state.duty,
                    )
        for n in range(len(period_index)):
            for u in range(len(utilities)):
                per_period[n] += utility_cost(
                    duties[n, u],
                    price=float(prices[n][u]),
                    profile=None if traversed else profile(n, u),
                    tolerance=tol,
                )
    utility = weighted_mean(values["period_weights"], per_period)
    machines = [_machine_costs(machine, costing) for machine in network.heat_pumps]
    electricity = sum(cost for cost, _ in machines)
    electricity += _electricity_cost(network.process_component_work, costing)
    return NetworkCosts(
        utility_cost=utility + electricity,
        capital_cost=capital,
        heat_pump_capital_cost=sum(annual_capital for _, annual_capital in machines),
    )


def _electricity_cost(work: float, costing: Any) -> float:
    """What a machine's ``work`` (kW) costs a year at ``costing`` ($/y): at
    ``COSTING_HPR_ELE_PRICE``, its carbon priced in, over the annual
    operating time."""
    # Multiplied in the order ``heat_pump_record`` multiplies: a machine read
    # at its design's settings equals its record to the last digit.
    return (
        work
        * effective_electricity_price(costing)
        * float(costing.annual_op_time)
        / 1e3
    )


def _machine_costs(machine: NetworkHeatPump, costing: Any) -> tuple[float, float]:
    """A heat pump's electricity and annualised capital ($/y) at ``costing``:
    its work's electricity, and its capital at the capital recovery factor."""
    _, capital_scale = annual_cost_scales(costing)
    return (
        _electricity_cost(machine.work, costing),
        machine.capital_cost * capital_scale,
    )


def priced_heat_pumps(
    heat_pumps: Iterable[NetworkHeatPump], costing: Any
) -> tuple[NetworkHeatPump, ...]:
    """``heat_pumps`` with their electricity and annual capital restated at
    ``costing``: a stored machine keeps its work and its installed capital,
    and costs what they cost at the settings of the call that reads it."""
    machines = []
    for machine in heat_pumps:
        electricity, annual_capital = _machine_costs(machine, costing)
        machines.append(
            machine.model_copy(
                update={
                    "electricity_cost": electricity,
                    "annual_capital_cost": annual_capital,
                }
            )
        )
    return tuple(machines)


def priced_network(
    network: HeatExchangerNetwork,
    arrays: PreparedSolverArrays,
    costing: Any,
) -> HeatExchangerNetwork:
    """``network`` with its costs restated at ``arrays`` and ``costing``.

    Its utility, capital and total annual cost and its objective are the
    law's (``network_costs``); an exchanger that records a capital cost gets
    its own at the same prices, so the network's capital is still its
    exchangers' sum; each heat pump records its electricity and annual
    capital at the same costing, so the total is still the sum of its parts.
    """
    costs = network_costs(network, arrays, costing)
    values = arrays.arrays
    exchangers = []
    for exchanger in network.exchangers:
        if exchanger.capital_cost is not None:
            unit, coefficient, exponent = _CAPITAL_PARAMETERS[exchanger.kind]
            exchanger = exchanger.model_copy(
                update={
                    "capital_cost": float(values[unit][0])
                    + area_cost(
                        float(values[coefficient][0]),
                        float(values[exponent][0]),
                        [float(exchanger.area or 0.0)],
                    )
                }
            )
        exchangers.append(exchanger)
    return network.model_copy(
        update={
            "exchangers": tuple(exchangers),
            "heat_pumps": priced_heat_pumps(network.heat_pumps, costing),
            "process_component_electricity_cost": _electricity_cost(
                network.process_component_work, costing
            ),
            "utility_cost": costs.utility_cost,
            "capital_cost": costs.capital_cost,
            "total_annual_cost": costs.total_annual_cost,
            "objective_value": costs.total_annual_cost,
        }
    )
