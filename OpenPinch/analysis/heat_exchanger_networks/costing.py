"""The costing law of a heat exchanger network.

One place for what a network costs a year: each exchanger's unit cost plus
its area cost (both annualised in the solver arrays), each utility's cost
from its duty in a period (at the mean of its segments' prices when it is
segmented: it runs through its whole range), and the period-weighted mean of
the periods' utility costs. The models value their solved networks with it,
and a stored network is priced with it at the costing of the call that ranks
it: a thermal derivative ranked its seeds at the cost they were designed at,
a 1,000 h/y seed winning a 4,000 h/y call (review finding 41).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger_network import HeatExchangerNetwork, NetworkHeatPump
from ..economics import effective_electricity_price
from ..targeting.utilities import AmbientRates
from .heat_pump_cost import rejected_heat_terms, with_exchanger_capital
from .solver.arrays import PreparedSolverArrays, annual_cost_scales

__all__ = [
    "NetworkCosts",
    "area_cost",
    "network_costs",
    "priced_heat_pumps",
    "priced_network",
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


def utility_cost(duty: float, *, price: float) -> float:
    """One utility's annual cost for its duty (kW) in a period, ``price`` in
    $/y per kW. A segmented utility's is its segments' mean price."""
    return float(price) * max(float(duty), 0.0)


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
    for side, kind, axis, name_of in (
        ("hot", HeatExchangerKind.HOT_UTILITY, "hot_utilities", "source_stream"),
        ("cold", HeatExchangerKind.COLD_UTILITY, "cold_utilities", "sink_stream"),
    ):
        utilities = arrays.axis_maps[axis]
        # A segmented utility runs through its whole range, so each kW of it
        # costs its segments' mean price, which is what its parent holds.
        prices = values["hu_cost_period" if side == "hot" else "cu_cost_period"]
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
            for state in exchanger.period_states:
                duties[period_index[state.period_id], utilities[name]] += state.duty
        for n in range(len(period_index)):
            for u in range(len(utilities)):
                per_period[n] += utility_cost(duties[n, u], price=float(prices[n][u]))
    utility = weighted_mean(values["period_weights"], per_period)
    machines = priced_heat_pumps(
        network.heat_pumps, costing, _weights(arrays), _ambient(arrays), network
    )
    bought = sum(machine.operating_cost for machine in machines)
    bought += _electricity_cost(network.process_component_work, costing)
    return NetworkCosts(
        utility_cost=utility + bought,
        capital_cost=capital,
        heat_pump_capital_cost=sum(m.annual_capital_cost for m in machines),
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


def _weights(arrays: PreparedSolverArrays) -> dict[str, float]:
    """The weight of each period of the arrays' case by its id, in order."""
    return {
        str(period): float(arrays.arrays["period_weights"][n])
        for period, n in arrays.axis_maps["periods"].items()
    }


def _ambient(arrays: PreparedSolverArrays) -> tuple[AmbientRates, ...] | None:
    """What heat to outside air costs in each period of the arrays' case
    (``ambient_rates``), in their order."""
    return arrays.configuration.get("ambient_rates")


def _at_weights(
    machine: NetworkHeatPump, weights: Mapping[str, float] | None
) -> NetworkHeatPump:
    """``machine`` with the mean work and the COP of a year of ``weights``,
    the case's by period id in its order: each period at the weight of its
    id, or of its place where the case names its periods otherwise. One
    without its periods' work keeps the mean it records."""
    if weights is None or not machine.work_by_period:
        return machine
    listed = [float(weight) for weight in weights.values()]
    given = [listed[n] for n in _places(machine, weights)]
    total = sum(given)
    work, duty = (
        sum(weight / total * each for weight, each in zip(given, values, strict=True))
        for values in (machine.work_by_period, machine.duty_by_period)
    )
    return machine.model_copy(
        update={"work": work, "cop": duty / work if work else machine.cop}
    )


def priced_heat_pumps(
    heat_pumps: Iterable[NetworkHeatPump],
    costing: Any,
    weights: Mapping[str, float] | None = None,
    ambient: Sequence[AmbientRates] | None = None,
    network: HeatExchangerNetwork | None = None,
) -> tuple[NetworkHeatPump, ...]:
    """``heat_pumps`` with their electricity, rejected heat and annual capital
    restated at ``costing``: a stored machine keeps its work and its heat to
    air in each period and its installed capital, and costs what they cost at
    the settings of the call that reads it, over a year of its case's
    ``weights`` (``_at_weights``). Its heat to air costs what that case's
    ``ambient`` rates in each period (``ambient_rates``) make it beside the
    coolers of ``network``, the one it is on; without them, what it was
    recorded at."""
    machines = []
    heat_pumps = tuple(heat_pumps)
    rates = _booked_rates(heat_pumps, weights, ambient, network)
    for given in heat_pumps:
        machine = _at_weights(given, weights)
        electricity, annual_capital = _machine_costs(machine, costing)
        machines.append(
            machine.model_copy(
                update={
                    "electricity_cost": electricity,
                    "annual_capital_cost": annual_capital,
                    **_rejected_heat(machine, costing, weights, rates),
                }
            )
        )
    return tuple(machines)


def rejected_heat_on(
    network: HeatExchangerNetwork,
    heat_pumps: Sequence[NetworkHeatPump],
    costing: Any,
    weights: Mapping[str, float],
    ambient: Sequence[AmbientRates],
) -> tuple[NetworkHeatPump, ...]:
    """``heat_pumps`` with only their heat to air priced again, as
    ``priced_heat_pumps`` prices it on ``network``."""
    rates = _booked_rates(heat_pumps, weights, ambient, network)
    return tuple(
        machine.model_copy(update=_rejected_heat(machine, costing, weights, rates))
        for machine in heat_pumps
    )


def air_cost_beside(
    network: HeatExchangerNetwork,
    heat_pumps: Sequence[NetworkHeatPump],
    arrays: PreparedSolverArrays,
    costing: Any,
) -> float:
    """What the heat ``heat_pumps`` reject to air costs on ``network`` over
    what they record ($/y), at the case of ``arrays``."""
    if not any(machine.rejected_by_period for machine in heat_pumps):
        return 0.0
    priced = rejected_heat_on(
        network, heat_pumps, costing, _weights(arrays), _ambient(arrays)
    )
    return sum(
        after.rejected_heat_cost - before.rejected_heat_cost
        for after, before in zip(priced, heat_pumps, strict=True)
    )


def marginal_rates(
    network: HeatExchangerNetwork,
    heat_pumps: Sequence[NetworkHeatPump],
    weights: Mapping[str, float],
    ambient: Sequence[AmbientRates],
) -> tuple[tuple[float, float], ...]:
    """The price and emission factor of the last kW that ``heat_pumps`` reject
    to air on ``network`` in each period of ``ambient``."""
    return _booked_rates(
        heat_pumps, weights, ambient, network, rate=AmbientRates.marginal
    )


def _booked_rates(
    heat_pumps: Sequence[NetworkHeatPump],
    weights: Mapping[str, float] | None,
    ambient: Sequence[AmbientRates] | None,
    network: HeatExchangerNetwork | None,
    rate: Callable = AmbientRates.rate,
) -> tuple[tuple[float, float], ...]:
    """The price and emission factor of the heat ``heat_pumps`` reject to air
    in each period of ``ambient``, all of it together, in the room that
    ``network``'s own coolers leave under each ambient cooler's limit: the
    mean, or as ``rate`` has it."""
    if not ambient or not any(machine.rejected_by_period for machine in heat_pumps):
        return ()
    if weights is None and any(machine.period_ids for machine in heat_pumps):
        # No order of the case's periods to meet a machine's by.
        return ()
    heat = [0.0] * len(ambient)
    for machine in heat_pumps:
        places = _places(machine, weights) if machine.period_ids else [0]
        for n, rejected in zip(places, machine.rejected_by_period):
            heat[n] += rejected
    names = list(weights or ())
    coolers = [key for rates in ambient for key, *_rest in rates.coolers]
    carried: list[dict[str, float]] = [{} for _ in ambient]
    for exchanger in network.exchangers if network is not None else ():
        if exchanger.kind != HeatExchangerKind.COLD_UTILITY:
            continue
        # A hand-written network names its utility without the key's prefix.
        named = exchanger.sink_stream
        sink = next((key for key in coolers if key.endswith(f".{named}")), named)
        for n, state in enumerate(exchanger.period_states):
            period = str(state.period_id)
            duties = carried[names.index(period) if period in names else n]
            duties[sink] = duties.get(sink, 0.0) + float(state.duty)
    return tuple(map(rate, ambient, heat, carried))


def _rejected_heat(
    machine: NetworkHeatPump,
    costing: Any,
    weights: Mapping[str, float] | None,
    ambient: Sequence[tuple[float, float]] | None,
) -> dict:
    """What ``machine`` records on the heat it rejects to air, at ``costing``
    over a year of ``weights`` and at the ``ambient`` rates of their case;
    without them, at its own (``rejected_heat_terms``)."""
    heat = machine.rejected_by_period
    if not heat:
        return {}
    own = (machine.rejected_heat_price, machine.rejected_heat_emission_factor)
    if machine.period_ids and weights is None:
        # No shares of the year to take each period at: its recorded mean.
        mean = (machine.rejected_heat,)
        return rejected_heat_terms(mean, (1.0,), (own,), costing) | {
            "rejected_by_period": heat
        }
    shares = (1.0,)
    rates = tuple(ambient or ())
    if machine.period_ids:
        places = _places(machine, weights)
        given = [float(weight) for weight in weights.values()]
        shares = tuple(given[n] / sum(given) for n in places)
        rates = tuple(rates[n] for n in places) if rates else ()
    return {"rejected_heat": 0.0, "rejected_heat_cost": 0.0} | rejected_heat_terms(
        heat, shares, rates or (own,) * len(heat), costing
    )


def _places(machine: NetworkHeatPump, weights: Mapping[str, float]) -> list[int]:
    """The place in ``weights``, a case's by period id in its order, of each
    of ``machine``'s periods: that of its id, or its own where the case names
    its periods otherwise."""
    names = list(weights)
    if set(machine.period_ids) == set(names):
        return [names.index(period) for period in machine.period_ids]
    return list(range(len(names)))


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
    capital at the same costing, so the total is still the sum of its parts,
    and what the exchangers on its streams cost installed.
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
    network = network.model_copy(update={"exchangers": tuple(exchangers)})
    return network.model_copy(
        update={
            "heat_pumps": with_exchanger_capital(
                network,
                priced_heat_pumps(
                    network.heat_pumps,
                    costing,
                    _weights(arrays),
                    _ambient(arrays),
                    network,
                ),
                costing,
            ),
            "process_component_electricity_cost": _electricity_cost(
                network.process_component_work, costing
            ),
            "utility_cost": costs.utility_cost,
            "capital_cost": costs.capital_cost,
            "total_annual_cost": costs.total_annual_cost,
            "objective_value": costs.total_annual_cost,
        }
    )
