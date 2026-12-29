"""The cost a heat pump adds to a network designed around its streams."""

from __future__ import annotations

from collections.abc import Sequence

from ...domain.heat_exchanger_network import HeatExchangerNetwork, NetworkHeatPump
from ..economics import compute_capital_recovery_factor, effective_electricity_price


def network_with_heat_pumps(
    network: HeatExchangerNetwork, heat_pumps: Sequence[NetworkHeatPump]
) -> HeatExchangerNetwork:
    """``network`` with ``heat_pumps`` recorded on it and their annual cost
    (electricity and annualised capital) in its total.

    The utility cost includes the machines' electricity, a purchased
    utility as a retrofit's designs count it; the capital cost stays the
    network's own exchangers'.
    """
    machines = tuple(heat_pumps)
    added = sum(machine.annual_cost for machine in machines)
    electricity = sum(machine.electricity_cost for machine in machines)
    total = network.total_annual_cost
    if total is not None:
        total += added
    utility = network.utility_cost
    if utility is not None:
        utility += electricity
    metrics = dict(network.summary_metrics)
    site = metrics.get("site_total_annual_cost")
    if site is not None:
        # A site network ranks by its site cost: the machine is in it too.
        metrics["site_total_annual_cost"] = float(site) + added
    return network.model_copy(
        update={
            "heat_pumps": machines,
            "objective_value": _objective_with(network, added),
            "total_annual_cost": total,
            "utility_cost": utility,
            "summary_metrics": metrics,
        }
    )


def _objective_with(network: HeatExchangerNetwork, added: float) -> float | None:
    """``network``'s objective once ``added`` ($/y) is in its total: the new
    total where the objective is the total, as a designed network's is, and
    otherwise the figure a model solved for, as it was."""
    objective = network.objective_value
    if objective is None or objective != network.total_annual_cost:
        return objective
    return objective + added


def network_with_component_electricity(
    network: HeatExchangerNetwork, *, work: float, electricity_cost: float
) -> HeatExchangerNetwork:
    """``network`` with its process components' ``work`` (kW) recorded and
    their ``electricity_cost`` ($/y) in its utility cost and total.

    It replaces what the network records already, so a call with 0 and 0
    takes the electricity out. The compressor's own capital is in no cost.
    """
    added = electricity_cost - network.process_component_electricity_cost
    metrics = dict(network.summary_metrics)
    site = metrics.get("site_total_annual_cost")
    if site is not None:
        metrics["site_total_annual_cost"] = float(site) + added
    costs = {
        name: value + added
        for name in ("utility_cost", "total_annual_cost")
        if (value := getattr(network, name)) is not None
    }
    return network.model_copy(
        update={
            **costs,
            "objective_value": _objective_with(network, added),
            "summary_metrics": metrics,
            "process_component_work": work,
            "process_component_electricity_cost": electricity_cost,
        }
    )


def heat_pump_record(
    target,
    *,
    machine: str,
    costing,
    cost_per_kw: float,
    period_weights=None,
    refrigeration: bool = False,
) -> NetworkHeatPump:
    """A heat pump target as the machine a network records.

    Electricity is the target's work at ``COSTING_HPR_ELE_PRICE`` over
    ``COSTING_ANNUAL_OP_TIME``. Capital is the target's own machine capital
    without its process and air exchangers
    (``hpr_machine_internal_capital_costs``: compressors, motors, cascade
    exchangers and IHXs; a Carnot machine's motor), a shared design's at
    the machine installed for every period; a target that prices no
    machine (Carnot under "auto" or "operating_cost") costs ``cost_per_kw``
    ($ per kW of condenser capacity). It is annualised at the capital
    recovery factor of ``COSTING_DISCOUNT_RATE`` and
    ``COSTING_SERVICE_LIFE``. The condenser and evaporator are exchangers
    of the network, priced there. A refrigerator's COP (``refrigeration``)
    is its cooling over its work, over several periods too.
    """
    work = float(target.hpr_work)
    condenser = _duty(target.hpr_hot_streams)
    evaporator = _duty(target.hpr_cold_streams)
    cop = float(target.hpr_cop)
    details = getattr(target, "hpr_details", None)
    internal = tuple(getattr(details, "hpr_machine_internal_capital_costs", None) or ())
    outputs = getattr(details, "period_outputs", None)
    periods: dict[str, tuple] = {}
    if period_weights and outputs:
        # A shared design over several periods: the target's own fields
        # hold one period, its period outputs every one.
        total = float(sum(period_weights.values()))
        share = {period: weight / total for period, weight in period_weights.items()}
        # A period the machine is off in (an off season, a load too small
        # to run for) has no output, or one without streams: it draws no
        # work and gives no heat, and keeps its share of the year.
        running = {
            p: outputs[p]
            for p in share
            if p in outputs and _duty(outputs[p]["hpr_hot_streams"]) > 0.0
        }
        delivered = {
            p: _duty(output["hpr_hot_streams"]) for p, output in running.items()
        }
        # What its COP counts: a refrigerator's cooling, else its heat.
        useful = {
            p: _duty(output["hpr_cold_streams"]) if refrigeration else delivered[p]
            for p, output in running.items()
        }
        periods = {
            "period_ids": tuple(share),
            "work_by_period": tuple(
                float(running[p]["w_net"]) if p in running else 0.0 for p in share
            ),
            "duty_by_period": tuple(useful.get(p, 0.0) for p in share),
        }
        work = sum(share[p] * float(output["w_net"]) for p, output in running.items())
        cop = sum(share[p] * useful[p] for p in running) / work if work else cop
        condenser = max(delivered.values(), default=0.0)
        evaporator = max(
            (_duty(output["hpr_cold_streams"]) for output in running.values()),
            default=0.0,
        )
        # A shared design's period outputs carry the installed machine's
        # internal capital, each component at its peak (Codex review of
        # #804); the largest guards an output that does not.
        each = [internal] + [
            tuple(output.get("hpr_machine_internal_capital_costs") or ())
            for output in running.values()
        ]
        internal = tuple(
            max(float(costs[n]) for costs in each if n < len(costs))
            for n in range(max(map(len, each)))
        )
    # A target that prices its machine is recorded at that capital (decision
    # 3 of 2026-12-15); one that does not (Carnot under "auto") at the flat
    # $/kW of condenser capacity.
    capital = (
        sum(float(cost) for cost in internal)
        if internal
        else float(cost_per_kw) * condenser
    )
    return NetworkHeatPump(
        machine=machine,
        cycle=str(target.hpr_cycle),
        condenser_duty=condenser,
        evaporator_duty=evaporator,
        work=work,
        cop=cop,
        electricity_cost=(
            work
            * effective_electricity_price(costing)
            * float(costing.annual_op_time)
            / 1e3
        ),
        capital_cost=capital,
        annual_capital_cost=capital
        * compute_capital_recovery_factor(costing.discount_rate, costing.service_life),
        load_fraction=_load_fraction(getattr(target, "hpr_load", None)),
        **periods,
    )


def _load_fraction(load) -> float | None:
    """The share of the available heat pump load a target's summary says it
    achieved, or None without a summary or an available load.

    The achieved share, not the selected one: a search can stop short of
    the load it was asked for, and the record names the machine built.
    """
    if load is None or not float(load.available) > 0.0:
        return None
    return float(load.achieved) / float(load.available)


def _duty(streams) -> float:
    """The summed duty (kW) of a target's condenser or evaporator streams."""
    return float(sum(float(stream.heat_flow.value) for _key, stream in streams.items()))


__all__ = ["heat_pump_record", "network_with_heat_pumps"]
