"""What a design does so that a refrigerator keeps its machine.

A refrigerator gives its condensers' heat to the case's cooling water where no
process stream can take it, which no heat pump does.
"""

from __future__ import annotations

import warnings

import numpy as np

from ...analysis.heat_exchanger_networks.coolers_in_a_row import with_coolers_joined
from ...analysis.heat_exchanger_networks.costing import priced_network
from ...analysis.heat_exchanger_networks.errors import WorkflowContractError
from ...analysis.heat_exchanger_networks.results.selection import select_network
from ...analysis.heat_exchanger_networks.solver.arrays import (
    nominal_approach_temperature,
    problem_to_solver_arrays,
)
from ...contracts.hpr import HPRTargetingError
from .._problem.arguments import temporary_zone_configuration
from .._problem.input.validation import InputValidationError
from .heat_pump_design import (
    HEAT_PUMP_TRIM,
    _scaled,
    _trimmed,
    capped_heat_pump_streams,
)
from .heat_pump_free import _configuration, within_exchanger_cap

__all__ = ["designed_off_the_water", "join_coolers", "with_the_rest"]


def designed_off_the_water(designed, run, off_the_water, arguments):
    """The ``(run, view)`` pairs of ``designed(run)`` and, where none of their
    networks is within the exchanger cap (``within_exchanger_cap``), those of
    the machine ``off_the_water()`` targets that are.

    A refrigerator that may give heat to cooling water is larger than one that
    may not, and its condensers can need one exchanger more, for the water, or
    its evaporators so little cooling left elsewhere that no network serves it.
    With no network of either, ``designed(run)``'s own error is raised.
    """
    try:
        pairs, failed = designed(run), None
    except WorkflowContractError as error:
        pairs, failed = [], error
    if any(within_exchanger_cap(*pair, arguments) for pair in pairs):
        return pairs
    try:
        kept = [
            pair
            for pair in designed(off_the_water())
            if within_exchanger_cap(*pair, arguments)
        ]
    except (HPRTargetingError, WorkflowContractError, InputValidationError):
        kept = []
    if kept:
        smaller = kept[0][0].record
        warnings.warn(
            f"No network of refrigerator {run.record.machine}, "
            f"{run.record.evaporator_duty:,.4g} kW, is within "
            "HENS_HEAT_PUMP_STREAM_EXCHANGERS on each of its streams, so it is "
            f"designed at {smaller.evaporator_duty:,.4g} kW, with a condenser that "
            "gives no heat to cooling water.",
            UserWarning,
            stacklevel=2,
        )
    elif failed is not None:
        raise failed
    return [*pairs, *kept]


def with_the_rest(run, multiplier, least=0.0, options=None):
    """``run`` with its refrigerator larger by the cooling it leaves, where that
    is less than ``HEAT_PUMP_TRIM`` of what it takes, and by the share ``least``
    of its size at least, or ``None``.

    A search ends a hair short of the whole of the cooling, 57 mW of 600 kW in
    one case, which no cooler can take. The machine grows as a whole, so its
    condensers' heat stays its evaporators' and its work's.
    """
    machine = run.record.machine

    def bought(evaporators):
        """The hot and the cold utility beside the ``evaporators`` alone."""
        source = evaporators.case.to_problem_json()
        source["streams"] = [
            stream
            for stream in source["streams"]
            if (mark := stream.get("heat_pump") or {}).get("machine") != machine
            or mark.get("role") == "evaporator"
        ]
        case = type(run.case)(source, project_name=run.case.project_name)
        scaled = _scaled(case, multiplier)
        targets = [
            scaled.target.direct_heat_integration(period_id=period, options=options)
            for period in scaled.period_ids
        ]
        return (
            np.array([float(target.hot_utility_target) for target in targets]),
            np.array([float(target.cold_utility_target) for target in targets]),
        )

    hot, cold = bought(run)
    more_hot, less_cold = bought(_trimmed(run, 1.0 + HEAT_PUMP_TRIM))
    # What the larger evaporators take of the cooling left, over what they took
    # more, in each period. All of it is no trace: more is left than they were
    # let take.
    taken = cold - less_cold
    asked = taken + more_hot - hot
    share = np.divide(taken, asked, out=np.zeros_like(asked), where=asked > 0.0)
    left = (share > 1e-6) & (share < 1.0 - 1e-3)
    growth = np.where(left, np.maximum(HEAT_PUMP_TRIM * share, least), 0.0)
    return _trimmed(run, 1.0 + growth) if left.any() else None


def join_coolers(run, view, arguments) -> None:
    """Make one cooler of each row of them on one utility on ``run``'s
    condensers in ``view``'s networks (``with_coolers_joined``), price those
    networks as the design with ``arguments`` does, and select its cheapest
    again."""
    condensers = capped_heat_pump_streams(run.case)
    root = run.case._require_prepared_root_zone()
    outcomes = []
    with temporary_zone_configuration(root, _configuration(run.case, arguments)):
        arrays = problem_to_solver_arrays(
            run.case, nominal_approach_temperature(root.config, 1.0)
        )
        for outcome in view.result.ranked_networks:
            network = outcome.network
            if network is not None:
                joined = with_coolers_joined(network, condensers)
                if len(joined.exchangers) < len(network.exchangers):
                    network = priced_network(joined, arrays, root.config.costing)
                    outcome = outcome.model_copy(
                        update={
                            "network": network,
                            "objective_value": network.total_annual_cost,
                        }
                    )
            outcomes.append(outcome)
    view.result.ranked_networks = tuple(outcomes)
    select_network(view.result)
