"""A descent from kink to kink, down to the design none of its moves betters."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.kink_search.descent import Descent
from OpenPinch.analysis.heat_pumps.kink_search.designs import Design, Unit
from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves
from OpenPinch.analysis.heat_pumps.kink_search.structures import CascadeStructures
from OpenPinch.analysis.heat_pumps.kink_search.ties import EvaporatorTies

from .helpers import _base_args
from .kink_search_helpers import stand_in_costs


def _descent(args, cost, *, sink_levels, source_levels) -> Descent:
    costs = stand_in_costs(args, source_share=1.5, cost=cost)
    moves = CascadeMoves(costs.machine, sink_levels, source_levels)
    return Descent(
        costs,
        EvaporatorTies(costs.machine, costs.limits),
        moves,
        CascadeStructures(moves, costs),
    )


def test_a_descent_reaches_the_cheapest_kinks_from_far_off():
    def cost(state):
        return (
            1000.0
            - state.Q_heat_base
            + 3.0 * abs(state.T_cond[0] - 90.0)
            + abs(state.T_cond[0] - state.dT_subcool[0] - 63.0)
            + 2.0 * abs(state.T_evap[0] - 55.0)
        )

    args = _base_args(n_cond=1, n_evap=1)
    descent = _descent(
        args, cost, sink_levels=[60.0, 90.0, 120.0], source_levels=[45.0, 55.0]
    )
    start = Design(units=(Unit(120.0, 120.0, 50.0),), evaporators=(45.0,), ihx=(0.0,))

    costed = [descent.costs.at(start), *descent.cycles(descent.costs.at(start))]

    assert [c for c, _ in costed] == sorted((c for c, _ in costed), reverse=True)
    _, best = costed[-1]
    assert best.units[0].level == pytest.approx(90.0)
    assert best.units[0].outlet == pytest.approx(63.0, abs=0.5)
    assert best.evaporators == pytest.approx((55.0,))
    assert best.units[0].heat == pytest.approx(160.0 / 1.5, rel=1e-5)
