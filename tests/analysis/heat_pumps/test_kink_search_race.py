"""Descents raced against each other, the best of them refined."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.kink_search.descent import Descent
from OpenPinch.analysis.heat_pumps.kink_search.designs import Design, Unit
from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves
from OpenPinch.analysis.heat_pumps.kink_search.race import Race
from OpenPinch.analysis.heat_pumps.kink_search.refinement import Refinement
from OpenPinch.analysis.heat_pumps.kink_search.structures import CascadeStructures
from OpenPinch.analysis.heat_pumps.kink_search.ties import EvaporatorTies

from .helpers import _base_args
from .kink_search_helpers import stand_in_costs


def test_a_race_finds_the_lower_of_two_basins_and_its_vector():
    def cost(state):
        level, evaporator = state.T_cond[0], state.T_evap[0]
        near = 1000.0 + 0.5 * (level - 70.0) ** 2
        far = 900.0 + 0.5 * (level - 123.0) ** 2
        return min(near, far) + 0.1 * (evaporator - 57.0) ** 2

    args = _base_args(n_cond=1, n_evap=1)
    costs = stand_in_costs(args, source_share=1.5, cost=cost)
    ties = EvaporatorTies(costs.machine, costs.limits)
    moves = CascadeMoves(costs.machine, [70.0, 120.0], [45.0, 55.0])
    race = Race(
        Descent(costs, ties, moves, CascadeStructures(moves, costs)),
        Refinement(costs, ties, moves),
    )
    starts = [
        costs.at(Design((Unit(level, level, 50.0),), evaporators=(45.0,), ihx=(0.0,)))
        for level in (70.0, 118.0)
    ]

    found, best = race.run(starts)

    assert found == pytest.approx(900.0, abs=0.01)
    assert best.units[0].level == pytest.approx(123.0, abs=0.2)
    known, x = costs.cheapest
    assert known <= found
    np.testing.assert_allclose(
        costs.machine.vector(best)[costs.machine.layout.cond_slice],
        x[costs.machine.layout.cond_slice],
        atol=1e-9,
    )
