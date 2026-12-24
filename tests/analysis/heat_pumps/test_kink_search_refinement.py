"""The last moves of a kink search: off the kinks, to the lowest point nearby."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.kink_search.designs import Design, Unit
from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves
from OpenPinch.analysis.heat_pumps.kink_search.refinement import Refinement
from OpenPinch.analysis.heat_pumps.kink_search.ties import EvaporatorTies

from .helpers import _base_args
from .kink_search_helpers import stand_in_costs


def _bowl(state) -> float:
    """Least at 93, 71 and 57 degC, which no kink marks."""
    level, evaporator = state.T_cond[0], state.T_evap[0]
    outlet = level - state.dT_subcool[0]
    return (
        1000.0
        + 0.2 * (level - 93.0) ** 2
        + 0.1 * (outlet - 71.0) ** 2
        + 0.3 * (evaporator - 57.0) ** 2
        + 0.1 * (level - 93.0) * (evaporator - 57.0)
    )


def _refinement(cost=_bowl) -> Refinement:
    args = _base_args(n_cond=1, n_evap=1)
    costs = stand_in_costs(args, source_share=1.5, cost=cost)
    moves = CascadeMoves(costs.machine, [60.0, 90.0], [45.0, 55.0])
    return Refinement(costs, EvaporatorTies(costs.machine, costs.limits), moves)


_START = Design(units=(Unit(90.0, 75.0, 50.0),), evaporators=(60.0,), ihx=(0.0,))


def test_a_trust_region_goes_to_the_lowest_point_between_the_kinks():
    refinement = _refinement()

    cost, best = refinement.trust_region(refinement.costs.at(_START), budget=200)

    assert cost == pytest.approx(1000.0, abs=1e-2)
    assert best.units[0].level == pytest.approx(93.0, abs=0.25)
    assert best.units[0].outlet == pytest.approx(71.0, abs=0.25)
    assert best.evaporators[0] == pytest.approx(57.0, abs=0.25)


def test_a_simplex_never_returns_a_dearer_design_than_it_started_from():
    refinement = _refinement()
    start = refinement.costs.at(_START)

    cost, best = refinement.simplex(start, budget=150, size=0.5)

    assert cost == pytest.approx(1000.0, abs=1e-2)
    assert best.units[0].level == pytest.approx(93.0, abs=0.25)
    assert refinement.simplex((cost, best), budget=5, size=8.0) == (cost, best)
