"""The designs a kink search descends from: units and evaporators on kinks."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves
from OpenPinch.analysis.heat_pumps.kink_search.starts import CascadeStarts
from OpenPinch.contracts.hpr import HPRSearchBudget

from .helpers import _base_args
from .kink_search_helpers import stand_in_costs


def _starts(args, cost, *, sink_levels, source_levels) -> CascadeStarts:
    costs = stand_in_costs(args, source_share=1.5, cost=cost)
    return CascadeStarts(CascadeMoves(costs.machine, sink_levels, source_levels), costs)


def test_two_units_start_on_kinks_or_one_shortest_lift_apart():
    def cost(state):
        # Cheapest with a ladder: 105 degC and one lift, 15.021 K, below it.
        upper, lower = state.T_cond
        return 1000.0 + 2.0 * abs(upper - 105.0) + abs(upper - lower - 15.021)

    args = _base_args(n_cond=2, n_evap=1, min_stage_lift=15.0)
    starts = _starts(args, cost, sink_levels=[50.0, 85.0, 105.0], source_levels=[45.0])

    found = starts.two_units(starts.one_unit())

    levels = [[unit.level for unit in d.units] for _, d in found]
    assert levels[0] == pytest.approx([105.0, 89.979])
    ladder = found[0][1]
    # The upper unit is subcooled to the lower one's level, and that one to
    # the coldest kink.
    assert [unit.outlet for unit in ladder.units] == pytest.approx([89.989, 50.0])
    assert [105.0, 85.0] not in levels  # within 8 K of the ladder
    assert [105.0, 50.0] in levels
    assert len(found) <= 6


def test_a_small_budget_costs_a_third_of_it_on_starts_spread_over_the_kinks():
    # Every kink in turn left a bounded search at the coldest ones: a
    # refrigerator on chocolate_factory found no design in 800 evaluations.
    args = _base_args(
        n_cond=1, n_evap=1, search_budget=HPRSearchBudget(maximum_evaluations=30)
    )
    sink_levels = [56.0 + 2.0 * k for k in range(30)]
    starts = _starts(
        args,
        lambda state: 1000.0 - state.T_cond[-1],
        sink_levels=sink_levels,
        source_levels=[45.0],
    )

    found = starts.one_unit()

    assert starts.costs.evaluations == 10
    assert found[0][1].units[0].level > 100.0


def test_one_unit_starts_on_every_pair_of_kinks_cheapest_first():
    def cost(state):
        return 1000.0 + abs(state.T_cond[-1] - 90.0) + 0.1 * state.T_evap[0]

    args = _base_args(n_cond=2, n_evap=1)
    starts = _starts(
        args, cost, sink_levels=[50.0, 90.0, 94.0], source_levels=[45.0, 70.0]
    )

    found = starts.one_unit()

    # The one at 94 degC lies within 8 K of a cheaper one, and a lift under
    # 5 K is not tried: 50 degC over 70 or 45 degC but the latter's 5 K is.
    designs = [(d.units[0].level, d.evaporators[0]) for _, d in found]
    assert designs == [(90.0, 45.0), (90.0, 70.0), (50.0, 45.0)]
    assert [c for c, _ in found] == pytest.approx([1004.5, 1007.0, 1044.5])
