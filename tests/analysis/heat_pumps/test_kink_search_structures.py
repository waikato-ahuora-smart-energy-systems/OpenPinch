"""A machine with one condenser more, or one less, than the design has."""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch.analysis.heat_pumps.kink_search.designs import Design, Unit
from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves
from OpenPinch.analysis.heat_pumps.kink_search.structures import CascadeStructures

from .helpers import _base_args
from .kink_search_helpers import stand_in_costs


def test_a_fixed_load_also_tries_a_condenser_that_needs_lower_evaporators():
    # A condenser at 70 degC has no 15 K lift over the evaporator at 60 degC,
    # which steps down for it; each unit then takes all it can reach.
    args = _base_args(n_cond=2, n_evap=1, min_stage_lift=15.0)
    costs = stand_in_costs(
        args,
        source_share=0.1,
        cost=lambda state: 1000.0 - state.Q_heat_base,
        every_kink=True,
    )
    moves = CascadeMoves(costs.machine, [70.0], [40.0])
    design = Design(units=(Unit(110.0, 50.0, 60.0),), evaporators=(60.0,), ihx=(0.0,))
    design = replace(design, ihx=(0.0, 0.0))

    tried = [d for _, d in CascadeStructures(moves, costs).around(design)]

    lowered = {
        round(d.evaporators[0], 3) for d in tried if 70.0 in {u.level for u in d.units}
    }
    assert lowered == {60.0, 54.979}
    # The upper unit covers the sink's step above the new one, which keeps
    # its subcooling or has none.
    covering = {
        tuple((unit.level, unit.outlet) for unit in d.units)
        for d in tried
        if d.evaporators == (60.0,)
    }
    assert {
        ((110.0, 70.5), (70.0, 70.0)),
        ((110.0, 70.5), (70.0, 50.0)),
        ((115.0, 70.5), (75.0, 70.0)),
        ((115.0, 70.5), (75.0, 50.0)),
    } <= covering
    assert any(
        [unit.heat for unit in d.units] == pytest.approx([80.0, 80.0]) for d in tried
    )


def test_a_condenser_is_dropped_and_an_evaporator_steps_down_for_a_new_one():
    # The lower of two evaporators goes to the source's next kink below it,
    # for the extra duty a new condenser asks of it.
    args = _base_args(n_cond=3, n_evap=2)
    costs = stand_in_costs(
        args, source_share=1.0, cost=lambda state: 1000.0 - state.Q_heat_base
    )
    moves = CascadeMoves(costs.machine, [90.0], [45.0, 55.0])
    design = Design(
        units=(Unit(110.0, 110.0, 40.0), Unit(100.0, 100.0, 20.0)),
        evaporators=(70.0, 60.0),
        cool_splits=(1.0,),
        ihx=(0.0,) * 4,
    )

    tried = CascadeStructures(moves, costs).around(design)

    levels = [tuple(unit.level for unit in d.units) for _, d in tried]
    assert levels[-2:] == [(100.0,), (110.0,)]
    third = [d.evaporators for (_, d), at in zip(tried, levels) if 90.0 in at]
    assert third == [(70.0, 60.0), (70.0, 60.0), (70.0, 55.0)]


def test_a_second_condenser_is_tried_on_each_free_kink_and_filled():
    args = _base_args(n_cond=2, n_evap=1)
    costs = stand_in_costs(
        args, source_share=1.0, cost=lambda state: 1000.0 - state.Q_heat_base
    )
    moves = CascadeMoves(costs.machine, [60.0, 90.0, 110.0], [40.0])
    design = Design(units=(Unit(110.0, 80.0, 60.0),), evaporators=(40.0,), ihx=(0.0,))

    tried = CascadeStructures(moves, costs).around(design)

    # On the free kinks, and halfway down the first one's subcooling; it
    # keeps the heat above a unit that would otherwise lie inside its range.
    levels = {tuple(unit.level for unit in d.units) for _, d in tried}
    assert {(110.0, 60.0), (110.0, 90.0), (110.0, 95.0)} <= levels
    shares = {
        d.units[1].level: (d.units[0].outlet, d.units[0].heat, d.units[1].outlet)
        for _, d in tried
        if d.units[0].heat == pytest.approx(60.0)
    }
    assert shares[60.0] == pytest.approx((80.0, 60.0, 60.0))
    assert shares[90.0] == pytest.approx((90.0, 60.0, 80.0))
    # With the first unit at 60 % of its duty, the second one takes the rest
    # of the 120 kW the sink holds below 90 degC.
    handed_over = {
        d.units[1].level: d.units[1].heat
        for _, d in tried
        if d.units[0].heat == pytest.approx(36.0)
    }
    assert handed_over[90.0] == pytest.approx(120.0 - 36.0, rel=1e-4)
