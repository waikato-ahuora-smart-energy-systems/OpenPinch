"""The kink search of refrigerators: the duty is on the evaporators, and each
condenser but the top one takes a share of the sink."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.costs import KinkCosts
from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    Design,
    RefrigeratorMachine,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.kink_search.moves import Reach
from OpenPinch.analysis.heat_pumps.kink_search.refinement import Refinement
from OpenPinch.analysis.heat_pumps.kink_search.refrigerator import (
    RefrigeratorMoves,
    RefrigeratorStarts,
    RefrigeratorStructures,
)
from OpenPinch.analysis.heat_pumps.kink_search.ties import EvaporatorTies
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)

from .helpers import _base_args


def _moves(sink_levels=(60.0, 90.0), source_levels=(45.0, 70.0)) -> RefrigeratorMoves:
    args = _base_args(n_cond=2, n_evap=2, is_heat_pumping=False, min_stage_lift=15.0)
    machine = RefrigeratorMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    return RefrigeratorMoves(machine, sink_levels, source_levels)


_DESIGN = Design(
    units=(Unit(110.0, 110.0, 0.0), Unit(80.0, 78.0, 0.4)),
    evaporators=(60.0, 45.0),
    cool_splits=(1.0, 0.0),
    ihx=(0.0, 0.0, 0.0),
)


def _costs(moves: RefrigeratorMoves, cost, load: float | None = None) -> KinkCosts:
    """A machine that cools 90 % of what it rejects, costed by ``cost``."""
    args = moves.machine.args

    def state_of(x):
        return _parse_cascade_hp_state_variables(x, args)

    def streams_of(x):
        duty = 100.0 * float(np.sum(state_of(x).x_cool_split))
        streams = LinearSegments()
        streams.add_profile(
            profile=[[duty / 0.9, 90.0], [0.0, 89.9]], is_hot_stream=True
        )
        streams.add_profile(profile=[[0.0, 45.0], [duty, 45.1]], is_hot_stream=False)
        return streams

    return KinkCosts(
        moves.machine,
        DutyLimits(args, streams_of),
        lambda x: cost(state_of(x)),
        every_kink=True,
        load=load,
    )


def test_a_refrigerator_is_costed_at_the_duty_that_just_serves_its_load():
    # 152 kW lie above 45 degC, of which air takes all but a 120 kW load. A
    # duty the least short of it leaves cooling unserved, which is refused.
    # chocolate_factory's refrigerator took 0.03 % too much.
    def cost(state):
        duty = 100.0 * float(np.sum(state.x_cool_split))
        return duty if duty >= 120.0 else 1e6

    design = replace(_DESIGN, cool_splits=(0.7, 0.7))

    cheapest, _ = _costs(_moves(), cost, load=120.0).at(design)

    assert cheapest == pytest.approx(120.0, rel=1e-5)


def test_a_refrigerator_is_refined_in_levels_subcooling_and_shares():
    def cost(state):
        return (
            1000.0
            + 0.2 * (state.T_cond[0] - 107.0) ** 2
            + 0.2 * (state.T_evap[0] - 57.0) ** 2
            + 50.0 * (float(state.x_heat_split[0]) - 0.5) ** 2
        )

    moves = _moves()
    costs = _costs(moves, cost)
    coordinates = moves.coordinates()
    refinement = Refinement(costs, EvaporatorTies(costs.machine, costs.limits), moves)

    z = coordinates.of(_DESIGN)
    found, best = refinement.trust_region(costs.at(_DESIGN), budget=200)

    assert list(z) == [110.0, 0.0, 80.0, 2.0, 4.0, 60.0, 10.0, 45.0, 0.0]
    assert coordinates.design(z, _DESIGN) == _DESIGN
    # Only levels have kinks: those of the profiles.
    assert [len(kinks) for kinks in coordinates.kinks(_DESIGN)] == [2, 0, 2, 0, 0] + [
        2,
        0,
        2,
        0,
    ]
    assert found == pytest.approx(1000.0, abs=0.05)
    assert best.units[0].level == pytest.approx(107.0, abs=0.5)


def test_a_refrigerator_starts_on_kinks_with_one_evaporator_at_work_or_two():
    moves = _moves(sink_levels=[100.0], source_levels=[42.0, 70.0])
    costs = _costs(moves, lambda state: 1000.0 - float(np.sum(state.x_cool_split)))

    started = {
        (d.evaporators, d.cool_splits, d.units[1].level)
        for d in RefrigeratorStarts(moves, costs).singles()
    }

    # The top condenser on the sink's kink, the lower one halfway down to the
    # evaporator or the shortest lift below it, without a share.
    assert started == {
        ((70.0, 70.0 - 15.02), (1.0, 0.0), 85.0),
        ((70.0, 70.0 - 15.02), (1.0, 0.0), 100.0 - 15.02),
        ((70.0, 42.0), (1.0, 1.0), 85.0),
        ((70.0, 42.0), (1.0, 1.0), 100.0 - 15.02),
        ((42.0, 40.0), (1.0, 0.0), 71.0),
        ((42.0, 40.0), (1.0, 0.0), 100.0 - 15.02),
    }


def test_a_stage_moves_to_every_kink_with_all_of_its_duty_or_none():
    moves = _moves(sink_levels=[90.0], source_levels=[50.0])
    costs = _costs(moves, lambda state: 1000.0 - float(np.sum(state.x_cool_split)))

    (tried,) = RefrigeratorStructures(moves, costs).rounds(_DESIGN)

    assert len(tried) == 2 * 2 + 3 * 2
    # Either evaporator on the source's kink, hottest first.
    assert [d.evaporators for _, d in tried[:4]] == [(50.0, 45.0)] * 2 + [
        (60.0, 50.0)
    ] * 2
    # The lower condenser on the sink's kink, one lift over the evaporator or
    # one below the top condenser, without subcooling.
    lower = [(d.units[1].level, d.units[1].outlet) for _, d in tried[4:]]
    assert sorted({level for level, _ in lower}) == pytest.approx([75.02, 90.0, 94.98])
    assert all(level == outlet for level, outlet in lower)
    assert all(d.units[0].heat == 0.0 for _, d in tried)


def test_outlets_shares_and_levels_together():
    moves = _moves()
    reach = Reach()

    outlets = [d.units[1].outlet for d in moves.outlets(_DESIGN, 1, reach)]
    together = [
        ([u.level for u in d.units], d.evaporators)
        for d in moves.together(_DESIGN, reach)
    ]
    shares = {
        (move.__name__, i): [
            d.cool_splits[i] if move.__name__ == "source_shares" else d.units[i].heat
            for d in move(_DESIGN, i, reach)
        ]
        for move, i in moves.duty_moves(_DESIGN)
    }

    assert outlets == [45.0, 60.0, 70.0, 72.0, 75.0, 76.0, 80.0]
    # The whole machine, its lower condensers, all condensers, and the
    # coldest condenser with the evaporator over it.
    assert together[-4:] == [
        ([116.0, 86.0], (66.0, 51.0)),
        ([110.0, 86.0], (60.0, 45.0)),
        ([116.0, 86.0], (60.0, 45.0)),
        ([110.0, 86.0], (66.0, 45.0)),
    ]
    assert len(together) == 16
    assert shares == {
        ("source_shares", 0): [0.0, 0.5, 0.8, 0.95],
        ("source_shares", 1): [0.5, 1.0],
        ("sink_shares", 1): pytest.approx([0.0, 0.32, 0.38, 0.42, 0.5, 1.0]),
    }
    assert [i for _, i in moves.control_names(_DESIGN)] == [0, 1, 2]
    assert len(moves.controls(_DESIGN, ("ihx", 1))) == 3


def test_the_lower_stages_follow_the_top_condenser_and_the_upper_evaporator():
    moves = _moves()
    still = Reach(on_kinks=False)

    condensers = [
        [(u.level, u.outlet) for u in d.units]
        for d in moves.condensers(_DESIGN, 0, still)
    ]
    evaporators = [d.evaporators for d in moves.evaporators(_DESIGN, 0, still)]

    # The top one alone, then with the lower one still 40 % of the way from
    # the evaporator to it.
    assert condensers[:2] == [
        [(104.0, 104.0), (80.0, 78.0)],
        [(104.0, 104.0), (pytest.approx(77.6), pytest.approx(75.6))],
    ]
    # An evaporator without duty stays the shortest lift below.
    assert evaporators == [
        (54.0, 40.0),
        (58.0, pytest.approx(42.98)),
        (62.0, 45.0),
        (66.0, 45.0),
    ]
