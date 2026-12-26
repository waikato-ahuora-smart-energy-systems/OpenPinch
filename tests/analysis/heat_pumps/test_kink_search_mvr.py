"""The kink search of parallel units that feed MVR stages: what differs from a
cascade's, as each unit has its own evaporator."""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.costs import KinkCosts
from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    Design,
    MvrMachine,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.kink_search.moves import Reach
from OpenPinch.analysis.heat_pumps.kink_search.mvr import (
    MvrMoves,
    MvrStarts,
    MvrStructures,
)
from OpenPinch.analysis.heat_pumps.kink_search.search import KinkSearch
from OpenPinch.analysis.heat_pumps.targeting.vapour_compression_mvr import (
    _parse_vc_mvr_state_variables,
    _vc_mvr_layout,
    _vc_mvr_stages,
)

from .helpers import _base_args


def _mvr_moves(**counts) -> MvrMoves:
    args = _base_args(n_mvr=1, min_stage_lift=15.0, **counts)
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    return MvrMoves(machine, sink_levels=[60.0, 90.0], source_levels=[45.0, 70.0])


_DESIGN = Design(
    units=(Unit(100.0, 100.0, 50.0, 60.0), Unit(80.0, 80.0, 20.0, 50.0)),
    ihx=(0.0, 0.0),
    mvr=(0.0, 0.3),
    mvr_subcool=(0.0,),
)


def _streams(x, args) -> LinearSegments:
    """Units that take 80 % of their duty at 40 degC."""
    duty = _parse_vc_mvr_state_variables(x, args).Q_heat_base
    streams = LinearSegments()
    streams.add_profile(profile=[[duty, 90.0], [0.0, 89.9]], is_hot_stream=True)
    streams.add_profile(profile=[[0.0, 40.0], [0.8 * duty, 40.1]], is_hot_stream=False)
    return streams


def _mvr_costs(args, cost) -> KinkCosts:
    """The units of ``_streams``, costed by ``cost``."""
    return KinkCosts(
        MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables),
        DutyLimits(args, lambda x: _streams(x, args)),
        lambda x: cost(_parse_vc_mvr_state_variables(x, args)),
    )


def test_mvr_starts_feed_the_stages_from_a_working_unit_and_from_an_idle_one():
    args = _base_args(n_cond=2, n_evap=2, n_mvr=1, min_stage_lift=15.0)

    def cost(state):
        return 1000.0 - state.Q_heat_base - 0.1 * state.T_evap.max()

    costs = _mvr_costs(args, cost)
    moves = MvrMoves(costs.machine, sink_levels=[65.0, 90.0], source_levels=[45.0])
    starts = MvrStarts(moves, costs)

    one = starts.one_unit()
    two = starts.two_units(one)

    # Fed by the working unit, by an idle one above it, and with the whole
    # share of the source. All cost the same here but for the duty.
    placed = {
        (d.units[0].level, d.units[0].evaporator, d.idle_above, d.mvr) for _, d in one
    }
    assert placed <= {
        (level, 45.0, idle, (share, 0.3))
        for level in (65.0, 90.0)
        for idle, share in ((0, 0.0), (1, 0.0), (0, 1.0))
    }
    assert {level for level, *_ in placed} == {65.0, 90.0}
    assert [[(u.level, u.evaporator) for u in d.units] for _, d in two] == [
        [(90.0, 45.0), (65.0, 45.0)]
    ]
    assert two[0][1].mvr_subcool == (0.0,)


def test_a_unit_is_added_split_or_dropped_and_the_mvr_stages_change_unit():
    args = _base_args(n_cond=2, n_evap=2, n_mvr=1, min_stage_lift=15.0)
    costs = _mvr_costs(args, lambda state: 1000.0 - state.Q_heat_base)
    moves = MvrMoves(costs.machine, sink_levels=[90.0], source_levels=[45.0, 88.0])
    structures = MvrStructures(moves, costs)
    one = replace(_DESIGN, units=(Unit(110.0, 80.0, 50.0, 60.0),))

    kinds, others = structures.rounds(one)

    # The stages fed by the unit or by an idle one above it, and by all of
    # their share of the source or none of it.
    assert [(d.idle_above, d.mvr[0]) for _, d in kinds] == [(1, 0.0), (0, 1.0)]
    # A new unit on each pair of kinks 10 K apart, the evaporators in the
    # order of the condensers; then the unit in two, 12 K apart or halfway
    # down its subcooling.
    pairs = [[(u.level, u.outlet, u.evaporator) for u in d.units] for _, d in others]
    assert pairs[:2] == [[(110.0, 80.0, 60.0), (90.0, 90.0, 45.0)]] * 2
    assert pairs[2:] == [
        [(122.0, 80.0, 60.0), (110.0, 80.0, 60.0)],
        [(110.0, 80.0, 60.0), (98.0, 80.0, 60.0)],
        [(110.0, 80.0, 60.0), (95.0, 80.0, 60.0)],
    ]
    dropped = structures.rounds(_DESIGN)[1]
    assert [d.units[0].level for _, d in dropped] == [80.0, 100.0]


def test_a_unit_moves_with_its_own_evaporator():
    moves = _mvr_moves(n_cond=2, n_evap=2)
    still = Reach(step=0.5, on_kinks=True)

    levels = [d.units[1].level for d in moves.condensers(_DESIGN, 1, still)]
    evaporators = [d.units[1].evaporator for d in moves.evaporators(_DESIGN, 1, still)]
    together = [
        [(unit.level, unit.evaporator) for unit in d.units]
        for d in moves.together(_DESIGN, Reach(on_kinks=False))
    ]

    # Kinks of the profiles and the shortest lift from its own other level.
    assert levels == [60.0, 65.02, 77.0, 79.0, 81.0, 83.0, 90.0]
    assert evaporators == [45.0, 47.0, 49.0, 51.0, 53.0, 64.98, 70.0]
    assert together[:2] == [
        [(94.0, 54.0), (80.0, 50.0)],
        [(100.0, 60.0), (74.0, 44.0)],
    ]
    assert len(together) == 8
    # Each unit's evaporator follows its condenser before the next unit moves.
    assert [(move.__name__, i) for move, i in moves.level_moves(_DESIGN)] == [
        ("condensers", 0),
        ("evaporators", 0),
        ("condensers", 1),
        ("evaporators", 1),
    ]
    # Idle MVR stages start with a share of the vapour and a lift together.
    started = moves.controls(_DESIGN, moves.control_names(_DESIGN)[-1])
    assert [d.mvr for d in started][:4] == [(0.05, 0.2), (0.05, 0.4)] + [
        (0.05, 0.8),
        (0.3, 0.2),
    ]
    assert len(started) == 9


def test_a_machine_that_leaves_its_mvr_stages_idle_is_raced_on_its_own():
    args = _base_args(n_cond=1, n_evap=1, n_mvr=1, min_stage_lift=15.0)

    def objective(x, args, **_kwargs):
        state = _parse_vc_mvr_state_variables(x, args)
        level, evaporator = state.T_cond[-1], state.T_evap[-1]
        # Working stages cost much the same at any level. Idle ones cost more
        # at every start, and half as much at a level that is no kink.
        cost = 1000.0 + 0.1 * abs(level - 120.0) + 0.1 * abs(evaporator - 40.0)
        if state.x_mvr_source_split < 0.01:
            cost = 500.0 + 500.0 * abs(level - 93.0)
        return HPRBackendResult(
            obj=cost if state.Q_heat_base > 0.0 else 5000.0,
            utility_tot=0.0,
            w_net=0.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            success=True,
        )

    search = KinkSearch(
        layout_of=_vc_mvr_layout,
        parse=_parse_vc_mvr_state_variables,
        streams_of=_streams,
        stages_of=_vc_mvr_stages,
        feeds_mvr=True,
    )
    best = search(objective=objective, args=args)[0]

    assert best.objective == pytest.approx(500.0, abs=0.1)
