"""The designs a kink search tries next: one level or outlet, moved to a kink."""

from __future__ import annotations

from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    CascadeMachine,
    Design,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.moves import CascadeMoves, Reach
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)

from .helpers import _base_args


def _cascade_moves(**counts) -> CascadeMoves:
    # The sink runs from 30 to 130 degC and the source from 40 to 140 degC.
    args = _base_args(**counts)
    machine = CascadeMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    return CascadeMoves(
        machine, sink_levels=[60.0, 90.0, 120.0], source_levels=[45.0, 70.0]
    )


def test_a_unit_takes_more_or_less_of_the_duty_and_a_control_goes_to_its_ends():
    moves = _cascade_moves(n_cond=2, n_evap=2)
    design = Design(
        units=(Unit(100.0, 95.0, 27.0), Unit(80.0, 80.0, 10.0)),
        evaporators=(60.0, 50.0),
        cool_splits=(1.0,),
        ihx=(0.0, 0.3, 0.0),
    )

    heats = [d.units[0].heat for d in moves.duties(design, 0, Reach())]
    controls = [
        [(d.cool_splits, d.ihx) for d in tried]
        for tried in (
            moves.controls(design, control) for control in moves.control_names(design)
        )
    ]

    assert heats == [8.0, 18.0, 40.5, 91.125]
    assert controls[0] == [((0.0,), (0.0, 0.3, 0.0)), ((0.5,), (0.0, 0.3, 0.0))]
    assert controls[2] == [((1.0,), (0.0, 0.0, 0.0)), ((1.0,), (0.0, 1.0, 0.0))]
    assert len(controls) == 4


def test_levels_tied_by_their_lift_move_together():
    moves = _cascade_moves(n_cond=1, n_evap=2, min_stage_lift=15.0)
    design = Design(
        units=(Unit(100.0, 95.0, 50.0),),
        evaporators=(60.0, 50.0),
        cool_splits=(1.0,),
        ihx=(0.0, 0.0),
    )

    tried = [
        (d.units[0].level, d.units[0].outlet, d.evaporators)
        for d in moves.together(design, Reach(on_kinks=False))
    ]

    # The condenser and the evaporator below it, the lower one kept its lift
    # below that; and both evaporators.
    assert tried[:2] == [
        (94.0, 94.0, (54.0, 40.0)),
        (100.0, 95.0, (54.0, 44.0)),
    ]
    assert tried[-2:] == [
        (106.0, 95.0, (66.0, 50.0)),
        (100.0, 95.0, (66.0, 56.0)),
    ]
    assert len(tried) == 8
    # With the kinks, the condenser's distance to each of them is a step too.
    levels = {d.units[0].level for d in moves.together(design, Reach())}
    assert levels == {94.0, 98.0, 102.0, 106.0, 100.0, 90.0, 120.0}


def test_an_evaporator_moves_to_the_kinks_of_the_source():
    moves = _cascade_moves(n_cond=1, n_evap=2, min_stage_lift=15.0)
    design = Design(
        units=(Unit(100.0, 80.0, 50.0),),
        evaporators=(72.0, 50.0),
        cool_splits=(1.0,),
        ihx=(0.0, 0.0),
    )

    tried = [d.evaporators for d in moves.evaporators(design, 1, Reach(step=0.5))]

    # The source's kinks, a step to each side, and the shortest lift below
    # the other evaporator and the condenser; hottest first.
    assert tried == [
        (72.0, level) for level in (45.0, 47.0, 49.0, 51.0, 53.0, 56.98, 70.0)
    ] + [(84.98, 72.0), (87.02, 72.0)]


def test_a_condenser_moves_to_the_kinks_with_and_without_its_outlet():
    # The shortest lift, 15 K and the search's margin, over the evaporator is
    # a kink of the machine.
    moves = _cascade_moves(n_cond=1, n_evap=1, min_stage_lift=15.0)
    design = Design(units=(Unit(100.0, 80.0, 50.0),), evaporators=(45.0,), ihx=(0.0,))

    tried = [
        (design.units[0].level, design.units[0].outlet)
        for design in moves.condensers(design, 0, Reach(step=0.5))
    ]

    assert tried == [
        (60.0, 60.0),
        (60.0, 40.0),
        (60.02, 60.02),
        (60.02, 40.02),
        (90.0, 80.0),
        (90.0, 70.0),
        (97.0, 80.0),
        (97.0, 77.0),
        (99.0, 80.0),
        (99.0, 79.0),
        (101.0, 80.0),
        (101.0, 81.0),
        (103.0, 80.0),
        (103.0, 83.0),
        (120.0, 80.0),
        (120.0, 100.0),
    ]


def test_an_outlet_is_tried_at_the_sinks_kinks_and_around_itself():
    moves = _cascade_moves(n_cond=1, n_evap=1)
    design = Design(units=(Unit(100.0, 80.0, 50.0),), evaporators=(45.0,), ihx=(0.0,))

    def outlets(reach):
        return [d.units[0].outlet for d in moves.outlets(design, 0, reach)]

    # Its kinks, a step to each side, and set depths below its level.
    assert outlets(Reach()) == [55.0, 60.0, 70.0, 74.0, 78.0, 82.0, 86.0] + [
        90.0,
        100.0,
    ]
    assert outlets(Reach(step=0.5, on_kinks=False)) == [55.0, 70.0, 77.0] + [
        79.0,
        81.0,
        83.0,
        90.0,
        100.0,
    ]
