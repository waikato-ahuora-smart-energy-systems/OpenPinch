"""A machine shared over periods: each stream's level in each period.

A shared machine's target names its streams in the order of the levels that
run in each period, so on the crude preheat train a stream carries one level
in one period and another in the next. The mark's ``level`` is its level in
the first period it runs in; the free heat pump's levels model, its stage
chain and the moves it puts back on the machine take each stream's level in
each period (W12b, user 2026-12-21).
"""

from __future__ import annotations

from OpenPinch.application.workflows.heat_pump_free import _side_levels
from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel


def _side(*levels):
    return tuple(
        HeatPumpDesignLevel(temperature=temperature, duty=duty)
        for temperature, duty in levels
    )


def test_a_stream_takes_its_level_in_each_period():
    # One condenser stream, marked level 1 from period 1, runs at 181 degC
    # there and at 196 degC, the first level, in period 2.
    sides = (
        _side((201.0, 0.0), (181.0, 155.0), (159.0, 0.0)),
        _side((196.0, 387.0), (174.0, 0.0), (152.0, 0.0)),
    )
    spans = {"HP_H1": ((181.0, 181.0, 155.0), (196.0, 196.0, 387.0))}

    ordered, levels = _side_levels(("HP_H1",), spans, sides, {"HP_H1": 1})

    assert ordered == ("HP_H1",)
    assert levels == (((1, True),), ((0, True),))


def test_a_stream_off_in_a_period_takes_a_level_no_running_stream_takes():
    # HP_H2 carries no heat in period 2 (at period 1's temperatures there):
    # it takes the hottest level no running stream takes, so no level of
    # the period's model is a level twice.
    sides = (
        _side((199.0, 145.0), (177.0, 284.0), (156.0, 0.0)),
        _side((188.0, 0.0), (168.0, 705.0), (147.0, 0.0)),
    )
    spans = {
        "HP_H1": ((199.0, 199.0, 145.0), (168.0, 168.0, 705.0)),
        "HP_H2": ((177.0, 177.0, 284.0), (177.0, 177.0, 0.0)),
    }

    _ordered, levels = _side_levels(
        ("HP_H1", "HP_H2"), spans, sides, {"HP_H1": 0, "HP_H2": 1}
    )

    assert levels[1] == ((1, True), (0, False))


def test_a_segmented_stream_off_in_a_period_is_not_running_there():
    # HP_H2 holds the 0.1 kW a segmented stream has in a period it is off
    # in: it took HP_H1's level in period 2, and its move with it (K8).
    sides = (
        _side((110.0, 525.0), (67.0, 1500.0)),
        _side((77.0, 0.0), (67.0, 1500.0)),
    )
    spans = {
        "HP_H1": ((110.0, 109.0, 525.0), (67.0, 66.0, 1500.0)),
        "HP_H2": ((67.0, 66.0, 1500.0), (67.0, 66.0, 0.1)),
    }

    _ordered, levels = _side_levels(
        ("HP_H1", "HP_H2"), spans, sides, {"HP_H1": 0, "HP_H2": 1}
    )

    assert levels[1] == ((1, True), (0, False))


def test_a_sides_streams_are_ordered_hottest_first_where_both_run():
    # Run 9 of the crude trace: HP_H1 is marked level 2 (period 1, where it
    # runs alone) and HP_H2 level 1, but in period 2, where both run, HP_H1
    # is the hotter, so the stage chain starts with it.
    sides = (
        _side((221.0, 0.0), (201.0, 0.0), (181.0, 155.0)),
        _side((199.0, 145.0), (177.0, 284.0), (156.0, 0.0)),
    )
    spans = {
        "HP_H1": ((181.0, 181.0, 155.0), (199.0, 199.0, 145.0)),
        "HP_H2": ((177.0, 177.0, 0.0), (177.0, 177.0, 284.0)),
    }

    ordered, _levels = _side_levels(
        ("HP_H2", "HP_H1"), spans, sides, {"HP_H1": 2, "HP_H2": 1}
    )

    assert ordered == ("HP_H1", "HP_H2")


def test_each_period_holds_the_stages_between_the_levels_running_there():
    # In period 1 HP_H2 runs in no level, so its stand-in (221 degC) is in
    # no stage: HP_H1 at 181 degC lifts to the evaporator at 144 degC,
    # 17 K over the 20 K minimum. In period 2 HP_H1 to HP_H2 lifts 22 K
    # (2 K over) and HP_H2 to the evaporator 41 K (21 K over). Each stage is
    # (upper, lower, slack) by place in the chain (HP_H1, HP_H2, the
    # evaporator). Codex on #819: a stage through a stand-in let the
    # running levels on either side close past the minimum.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.heat_pump_free import _period_stages

    points = (
        SimpleNamespace(
            condensers=_side((221.0, 0.0), (201.0, 0.0), (181.0, 155.0)),
            evaporators=_side((144.0, 131.0)),
            options={},
        ),
        SimpleNamespace(
            condensers=_side((199.0, 145.0), (177.0, 284.0), (156.0, 0.0)),
            evaporators=_side((136.0, 327.0)),
            options={},
        ),
    )
    condensers = (((2, True), (0, False)), ((0, True), (1, True)))
    evaporators = (((0, True),), ((0, True),))

    stages = _period_stages(points, condensers, evaporators)

    assert stages == (((0, 2, 17.0),), ((0, 1, 2.0), (1, 2, 21.0)))


def test_each_level_takes_the_move_of_the_stream_running_there():
    # Run 9, period 3: HP_H1 runs at level 1 and HP_H2 not at all, so every
    # level takes HP_H1's move there (an idle level its nearest running
    # level's), not HP_H2's.
    from OpenPinch.application.workflows.heat_pump_free import _level_moves

    solved = {
        "HP_H1": ((0.0, 1.0), (0.0, 1.0), (10.0, 0.75)),
        "HP_H2": ((0.0, 1.0), (0.0, 1.0), (5.0, 1.0)),
    }

    moves = _level_moves(("HP_H1", "HP_H2"), ((1, True), (0, False)), solved, 2, 3)

    assert moves == [(10.0, 0.75)] * 3


def test_a_stream_record_finds_its_level_in_each_period():
    # Run 9's HP_H1 as the case writes it: marked level 2 (period 1), it
    # carries level 0 in period 2 and level 1 in period 3, so moving the
    # machine shifts and scales it by those levels' moves there.
    from OpenPinch.application.workflows.heat_pump_free import _record_levels

    record = {
        "t_supply": {"values": [181.0, 199.0, 168.0], "unit": "degC"},
        "t_target": {"values": [180.0, 198.0, 167.0], "unit": "degC"},
        "heat_flow": {"values": [155.0, 145.0, 705.0], "unit": "kW"},
        "heat_pump": {"level": 2},
    }
    sides = (
        _side((221.0, 0.0), (201.0, 0.0), (181.0, 155.0)),
        _side((199.0, 145.0), (177.0, 284.0), (156.0, 0.0)),
        _side((188.0, 0.0), (168.0, 705.0), (147.0, 0.0)),
    )

    assert _record_levels(record, sides) == [2, 0, 1]


def test_a_cases_streams_give_their_span_in_each_period():
    # The crude preheat train's atmospheric residue runs down from 236, 250
    # and 260 degC with 850, 800 and 1150 kW over turndown, base and peak;
    # the desalted crude starts at 20 degC in every period. A machine's
    # streams are read alike (a target-free case, so no search runs).
    import json
    from pathlib import Path

    import OpenPinch
    from OpenPinch import PinchProblem
    from OpenPinch.application.workflows.heat_pump_free import _period_spans

    source = (
        Path(OpenPinch.__file__).parent
        / "tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    problem = PinchProblem(
        source=json.loads(source.read_text(encoding="utf-8")),
        project_name="periods",
    )
    residue = "Crude Unit.Atmospheric residue rundown"
    crude = "Crude Unit.Desalted crude to preheat train"

    spans = _period_spans(problem, (residue, crude))

    assert [(supply, heat) for supply, _target, heat in spans[residue]] == [
        (236.0, 850.0),
        (250.0, 800.0),
        (260.0, 1150.0),
    ]
    assert [supply for supply, _target, _heat in spans[crude]] == [20.0] * 3


def test_periods_share_the_year_equally_when_their_weights_are_left_out():
    # The first period had the whole year and the other none, so a moved
    # machine was charged for the first alone.
    from OpenPinch import PinchProblem
    from OpenPinch.application.workflows.heat_pump_free import _period_shares
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {"PROBLEM_PERIOD_IDS": ["night", "day"]}
    problem = PinchProblem(source=source, project_name="periods")

    assert _period_shares(problem, 2) == [0.5, 0.5]
