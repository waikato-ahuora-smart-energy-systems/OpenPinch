"""Each heat pump stream of a case names its level of the design point.

W12 row 12.1: the ``heat_pump`` mark's ``level`` is the stream's index in its
side's levels of the target's design point (``design_point``), so a machine
with several levels can move each level's streams. A target builds a stream
only for a level with duty, and merges levels closer than the phase change,
so a stream's name does not give its level: the level is the one whose
temperature the stream spans.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    heat_pump_stream_levels,
)
from tests.application.heat_pump_stream_cases import basic_source, full_load_target

# The 3x2 first start lifts past the 140 K limit; these tests read its marks.
pytestmark = pytest.mark.carnot_lift_unlimited


def test_a_3x2_cases_streams_name_the_design_point_levels_they_span():
    # On basic_pinch the 3x2 target's first start runs only its coldest
    # condenser level (236 degC; 256 and 246 degC carry nothing) and its
    # warmest evaporator level (-6 degC), so HP_H1 is condenser level 2.
    problem = PinchProblem(source=basic_source(), project_name="basic")
    target = full_load_target(problem, condensers=3, evaporators=2)

    case = problem.with_heat_pump_streams(target)

    assert heat_pump_stream_levels(case) == {"Plant.HP_H1": 2, "Plant.HP_C1": 0}


def test_a_heat_pump_design_case_names_the_levels_too():
    # The case the free heat pump moves (heat_pump_design_case) carries the
    # same levels, so its outer loop can move each level's streams.
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 1.0},
        levels={"condensers": 3, "evaporators": 2},
        search={"restarts": 0, "evaluations": 1},
        cost_per_kw=200.0,
    )

    assert heat_pump_stream_levels(run.case) == {"Plant.HP_H1": 2, "Plant.HP_C1": 0}


def test_a_machine_shared_over_periods_names_its_levels_from_each_period():
    # The crude preheat train's 2x2 machine over turndown, base and peak
    # condenses at 227, 236 and 248 degC on its second level (the first
    # carries nothing): each stream's level is read from the design point
    # of the period it is taken from.
    import json
    from pathlib import Path

    import OpenPinch
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )

    source = (
        Path(OpenPinch.__file__).parent
        / "tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    run = heat_pump_design_case(
        PinchProblem(
            source=json.loads(source.read_text(encoding="utf-8")),
            project_name="periods",
        ),
        1.0,
        cycle="carnot",
        load={"fraction": 1.0},
        levels={"condensers": 2, "evaporators": 2},
        search={"restarts": 0, "evaluations": 1},
        cost_per_kw=200.0,
        options={"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0, "HPR_TURNDOWN_DUTY": 0.0},
    )

    assert heat_pump_stream_levels(run.case) == {
        "Crude Unit.HP_H1": 1,
        "Crude Unit.HP_C1": 0,
    }
