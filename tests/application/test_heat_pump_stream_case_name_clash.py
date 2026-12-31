"""A heat pump stream may not take the name of a stream the zone has.

Stream keys are the zone address and the name. A second stream of the
same name would be renamed on import, and the mark that names the heat
pump's streams would then point at a key nobody chose.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.application.heat_pump_stream_cases import basic_source, full_load_target


def test_a_zone_that_has_a_stream_of_the_same_name_is_refused():
    source = basic_source()
    source["streams"][0]["name"] = "HP_H1"
    # With the tree given, the streams stay on the process zone itself.
    source["zone_tree"] = {
        "name": "Site",
        "type": "Site",
        "children": [{"name": "Plant", "type": "Process Zone"}],
    }
    problem = PinchProblem(source=source, project_name="basic")
    target = full_load_target(problem)

    with pytest.raises(ValueError, match="already has a stream named 'HP_H1'"):
        problem.with_heat_pump_streams(target)


def test_a_second_heat_pump_of_the_same_name_is_refused():
    # The streams of Plant lie in unit operations, and so do the first pump's.
    problem = PinchProblem(source=basic_source(), project_name="basic")
    case = problem.with_heat_pump_streams(full_load_target(problem, load_fraction=0.5))
    second = full_load_target(case, load_fraction=0.5)

    with pytest.raises(ValueError, match="already has a stream named 'HP_H1'"):
        case.with_heat_pump_streams(second)
