"""A design says so when it leaves a cheaper utility in segments aside.

A utility in segments stands only at the end of a stream, over its whole
range, and one in one line between the stages too. On this case the design
buys 475 kW of steam at 40 $/MWh and none of the oil at 15 that costs half
as much in one line, and said nothing (review finding synthesis-2).
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from tests.application.test_default_utility_warning import _solvers_available

needs_solvers = pytest.mark.skipif(
    not _solvers_available(), reason="needs highspy and ipopt"
)
OIL = {"name": "OIL", "type": "Hot", "dt_cont": 5.0, "htc": 1.0}


def _in_segments(price: float) -> dict:
    corners = (240.0, 177.0, 100.0)
    return {
        **OIL,
        "segments": [
            {"t_supply": a, "t_target": b, "heat_flow": a - b, "price": price}
            for a, b in zip(corners, corners[1:])
        ],
    }


def _in_one_line(price: float) -> dict:
    return {**OIL, "t_supply": 240.0, "t_target": 100.0, "price": price}


def _warned(oil: dict) -> list[str]:
    def stream(name, supply, target, heat_flow):
        ends = {"t_supply": supply, "t_target": target, "heat_flow": heat_flow}
        return {"zone": "P", "name": name, "dt_cont": 5.0, "htc": 1.0, **ends}

    def utility(name, kind, supply, target, price):
        ends = {"t_supply": supply, "t_target": target, "price": price}
        return {"name": name, "type": kind, "dt_cont": 5.0, "htc": 5.0, **ends}

    problem = PinchProblem(
        {
            "streams": [
                stream("H1", 132.0, 67.0, 650.0),
                stream("C1", 58.0, 133.0, 1125.0),
            ],
            "utilities": [
                utility("MP", "Hot", 220.0, 219.9, 40.0),
                oil,
                utility("CW", "Cold", 15.0, 25.0, 5.0),
            ],
            "options": {"HENS_DT_CONT_MULTIPLIERS": [0.5], "HENS_MAX_PARALLEL": 1},
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.design.heat_exchanger_network(width=0, depth=0)
    return [str(w.message) for w in caught if "in segments" in str(w.message)]


@pytest.mark.solver
@needs_solvers
def test_a_design_names_the_cheaper_oil_in_segments_that_it_leaves():
    (message,) = _warned(_in_segments(15.0))

    assert "from MP at 40 $/MWh" in message
    assert "OIL" in message and "15 $/MWh" in message
    assert "one line" in message


@pytest.mark.solver
@needs_solvers
@pytest.mark.parametrize("oil", [_in_segments(45.0), _in_one_line(15.0)])
def test_a_dearer_oil_or_one_in_one_line_is_not_named(oil):
    assert _warned(oil) == []
