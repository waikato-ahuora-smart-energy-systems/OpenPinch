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


def _stream(name, supply, target, heat_flow) -> dict:
    ends = {"t_supply": supply, "t_target": target, "heat_flow": heat_flow}
    return {"zone": "P", "name": name, "dt_cont": 5.0, "htc": 1.0, **ends}


def _utility(name, kind, supply, target, price, **given) -> dict:
    ends = {"t_supply": supply, "t_target": target, "price": price}
    return {"name": name, "type": kind, "dt_cont": 5.0, "htc": 5.0, **ends, **given}


STEAM = _utility("MP", "Hot", 220.0, 219.9, 40.0)
WATER = _utility("CW", "Cold", 15.0, 25.0, 5.0)
STREAMS = [_stream("H1", 132.0, 67.0, 650.0), _stream("C1", 58.0, 133.0, 1125.0)]


def _warned(*utilities: dict, streams=STREAMS, in_case=None, **call) -> list[str]:
    problem = PinchProblem(
        {
            "streams": streams,
            "utilities": list(utilities),
            "options": {"HENS_DT_CONT_MULTIPLIERS": [0.5], "HENS_MAX_PARALLEL": 1}
            | (in_case or {}),
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.design.heat_exchanger_network(width=0, depth=0, **call)
    return [str(w.message) for w in caught if "in segments" in str(w.message)]


@pytest.mark.solver
@needs_solvers
def test_a_design_names_the_cheaper_oil_in_segments_that_it_leaves():
    (message,) = _warned(STEAM, _in_segments(15.0), WATER)

    assert "from MP at 40 $/MWh" in message
    assert "OIL" in message and "15 $/MWh" in message
    assert "one line" in message


@pytest.mark.solver
@needs_solvers
@pytest.mark.parametrize("oil", [_in_segments(45.0), _in_one_line(15.0)])
def test_a_dearer_oil_or_one_in_one_line_is_not_named(oil):
    assert _warned(STEAM, oil, WATER) == []


@pytest.mark.solver
@needs_solvers
def test_a_dearer_cooler_in_segments_that_the_target_leaves_unused_is_not_named():
    # Its price, the mean of its segments' by their duties, read 0 $/MWh: the
    # target gave it no duty (review finding limits-rating-warn-1).
    corners = (22.0, 32.0, 42.0)
    river = {
        **OIL,
        "name": "RIV",
        "type": "Cold",
        "segments": [
            {"t_supply": a, "t_target": b, "heat_flow": b - a, "price": 12.0}
            for a, b in zip(corners, corners[1:])
        ],
    }
    streams = [_stream("H1", 150.0, 50.0, 1000.0), _stream("C1", 60.0, 140.0, 600.0)]

    assert _warned(STEAM, WATER, river, streams=streams) == []


@pytest.mark.solver
@needs_solvers
def test_the_prices_compared_hold_the_carbon_that_the_design_pays_for():
    # At 100 $/t the oil at 15 costs 65 $/MWh, and steam at 40 costs 90 beside
    # a clean oil at 45 (review finding limits-rating-warn-3).
    carbon = {"COSTING_CARBON_PRICE": 100.0}
    dirty = {"emission_factor": 0.5}

    dirty_oil = _in_segments(15.0) | dirty
    assert _warned(STEAM, dirty_oil, WATER, in_case=carbon) == []

    (message,) = _warned(STEAM | dirty, _in_segments(45.0), WATER, in_case=carbon)
    assert "from MP at 90 $/MWh" in message
    assert "45 $/MWh, each with its carbon" in message


@pytest.mark.solver
@needs_solvers
@pytest.mark.parametrize(("case", "call"), [(0.0, 100.0), (100.0, 0.0)])
def test_the_prices_compared_are_those_of_the_call(case, call):
    # Steam at 40 $/MWh costs 90 with its carbon at 100 $/t, a clean oil 45.
    said = _warned(
        STEAM | {"emission_factor": 0.5},
        _in_segments(45.0),
        WATER,
        in_case={"COSTING_CARBON_PRICE": case},
        options={"COSTING_CARBON_PRICE": call},
    )

    assert len(said) == (1 if call else 0)


@pytest.mark.solver
@needs_solvers
@pytest.mark.parametrize("given", ["in_case", "options"])
def test_an_oil_that_may_not_heat_the_stream_is_not_named(given):
    # In one line it gives the same design (review finding limits-rating-warn-4).
    forbidden = {given: {"HENS_FORBIDDEN_MATCHES": [["OIL", "C1"]]}}

    assert _warned(STEAM, _in_segments(15.0), WATER, **forbidden) == []


@pytest.mark.solver
@needs_solvers
def test_a_design_with_a_heat_pump_names_it_too():
    # The branch of heat_pump= returned without the warning (review finding
    # reverts-2).
    (message,) = _warned(STEAM, _in_segments(15.0), WATER, heat_pump="carnot")

    assert "OIL" in message and "15 $/MWh" in message
