"""Every record a list holds is used, or the load stops and names it."""

import pytest

from OpenPinch import PinchProblem
from OpenPinch.adapters.io.records import validate_stream_data
from OpenPinch.contracts.input import StreamSchema, UtilitySchema


def _stream(name, t_supply, t_target, heat_flow, **extra):
    return {
        "zone": "P",
        "name": name,
        "t_supply": t_supply,
        "t_target": t_target,
        "heat_flow": heat_flow,
        "dt_cont": 5.0,
        **extra,
    }


H1 = _stream("H1", 200.0, 100.0, 1000.0)
C1 = _stream("C1", 50.0, 150.0, 500.0)
C2 = _stream("C2", 50.0, 250.0, 600.0)
STEAM = {"name": "HPS", "type": "Hot", "t_supply": 280, "t_target": 279, "price": 40}
WATER = {"name": "CW", "type": "Cold", "t_supply": 15, "t_target": 20, "price": 2}


def _targets(streams, utilities):
    problem = PinchProblem({"streams": streams, "utilities": utilities})
    target = problem.target.direct_heat_integration()
    return tuple(
        float(getattr(value, "value", value))
        for value in (
            target.hot_utility_target,
            target.cold_utility_target,
            target.utility_cost,
        )
    )


def test_a_typed_stream_among_dicts_is_used():
    # Worked by hand: 180 kW of heating at 40 $/MWh and 80 kW of cooling at
    # 2 $/MWh, 7.36 $/h, as with three dicts. C2 was dropped (0 and 500 kW).
    assert _targets([H1, C1, StreamSchema(**C2)], [STEAM, WATER]) == pytest.approx(
        (180.0, 80.0, 7.36), abs=1e-6
    )


def test_typed_utilities_keep_their_prices():
    # They were dropped and two defaults at 100 $/MWh took their place: 26 $/h.
    utilities = [UtilitySchema(**STEAM), UtilitySchema(**WATER)]
    assert _targets([H1, C1, C2], utilities) == pytest.approx(
        (180.0, 80.0, 7.36), abs=1e-6
    )


@pytest.mark.parametrize("name", ["streams", "utilities"])
def test_a_row_that_is_no_record_stops_the_load(name):
    # The row was left out without a word.
    case = {"streams": [H1, C1], "utilities": [STEAM, WATER]}
    case[name] = [*case[name], "C2"]
    with pytest.raises(ValueError, match=f"{name}, row 3: .*'C2'"):
        PinchProblem(case)


def test_the_order_of_a_records_keys_does_not_matter():
    # With segments first, numpy's "truth value of an array" error came up.
    segments = [
        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 500.0},
        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 500.0},
    ]
    record = {"segments": segments, "zone": "P", "name": "H1", "dt_cont": 5.0}
    assert validate_stream_data([record]) == [record]


@pytest.mark.parametrize(
    "field", ["dt_cont", "htc", "price", "t_target", "maximum_heat_flow"]
)
def test_a_nan_cell_of_a_utility_counts_as_not_given(field):
    # pandas gives a blank cell as NaN; a stream's was already read as not
    # given, a utility's stopped the load ("Value must be finite").
    blank = {**STEAM, field: float("nan")}
    absent = {key: value for key, value in STEAM.items() if key != field}
    assert _targets([H1, C1, C2], [blank, WATER]) == pytest.approx(
        _targets([H1, C1, C2], [absent, WATER]), abs=1e-6
    )
