"""Placement by price may put utilities in series on a stream (finding 46).

Under ``HENS_UTILITY_PLACEMENT: "price"`` a stream end got one heater or
cooler; only ``"temperature"`` offered utilities in series. On the review's
case (``E-HEN/n05_one_cooler_on_refrigeration.py``) H2 (60 to 2 degC,
58 kW) then went wholly to chilled water under price, 38,847 $/y at width 0
and depth 0, against 23,307 $/y under temperature, which cools it with
cooling water and then chilled water. Placing by price cannot cost more
than placing by temperature on one process.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
    PinchDecompModel,
)

pytestmark = pytest.mark.solver


def _q(value, unit="degC"):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, load):
    return {
        "zone": "P",
        "name": name,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "heat_flow": _q(load, "kW"),
        "dt_cont": _q(5.0, "delta_degC"),
        "htc": _q(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "dt_cont": _q(1.0, "delta_degC"),
        "price": _q(price, "$/MWh"),
        "htc": _q(1.0, "kW/m^2/degC"),
        "heat_flow": None,
    }


CASE = {
    "streams": [
        _stream("H1", 200.0, 160.0, 60.0),
        _stream("H2", 60.0, 2.0, 58.0),
        _stream("C1", 30.0, 100.0, 20.0),
    ],
    "utilities": [
        _utility("HPS", "Hot", 250.0, 249.9, 40.0),
        _utility("LPS", "Both", 140.0, 139.9, 30.0),
        _utility("CW", "Cold", 20.0, 25.0, 5.0),
        _utility("ChW", "Cold", -5.0, -4.0, 60.0),
    ],
}


def _design(placement: str):
    return (
        PinchProblem(source=CASE, project_name="n05")
        .design.heat_exchanger_network(
            width=0, depth=0, options={"HENS_UTILITY_PLACEMENT": placement}
        )
        .selected_network
    )


def test_a_price_design_is_no_dearer_than_a_temperature_design():
    price = _design("price")
    temperature = _design("temperature")

    assert price.total_annual_cost <= temperature.total_annual_cost


SLIDING = {
    "options": {
        "COSTING_ANNUAL_OP_TIME": 8000.0,
        "COSTING_DISCOUNT_RATE": 0.0,
        "COSTING_SERVICE_LIFE": 1.0,
        "COSTING_HX_UNIT_COST": 1000.0,
        "COSTING_HX_AREA_COEFF": 300.0,
        "COSTING_HX_AREA_EXP": 1.0,
    },
    "streams": [
        {**_stream("C1", 60.0, 80.0, 200.0), "dt_cont": _q(2.5, "delta_degC")},
        {**_stream("C2", 20.0, 45.0, 200.0), "dt_cont": _q(2.5, "delta_degC")},
        {**_stream("H1", 35.0, 25.0, 40.0), "dt_cont": _q(2.5, "delta_degC")},
    ],
    "utilities": [
        {**_utility("Hot Water", "Hot", 90.0, 50.0, 10.0), "dt_cont": _q(2.5)},
        {
            **_utility("Steam", "Hot", 150.0, 149.0, 40.0),
            "dt_cont": _q(2.5),
            "htc": _q(5.0, "kW/m^2/degC"),
        },
        {**_utility("CW", "Cold", 15.0, 20.0, 2.0), "dt_cont": _q(2.5)},
    ],
}


def test_a_price_design_takes_a_sliding_utility_through_slices():
    # Finding 13 of the 2026-12-16 review (E-REV2): hot water (90 to 50
    # degC, 10 $/MWh) can serve C1 (60 to 80) and C2 (20 to 45) only in
    # series slices, which came only with holding the levels (placement by
    # temperature, 56,587 $/y). By price steam heated C1: 86,858 $/y.
    def design(placement):
        return (
            PinchProblem(source=SLIDING, project_name="sliding")
            .design.heat_exchanger_network(
                width=0, options={"HENS_UTILITY_PLACEMENT": placement}
            )
            .selected_network
        )

    price = design("price")
    temperature = design("temperature")

    # The utility is the same; the networks' capital differs by where the
    # evolution puts the recovery match (56,731 against 56,587 $/y when
    # this was written), which this test does not pin: 0.5 % is allowed.
    assert price.utility_cost <= temperature.utility_cost * (1 + 1e-6)
    assert price.total_annual_cost <= temperature.total_annual_cost * 1.005


def _process(streams, utilities):
    """Streams (name, supply, target, kW/K) and utilities with 5 K each."""

    contribution = {"dt_cont": _q(5.0, "delta_degC")}
    return {
        "streams": [
            {**_stream(name, supply, target, abs(supply - target) * cp), **contribution}
            for name, supply, target, cp in streams
        ],
        "utilities": [{**_utility(*row), **contribution} for row in utilities],
    }


STEAM = ("HPS", "Hot", 250.0, 249.0, 40.0)
WATER = ("CW", "Cold", 20.0, 25.0, 5.0)
CHILLED = ("CHW", "Cold", 5.0, 6.0, 50.0)
AFTER_THE_LAST_MATCH = _process(
    [("H1", 200.0, 15.0, 10.0), ("C1", 100.0, 190.0, 15.0), ("C2", 40.0, 100.0, 8.0)],
    [STEAM, WATER, CHILLED],
)


def _pinch_designs(case, placement: str = "price"):
    return PinchProblem(source=case, project_name="P").design.pinch_design(
        dt_cont_multipliers=[1.0], options={"HENS_UTILITY_PLACEMENT": placement}
    )


def _pinch_design(case, placement: str = "price"):
    return _pinch_designs(case, placement).selected_network


def _utility_loads(network) -> dict[str, float]:
    loads: dict[str, float] = {}
    for unit in network.exchangers:
        if unit.kind.value != "recovery":
            stream = (
                unit.source_stream
                if unit.kind.value == "hot_utility"
                else unit.sink_stream
            )
            name = stream.split(".")[-1]
            loads[name] = loads.get(name, 0.0) + unit.state().duty
    return loads


def test_a_stream_takes_two_levels_after_its_last_match():
    # By hand, below the pinch: C2 takes 480 kW and leaves H1 at 62 degC,
    # water cools it to 30 (320 kW) and chilled water to 15 (150 kW).
    loads = _utility_loads(_pinch_design(AFTER_THE_LAST_MATCH))

    assert loads == pytest.approx({"HPS": 450.0, "CW": 320.0, "CHW": 150.0}, rel=2e-3)


# The middle steam is the cheapest: a hotter utility is not the dearer one.
CHEAP_MIDDLE_LEVEL = _process(
    [("C1", 60.0, 210.0, 10.0), ("H1", 100.0, 40.0, 8.0)],
    [
        STEAM,
        ("MPS", "Hot", 200.0, 199.0, 10.0),
        ("LPS", "Hot", 150.0, 149.0, 30.0),
        WATER,
    ],
)


def test_targets_by_temperature_do_not_make_a_priced_design_dearer():
    # The case's own targets take the low steam before the cheaper middle one.
    # Their cost was held as the least a design could reach: 257,298 $/y of
    # utilities in place of 164,340.
    by_temperature = {"options": {"DIRECT_UTILITY_ORDER": "temperature"}}

    dear_targets = _pinch_design(CHEAP_MIDDLE_LEVEL | by_temperature)

    # The heuristic counts a load within 0.1 % as met.
    least = _pinch_design(CHEAP_MIDDLE_LEVEL).utility_cost
    assert dear_targets.utility_cost == pytest.approx(least, rel=1e-2)


MEDIUM = ("MPS", "Hot", 185.0, 184.0, 30.0)
LOW = ("LPS", "Hot", 140.0, 139.0, 20.0)
COOLED = ("COOL", "Cold", 10.0, 12.0, 20.0)
ICY = ("CHW", "Cold", 0.0, 1.0, 60.0)
HEATED = [
    ("H1", 200.0, 64.0, 6.0),
    ("H2", 180.0, 76.0, 20.0),
    ("C1", 80.0, 155.0, 20.0),
    ("C2", 75.0, 195.0, 11.0),
]


@pytest.mark.parametrize(
    ("streams", "utilities"),
    [
        (HEATED, [STEAM, LOW, ICY]),
        (HEATED, [STEAM, MEDIUM, LOW, ICY]),
        (
            [
                ("H1", 190.0, 30.0, 17.0),
                ("H2", 145.0, 20.0, 22.0),
                ("C1", 35.0, 120.0, 23.0),
                ("C2", 25.0, 120.0, 6.0),
            ],
            [STEAM, WATER, COOLED, ICY],
        ),
    ],
    ids=["two hot levels", "three hot levels", "three cold levels"],
)
def test_pinch_design_by_price_offers_no_dearer_utility_than_by_temperature(
    streams, utilities
):
    # It was 4 to 36 % dearer: with no stage after the last match for another
    # level, a stream took all its heat from the dear one. The design of the
    # lowest total cost comes first, which may buy more utility than the one
    # that buys the least.
    case = _process(streams, utilities)

    price = min(
        outcome.network.utility_cost for outcome in _pinch_designs(case).top(10)
    )
    temperature = _pinch_design(case, "temperature").utility_cost

    # The heuristic counts a load within 0.1 % as met.
    assert price <= temperature * (1 + 1e-3)


def test_a_stream_takes_more_levels_in_series_than_its_side_has_streams():
    # By hand H1, alone below the pinch, runs on water to 30 degC, on the
    # cooler level to 20 and on the chilled one to 10. The middle one was left
    # out: 80 kW of the dear level, 150,562 $/y of utilities for 136,618 with
    # three steams (review of #874).
    loads = _utility_loads(_pinch_design(THREE_LEVELS_ON_ONE_STREAM))

    assert loads == pytest.approx(
        {"HPS": 450.0, "CW": 200.0, "COOL": 40.0, "CHW": 40.0}, rel=2e-3
    )


THREE_LEVELS_ON_ONE_STREAM = _process(
    [("H1", 80.0, 10.0, 4.0), ("C1", 110.0, 160.0, 9.0)],
    [STEAM, WATER, COOLED, ICY],
)


def test_a_side_stopped_at_its_time_limit_gets_no_more_stages(monkeypatch):
    # A wider side takes longer still: on a large process each more would
    # run its 10 s out as well.
    optimise = PinchDecompModel.optimise
    stopped = []

    def stop_at_the_limit(side, *args, **kwargs):
        optimise(side, *args, **kwargs)
        if "cheapest utility" in side.name:
            stopped.append(side.S)
            side.solver_run = replace(
                side.solver_run, termination_condition="maxTimeLimit"
            )

    monkeypatch.setattr(PinchDecompModel, "optimise", stop_at_the_limit)

    _pinch_design(THREE_LEVELS_ON_ONE_STREAM)

    assert len(stopped) == 1
