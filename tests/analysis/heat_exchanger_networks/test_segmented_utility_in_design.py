"""A new design uses a utility in segments over its whole range (V-33).

Hot oil from 200 to 120 degC, in one line or in two segments on that line,
heats C1 50 -> 150 degC with 100 kW and C2 40 -> 150 degC with 110 kW. At
U = 1 / (1 / 5 + 1) = 0.8333 kW/m2/K and mean differences of (50, 70) and
(50, 80) K the heaters need 2.019 and 2.068 m2 by hand.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

from OpenPinch.application.problem import PinchProblem


def _problem(**oil) -> PinchProblem:
    def stream(name, supply, target, heat_flow):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat_flow,
            "dt_cont": 2.5,
            "htc": 1.0,
        }

    def utility(name, kind, price, **rest):
        return {
            "name": name,
            "type": kind,
            "price": price,
            "dt_cont": 2.5,
            "htc": 5.0,
            **rest,
        }

    return PinchProblem(
        {
            "streams": [
                stream("H1", 45.0, 40.0, 5.0),
                stream("C1", 50.0, 150.0, 100.0),
                stream("C2", 40.0, 150.0, 110.0),
            ],
            "utilities": [
                utility("OIL", "Hot", 20.0, **oil),
                utility("CW", "Cold", 2.0, t_supply=15.0, t_target=20.0),
            ],
            "options": {"COSTING_ANNUAL_OP_TIME": 8000.0},
        },
        project_name="Plant",
    )


def _in_segments(first_price: float = 20.0, second_price: float = 20.0) -> dict:
    return {
        "segments": [
            {"t_supply": start, "t_target": end, "heat_flow": 50.0, "price": price}
            for start, end, price in (
                (200.0, 160.0, first_price),
                (160.0, 120.0, second_price),
            )
        ]
    }


@pytest.mark.synthesis
@pytest.mark.skipif(find_spec("highspy") is None, reason="needs highspy")
def test_two_heaters_on_oil_in_segments_both_return_it_at_its_end() -> None:
    network = _problem(**_in_segments(30.0, 10.0)).design.pinch_design()

    heaters = {
        e.sink_stream.split(".")[-1]: e
        for e in network.selected_network.exchangers
        if e.kind.value == "hot_utility"
    }
    assert heaters["C1"].area == pytest.approx(2.019, abs=1e-3)
    assert heaters["C2"].area == pytest.approx(2.068, abs=1e-3)
    outlets = [
        e.period_states[0].source_outlet_temperature - 273.15 for e in heaters.values()
    ]
    assert outlets == pytest.approx([120.0, 120.0], abs=1e-6)
