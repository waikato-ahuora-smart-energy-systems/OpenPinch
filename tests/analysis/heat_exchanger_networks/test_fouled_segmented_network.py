"""A segmented network is rated at the film coefficients of today's case
(review finding V-39).

H1 200 to 50 C and C1 40 to 190 C, both 10 kW/K, at films of 1 kW/m2/K: the
design recovers 1,450 kW with 15 K at both ends, on 1450 / (0.5 x 15) = 193.3
m2. When H1 fouls, U falls to 1 / (1/h + 1) and, for equal flows, NTU = U x A /
10 and the exchanger carries NTU / (1 + NTU) x 10 x 160 kW: 1,385.1 kW at a
film of 0.5 and 1,271.2 kW at 0.25. H1 written in two segments on its own line
carried 1,450 kW each time.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    solvers_available,
)

pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.solver,
    pytest.mark.skipif(not solvers_available(), reason="needs highspy and ipopt"),
]


def _problem(hot_film, *, flows=(10.0, 10.0)) -> PinchProblem:
    segments = [
        {
            "t_supply": supply,
            "t_target": target,
            "heat_flow": flow * (supply - target),
            "htc": hot_film,
            "dt_cont": 10.0,
        }
        for flow, supply, target in zip(flows, (200.0, 120.0), (120.0, 50.0))
    ]
    return PinchProblem(
        {
            "streams": [
                {"zone": "P", "name": "H1", "segments": segments},
                {
                    "zone": "P",
                    "name": "C1",
                    "t_supply": 40.0,
                    "t_target": 190.0,
                    "heat_flow": 1500.0,
                    "dt_cont": 10.0,
                    "htc": 1.0,
                },
            ],
            "utilities": [
                {
                    "name": "ST",
                    "type": "Hot",
                    "t_supply": 240.0,
                    "t_target": 239.9,
                    "price": 40.0,
                    "dt_cont": 10.0,
                    "htc": 5.0,
                },
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 25.0,
                    "price": 5.0,
                    "dt_cont": 10.0,
                    "htc": 1.0,
                },
            ],
            "options": {"HENS_MAX_PARALLEL": 1},
        }
    )


@pytest.fixture(scope="module")
def plant():
    return _designed(10.0, 10.0)


def _designed(*flows):
    """The network designed at films of 1 kW/m2/K, its heater and cooler
    twenty times their area so that only the recovery exchangers limit it."""
    designed = _problem(1.0, flows=flows).design.pinch_design().selected_network
    return designed.model_copy(
        update={
            "exchangers": tuple(
                exchanger
                if exchanger.kind.value == "recovery"
                else exchanger.model_copy(
                    update={
                        "area": 20.0 * exchanger.area,
                        "segment_area_contributions": (),
                    }
                )
                for exchanger in designed.exchangers
            )
        }
    )


@pytest.mark.parametrize(
    ("film", "recovered"), [(1.0, 1450.0), (0.5, 1385.1), (0.25, 1271.2)]
)
def test_a_fouled_segmented_stream_is_rated_at_its_present_film(plant, film, recovered):
    rated = _problem(film).design.optimise_duties(plant, objective="rating")

    duty = sum(
        exchanger.period_states[0].duty
        for exchanger in rated.selected_network.exchangers
        if exchanger.kind.value == "recovery"
    )
    assert duty == pytest.approx(recovered, abs=2.0)


def test_a_rating_names_a_fouled_unit_that_needs_more_than_it_has():
    # H1 at 5 then 15 kW/K. Fouled to 0.25 kW/m2/K the exchangers run far from
    # their design points, and the exact slices need 0.2 to 0.5 % more area.
    fouled = _problem(0.25, flows=(5.0, 15.0))

    with pytest.warns(UserWarning, match=r"needs [\d.]+ m2 at its rated duty"):
        fouled.design.optimise_duties(_designed(5.0, 15.0), objective="rating")
