"""Verification walks each stream from its supply temperature.

Review finding 76 (G-HENR-6): moving both hot-side temperatures of one
exchanger up 50 K kept its own balance and every stream's, so the network
passed although the stream no longer ran through its exchangers.
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _two_in_series(first_hot_shift: float = 0.0) -> HeatExchangerNetwork:
    # H1 (1 kW/K) 200 -> 100 degC: 60 kW to C1, then 40 kW to C2.
    network = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1), ("H1", "C2", 2)],
        hot_utility="HU",
        cold_utility="CU",
    )
    first, second = network.exchangers
    states = (
        first.period_states[0].model_copy(
            update={
                "active": True,
                "duty": 60.0,
                "source_inlet_temperature": 200.0 + first_hot_shift,
                "source_outlet_temperature": 140.0 + first_hot_shift,
                "sink_inlet_temperature": 50.0,
                "sink_outlet_temperature": 110.0,
            }
        ),
        second.period_states[0].model_copy(
            update={
                "active": True,
                "duty": 40.0,
                "source_inlet_temperature": 140.0,
                "source_outlet_temperature": 100.0,
                "sink_inlet_temperature": 40.0,
                "sink_outlet_temperature": 80.0,
            }
        ),
    )
    return network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(update={"period_states": (state,), "area": None})
                for exchanger, state in zip((first, second), states, strict=True)
            ),
            "source_metadata": {
                "hot_stream_heat_capacity_flowrates": [1.0],
                "hot_stream_supply_temperatures": [200.0],
                "hot_stream_target_temperatures": [100.0],
                "cold_stream_heat_capacity_flowrates": [1.0, 1.0],
                "cold_stream_supply_temperatures": [50.0, 40.0],
                "cold_stream_target_temperatures": [110.0, 80.0],
            },
            "solver_axis_metadata": {
                "axis_maps": {
                    "hot_process_streams": {"H1": 0},
                    "cold_process_streams": {"C1": 0, "C2": 1},
                }
            },
        }
    )


def test_an_exchanger_moved_off_its_stream_fails():
    assert not any(
        "stream H1" in f for f in verify_network_feasibility(_two_in_series())
    )

    failures = verify_network_feasibility(_two_in_series(first_hot_shift=50.0))

    assert any("stream H1" in failure and "250" in failure for failure in failures)
