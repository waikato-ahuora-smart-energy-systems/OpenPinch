"""Verification tolerances scale with the stream (review finding 44).

Duty and balance checks allowed 1 kW whatever the stream, so on streams of
a few kW (the packaged zonal_site's Food Plant: 0.29 to 32 kW) a recovery cut
by 0.9 of 3.066 kW or a tripled 0.294 kW duty passed. The tolerance is now a
share of the stream's own load, with a small absolute floor, and never wider
than the old 1 kW.
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _one_match(duty: float, *, load: float = 3.0) -> HeatExchangerNetwork:
    network = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1)], hot_utility="HU", cold_utility="CU"
    )
    (exchanger,) = network.exchangers
    state = exchanger.period_states[0].model_copy(update={"duty": duty, "active": True})
    return network.model_copy(
        update={
            "exchangers": (
                exchanger.model_copy(update={"period_states": (state,), "area": 1.0}),
            ),
            "source_metadata": {
                "hot_stream_total_duties": [load],
                "cold_stream_total_duties": [load],
            },
            "solver_axis_metadata": {
                "axis_maps": {
                    "hot_process_streams": {"H1": 0},
                    "cold_process_streams": {"C1": 0},
                }
            },
        }
    )


def test_a_small_streams_heat_balance_fails_on_a_share_of_its_load():
    assert verify_network_feasibility(_one_match(3.0)) == ()

    failures = verify_network_feasibility(_one_match(2.1))

    assert any("hot stream H1 heat removed" in failure for failure in failures)
    assert any("cold stream C1 heat added" in failure for failure in failures)


def test_an_exchangers_heat_balance_fails_on_a_share_of_its_streams_load():
    # The temperatures give 0.1 kW/K * 30 K = 3 kW on each side; the duty
    # says 2.1 kW. The stream loads are left out, so only the exchanger's
    # own balance can catch it.
    network = _one_match(2.1)
    (exchanger,) = network.exchangers
    state = exchanger.period_states[0].model_copy(
        update={
            "source_inlet_temperature": 100.0,
            "source_outlet_temperature": 70.0,
            "sink_inlet_temperature": 20.0,
            "sink_outlet_temperature": 50.0,
        }
    )
    network = network.model_copy(
        update={
            "exchangers": (exchanger.model_copy(update={"period_states": (state,)}),),
            "source_metadata": {
                "hot_stream_heat_capacity_flowrates": [0.1],
                "cold_stream_heat_capacity_flowrates": [0.1],
                "hot_stream_supply_temperatures": [100.0],
                "hot_stream_target_temperatures": [70.0],
                "cold_stream_supply_temperatures": [20.0],
                "cold_stream_target_temperatures": [50.0],
            },
        }
    )

    failures = verify_network_feasibility(network)

    assert any("source heat balance 3 does not match duty 2.1" in f for f in failures)
    assert any("sink heat balance 3 does not match duty 2.1" in f for f in failures)


def test_a_small_exchanger_with_no_area_fails():
    network = _one_match(0.5, load=0.5)
    (exchanger,) = network.exchangers
    network = network.model_copy(
        update={"exchangers": (exchanger.model_copy(update={"area": None}),)}
    )

    assert verify_network_feasibility(network) == (
        "recovery:H1->C1:S1 has positive duty but no positive area",
    )


def test_a_small_exchangers_area_is_checked():
    # 0.5 kW across a 50 K mean with U = 0.5 kW/m2K needs 0.02 m2.
    network = _one_match(0.5, load=0.5)
    (exchanger,) = network.exchangers
    state = exchanger.period_states[0].model_copy(
        update={
            "source_inlet_temperature": 100.0,
            "source_outlet_temperature": 70.0,
            "sink_inlet_temperature": 20.0,
            "sink_outlet_temperature": 50.0,
        }
    )
    network = network.model_copy(
        update={
            "exchangers": (
                exchanger.model_copy(update={"period_states": (state,), "area": 0.001}),
            ),
            "source_metadata": {
                **network.source_metadata,
                "hot_stream_heat_transfer_coefficients": [1.0],
                "cold_stream_heat_transfer_coefficients": [1.0],
            },
        }
    )

    assert verify_network_feasibility(network) == (
        "recovery:H1->C1:S1 area 0.001 is below required area 0.02",
    )


def test_a_small_networks_summary_totals_are_checked_on_its_load():
    network = _one_match(3.0)
    network = network.model_copy(update={"summary_metrics": {"recovery_load": 2.5}})

    assert verify_network_feasibility(network) == (
        "recovery_load summary 2.5 does not match exchanger duty total 3",
    )
