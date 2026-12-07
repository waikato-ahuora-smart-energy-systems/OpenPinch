"""An exchanger on a segmented stream holds its approach at a segment
boundary (review finding 39).

The fixed-structure model held the interior approach on rounded profiles, so
an exchanger could close 2.13 K inside against a 2.5 K floor, and
verification read only the two end approaches and passed it.
"""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    _check_minimum_approach,
)
from OpenPinch.domain.enums import HeatExchangerKind


def _slice(hot_in, hot_out, cold_in, cold_out):
    return SimpleNamespace(
        period="0",
        hot_inlet_temperature=hot_in,
        hot_outlet_temperature=hot_out,
        cold_inlet_temperature=cold_in,
        cold_outlet_temperature=cold_out,
    )


def test_verification_reads_the_approach_at_a_segment_boundary() -> None:
    # Ends at 5 K and 4 K; the hot stream's condensing boundary at 100 degC
    # meets the cold stream at 97.87 degC.
    exchanger = SimpleNamespace(
        exchanger_id="E1",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream="C1",
        state=lambda period: SimpleNamespace(
            active=True, approach_temperatures=(5.0, 4.0)
        ),
        segment_area_contributions=(
            _slice(110.0, 100.0, 97.87, 105.0),
            _slice(100.0, 90.0, 86.0, 97.87),
        ),
    )
    network = SimpleNamespace(
        source_metadata={"minimum_recovery_approach": 2.5},
        exchangers=(exchanger,),
        period_ids=("0",),
    )

    failures = _check_minimum_approach(network, "0")

    assert any("E1 minimum approach 2.13" in reason for reason in failures)


def test_verification_reads_the_temperatures_over_recorded_approaches() -> None:
    # Review finding 76 (G-HENR-6): with the cold side moved up so the true
    # approach is 1 K and the recorded approaches left at 10 K, verification
    # read the record and passed the match.
    state = SimpleNamespace(
        active=True,
        approach_temperatures=(10.0, 10.0),
        source_inlet_temperature=150.0,
        source_outlet_temperature=110.0,
        sink_inlet_temperature=100.0,
        sink_outlet_temperature=149.0,
    )
    exchanger = SimpleNamespace(
        exchanger_id="E1",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream="C1",
        state=lambda period: state,
        segment_area_contributions=(),
    )
    network = SimpleNamespace(
        source_metadata={"minimum_recovery_approach": 2.5},
        exchangers=(exchanger,),
        period_ids=("0",),
    )

    failures = _check_minimum_approach(network, "0")

    assert any("E1 minimum approach 1 " in reason for reason in failures)
