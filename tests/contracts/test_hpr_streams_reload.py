"""The results JSON of a heat pump target reloads (review finding 32).

``hpr_hot_streams`` and ``hpr_cold_streams`` serialised to column lists but
had no validator back, so ``TargetResults.model_validate_json`` raised on the
JSON of every heat pump or refrigeration target.
"""

from __future__ import annotations

from OpenPinch.contracts.reporting import TargetResults
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection


def _streams(*streams: Stream) -> StreamCollection:
    collection = StreamCollection()
    for stream in streams:
        collection.add(stream)
    return collection


def test_heat_pump_streams_survive_a_json_round_trip() -> None:
    row = TargetResults(
        scope="Site",
        zone_type="Site",
        integration_type="Process",
        target_method="Heat Pump",
        Qh={"value": 100.0, "unit": "kW"},
        Qc={"value": 80.0, "unit": "kW"},
        Qr={"value": 300.0, "unit": "kW"},
        pinch_temp={"hot_temp": 120.0, "cold_temp": 110.0},
        hpr_hot_streams=_streams(
            Stream(
                name="HP_H1",
                supply_temperature=120.0,
                target_temperature=119.0,
                heat_flow=50.0,
                delta_t_contribution=2.5,
                heat_transfer_coefficient=0.8,
                is_process_stream=False,
            )
        ),
        hpr_cold_streams=_streams(
            Stream(
                name="HP_C1",
                supply_temperature=40.0,
                target_temperature=41.0,
                heat_flow=35.0,
                is_process_stream=False,
            )
        ),
    )
    text = row.model_dump_json()

    reloaded = TargetResults.model_validate_json(text)

    assert reloaded.model_dump_json() == text
    assert isinstance(reloaded.hpr_hot_streams, StreamCollection)
