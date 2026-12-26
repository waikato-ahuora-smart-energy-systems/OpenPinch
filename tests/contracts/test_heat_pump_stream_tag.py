"""A process stream can be marked as one side of a heat pump.

A heat pump of a fixed size enters a design as streams: each condenser a
hot stream, each evaporator a cold stream. The mark says which machine a
stream belongs to and its role there, so the design can tell them from
the process's own streams.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from OpenPinch.contracts.input import StreamSchema


def _stream(heat_pump) -> dict:
    return {
        "zone": "Plant",
        "name": "HP_H1",
        "t_supply": 226.0,
        "t_target": 225.99,
        "heat_flow": 750.0,
        "heat_pump": heat_pump,
    }


def test_a_stream_names_its_heat_pump_machine_and_one_of_three_roles():
    with pytest.raises(ValidationError, match="condenser"):
        StreamSchema.model_validate(_stream({"machine": "HP", "role": "compressor"}))

    marked = StreamSchema.model_validate(
        _stream({"machine": "HP", "role": "condenser"})
    )

    assert (marked.heat_pump.machine, marked.heat_pump.role) == ("HP", "condenser")
    assert marked.model_dump(mode="python")["heat_pump"] == {
        "machine": "HP",
        "role": "condenser",
        "placement": "process",
        # The machine's duty, heating by default (row 10.8).
        "duty": "heat_pump",
        # No design point level unless written (W12 row 12.1).
        "level": None,
    }
    for role in ("evaporator", "ambient_source"):
        StreamSchema.model_validate(_stream({"machine": "HP", "role": role}))
    assert StreamSchema.model_validate(_stream(None)).heat_pump is None


def test_a_stream_can_be_the_air_a_condenser_rejects_to():
    # Refrigeration rejects its condenser heat to air; the derived case
    # left that air out, so design could not place it (review finding 38,
    # row 10.7).
    marked = StreamSchema.model_validate(
        _stream({"machine": "HP", "role": "ambient_sink"})
    )

    assert marked.heat_pump.role == "ambient_sink"


def test_a_mark_says_whether_its_machine_heats_or_refrigerates():
    # A refrigerator's condenser heat is a by-product it may reject to cold
    # utility; a heat pump's is its product (row 10.8, decided 2026-12-08).
    default = StreamSchema.model_validate(
        _stream({"machine": "HP", "role": "condenser"})
    )
    refrigerator = StreamSchema.model_validate(
        _stream({"machine": "R1", "role": "condenser", "duty": "refrigeration"})
    )

    assert default.heat_pump.duty == "heat_pump"
    assert refrigerator.heat_pump.duty == "refrigeration"
    with pytest.raises(ValidationError, match="refrigeration"):
        StreamSchema.model_validate(
            _stream({"machine": "R1", "role": "condenser", "duty": "cooling"})
        )
