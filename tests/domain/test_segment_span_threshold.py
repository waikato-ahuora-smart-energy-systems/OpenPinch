"""A segment is either counted by the cascade or refused, never dropped.

Validation accepted a segment spanning more than 1e-6 K, but the cascade
counts a stream in an interval only past 1e-5 K of overlap, so a 1,000 kW
latent segment over 5e-6 K vanished: the hot composite read 250 kW, not
1,250, and the targets 250 / 0, not 0 / 750, with no warning (review
finding 17, G-CORE/s32_segment_plateau_span.py).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _value(value, unit):
    return {"value": value, "unit": unit}


def _steam(plateau: float) -> dict:
    return {
        "zone": "P",
        "name": "Steam",
        "dt_cont": _value(5, "delta_degC"),
        "segments": [
            {
                "t_supply": _value(150, "degC"),
                "t_target": _value(100, "degC"),
                "heat_flow": _value(100, "kW"),
            },
            {
                "t_supply": _value(100, "degC"),
                "t_target": _value(100 - plateau, "degC"),
                "heat_flow": _value(1000, "kW"),
            },
            {
                "t_supply": _value(100 - plateau, "degC"),
                "t_target": _value(60, "degC"),
                "heat_flow": _value(150, "kW"),
            },
        ],
    }


@pytest.mark.parametrize("plateau", [5e-6, 1e-5])
def test_a_segment_too_narrow_for_the_cascade_is_refused(plateau):
    # 1e-5 K exactly passed validation at 1.00000000003e-5 and lost its duty
    # once the shift by the contribution rounded it under the threshold.
    with pytest.raises(ValueError, match="non-zero temperature range"):
        PinchProblem(
            {
                "streams": [
                    _steam(plateau),
                    {
                        "zone": "P",
                        "name": "C1",
                        "t_supply": 20,
                        "t_target": 80,
                        "heat_flow": 500,
                        "dt_cont": 5,
                    },
                ],
                "utilities": [],
            }
        )


def test_a_segmented_streams_contribution_and_coefficient_reach_its_segments():
    # Review finding 20 (E-PKG/s06_segmented_dtcont.py): the constructor
    # applied only the price to its segments; they came out at contribution
    # 0 and coefficient 1. The JSON input path was right.
    from OpenPinch.domain._stream.segment import StreamSegment
    from OpenPinch.domain.stream import Stream

    stream = Stream(
        name="H1",
        segments=[
            StreamSegment(
                supply_temperature=200.0, target_temperature=150.0, heat_flow=100.0
            ),
            StreamSegment(
                supply_temperature=150.0, target_temperature=100.0, heat_flow=50.0
            ),
        ],
        delta_t_contribution=5.0,
        heat_transfer_coefficient=2.0,
    )

    assert [float(s.delta_t_contribution) for s in stream.segments] == [5.0, 5.0]
    assert [float(s.heat_transfer_coefficient) for s in stream.segments] == [2.0, 2.0]
