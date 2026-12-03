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


def test_a_segment_split_by_another_streams_end_keeps_its_duty():
    # A 15e-6 K latent segment passes validation, but a cold stream ending
    # inside it at 100.000008 degC split it into two intervals narrower than
    # the cascade's 1e-5 K overlap test, and both dropped it: the segment is
    # counted in every interval it covers (raised by the review of #622).
    hot = _steam(15e-6)
    hot["dt_cont"] = _value(0.0, "delta_degC")
    hot["segments"][1]["t_target"] = _value(100.0, "degC")
    hot["segments"][1]["t_supply"] = _value(100.000015, "degC")
    hot["segments"][0]["t_target"] = _value(100.000015, "degC")
    hot["segments"][2]["t_supply"] = _value(100.0, "degC")
    target = PinchProblem(
        {
            "streams": [
                hot,
                {
                    "zone": "P",
                    "name": "C1",
                    "t_supply": 20,
                    "t_target": 100.000008,
                    "heat_flow": 500,
                    "dt_cont": 0,
                },
            ],
            "utilities": [],
        }
    ).target.direct_heat_integration()

    from OpenPinch.domain.enums import ProblemTableLabel

    assert float(target.pt[ProblemTableLabel.H_HOT][0]) == pytest.approx(1250.0)


def test_a_none_argument_leaves_the_segments_their_own_values():
    # None means not given, as on a flat stream; it overwrote every
    # segment's coefficient and the profile was refused (raised by the
    # review of #622).
    from OpenPinch.domain._stream.segment import StreamSegment
    from OpenPinch.domain.stream import Stream

    stream = Stream(
        name="H1",
        segments=[
            StreamSegment(
                supply_temperature=200.0,
                target_temperature=150.0,
                heat_flow=100.0,
                delta_t_contribution=3.0,
                heat_transfer_coefficient=4.0,
            ),
            StreamSegment(
                supply_temperature=150.0,
                target_temperature=100.0,
                heat_flow=50.0,
                delta_t_contribution=3.0,
                heat_transfer_coefficient=4.0,
            ),
        ],
        delta_t_contribution=None,
        heat_transfer_coefficient=None,
    )

    assert [float(s.delta_t_contribution) for s in stream.segments] == [3.0, 3.0]
    assert [float(s.heat_transfer_coefficient) for s in stream.segments] == [4.0, 4.0]
