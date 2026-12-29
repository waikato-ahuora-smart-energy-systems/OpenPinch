"""Coolers one after another on one stream and one utility are one exchanger.

A stage-wise model puts a cooler after every stage and one at the stream's
end, and takes a sliding utility in slices, a cooler a slice. A refrigerator's
condenser of 626 kW on cooling water from 18 to 23 degC came out as 250 and
376 kW in a row, one exchanger too many for it (join check J1 of S4).
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.coolers_in_a_row import (
    with_coolers_joined,
)
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

CONDENSER = "P.HP_H1"


def _on_the_condenser(sink, stage, *states, area=10.0):
    """An exchanger of the condenser, in each period of ``states`` its duty,
    the condenser's temperatures in and out and the ``sink``'s."""
    recovery = sink == "P.Wash"
    return HeatExchanger(
        exchanger_id=f"{CONDENSER}->{sink}:S{stage}",
        kind=HeatExchangerKind.RECOVERY if recovery else HeatExchangerKind.COLD_UTILITY,
        source_stream=CONDENSER,
        sink_stream=sink,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process if recovery else StreamID.Utility,
        stage=stage,
        period_states=tuple(
            {
                "period_id": str(period),
                "period_idx": period,
                "duty": duty,
                "active": duty > 0.0,
                "source_inlet_temperature": hot_in,
                "source_outlet_temperature": hot_out,
                "sink_inlet_temperature": cold_in,
                "sink_outlet_temperature": cold_out,
                "approach_temperatures": (hot_in - cold_out, hot_out - cold_in),
            }
            for period, (duty, hot_in, hot_out, cold_in, cold_out) in enumerate(states)
        ),
        area=area,
    )


def _joined(*exchangers):
    network = HeatExchangerNetwork(
        exchangers=exchangers,
        summary_metrics={
            "cold_utility_units": sum(e.stage != 1 for e in exchangers),
            "total_units": len(exchangers),
        },
    )
    return with_coolers_joined(network, {CONDENSER})


def test_the_slices_of_one_cooling_water_at_the_streams_end_are_one_cooler():
    # The slices are given as synthesis gives them, the coldest first.
    joined = _joined(
        _on_the_condenser("P.Wash", 1, (600.0, 40.0, 34.0, 15.0, 30.0)),
        _on_the_condenser("CW", None, (200.0, 31.0, 29.0, 18.0, 20.0), area=5.0),
        _on_the_condenser("CW", None, (300.0, 34.0, 31.0, 20.0, 23.0), area=8.0),
    )

    recovery, cooler = joined.exchangers
    (state,) = cooler.period_states
    assert recovery.kind is HeatExchangerKind.RECOVERY
    assert (cooler.sink_stream, cooler.stage) == ("CW", None)
    assert (state.duty, state.active) == (500.0, True)
    assert (state.source_inlet_temperature, state.source_outlet_temperature) == (
        34.0,
        29.0,
    )
    assert (state.sink_inlet_temperature, state.sink_outlet_temperature) == (18.0, 23.0)
    assert state.approach_temperatures == pytest.approx((11.0, 11.0))
    assert cooler.area == pytest.approx(13.0)
    assert joined.summary_metrics == {"cold_utility_units": 1, "total_units": 2}


def test_only_coolers_with_nothing_between_them_are_joined():
    """Down the stream: cooler, cooler, match, cooler on the same water, then
    one on another utility, and one that never runs."""
    joined = _joined(
        _on_the_condenser("CW", 1, (100.0, 40.0, 39.0, 18.0, 23.0)),
        _on_the_condenser("CW", 2, (100.0, 39.0, 38.0, 18.0, 23.0)),
        _on_the_condenser("P.Wash", 3, (300.0, 38.0, 35.0, 15.0, 30.0)),
        _on_the_condenser("CW", 3, (100.0, 35.0, 34.0, 18.0, 23.0)),
        _on_the_condenser("CW", None, (0.0, 34.0, 34.0, 18.0, 18.0)),
        _on_the_condenser("Brine", None, (100.0, 34.0, 33.0, -5.0, -3.0)),
    )

    assert [
        (one.sink_stream, one.stage, one.period_states[0].duty)
        for one in joined.exchangers
    ] == [
        ("CW", 2, 200.0),
        ("P.Wash", 3, 300.0),
        ("CW", 3, 100.0),
        ("CW", None, 0.0),
        ("Brine", None, 100.0),
    ]


def test_a_row_is_read_period_by_period_from_the_coolers_that_run():
    """The first cooler is idle in the first period and the last one in the
    second. With nothing after it the one cooler stands at the stream's end,
    and it is on the whole water, not on the last one's slice of it."""
    first = _on_the_condenser(
        "CW", 1, (0.0, 40.0, 38.0, 20.0, 23.0), (100.0, 40.0, 39.0, 20.0, 23.0)
    )
    last = _on_the_condenser(
        "CW", 2, (200.0, 38.0, 36.0, 18.0, 20.0), (0.0, 39.0, 36.0, 18.0, 20.0)
    )

    (cooler,) = _joined(first, last).exchangers

    assert cooler.period_states == (last.period_states[0], first.period_states[1])
    assert cooler.stage is None
    assert cooler.exchanger_id == f"cold-utility:{CONDENSER}->CW"


def test_the_segments_of_a_row_are_all_the_one_coolers():
    # A refrigerant's condenser is in segments, each with its own area.
    def segment(duty, area):
        return {
            "period": "0",
            "hot_segment_identity": "vapour",
            "cold_segment_identity": "CW",
            "duty": duty,
            "hot_inlet_temperature": 40.0,
            "hot_outlet_temperature": 38.0,
            "cold_inlet_temperature": 18.0,
            "cold_outlet_temperature": 23.0,
            "hot_htc": 1.0,
            "cold_htc": 1.0,
            "overall_htc": 0.5,
            "lmtd": 18.0,
            "area": area,
        }

    def cooler(stage, *states, segments):
        plain = _on_the_condenser("CW", stage, *states, area=None)
        return HeatExchanger(
            **plain.model_dump(exclude={"segment_area_contributions"}),
            segment_area_contributions=segments,
        )

    (one,) = _joined(
        cooler(1, (300.0, 40.0, 37.0, 18.0, 23.0), segments=(segment(300.0, 30.0),)),
        cooler(None, (100.0, 37.0, 36.0, 18.0, 23.0), segments=(segment(100.0, 11.0),)),
    ).exchangers

    assert one.segment_duty_by_period == {"0": 400.0}
    assert (one.area, one.segment_design_area) == (41.0, 41.0)
