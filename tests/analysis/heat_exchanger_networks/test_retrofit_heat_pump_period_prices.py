"""A retrofit heat pump over several periods is priced period by period.

Adoption row 7 (gap 12, Q7 answered 2026-12-15): the network prices a
retrofit's heat pump is sized at were the first period's in every period;
each period now takes its own, from the utilities its heaters and coolers
use in that period.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    _utility_price,
)
from OpenPinch.domain.enums import HeatExchangerKind


def _heater(name, duties):
    return SimpleNamespace(
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream=name,
        sink_stream="C1",
        period_states=[SimpleNamespace(duty=duty) for duty in duties],
    )


def test_a_sides_price_in_a_period_is_its_utilities_in_that_period():
    # Steam at 10 $/kW/y in the first period and 100 in the second, the
    # heater drawing it in both: the second period's price is 100.
    arrays = SimpleNamespace(
        arrays={"hu_cost_period": [[10.0, 40.0], [100.0, 40.0]]},
        axis_maps={"hot_utilities": {"HU": 0, "HP": 1}},
    )
    network = SimpleNamespace(exchangers=[_heater("HU", (50.0, 50.0))])

    assert _utility_price(arrays, network, "hot", period=1) == pytest.approx(100.0)
