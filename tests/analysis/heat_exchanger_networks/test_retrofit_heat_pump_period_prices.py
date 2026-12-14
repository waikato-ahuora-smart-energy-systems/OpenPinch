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


def test_a_sides_emission_factor_in_a_period_is_its_accounted_one_then():
    # Cooling water rejected through the ambient sink is accounted at the
    # sink's factor in each period: 0 in the first, 0.2 in the second.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
        _utility_factor,
    )
    from OpenPinch.analysis.targeting.utilities import ACCOUNTED_EMISSION_FACTOR

    water = SimpleNamespace(emission_factor=0.3)
    setattr(water, ACCOUNTED_EMISSION_FACTOR, (0.0, 0.2))
    problem = SimpleNamespace(
        master_zone=SimpleNamespace(hot_utilities={}, cold_utilities={"CW": water})
    )
    arrays = SimpleNamespace(
        arrays={"cu_cost_period": [[5.0], [5.0]]},
        axis_maps={"cold_utilities": {"CW": 0}},
        utility_identities={"cold_utilities": ["CW"]},
    )
    cooler = SimpleNamespace(
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="H1",
        sink_stream="CW",
        period_states=[SimpleNamespace(duty=80.0), SimpleNamespace(duty=80.0)],
    )
    network = SimpleNamespace(exchangers=[cooler])

    assert _utility_factor(problem, arrays, network, "cold", period=1) == (
        pytest.approx(0.2)
    )
