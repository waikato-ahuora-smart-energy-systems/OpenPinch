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


def test_a_networks_prices_in_a_period_are_that_periods(monkeypatch):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
        heat_pump_targets,
    )
    from OpenPinch.domain.configuration import Configuration

    arrays = SimpleNamespace(
        arrays={
            "hu_cost_period": [[10.0], [100.0]],
            "cu_cost_period": [[5.0], [5.0]],
        },
        axis_maps={"hot_utilities": {"HU": 0}, "cold_utilities": {"CW": 0}},
        utility_identities={"hot_utilities": ["HU"], "cold_utilities": ["CW"]},
    )
    monkeypatch.setattr(
        heat_pump_targets, "problem_to_solver_arrays", lambda *a, **k: arrays
    )
    problem = SimpleNamespace(
        master_zone=SimpleNamespace(
            config=Configuration(),
            hot_utilities={"HU": SimpleNamespace(emission_factor=0.0)},
            cold_utilities={"CW": SimpleNamespace(emission_factor=0.0)},
        )
    )
    network = SimpleNamespace(exchangers=[_heater("HU", (50.0, 50.0))])

    prices = heat_pump_targets._network_prices(problem, network, period=1)

    assert prices["hot_utility_price"] == pytest.approx(100.0)


def test_a_shared_as_piped_heat_pump_is_sized_at_each_periods_prices(monkeypatch):
    # The heaters draw steam at 10 $/kW/y in the first period and 20 in the
    # second, against electricity at 100: heat ratios of 0.1 and 0.2. The
    # shared design took the first period's in both.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
        heat_pump_targets,
    )
    from OpenPinch.domain.configuration import Configuration

    asked = {}
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **kwargs: asked.update(kwargs),
    )
    monkeypatch.setattr(
        heat_pump_targets, "as_piped_period_profiles", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_network_prices",
        lambda problem, network, period=0: {
            "hot_utility_price": 10.0 * (period + 1),
            "cold_utility_price": 5.0,
            "cold_emission_factor": 0.0,
            "electricity_price": 100.0,
        },
    )
    problem = SimpleNamespace(
        period_ids={"a": 0, "b": 1},
        master_zone=SimpleNamespace(
            config=Configuration(),
            weights=[0.5, 0.5],
            type="Process Zone",
            dt_cont_multiplier=1.0,
        ),
    )

    heat_pump_targets.as_piped_heat_pump(problem, SimpleNamespace(exchangers=[]))

    ratios = {
        period: config.costing.hpr_price_ratio_heat_to_ele
        for period, config in asked["config"].items()
    }
    assert ratios == pytest.approx({"a": 0.1, "b": 0.2})


def test_a_shared_profile_target_prices_each_period_at_its_own_configuration(
    monkeypatch,
):
    # Q7: per-period price inputs for the retrofit's network prices. Heat
    # at 0.4 of electricity in one period and 0.9 in the other.
    import numpy as np

    from OpenPinch.analysis.heat_pumps import service
    from OpenPinch.domain.configuration import Configuration

    asked = {}
    monkeypatch.setattr(
        service,
        "get_multiperiod_hpr_targets",
        lambda *, period_cases, **_kwargs: asked.update(
            {case.period_id: case.solver_case.args for case in period_cases}
        ),
    )
    profile = (
        np.array([120.0, 80.0, 40.0]),
        np.array([0.0, -50.0, -100.0]),
        np.array([100.0, 50.0, 0.0]),
    )

    def priced(ratio):
        return Configuration(options={"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": ratio})

    service.compute_shared_profile_heat_pump_target(
        profiles={"a": profile, "b": profile},
        period_ids={"a": 0, "b": 1},
        weights={"a": 0.5, "b": 0.5},
        config={"a": priced(0.4), "b": priced(0.9)},
    )

    assert asked["a"].heat_to_power_ratio == pytest.approx(0.4)
    assert asked["b"].heat_to_power_ratio == pytest.approx(0.9)
