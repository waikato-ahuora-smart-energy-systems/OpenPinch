"""A cogeneration target's power credit and the heat behind it (adoption plan
row 13, gap 20, decision 1; row S6.1 of 0.14.0).

The turbine's shaft work is worth ``POWER_ELE_PRICE`` at its effective
price (carbon at ``COSTING_ELE_EMISSION_FACTOR``), as ORC power is. The heat
behind it costs and emits what the steam the turbine feeds at its top (its
hottest stage's utility) does for a process.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import OpenPinch.analysis.power.service as pca
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection


class _TurbineOf100kW:
    """A turbine solve that makes 100 kW of shaft work."""

    result = None

    def solve(self, *_args, **_kwargs):
        details = {"overall_efficiency": 0.7, "converged": True, "diagnostics": []}
        return 100.0, details


def _steam(name, temperature, *, price, factor=0.0):
    return Stream(
        name=name,
        supply_temperature=temperature,
        target_temperature=temperature - 0.5,
        heat_flow=200.0,
        price=price,
        emission_factor=factor,
        is_process_stream=False,
    )


def _target(options, *utilities):
    hot = StreamCollection()
    for utility in utilities:
        hot.add(utility)
    return SimpleNamespace(
        name="DI",
        config=Configuration(options=options),
        hot_utilities=hot,
        period_id=None,
        period_ids=None,
        power_value_change=None,
        power_emissions_change=None,
    )


def _amount(value):
    return None if value is None else value.value


@pytest.fixture
def turbine_of_100_kw(monkeypatch):
    monkeypatch.setattr(pca, "MultiStageSteamTurbine", _TurbineOf100kW)
    monkeypatch.setattr(pca, "_result_with_utility_indices", lambda r, _i: r)


def test_the_heat_behind_the_power_costs_what_the_steam_costs_a_process(
    turbine_of_100_kw,
):
    # Row S6.1, decided by the user on 30 December 2026: a price of steam is
    # a price of heat delivered and pays for the boiler already, so the
    # turbine's heat is no longer divided by a boiler efficiency of 0.85.
    # 100 kW at the default 100 $/MWh, less 100 kW of heat at the top
    # steam's 20 $/MWh, over 1000 h.
    target = _target(
        {"COSTING_ANNUAL_OP_TIME": 1000.0},
        _steam("LPS", 130.0, price=5.0),
        _steam("MPS", 180.0, price=20.0),
    )

    out = pca.get_power_cogeneration_above_pinch(target)

    assert _amount(out.power_value_change) == pytest.approx(
        (100.0 * 100.0 - 100.0 * 20.0) * 1000.0 / 1000.0
    )


def test_the_turbines_co2_change_is_its_steams_less_the_grid_power_it_displaces(
    turbine_of_100_kw,
):
    # Row S6.1: the 100 kW of heat behind the power emits the top steam's own
    # 0.2 kg/kWh, not that over a boiler efficiency; grid: 100 kW at 0.5
    # kg/kWh; over 1000 h, in t/y.
    target = _target(
        {"COSTING_ANNUAL_OP_TIME": 1000.0, "COSTING_ELE_EMISSION_FACTOR": 0.5},
        _steam("MPS", 180.0, price=20.0, factor=0.2),
    )

    out = pca.get_power_cogeneration_above_pinch(target)

    assert _amount(out.power_emissions_change) == pytest.approx(
        (100.0 * 0.2 - 100.0 * 0.5) * 1000.0 / 1000.0
    )


def test_a_targets_results_row_reports_the_turbines_value_and_co2_change():
    from OpenPinch.domain.enums import ProblemTableLabel, TargetType
    from OpenPinch.domain.problem_table import ProblemTable
    from OpenPinch.domain.targets import IndirectIntegrationTarget
    from OpenPinch.domain.value import Value
    from OpenPinch.presentation.reporting.thermal import indirect_result

    target = IndirectIntegrationTarget(
        zone_name="Site",
        type=TargetType.II.value,
        parent_zone=None,
        config=Configuration(),
        pt=ProblemTable({ProblemTableLabel.T: [180.0, 140.0]}),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
        hot_utility_target=0.0,
        cold_utility_target=0.0,
        heat_recovery_target=0.0,
        power_value_change=Value(500.0, "$/y"),
        power_emissions_change=Value(-3.0, "t/y"),
    )

    row = indirect_result(target)

    assert (row.power_value_change, row.power_emissions_change) == (
        Value(500.0, "$/y"),
        Value(-3.0, "t/y"),
    )
