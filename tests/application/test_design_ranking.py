"""A design's ranking as a table.

Wave 11 (user, 2026-12-10): tables are methods on the results. The
tutorials read ``design.top(n)`` field by field.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from OpenPinch.application._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from OpenPinch.domain.enums import HeatExchangerKind


def _outcome(method, multiplier, cost, units, machine=None):
    exchangers = [
        SimpleNamespace(
            kind=HeatExchangerKind.RECOVERY,
            period_states=[SimpleNamespace(duty=10.0, active=True)],
        )
        for _ in range(units)
    ]
    return SimpleNamespace(
        task=SimpleNamespace(method=method, dt_cont_multiplier=multiplier),
        network=SimpleNamespace(
            total_annual_cost=cost,
            capital_cost=0.4 * cost,
            utility_cost=0.6 * cost,
            exchangers=exchangers,
            heat_pumps=() if machine is None else (machine,),
        ),
    )


def test_a_designs_ranking_as_a_table(monkeypatch):
    machine = SimpleNamespace(
        machine="HP",
        asked_load=750.0,
        load=176.0,
        condenser_duty=176.0,
        cop=2.9,
        free=SimpleNamespace(passes=13),
        annual_capital_cost=0.0,
        rejected_heat=0.0,
        rejected_heat_emission_factor=0.0,
    )
    outcomes = (
        _outcome("network_evolution_method", 1.0, 300_000.0, 5),
        _outcome("network_evolution_method", 1.0, 322_668.0, 6, machine),
    )
    monkeypatch.setattr(
        "OpenPinch.analysis.heat_exchanger_networks.results.selection.ranked_networks",
        lambda result, n=None: outcomes[:n],
    )
    design = HeatExchangerNetworkDesignView(result=object())

    frame = design.ranking()

    assert list(frame.columns) == [
        "rank",
        "method",
        "dt_cont_multiplier",
        "total_annual_cost",
        "capital_cost",
        "machine_capital_cost",
        "utility_cost",
        "utility_emissions",
        "units",
        "heat_pump",
        "heat_pump_asked_load_kW",
        "heat_pump_load_kW",
        "heat_pump_condenser_kW",
        "heat_pump_cop",
        "heat_pump_free_passes",
    ]
    assert frame["rank"].tolist() == [1, 2]
    assert frame.loc[1, "heat_pump"] == "HP"
    # The load asked for beside the one the network's machine serves.
    assert frame.loc[1, "heat_pump_asked_load_kW"] == pytest.approx(750.0)
    assert frame.loc[1, "heat_pump_load_kW"] == pytest.approx(176.0)
    assert frame.loc[1, "heat_pump_condenser_kW"] == pytest.approx(176.0)
    assert pd.isna(frame.loc[0, "heat_pump"])
    assert len(design.ranking(1)) == 1


def test_a_ranking_rows_parts_add_up_to_its_total(monkeypatch):
    # Review G-HPN-19: 33,135 $/y of the machines stood in no column.
    machines = [
        SimpleNamespace(
            machine=name,
            asked_load=500.0,
            load=500.0,
            condenser_duty=500.0,
            cop=4.27,
            free=None,
            annual_capital_cost=capital,
            rejected_heat=0.0,
            rejected_heat_emission_factor=0.0,
        )
        for name, capital in (("HP", 20_000.0), ("HP2", 13_135.0))
    ]
    outcome = _outcome("network_evolution_method", 1.0, 223_335.0, 5)
    outcome.network.capital_cost = 11_549.0
    outcome.network.utility_cost = 178_651.0
    outcome.network.heat_pumps = tuple(machines)
    monkeypatch.setattr(
        "OpenPinch.analysis.heat_exchanger_networks.results.selection.ranked_networks",
        lambda result, n=None: (outcome,),
    )

    row = HeatExchangerNetworkDesignView(result=object()).ranking().iloc[0]

    assert row["machine_capital_cost"] == pytest.approx(33_135.0)
    assert row[
        ["utility_cost", "capital_cost", "machine_capital_cost"]
    ].sum() == pytest.approx(row["total_annual_cost"])


def test_the_ranking_shows_the_multiplier_a_network_was_designed_at(monkeypatch):
    # A network whose duties were solved again (a freed heat pump's) comes
    # from a task at the multiplier times the approach share; the network
    # records the multiplier it was designed at.
    outcome = _outcome("network_evolution_method", 0.25, 300_000.0, 5)
    outcome.network.summary_metrics = {"dt_cont_multiplier": 1.0}
    monkeypatch.setattr(
        "OpenPinch.analysis.heat_exchanger_networks.results.selection.ranked_networks",
        lambda result, n=None: (outcome,),
    )

    frame = HeatExchangerNetworkDesignView(result=object()).ranking()

    assert frame.loc[0, "dt_cont_multiplier"] == 1.0


def test_a_freed_network_shows_the_multiplier_of_its_call(monkeypatch):
    """Review G-HENS-4: a freed heat pump network's fixed solve records the
    multiplier times the share (0.25) for later ratings; the ranking shows
    the call's 1.0, which the network keeps beside it."""
    outcome = _outcome("network_evolution_method", 0.25, 300_000.0, 5)
    outcome.network.summary_metrics = {
        "dt_cont_multiplier": 0.25,
        "min_exchanger_approach_share": 1.0,
    }
    outcome.network.source_metadata = {"design_dt_cont_multiplier": 1.0}
    monkeypatch.setattr(
        "OpenPinch.analysis.heat_exchanger_networks.results.selection.ranked_networks",
        lambda result, n=None: (outcome,),
    )

    frame = HeatExchangerNetworkDesignView(result=object()).ranking()

    assert frame.loc[0, "dt_cont_multiplier"] == 1.0
