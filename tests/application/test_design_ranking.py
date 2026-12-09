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
        machine="HP", condenser_duty=176.0, cop=2.9, free=SimpleNamespace(passes=13)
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
        "utility_cost",
        "units",
        "heat_pump",
        "heat_pump_condenser_kW",
        "heat_pump_cop",
        "heat_pump_free_passes",
    ]
    assert frame["rank"].tolist() == [1, 2]
    assert frame.loc[1, "heat_pump"] == "HP"
    assert frame.loc[1, "heat_pump_condenser_kW"] == pytest.approx(176.0)
    assert pd.isna(frame.loc[0, "heat_pump"])
    assert len(design.ranking(1)) == 1
