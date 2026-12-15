"""A network of several periods reports one shared machine per target.

Adoption row 7b (user, 2026-12-16): ``retrofit_heat_pumps`` reports the
ideal and the as-piped target each as one machine over every period, each
period at its own prices, and the year's on top.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.domain.configuration import Configuration


def test_a_networks_targets_over_its_periods_are_its_years(monkeypatch):
    # One machine over two periods: 400 kW delivered a quarter of the year
    # at steam's 10 $/kW/y, 900 kW the rest at 20. Each period is priced at
    # its own, and the targets on top are the year's at those shares.
    profile = (
        np.array([120.0, 80.0, 40.0]),
        np.array([0.0, -500.0, -1000.0]),
        np.array([1500.0, 800.0, 0.0]),
    )

    def output(delivered):
        return {
            "Q_cond": np.array([delivered]),
            "Q_evap": np.array([0.8 * delivered]),
            "Q_amb_hot": 0.0,
            "w_net": 0.2 * delivered,
            "cop_h": 5.0,
            "T_cond": np.array([90.0]),
            "T_evap": np.array([20.0]),
            "obj": 1.0,
        }

    shared = SimpleNamespace(period_outputs={"a": output(400.0), "b": output(900.0)})
    monkeypatch.setattr(heat_pump_targets, "_solved", lambda network: True)
    monkeypatch.setattr(
        heat_pump_targets,
        "aligned_direct_profiles",
        lambda zone: {"a": profile, "b": profile},
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "as_piped_period_profiles",
        lambda *a, **k: {"a": profile, "b": profile},
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **kwargs: shared,
    )
    monkeypatch.setattr(heat_pump_targets, "_relieved_prices", lambda *a, **k: {})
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
            config=Configuration(), weights=[0.25, 0.75], targets={}
        ),
    )

    targets = heat_pump_targets.retrofit_heat_pumps(
        problem, SimpleNamespace(exchangers=[])
    )

    periods = targets.periods
    assert (
        periods["b"].as_piped.hot_utility_price,
        targets.as_piped.operating_cost_after,
    ) == pytest.approx(
        (
            20.0,
            0.25 * periods["a"].as_piped.operating_cost_after
            + 0.75 * periods["b"].as_piped.operating_cost_after,
        )
    )
