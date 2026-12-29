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


def _output(delivered):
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


def _targets(monkeypatch, shared):
    """``retrofit_heat_pumps`` over two periods, a quarter and three
    quarters of the year, its heaters on steam at 10 and 20 $/kW/y, both
    shared designs ``shared``."""
    profile = (
        np.array([120.0, 80.0, 40.0]),
        np.array([0.0, -500.0, -1000.0]),
        np.array([1500.0, 800.0, 0.0]),
    )
    monkeypatch.setattr(heat_pump_targets, "_solved", lambda network: True)
    monkeypatch.setattr(
        heat_pump_targets, "_require_every_stream", lambda problem, network: None
    )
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
            config=Configuration(),
            weights=[0.25, 0.75],
            targets={},
            subzones={},
            type="Process Zone",
            dt_cont_multiplier=1.0,
        ),
    )
    return heat_pump_targets.retrofit_heat_pumps(
        problem, SimpleNamespace(exchangers=[])
    )


def test_the_years_objective_and_cost_are_the_shared_designs(monkeypatch):
    # A payback-ranked shared design: 3 years over the year, and 50,000 $/y
    # in all.
    shared = SimpleNamespace(
        period_outputs={"a": _output(400.0), "b": _output(900.0)},
        obj=3.0,
        objective="payback",
        objective_unit="y",
        weighted_output={"hpr_total_annualized_cost": 5e4},
    )

    targets = _targets(monkeypatch, shared)

    year, summer = targets.as_piped, targets.periods["a"].as_piped
    assert (
        year.objective,
        year.objective_name,
        year.objective_unit,
        year.total_annualized_cost,
        (summer.objective_name, summer.objective_unit),
    ) == (3.0, "payback", "y", 5e4, ("payback", "y"))


def test_a_networks_targets_over_its_periods_are_its_years(monkeypatch):
    # One machine over two periods: 400 kW delivered a quarter of the year
    # at steam's 10 $/kW/y, 900 kW the rest at 20. Each period is priced at
    # its own, and the targets on top are the year's at those shares.
    shared = SimpleNamespace(period_outputs={"a": _output(400.0), "b": _output(900.0)})

    targets = _targets(monkeypatch, shared)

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
