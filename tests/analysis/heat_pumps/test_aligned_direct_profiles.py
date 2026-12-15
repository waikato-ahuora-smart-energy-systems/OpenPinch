"""Each period's direct cascade on one temperature grid, for a profile
target shared by every period (a retrofit's ideal heat pump, adoption row
7b)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import OpenPinch.analysis.heat_pumps._multiperiod.preparation as hp_preparation
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.zone import Zone


def _pt(T, H_cold, H_hot):
    return ProblemTable(
        {
            ProblemTableLabel.T: T,
            ProblemTableLabel.H_NET: np.asarray(H_cold) + np.asarray(H_hot),
            ProblemTableLabel.H_NET_COLD: H_cold,
            ProblemTableLabel.H_NET_HOT: H_hot,
            ProblemTableLabel.H_NET_A: np.asarray(H_cold) + np.asarray(H_hot),
        }
    )


def test_each_periods_direct_profile_lies_on_one_grid(monkeypatch):
    zone = Zone(
        config=Configuration(
            options={
                "PROBLEM_PERIOD_IDS": ["p0", "p1"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
            }
        )
    )
    tables = {
        "p0": _pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
        "p1": _pt([140.0, 90.0, 60.0], [130.0, 40.0, 0.0], [0.0, -20.0, -80.0]),
    }
    monkeypatch.setattr(
        hp_preparation,
        "_compute_hpr_base_target_for_period",
        lambda *, zone, period_args, is_direct: SimpleNamespace(
            pt=tables[period_args["period_id"]]
        ),
    )

    profiles = hp_preparation.aligned_direct_profiles(zone)

    grid = [140.0, 120.0, 90.0, 60.0]
    assert {period: list(T) for period, (T, _hot, _cold) in profiles.items()} == {
        "p0": grid,
        "p1": grid,
    }
