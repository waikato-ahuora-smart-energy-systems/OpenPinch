"""The model's rounding at a latent segment boundary stays within the
rounding of an ordinary heat capacity step (review finding 39).

Rounding a kink displaces about ``step * width / 2`` of heat at the
boundary. Beside a latent segment the step is huge, so a width set only by
the segment's span put 0.5 % of its heat on the wrong side and an exchanger
closed 2.13 K inside against a 2.5 K floor.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.models.thermal_profiles import (
    SMOOTHING_K,
    ThermalProfile,
)


def test_a_latent_boundary_displaces_no_more_heat_than_an_ordinary_step() -> None:
    # Steam: sensible (CP 1) down to 130 degC, condensing (CP 1000) over
    # 0.1 K, sensible again.
    profile = ThermalProfile(
        side="hot",
        identities=("vapour", "condensing", "liquid"),
        t_in=(150.0, 130.0, 129.9),
        t_out=(130.0, 129.9, 110.0),
        cp=(1.0, 1000.0, 1.0),
        htc=(1.0, 1.0, 1.0),
        dt_cont=(0.0, 0.0, 0.0),
        price=(0.0, 0.0, 0.0),
    )
    boundaries = np.array([130.0, 129.9])

    rounded = profile.heat(boundaries)
    exact = np.array([profile.heat(float(t)) for t in boundaries])

    # An ordinary step (CP 1 to 2) displaces SMOOTHING_K / 2 kW, which a
    # partner of CP 1 sees as SMOOTHING_K / 2 K.
    assert np.max(np.abs(rounded - exact)) <= SMOOTHING_K / 2 * 1.0 + 1e-9
    assert profile.heat(110.0) == pytest.approx(20.0 + 0.1 * 1000.0 + 19.9)
