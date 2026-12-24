"""A profile's ``linearisation_tolerance`` is a temperature tolerance.

The simplification measured each point's distance from a chord in the
kW-degC plane, so at small duties it was no temperature tolerance: a cubic
profile at 3 kW was kept within 4.3 K, at 1 kW within 17 K, for a hot
utility target 12 % and 43 % high. And above ten kept points an
unconstrained refinement could reorder the heat coordinates, so a valid
profile was refused (review finding 16, G-CORE/s26_profile_scale_sweep.py,
s29_profile_refusal_trace.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.domain import stream_linearisation
from OpenPinch.domain.stream_linearisation import get_piecewise_data_points


def _cubic(duty: float, points: int) -> np.ndarray:
    heat = np.linspace(0.0, duty, points)
    return np.column_stack((heat, 20.0 + 160.0 * (heat / duty) ** 3))


@pytest.mark.parametrize("duty", [1.0, 3.0, 1000.0])
def test_a_linearised_profile_stays_within_its_tolerance_in_kelvin(duty):
    curve = _cubic(duty, 81)

    kept = get_piecewise_data_points(curve, is_hot_stream=False, dt_diff_max=0.1)

    error = np.abs(np.interp(curve[:, 0], kept[:, 0], kept[:, 1]) - curve[:, 1])
    assert error.max() <= 0.1 + 1e-9


def test_a_curve_linearised_before_is_not_simplified_again(monkeypatch):
    # A heat pump search meets each condenser curve at several duties.
    curve = _cubic(777.0, 81)
    first = get_piecewise_data_points(curve, is_hot_stream=False, dt_diff_max=0.1)
    expected = first.copy()
    # A caller may change what it was given.
    first[:] = 0.0

    def _again(*args, **kwargs):
        raise AssertionError("simplified again")

    monkeypatch.setattr(stream_linearisation, "_rdp", _again)
    kept = get_piecewise_data_points(curve, is_hot_stream=False, dt_diff_max=0.1)

    assert np.array_equal(kept, expected)


def _boiling(duty: float, points: int) -> np.ndarray:
    # Preheat, a boiling plateau with a 3 K glide, then superheat.
    heat = np.linspace(0.0, duty, points)
    x = heat / duty
    temperature = np.where(
        x < 0.2,
        30.0 + 70.0 * x / 0.2,
        np.where(
            x < 0.85,
            100.0 + 3.0 * (x - 0.2) / 0.65,
            103.0 + 97.0 * ((x - 0.85) / 0.15) ** 1.5,
        ),
    )
    return np.column_stack((heat, temperature))


def test_the_refinement_keeps_the_heat_coordinates_in_order():
    # A valid boiling profile at 0.1 kW, given hot end first: the refinement
    # of its 12 kept points moved heat coordinates past each other, so the
    # constructor refused the user's profile. 21 points at 10 kW did the
    # same before the tolerance was a temperature one.
    kept = get_piecewise_data_points(
        _boiling(0.1, 161)[::-1], is_hot_stream=True, dt_diff_max=0.5
    )

    assert np.all(np.diff(kept[:, 0]) < 0.0)
