"""A cooler's slice cap keeps the film coefficients of its design, as a
recovery match's does (review finding V-39)."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure.areas import (
    _slice_factor,
)
from tests.analysis.heat_exchanger_networks.test_slice_area_film_coefficients import (
    _model,
)


def test_a_fouled_stream_does_not_move_the_factor_of_its_cooler():
    # H1 cooled by water at 20 C: 100 kW from 180 to 130 K and 300 kW from 130
    # to 80 K apart need 7.128 m2 at films of 1 kW/m2/K. H1's film is 0.5 now.
    films = {
        "hot": {"Site.H1.S1": 1.0, "Site.H1.S2": 1.0},
        "cold": {"CU": 1.0},
    }
    point = (400.0, 180.0, 80.0, 7.128, 473.15, 373.15, 293.15, 293.16, 1.0, 1.0)
    point += ((False,) * 4, films)

    factor = _slice_factor(_model(0.5), ("utility", 0), 0, point)

    assert factor == pytest.approx(1.0, abs=5e-3)


def test_a_fouled_utility_does_not_move_the_factor_of_its_cooler():
    # The same cooler with the water's film down to 0.5 kW/m2/K. It was
    # 0.667, the ratio of the two overall coefficients.
    films = {
        "hot": {"Site.H1.S1": 1.0, "Site.H1.S2": 1.0},
        "cold": {"CU": 1.0},
    }
    point = (400.0, 180.0, 80.0, 7.128, 473.15, 373.15, 293.15, 293.16, 1.0, 1.0)
    point += ((False,) * 4, films)
    model = _model(1.0)
    model.htc_cu_period = [[0.5]]

    factor = _slice_factor(model, ("utility", 0), 0, point)

    assert factor == pytest.approx(1.0, abs=5e-3)
