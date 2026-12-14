"""Heat pump emissions, reported in t CO2/y (decided 2026-12-14)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.domain.value import Value


def test_the_hot_utilitys_emission_factor_is_weighted_by_its_duty():
    # 30 kW at 0.2 kg/kWh and 10 kW at 0: 0.15 kg/kWh drawn.
    from OpenPinch.analysis.heat_pumps.common.prices import drawn_emission_factor

    utilities = [
        SimpleNamespace(
            price=Value(100.0, "$/MWh"),
            heat_flow=Value(30.0, "kW"),
            emission_factor=0.2,
        ),
        SimpleNamespace(
            price=Value(80.0, "$/MWh"),
            heat_flow=Value(10.0, "kW"),
            emission_factor=0.0,
        ),
    ]

    assert drawn_emission_factor(utilities) == pytest.approx(0.15)
