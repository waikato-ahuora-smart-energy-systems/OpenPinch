"""Presets of the heat pump search limits."""

from __future__ import annotations

from OpenPinch.contracts.hpr import HprSearchLimits


def test_the_screening_preset_is_the_bounded_search_the_tutorials_use():
    assert HprSearchLimits.screening() == HprSearchLimits(
        restarts=1, iterations=20, evaluations=50
    )
