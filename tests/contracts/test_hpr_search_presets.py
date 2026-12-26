"""Presets of the heat pump search limits."""

from __future__ import annotations

from OpenPinch.contracts.hpr import HprSearchLimits


def test_the_screening_preset_is_the_bounded_search_the_tutorials_use():
    # No restart count: a cascade vapour compression or MVR target refuses one.
    assert HprSearchLimits.screening() == HprSearchLimits(iterations=20, evaluations=50)
