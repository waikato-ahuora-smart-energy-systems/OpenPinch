"""A held unit on a segmented stream prices the slice area it needs beyond
its installed area and tolerance (review finding 2, decided 2026-12-01)."""

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    slice_area_shortfalls,
)


def test_slice_area_beyond_installed_and_tolerance_is_a_shortfall():
    # Hallberg example 2, step 1: E1 needs 5,128.4 m2 by its slices against
    # 4,303.2 m2 installed. E2 needs more than installed but within the
    # tolerance; E3 has no slices; E4 is not in the design.
    shortfalls = slice_area_shortfalls(
        needed={"E1": 5128.4, "E2": 4400.0, "E3": None},
        installed={"E1": 4303.2, "E2": 4303.2, "E3": 100.0, "E4": 50.0},
        added={"E2": 0.0},
        tolerance=0.05,
    )

    assert shortfalls.keys() == {"E1"}
    assert shortfalls["E1"] == pytest.approx(5128.4 - 4303.2 * 1.05)
