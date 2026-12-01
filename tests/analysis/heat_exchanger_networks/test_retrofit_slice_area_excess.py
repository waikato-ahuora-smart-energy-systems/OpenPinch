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


def test_an_enhanced_unit_needs_its_slice_area_divided_by_its_factor():
    # An insert multiplies the unit's capacity: 100 m2 enhanced 1.3 times
    # covers 120 m2 of slices (raised by the review of #584).
    shortfalls = slice_area_shortfalls(
        needed={"E1": 120.0},
        installed={"E1": 100.0},
        added={},
        tolerance=0.0,
        factors={"E1": 1.3},
    )

    assert shortfalls == {}


def test_a_shortfall_the_existing_network_already_has_is_not_priced():
    # Depth zero is the existing network as it runs: what its own slices
    # need beyond installed is the baseline, and only a design's shortfall
    # beyond it is an addition (raised by the review of #584).
    shortfalls = slice_area_shortfalls(
        needed={"E1": 160.0, "E2": 130.0},
        installed={"E1": 100.0, "E2": 100.0},
        added={},
        tolerance=0.0,
        baseline={"E1": 50.0, "E2": 40.0},
    )

    assert shortfalls == pytest.approx({"E1": 10.0})
