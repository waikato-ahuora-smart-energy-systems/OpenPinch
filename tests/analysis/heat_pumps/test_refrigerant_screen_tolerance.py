"""The refrigerant screen's level tolerance (HPR_SCREEN_LEVEL_TOLERANCE)."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.refrigerant_screen import (
    NATURAL_REFRIGERANTS,
    RefrigerantScreenThresholds,
    is_feasible,
    screen_layouts,
    screen_refrigerant,
)
from OpenPinch.contracts.hpr_refrigerant_screen import RefrigerantScreenVerdict as V
from OpenPinch.domain.configuration import Configuration

# Water's saturation pressure is 0.44 bar at 78 C, under the 0.5 bar floor,
# and 0.53 bar at 83 C.
NO_TOLERANCE = RefrigerantScreenThresholds(level_tolerance=0.0)


def test_no_tolerance_screens_at_the_given_levels_only():
    entry = screen_refrigerant("Water", 78.0, 120.0, NO_TOLERANCE)
    (layout,) = screen_layouts(
        [78.0], [120.0], NATURAL_REFRIGERANTS, NO_TOLERANCE, topology="cascade"
    )

    assert entry.verdict is V.DEEP_VACUUM_SUCTION
    assert entry.within_tolerance is None
    (stage,) = layout.stages
    assert set(stage.feasible) == {
        e.fluid for e in stage.entries if is_feasible(e.verdict)
    }
    assert "Water" not in stage.feasible


def test_a_fluid_passing_within_the_tolerance_is_admitted_and_marked():
    thresholds = RefrigerantScreenThresholds(level_tolerance=5.0, min_stage_lift=10.0)

    entry = screen_refrigerant("Water", 78.0, 120.0, thresholds)

    # The verdict at the given levels stands; the pass is 5 K up and down.
    assert entry.verdict is V.DEEP_VACUUM_SUCTION
    assert entry.within_tolerance is not None
    assert entry.within_tolerance.T_evap == 83.0
    assert entry.within_tolerance.T_cond == 115.0
    assert entry.within_tolerance.verdict is V.PRACTICAL


def test_the_shifted_lift_never_drops_below_the_minimum_stage_lift():
    # A 12 K lift may shrink by 2 K, not by the 10 K the tolerance allows:
    # the stage keeps a 10 K lift and rises within the tolerance instead.
    def checked(min_stage_lift: float):
        thresholds = RefrigerantScreenThresholds(
            level_tolerance=5.0, min_stage_lift=min_stage_lift
        )
        return screen_refrigerant("Water", 78.0, 90.0, thresholds).within_tolerance

    floored = checked(10.0)
    assert floored.T_cond - floored.T_evap == pytest.approx(10.0, abs=1e-9)
    assert floored.T_evap == pytest.approx(83.0, abs=1e-9)
    assert checked(0.0).T_cond - checked(0.0).T_evap == pytest.approx(2.0, abs=1e-9)
    # A lift already under the floor is never shrunk, and never below zero.
    under = screen_refrigerant(
        "Water", 78.0, 84.0, RefrigerantScreenThresholds(min_stage_lift=10.0)
    ).within_tolerance
    assert under.T_cond - under.T_evap == pytest.approx(6.0, abs=1e-9)
    flat = screen_refrigerant(
        "Water", 78.0, 84.0, RefrigerantScreenThresholds(min_stage_lift=0.0)
    ).within_tolerance
    assert flat.T_cond - flat.T_evap == pytest.approx(0.0, abs=1e-9)


def test_fluids_passing_only_within_the_tolerance_rank_after_the_others():
    (layout,) = screen_layouts(
        [78.0],
        [120.0],
        NATURAL_REFRIGERANTS,
        RefrigerantScreenThresholds(level_tolerance=5.0),
        topology="cascade",
    )
    (stage,) = layout.stages
    ranked = [e for e in stage.entries if e.rank is not None]
    given = [e for e in ranked if is_feasible(e.verdict)]
    within = [e for e in ranked if not is_feasible(e.verdict)]

    assert "Water" in [e.fluid for e in within]
    assert all(e.within_tolerance is not None for e in within)
    assert ranked == given + within
    assert [e.rank for e in ranked] == list(range(1, len(ranked) + 1))
    for group in (given, within):
        vhc = [e.suction_vhc for e in group]
        assert vhc == sorted(vhc, reverse=True)


def test_the_tolerance_and_lift_floor_come_from_the_configuration():
    defaults = RefrigerantScreenThresholds.from_configuration(Configuration())
    config = Configuration(
        options={"HPR_SCREEN_LEVEL_TOLERANCE": 3.0, "HPR_MIN_STAGE_LIFT": 8.0}
    )
    thresholds = RefrigerantScreenThresholds.from_configuration(config)

    # The screen's lift floor is HPR_MIN_STAGE_LIFT, whose default the user
    # raised to 20 K on 2026-12-18 (tests/domain/test_configuration.py,
    # test_minimum_stage_lift_defaults_to_twenty_kelvin): the screen
    # follows the configuration, so its default floor is 20 K too.
    assert (defaults.level_tolerance, defaults.min_stage_lift) == (5.0, 20.0)
    assert (thresholds.level_tolerance, thresholds.min_stage_lift) == (3.0, 8.0)
