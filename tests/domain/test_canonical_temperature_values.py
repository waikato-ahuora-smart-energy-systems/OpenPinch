"""The canonical temperature grid merges points one grid step apart.

Temperatures are rounded to six decimals, ordered hottest first, and a point
within the tolerance (1e-6 K) of the last one kept is dropped, so a run of
points each one step apart keeps every other one. The rule is checked
against a plain loop over the points.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, seed, settings
from hypothesis import strategies as st

from OpenPinch.domain.problem_table_intervals import (
    _temperature_gap_exceeds_tolerance,
    canonical_temperature_values,
)


def _kept_by_a_loop(temperatures) -> np.ndarray:
    values = np.round(np.asarray(temperatures, float), 6)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return values
    ordered = np.unique(values)[::-1]
    kept = [ordered[0]]
    for value in ordered[1:]:
        if _temperature_gap_exceeds_tolerance(kept[-1] - value):
            kept.append(value)
    return np.asarray(kept, float)


# Clusters of points a few grid steps apart, at temperatures a process has.
_points = st.lists(
    st.tuples(
        st.floats(-80.0, 1200.0, allow_nan=False),
        st.lists(st.integers(0, 6), min_size=1, max_size=6),
    ),
    max_size=12,
)


@seed(20260715)
@given(_points)
@settings(max_examples=300)
def test_the_grid_keeps_the_points_a_loop_keeps(clusters):
    temperatures = [
        base + step * 1e-6 for base, steps in clusters for step in steps
    ] + [np.nan]

    np.testing.assert_array_equal(
        canonical_temperature_values(temperatures), _kept_by_a_loop(temperatures)
    )


def test_a_run_of_points_one_step_apart_keeps_every_other_one():
    temperatures = [100.0, 100.000001, 100.000002, 100.000003, 100.000005]

    np.testing.assert_array_equal(
        canonical_temperature_values(temperatures),
        [100.000005, 100.000003, 100.000001],
    )
