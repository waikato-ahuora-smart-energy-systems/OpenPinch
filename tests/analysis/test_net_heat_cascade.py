"""The net heat cascade is the problem table's, without its inserted points.

``net_heat_cascade`` gives the grid and ``H_NET`` of the full problem table
(``get_process_heat_cascade``) less the points inserted where the composite
curves meet, which lie on straight segments of the cascade. Checked on
seeded random stream sets, with and without temperature contributions.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.targeting.cascade import (
    get_process_heat_cascade,
    net_heat_cascade,
)
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection


def _streams(seed: int) -> tuple[StreamCollection, StreamCollection]:
    rng = np.random.default_rng(seed)
    hot, cold = StreamCollection(), StreamCollection()
    for side, streams in (("H", hot), ("C", cold)):
        for k in range(int(rng.integers(1, 6))):
            # Ends at up to six decimals, some a grid step or two apart.
            a, b = np.round(rng.uniform(10.0, 250.0, 2), int(rng.integers(0, 7)))
            hi, lo = max(a, b), min(a, b)
            if hi - lo < 0.01:
                hi = lo + 0.5
            streams.add(
                Stream(
                    name=f"{side}{k}",
                    supply_temperature=hi if side == "H" else lo,
                    target_temperature=lo if side == "H" else hi,
                    heat_flow=float(rng.uniform(1.0, 500.0)),
                    delta_t_contribution=float(rng.choice([0.0, 2.5, 5.0])),
                )
            )
    return hot, cold


@pytest.mark.parametrize("as_view", [False, True])
@pytest.mark.parametrize("seed", range(60))
def test_the_net_cascade_is_the_problem_tables_less_inserted_points(seed, as_view):
    hot, cold = _streams(seed)
    pt = get_process_heat_cascade(hot_streams=hot, cold_streams=cold)
    T_table = np.asarray(pt[ProblemTableLabel.T], float)
    H_table = np.asarray(pt[ProblemTableLabel.H_NET], float)
    if as_view:
        hot, cold = hot.segment_numeric_view(None), cold.segment_numeric_view(None)

    T, H_net = net_heat_cascade(hot, cold)

    assert set(T) <= set(T_table)
    np.testing.assert_array_equal(H_net, H_table[np.isin(T_table, T)])
    # Every inserted point lies on the straight segment it splits.
    np.testing.assert_allclose(
        np.interp(T_table[::-1], T[::-1], H_net[::-1]),
        H_table[::-1],
        rtol=0.0,
        atol=1e-9,
    )
