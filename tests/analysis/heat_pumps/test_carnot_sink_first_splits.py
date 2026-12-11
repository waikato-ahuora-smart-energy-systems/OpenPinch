"""A refrigerator's condenser splits, read sink first.

A refrigerator's condensers may reject to air, so the condenser whose band
holds the ambient step has a pool of process sink duty plus a generous air
allowance, thousands of kW beside a sink pool of tens. Its heat split then
reaches its sink duty only near 0, a window too narrow for a search to find.
Read sink first, a split's first half spans the condenser's sink duty and
its second half the air: the same designs, the useful window widened.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
    _carnot_layout,
    parse_carnot_state_variables,
    sink_first_splits,
    splits_from_sink_first,
)

from .helpers import _base_args


def _refrigerator():
    # Air takes heat above 80 C on the sink profile (z_amb_cold 1).
    return _base_args(
        is_heat_pumping=False, n_cond=2, n_evap=1, z_amb_cold=np.array([1.0, 1.0, 0.0])
    )


def _duties(point, args):
    state = parse_carnot_state_variables(np.asarray(point, dtype=float), args)
    return np.asarray(state.x_heat_split) * np.asarray(state.Q_heat_available)


def test_a_sink_first_split_of_one_half_is_the_condenser_sink_duty():
    args = _refrigerator()
    layout = _carnot_layout(args)
    point = layout.pack(x_cond=[0.3, 0.4], x_evap=[0.5], x_heat_split=[0.5, 0.5])

    duties = _duties(splits_from_sink_first(point, args), args)

    # The lowest condenser's band reaches the bottom of the sink profile:
    # its sink duty is all the sink below it, its pool that plus air.
    state = parse_carnot_state_variables(np.asarray(point, dtype=float), args)
    sink_below = np.interp(state.T_cond[-1], args.T_cold[::-1], args.H_cold[::-1])
    assert state.Q_heat_available[-1] > sink_below
    assert duties[-1] == pytest.approx(sink_below)


def test_a_refrigerator_is_refined_from_its_point_and_from_all_sink_duty():
    # From the best point and from every condenser at its sink duty with no
    # air: the structure of crude_preheat_train's best refrigerator, which
    # no search of the plain splits found (about 5 % short).
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        refine_with_sink_first_splits,
    )

    args = _refrigerator()
    layout = _carnot_layout(args)
    point = layout.pack(x_cond=[0.3, 0.4], x_evap=[0.5], x_heat_split=[0.2, 0.9])
    starts = []

    def objective(x):
        return float(np.sum(np.asarray(x) ** 2))

    def descend(other_objective, start):
        starts.append(tuple(start))
        return tuple(start), other_objective(start)

    refined, value = refine_with_sink_first_splits(
        point, objective(point), args, objective, descend
    )

    y = sink_first_splits(point, args)
    all_sink = layout.pack(
        x_cond=layout.unpack(y)["x_cond"],
        x_evap=layout.unpack(y)["x_evap"],
        x_heat_split=[0.5, 0.5],
    )
    np.testing.assert_allclose(starts, [y, all_sink])
    assert value == pytest.approx(objective(refined))


def test_all_sink_duty_gives_a_condenser_without_air_its_whole_pool():
    # The upper condenser's band (120 to 111 C) is above the air: its split
    # is a plain fraction, so all its sink duty is a split of 1, not 0.5
    # (review of #744).
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        refine_with_sink_first_splits,
    )

    args = _refrigerator()
    layout = _carnot_layout(args)
    point = layout.pack(x_cond=[0.1, 0.1], x_evap=[0.5], x_heat_split=[0.2, 0.9])
    starts = []

    def descend(other_objective, start):
        starts.append(tuple(start))
        return tuple(start), other_objective(start)

    refine_with_sink_first_splits(
        point, 1.0, args, lambda x: float(np.sum(np.asarray(x) ** 2)), descend
    )

    np.testing.assert_allclose(layout.unpack(starts[1])["x_heat_split"], [1.0, 0.5])


def test_a_condenser_without_air_is_also_tried_at_half_its_duty():
    # From all sink duty one seed of crude_preheat_train refrigeration stayed
    # 5.4 % short; with the condensers without air at half their duty it
    # came within 1 %. Both are tried, the second only where it differs.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        refine_with_sink_first_splits,
    )

    args = _refrigerator()
    layout = _carnot_layout(args)
    point = layout.pack(x_cond=[0.1, 0.1], x_evap=[0.5], x_heat_split=[0.2, 0.9])
    starts = []

    def descend(other_objective, start):
        starts.append(tuple(start))
        return tuple(start), other_objective(start)

    refine_with_sink_first_splits(
        point, 1.0, args, lambda x: float(np.sum(np.asarray(x) ** 2)), descend
    )

    assert len(starts) == 3
    np.testing.assert_allclose(layout.unpack(starts[2])["x_heat_split"], [0.5, 0.5])


@pytest.mark.parametrize("split", [[0.0, 0.0], [0.2, 0.7], [1.0, 0.35], [1.0, 1.0]])
def test_sink_first_splits_read_back_to_the_same_design(split):
    args = _refrigerator()
    point = _carnot_layout(args).pack(
        x_cond=[0.3, 0.4], x_evap=[0.5], x_heat_split=split
    )

    np.testing.assert_allclose(
        splits_from_sink_first(sink_first_splits(point, args), args),
        point,
        atol=1e-12,
    )
