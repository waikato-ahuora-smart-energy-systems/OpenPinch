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
