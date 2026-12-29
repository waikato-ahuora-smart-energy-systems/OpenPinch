"""A segmented utility holds its end segments' contributions (V-33)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.models._base.approach import (
    _cold_utility_inlet_approach_temperature,
    _cold_utility_outlet_approach_temperature,
    _hot_utility_inlet_approach_temperature,
    _hot_utility_outlet_approach_temperature,
)


@pytest.mark.parametrize("side", ["hot", "cold"])
def test_a_segmented_utilitys_ends_hold_their_own_segments_contribution(side) -> None:
    # Its segments contribute 3 and 0 K (2 K weighted) beside a stream of 0 K:
    # 3 K at the inlet, and at the outlet the pair's least of 0.1 K.
    model = SimpleNamespace(
        T_h_cont_period=np.array([[0.0]]),
        T_c_cont_period=np.array([[0.0]]),
        T_hu_in_period=np.array([[523.15]]),
        T_cu_in_period=np.array([[293.15]]),
        T_hu_cont_period=np.array([[2.0]]),
        T_cu_cont_period=np.array([[2.0]]),
        solver_arrays=SimpleNamespace(
            arrays={
                f"{side}_utility_parent_segmented": np.array([True]),
                f"{side}_utility_segment_count": np.array([2]),
                f"{side}_utility_segment_dt_cont_period": np.array([[[3.0, 0.0]]]),
            }
        ),
    )
    inlet, outlet = (
        (
            _hot_utility_inlet_approach_temperature,
            _hot_utility_outlet_approach_temperature,
        )
        if side == "hot"
        else (
            _cold_utility_inlet_approach_temperature,
            _cold_utility_outlet_approach_temperature,
        )
    )

    assert inlet(model, 0, 0, 0) == pytest.approx(3.0, abs=1e-12)
    assert outlet(model, 0, 0, 0) == pytest.approx(0.1, abs=1e-12)
