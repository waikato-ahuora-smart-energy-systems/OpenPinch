import numpy as np

from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
    place_idle_cascade_levels,
)
from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
    _compute_cascade_carnot_cycle_obj,
)

from .helpers import _base_args


def _ratio_levels(T_hot: float, T_cold: float, k: int) -> list[float]:
    hot, cold = T_hot + 273.15, T_cold + 273.15
    return [hot * (cold / hot) ** (j / (k + 1)) - 273.15 for j in range(1, k + 1)]


def test_idle_levels_sit_at_equal_temperature_ratios_between_active_levels():
    # Two idle condensers between the active hot condenser and the active
    # warm evaporator; layout order is condensers then evaporators.
    T_cond, T_evap = place_idle_cascade_levels(
        T_cond=np.array([200.0, 85.0, 70.0]),
        Q_cond=np.array([100.0, 0.5, 0.0]),
        T_evap=np.array([80.0, 60.0]),
        Q_evap=np.array([50.0, 30.0]),
    )

    np.testing.assert_allclose(
        T_cond, [200.0, *_ratio_levels(200.0, 80.0, 2)], atol=1e-9
    )
    np.testing.assert_allclose(T_evap, [80.0, 60.0], atol=1e-9)


def test_idle_end_levels_sit_one_minimum_lift_apart_beyond_the_end_active_level():
    # Nothing lies beyond the hottest or coldest active level, so an idle end
    # level takes the smallest lift the stage may have.
    T_cond, T_evap = place_idle_cascade_levels(
        T_cond=np.array([150.0, 140.0, 120.0]),
        Q_cond=np.array([0.0, 0.2, 100.0]),
        T_evap=np.array([80.0, 30.0, 10.0]),
        Q_evap=np.array([40.0, 0.0, 0.0]),
        min_lift=5.0,
    )

    np.testing.assert_allclose(T_cond, [130.0, 125.0, 120.0], atol=1e-9)
    np.testing.assert_allclose(T_evap, [80.0, 75.0, 70.0], atol=1e-9)


def test_cascade_carnot_result_reports_the_placed_idle_levels():
    # Condensers at 120 and 111 C; the heat split leaves the hot one idle.
    args = _base_args(n_cond=2, n_evap=2, min_stage_lift=5.0)

    out = _compute_cascade_carnot_cycle_obj(
        np.array([0.1, 0.1, 0.3, 0.2, 0.0, 1.0]), args
    )

    assert out.success is True
    np.testing.assert_allclose(out.T_cond, [116.0, 111.0], atol=1e-9)
    np.testing.assert_allclose(out.T_evap, [84.0, 70.0], atol=1e-9)
