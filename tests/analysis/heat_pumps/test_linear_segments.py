"""A cycle's streams as plain numbers, for scoring a search's candidates.

Building ``Stream`` objects with units was the largest part of a search
evaluation, which reads only each segment's temperatures and heat.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.machine_capital import _stream_segments
from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_mvr_cascade import (
    VapourCompressionMvrCascade,
)

from .helpers import _base_args


def _solved_vc_mvr() -> VapourCompressionMvrCascade:
    cascade = VapourCompressionMvrCascade()
    cascade.solve(
        T_evap_vc=np.array([20.0, 30.0]),
        T_cond_vc=np.array([90.0, 80.0]),
        dT_lift_mvr=np.array([15.0, 12.0]),
        Q_heat_vc=np.array([1000.0, 500.0]),
        mvr_source_split=0.25,
        mvr_process_split=np.array([0.4]),
        dT_subcool_vc=np.array([15.0, 10.0]),
        dT_subcool_mvr=np.array([4.0, 0.0]),
        refrigerant=["Ammonia", "Propane"],
        dt_cascade_hx=5.0,
    )
    assert cascade.solved
    return cascade


@pytest.mark.parametrize("side", ["hot", "cold"])
def test_a_cycles_segments_hold_the_numbers_of_its_streams(side):
    cascade = _solved_vc_mvr()
    options = dict(include_cond=True, include_evap=True, dtcont=3.0)
    streams = cascade.build_stream_collection(**options)
    segments = cascade.build_stream_collection(**options, numeric=True)

    expected, actual = (
        getattr(collection, f"get_{side}_utility_streams")()
        for collection in (streams, segments)
    )

    assert len(actual) == len(expected) > 0
    view, expected_view = actual.segment_numeric_view(), expected.segment_numeric_view()
    for name in (
        "t_min",
        "t_max",
        "t_min_star",
        "t_max_star",
        "cp",
        "rcp",
        "heat_flow",
        "dt_cont",
        "is_hot",
        "is_cold",
        "active",
    ):
        np.testing.assert_allclose(
            getattr(view, name), getattr(expected_view, name), rtol=1e-9, err_msg=name
        )
    args = _base_args()
    # A StreamCollection iterates in its sort order, the segments as added.
    for stage, expected_stage in zip(
        sorted(_stream_segments(actual, args)),
        sorted(_stream_segments(expected, args)),
        strict=True,
    ):
        np.testing.assert_allclose(stage, expected_stage, rtol=1e-9)


def test_a_search_scores_a_cascade_without_building_its_streams(monkeypatch):
    from OpenPinch.analysis.heat_pumps.common import preprocessing
    from OpenPinch.analysis.heat_pumps.cycles import linear_segments
    from OpenPinch.analysis.heat_pumps.targeting import (
        cascade_vapour_compression as cascade,
    )
    from OpenPinch.contracts.hpr import HPREvaluationMode
    from OpenPinch.domain.configuration import Configuration

    args = preprocessing.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={"HPR_N_COND": 1, "HPR_N_EVAP": 1}),
    )
    args.refrigerant_ls = ["Ammonia"]
    x = np.full(len(cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4)
    final = cascade._compute_cascade_hp_system_obj(x, args)

    def built(**_kwargs):
        raise AssertionError("A search evaluation built a Stream.")

    monkeypatch.setattr(linear_segments, "build_segmented_stream_from_profile", built)

    search = cascade._compute_cascade_hp_system_obj(
        x, args, artifact_mode=HPREvaluationMode.SEARCH
    )

    assert search.obj == pytest.approx(final.obj, rel=1e-9)
