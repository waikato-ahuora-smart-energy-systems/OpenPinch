"""Regression tests for problem table analysis routines."""

import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from OpenPinch.analysis.targeting.cascade import (
    _get_T_start_on_opposite_cc,
    _insert_temperature_interval_into_pt_at_constant_h,
    _shift_pt_to_set_heat_recovery,
    _sum_mcp_between_temperature_boundaries,
    create_problem_table_with_t_int,
    get_heat_recovery_target_from_pt,
    get_process_heat_cascade,
    problem_table_algorithm,
    set_zonal_targets,
)
from OpenPinch.analysis.targeting.indirect import _build_site_utility_profile
from OpenPinch.domain.configuration import Configuration, tol
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.problem_table_intervals import temperature_grids_match
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.zone import Zone
from OpenPinch.presentation.reporting.problem_table import export_problem_table


# Core helper function
def make_stream(name, t_supply, t_target, dt, cp=0, htc=0):
    """Build stream data used by this test module."""
    return Stream(
        name=name,
        supply_temperature=t_supply,
        target_temperature=t_target,
        delta_t_contribution=dt,
        heat_flow=abs(cp * (t_supply - t_target)),
        heat_transfer_coefficient=htc if htc > 0 else 1,
    )


def _make_problem_table_for_interval_tests():
    """Build problem table for interval tests data used by this test module."""
    data = {
        ProblemTableLabel.T: [300.0, 200.0, 100.0],
        ProblemTableLabel.DELTA_T: [0.0, 100.0, 100.0],
        ProblemTableLabel.CP_HOT: [0.0, 1.0, 0.5],
        ProblemTableLabel.DELTA_H_HOT: [0.0, 100.0, 50.0],
        ProblemTableLabel.CP_COLD: [0.0, 0.5, 1.0],
        ProblemTableLabel.DELTA_H_COLD: [0.0, 50.0, 100.0],
        ProblemTableLabel.CP_NET: [0.0, -0.5, 0.5],
        ProblemTableLabel.DELTA_H_NET: [0.0, -50.0, 50.0],
        ProblemTableLabel.H_HOT: [200.0, 100.0, 50.0],
        ProblemTableLabel.H_COLD: [20.0, 10.0, 5.0],
        ProblemTableLabel.H_NET: [50.0, 0.0, 50.0],
        ProblemTableLabel.H_NET_NP: [50.0, 0.0, 50.0],
        ProblemTableLabel.H_NET_A: [50.0, 0.0, 50.0],
        ProblemTableLabel.H_NET_V: [50.0, 0.0, 50.0],
    }
    return ProblemTable(data)


"""Tests for the _sum_mcp_between_temperature_boundaries function."""


def test_no_overlap_streams_are_skipped():
    T = [300, 200, 100]
    hot = [make_stream("H1", 400, 500, 2)]
    cold = [make_stream("C1", 10, 80, 1.5)]

    CP_hot, _ = _sum_mcp_between_temperature_boundaries(T, hot, is_shifted=False)
    CP_cold, _ = _sum_mcp_between_temperature_boundaries(T, cold, is_shifted=False)

    assert all(m == 0 for m in CP_hot)
    assert all(m == 0 for m in CP_cold)


def test_export_writes_to_working_dir_and_uses_filename_stem(tmp_path, monkeypatch):
    table = ProblemTable({ProblemTableLabel.T: [100], ProblemTableLabel.H_NET: [50]})
    unique_name = f"problem_table_test_{uuid.uuid4().hex}"
    monkeypatch.chdir(tmp_path)
    expected_dir = Path.cwd()
    output_path = export_problem_table(table, f"{unique_name}.csv")

    try:
        assert output_path.parent == expected_dir
        assert output_path.name == f"{unique_name}.xlsx"
        assert output_path.is_file()
    finally:
        if output_path.exists():
            output_path.unlink()


def test_stream_with_zero_cp_does_not_affect_result():
    T = [300, 200, 100]
    hot = [make_stream("H1", 150, 250, 0)]
    cold = [make_stream("C1", 100, 200, 0)]

    CP_hot, rCP_hot = _sum_mcp_between_temperature_boundaries(T, hot, is_shifted=False)
    CP_cold, rCP_cold = _sum_mcp_between_temperature_boundaries(
        T, cold, is_shifted=False
    )

    assert CP_hot == [0, 0, 0]
    assert CP_cold == [0, 0, 0]
    assert rCP_hot == [0, 0, 0]
    assert rCP_cold == [0, 0, 0]


def test_stream_on_boundary_is_included():
    T = [300, 200, 100]
    hot = [make_stream("H1", 300, 200, 0, 1)]
    cold = [make_stream("C1", 100, 200, 0, 1)]

    CP_hot, _ = _sum_mcp_between_temperature_boundaries(T, hot, is_shifted=False)
    CP_cold, _ = _sum_mcp_between_temperature_boundaries(T, cold, is_shifted=False)

    assert CP_hot == [0, 1, 0]
    assert CP_cold == [0, 0, 1]


def test_stream_spanning_multiple_intervals():
    T = [300, 250, 200, 150]
    hot = [make_stream("H1", 160, 290, 0, 2)]
    cold = []

    CP_hot, _ = _sum_mcp_between_temperature_boundaries(T, hot, is_shifted=False)
    CP_cold, _ = _sum_mcp_between_temperature_boundaries(T, cold, is_shifted=False)

    assert CP_hot == [0, 2, 2, 2]
    assert CP_cold == [0, 0, 0, 0]


def test_empty_stream_lists_returns_zero():
    T = [300, 200, 100]
    hot, cold = [], []

    CP_hot, _ = _sum_mcp_between_temperature_boundaries(T, hot, is_shifted=False)
    CP_cold, _ = _sum_mcp_between_temperature_boundaries(T, cold, is_shifted=False)

    assert CP_hot == [0, 0, 0]
    assert CP_cold == [0, 0, 0]


def test_problem_table_generation_handles_empty_defaults_and_extra_intervals():
    empty = get_process_heat_cascade()
    assert empty[ProblemTableLabel.T].size == 0

    with_extra = create_problem_table_with_t_int(
        StreamCollection(),
        extra_T_intervals=[150.0],
    )

    assert with_extra[ProblemTableLabel.T].tolist() == [150.0]


def test_sum_mcp_handles_empty_temperature_and_inactive_streams():
    assert _sum_mcp_between_temperature_boundaries([], [], is_shifted=False) == (
        [],
        [],
    )

    stream = make_stream("inactive", 300, 200, 0, cp=1.0)
    stream.is_active = False
    zeros, rcp_zeros = _sum_mcp_between_temperature_boundaries(
        [300.0, 200.0],
        StreamCollection([stream]),
        is_shifted=False,
    )

    np.testing.assert_allclose(zeros, [0.0, 0.0])
    np.testing.assert_allclose(rcp_zeros, [0.0, 0.0])


"""Tests for problem_table_algorithm function."""


def make_simple_problem_table():
    """Build simple problem table data used by this test module."""
    data = {
        ProblemTableLabel.T: [400, 300, 200],
        ProblemTableLabel.CP_HOT: [0, 2.0, 1.0],
        ProblemTableLabel.CP_COLD: [0, 1.0, 2.0],
        ProblemTableLabel.DELTA_T: [0, 0, 0],
        ProblemTableLabel.CP_NET: [0, 0, 0],
        ProblemTableLabel.DELTA_H_HOT: [0, 0, 0],
        ProblemTableLabel.DELTA_H_COLD: [0, 0, 0],
        ProblemTableLabel.DELTA_H_NET: [0, 0, 0],
        ProblemTableLabel.H_HOT: [0, 0, 0],
        ProblemTableLabel.H_COLD: [0, 0, 0],
        ProblemTableLabel.H_NET: [0, 0, 0],
    }
    return ProblemTable(data)


def test_calc_problem_table_cascade_correct():
    pt_real = make_simple_problem_table()
    result = problem_table_algorithm(pt_real.copy)

    # Check composite curves calculated
    assert result.loc[0, ProblemTableLabel.H_NET] == 0  # GCC starts at 0
    assert round(result[ProblemTableLabel.H_NET].min(), 7) == 0  # GCC min shift


def test_delta_t_computation():
    pt_real = make_simple_problem_table()
    result = problem_table_algorithm(pt_real.copy)
    assert result[ProblemTableLabel.DELTA_T].tolist() == [0, 100, 100]


def test_net_mcp_and_delta_h():
    pt_real = make_simple_problem_table()
    result = problem_table_algorithm(pt_real.copy)
    expected_CP_NET = [0, 0, 0]
    expected_delta_h_net = [0, 0, 0]
    assert result[ProblemTableLabel.CP_NET].tolist() == expected_CP_NET
    assert result[ProblemTableLabel.DELTA_H_NET].tolist() == expected_delta_h_net


def test_shifting_behavior():
    pt_real = make_simple_problem_table()
    result = problem_table_algorithm(pt_real.copy)
    assert result[ProblemTableLabel.H_NET].min() == 0
    assert (
        abs(
            result.loc[-1, ProblemTableLabel.H_COLD]
            - result.loc[-1, ProblemTableLabel.H_HOT]
        )
        < 1e-6
    )  # Should be nearly equal after shift


"""Tests for ProblemTable pinch-related helpers."""


def test_insert_temperature_interval_basic():
    pt_ls = [
        [250, 200, 100],
        [0, 50, 100],
        [0, 2.0, 1.0],
        [0, 2.0, 1.0],
        [200.0, 100.0, 0.0],
        [0, 3.0, 2.0],
        [0, 3.0, 2.0],
        [350.0, 200.0, 0],
        [0, -1.0, -1.0],
        [0, -50.0, -100.0],
        [150.0, 100.0, 0.0],
    ]

    expected_ls = [
        [250, 225.0, 200, 100],
        [0, 25.0, 25.0, 100],
        [0, 2.0, 2.0, 1.0],
        [0, 2.0, 2.0, 1.0],
        [200.0, 150.0, 100.0, 0.0],
        [0, 3.0, 3.0, 2.0],
        [0, 3.0, 3.0, 2.0],
        [350.0, 275.0, 200.0, 0],
        [0, -1.0, -1.0, -1.0],
        [0, -25.0, -25.0, -100.0],
        [150.0, 125.0, 100.0, 0.0],
    ]

    pt_real = ProblemTable(pt_ls)
    expected = ProblemTable(expected_ls)

    inserted = pt_real.insert_temperature_interval([225.0])
    assert inserted == 1

    result = pt_real
    for row_index in range(expected.shape[0]):
        for col in [
            ProblemTableLabel.T.value,
            ProblemTableLabel.H_COLD.value,
            ProblemTableLabel.H_HOT.value,
            ProblemTableLabel.H_NET.value,
        ]:
            expected_val = expected.loc[row_index, col]
            result_val = result.loc[row_index, col]

            if pd.isna(expected_val) and pd.isna(result_val):
                continue

            if isinstance(expected_val, float) and isinstance(result_val, float):
                assert result_val == pytest.approx(expected_val, abs=1e-6)
            else:
                assert result_val == expected_val


def test_get_T_start_on_opposite_cc_returns_none_without_usable_crossing():
    single_row = ProblemTable(
        {ProblemTableLabel.T: [200.0], ProblemTableLabel.H_COLD: [10.0]}
    )
    assert (
        _get_T_start_on_opposite_cc(single_row, 5.0, ProblemTableLabel.H_COLD) is None
    )

    no_transition = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0, 100.0],
            ProblemTableLabel.H_COLD: [30, 20, 10],
        }
    )
    assert (
        _get_T_start_on_opposite_cc(no_transition, 0.0, ProblemTableLabel.H_COLD)
        is None
    )


def test_insert_temperature_interval_gcc_basic():
    pt_ls = [[250, 200, 100], [150.0, 100.0, 0.0]]
    expected_ls = [[250, 225.0, 200, 100], [150.0, 125.0, 100.0, 0.0]]

    pt_real = ProblemTable(pt_ls)
    expected = ProblemTable(expected_ls)

    inserted = pt_real.insert_temperature_interval([225.0])
    assert inserted == 1

    result = pt_real
    for row_index in range(expected.shape[0]):
        for col in [ProblemTableLabel.T.value, ProblemTableLabel.H_NET.value]:
            expected_val = expected.loc[row_index, col]
            result_val = result.loc[row_index, col]

            if pd.isna(expected_val) and pd.isna(result_val):
                continue

            if isinstance(expected_val, float) and isinstance(result_val, float):
                assert result_val == pytest.approx(expected_val, abs=1e-6)
            else:
                assert result_val == expected_val


def test_insert_temperature_interval_adds_top_interval_with_zero_heat():
    pt = _make_problem_table_for_interval_tests()
    labels = [
        ProblemTableLabel.H_HOT.value,
        ProblemTableLabel.H_COLD.value,
        ProblemTableLabel.H_NET.value,
        ProblemTableLabel.H_NET_NP.value,
        ProblemTableLabel.H_NET_A.value,
        ProblemTableLabel.H_NET_V.value,
    ]
    original_first = {label: pt.loc[0, label] for label in labels}

    inserted = pt.insert_temperature_interval(350.0)

    assert inserted == 1
    assert pt.shape[0] == 4
    assert pt.loc[0, ProblemTableLabel.T] == pytest.approx(350.0)
    # The hottest row closes no interval, so its width is zero. An earlier
    # expectation copied the new interval's width onto the top row, which made
    # area targets integrate a phantom interval (stale-width bug).
    assert pt.loc[0, ProblemTableLabel.DELTA_T] == pytest.approx(0.0)
    assert pt.loc[1, ProblemTableLabel.DELTA_T] == pytest.approx(
        pt.loc[0, ProblemTableLabel.T] - pt.loc[1, ProblemTableLabel.T]
    )

    for label in (
        ProblemTableLabel.CP_HOT.value,
        ProblemTableLabel.CP_COLD.value,
        ProblemTableLabel.CP_NET.value,
    ):
        assert pt.loc[0, label] == pytest.approx(0.0)

    for label in (
        ProblemTableLabel.DELTA_H_HOT.value,
        ProblemTableLabel.DELTA_H_COLD.value,
        ProblemTableLabel.DELTA_H_NET.value,
    ):
        assert pt.loc[0, label] == pytest.approx(0.0)

    for label in labels:
        expected = original_first[label]
        actual = pt.loc[0, label]
        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(expected)


def test_insert_temperature_interval_appends_bottom_interval_with_zero_heat():
    pt = _make_problem_table_for_interval_tests()
    labels = [
        ProblemTableLabel.H_HOT.value,
        ProblemTableLabel.H_COLD.value,
        ProblemTableLabel.H_NET.value,
        ProblemTableLabel.H_NET_NP.value,
        ProblemTableLabel.H_NET_A.value,
        ProblemTableLabel.H_NET_V.value,
    ]
    last_idx_before = pt.shape[0] - 1
    last_temperature = pt.loc[last_idx_before, ProblemTableLabel.T]
    original_last = {label: pt.loc[last_idx_before, label] for label in labels}

    inserted = pt.insert_temperature_interval(50.0)

    assert inserted == 1
    assert pt.shape[0] == 4

    last_idx = pt.shape[0] - 1
    assert pt.loc[last_idx, ProblemTableLabel.T] == pytest.approx(50.0)
    assert pt.loc[last_idx, ProblemTableLabel.DELTA_T] == pytest.approx(
        pt.loc[last_idx - 1, ProblemTableLabel.T]
        - pt.loc[last_idx, ProblemTableLabel.T]
    )
    assert pt.loc[last_idx, ProblemTableLabel.DELTA_T] == pytest.approx(
        last_temperature - pt.loc[last_idx, ProblemTableLabel.T]
    )

    for label in (
        ProblemTableLabel.CP_HOT.value,
        ProblemTableLabel.CP_COLD.value,
        ProblemTableLabel.CP_NET.value,
    ):
        assert pt.loc[last_idx, label] == pytest.approx(0.0)

    for label in (
        ProblemTableLabel.DELTA_H_HOT.value,
        ProblemTableLabel.DELTA_H_COLD.value,
        ProblemTableLabel.DELTA_H_NET.value,
    ):
        assert pt.loc[last_idx, label] == pytest.approx(0.0)

    for label in labels:
        expected = original_last[label]
        actual = pt.loc[last_idx, label]
        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(expected)


def test_insert_temperature_interval_vectorises_across_top_middle_and_bottom():
    pt = _make_problem_table_for_interval_tests()

    inserted = pt.insert_temperature_interval([350.0, 250.0, 50.0, 250.0])

    assert inserted == 3
    assert pt.shape[0] == 6
    assert pt[ProblemTableLabel.T].tolist() == [350.0, 300.0, 250.0, 200.0, 100.0, 50.0]

    zero_columns = (
        ProblemTableLabel.CP_HOT.value,
        ProblemTableLabel.CP_COLD.value,
        ProblemTableLabel.CP_NET.value,
        ProblemTableLabel.DELTA_H_HOT.value,
        ProblemTableLabel.DELTA_H_COLD.value,
        ProblemTableLabel.DELTA_H_NET.value,
    )
    for idx in (0, -1):
        for label in zero_columns:
            assert pt.loc[idx, label] == pytest.approx(0.0)

    mid_idx = int(np.where(np.isclose(pt[ProblemTableLabel.T], 250.0))[0][0])
    assert pt.loc[mid_idx, ProblemTableLabel.CP_HOT] == pytest.approx(
        pt.loc[mid_idx + 1, ProblemTableLabel.CP_HOT]
    )
    assert pt.loc[mid_idx, ProblemTableLabel.CP_COLD] == pytest.approx(
        pt.loc[mid_idx + 1, ProblemTableLabel.CP_COLD]
    )
    assert pt.loc[mid_idx, ProblemTableLabel.DELTA_T] == pytest.approx(
        pt.loc[mid_idx - 1, ProblemTableLabel.T] - pt.loc[mid_idx, ProblemTableLabel.T]
    )
    assert pt.loc[mid_idx, ProblemTableLabel.DELTA_H_HOT] == pytest.approx(
        pt.loc[mid_idx, ProblemTableLabel.DELTA_T]
        * pt.loc[mid_idx, ProblemTableLabel.CP_HOT]
    )
    assert pt.loc[mid_idx, ProblemTableLabel.H_HOT] == pytest.approx(150.0)
    assert pt.loc[mid_idx, ProblemTableLabel.H_COLD] == pytest.approx(15.0)
    assert pt.loc[mid_idx, ProblemTableLabel.H_NET] == pytest.approx(25.0)


def test_insert_temperature_interval_refreshes_interval_widths_and_enthalpy_steps():
    pt = _make_problem_table_for_interval_tests()
    heat_pairs = (
        (ProblemTableLabel.CP_HOT, ProblemTableLabel.DELTA_H_HOT),
        (ProblemTableLabel.CP_COLD, ProblemTableLabel.DELTA_H_COLD),
        (ProblemTableLabel.CP_NET, ProblemTableLabel.DELTA_H_NET),
    )
    original_sums = {dh: float(np.sum(pt[dh])) for _, dh in heat_pairs}
    hot_span = pt.loc[0, ProblemTableLabel.H_HOT] - pt.loc[2, ProblemTableLabel.H_HOT]
    net_span = pt.loc[2, ProblemTableLabel.H_NET] - pt.loc[0, ProblemTableLabel.H_NET]

    # Asymmetric mid insertion plus two bottom insertions: a symmetric
    # midpoint hides a shifted width, and stacked edge rows expose stale ones.
    inserted = pt.insert_temperature_interval([290.0, 80.0, 60.0])

    assert inserted == 3
    T = np.asarray(pt[ProblemTableLabel.T], dtype=float)
    assert T.tolist() == [300.0, 290.0, 200.0, 100.0, 80.0, 60.0]
    expected_widths = np.concatenate(([0.0], -np.diff(T)))
    np.testing.assert_allclose(
        np.asarray(pt[ProblemTableLabel.DELTA_T], dtype=float),
        expected_widths,
        atol=1e-9,
    )
    for cp, dh in heat_pairs:
        np.testing.assert_allclose(
            np.asarray(pt[dh], dtype=float),
            expected_widths * np.asarray(pt[cp], dtype=float),
            atol=1e-9,
        )
        assert float(np.sum(pt[dh])) == pytest.approx(original_sums[dh])
    assert float(np.sum(pt[ProblemTableLabel.DELTA_H_HOT])) == pytest.approx(
        pt.loc[0, ProblemTableLabel.H_HOT] - pt.loc[5, ProblemTableLabel.H_HOT]
    )
    assert float(np.sum(pt[ProblemTableLabel.DELTA_H_HOT])) == pytest.approx(hot_span)
    assert float(np.sum(pt[ProblemTableLabel.DELTA_H_NET])) == pytest.approx(
        pt.loc[5, ProblemTableLabel.H_NET] - pt.loc[0, ProblemTableLabel.H_NET]
    )
    assert float(np.sum(pt[ProblemTableLabel.DELTA_H_NET])) == pytest.approx(net_span)


def test_share_temperature_intervals_aligns_both_tables_to_same_pattern():
    left = _make_problem_table_for_interval_tests()
    right = _make_problem_table_for_interval_tests()

    left.insert_temperature_interval([250.0])
    right.insert_temperature_interval([150.0])

    inserted_left, inserted_right = left.share_temperature_intervals(right)

    assert (inserted_left, inserted_right) == (1, 1)
    assert left[ProblemTableLabel.T].tolist() == [300.0, 250.0, 200.0, 150.0, 100.0]
    assert right[ProblemTableLabel.T].tolist() == [300.0, 250.0, 200.0, 150.0, 100.0]
    assert left == right


def test_an_empty_table_has_no_temperature_intervals_to_share():
    # A machine that is off in a period has no streams, so its table is empty.
    table = _make_problem_table_for_interval_tests()
    empty = ProblemTable({ProblemTableLabel.T: []})
    before = table[ProblemTableLabel.T].tolist()

    assert table.share_temperature_intervals(empty) == (0, 0)
    assert empty.share_temperature_intervals(table) == (0, 0)
    assert table[ProblemTableLabel.T].tolist() == before


def test_share_temperature_intervals_rejects_non_problem_table():
    pt = _make_problem_table_for_interval_tests()

    with pytest.raises(TypeError, match="ProblemTable"):
        pt.share_temperature_intervals("not-a-problem-table")


def test_update_expands_target_to_union_of_source_temperature_intervals():
    pt = ProblemTable({ProblemTableLabel.T: [300.0, 100.0]})

    pt.update(
        {
            ProblemTableLabel.H_NET_UT: np.array([0.0, 40.0, 100.0]),
            ProblemTableLabel.RCP_HOT_UT: np.array([0.0, 3.0, 5.0]),
        },
        T_col=np.array([300.0, 200.0, 100.0]),
    )

    assert pt[ProblemTableLabel.T].tolist() == [300.0, 200.0, 100.0]
    assert np.allclose(pt[ProblemTableLabel.H_NET_UT], np.array([0.0, 40.0, 100.0]))
    assert np.allclose(pt[ProblemTableLabel.RCP_HOT_UT], np.array([0.0, 3.0, 5.0]))


def test_update_interpolates_cumulative_columns_and_splits_interval_properties():
    pt = ProblemTable({ProblemTableLabel.T: [300.0, 200.0, 100.0]})

    pt.update(
        {
            ProblemTableLabel.H_NET_UT: np.array([0.0, 100.0]),
            ProblemTableLabel.RCP_HOT_UT: np.array([0.0, 5.0]),
        },
        T_col=np.array([300.0, 100.0]),
    )

    assert pt[ProblemTableLabel.T].tolist() == [300.0, 200.0, 100.0]
    assert np.allclose(pt[ProblemTableLabel.H_NET_UT], np.array([0.0, 50.0, 100.0]))
    assert np.allclose(pt[ProblemTableLabel.RCP_HOT_UT], np.array([0.0, 5.0, 5.0]))


def test_uniform_temperature_tolerance_aligns_total_site_utility_profile() -> None:
    hot_utilities = StreamCollection(
        [
            make_stream("Upper utility", 200.0, 100.0000006, 0.0, cp=1.0),
            make_stream("Lower utility", 100.0, 0.0, 0.0, cp=1.0),
        ]
    )
    profile = _build_site_utility_profile(
        hot_utilities=hot_utilities,
        cold_utilities=StreamCollection(),
        is_shifted=False,
    )
    target = ProblemTable({ProblemTableLabel.T: [200.0, 100.0, 0.0]})

    target.update(**profile)

    assert len(profile["T_col"]) == len(target) == 3
    assert temperature_grids_match(target[ProblemTableLabel.T], profile["T_col"])
    assert np.isfinite(target[ProblemTableLabel.H_NET_UT]).all()
    expected_duty = sum(float(utility.heat_flow.value) for utility in hot_utilities)
    observed_duty = float(np.ptp(target[ProblemTableLabel.H_HOT_UT]))
    assert observed_duty == pytest.approx(expected_duty, abs=tol)


def test_ordinary_interval_insertion_keeps_temperature_noise_tolerance() -> None:
    table = ProblemTable({ProblemTableLabel.T: [200.0, 100.0, 0.0]})

    inserted = table.insert_temperature_interval(100.0000006)

    assert inserted == 0
    np.testing.assert_array_equal(
        table[ProblemTableLabel.T],
        np.array([200.0, 100.0, 0.0]),
    )


def test_temperature_grid_comparison_uses_absolute_tolerance_only() -> None:
    assert temperature_grids_match([1_000_000.0], [1_000_000.0 + (0.5 * tol)])
    assert not temperature_grids_match(
        [1_000_000.0],
        [1_000_000.0 + (2.0 * tol)],
    )


@settings(max_examples=25, deadline=None)
@given(
    center=st.integers(min_value=-100, max_value=300),
    upper_span=st.integers(min_value=10, max_value=200),
    lower_span=st.integers(min_value=10, max_value=200),
    gap_nanokelvin=st.integers(min_value=1, max_value=900),
    upper_cp=st.floats(min_value=0.01, max_value=100.0, allow_nan=False),
    lower_cp=st.floats(min_value=0.01, max_value=100.0, allow_nan=False),
)
def test_total_site_grid_property_applies_one_temperature_tolerance(
    center,
    upper_span,
    lower_span,
    gap_nanokelvin,
    upper_cp,
    lower_cp,
) -> None:
    gap = gap_nanokelvin * 1e-9
    top = float(center + upper_span)
    middle = float(center)
    bottom = float(center - lower_span)
    hot_utilities = StreamCollection(
        [
            make_stream("Upper utility", top, middle + gap, 0.0, cp=upper_cp),
            make_stream("Lower utility", middle, bottom, 0.0, cp=lower_cp),
        ]
    )
    profile = _build_site_utility_profile(
        hot_utilities=hot_utilities,
        cold_utilities=StreamCollection(),
        is_shifted=False,
    )
    target = ProblemTable({ProblemTableLabel.T: [top, middle, bottom]})

    target.update(**profile)

    assert len(profile["T_col"]) == len(target) == 3
    assert temperature_grids_match(target[ProblemTableLabel.T], profile["T_col"])
    assert np.all(np.diff(profile["T_col"]) < 0.0)
    assert np.isfinite(target[ProblemTableLabel.H_NET_UT]).all()
    expected_duty = sum(float(utility.heat_flow.value) for utility in hot_utilities)
    observed_duty = float(np.ptp(target[ProblemTableLabel.H_HOT_UT]))
    assert observed_duty == pytest.approx(
        expected_duty,
        abs=tol * max(upper_cp, lower_cp),
    )


@pytest.mark.parametrize(
    "input_vals, expected",
    [
        ([0.0, 10.0, 20.0], (0, 0, True)),
        ([10.0, 5.0, 0.0], (2, 2, True)),
        ([10.0, 1e-7, -1e-7, 15.0], (1, 2, True)),
        ([10.0, 5.0, 1.0], (2, 0, False)),
        ([0.0, 0.0, 0.0], (2, 0, False)),
        ([1e-9, 2e-9, -1e-9, 5e-7], (3, 0, False)),
    ],
)
def test_get_pinch_loc(input_vals, expected):
    table = ProblemTable({ProblemTableLabel.H_NET: input_vals})
    assert table.pinch_idx() == expected


@pytest.mark.parametrize(
    "case, h_vals, t_vals, expected",
    [
        ("standard_case", [100, 0.0, 100], [300, 250, 200], (250, 250)),
        ("pinch_at_bottom", [100, 50, 0.0], [300, 250, 200], (200, 200)),
        ("pinch_at_top", [0.0, 50, 100], [300, 250, 200], (300, 300)),
        ("no_pinch", [100, 100, 100], [300, 250, 200], (None, None)),
        ("hot_below_cold", [100, 0.0, 0.0], [300, 250, 200], (250, 250)),
    ],
)
def test_get_pinch_temperatures(case, h_vals, t_vals, expected):
    table = ProblemTable({ProblemTableLabel.T: t_vals, ProblemTableLabel.H_NET: h_vals})
    assert table.pinch_temperatures() == expected, case


def test_shift_heat_cascade_with_enum_col():
    table = ProblemTable(
        {ProblemTableLabel.H_NET: [0, 100, 200], ProblemTableLabel.H_HOT: [0, 50, 150]}
    )
    shifted = table.shift_heat_cascade(10.0, ProblemTableLabel.H_NET)

    assert shifted[ProblemTableLabel.H_NET].tolist() == [10.0, 110.0, 210.0]
    assert shifted[ProblemTableLabel.H_HOT].tolist() == [0, 50, 150]


def test_shift_heat_cascade_with_str_col():
    table = ProblemTable(
        {ProblemTableLabel.H_NET: [0, 100, 200], ProblemTableLabel.H_HOT: [0, 50, 150]}
    )
    shifted = table.shift_heat_cascade(-25.0, ProblemTableLabel.H_NET)

    assert shifted[ProblemTableLabel.H_NET].tolist() == [-25.0, 75.0, 175.0]
    assert shifted[ProblemTableLabel.H_HOT].tolist() == [0, 50, 150]


"""Test cases for the _insert_temperature_interval_into_pt_at_constant_h function."""


def test_insert_constant_h_projection_hcc_to_ccc():
    pt_ls = [
        [
            450,
            303.34,
            245.0,
            240.0,
            239.99,
            235.0,
            195.0,
            191.67,
            185.0,
            145.0,
            99.0,
            75.0,
            35.0,
            30.01,
            30.0,
            25.0,
            15,
        ],
        [
            0,
            146.66,
            58.34,
            5.0,
            0.01,
            4.99,
            40.0,
            3.33,
            6.67,
            40.0,
            46.0,
            24.0,
            40.0,
            4.99,
            0.01,
            5.0,
            10.0,
        ],
        [
            0,
            0,
            0,
            15.0,
            15.0,
            15.0,
            15.0,
            40.0,
            40.0,
            40.0,
            40.0,
            40.0,
            15.0,
            0,
            0,
            0,
            0,
        ],
        [0, 0, 0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0, 0, 0],
        [
            6150.0,
            6150.0,
            6150.0,
            6075.0,
            6074.85,
            6000.0,
            5400.0,
            5266.67,
            5000.0,
            3400.0,
            1560.0,
            600.0,
            0,
            0,
            0,
            0,
            0,
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            30.0,
            30.0,
            30.0,
            50.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            0,
        ],
        [0, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0],
        [
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            5700.0,
            5600.0,
            5400.0,
            3400.0,
            2480.0,
            2000.0,
            1200.0,
            1100.2,
            1100.0,
            1000.0,
            1000.0,
        ],
        [
            0,
            0,
            0,
            15.0,
            15.0,
            15.0,
            -15.0,
            10.0,
            10.0,
            -10.0,
            20.0,
            20.0,
            -5.0,
            -20.0,
            -20.0,
            -20.0,
            0,
        ],
        [
            0,
            0.0,
            0.0,
            75.0,
            0.15,
            74.85,
            -600.0,
            33.33,
            66.67,
            -400.0,
            920.0,
            480.0,
            -200.0,
            -99.8,
            -0.2,
            -100.0,
            0.0,
        ],
        [
            750.0,
            750.0,
            750.0,
            825.0,
            825.15,
            900.0,
            300.0,
            333.33,
            400.0,
            0,
            920.0,
            1400.0,
            1200.0,
            1100.2,
            1100.0,
            1000.0,
            1000.0,
        ],
    ]
    expected_ls = [
        [
            450,
            303.34,
            245.0,
            240.0,
            239.99,
            235.0,
            210.0,
            195.0,
            191.67,
            185.0,
            145.0,
            99.0,
            85.0,
            75.0,
            35.0,
            30.01,
            30.0,
            25.0,
            15,
        ],
        [
            0,
            146.66,
            58.34,
            5.0,
            0.01,
            4.99,
            25.0,
            15.0,
            0.83,
            6.67,
            40.0,
            23.0,
            14.0,
            10.0,
            40.0,
            4.99,
            0.01,
            5.0,
            10.0,
        ],
        [
            0,
            0,
            0,
            15.0,
            15.0,
            15.0,
            15.0,
            15.0,
            40.0,
            40.0,
            40.0,
            40.0,
            40.0,
            40.0,
            15.0,
            0,
            0,
            0,
            0,
        ],
        [
            0,
            0,
            0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0,
            0,
            0,
            0,
        ],
        [
            6150.0,
            6150.0,
            6150.0,
            6075.0,
            6074.85,
            6000.0,
            5625.0,
            5400.0,
            5266.67,
            5000.0,
            3400.0,
            1560.0,
            1000.0,
            600.0,
            0,
            0,
            0,
            0,
            0,
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            30.0,
            30.0,
            30.0,
            50.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            20.0,
            0,
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0,
        ],
        [
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            6900.0,
            6150.0,
            5700.0,
            5600.0,
            5400.0,
            3400.0,
            2480.0,
            2200.0,
            2000.0,
            1200.0,
            1100.2,
            1100.0,
            1000.0,
            1000.0,
        ],
        [
            0,
            0,
            0,
            15.0,
            15.0,
            15.0,
            -15.0,
            -15.0,
            10.0,
            10.0,
            -10.0,
            20.0,
            20.0,
            20.0,
            -5.0,
            -20.0,
            -20.0,
            -20.0,
            0,
        ],
        [
            0,
            0.0,
            0.0,
            75.0,
            0.15,
            74.85,
            -375.0,
            -225.0,
            8.33,
            66.67,
            -400.0,
            460.0,
            280.0,
            200.0,
            -200.0,
            -99.8,
            -0.2,
            -100.0,
            0.0,
        ],
        [
            750.0,
            750.0,
            750.0,
            825.0,
            825.15,
            900.0,
            525.0,
            300.0,
            333.33,
            400.0,
            0,
            920.0,
            1200.0,
            1400.0,
            1200.0,
            1100.2,
            1100.0,
            1000.0,
            1000.0,
        ],
    ]
    pt_real = ProblemTable(pt_ls)
    expected = ProblemTable(expected_ls)

    result = _insert_temperature_interval_into_pt_at_constant_h(pt_real)

    for row_index in range(expected.data.shape[0]):
        for col in [
            ProblemTableLabel.T.value,
            ProblemTableLabel.H_COLD.value,
            ProblemTableLabel.H_HOT.value,
            ProblemTableLabel.H_NET.value,
        ]:
            expected_val = expected.loc[row_index, col]
            result_val = result.loc[row_index, col]

            if pd.isna(expected_val) and pd.isna(result_val):
                continue

            assert expected_val == result_val or (  # 210, 6150, 85, 1000
                isinstance(expected_val, float)
                and isinstance(result_val, float)
                and abs(expected_val - result_val) < 1e-2
            ), (
                f"Mismatch at row {row_index}, col {col}: expected {expected_val}, got {result_val}"
            )


@pytest.fixture
def dummy_zone():
    """Return dummy zone data used by this test module."""
    return Zone(name="Z_Test")


@pytest.fixture
def dummy_problem_table():
    # Basic dummy ProblemTableLabel with 3 intervals
    """Return dummy problem table data used by this test module."""
    return ProblemTable(
        {
            ProblemTableLabel.T: [400, 300, 200],
            ProblemTableLabel.H_HOT: [1000, 600, 0],
            ProblemTableLabel.H_COLD: [0, 400, 800],
            ProblemTableLabel.H_NET: [200, 300, 400],
        }
    )


@pytest.fixture
def dummy_problem_table_star():
    # Star ProblemTableLabel should be shifted relative to original
    """Return dummy problem table star data used by this test module."""
    return ProblemTable(
        {
            ProblemTableLabel.T: [400, 300, 200],
            ProblemTableLabel.H_HOT: [950, 550, 0],
            ProblemTableLabel.H_COLD: [0, 350, 750],
            ProblemTableLabel.H_NET: [150, 300, 450],
        }
    )


# --- Core Functionality ---


def test_zonal_targets_computed_correctly(
    dummy_zone, dummy_problem_table, dummy_problem_table_star
):
    z = set_zonal_targets(dummy_problem_table_star, dummy_problem_table)

    assert z["hot_utility_target"] == 150
    assert z["cold_utility_target"] == 450
    assert z["heat_recovery_target"] == pytest.approx(500)
    assert z["heat_recovery_limit"] == pytest.approx(600)
    assert z["degree_of_int"] == pytest.approx(5 / 6)


# --- Edge Cases ---


def test_zero_heat_recovery_limit_sets_degree_to_one(dummy_zone):
    pt_real = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300],
            ProblemTableLabel.H_HOT: [100, 100],  # No change → ΔH = 0
            ProblemTableLabel.H_NET: [0, 100],  # Forces negative limit
        }
    )
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300],
            ProblemTableLabel.H_HOT: [200, 100],
            ProblemTableLabel.H_NET: [50, 100],
        }
    )
    z = set_zonal_targets(pt, pt_real)

    assert z["heat_recovery_limit"] == 0
    assert z["degree_of_int"] == 1.0


def test_negative_heat_recovery_target():
    pt_real = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300],
            ProblemTableLabel.H_HOT: [500, 300],
            ProblemTableLabel.H_NET: [0, 200],
        }
    )
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300],
            ProblemTableLabel.H_HOT: [450, 250],
            ProblemTableLabel.H_NET: [600, 700],  # H_net ends higher than H_HOT start
        }
    )

    z = set_zonal_targets(pt, pt_real)

    assert z["heat_recovery_target"] < 0
    assert isinstance(z["degree_of_int"], float)


def test_single_row_problem_table():
    pt_real = ProblemTable(
        {
            ProblemTableLabel.T: [400],
            ProblemTableLabel.H_HOT: [100],
            ProblemTableLabel.H_NET: [50],
        }
    )
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400],
            ProblemTableLabel.H_HOT: [90],
            ProblemTableLabel.H_NET: [40],
        }
    )

    z = set_zonal_targets(pt, pt_real)

    assert z["hot_utility_target"] == 40
    assert z["cold_utility_target"] == 40
    assert z["heat_recovery_target"] == 50
    assert isinstance(z["degree_of_int"], float)


"""Test get_process_heat_cascade"""


def test_problem_table_algorithm_executes():
    z = Zone(name="P")
    z.config = Configuration()
    z.hot_streams.add(
        Stream(
            "stream A", supply_temperature=400, target_temperature=200, heat_flow=1.0
        )
    )
    z.cold_streams.add(
        Stream(
            "stream B", supply_temperature=200, target_temperature=300, heat_flow=2.0
        )
    )
    z.pt = ProblemTable()
    z.pt_real = ProblemTable()

    pt = get_process_heat_cascade(
        hot_streams=z.hot_streams,
        cold_streams=z.cold_streams,
        all_streams=z.all_streams,
        is_shifted=True,
    )
    pt_real = get_process_heat_cascade(
        hot_streams=z.hot_streams,
        cold_streams=z.cold_streams,
        all_streams=z.all_streams,
        is_shifted=False,
        known_heat_recovery=get_heat_recovery_target_from_pt(pt),
    )
    target_values = set_zonal_targets(
        pt=pt,
        pt_real=pt_real,
    )
    assert target_values["hot_utility_target"] == 1.0
    assert target_values["cold_utility_target"] == 0.0
    assert target_values["heat_recovery_target"] == 1.0


"""Test _shift_pt_to_set_heat_recovery"""


def test_correct_pt_composite_curves_shifts_columns():
    pt = ProblemTable(
        {ProblemTableLabel.H_COLD: [10, 20], ProblemTableLabel.H_NET: [5, 15]}
    )
    corrected: ProblemTable = _shift_pt_to_set_heat_recovery(
        pt.copy, heat_recovery_target=30, current_heat_recovery=50
    )

    assert (corrected[ProblemTableLabel.H_COLD] == [30, 40]).all()
    assert (corrected[ProblemTableLabel.H_NET] == [25, 35]).all()


"""Tests for the create_problem_table_with_t_int function."""


def test_returns_correct_intervals_basic():
    hot = [make_stream("H1", 400, 300, 10)]
    cold = [make_stream("C1", 100, 200, 10)]
    T_star: ProblemTable
    T: ProblemTable
    T_star = create_problem_table_with_t_int(streams=hot + cold, is_shifted=True)
    T = create_problem_table_with_t_int(streams=hot + cold, is_shifted=False)

    assert ProblemTableLabel.T.value in T_star.columns
    assert ProblemTableLabel.T.value in T.columns
    assert T_star.slice(ProblemTableLabel.T).to_list() == [390, 290, 210, 110]
    assert T.slice(ProblemTableLabel.T).to_list() == [400, 300, 200, 100]


def test_includes_utilities():
    hu = [make_stream("HU", 500, 550, -10)]
    cu = [make_stream("CU", 30, 70, 10)]
    T_star: ProblemTable
    T: ProblemTable
    T_star = create_problem_table_with_t_int(streams=hu + cu, is_shifted=True)
    T = create_problem_table_with_t_int(streams=hu + cu, is_shifted=False)

    assert T_star.slice(ProblemTableLabel.T).to_list() == [540, 490, 80, 40]
    assert T.slice(ProblemTableLabel.T).to_list() == [550, 500, 70, 30]


def test_deduplicates_shared_interval_boundaries():
    streams = [
        make_stream("H1", 400, 300, 10),
        make_stream("H2", 300, 200, 10),
    ]

    pt = create_problem_table_with_t_int(streams=streams, is_shifted=True)

    assert pt.slice(ProblemTableLabel.T).to_list() == [390, 290, 190]


def test_empty_inputs():
    T_star: ProblemTable
    T: ProblemTable
    T_star = create_problem_table_with_t_int()
    T = create_problem_table_with_t_int()
    assert T_star.data.size == 0
    assert T.data.size == 0
