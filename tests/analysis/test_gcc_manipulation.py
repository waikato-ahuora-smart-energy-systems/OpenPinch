"""Regression tests for gcc manipulation analysis routines."""

import os

import numpy as np
import pandas as pd
import pytest

import OpenPinch.analysis.targeting.grand_composite as gcc
from OpenPinch.analysis.numerics import *
from OpenPinch.analysis.targeting.grand_composite import *
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.problem_table import ProblemTable
from tests.support.paths import FIXTURES_ROOT

"""Tests for gcc manipulation"""


def get_test_filenames():
    """Return test filenames used by this test module."""
    test_data_dir = FIXTURES_ROOT / "utility_targeting"
    return [
        filename
        for filename in os.listdir(test_data_dir)
        if filename.startswith("p_") and filename.endswith(".json")
    ]


"""Tests for get_GCC_without_pockets."""


def make_df(t_vals, h_net_vals) -> ProblemTable:
    """Build df data used by this test module."""
    return ProblemTable(
        {
            ProblemTableLabel.T: pd.Series(t_vals, dtype="float64"),
            ProblemTableLabel.H_NET: pd.Series(h_net_vals, dtype="float64"),
        }
    )


@pytest.mark.parametrize(
    "t_vals, h_net_vals, expected_middle, expect_flat_pocket",
    [
        # Pocket should be flattened
        ([300, 250, 200, 150, 100], [500, 600, 550, 0, 100], 195.45454545454544, True),
        # Increasing = no flatten
        ([300, 250, 200, 150, 100], [100, 200, 300, 400, 500], 300, False),
        # Decreasing = no flatten
        ([300, 250, 200, 150, 100], [500, 400, 300, 200, 100], 300, False),
        # Flat already
        ([300, 250, 200, 150, 100], [100, 100, 100, 100, 100], 100, False),
        # Zeros
        ([300, 250, 200, 150, 100], [0, 0, 0, 0, 0], 0, False),
    ],
)
def test_get_gcc_without_pockets(
    t_vals, h_net_vals, expected_middle, expect_flat_pocket
):
    pt = make_df(t_vals, h_net_vals)
    result = get_GCC_without_pockets(pt)

    # Structure
    assert isinstance(result, ProblemTable)
    assert ProblemTableLabel.H_NET_NP.value in result.columns
    assert ProblemTableLabel.T.value in result.columns
    assert len(pt) >= len(t_vals)

    # Pocket flattening check
    if expect_flat_pocket:
        # Get pinch points
        h_idx, c_idx, valid = pt.pinch_idx()

        if valid and h_idx + 1 < c_idx:
            values = pt.loc[h_idx + 1 : c_idx - 1, ProblemTableLabel.H_NET_NP]
            first_val = values.iloc[0]
            assert all(abs(val - first_val) < 1e-6 for val in values), (
                f"Pocket not flattened: found values {list(values)} between pinches."
            )


def test_get_gcc_with_vertical_heat_transfer_clears_top_and_bottom():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300, 200, 100],
            ProblemTableLabel.H_COLD: [500, 300, 100, 50],
            ProblemTableLabel.H_HOT: [250, 150, 100, 0],
            ProblemTableLabel.H_NET: [250, 150, 0, 50],
        }
    )

    pt_copy = pt.copy
    result = get_GCC_with_vertical_heat_transfer(
        T_col=pt_copy[ProblemTableLabel.T],
        h_cold=pt_copy[ProblemTableLabel.H_COLD],
        h_hot=pt_copy[ProblemTableLabel.H_HOT],
        h_net=pt_copy[ProblemTableLabel.H_NET],
    )

    assert np.allclose(result["T_col"], pt_copy[ProblemTableLabel.T])
    assert ProblemTableLabel.H_NET_V in result["updates"]
    assert result["updates"][ProblemTableLabel.H_NET_V][0] == 250  # Top value nonzero
    assert (
        result["updates"][ProblemTableLabel.H_NET_V][-1] == 50
    )  # Bottom-out should zero


def test_get_gcc_with_partial_pockets_cuts_pocket_and_inserts_breakpoints():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0, 50.0, 0.0],
            ProblemTableLabel.H_NET: [0.0, 50.0, 100.0, 50.0, 0.0],
            ProblemTableLabel.H_NET_NP: [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )

    result = get_GCC_with_partial_pockets(
        T_col=pt[ProblemTableLabel.T],
        h_net=pt[ProblemTableLabel.H_NET],
        h_net_np=pt[ProblemTableLabel.H_NET_NP],
        dt_cut=60.0,
    )

    assert np.allclose(result["T_col"], [200.0, 150.0, 130.0, 100.0, 70.0, 50.0, 0.0])
    assert np.allclose(
        result["updates"][ProblemTableLabel.H_NET_PK],
        [0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0],
    )
    assert np.allclose(
        result["updates"][ProblemTableLabel.H_NET_AI],
        [0.0, 50.0, 70.0, 70.0, 70.0, 50.0, 0.0],
    )


def test_get_additional_gccs_uses_assisted_profile_as_actual_when_enabled():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [200.0, 150.0, 100.0, 50.0, 0.0],
            ProblemTableLabel.H_NET: [0.0, 50.0, 100.0, 50.0, 0.0],
        }
    )

    result = get_additional_GCCs(
        pt,
        do_assisted_ht_calc=True,
        assisted_ht_dt_cut=60.0,
    )

    assert np.allclose(
        result[ProblemTableLabel.T], [200.0, 150.0, 130.0, 100.0, 70.0, 50.0, 0.0]
    )
    assert np.allclose(result[ProblemTableLabel.H_NET_NP], np.zeros(7))
    assert np.allclose(
        result[ProblemTableLabel.H_NET_A], result[ProblemTableLabel.H_NET_AI]
    )
    assert np.allclose(
        result[ProblemTableLabel.H_NET_A],
        [0.0, 50.0, 70.0, 70.0, 70.0, 50.0, 0.0],
    )


def test_get_additional_gccs_uses_vertical_profile_as_actual_when_enabled():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300, 200, 100],
            ProblemTableLabel.H_COLD: [500, 300, 100, 50],
            ProblemTableLabel.H_HOT: [250, 150, 100, 0],
            ProblemTableLabel.H_NET: [250, 150, 0, 50],
        }
    )

    result = get_additional_GCCs(pt, do_vert_cc_calc=True)

    assert ProblemTableLabel.H_NET_V.value in result.columns
    np.testing.assert_allclose(
        result[ProblemTableLabel.H_NET_A], result[ProblemTableLabel.H_NET_V]
    )


def test_get_gcc_with_partial_pockets_handles_empty_boundary_and_short_runs():
    no_pockets = get_GCC_with_partial_pockets(
        T_col=np.array([100.0, 50.0]),
        h_net=np.array([0.0, 0.0]),
        h_net_np=np.array([0.0, 0.0]),
    )
    np.testing.assert_allclose(
        no_pockets["updates"][ProblemTableLabel.H_NET_PK], [0.0, 0.0]
    )

    boundary_run = get_GCC_with_partial_pockets(
        T_col=np.array([100.0, 50.0, 0.0]),
        h_net=np.array([10.0, 10.0, 0.0]),
        h_net_np=np.array([0.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(
        boundary_run["updates"][ProblemTableLabel.H_NET_AI], [0.0, 0.0, 0.0]
    )

    short_run = get_GCC_with_partial_pockets(
        T_col=np.array([100.0, 95.0, 90.0]),
        h_net=np.array([0.0, 10.0, 0.0]),
        h_net_np=np.array([0.0, 0.0, 0.0]),
        dt_cut=20.0,
    )
    np.testing.assert_allclose(
        short_run["updates"][ProblemTableLabel.H_NET_PK], [0.0, 10.0, 0.0]
    )


def test_get_gcc_with_partial_pockets_keeps_pocket_when_cut_height_is_zero():
    result = get_GCC_with_partial_pockets(
        T_col=np.array([100.0, 80.0, 60.0]),
        h_net=np.array([0.0, 10.0, 0.0]),
        h_net_np=np.array([0.0, 0.0, 0.0]),
        dt_cut=40.0,
    )

    np.testing.assert_allclose(
        result["updates"][ProblemTableLabel.H_NET_PK], [0.0, 10.0, 0.0]
    )
    np.testing.assert_allclose(
        result["updates"][ProblemTableLabel.H_NET_AI], [0.0, 0.0, 0.0]
    )


def test_get_GCC_needing_utility_combines_columns():
    pt = ProblemTable({ProblemTableLabel.H_NET_NP: [100, 200, 300]})

    result = get_GCC_needing_utility(
        T_col=np.array([300.0, 200.0, 100.0]),
        h_net=pt[ProblemTableLabel.H_NET_NP],
    )

    expected = [100, 200, 300]
    assert (result["updates"][ProblemTableLabel.H_NET_A] == expected).all()


def test_get_gcc_without_pockets_updates_pinch_after_insertions():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [
                259.0,
                258.9,
                245.0,
                235.0,
                210.0,
                195.0,
                191.666667,
                185.0,
                145.0,
                99.0,
                85.0,
                75.0,
                35.0,
                25.0,
                11.1,
                11.0,
            ],
            ProblemTableLabel.H_NET: [
                750.0,
                750.0,
                750.0,
                900.0,
                525.0,
                300.0,
                333.33333,
                400.0,
                0.0,
                920.0,
                1200.0,
                1400.0,
                1200.0,
                1000.0,
                1000.0,
                1000.0,
            ],
        }
    )

    result = get_GCC_without_pockets(pt)

    assert any(abs(t - 225.0) < 1e-6 for t in result[ProblemTableLabel.T])
    assert any(abs(t - 175.0) < 1e-6 for t in result[ProblemTableLabel.T])


def test_get_separated_heat_profiles_categorises_correctly():
    pt = ProblemTable(
        {
            ProblemTableLabel.T: [400, 300, 200],
            ProblemTableLabel.H_NET_A: [300, 0, 100],
            ProblemTableLabel.RCP_UT_NET: [5, 10, 15],
        }
    )

    result_cols = get_seperated_gcc_heat_load_profiles(
        T_col=pt[ProblemTableLabel.T],
        H_net=pt[ProblemTableLabel.H_NET_A],
    )

    assert np.allclose(result_cols["T_col"], pt[ProblemTableLabel.T])
    assert ProblemTableLabel.H_NET_HOT in result_cols["updates"]
    assert ProblemTableLabel.H_NET_COLD in result_cols["updates"]
    assert result_cols["updates"][ProblemTableLabel.H_NET_HOT][-1] == -100
    assert result_cols["updates"][ProblemTableLabel.H_NET_COLD][0] == 300


def test_the_load_profiles_of_a_very_small_case_keep_every_step():
    # 20 W of heating, with a step of 0.5 mW. A step below 1e-6 kW was taken
    # as none, so the heating profile lost it.
    result = get_seperated_gcc_heat_load_profiles(
        T_col=np.array([200.0, 190.0, 180.0, 100.0]),
        H_net=np.array([2.0e-2, 2.0e-2 - 5.0e-7, 1.0e-2, 0.0]),
    )

    heating = result["updates"][ProblemTableLabel.H_NET_COLD]
    np.testing.assert_allclose(
        heating, [2.0e-2, 2.0e-2 - 5.0e-7, 1.0e-2, 0.0], rtol=0.0, atol=1e-12
    )


def test_get_separated_heat_profiles_handles_utility_profiles_with_rcp():
    result = get_seperated_gcc_heat_load_profiles(
        T_col=np.array([400.0, 300.0, 200.0]),
        H_net=np.array([0.0, -40.0, 20.0]),
        rcp_net=np.array([1.0, 2.0, 3.0]),
        is_process_stream=False,
    )

    assert ProblemTableLabel.H_HOT_UT in result["updates"]
    assert ProblemTableLabel.H_COLD_UT in result["updates"]
    assert ProblemTableLabel.RCP_HOT_UT in result["updates"]
    assert ProblemTableLabel.RCP_COLD_UT in result["updates"]
    np.testing.assert_allclose(
        result["updates"][ProblemTableLabel.RCP_HOT_UT], [0.0, 2.0, 0.0]
    )
    np.testing.assert_allclose(
        result["updates"][ProblemTableLabel.RCP_COLD_UT], [1.0, 0.0, 3.0]
    )


def test_gcc_private_pocket_helpers_cover_run_and_cut_edges():
    assert gcc._pocket_exit_index(np.array([5.0, 6.0, 7.0]), 0, 2, 1) == 2
    assert gcc._pocket_exit_index(np.array([7.0, 6.0, 5.0]), 2, 0, -1) == 0
    assert gcc._next_positive_run(np.array([0.0, 0.0])) is None
    assert gcc._next_positive_run(np.array([0.0, 2.0, 3.0]), start_idx=1) == (1, 3)

    assert gcc._shrink_pocket_to_dt_cut_zone(
        t_vals=np.array([100.0, 80.0, 60.0, 40.0, 20.0]),
        h_pockets=np.array([0.0, 10.0, 5.0, 2.0, 0.0]),
        i_upper=0,
        i_lower=4,
        dt_cut=10.0,
    ) == (0, 2)

    assert (
        gcc._solve_assisted_pocket_cut_height(
            t_vals=np.array([100.0, 80.0, 60.0]),
            h_pockets=np.array([5.0, 5.0, 0.0]),
            i_upper=0,
            i_lower=2,
            dt_cut=20.0,
        )
        is None
    )
    assert (
        gcc._solve_assisted_pocket_cut_height(
            t_vals=np.array([100.0, 80.0, 60.0]),
            h_pockets=np.array([0.0, 10.0, 20.0]),
            i_upper=0,
            i_lower=2,
            dt_cut=20.0,
        )
        is None
    )
    assert (
        gcc._solve_assisted_pocket_cut_height(
            t_vals=np.array([100.0, 80.0, 60.0]),
            h_pockets=np.array([0.0, 10.0, 0.0]),
            i_upper=0,
            i_lower=2,
            dt_cut=100.0,
        )
        is None
    )
    with np.errstate(invalid="ignore"):
        assert (
            gcc._solve_assisted_pocket_cut_height(
                t_vals=np.array([np.inf, 80.0, 60.0]),
                h_pockets=np.array([0.0, 10.0, 0.0]),
                i_upper=0,
                i_lower=2,
                dt_cut=20.0,
            )
            is None
        )

    assert (
        gcc._cut_temperatures_needing_insertion(
            t_vals=np.array([100.0, 80.0]),
            h_pockets=np.array([0.0, 10.0]),
            i_upper=0,
            i_lower=1,
            h_cut=5.0,
            dt_cut=10.0,
        ).size
        == 0
    )
    assert (
        gcc._cut_temperatures_needing_insertion(
            t_vals=np.array([100.0, 70.0, 30.0, 0.0]),
            h_pockets=np.array([0.0, 10.0, 10.0, 0.0]),
            i_upper=0,
            i_lower=3,
            h_cut=10.0,
            dt_cut=50.0,
        ).size
        == 0
    )
    assert (
        gcc._segment_cut_temperature(
            t_vals=np.array([100.0, 80.0]),
            h_pockets=np.array([0.0, 10.0]),
            left_idx=0,
            right_idx=1,
            h_cut=10.0,
        )
        is None
    )


@pytest.mark.parametrize(
    ("t_vals", "h_net", "t_exit"),
    [
        # Pocket above the pinch, exit at 100 + 5000/1000100 degC.
        ([200.0, 150.0, 100.0, 50.0], [100.0, 1_000_100.0, 0.0, 0.0], 100.005),
        # Pocket below the pinch, exit at 200 - 5000/1000100 degC.
        ([250.0, 200.0, 150.0, 100.0], [0.0, 0.0, 1_000_100.0, 100.0], 199.995),
    ],
)
def test_get_gcc_without_pockets_flattens_the_inserted_pocket_exit_row(
    t_vals, h_net, t_exit
):
    # The problem table inserts the irrational pocket exit temperature rounded
    # to 6 dp. On this 2e4 kW/K segment the rounding puts the inserted row's
    # interpolated H up to 0.01 kW off the pocket level, and the pocket-free
    # GCC kept it as a bump that utility targeting then assigned.
    result = get_GCC_without_pockets(make_df(t_vals, h_net))

    t_out = np.asarray(result[ProblemTableLabel.T])
    h_np = np.asarray(result[ProblemTableLabel.H_NET_NP])
    exit_row = np.flatnonzero(np.abs(t_out - t_exit) < 1e-3)
    assert exit_row.size == 1
    assert h_np[exit_row[0]] == pytest.approx(100.0, abs=1e-9)


def test_pocket_exit_row_below_the_pinch_is_flattened_when_nothing_is_inserted():
    # An earlier constant-H insertion already holds the pocket exit
    # temperature, rounded to 6 dp and 2.2e-6 kW below the pocket level, so
    # the exit insertion adds no row. The flattening range then skipped the
    # exit row below the pinch, leaving an 83.3 kW pocket remnant at 140 degC
    # that cold utility targeting assigned (1433.33 kW against 1350 kW).
    from OpenPinch import PinchProblem

    def stream(name, t_supply, t_target, heat_flow):
        return {
            "zone": "Site",
            "name": name,
            "t_supply": t_supply,
            "t_target": t_target,
            "heat_flow": heat_flow,
            "dt_cont": 0.0,
        }

    problem = PinchProblem(
        {
            "streams": [
                stream("H1", 240.0, 230.0, 350.0),
                stream("H2", 170.0, 80.0, 550.0),
                stream("C1", 60.0, 140.0, 450.0),
                stream("H3", 30.0, 20.0, 900.0),
            ],
            "utilities": [],
            "options": {},
        },
        project_name="Site",
    )
    target = problem.target.direct_heat_integration()

    t_vals = np.asarray(target.pt[ProblemTableLabel.T])
    h_np = np.asarray(target.pt[ProblemTableLabel.H_NET_NP])
    assert target.cold_utility_target == pytest.approx(1350.0)
    assert h_np[np.flatnonzero(np.abs(t_vals - 140.0) < 1e-9)[0]] == pytest.approx(
        450.0
    )
    assert sum(float(u.heat_flow) for u in target.cold_utilities) == pytest.approx(
        1350.0
    )
