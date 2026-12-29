"""Regression tests for utility targeting analysis routines."""

import json
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from OpenPinch.analysis.numerics import *
from OpenPinch.analysis.targeting.grand_composite import (
    get_seperated_gcc_heat_load_profiles,
)
from OpenPinch.analysis.targeting.utilities import (
    _apply_utility_duties,
    _calculate_assigned_utility_duties,
    compute_utility_cost,
    target_utilities_for_load_profiles,
)
from OpenPinch.application._problem.input.construction import prepare_problem
from OpenPinch.application.problem import PinchProblem
from OpenPinch.contracts.input import TargetInput
from OpenPinch.contracts.output import TargetOutput
from OpenPinch.domain.configuration import tol
from OpenPinch.domain.enums import (
    ProblemTableLabel,
    StreamLoc,
)
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.value_resolution import get_scalar_value
from tests.support.paths import FIXTURES_ROOT

UTILITY_FIXTURE_ROOT = FIXTURES_ROOT / "utility_targeting"

"""Tests for target_utilities_for_load_profiles."""


def _assign_utility(**kwargs):
    """Assign utility duties in place, as targeting does."""
    duties = _calculate_assigned_utility_duties(**kwargs)
    return _apply_utility_duties(kwargs["u_ls"], duties, idx=kwargs["idx"])


def test_target_utilities_for_load_profiles_rejects_missing_required_utilities():
    with pytest.raises(ValueError, match="No hot utilities provided"):
        target_utilities_for_load_profiles(
            hot_utilities=StreamCollection(),
            cold_utilities=StreamCollection(),
            T_vals=np.array([200.0, 100.0]),
            H_net_cold=np.array([10.0, 0.0]),
            H_net_hot=np.array([0.0, 0.0]),
            pinch_idx=(0, 1),
        )

    with pytest.raises(ValueError, match="No cold utilities provided"):
        target_utilities_for_load_profiles(
            hot_utilities=StreamCollection(),
            cold_utilities=StreamCollection(),
            T_vals=np.array([200.0, 100.0]),
            H_net_cold=np.array([0.0, 0.0]),
            H_net_hot=np.array([0.0, 10.0]),
            pinch_idx=(0, 1),
        )


def test_assign_utility_rejects_non_vector_heat_segment():
    with pytest.raises(ValueError, match="Error in utility targeting"):
        _assign_utility(
            T_vals=np.array([200.0, 100.0]),
            H_vals=np.array([[0.0, 10.0], [20.0, 30.0]]),
            u_ls=StreamCollection(),
            pinch_row=1,
            is_hot_ut=True,
            is_real_temperatures=False,
            idx=None,
        )


@pytest.mark.parametrize(
    "heat_segment",
    (
        np.array([100.0, 0.0, -5.0]),
        np.array([100.0, np.nan, 0.0]),
    ),
)
def test_assign_utility_requires_finite_nonnegative_heat(heat_segment) -> None:
    with pytest.raises(ValueError, match="Error in utility targeting"):
        _assign_utility(
            T_vals=np.linspace(200.0, 100.0, len(heat_segment)),
            H_vals=heat_segment,
            u_ls=StreamCollection(),
            pinch_row=len(heat_segment) - 1,
            is_hot_ut=True,
            is_real_temperatures=False,
            idx=None,
        )


def test_segmented_utility_assignment_scales_authoritative_children() -> None:
    utility = Stream(
        "Segmented steam",
        is_process_stream=False,
        segments=[
            {
                "name": "Condensing",
                "supply_temperature": 300.0,
                "target_temperature": 200.0,
                "heat_flow": 30.0,
            },
            {
                "name": "Cooling",
                "supply_temperature": 200.0,
                "target_temperature": 100.0,
                "heat_flow": 70.0,
            },
        ],
    )
    utilities = StreamCollection([utility])

    _apply_utility_duties(utilities, (50.0,), idx=None)
    assigned = utilities.get_stream_by_name("Segmented steam")

    assert float(assigned.heat_flow.value) == pytest.approx(50.0)
    assert [float(segment.heat_flow.value) for segment in assigned.segments] == (
        pytest.approx([15.0, 35.0])
    )


def test_segmented_utility_recovers_profile_after_zero_assignment() -> None:
    utility = Stream(
        "Segmented steam",
        is_process_stream=False,
        segments=[
            {
                "supply_temperature": 300.0,
                "target_temperature": 200.0,
                "heat_flow": 25.0,
            },
            {
                "supply_temperature": 200.0,
                "target_temperature": 100.0,
                "heat_flow": 75.0,
            },
        ],
    )
    utilities = StreamCollection([utility])

    _apply_utility_duties(utilities, (0.0,), idx=None)
    _apply_utility_duties(utilities, (40.0,), idx=None)

    assert [float(segment.heat_flow.value) for segment in utility.segments] == (
        pytest.approx([10.0, 30.0])
    )


@given(target=st.floats(min_value=0.0, max_value=1.0e4))
@settings(max_examples=30)
def test_segmented_utility_assignment_conserves_total_and_profile(
    target: float,
) -> None:
    utility = Stream(
        "Segmented steam",
        is_process_stream=False,
        segments=[
            {
                "supply_temperature": 300.0,
                "target_temperature": 200.0,
                "heat_flow": 20.0,
            },
            {
                "supply_temperature": 200.0,
                "target_temperature": 100.0,
                "heat_flow": 80.0,
            },
        ],
    )
    utilities = StreamCollection([utility])
    expected = target if target > tol else 0.0

    _apply_utility_duties(utilities, (target,), idx=None)
    _apply_utility_duties(utilities, (target,), idx=None)

    duties = np.asarray(
        [float(segment.heat_flow.value) for segment in utility.segments]
    )
    assert float(utility.heat_flow.value) == pytest.approx(expected)
    assert duties.sum() == pytest.approx(expected)
    if expected > 0.0:
        assert duties / expected == pytest.approx([0.2, 0.8])


def test_problem_targeting_supports_documented_segmented_utility() -> None:
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 150.0,
                    "heat_flow": 100.0,
                    "dt_cont": 10.0,
                }
            ],
            "utilities": [
                {
                    "name": "Steam profile",
                    "type": "Hot",
                    # Explicit zero: the THERMAL_DT_CONT default would shift the
                    # 160 degC outlet below the cold stream's shifted target.
                    "dt_cont": 0.0,
                    "segments": [
                        {
                            "t_supply": 250.0,
                            "t_target": 200.0,
                            "heat_flow": 30.0,
                        },
                        {
                            "t_supply": 200.0,
                            "t_target": 160.0,
                            "heat_flow": 70.0,
                        },
                    ],
                },
                {"name": "CU", "type": "Cold", "t_supply": 0.0},
            ],
            "options": {},
        },
        project_name="Site",
    )

    problem.target.direct_heat_integration()
    utility = problem.hot_utilities.get_stream_by_name("Steam profile")

    assert float(utility.heat_flow.value) == pytest.approx(100.0)
    assert [float(segment.heat_flow.value) for segment in utility.segments] == (
        pytest.approx([30.0, 70.0])
    )


def test_assign_utility_replaces_stale_duty_when_cap_is_zero() -> None:
    fallback = Stream(
        "HU",
        310.0,
        309.99,
        heat_flow=0.0,
        is_process_stream=False,
    )
    disabled = Stream(
        "Disabled",
        300.0,
        299.99,
        heat_flow=25.0,
        maximum_heat_flow=0.0,
        is_process_stream=False,
    )

    targeted = _assign_utility(
        T_vals=np.asarray([250.0, 150.0, 50.0]),
        H_vals=np.asarray([100.0, 50.0, 0.0]),
        u_ls=StreamCollection([fallback, disabled]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    assert targeted.get_stream_by_name("Disabled").heat_flow.value == 0.0
    assert targeted.get_stream_by_name("HU").heat_flow.value == pytest.approx(100.0)


def test_a_capped_cheaper_hot_utility_leaves_a_colder_one_what_it_can_serve():
    # Codex review of #818: by price, a cheap hot utility capped at 500 kW
    # goes first. Its 500 kW serves the 450 kW above 200 degC and 50 below,
    # so the dearer level at 205 degC can serve the other 250 kW. Taking the
    # 500 kW off every interval left that level nothing.
    cheap = Stream(
        "Cheap",
        310.0,
        309.99,
        heat_flow=0.0,
        price=10.0,
        maximum_heat_flow=500.0,
        is_process_stream=False,
    )
    dear = Stream(
        "Dear", 205.0, 204.99, heat_flow=0.0, price=50.0, is_process_stream=False
    )

    targeted = _assign_utility(
        T_vals=np.asarray([300.0, 200.0, 100.0]),
        H_vals=np.asarray([750.0, 300.0, 0.0]),
        u_ls=StreamCollection([cheap, dear]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    assert targeted.get_stream_by_name("Cheap").heat_flow.value == pytest.approx(500)
    assert targeted.get_stream_by_name("Dear").heat_flow.value == pytest.approx(250)


def test_a_sensible_utility_served_first_releases_its_heat_along_its_range():
    # Codex review of #818: a cheap 300 to 100 degC utility capped at 400 kW
    # releases 200 kW above 200 degC and 200 below; taking it hottest-first
    # left the 200 degC level 300 kW where only 100 is unserved below it,
    # so the dear backup got 50 kW instead of 250.
    cheap = Stream(
        "Cheap",
        300.0,
        100.0,
        heat_flow=0.0,
        price=10.0,
        maximum_heat_flow=400.0,
        is_process_stream=False,
    )
    level = Stream(
        "Level", 200.0, 199.99, heat_flow=0.0, price=20.0, is_process_stream=False
    )
    backup = Stream(
        "Backup", 400.0, 399.99, heat_flow=0.0, price=90.0, is_process_stream=False
    )

    targeted = _assign_utility(
        T_vals=np.asarray([300.0, 200.0, 100.0]),
        H_vals=np.asarray([750.0, 300.0, 0.0]),
        u_ls=StreamCollection([cheap, level, backup]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    duties = {u.name: float(u.heat_flow.value) for u in targeted}
    assert sum(duties.values()) == pytest.approx(750.0)
    assert duties["Level"] == pytest.approx(300.0 - duties["Cheap"] / 2.0)


def test_a_segmented_utility_served_first_releases_its_heat_by_segment():
    # Codex review of #818: a cheap utility capped at 400 kW whose 300 to
    # 200 degC and 200 to 100 degC segments carry 30 % and 70 % of its duty
    # gives 280 kW below 200 degC; spread evenly over its range it gave 200,
    # so the 200 degC level got 100 kW where only 20 is unserved there.
    from OpenPinch.domain.stream_segment import StreamSegment

    cheap = Stream(
        name="Cheap",
        segments=[
            StreamSegment(
                supply_temperature=300.0, target_temperature=200.0, heat_flow=30.0
            ),
            StreamSegment(
                supply_temperature=200.0, target_temperature=100.0, heat_flow=70.0
            ),
        ],
        price=10.0,
        maximum_heat_flow=400.0,
        is_process_stream=False,
    )
    level = Stream(
        "Level", 200.0, 199.99, heat_flow=0.0, price=20.0, is_process_stream=False
    )
    backup = Stream(
        "Backup", 400.0, 399.99, heat_flow=0.0, price=90.0, is_process_stream=False
    )

    utilities = StreamCollection([cheap, level, backup])
    duties = _calculate_assigned_utility_duties(
        T_vals=np.asarray([300.0, 200.0, 100.0]),
        H_vals=np.asarray([750.0, 300.0, 0.0]),
        u_ls=utilities,
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    found = dict(zip((u.name for u in utilities), duties, strict=True))
    assert sum(duties) == pytest.approx(750.0)
    # Below 200 degC the level serves what Cheap's 70 % segment leaves.
    assert found["Level"] == pytest.approx(300.0 - 0.7 * found["Cheap"])


def test_a_level_inside_an_interval_serves_only_the_demand_below_it():
    # Codex review of #818: on a grid without a utility's temperature (a
    # frozen residual's), the first 205 degC level took 300 kW off the 300
    # to 200 degC interval, demand hotter than it, so a second one at 205
    # got 300 kW more and the backup only 150. Below 205 degC there is
    # 322.5 kW (the curve is straight between rows), so the backup gets
    # 427.5.
    def level(name, supply, price):
        return Stream(
            name,
            supply,
            supply - 0.01,
            heat_flow=0.0,
            price=price,
            is_process_stream=False,
        )

    utilities = StreamCollection(
        [level("A", 205.0, 10.0), level("B", 205.0, 20.0), level("Backup", 400.0, 90.0)]
    )
    duties = _calculate_assigned_utility_duties(
        T_vals=np.asarray([300.0, 200.0, 100.0]),
        H_vals=np.asarray([750.0, 300.0, 0.0]),
        u_ls=utilities,
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    found = dict(zip((u.name for u in utilities), duties, strict=True))
    assert found["A"] + found["B"] == pytest.approx(322.5)
    assert found["Backup"] == pytest.approx(427.5)


def test_a_residual_case_targets_in_its_own_order() -> None:
    # Codex review of #818: a frozen heat pump residual was targeted by
    # price whatever its DIRECT_UTILITY_ORDER, so a placed residual case
    # (by temperature) disagreed with its placement.
    from OpenPinch.analysis.targeting.residual import allocate_residual_utilities
    from OpenPinch.domain.hpr import HPRResidualProfile

    def hot_utilities():
        return StreamCollection(
            [
                Stream(
                    "Cheap",
                    310.0,
                    309.99,
                    heat_flow=0.0,
                    price=10.0,
                    is_process_stream=False,
                ),
                Stream(
                    "Dear",
                    205.0,
                    204.99,
                    heat_flow=0.0,
                    price=50.0,
                    is_process_stream=False,
                ),
            ]
        )

    profile = HPRResidualProfile(
        temperatures=(300.0, 200.0, 100.0),
        net=(750.0, 300.0, 0.0),
        heating=(750.0, 300.0, 0.0),
        cooling=(0.0, 0.0, 0.0),
        temperature_basis="shifted",
    )
    data = SimpleNamespace(profile=profile)

    try:
        hot, _cold = allocate_residual_utilities(
            data, hot_utilities(), StreamCollection(), by_price=False
        )
        dear = float(hot.get_stream_by_name("Dear").heat_flow[0])
    except TypeError:
        dear = None
    # By temperature the colder level serves all it can reach: 322.5 kW
    # below 205 degC, the curve read straight between rows (it read the
    # 300 kW at the 200 degC row before levels were put on the grid).
    assert dear == pytest.approx(322.5)


def test_target_utilities_replaces_stale_duties_on_zero_load_sides() -> None:
    hot = StreamCollection(
        [Stream("HU", 300.0, 299.99, heat_flow=25.0, is_process_stream=False)]
    )
    cold = StreamCollection(
        [Stream("CU", 10.0, 10.01, heat_flow=30.0, is_process_stream=False)]
    )

    targeted_hot, targeted_cold = target_utilities_for_load_profiles(
        hot_utilities=hot,
        cold_utilities=cold,
        T_vals=np.asarray([250.0, 150.0, 50.0]),
        H_net_cold=np.zeros(3),
        H_net_hot=np.zeros(3),
        pinch_idx=(2, 0),
        idx=None,
    )

    assert targeted_hot.get_stream_by_name("HU").heat_flow.value == 0.0
    assert targeted_cold.get_stream_by_name("CU").heat_flow.value == 0.0


def test_zero_assignment_updates_only_the_selected_period() -> None:
    utility = Stream(
        "Named",
        300.0,
        299.99,
        heat_flow={"values": [11.0, 22.0], "unit": "kW"},
        maximum_heat_flow={"values": [100.0, 0.0], "unit": "kW"},
        is_process_stream=False,
    )

    targeted = _assign_utility(
        T_vals=np.asarray([250.0, 150.0, 50.0]),
        H_vals=np.asarray([100.0, 50.0, 0.0]),
        u_ls=StreamCollection([utility]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=1,
    )

    assert targeted.get_stream_by_name(
        "Named"
    ).heat_flow.period_values == pytest.approx([11.0, 0.0])


@given(
    cap=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    initial=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
)
def test_assignment_matches_pure_duty_oracle_and_is_idempotent(
    cap: float,
    initial: float,
) -> None:
    utilities = StreamCollection(
        [
            Stream(
                "HU",
                310.0,
                309.99,
                heat_flow=initial,
                is_process_stream=False,
            ),
            Stream(
                "Named",
                300.0,
                299.99,
                heat_flow=initial,
                maximum_heat_flow=cap,
                is_process_stream=False,
            ),
        ]
    )
    kwargs = {
        "T_vals": np.asarray([250.0, 150.0, 50.0]),
        "H_vals": np.asarray([100.0, 50.0, 0.0]),
        "u_ls": utilities,
        "pinch_row": 2,
        "is_hot_ut": True,
        "is_real_temperatures": False,
        "idx": None,
    }
    expected = _calculate_assigned_utility_duties(**kwargs)

    once = _assign_utility(**kwargs)
    observed_once = tuple(float(utility.heat_flow.value) for utility in once)
    twice = _assign_utility(**{**kwargs, "u_ls": once})
    observed_twice = tuple(float(utility.heat_flow.value) for utility in twice)

    assert observed_once == pytest.approx(expected)
    assert observed_twice == pytest.approx(expected)


def _hot_duty(temperatures, demand, supply: float, target: float) -> float:
    """The duty of one hot utility on the ``demand`` above a pinch."""
    utility = Stream(
        "Steam", supply_temperature=supply, target_temperature=target, heat_flow=0.0
    )
    (duty,) = _calculate_assigned_utility_duties(
        T_vals=np.asarray(temperatures),
        H_vals=np.asarray(demand),
        u_ls=StreamCollection([utility]),
        pinch_row=len(temperatures) - 1,
        is_hot_ut=True,
        is_real_temperatures=True,
        idx=0,
    )
    return duty


def test_a_utility_has_no_duty_on_a_single_point_segment():
    assert _hot_duty([200.0], [0.0], 210.0, 190.0) == 0.0


def test_a_level_a_rounding_below_its_demand_step_still_serves_it():
    """Pulp mill after a utility-level heat pump (review finding 21): the
    residual's LPS step ends 5.4e-8 K above the LPS level's target, so LPS
    was judged too cold for it and its 15,995 kW went to HPS."""
    duty = _hot_duty(
        [153.525358, 153.425358, 138.525358, 138.425358, 136.6],
        [15994.542462, 15994.542462, 15994.542462, 0.0, 0.0],
        138.525357946545,
        138.425357946545,
    )

    assert duty == pytest.approx(15994.542462)


def test_a_level_a_rounding_above_its_demand_step_serves_no_more_than_it():
    duty = _hot_duty(
        [153.525358, 138.525358, 138.425358, 136.6],
        [20000.0, 15994.542462, 0.0, 0.0],
        138.525358053455,
        138.425358053455,
    )

    assert duty == pytest.approx(15994.542462, abs=1e-6)


def test_sensible_hot_utility_duty_is_limited_by_interior_gcc_breakpoint():
    """Regression for the Process crossing observed in tutorial notebook 19."""
    temperatures = np.asarray([173.0, 168.0, 158.0, 97.0, 69.57, 62.96, 33.0])
    process_gcc = np.asarray([139.22, 135.2, 124.17, 38.52, 22.01, 18.03, 0.0])
    supply = 174.01
    target = 62.9556

    duty = _hot_duty(temperatures, process_gcc, supply, target)

    utility_profile = duty * np.clip(
        (temperatures - target) / (supply - target), 0.0, 1.0
    )
    assert duty == pytest.approx(125.65401322978228)
    assert np.all(utility_profile <= process_gcc + 1e-9)


@given(
    is_hot=st.booleans(),
    total=st.floats(min_value=10.0, max_value=200.0),
    interior_fraction=st.floats(min_value=0.05, max_value=0.4),
)
def test_sensible_utility_profile_never_crosses_gcc_breakpoints(
    is_hot: bool,
    total: float,
    interior_fraction: float,
) -> None:
    temperatures = np.asarray([100.0, 50.0, 0.0])
    interior = total * interior_fraction
    process_gcc = np.asarray(
        [total, interior, 0.0] if is_hot else [0.0, interior, total]
    )
    supply, target = (110.0, 0.0) if is_hot else (-10.0, 100.0)
    utility = Stream(
        "Sensible utility",
        supply,
        target,
        heat_flow=0.0,
        is_process_stream=False,
    )
    pure_duties = _calculate_assigned_utility_duties(
        T_vals=temperatures,
        H_vals=process_gcc,
        u_ls=StreamCollection([utility]),
        pinch_row=2 if is_hot else 0,
        is_hot_ut=is_hot,
        is_real_temperatures=True,
        idx=None,
    )
    assert float(utility.heat_flow.value) == 0.0

    targeted = _assign_utility(
        T_vals=temperatures,
        H_vals=process_gcc,
        u_ls=StreamCollection([utility]),
        pinch_row=2 if is_hot else 0,
        is_hot_ut=is_hot,
        is_real_temperatures=True,
        idx=None,
    )
    duty = float(targeted.get_stream_by_name("Sensible utility").heat_flow.value)
    assert pure_duties == pytest.approx((duty,), abs=1e-12)
    fractions = (
        np.clip((temperatures - target) / (supply - target), 0.0, 1.0)
        if is_hot
        else np.clip((target - temperatures) / (target - supply), 0.0, 1.0)
    )

    assert np.all(duty * fractions <= process_gcc + 1e-9)


def get_test_filenames():
    """Return test filenames used by this test module."""
    test_data_dir = UTILITY_FIXTURE_ROOT
    return [
        filename
        for filename in os.listdir(test_data_dir)
        if filename.startswith("p_") and filename.endswith(".json")
    ]


@pytest.mark.parametrize("filename", get_test_filenames())
def test_target_utility(filename):
    # Set the file path to the directory of this script
    p_file_path = UTILITY_FIXTURE_ROOT / filename
    r_file_path = UTILITY_FIXTURE_ROOT / f"r{filename[1:]}"
    with open(p_file_path) as json_data:
        input_data = json.load(json_data)
    data = TargetInput.model_validate(input_data)
    plant_profiles = input_data["plant_profile_data"]

    with open(r_file_path) as json_data:
        wkb_res = json.load(json_data)
    wkb_res = TargetOutput.model_validate(wkb_res)

    site = prepare_problem(
        streams=data.streams, utilities=data.utilities, options=data.options
    )

    for plant in plant_profiles:
        plant_name = plant["name"]
        plant_data = plant["data"]
        z = site.get_subzone(plant_name)
        pt = ProblemTable({ProblemTableLabel.T: plant_data["T"]})
        pt[ProblemTableLabel.H_NET] = plant_data["H_net"]
        pt.update(
            **get_seperated_gcc_heat_load_profiles(
                T_col=pt[ProblemTableLabel.T],
                H_net=pt[ProblemTableLabel.H_NET],
            )
        )
        z.hot_utilities, z.cold_utilities = target_utilities_for_load_profiles(
            hot_utilities=z.hot_utilities,
            cold_utilities=z.cold_utilities,
            T_vals=pt[ProblemTableLabel.T],
            H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
            H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
            pinch_idx=pt.pinch_idx(ProblemTableLabel.H_NET),
            is_real_temperatures=False,
        )

        t = None
        i = 0
        for t in wkb_res.targets:
            if f"Site/{plant_name}" == t.scope:
                break
            i += 1
        assert i < len(wkb_res.targets)

        for u in t.hot_utilities:
            s = z.hot_utilities[".".join([StreamLoc.HotU.value, u.name])]
            assert s is not None
            h_u = get_scalar_value(u.heat_flow)
            h_s = get_scalar_value(s.heat_flow)
            scalar = 1e-6 + max(h_s, h_u)
            assert abs(h_u - h_s) < 0.001 * scalar

        for u in t.cold_utilities:
            s = z.cold_utilities[".".join([StreamLoc.ColdU.value, u.name])]
            assert s is not None
            h_u = get_scalar_value(u.heat_flow)
            h_s = get_scalar_value(s.heat_flow)
            scalar = 1e-6 + max(h_s, h_u)
            assert abs(h_u - h_s) < 0.001 * scalar

        assert len(z.hot_utilities) == len(t.hot_utilities)
        assert len(z.cold_utilities) == len(t.cold_utilities)
    pass


def test_assisted_heat_transfer_charges_only_the_net_utility():
    # Finding 11 of the 2026-12-16 review and the user's answer of
    # 2026-12-21 (R4.7): the pocket heat assisted transfer moves is carried
    # by a loop of its own, so only the plain targets are charged. On
    # basic_pinch it bought 1,110 kW of HU and 1,360 of CU against targets of
    # 750 and 1,000 (46.9 against 32.5 $/h).
    with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as f:
        data = json.load(f)
    data["options"] = {"DIRECT_ASSISTED_HT_ENABLED": True}

    target = PinchProblem(data, project_name="R4.7").target.direct_heat_integration()

    hot = sum(float(u.heat_flow[0]) for u in target.hot_utilities)
    cold = sum(float(u.heat_flow[0]) for u in target.cold_utilities)
    assert hot == pytest.approx(float(target.hot_utility_target), abs=1e-3)
    assert cold == pytest.approx(float(target.cold_utility_target), abs=1e-3)


def test_a_cached_profile_nets_assisted_heat_transfer_as_targeting_does():
    # Codex review of #818: Total Site placement replays candidates on a
    # cached load profile, which returned the gross assisted duties (1,110
    # kW of HU on basic_pinch) where targeting nets them to 750.
    from OpenPinch.analysis.targeting.direct import (
        _target_prepared_utility_load_profile_duties,
        prepare_direct_integration_profile,
        prepare_utility_load_profile,
    )

    with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as f:
        data = json.load(f)
    data["options"] = {"DIRECT_ASSISTED_HT_ENABLED": True}
    problem = PinchProblem(data, project_name="cached")
    zone = problem.master_zone
    prepared = prepare_utility_load_profile(
        zone, prepare_direct_integration_profile(zone)
    )

    hot, _cold = _target_prepared_utility_load_profile_duties(
        prepared,
        hot_utilities=zone.hot_utilities,
        cold_utilities=zone.cold_utilities,
        period_idx=None,
    )

    assert sum(hot) == pytest.approx(750.0, abs=1e-3)


@pytest.mark.parametrize(
    "case", ["zonal_site.json", "basic_pinch.json", "pulp_mill.json"]
)
def test_assisted_heat_transfer_utilities_close_the_energy_balance(case):
    # Audit M15: with assisted heat transfer, zonal_site keeps a pocket below
    # the pinch whose 44.65 kW heating demand got no hot utility, so the
    # utilities were out of balance by -44.65 kW and a misleading "unmet hot
    # utility" warning was raised although HW could supply it.
    with open(f"OpenPinch/tutorials/sample_cases/{case}") as f:
        data = json.load(f)
    data["options"] = {"DIRECT_ASSISTED_HT_ENABLED": True}

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="Name .* was changed")
        target = PinchProblem(data, project_name="M15").target.direct_heat_integration()

    hot = sum(float(u.heat_flow[0]) for u in target.hot_utilities)
    cold = sum(float(u.heat_flow[0]) for u in target.cold_utilities)
    scale = max(hot, cold, 1.0)
    assert hot - cold == pytest.approx(
        target.hot_utility_target - target.cold_utility_target, abs=1e-6 * scale
    )


def test_assisted_heat_transfer_gives_a_pockets_surplus_a_cold_utility():
    # Review finding 13 (G-CORE/s41_assisted_pocket_above_pinch.py): H1
    # gives 1,600 kW at 260 to 180 degC in a pocket above the pinch. Assisted
    # heat transfer sends that surplus to cold utility, but the cold utility
    # segment began at the cold pinch, where the profile is flat, so none of
    # the 1,800 kW cold target was assigned (2,800 kW hot, 28 against 10 $/h).
    def quantity(value, unit):
        return {"value": value, "unit": unit}

    def stream(name, supply, target, heat_flow):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "heat_flow": quantity(heat_flow, "kW"),
            "dt_cont": quantity(5.0, "delta_degC"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    def utility(name, kind, supply, target):
        return {
            "name": name,
            "type": kind,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "dt_cont": quantity(1.0, "delta_degC"),
            "price": quantity(10.0, "$/MWh"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    data = {
        "streams": [
            stream("H0", 260, 180, 1600),
            stream("H1", 90, 40, 500),
            stream("C0", 100, 160, 1200),
            stream("C1", 250, 300, 1000),
            stream("C2", 30, 60, 900),
        ],
        "utilities": [
            utility("HPS", "Hot", 350, 349),
            utility("LPS", "Hot", 130, 129),
            utility("LPgen", "Cold", 150, 151),
            utility("CW", "Cold", 15, 20),
        ],
        "options": {"DIRECT_ASSISTED_HT_ENABLED": True},
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        target = PinchProblem(data).target.direct_heat_integration()

    # The pocket's surplus reaches a cold utility in the assignment, but
    # since R4.7 (the user's answer of 2026-12-21) the heat assisted transfer
    # moves runs in a loop of its own and only the net is charged: the
    # 1,800 kW each way the utilities carried beyond the targets is taken
    # off, so they meet the targets, and balance as they do.
    hot = sum(float(u.heat_flow[0]) for u in target.hot_utilities)
    cold = sum(float(u.heat_flow[0]) for u in target.cold_utilities)
    assert cold == pytest.approx(float(target.cold_utility_target), abs=1e-6)
    assert hot - cold == pytest.approx(
        float(target.hot_utility_target) - float(target.cold_utility_target)
    )


def test_the_vertical_gcc_does_not_turn_on_a_rounding_residue():
    # Review finding 14 (G-CORE/s20_vertical_float.py): no recovery, so the
    # hot composite's top equals the cold utility target, but with a second
    # cold utility it read 2849.9999999999995 against 2850.0. The exact
    # comparison took the other branch: HPS got 0 of 1,850 kW, no warning,
    # 55.48 against 73.98 $/h, and the area target raised.
    def quantity(value, unit):
        return {"value": value, "unit": unit}

    def stream(name, supply, target, heat_flow):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "heat_flow": quantity(heat_flow, "kW"),
            "dt_cont": quantity(5.0, "delta_degC"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    def utility(name, kind, supply, target):
        return {
            "name": name,
            "type": kind,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "dt_cont": quantity(1.0, "delta_degC"),
            "price": quantity(10.0, "$/MWh"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    data = {
        "streams": [
            stream("H0", 95, 35, 200),
            stream("H1", 95, 30, 2650),
            stream("C0", 235, 295, 1850),
        ],
        "utilities": [
            utility("HPS", "Hot", 450, 449),
            utility("CW", "Cold", 10, 11),
            utility("CU1", "Cold", 80, 81),
        ],
        "options": {"DIRECT_VERTICAL_GCC_ENABLED": True},
    }

    target = PinchProblem(data).target.direct_heat_integration()

    hot = sum(float(u.heat_flow[0]) for u in target.hot_utilities)
    assert hot == pytest.approx(1850.0)


@pytest.mark.parametrize(
    ("vertical", "split"),
    [
        (False, {"LPS": 4381.1, "HTHW raised": 32269.49, "CW": 26144.17}),
        (True, {"LPS": 0.0, "HTHW raised": 0.0, "CW": 58413.67}),
    ],
)
def test_the_vertical_gcc_sets_pulp_mills_utility_split(vertical, split):
    # The user's answer A of 2026-12-17 (finding 10): vertical heat transfer
    # is a targeting choice, so the option moves duty between levels; the
    # hot and cold totals do not change.
    with open("OpenPinch/tutorials/sample_cases/pulp_mill.json") as f:
        data = json.load(f)
    data.setdefault("options", {})["DIRECT_VERTICAL_GCC_ENABLED"] = vertical
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem(data, project_name="pulp")
        target = problem.target.direct_heat_integration()

    hot = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    cold = {u.name: float(u.heat_flow[0]) for u in target.cold_utilities}
    found = {"LPS": hot["LPS"], "HTHW raised": cold["HTHW"], "CW": cold["CW"]}
    assert found == pytest.approx(split, abs=0.01)
    assert sum(hot.values()) == pytest.approx(155528.90, abs=0.01)
    assert sum(cold.values()) == pytest.approx(58413.67, abs=0.01)


def test_the_vertical_gcc_keeps_a_micro_duty_load():
    # A fixed 1e-6 kW tolerance took a real sub-watt load for rounding
    # (raised by the review of #619): the tolerance scales with the duties.
    from OpenPinch.analysis.targeting.grand_composite import (
        get_GCC_with_vertical_heat_transfer,
    )
    from OpenPinch.domain.enums import ProblemTableLabel

    out = get_GCC_with_vertical_heat_transfer(
        np.array([200.0, 100.0]),
        h_cold=np.array([5e-7, 1e-6]),
        h_hot=np.array([5e-7, 0.0]),
        h_net=np.array([0.0, 1e-6]),
    )

    np.testing.assert_allclose(
        out["updates"][ProblemTableLabel.H_NET_V], [5e-7, 1e-6], rtol=1e-9
    )


def test_compute_utility_cost_skips_utilities_without_cost_data():
    # One rule for every targeting method: a utility with no cost data adds
    # nothing. Total Site targeting raised a TypeError on one before.
    priced = SimpleNamespace(utility_cost=[3.5, 7.0])
    no_cost = SimpleNamespace(utility_cost=None)

    assert compute_utility_cost([no_cost], [priced], period_idx=0) == 3.5
    assert compute_utility_cost([priced, no_cost], period_idx=1) == 7.0
    assert compute_utility_cost([no_cost], [], period_idx=0) == 0.0


def test_compute_utility_cost_prices_each_utilitys_carbon():
    # 100 kW at 30 $/MWh is 3 $/h; at 0.2 kg/kWh and 100 $/t its carbon
    # adds 20 $/MWh, 2 $/h.
    from OpenPinch.domain.value import Value

    steam = SimpleNamespace(
        utility_cost=[3.0], heat_flow=Value([100.0], "kW"), emission_factor=0.2
    )

    assert compute_utility_cost(
        [steam], period_idx=0, carbon_price=100.0
    ) == pytest.approx(5.0)


def _basic_pinch_with_lps(price, options=None):
    """basic_pinch with an LPS at 160 degC beside its HU at 30 $/MWh."""
    with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as f:
        data = json.load(f)
    data["utilities"].insert(
        1,
        {
            "name": "LPS",
            "type": "Hot",
            "t_supply": {"value": 160, "unit": "degC"},
            "t_target": {"value": 159.9, "unit": "degC"},
            "dt_cont": {"value": 1, "unit": "degC"},
            "price": {"value": price, "unit": "$/MWh"},
            "htc": {"value": 1, "unit": "kW/m^2/degC"},
            "heat_flow": None,
        },
    )
    if options:
        data["options"] = dict(options)
    return PinchProblem(data, project_name="price order")


def test_utility_targeting_uses_the_cheaper_hot_utility_first():
    # The user's answer 3 of 2026-12-17 (Low G-UTIL-6): hot utilities in
    # order of price, then temperature, as network design's price
    # placement. LPS at 60 $/MWh took 140 kW ahead of HU at 30, 36.7 $/h
    # where all 750 kW on HU, which is feasible, is 32.5.
    target = _basic_pinch_with_lps(60.0).target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["LPS"] == pytest.approx(0.0, abs=1e-6)
    # basic_pinch's own hot target is 749.999995 kW (its streams' rounding).
    assert duties["HU"] == pytest.approx(750.0, abs=1e-3)


def test_utility_targeting_ranks_by_the_price_with_its_carbon():
    # Package review of 0.13.0 (V-09): utilities were ranked on their price
    # alone and charged with their carbon. HU at 30 $/MWh and 1 kg/kWh costs
    # 130 with carbon at 100 $/t, LPS at 60 and none costs 60, so LPS serves
    # the 140 kW it can reach.
    source = _basic_pinch_with_lps(60.0).to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "HU":
            utility["emission_factor"] = 1.0
    source["options"] = {"COSTING_CARBON_PRICE": 100.0}

    target = PinchProblem(source).target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["LPS"] == pytest.approx(140.0, abs=1e-6)


def test_cooling_no_utility_reaches_is_booked_on_the_ambient_cooler():
    # Review of 0.13.0 (V-06): 500 kW left between 26 and 25 degC, below the
    # return of water at 20 to 30 degC with its 5 K contribution, was in no
    # utility after a machine's target, without a word.
    from OpenPinch.analysis.targeting.utilities import retarget_residual_utilities

    source = {
        "streams": [
            {
                "zone": "P",
                "name": "Waste heat",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 1000.0,
            }
        ],
        "utilities": [
            {
                "name": "Water",
                "type": "Cold",
                "t_supply": 20.0,
                "t_target": 30.0,
                "dt_cont": 5.0,
                "price": 5.0,
            }
        ],
    }
    problem = PinchProblem(source, project_name="P")
    problem.target.direct_heat_integration()
    zone = problem.master_zone

    with pytest.warns(UserWarning, match="500 kW .*Water"):
        _hot, cold = retarget_residual_utilities(
            T_vals=np.array([60.0, 26.0, 25.0]),
            residual_net=np.array([0.0, 0.0, 500.0]),
            hot_profile=np.zeros(3),
            cold_profile=np.array([0.0, 0.0, -500.0]),
            hot_utilities=zone.hot_utilities.copy(deep=True),
            cold_utilities=zone.cold_utilities.copy(deep=True),
            is_real_temperatures=False,
            period_idx=0,
        )

    duties = {u.name: float(u.heat_flow[0]) for u in cold}
    assert duties["Water"] == pytest.approx(500.0, abs=1e-6)


def test_assisted_heat_transfer_is_netted_in_the_order_it_was_assigned_in():
    # Package review of 0.13.0 (V-09): HPS costs 130 $/MWh with its carbon
    # and LPS 60, so LPS serves the 1,300 kW it can reach, with assisted heat
    # transfer as without. Netted against duties ranked without carbon, the
    # pocket's heat came off LPS alone: 1,920 kW of HPS and 380 of LPS.
    def quantity(value, unit):
        return {"value": value, "unit": unit}

    streams = [
        {
            "zone": "Plant",
            "name": name,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "heat_flow": quantity(duty, "kW"),
            "dt_cont": quantity(5.0, "delta_degC"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }
        for name, supply, target, duty in (
            ("H0", 260, 180, 1600),
            ("C0", 100, 160, 1200),
            ("C1", 250, 300, 1000),
            ("C2", 30, 110, 1700),
        )
    ]
    utilities = [
        {
            "name": name,
            "type": kind,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "dt_cont": quantity(1.0, "delta_degC"),
            "price": quantity(price, "$/MWh"),
            "emission_factor": factor,
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }
        for name, kind, supply, target, price, factor in (
            ("HPS", "Hot", 350, 349, 30.0, 1.0),
            ("LPS", "Hot", 120, 119, 60.0, 0.0),
            ("LPgen", "Cold", 150, 151, 0.0, 0.0),
            ("CW", "Cold", 15, 20, 5.0, 0.0),
        )
    ]
    options = {"COSTING_CARBON_PRICE": 100.0, "DIRECT_ASSISTED_HT_ENABLED": True}

    target = PinchProblem(
        {"streams": streams, "utilities": utilities, "options": options}
    ).target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["LPS"] == pytest.approx(1300.0)


def _on_a_segmented_utility(stream, utilities):
    """Duties, cost and target of one process stream on given utilities."""
    case = {
        "streams": [{"zone": "P", "dt_cont": 0.0, "htc": 1.0, **stream}],
        "utilities": [{"dt_cont": 0.0, "htc": 1.0, **each} for each in utilities],
    }
    target = PinchProblem(case, project_name="Site").target.direct_heat_integration()
    duties = {
        u.name: float(u.heat_flow[0])
        for u in (*target.hot_utilities, *target.cold_utilities)
    }
    return duties, target


def _pieces_given(*pieces):
    return [
        {"t_supply": supply, "t_target": target, "heat_flow": duty}
        for supply, target, duty in pieces
    ]


def test_a_segmented_hot_utility_gets_only_what_fits_under_its_own_profile():
    # Package review of 2026-12-25 (V-37): the duty was limited by the
    # straight line from 300 to 100 degC, so the steam got all 1,000 kW
    # (20.00 $/h). Up to 150 degC the stream takes 500 kW and the steam gives
    # 0.9 of its heat there, so it can give at most 500 / 0.9 = 555.56 kW.
    duties, target = _on_a_segmented_utility(
        {"name": "C", "t_supply": 100.0, "t_target": 200.0, "heat_flow": 1000.0},
        [
            {
                "name": "Steam",
                "type": "Hot",
                "price": 20.0,
                "segments": _pieces_given(
                    (300.0, 150.0, 100.0), (150.0, 149.9, 800.0), (149.9, 100.0, 100.0)
                ),
            },
            {
                "name": "Oil",
                "type": "Hot",
                "t_supply": 320.0,
                "t_target": 319.0,
                "price": 60.0,
            },
        ],
    )

    assert duties["Steam"] == pytest.approx(500.0 / 0.9, abs=1e-6)
    assert duties["Oil"] == pytest.approx(1000.0 - 500.0 / 0.9, abs=1e-6)
    assert float(target.utility_cost) == pytest.approx(37.778, abs=1e-3)


def test_steam_raised_from_feedwater_takes_only_what_fits_under_its_profile():
    # The cooling side of V-37. Steam raised at 105, 180 and 250 degC (15, 78
    # and 7 % of its heat) got 1,950 kW and cooling water 507.5, together
    # 2,457.5 kW of a target of 2,000. The product gives 1,200 kW above
    # 180 degC, where the steam takes 0.85 of its heat: 1,200 / 0.85.
    duties, _target = _on_a_segmented_utility(
        {"name": "H", "t_supply": 300.0, "t_target": 100.0, "heat_flow": 2000.0},
        [
            {
                "name": "Raised",
                "type": "Cold",
                "price": 0.0,
                "segments": _pieces_given(
                    (105.0, 180.0, 15.0), (180.0, 180.1, 78.0), (180.1, 250.0, 7.0)
                ),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": 15.0,
                "t_target": 20.0,
                "price": 5.0,
            },
        ],
    )

    assert duties["Raised"] == pytest.approx(1200.0 / 0.85, abs=1e-6)
    assert duties["CW"] == pytest.approx(2000.0 - 1200.0 / 0.85, abs=1e-6)


def test_utility_duties_above_their_target_warn():
    # V-37 went unseen: 2,457.5 kW of cooling on a target of 2,000 kW gave no
    # warning, since only duties below the target did.
    from OpenPinch.analysis.targeting.utilities import _warn_on_unmet_utility_demand

    cooling = StreamCollection(
        [Stream("CW", 15.0, 20.0, heat_flow=2457.5, is_process_stream=False)]
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_on_unmet_utility_demand(
            hot_required=0.0,
            cold_required=2000.0,
            hot_utilities=StreamCollection(),
            cold_utilities=cooling,
            idx=None,
            scale=2000.0,
        )

    assert ["457.5 above" in str(each.message) for each in caught] == [True]


def _default_duty_warnings(run):
    """The messages about duty on a default utility that ``run`` gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in caught if "default" in str(w.message)]


def test_a_target_says_when_a_default_utility_carries_the_duty():
    # Package review of 2026-12-25 (M7-new-1): oil from 260 to 100 degC can
    # serve nothing of a reboiler at 180 to 185 degC, so the default HU
    # carried 1,000 kW at 100 $/MWh (102.00 $/h) and nothing said so.
    data = {
        "streams": [
            {
                "zone": "P",
                "name": name,
                "t_supply": supply,
                "t_target": target,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
            }
            for name, supply, target in (("Reb", 180.0, 185.0), ("Cond", 60.0, 55.0))
        ],
        "utilities": [
            {
                "name": name,
                "type": kind,
                "t_supply": supply,
                "t_target": target,
                "price": price,
                "dt_cont": 5.0,
            }
            for name, kind, supply, target, price in (
                ("Oil", "Hot", 260.0, 100.0, 25.0),
                ("CW", "Cold", 20.0, 25.0, 2.0),
            )
        ],
    }
    problem = PinchProblem(data, project_name="Site")

    said = _default_duty_warnings(problem.target.direct_heat_integration)

    assert len(said) == 1
    for part in ("HU", "1000 kW", "100 $/MWh", "Oil"):
        assert part in said[0]


def test_every_target_of_a_site_run_says_when_a_default_carries_duty():
    # E-REV-22: steam limited to 300 kW on a demand of 1,000 leaves 700 kW
    # to the default HU, with 79.00 $/h and no word of it.
    data = {
        "streams": [
            {
                "zone": "P",
                "name": "C",
                "t_supply": 100.0,
                "t_target": 110.0,
                "heat_flow": 1000.0,
                "dt_cont": 5.0,
            }
        ],
        "utilities": [
            {
                "name": "LPS",
                "type": "Hot",
                "t_supply": 150.0,
                "t_target": 149.0,
                "price": 30.0,
                "dt_cont": 5.0,
                "maximum_heat_flow": 300.0,
            }
        ],
    }
    problem = PinchProblem(data, project_name="Site")

    said = _default_duty_warnings(problem.target.all_heat_integration)

    # Once for each target of the site: its Direct Integration, its zones
    # added up (so a zone below needs no message of its own), its Total Site.
    assert len(said) == 3 and len(set(said)) == 3
    for each in said:
        assert "HU carries 700 kW" in each
        assert "LPS is at its maximum_heat_flow, 300 kW" in each


def test_a_utility_priced_by_segment_is_not_called_unpriced():
    # U-COST-20: oil at 60 and 20 $/MWh on its two segments was said to have
    # no price, though its segments' prices are the ones charged.
    oil = _pieces_given((260.0, 200.0, 50.0), (200.0, 150.0, 50.0))
    oil[0]["price"], oil[1]["price"] = 60.0, 20.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _duties, target = _on_a_segmented_utility(
            {"name": "C", "t_supply": 60.0, "t_target": 100.0, "heat_flow": 1000.0},
            [{"name": "Oil", "type": "Hot", "segments": oil}],
        )

    assert float(target.utility_cost) == pytest.approx(40.0)
    assert not [w for w in caught if "Oil has no price" in str(w.message)]


def _one_process(streams, utilities) -> PinchProblem:
    """Streams of (supply, target, kW) and utilities of (name, type, supply,
    target, $/MWh), each 5 K from the pinch."""
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": f"S{index}",
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": heat,
                    "dt_cont": 5.0,
                }
                for index, (supply, target, heat) in enumerate(streams)
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": supply,
                    "t_target": target,
                    "price": price,
                    "dt_cont": 5.0,
                }
                for name, kind, supply, target, price in utilities
            ],
        },
        project_name="Site",
    )


def test_a_sloping_utility_is_used_where_that_costs_the_least():
    # Row S2.3 (C-60): the cheapest, hot water, took the 700 kW it can serve
    # and left the reboiler to steam, 32.00 $/h. Oil may give (185 - 95) / 160
    # of its heat to the wash and the water all of its own, 700 kW together
    # of 1,000, so 300 / 0.4375 kW of oil serves both and no steam is bought.
    problem = _one_process(
        [(180.0, 200.0, 300.0), (60.0, 100.0, 700.0)],
        [
            ("HPS", "Hot", 240.0, 239.0, 60.0),
            ("Oil", "Hot", 260.0, 100.0, 25.0),
            ("HW", "Hot", 120.0, 70.0, 20.0),
        ],
    )

    target = problem.target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["Oil"] == pytest.approx(300.0 / 0.4375, abs=1e-6)
    assert duties["HW"] == pytest.approx(1000.0 - 300.0 / 0.4375, abs=1e-6)
    assert float(target.utility_cost) == pytest.approx(23.4286, abs=1e-4)


def _cooling_water_warnings(water_return):
    """What a site run says of water that takes no heat, and its bill."""
    problem = _one_process(
        [(42.4, 42.3, 1000.0)],
        [
            ("CW", "Cold", 20.0, water_return, 5.0),
            ("CHW", "Cold", 5.0, 10.0, 70.0),
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.target.all_heat_integration()
    bill = float(problem.master_zone.targets["Indirect"].utility_cost)
    return [str(w.message) for w in caught if "takes no heat" in str(w.message)], bill


def test_a_target_says_when_its_cooling_water_returns_too_warm():
    # Row S2.3 (D-08): water returns at its given temperature (the user,
    # 2026-12-27), and 0.5 K on it moved 1,000 kW to chilled water unsaid.
    assert _cooling_water_warnings(32.0) == ([], pytest.approx(5.0))

    said, bill = _cooling_water_warnings(32.5)

    assert bill == pytest.approx(78.5)
    assert len(said) == 2  # its Direct Integration and its Total Site
    for each in said:
        assert "CW at 5 $/MWh" in each and "32.5 C" in each
        assert "1000 kW" in each and "CHW at 78.5 $/MWh" in each


def test_limited_cooling_water_that_returns_too_warm_is_warned_of_too():
    # As above with room for 800 kW: that is what a lower return would move
    # from the chilled water, at 240 $/MWh beside water that has a limit. The
    # limited water was not looked at.
    source = _one_process(
        [(42.4, 42.3, 1000.0)],
        [("CW", "Cold", 20.0, 32.5, 5.0), ("CHW", "Cold", 5.0, 10.0, 70.0)],
    ).to_problem_json()
    source["utilities"][0]["maximum_heat_flow"] = {"value": 800.0, "unit": "kW"}
    problem = PinchProblem(source, project_name="Site")

    with pytest.warns(UserWarning, match=r"CW .* takes no heat.* 800 kW that .* CHW"):
        problem.target.direct_heat_integration()


def test_heat_that_a_cheaper_cooler_takes_is_not_missed_by_the_water():
    # Air takes the 100 kW at 42 degC and chilled water the 1,000 kW at 12,
    # which water from 20 degC cannot. A return of 34 degC costs nothing, but
    # 100 kW was said to go to the chilled water.
    source = _one_process(
        [(42.0, 41.9, 100.0), (12.0, 11.9, 1000.0)],
        [
            ("Air", "Cold", 25.0, 30.0, 1.0),
            ("CW", "Cold", 20.0, 34.0, 5.0),
            ("CHW", "Cold", 0.0, 1.0, 50.0),
        ],
    ).to_problem_json()
    source["utilities"][0]["maximum_heat_flow"] = {"value": 150.0, "unit": "kW"}
    problem = PinchProblem(source, project_name="Site")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.target.direct_heat_integration()

    assert not [str(w.message) for w in caught if "takes no heat" in str(w.message)]


def test_a_cached_profile_serves_sloping_levels_by_temperature():
    # Site placement replays its trials on it, and the case it returns goes by
    # temperature (DIRECT_UTILITY_ORDER), so 32.00 $/h stands there.
    from OpenPinch.analysis.targeting.direct import (
        _target_prepared_utility_load_profile_duties,
        prepare_direct_integration_profile,
        prepare_utility_load_profile,
    )

    zone = _one_process(
        [(180.0, 200.0, 300.0), (60.0, 100.0, 700.0)],
        [
            ("HPS", "Hot", 240.0, 239.0, 60.0),
            ("Oil", "Hot", 260.0, 100.0, 25.0),
            ("HW", "Hot", 120.0, 70.0, 20.0),
        ],
    ).master_zone

    hot, _cold = _target_prepared_utility_load_profile_duties(
        prepare_utility_load_profile(zone, prepare_direct_integration_profile(zone)),
        hot_utilities=zone.hot_utilities,
        cold_utilities=zone.cold_utilities,
        period_idx=0,
    )

    duties = dict(zip((u.name for u in zone.hot_utilities), hot, strict=True))
    assert duties == pytest.approx({"HPS": 300.0, "Oil": 0.0, "HW": 700.0}, abs=1e-6)


def test_a_case_can_target_its_utilities_by_temperature():
    # The user's answer of 2026-12-21 (R4.6): a case utility placement
    # writes keeps the temperature cascade its levels were placed by, so
    # DIRECT_UTILITY_ORDER "temperature" uses the coldest hot utility first
    # whatever its price, as targeting did before.
    problem = _basic_pinch_with_lps(60.0, {"DIRECT_UTILITY_ORDER": "temperature"})
    target = problem.target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["LPS"] == pytest.approx(140.0, abs=1e-6)
