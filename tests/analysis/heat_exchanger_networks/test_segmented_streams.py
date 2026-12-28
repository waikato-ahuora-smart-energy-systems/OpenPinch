from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, seed, settings
from hypothesis import strategies as st

from OpenPinch.analysis.heat_exchanger_networks.extraction.service import (
    extract_heat_exchanger_network,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.approach import (
    _utility_outlet_temperature_contribution,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.piecewise import (
    _utility_cost_expression,
)
from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
    PinchDecompModel,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import (
    pinch_design_decomposition as pdm_decomposition,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    _temperature_contribution,
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
    PiecewiseThermalProfile,
    duty_aligned_area_contributions,
    profile_from_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition import (
    build_pinch_design_decomposition,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import PyomoModel
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.configuration import tol
from OpenPinch.domain.enums import StreamType
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.stream_segment import StreamSegment
from OpenPinch.domain.zone import Zone
from tests.strategies.stream_segments import segmented_streams


def _profile(prefix: str, *, hot: bool) -> PiecewiseThermalProfile:
    if hot:
        temperatures_in = np.array([473.15, 423.15])
        temperatures_out = np.array([423.15, 373.15])
        htcs = np.array([2.0, 1.0])
    else:
        temperatures_in = np.array([323.15, 373.15])
        temperatures_out = np.array([373.15, 423.15])
        htcs = np.array([1.0, 2.0])
    return PiecewiseThermalProfile(
        identities=(f"{prefix}.S1", f"{prefix}.S2"),
        temperatures_in=temperatures_in,
        temperatures_out=temperatures_out,
        duties=np.array([50.0, 100.0]),
        heat_capacity_flowrates=np.array([1.0, 2.0]),
        heat_transfer_coefficients=htcs,
    )


# Price times duty and capital pass through unscaled (1000 h/y, CRF = 1), so
# the expected costs below are the segment prices times the duties.
UNIT_COST_BASIS = {
    "COSTING_ANNUAL_OP_TIME": 1000.0,
    "COSTING_DISCOUNT_RATE": 0.0,
    "COSTING_SERVICE_LIFE": 1.0,
}


def _segmented_problem(
    *,
    cold_second_duty: float = 100.0,
    segmented_utility: bool = False,
    segmented_cold_utility: bool = False,
    hot_utility_dt_cont: tuple[float, float] = (0.0, 0.0),
    cold_utility_dt_cont: tuple[float, float] = (0.0, 0.0),
) -> PinchProblem:
    hot_utility = (
        {
            "name": "HU",
            "type": "Hot",
            "segments": [
                {
                    "t_supply": 250.0,
                    "t_target": 225.0,
                    "heat_flow": 50.0,
                    "htc": 2.0,
                    "price": 20.0,
                    "dt_cont": hot_utility_dt_cont[0],
                },
                {
                    "t_supply": 225.0,
                    "t_target": 200.0,
                    "heat_flow": 100.0,
                    "htc": 1.0,
                    "price": 80.0,
                    "dt_cont": hot_utility_dt_cont[1],
                },
            ],
        }
        if segmented_utility
        else {
            "name": "HU",
            "type": "Hot",
            "t_supply": 250.0,
            "t_target": 249.99,
            "htc": 2.0,
        }
    )
    cold_utility = (
        {
            "name": "CU",
            "type": "Cold",
            "segments": [
                {
                    "t_supply": 20.0,
                    "t_target": 45.0,
                    "heat_flow": 50.0,
                    "htc": 2.0,
                    "price": 30.0,
                    "dt_cont": cold_utility_dt_cont[0],
                },
                {
                    "t_supply": 45.0,
                    "t_target": 70.0,
                    "heat_flow": 100.0,
                    "htc": 1.0,
                    "price": 90.0,
                    "dt_cont": cold_utility_dt_cont[1],
                },
            ],
        }
        if segmented_cold_utility
        else {
            "name": "CU",
            "type": "Cold",
            "t_supply": 20.0,
            "t_target": 20.01,
            "htc": 2.0,
        }
    )
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot parent",
                    "segments": [
                        {
                            "t_supply": 200.0,
                            "t_target": 150.0,
                            "heat_flow": 50.0,
                            "htc": 2.0,
                        },
                        {
                            "t_supply": 150.0,
                            "t_target": 100.0,
                            "heat_flow": 100.0,
                            "htc": 1.0,
                        },
                    ],
                },
                {
                    "zone": "Site",
                    "name": "Cold parent",
                    "segments": [
                        {
                            "t_supply": 50.0,
                            "t_target": 100.0,
                            "heat_flow": 50.0,
                            "htc": 1.0,
                        },
                        {
                            "t_supply": 100.0,
                            "t_target": 150.0,
                            "heat_flow": cold_second_duty,
                            "htc": 2.0,
                        },
                    ],
                },
            ],
            "utilities": [
                hot_utility,
                cold_utility,
            ],
            "options": dict(UNIT_COST_BASIS),
        },
        project_name="Site",
    )


def test_solver_arrays_keep_parent_axes_and_add_ordered_segment_tensors():
    arrays = problem_to_solver_arrays(_segmented_problem(), 10.0)

    assert arrays.arrays["hot_segment_count"].tolist() == [2]
    assert arrays.arrays["cold_segment_count"].tolist() == [2]
    assert arrays.arrays["hot_segment_mask_period"].shape == (1, 1, 2)
    np.testing.assert_allclose(
        arrays.arrays["hot_segment_cumulative_duty_period"][0, 0],
        [0.0, 50.0, 150.0],
    )
    hot_parent_key = arrays.stream_identities["hot_process_streams"][0]
    assert arrays.arrays["hot_segment_identities"][0].tolist() == [
        f"{hot_parent_key}.S1",
        f"{hot_parent_key}.S2",
    ]
    assert arrays.arrays["f_h_period"][0, 0] == 0.0
    assert arrays.arrays["f_c_period"][0, 0] == 0.0
    assert len(arrays.axis_maps["hot_process_streams"]) == 1
    assert len(arrays.axis_maps["cold_process_streams"]) == 1


def test_segmented_utility_arrays_and_cost_profile_use_local_prices_exactly():
    problem = _segmented_problem(segmented_utility=True)
    arrays = problem_to_solver_arrays(problem, 10.0)
    profile = profile_from_solver_arrays(
        arrays,
        side="hot_utility",
        parent_index=0,
        period_index=0,
    )

    assert arrays.arrays["hot_utility_parent_segmented"].tolist() == [True]
    np.testing.assert_allclose(profile.prices, [20.0, 80.0])
    np.testing.assert_allclose(profile.cumulative_costs, [0.0, 1000.0, 9000.0])
    assert profile.cost_at_heat(25.0) == pytest.approx(500.0)
    assert profile.cost_at_heat(50.0) == pytest.approx(1000.0)
    assert profile.cost_at_heat(75.0) == pytest.approx(3000.0)
    assert profile.cost_at_heat(150.0) == pytest.approx(9000.0)


def test_segmented_utility_dt_cont_tensors_and_boundary_mapping_are_local():
    problem = _segmented_problem(
        segmented_utility=True,
        segmented_cold_utility=True,
        hot_utility_dt_cont=(0.2, 0.8),
        cold_utility_dt_cont=(0.7, 0.3),
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    hot_profile = profile_from_solver_arrays(
        arrays,
        side="hot_utility",
        parent_index=0,
        period_index=0,
    )
    cold_profile = profile_from_solver_arrays(
        arrays,
        side="cold_utility",
        parent_index=0,
        period_index=0,
    )

    np.testing.assert_allclose(
        arrays.arrays["hot_utility_segment_dt_cont_period"][0, 0],
        [0.2, 0.8],
    )
    np.testing.assert_allclose(
        arrays.arrays["cold_utility_segment_dt_cont_period"][0, 0],
        [0.7, 0.3],
    )
    assert hot_profile.temperature_contribution_at_heat(0.0) == pytest.approx(0.2)
    assert hot_profile.temperature_contribution_at_heat(25.0) == pytest.approx(0.2)
    assert hot_profile.temperature_contribution_at_heat(50.0) == pytest.approx(0.8)
    assert hot_profile.temperature_contribution_at_heat(75.0) == pytest.approx(0.8)
    assert cold_profile.temperature_contribution_at_heat(0.0) == pytest.approx(0.7)
    assert cold_profile.temperature_contribution_at_heat(50.0) == pytest.approx(0.7)
    assert cold_profile.temperature_contribution_at_heat(75.0) == pytest.approx(0.3)


def test_flat_utility_dt_cont_keeps_scalar_contribution():
    arrays = problem_to_solver_arrays(_segmented_problem(), 10.0)
    model = StageWiseModel.__new__(StageWiseModel)
    model.solver_arrays = arrays
    model.T_hu_cont_period = arrays.arrays["T_hu_cont_period"]
    model.T_cu_cont_period = arrays.arrays["T_cu_cont_period"]

    assert _utility_outlet_temperature_contribution(model, "hot", 0, 0, 0, 25.0) == 5.0
    assert _utility_outlet_temperature_contribution(model, "cold", 0, 0, 0, 25.0) == 5.0


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_segmented_utility_dt_cont_mapping_is_built_into_stagewise_constraints():
    arrays = problem_to_solver_arrays(
        _segmented_problem(
            segmented_utility=True,
            segmented_cold_utility=True,
            hot_utility_dt_cont=(0.2, 0.8),
            cold_utility_dt_cont=(0.7, 0.3),
        ),
        10.0,
    )

    model = StageWiseModel(
        name="utility-dt-cont",
        framework="TDM",
        solver="highs",
        solver_arrays=arrays,
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total utility",
        non_isothermal_model=False,
        integers=False,
        tol=1e-3,
    )

    # Inlet contributions are [period][utility].
    assert model.T_hu_in_cont_by_period == [[0.2]]
    assert model.T_cu_in_cont_by_period == [[0.7]]
    # Verification bounds every terminal by the least segment contribution.
    assert model.dT_hu_min_period == [
        [[0.2 + value for value in model.T_c_cont_period[0]]]
    ]
    assert model.dT_cu_min_period == [
        [[value + 0.3] for value in model.T_h_cont_period[0]]
    ]
    assert len(model.T_hu_out_cont_by_period) == 1
    assert len(model.T_cu_out_cont_by_period) == 1
    assert len(model.T_hu_solved_out_by_period) == 1
    assert len(model.T_cu_solved_out_by_period) == 1
    contribution_mappings = [
        mapping
        for mapping in model._piecewise_active_mappings
        if "segment_index_at_heat" in mapping
    ]
    assert len(contribution_mappings) == 2
    assert contribution_mappings[0]["segment_index_at_heat"](50.0) == 1
    assert contribution_mappings[1]["segment_index_at_heat"](50.0) == 0


@seed(20260715)
@given(
    st.floats(min_value=1.0, max_value=100.0, allow_nan=False),
    st.floats(min_value=1.0, max_value=100.0, allow_nan=False),
    # A negative price is a credit for exported steam.
    st.floats(min_value=-500.0, max_value=500.0, allow_nan=False),
    st.floats(min_value=-500.0, max_value=500.0, allow_nan=False),
)
@settings(max_examples=30)
def test_piecewise_utility_cost_conserves_full_segment_cost(
    first_duty,
    second_duty,
    first_price,
    second_price,
):
    profile = PiecewiseThermalProfile(
        identities=("HU.S1", "HU.S2"),
        temperatures_in=np.array([500.0, 450.0]),
        temperatures_out=np.array([450.0, 400.0]),
        duties=np.array([first_duty, second_duty]),
        heat_capacity_flowrates=np.array([first_duty / 50.0, second_duty / 50.0]),
        heat_transfer_coefficients=np.array([1.0, 1.0]),
        prices=np.array([first_price, second_price]),
    )

    expected = first_price * first_duty + second_price * second_duty
    assert profile.cost_at_heat(profile.total_duty) == pytest.approx(expected)


def test_a_segmented_credit_bounds_the_cost_by_its_least_and_largest():
    # Steam raised at a credit of 30 then 90 $/kW/y over 50 and 100 kW: its
    # cost runs from 0 down to -(50 x 30 + 100 x 90) = -10,500 $/y.
    pytest.importorskip("pyomo.environ")
    problem = _segmented_problem(segmented_cold_utility=True)
    arrays = problem_to_solver_arrays(problem, 10.0)
    arrays.arrays["cold_utility_segment_price_period"][0, 0] = [-30.0, -90.0]
    model = SimpleNamespace(
        m=PyomoModel(),
        solver="ipopt",
        solver_arrays=arrays,
        _piecewise_active_mappings=[],
    )

    cost = _utility_cost_expression(model, "cold", 0, 150.0, utility=0)

    assert cost.bounds == pytest.approx((-10_500.0, 0.0))


def test_multiperiod_segmented_utility_cost_profiles_keep_stable_identities():
    def period_value(values, unit):
        return {"values": values, "unit": unit}

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot process",
                    "t_supply": 200.0,
                    "t_target": 100.0,
                    "heat_flow": period_value([150.0, 150.0], "kW"),
                },
                {
                    "zone": "Site",
                    "name": "Cold process",
                    "t_supply": 50.0,
                    "t_target": 150.0,
                    "heat_flow": period_value([225.0, 225.0], "kW"),
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "segments": [
                        {
                            "t_supply": period_value([250.0, 260.0], "degC"),
                            "t_target": period_value([225.0, 235.0], "degC"),
                            "heat_flow": period_value([50.0, 100.0], "kW"),
                            "price": period_value([20.0, 40.0], "$/MWh"),
                            "dt_cont": period_value([0.2, 0.6], "delta_degC"),
                        },
                        {
                            "t_supply": period_value([225.0, 235.0], "degC"),
                            "t_target": period_value([200.0, 210.0], "degC"),
                            "heat_flow": period_value([100.0, 100.0], "kW"),
                            "price": period_value([80.0, 20.0], "$/MWh"),
                            "dt_cont": period_value([0.8, 0.3], "delta_degC"),
                        },
                    ],
                },
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 20.01,
                },
            ],
            "options": {
                **UNIT_COST_BASIS,
                "PROBLEM_PERIOD_IDS": ["base", "peak"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
            },
        },
        project_name="Site",
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    profiles = [
        profile_from_solver_arrays(
            arrays,
            side="hot_utility",
            parent_index=0,
            period_index=period_index,
        )
        for period_index in range(2)
    ]

    assert profiles[0].identities == profiles[1].identities
    np.testing.assert_allclose(profiles[0].cumulative_duties, [0.0, 50.0, 150.0])
    np.testing.assert_allclose(profiles[1].cumulative_duties, [0.0, 100.0, 200.0])
    assert profiles[0].cost_at_heat(75.0) == pytest.approx(3000.0)
    assert profiles[1].cost_at_heat(150.0) == pytest.approx(5000.0)
    np.testing.assert_allclose(profiles[0].temperature_contributions, [0.2, 0.8])
    np.testing.assert_allclose(profiles[1].temperature_contributions, [0.6, 0.3])
    assert profiles[0].temperature_contribution_at_heat(50.0) == pytest.approx(0.8)
    assert profiles[1].temperature_contribution_at_heat(100.0) == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("base", "multiplier", "expected"),
    [
        (3.0, 2.0, 6.0),
        (12.0, 2.0, 24.0),
        # No per-stream fallback: the 0.1 K floor is on the pair
        # (``pair_minimum_approach``), so a zero stays zero.
        (0.0, 2.0, 0.0),
        (tol / 4.0, 2.0, tol / 2.0),
        (tol, 2.0, 2.0 * tol),
    ],
)
def test_effective_temperature_contribution_is_the_scaled_value(
    base, multiplier, expected
):
    stream = Stream(
        supply_temperature=200.0,
        target_temperature=100.0,
        heat_flow=100.0,
        delta_t_contribution=base,
        delta_t_contribution_multiplier=multiplier,
    )
    assert _temperature_contribution(stream, 20.0) == pytest.approx(expected, abs=1e-12)
    assert stream.delta_t_contribution.value == pytest.approx(base)


def test_effective_temperature_contribution_selects_operating_period():
    stream = Stream(
        supply_temperature=[200.0, 210.0, 220.0],
        target_temperature=[100.0, 110.0, 120.0],
        heat_flow=[100.0, 100.0, 100.0],
        delta_t_contribution={"values": [0.0, 3.0, 12.0], "unit": "delta_degC"},
        delta_t_contribution_multiplier=2.0,
    )
    assert [
        _temperature_contribution(stream, 20.0, period_idx=n) for n in range(3)
    ] == pytest.approx([0.0, 6.0, 24.0], abs=1e-12)  # a zero stays zero


@seed(20260918)
@given(
    segmented_streams(),
    st.floats(min_value=0.1, max_value=4.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30)
def test_effective_segment_contributions_are_independent_of_solver_approach(
    stream, multiplier
):
    for index in range(stream.segment_count):
        stream.update_segment(index, delta_t_contribution=float(index + 1))
    stream.delta_t_contribution_multiplier = multiplier
    for index, segment in enumerate(stream.segments):
        expected = (index + 1) * multiplier
        assert _temperature_contribution(segment, 0.1) == pytest.approx(expected)
        assert _temperature_contribution(segment, 100.0) == pytest.approx(expected)
        assert segment.delta_t_contribution.value == pytest.approx(index + 1)


def test_pdm_targeting_applies_hen_dtmin_to_every_expanded_segment(monkeypatch):
    problem = _segmented_problem()
    observed = {}

    def capture_targeting_zone(zone, args=None):
        assert args == {"period_id": "0"}
        numeric = zone.process_streams.segment_numeric_view()
        observed["dt_cont"] = numeric.dt_cont.copy()
        observed["t_min_star"] = numeric.t_min_star.copy()
        observed["t_max_star"] = numeric.t_max_star.copy()
        return SimpleNamespace(
            hot_utility_target=10.0,
            cold_utility_target=10.0,
            heat_recovery_target=140.0,
            hot_pinch=100.0,
            cold_pinch=90.0,
            hot_utilities=StreamCollection(),
            cold_utilities=StreamCollection(),
        )

    monkeypatch.setattr(
        pdm_decomposition,
        "compute_direct_integration_targets",
        capture_targeting_zone,
    )

    pdm_decomposition._calculate_openpinch_targets(problem, dTmin=10.0)

    np.testing.assert_allclose(observed["dt_cont"], [5.0, 5.0, 5.0, 5.0])
    np.testing.assert_allclose(
        observed["t_min_star"],
        [145.0, 95.0, 55.0, 105.0],
    )
    np.testing.assert_allclose(
        observed["t_max_star"],
        [195.0, 145.0, 105.0, 155.0],
    )
    # The source streams keep their THERMAL_DT_CONT default; only the detached
    # targeting zone is rescaled to the HEN dTmin.
    for stream in problem.master_zone.process_streams:
        assert float(stream.delta_t_contribution.to("delta_degC").value) == 5.0
        assert all(
            float(segment.delta_t_contribution.to("delta_degC").value) == 5.0
            for segment in stream.segments
        )


def test_pdm_preserves_effective_contributions_per_segment_and_period():
    stream = Stream(
        name="Multiperiod segmented hot stream",
        segments=[
            StreamSegment(
                supply_temperature=[200.0, 210.0],
                target_temperature=[150.0, 160.0],
                heat_flow=[50.0, 60.0],
                delta_t_contribution=[1.0, 9.0],
            ),
            StreamSegment(
                supply_temperature=[150.0, 160.0],
                target_temperature=[100.0, 110.0],
                heat_flow=[100.0, 120.0],
                delta_t_contribution=[0.0, tol / 4.0],
            ),
        ],
    )
    zone = Zone()
    zone.hot_streams.add(stream)
    zone.dt_cont_multiplier = 2.0

    pdm_decomposition._apply_hen_dt_cont_convention(zone, dTmin=14.0)

    # Effective contributions (2, 18) scale by the multiplier
    # dTmin / (2 * THERMAL_DT_CONT) = 14 / 10; a zero stays zero.
    assert zone.dt_cont_multiplier == 1.0
    assert zone.config.thermal.dt_cont == pytest.approx(7.0)
    np.testing.assert_allclose(
        stream.segments[0].delta_t_contribution.to("delta_degC").period_values,
        [2.8, 25.2],
    )
    np.testing.assert_allclose(
        stream.segments[1].delta_t_contribution.to("delta_degC").period_values,
        # 0 and tol / 4, times the zone multiplier 2 and the task's 1.4.
        [0.0, tol / 4.0 * 2.0 * 1.4],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        stream.delta_t_contribution.to("delta_degC").period_values,
        [2.8, 25.2],
    )


@seed(20260715)
@given(
    segmented_streams(),
    # A synthesis task's internal approach is 2 * THERMAL_DT_CONT * m > 0.
    st.floats(
        min_value=0.1,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=30)
def test_pdm_fallback_matches_arrays_and_is_idempotent_for_segments(stream, dTmin):
    minimum = dTmin / 2.0
    original = []
    for index in range(stream.segment_count):
        value = minimum / 2.0 if index % 2 == 0 else minimum * 2.0 + index
        stream.update_segment(index, delta_t_contribution=value)
        original.append(value)

    zone = Zone()
    destination = (
        zone.hot_streams
        if stream.stream_type == StreamType.Hot.value
        else zone.cold_streams
    )
    destination.add(stream)

    zone.dt_cont_multiplier = 2.0
    reference = zone.config.thermal.dt_cont
    effective = np.asarray(original) * 2.0
    task_multiplier = dTmin / (2.0 * reference)
    scaled = effective * task_multiplier
    # A zero contribution stays zero: the 0.1 K floor is on the pair.
    expected = scaled
    from_arrays = [
        _temperature_contribution(segment, dTmin, reference_dt_cont=reference)
        for segment in next(iter(zone.process_streams)).segments
    ]
    np.testing.assert_allclose(from_arrays, expected)
    pdm_decomposition._apply_hen_dt_cont_convention(zone, dTmin=dTmin)
    pdm_decomposition._apply_hen_dt_cont_convention(zone, dTmin=dTmin)
    numeric = zone.process_streams.segment_numeric_view()
    np.testing.assert_allclose(numeric.dt_cont, expected)
    np.testing.assert_allclose(
        [
            float(segment.delta_t_contribution.to("delta_degC").value)
            for segment in next(iter(zone.process_streams)).segments
        ],
        expected,
    )
    assert float(
        next(iter(zone.process_streams)).delta_t_contribution.to("delta_degC").value
    ) == (pytest.approx(expected[0]))


def test_duty_aligned_area_slices_use_local_htcs_and_sum_exactly():
    contributions = duty_aligned_area_contributions(
        _profile("Hot", hot=True),
        _profile("Cold", hot=False),
        duty=120.0,
        hot_inlet_temperature=473.15,
        cold_inlet_temperature=323.15,
        period="normal",
    )

    assert [item.duty for item in contributions] == pytest.approx([50.0, 20.0, 50.0])
    assert [item.hot_segment_identity for item in contributions] == [
        "Hot.S1",
        "Hot.S2",
        "Hot.S2",
    ]
    assert sum(item.duty for item in contributions) == pytest.approx(120.0)
    assert [item.lmtd for item in contributions] == pytest.approx(
        [51.4924769228, 40.0, 51.4924769228]
    )
    assert sum(item.area for item in contributions) == pytest.approx(3.6630468947)


def test_duty_aligned_area_slices_tolerate_solver_overshoot_relative_to_duty():
    # The solver accepts constraint violations far above 1e-6 kW, so a match
    # using a 15 MW profile in full can come back 2e-6 kW over it. Slicing
    # rejected that with an absolute 1e-6 kW check.
    scale = 1e5

    def scaled(profile):
        return PiecewiseThermalProfile(
            identities=profile.identities,
            temperatures_in=profile.temperatures_in,
            temperatures_out=profile.temperatures_out,
            duties=profile.duties * scale,
            heat_capacity_flowrates=profile.heat_capacity_flowrates * scale,
            heat_transfer_coefficients=profile.heat_transfer_coefficients,
        )

    contributions = duty_aligned_area_contributions(
        scaled(_profile("Hot", hot=True)),
        scaled(_profile("Cold", hot=False)),
        duty=150.0 * scale + 2e-6,
        hot_inlet_temperature=473.15,
        cold_inlet_temperature=323.15,
        period="normal",
    )

    assert sum(item.duty for item in contributions) == pytest.approx(
        150.0 * scale, rel=1e-12
    )

    with pytest.raises(ValueError, match="exceeds an available parent segment"):
        duty_aligned_area_contributions(
            scaled(_profile("Hot", hot=True)),
            scaled(_profile("Cold", hot=False)),
            duty=151.0 * scale,
            hot_inlet_temperature=473.15,
            cold_inlet_temperature=323.15,
            period="normal",
        )


def test_duty_aligned_area_slices_drop_a_solver_noise_sliver_past_a_boundary():
    # Couenne on Linux returns a 50 kW hot utility load as 50.000002 kW; the
    # 2e-6 kW past the first segment's end is solver noise, not a second
    # segment in use.
    contributions = duty_aligned_area_contributions(
        _profile("Hot", hot=True),
        _profile("Cold", hot=False),
        duty=50.0 + 2e-6,
        hot_inlet_temperature=473.15,
        cold_inlet_temperature=323.15,
        period="normal",
    )

    assert {item.hot_segment_identity for item in contributions} == {"Hot.S1"}
    assert sum(item.duty for item in contributions) == pytest.approx(50.0)


def test_piecewise_profile_rejects_discontinuity_and_out_of_range_lookup():
    with pytest.raises(ValueError, match="continuous"):
        PiecewiseThermalProfile(
            identities=("S1", "S2"),
            temperatures_in=np.array([473.15, 420.0]),
            temperatures_out=np.array([423.15, 373.15]),
            duties=np.array([50.0, 100.0]),
            heat_capacity_flowrates=np.array([1.0, 2.0]),
            heat_transfer_coefficients=np.array([2.0, 1.0]),
        )

    with pytest.raises(ValueError, match="outside"):
        _profile("Hot", hot=True).heat_at_temperature(500.0)


def test_design_area_uses_maximum_period_total_not_segment_maxima():
    normal = duty_aligned_area_contributions(
        _profile("Hot", hot=True),
        _profile("Cold", hot=False),
        duty=120.0,
        hot_inlet_temperature=473.15,
        cold_inlet_temperature=323.15,
        period="normal",
    )
    peak = tuple(
        item.model_copy(
            update={
                "period": "peak",
                "lmtd": item.lmtd / 2.0,
                "area": item.area * 2.0,
            }
        )
        for item in normal
    )

    normal_area = sum(item.area for item in normal)
    peak_area = sum(item.area for item in peak)
    assert max(normal_area, peak_area) == pytest.approx(2.0 * normal_area)


@seed(20260715)
@given(st.floats(min_value=1.0, max_value=149.0, allow_nan=False))
@settings(max_examples=30)
def test_slice_duty_and_area_sum_invariants(duty):
    contributions = duty_aligned_area_contributions(
        _profile("Hot", hot=True),
        _profile("Cold", hot=False),
        duty=duty,
        hot_inlet_temperature=473.15,
        cold_inlet_temperature=323.15,
        period="normal",
    )

    assert sum(item.duty for item in contributions) == pytest.approx(duty)
    assert sum(item.area for item in contributions) == pytest.approx(
        sum(item.duty / item.overall_htc / item.lmtd for item in contributions)
    )


def test_extraction_retains_one_parent_exchanger_with_segment_area_details():
    arrays = problem_to_solver_arrays(_segmented_problem(), 10.0)
    solved = SimpleNamespace(
        S=1,
        Q_r=[[[120.0]]],
        Q_r_by_period=[[[[120.0]]]],
        z=[[[1.0]]],
        z_allowed=[[[1]]],
        Q_h=[0.0],
        Q_c=[0.0],
        z_hu=[0.0],
        z_cu=[0.0],
        T_h=[[473.15, 388.15]],
        T_c=[[408.15, 323.15]],
        T_h_by_period=[[[473.15, 388.15]]],
        T_c_by_period=[[[408.15, 323.15]]],
        area_r=[[[999.0]]],
    )

    network = extract_heat_exchanger_network(solved, arrays, run_id="segmented")

    assert len(network.exchangers) == 1
    exchanger = network.exchangers[0]
    assert exchanger.source_stream.endswith("Hot parent")
    assert exchanger.sink_stream.endswith("Cold parent")
    assert exchanger.state().duty == pytest.approx(120.0)
    assert exchanger.area == pytest.approx(3.6630468947)
    assert len(exchanger.segment_area_contributions) == 3


def test_verification_keeps_segment_failures_without_aggregate_cp_metadata():
    arrays = problem_to_solver_arrays(_segmented_problem(), 10.0)
    solved = SimpleNamespace(
        S=1,
        Q_r=[[[120.0]]],
        Q_r_by_period=[[[[120.0]]]],
        z=[[[1.0]]],
        z_allowed=[[[1]]],
        Q_h=[0.0],
        Q_c=[0.0],
        z_hu=[0.0],
        z_cu=[0.0],
        T_h=[[473.15, 388.15]],
        T_c=[[408.15, 323.15]],
        T_h_by_period=[[[473.15, 388.15]]],
        T_c_by_period=[[[408.15, 323.15]]],
        area_r=[[[999.0]]],
    )
    network = extract_heat_exchanger_network(solved, arrays, run_id="segmented")
    exchanger = network.exchangers[0]
    first, *rest = exchanger.segment_area_contributions
    bad_exchanger = exchanger.model_copy(
        update={
            "segment_area_contributions": (
                first.model_copy(update={"duty": first.duty + 5.0}),
                *rest,
            )
        }
    )
    network = network.model_copy(
        update={"exchangers": (bad_exchanger,), "source_metadata": {}}
    )

    assert any(
        "segment duty" in failure for failure in verify_network_feasibility(network)
    )


def _binary_available(name: str) -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
        require_solver_binary,
    )

    try:
        require_solver_binary(name, purpose="segmented-stream solves")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
# A string condition is evaluated when the test runs, so collecting this module
# does not import the solver packages.
@pytest.mark.skipif("not _binary_available('couenne')", reason="needs couenne")
@pytest.mark.parametrize("non_isothermal_model", [False, True])
def test_couenne_stagewise_uses_parent_heat_coordinates_and_segment_area_totals(
    non_isothermal_model,
):
    model = StageWiseModel(
        name=f"segmented-parent-noniso-{non_isothermal_model}",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(_segmented_problem(), 10.0),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=non_isothermal_model,
        integers=True,
        tol=1e-6,
    )

    model.optimise(False)

    assert model.mSuccess == 1
    assert model.Q_r_total == pytest.approx(150.0)
    assert model.Q_coordinate_h_by_period
    contributions = model.segment_area_contributions_by_period[0][0][0][0]
    assert sum(item.duty for item in contributions) == pytest.approx(150.0)
    assert model.area_r[0][0][0] == pytest.approx(
        sum(item.area for item in contributions)
    )
    assert model.dqda[0][0][0] > 0.0
    assert model.verify() == (True, [])


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('ipopt')", reason="needs ipopt")
def test_ipopt_stagewise_stabilises_or_reports_integer_solver_guidance():
    model = StageWiseModel(
        name="segmented-parent-ipopt",
        framework="TDM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(_segmented_problem(), 10.0),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=False,
        integers=False,
        tol=1e-6,
    )

    model.optimise(False)

    assert model._piecewise_active_mappings
    # Ipopt can stop short of convergence here (termination "other"), which
    # keeps the values but is no optimum; only a converged solve is checked.
    if model.solver_run.failure_reason is not None:
        assert "use Couenne or HiGHS" in model.solver_run.failure_reason
    elif model.solver_run.converged:
        assert model.Q_r_total == pytest.approx(150.0)


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('couenne')", reason="needs couenne")
def test_couenne_utility_exchanger_uses_segment_area_contributions():
    model = StageWiseModel(
        name="segmented-parent-utility",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(
            _segmented_problem(cold_second_duty=50.0),
            10.0,
        ),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        # Couenne finds this network at once but takes minutes to prove it
        # optimal; the incumbent at the time limit is what is checked.
        solver_options={"time_limit": 5},
    )

    model.optimise(False)

    assert model.mSuccess == 1
    # Segment contributions are [period][stream][utility].
    contributions = model.segment_area_cu_contributions_by_period[0][0][0]
    assert contributions
    assert sum(item.duty for item in contributions) == pytest.approx(
        model.Q_cu_total_by_period[0]
    )
    assert model.area_cu[0][0] == pytest.approx(
        sum(item.area for item in contributions)
    )
    assert model.verify() == (True, [])


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('couenne')", reason="needs couenne")
@pytest.mark.parametrize(
    ("cold_second_duty", "expected_load", "expected_cost", "expected_segments"),
    [
        (150.0, 50.0, 1000.0, 1),
        (175.0, 75.0, 3000.0, 2),
    ],
)
def test_couenne_segmented_hot_utility_uses_exact_traversed_segment_cost(
    cold_second_duty,
    expected_load,
    expected_cost,
    expected_segments,
):
    model = StageWiseModel(
        name="segmented-priced-hot-utility",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(
            _segmented_problem(
                cold_second_duty=cold_second_duty,
                segmented_utility=True,
            ),
            10.0,
        ),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
    )

    model.optimise(False)

    assert model.mSuccess == 1
    assert model.Q_hu_total_by_period[0] == pytest.approx(expected_load)
    assert model.hu_cost_total == pytest.approx(expected_cost)
    assert model.hu_cost_total != pytest.approx(
        model.hu_cost_period[0][0] * model.Q_hu_total_by_period[0]
    )
    contributions = model.segment_area_hu_contributions_by_period[0][0][0]
    assert contributions
    assert len({item.hot_segment_identity for item in contributions}) == (
        expected_segments
    )


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('couenne')", reason="needs couenne")
def test_couenne_segmented_cold_utility_uses_exact_traversed_segment_cost():
    model = StageWiseModel(
        name="segmented-priced-cold-utility",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(
            _segmented_problem(
                cold_second_duty=50.0,
                segmented_cold_utility=True,
            ),
            10.0,
        ),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
    )

    model.optimise(False)

    assert model.mSuccess == 1
    assert model.Q_cu_total_by_period[0] == pytest.approx(50.0)
    assert model.cu_cost_total == pytest.approx(1500.0)
    assert model.cu_cost_total != pytest.approx(
        model.cu_cost_period[0][0] * model.Q_cu_total_by_period[0]
    )
    contributions = model.segment_area_cu_contributions_by_period[0][0][0]
    assert contributions
    # The 50 kW exactly fills the first segment, so the solve may end a
    # feasibility sliver (about 4e-6 kW) into the second; that is not a
    # traversed segment.
    assert {
        item.cold_segment_identity for item in contributions if item.duty > 1e-3
    } == {model.solver_arrays.stream_identities["cold_utility_segments"][0]}


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('ipopt')", reason="needs ipopt")
def test_ipopt_segmented_utility_cost_stabilises_or_reports_guidance():
    model = StageWiseModel(
        name="segmented-priced-hot-utility-ipopt",
        framework="TDM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            _segmented_problem(
                cold_second_duty=150.0,
                segmented_utility=True,
            ),
            10.0,
        ),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=False,
        tol=1e-6,
    )

    model.optimise(False)

    assert model._piecewise_active_mappings
    # As above, only a converged Ipopt solve is checked.
    if model.solver_run.failure_reason is not None:
        assert "use Couenne or HiGHS" in model.solver_run.failure_reason
    elif model.solver_run.converged:
        assert model.Q_hu_total_by_period[0] == pytest.approx(50.0)
        assert model.hu_cost_total == pytest.approx(1000.0)


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('couenne')", reason="needs couenne")
def test_couenne_pdm_clips_segment_profile_without_splitting_parent_identity():
    problem = _segmented_problem()
    arrays = problem_to_solver_arrays(problem, 10.0)
    decomposition = build_pinch_design_decomposition(
        problem,
        10.0,
        pinch_location="above",
    )
    model = PinchDecompModel(
        name="segmented-pdm-above",
        framework="PDM",
        solver="couenne",
        solver_arrays=arrays,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        pinch_loc="above",
        pinch_decomposition=decomposition,
        stage_selection="automated",
    )

    model.optimise(False)

    assert model.mSuccess == 1
    assert model.I == model.J == 1
    assert model.Q_r_total == pytest.approx(150.0)
    assert model.segment_area_contributions_by_period


def _highs_available() -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
    )

    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_highs_pdm_maps_segments_with_integer_intervals_in_one_solve():
    # HiGHS takes integers, so temperature and price profiles use the exact
    # interval binaries rather than relaxed selectors re-solved until stable.
    # Only the approach-contribution mappings stay relaxed, as with Couenne.
    problem = _segmented_problem(segmented_utility=True)
    model = PinchDecompModel(
        name="segmented-pdm-above",
        framework="PDM",
        solver="highs",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        pinch_loc="above",
        pinch_decomposition=build_pinch_design_decomposition(
            problem, 10.0, pinch_location="above"
        ),
        stage_selection="automated",
    )

    model.optimise(False)

    assert all(
        "segment_index_at_heat" in mapping
        for mapping in model._piecewise_active_mappings
    )
    assert model.mSuccess == 1
    assert model.Q_r_total == pytest.approx(150.0, abs=1e-6)


def _falling_cp_payload() -> dict:
    """A hot stream whose CP falls 300, 200, 100 kW/K from 150 to 70 C,
    cooled by one cooler; a cold stream heated by one heater."""

    def segment(t_supply, t_target, cp):
        return {
            "t_supply": {"unit": "degC", "value": t_supply},
            "t_target": {"unit": "degC", "value": t_target},
            "heat_flow": {"unit": "kW", "value": cp * (t_supply - t_target)},
            "htc": {"unit": "kW/m^2/K", "value": 1.0},
        }

    def utility(name, kind, supply, target):
        return {
            "name": name,
            "type": kind,
            "heat_flow": None,
            "htc": {"unit": "kW/m^2/K", "value": 5.0},
            "price": {"unit": "$/MWh", "value": 10.0},
            "t_supply": {"unit": "degC", "value": supply},
            "t_target": {"unit": "degC", "value": target},
        }

    segments = [segment(150, 130, 300), segment(130, 100, 200), segment(100, 70, 100)]
    return {
        "streams": [
            {
                "name": "H1",
                "zone": "Site/Process A",
                "heat_flow": {"unit": "kW", "value": 15_000.0},
                "t_supply": {"unit": "degC", "value": 150.0},
                "t_target": {"unit": "degC", "value": 70.0},
                "segments": segments,
            },
            {
                "name": "C1",
                "zone": "Site/Process A",
                "heat_capacity_flowrate": {"unit": "kW/delta_degC", "value": 10.0},
                "heat_flow": {"unit": "kW", "value": 500.0},
                "htc": {"unit": "kW/m^2/K", "value": 1.0},
                "t_supply": {"unit": "degC", "value": 30.0},
                "t_target": {"unit": "degC", "value": 80.0},
            },
        ],
        "utilities": [
            utility("HU", "Hot", 250.0, 249.0),
            utility("CU", "Cold", 20.0, 25.0),
        ],
        "options": {"HENS_SOLVER_EVM": "ipopt-pyomo", "THERMAL_DT_CONT": 5.0},
    }


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('ipopt')", reason="needs ipopt")
def test_a_hot_stream_whose_cp_falls_is_cooled_in_full():
    # The solver rounds heat(T) at each segment boundary; with CP falling,
    # the rounded span from supply to target is a little more than the
    # exact total, so a duty bound at the exact total made this infeasible.
    view = PinchProblem(_falling_cp_payload()).design.optimise_duties(
        {
            "recovery": [],
            "heaters": [{"stream": "C1", "id": "HX"}],
            "coolers": [{"stream": "H1", "id": "CX"}],
        },
        objective="utility",
    )

    assert view.total_cold_utility == pytest.approx(15_000.0, rel=1e-6)


def test_the_rounded_span_is_the_stream_duty_where_cp_falls_or_rises():
    # Rounding each boundary used to shift the ends, so the solver's span was
    # a little more than the duty where heat capacity falls and a duty bound
    # had to cover it. The curve is now exact at both ends.
    from OpenPinch.analysis.heat_exchanger_networks.models.thermal_profiles import (
        ThermalProfile,
    )

    def hot(cps):
        return ThermalProfile(
            side="hot",
            identities=("a", "b", "c"),
            t_in=(423.15, 403.15, 373.15),
            t_out=(403.15, 373.15, 343.15),
            cp=cps,
            htc=(1.0, 1.0, 1.0),
            dt_cont=(5.0, 5.0, 5.0),
            price=(0.0, 0.0, 0.0),
        )

    def rounded_span(profile):
        # A one-element array is taken for a solver expression and rounded.
        ends = np.array([profile.supply]), np.array([profile.target])
        return (profile.heat(ends[1]) - profile.heat(ends[0]))[0]

    falling = hot((300.0, 200.0, 100.0))
    assert rounded_span(falling) == pytest.approx(falling.total, rel=1e-12)
    assert falling.total == 15_000.0
    rising = hot((100.0, 200.0, 300.0))
    assert rounded_span(rising) == pytest.approx(rising.total, rel=1e-12)


def test_verification_accepts_a_segmented_exchanger_with_spare_area():
    # A rated or retrofitted exchanger reports its installed area, which may
    # exceed what its duty needs; as for single-segment exchangers, only too
    # little area fails.
    arrays = problem_to_solver_arrays(_segmented_problem(), 10.0)
    solved = SimpleNamespace(
        S=1,
        Q_r=[[[120.0]]],
        Q_r_by_period=[[[[120.0]]]],
        z=[[[1.0]]],
        z_allowed=[[[1]]],
        Q_h=[0.0],
        Q_c=[0.0],
        z_hu=[0.0],
        z_cu=[0.0],
        T_h=[[473.15, 388.15]],
        T_c=[[408.15, 323.15]],
        T_h_by_period=[[[473.15, 388.15]]],
        T_c_by_period=[[[408.15, 323.15]]],
        area_r=[[[999.0]]],
    )
    network = extract_heat_exchanger_network(solved, arrays, run_id="segmented")
    exchanger = network.exchangers[0]
    needed = exchanger.segment_design_area

    def failures(area):
        rated = exchanger.model_copy(update={"area": area})
        return [
            failure
            for failure in verify_network_feasibility(
                network.model_copy(update={"exchangers": (rated,)})
            )
            if "segment area" in failure
        ]

    assert failures(1.2 * needed) == []
    assert failures(0.8 * needed)


def _split_problem() -> PinchProblem:
    """A segmented hot stream that two cold streams split in one stage."""
    cold = [
        {
            "zone": "Site",
            "name": name,
            "t_supply": 40.0,
            "t_target": 140.0,
            "heat_flow": 150.0,
            "htc": 1.0,
        }
        for name in ("C1", "C2")
    ]
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot parent",
                    "segments": [
                        {
                            "t_supply": 200.0,
                            "t_target": 150.0,
                            "heat_flow": 100.0,
                            "htc": 1.0,
                        },
                        {
                            "t_supply": 150.0,
                            "t_target": 100.0,
                            "heat_flow": 200.0,
                            "htc": 1.0,
                        },
                    ],
                },
                *cold,
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "t_supply": 250.0,
                    "t_target": 249.99,
                    "htc": 2.0,
                },
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": 20.0,
                    "t_target": 20.01,
                    "htc": 2.0,
                },
            ],
            "options": dict(UNIT_COST_BASIS),
        },
        project_name="Site",
    )


def _half_flow_branch_area() -> float:
    """The area of one branch on half the hot stream's flow."""
    branch = PiecewiseThermalProfile(
        identities=("H.a", "H.b"),
        temperatures_in=np.array([473.15, 423.15]),
        temperatures_out=np.array([423.15, 373.15]),
        duties=np.array([50.0, 100.0]),
        heat_capacity_flowrates=np.array([1.0, 2.0]),
        heat_transfer_coefficients=np.array([1.0, 1.0]),
    )
    cold = PiecewiseThermalProfile(
        identities=("C",),
        temperatures_in=np.array([313.15]),
        temperatures_out=np.array([413.15]),
        duties=np.array([150.0]),
        heat_capacity_flowrates=np.array([1.5]),
        heat_transfer_coefficients=np.array([1.0]),
    )
    return sum(
        item.area
        for item in duty_aligned_area_contributions(
            branch,
            cold,
            duty=150.0,
            hot_inlet_temperature=473.15,
            cold_inlet_temperature=313.15,
            period="0",
        )
    )


def test_a_split_branch_is_sized_on_its_share_of_the_segmented_flow():
    """Two matches share the hot stream in one stage, each over the whole
    stage (200 to 100 C) on half its flow: each branch is sized on the
    profile at half flow, not on the whole stream's profile, which would
    end the branch at 137.5 C and understate its area."""
    arrays = problem_to_solver_arrays(_split_problem(), 10.0)
    solved = SimpleNamespace(
        S=1,
        Q_r=[[[150.0], [150.0]]],
        Q_r_by_period=[[[[150.0], [150.0]]]],
        z=[[[1.0], [1.0]]],
        z_allowed=[[[1], [1]]],
        Q_h=[0.0, 0.0],
        Q_c=[0.0],
        z_hu=[0.0, 0.0],
        z_cu=[0.0],
        T_h=[[473.15, 373.15]],
        T_c=[[413.15, 313.15], [413.15, 313.15]],
        T_h_by_period=[[[473.15, 373.15]]],
        T_c_by_period=[[[413.15, 313.15], [413.15, 313.15]]],
        area_r=[[[999.0], [999.0]]],
    )
    expected = _half_flow_branch_area()

    network = extract_heat_exchanger_network(solved, arrays, run_id="split")

    assert len(network.exchangers) == 2
    for exchanger in network.exchangers:
        slices = exchanger.segment_area_contributions
        assert sum(item.area for item in slices) == pytest.approx(expected)
        assert min(item.hot_outlet_temperature for item in slices) == pytest.approx(
            373.15
        )


def test_a_stagewise_split_branch_area_uses_its_share_of_the_flow():
    """The stage-wise model replaces each segmented match's area with its
    duty-aligned slices; a split branch is sized on its share of the flow,
    as extraction does."""
    from OpenPinch.analysis.heat_exchanger_networks.models._base.area import (
        _apply_segment_recovery_areas,
    )

    arrays = problem_to_solver_arrays(_split_problem(), 10.0)
    model = SimpleNamespace(
        solver_arrays=arrays,
        I=1,
        J=2,
        S=1,
        N_periods=1,
        period_ids=("0",),
        tol=1e-6,
        T_h_by_period=[[[473.15, 373.15]]],
        T_c_by_period=[[[413.15, 313.15], [413.15, 313.15]]],
        area_r_by_period=[[[[999.0], [999.0]]]],
        _active_binary_value=lambda value: value,
    )

    _apply_segment_recovery_areas(model, [[[[150.0], [150.0]]]])

    expected = _half_flow_branch_area()
    assert model.area_r[0][0][0] == pytest.approx(expected)
    assert model.area_r[0][1][0] == pytest.approx(expected)


def test_a_non_isothermal_branch_is_sized_on_its_solved_flow_share():
    """A non-isothermal model solves each branch's flow split (``X``, ``Y``)
    and lets branch outlets differ, so a branch's share of the flow is its
    split, not its share of the stage duty."""
    from OpenPinch.analysis.heat_exchanger_networks.models._base.area import (
        _apply_segment_recovery_areas,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
        branch_profile,
    )

    arrays = problem_to_solver_arrays(_split_problem(), 10.0)
    model = SimpleNamespace(
        solver_arrays=arrays,
        I=1,
        J=2,
        S=1,
        N_periods=1,
        period_ids=("0",),
        tol=1e-6,
        non_isothermal_model=True,
        X_by_period=[[[[0.6], [0.55]]]],
        Y_by_period=[[[[1.0]], [[1.0]]]],
        T_h_by_period=[[[473.15, 373.15]]],
        T_c_by_period=[[[413.15, 313.15], [413.15, 313.15]]],
        area_r_by_period=[[[[999.0], [999.0]]]],
        _active_binary_value=lambda value: value,
    )

    _apply_segment_recovery_areas(model, [[[[150.0], [150.0]]]])

    hot = profile_from_solver_arrays(arrays, side="hot", parent_index=0, period_index=0)
    cold = profile_from_solver_arrays(
        arrays, side="cold", parent_index=0, period_index=0
    )
    expected = sum(
        item.area
        for item in duty_aligned_area_contributions(
            branch_profile(hot, 0.6),
            cold,
            duty=150.0,
            hot_inlet_temperature=473.15,
            cold_inlet_temperature=313.15,
            period="0",
        )
    )
    assert model.area_r[0][0][0] == pytest.approx(expected)


def test_a_tiny_branch_share_keeps_a_valid_profile():
    from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
        branch_profile,
    )

    profile = _profile("Hot", hot=True)

    scaled = branch_profile(profile, 1e-12)

    assert all(duty > tol for duty in scaled.duties)
    assert all(cp > tol for cp in scaled.heat_capacity_flowrates)


def test_a_branch_never_carries_more_than_its_stream():
    """The validity floor 2 * tol / smallest exceeds 1 when a segment's duty
    is under 2 * tol; the branch is then the whole stream, never larger."""
    from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
        branch_profile,
    )

    cp = np.array([2.0, 1.0])
    temperatures_in = np.array([200.0, 150.0])
    temperatures_out = np.array([150.0, 150.0 - 1.5 * tol])
    profile = PiecewiseThermalProfile(
        identities=("H.a", "H.b"),
        temperatures_in=temperatures_in,
        temperatures_out=temperatures_out,
        duties=np.abs(temperatures_in - temperatures_out) * cp,
        heat_capacity_flowrates=cp,
        heat_transfer_coefficients=np.ones(2),
    )

    branch = branch_profile(profile, 0.5)

    assert np.all(branch.duties <= profile.duties)
    assert np.all(branch.heat_capacity_flowrates <= profile.heat_capacity_flowrates)


def _problem_with_an_idle_segmented_oil() -> PinchProblem:
    """Steam at 40 $/MWh serves all the heating, so the oil at 90 has none."""

    def stream(name, supply, target, heat_flow):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat_flow,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    def utility(name, kind, price, htc, **rest):
        return {
            "name": name,
            "type": kind,
            "dt_cont": 5.0,
            "price": price,
            "htc": htc,
            **rest,
        }

    oil = [(290.0, 275.0, 500.0), (275.0, 260.0, 500.0)]
    return PinchProblem(
        {
            "streams": [
                stream("H1", 250.0, 60.0, 1900.0),
                stream("C1", 50.0, 240.0, 2280.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 40.0, 5.0, t_supply=300.0, t_target=299.9),
                utility(
                    "OIL",
                    "Hot",
                    90.0,
                    1.0,
                    segments=[
                        {"t_supply": supply, "t_target": target, "heat_flow": duty}
                        for supply, target, duty in oil
                    ],
                ),
                utility("CW", "Cold", 5.0, 1.0, t_supply=20.0, t_target=25.0),
            ],
        },
        project_name="P",
    )


def test_a_segmented_utility_the_target_leaves_unused_is_left_out():
    # A design could use a part of its range where the target, which returns
    # it at its outlet, could not (answer S11.3 of 2026-12-27: whole range).
    problem = _problem_with_an_idle_segmented_oil()
    problem.target.direct_heat_integration()

    arrays = problem_to_solver_arrays(problem, 10.0)

    assert list(arrays.axis_maps["hot_utilities"]) == ["Hot Utility.HPS"]


def test_a_segmented_utility_no_period_uses_is_left_out_of_a_design_over_all():
    # A target of one period leaves the other's duties as they were given, so
    # the oil's own say nothing of the periods not targeted last.
    source = _problem_with_an_idle_segmented_oil().to_problem_json()
    source["options"] = {"PROBLEM_PERIOD_IDS": ["a", "b"]}
    source["streams"][1]["heat_flow"] = {"values": [2280.0, 2300.0], "unit": "kW"}
    problem = PinchProblem(source, project_name="P")
    problem.target.direct_heat_integration(period_id="a")

    arrays = problem_to_solver_arrays(problem, 10.0)

    assert list(arrays.axis_maps["hot_utilities"]) == ["Hot Utility.HPS"]


def test_an_idle_segmented_utility_keeps_its_price_film_and_shape():
    # They are weighted by the segments' duties, which are all zero here: at
    # 0 $/kW it would have been free, and its area at a film of 0 unknown.
    # A network at hand that runs on the oil keeps it (``keep``).
    problem = _problem_with_an_idle_segmented_oil()
    problem.target.direct_heat_integration()

    arrays = problem_to_solver_arrays(problem, 10.0, keep={"OIL"})

    oil = arrays.axis_maps["hot_utilities"]["Hot Utility.OIL"]
    steam = arrays.axis_maps["hot_utilities"]["Hot Utility.HPS"]
    price = arrays.arrays["hu_cost_period"][0]
    assert price[oil] / price[steam] == pytest.approx(90.0 / 40.0)
    assert arrays.arrays["htc_hu_period"][0][oil] == pytest.approx(1.0)
    profile = profile_from_solver_arrays(
        arrays, side="hot_utility", parent_index=oil, period_index=0
    )
    assert profile.duties[0] == pytest.approx(profile.duties[1])
    # Wide enough for all the heat C1 takes: it bounds no heater.
    assert profile.total_duty == pytest.approx(2280.0)


def test_a_segmented_utility_idle_in_one_period_keeps_its_price_there():
    # Oil that returns at 150 degC cannot heat C1, which enters at 170, so
    # it serves C2 alone, and C2 hardly runs in the second period.
    def stream(name, supply, target, flowrate):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_capacity_flowrate": flowrate,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    def utility(name, kind, price, **rest):
        return {"name": name, "type": kind, "dt_cont": 5.0, "price": price} | rest

    oil = [
        {"t_supply": supply, "t_target": supply - 40.0, "heat_flow": 500.0}
        for supply in (230.0, 190.0)
    ]
    flowrate = {"values": [10.0, 1e-9], "unit": "kW/delta_degC"}
    problem = PinchProblem(
        {
            "streams": [
                stream("H1", 60.0, 40.0, 0.5),
                stream("C1", 170.0, 195.0, 16.0),
                stream("C2", 60.0, 100.0, flowrate),
            ],
            "utilities": [
                utility("ST", "Hot", 55.0, htc=1.0, t_supply=250.0, t_target=249.9),
                utility("OIL", "Hot", 22.0, htc=1.0, segments=oil),
                utility("CW", "Cold", 5.0, htc=1.0, t_supply=15.0, t_target=20.0),
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["a", "b"]},
        },
        project_name="P",
    )
    problem.target.direct_heat_integration(period_id="b")

    arrays = problem_to_solver_arrays(problem, 10.0)

    index = arrays.axis_maps["hot_utilities"]["Hot Utility.OIL"]
    duties = problem.master_zone.hot_utilities["Hot Utility.OIL"].heat_flow.value
    assert duties[0] > 100.0 and duties[1] == pytest.approx(0.0, abs=1e-6)
    prices = arrays.arrays["hu_cost_period"][:, index]
    assert prices[0] > 0.0
    assert prices[1] == pytest.approx(prices[0])


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_segmented_utility_the_target_leaves_unused_does_not_stop_a_design():
    network = (
        _problem_with_an_idle_segmented_oil().design.pinch_design().selected_network
    )

    # The cost with the oil written in one line.
    assert network.total_annual_cost == pytest.approx(149_614.9, rel=1e-4)


@pytest.mark.solver
@pytest.mark.skipif("not _binary_available('ipopt')", reason="needs ipopt")
def test_an_enhanced_segmented_unit_is_verified_at_its_reported_area():
    """Codex review on #810: an enhanced unit's slices carry its factor, so
    a retrofit's verification may not widen its area by the factor again."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.domain.enums import HeatExchangerKind
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    network = HeatExchangerNetwork.from_structure(
        recovery=[("Hot parent", "Cold parent", 1)],
        heaters=["Cold parent"],
        coolers=["Hot parent"],
        hot_utility="HU",
        cold_utility="CU",
    )
    network = network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"area": 2.0, "enhancement_factor": 1.5})
                if e.kind is HeatExchangerKind.RECOVERY
                else e.model_copy(update={"area": 1000.0})
                for e in network.exchangers
            )
        }
    )
    (recovery_id,) = (
        e.exchanger_id
        for e in network.exchangers
        if e.kind is HeatExchangerKind.RECOVERY
    )

    result = run_retrofit_search(
        _segmented_problem(),
        network,
        RetrofitSettings(max_modifications=0, area_tolerance=0.0),
    )

    existing = result.frontier[0].network
    allowances = existing.source_metadata.get("rating_area_allowances", {})
    assert allowances.get(recovery_id, 1.0) < 1.1
