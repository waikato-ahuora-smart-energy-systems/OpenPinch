"""Regression tests for direct integration entry analysis routines."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import OpenPinch.analysis.targeting.direct as direct
from OpenPinch import PinchProblem
from OpenPinch.analysis.targeting.direct import (
    _add_net_segment_period,
    _create_net_hot_and_cold_stream_collections_for_site_analysis,
    _find_next_available_utility,
    _initialise_utility_index,
    build_area_cost_target_data,
    should_update_balanced_composite_curves,
)
from OpenPinch.analysis.targeting.utilities import (
    _apply_utility_duties,
    _calculate_assigned_utility_duties,
)
from OpenPinch.domain.configuration import tol
from OpenPinch.domain.enums import GraphType, ProblemTableLabel, ZoneType
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.value import Value


def _assign_utility(**kwargs):
    """Assign utility duties in place, as targeting does."""
    duties = _calculate_assigned_utility_duties(**kwargs)
    return _apply_utility_duties(kwargs["u_ls"], duties, idx=kwargs["idx"])


def _prepared_profile_source(
    *,
    hot_supply: float,
    hot_span: float,
    cold_supply: float,
    cold_span: float,
) -> dict:
    return {
        "streams": [
            {
                "zone": "Site/Area",
                "name": "Hot process",
                "t_supply": 180.0,
                "t_target": 60.0,
                "heat_flow": 120.0,
                "dt_cont": 10.0,
                "htc": 1.0,
            },
            {
                "zone": "Site/Area",
                "name": "Cold process",
                "t_supply": 20.0,
                "t_target": 150.0,
                "heat_flow": 169.0,
                "dt_cont": 10.0,
                "htc": 1.0,
            },
        ],
        "utilities": [
            {
                "name": "Candidate hot",
                "type": "Hot",
                "t_supply": hot_supply,
                "t_target": hot_supply - hot_span,
                "heat_flow": 0.0,
                "dt_cont": 0.0,
                "htc": 1.0,
            },
            {
                "name": "Candidate cold",
                "type": "Cold",
                "t_supply": cold_supply,
                "t_target": cold_supply + cold_span,
                "heat_flow": 0.0,
                "dt_cont": 0.0,
                "htc": 1.0,
            },
        ],
        "zone_tree": {
            "name": "Site",
            "type": "Site",
            "children": [{"name": "Area", "type": "Process Zone"}],
        },
    }


def _direct_target_with_prepared_profile(source: dict):
    problem = PinchProblem(source, project_name="Site")
    zone = problem.master_zone.get_subzone("Area")
    profile = direct.prepare_direct_integration_profile(zone, {"period_id": "0"})
    fresh = direct.compute_direct_integration_targets(
        deepcopy(zone),
        {"period_id": "0"},
    )
    replay = direct.compute_direct_integration_targets(
        deepcopy(zone),
        {"period_id": "0"},
        prepared_profile=profile,
    )
    return fresh, replay


def _cached_utility_duties(source: dict):
    problem = PinchProblem(source, project_name="Site")
    zone = problem.master_zone.get_subzone("Area")
    raw_profile = direct.prepare_direct_integration_profile(
        zone,
        {"period_id": "0"},
    )
    load_profile = direct.prepare_utility_load_profile(
        zone,
        raw_profile,
    )
    hot_utilities = deepcopy(zone.hot_utilities)
    cold_utilities = deepcopy(zone.cold_utilities)
    hot_duties, cold_duties = direct._target_prepared_utility_load_profile_duties(
        load_profile,
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        period_idx=0,
    )
    hot_utilities = _apply_utility_duties(hot_utilities, hot_duties, idx=0)
    cold_utilities = _apply_utility_duties(cold_utilities, cold_duties, idx=0)
    fresh = direct.compute_direct_integration_targets(
        deepcopy(zone),
        {"period_id": "0"},
    )
    return fresh, hot_utilities, cold_utilities


def _assert_direct_targets_equivalent(fresh, replay) -> None:
    for attribute in (
        "hot_utility_target",
        "cold_utility_target",
        "heat_recovery_target",
        "heat_recovery_limit",
        "degree_of_int",
    ):
        assert getattr(replay, attribute) == pytest.approx(
            getattr(fresh, attribute), abs=1e-8
        )
    assert [utility.name for utility in replay.hot_utilities] == [
        utility.name for utility in fresh.hot_utilities
    ]
    assert [utility.name for utility in replay.cold_utilities] == [
        utility.name for utility in fresh.cold_utilities
    ]
    assert [float(utility.heat_flow[0]) for utility in replay.hot_utilities] == (
        pytest.approx(
            [float(utility.heat_flow[0]) for utility in fresh.hot_utilities],
            abs=1e-8,
        )
    )
    assert [float(utility.heat_flow[0]) for utility in replay.cold_utilities] == (
        pytest.approx(
            [float(utility.heat_flow[0]) for utility in fresh.cold_utilities],
            abs=1e-8,
        )
    )
    assert replay.pt.columns == fresh.pt.columns
    assert replay.pt_real.columns == fresh.pt_real.columns
    np.testing.assert_allclose(
        replay.pt.data,
        fresh.pt.data,
        atol=1e-8,
        rtol=0.0,
        equal_nan=True,
    )
    for column in (
        ProblemTableLabel.T,
        ProblemTableLabel.H_HOT,
        ProblemTableLabel.H_COLD,
        ProblemTableLabel.H_NET,
        ProblemTableLabel.H_NET_A,
        ProblemTableLabel.H_NET_UT,
        ProblemTableLabel.H_HOT_BAL,
        ProblemTableLabel.H_COLD_BAL,
    ):
        np.testing.assert_allclose(
            replay.pt_real[column],
            fresh.pt_real[column],
            atol=2e-5,
            rtol=0.0,
            equal_nan=True,
        )


@st.composite
def _utility_temperature_sets(draw):
    """Generate physically oriented utility intervals around process support."""
    return {
        "hot_supply": draw(st.floats(min_value=70.0, max_value=240.0, allow_nan=False)),
        "hot_span": draw(st.floats(min_value=0.01, max_value=40.0, allow_nan=False)),
        "cold_supply": draw(
            st.floats(min_value=-30.0, max_value=130.0, allow_nan=False)
        ),
        "cold_span": draw(st.floats(min_value=0.01, max_value=40.0, allow_nan=False)),
    }


def test_prepared_direct_profile_matches_fresh_target_with_edge_intervals() -> None:
    fresh, replay = _direct_target_with_prepared_profile(
        _prepared_profile_source(
            hot_supply=230.0,
            hot_span=30.0,
            cold_supply=-20.0,
            cold_span=25.0,
        )
    )

    _assert_direct_targets_equivalent(fresh, replay)

    fresh, cached_hot, cached_cold = _cached_utility_duties(
        _prepared_profile_source(
            hot_supply=230.0,
            hot_span=30.0,
            cold_supply=-20.0,
            cold_span=25.0,
        )
    )
    assert [float(utility.heat_flow[0]) for utility in cached_hot] == pytest.approx(
        [float(utility.heat_flow[0]) for utility in fresh.hot_utilities],
        abs=1e-8,
    )
    assert [float(utility.heat_flow[0]) for utility in cached_cold] == pytest.approx(
        [float(utility.heat_flow[0]) for utility in fresh.cold_utilities],
        abs=1e-8,
    )


@settings(max_examples=8, deadline=None)
@given(temperatures=_utility_temperature_sets())
def test_prepared_direct_profile_matches_fresh_target_for_generated_utilities(
    temperatures,
) -> None:
    source = _prepared_profile_source(**temperatures)
    fresh, replay = _direct_target_with_prepared_profile(source)

    _assert_direct_targets_equivalent(fresh, replay)


@settings(max_examples=8, deadline=None)
@given(temperatures=_utility_temperature_sets())
# The seed-dependent failure at 1e-8 kW: 1.6e-8 kW apart.
@example(
    temperatures=dict(hot_supply=123.0, hot_span=1.0, cold_supply=0.0, cold_span=1.0)
)
def test_completed_load_profile_matches_fresh_duties_for_generated_utilities(
    temperatures,
) -> None:
    fresh, cached_hot, cached_cold = _cached_utility_duties(
        _prepared_profile_source(**temperatures)
    )

    # The cached profile already holds the corner where a pocket closes, at
    # 126.666... C, and the problem table keeps temperatures to 6 decimals. A
    # utility level put in beside it is read off a line whose end is up to
    # 5e-7 K out, at most 1.3 kW/K (the cold stream) of duty. Fresh targeting
    # puts the level in before it closes the pocket, so its line is exact.
    table_resolution = 0.5e-6 * 1.3
    assert [float(utility.heat_flow[0]) for utility in cached_hot] == pytest.approx(
        [float(utility.heat_flow[0]) for utility in fresh.hot_utilities],
        abs=table_resolution,
    )
    assert [float(utility.heat_flow[0]) for utility in cached_cold] == pytest.approx(
        [float(utility.heat_flow[0]) for utility in fresh.cold_utilities],
        abs=table_resolution,
    )


def _balanced_problem_table():
    return ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0],
            ProblemTableLabel.H_HOT_BAL: [100.0, 0.0],
            ProblemTableLabel.H_COLD_BAL: [100.0, 0.0],
            ProblemTableLabel.R_HOT_BAL: [0.1, 0.1],
            ProblemTableLabel.R_COLD_BAL: [0.2, 0.2],
        }
    )


def test_balanced_curve_predicate_and_area_cost_payload(monkeypatch):
    direct_config = SimpleNamespace(balanced_cc_enabled=False)
    assert should_update_balanced_composite_curves(direct_config, False) is False
    assert should_update_balanced_composite_curves(direct_config, True) is True

    zone = SimpleNamespace(
        config=SimpleNamespace(
            costing=SimpleNamespace(annual_op_time=1000.0, carbon_price=0.0)
        ),
        hot_streams=StreamCollection(),
        cold_streams=StreamCollection(),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
    )
    monkeypatch.setattr(direct, "get_min_number_hx", lambda **_kwargs: 3)
    monkeypatch.setattr(direct, "get_area_targets", lambda **_kwargs: 120.0)
    monkeypatch.setattr(
        direct,
        "get_capital_cost_targets",
        lambda **_kwargs: ("capital", Value(250.0, "$/y")),
    )

    payload = build_area_cost_target_data(
        _balanced_problem_table(),
        _balanced_problem_table(),
        zone,
        idx=None,
        enabled=True,
    )

    assert payload == {
        "area": 120.0,
        "num_units": 3,
        "capital_cost": "capital",
        # The payload now carries the annualised capital on its own, so a
        # multiperiod year can take the peak period's (review finding 2).
        "annualized_capital_cost": Value(250.0, "$/y"),
        # No utilities, so the total is the annualised capital alone.
        "total_cost": Value(250.0, "$/y"),
    }

    assert (
        build_area_cost_target_data(
            _balanced_problem_table(),
            _balanced_problem_table(),
            zone,
            idx=None,
            enabled=False,
        )
        == {}
    )


def test_compute_direct_integration_targets_uses_empty_area_payload_when_disabled(
    monkeypatch,
):
    table = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0],
            ProblemTableLabel.H_NET: [100.0, 0.0],
            ProblemTableLabel.H_NET_A: [100.0, 0.0],
            ProblemTableLabel.H_HOT: [100.0, 0.0],
            ProblemTableLabel.H_COLD: [0.0, 100.0],
            ProblemTableLabel.H_HOT_UT: [0.0, 0.0],
            ProblemTableLabel.H_COLD_UT: [0.0, 0.0],
        }
    )
    zone = SimpleNamespace(
        name="Area",
        address="Area",
        type=ZoneType.P.value,
        parent_zone=None,
        period_ids=None,
        all_streams=StreamCollection(),
        hot_streams=StreamCollection(),
        cold_streams=StreamCollection(),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
        config=SimpleNamespace(
            direct=SimpleNamespace(
                vertical_gcc_enabled=False,
                assisted_ht_enabled=False,
                assisted_ht_dt=0.0,
                balanced_cc_enabled=False,
                # DIRECT_UTILITY_ORDER (R4.6) is read by direct targeting.
                utility_order="price",
            ),
            targeting=SimpleNamespace(area_cost_enabled=False),
            costing=SimpleNamespace(annual_op_time=8300.0, carbon_price=0.0),
        ),
    )

    monkeypatch.setattr(direct, "get_process_heat_cascade", lambda **_kwargs: table)
    monkeypatch.setattr(direct, "get_heat_recovery_target_from_pt", lambda _pt: 0.0)
    monkeypatch.setattr(direct, "get_additional_GCCs", lambda pt, **_kwargs: pt)
    monkeypatch.setattr(direct, "get_utility_targets", lambda **_kwargs: None)
    monkeypatch.setattr(
        direct,
        "_create_net_hot_and_cold_stream_collections_for_site_analysis",
        lambda **_kwargs: (StreamCollection(), StreamCollection()),
    )
    monkeypatch.setattr(
        direct,
        "set_zonal_targets",
        lambda **_kwargs: {
            "hot_utility_target": 0.0,
            "cold_utility_target": 0.0,
            "heat_recovery_target": 0.0,
        },
    )
    monkeypatch.setattr(direct, "_save_graph_data", lambda *_args: {})
    monkeypatch.setattr(
        direct.DirectIntegrationTarget,
        "model_validate",
        staticmethod(lambda data: data),
    )

    result = direct.compute_direct_integration_targets(zone)

    assert "area" not in result
    assert result["zone_name"] == "Area"


def test_compute_direct_integration_targets_uses_unshifted_real_table_for_limit(
    monkeypatch,
):
    shifted = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0],
            ProblemTableLabel.H_NET: [20.0, 50.0],
            ProblemTableLabel.H_NET_A: [20.0, 50.0],
            ProblemTableLabel.H_HOT: [100.0, 0.0],
            ProblemTableLabel.H_COLD: [0.0, 50.0],
            ProblemTableLabel.H_HOT_UT: [0.0, 0.0],
            ProblemTableLabel.H_COLD_UT: [0.0, 0.0],
        }
    )
    real_limit = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0],
            ProblemTableLabel.H_NET: [0.0, 0.0],
            ProblemTableLabel.H_NET_A: [0.0, 0.0],
            ProblemTableLabel.H_HOT: [100.0, 0.0],
            ProblemTableLabel.H_COLD: [0.0, 100.0],
            ProblemTableLabel.H_HOT_UT: [0.0, 0.0],
            ProblemTableLabel.H_COLD_UT: [0.0, 0.0],
        }
    )
    real_aligned = ProblemTable(
        {
            ProblemTableLabel.T: [300.0, 200.0],
            ProblemTableLabel.H_NET: [50.0, 50.0],
            ProblemTableLabel.H_NET_A: [50.0, 50.0],
            ProblemTableLabel.H_HOT: [100.0, 0.0],
            ProblemTableLabel.H_COLD: [50.0, 150.0],
            ProblemTableLabel.H_HOT_UT: [0.0, 0.0],
            ProblemTableLabel.H_COLD_UT: [0.0, 0.0],
        }
    )

    def fake_cascade(**kwargs):
        if kwargs["is_shifted"]:
            return shifted
        if "known_heat_recovery" in kwargs:
            return real_aligned
        return real_limit

    zone = SimpleNamespace(
        name="Area",
        address="Area",
        type=ZoneType.P.value,
        parent_zone=None,
        period_ids=None,
        all_streams=StreamCollection(),
        hot_streams=StreamCollection(),
        cold_streams=StreamCollection(),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
        config=SimpleNamespace(
            direct=SimpleNamespace(
                vertical_gcc_enabled=False,
                assisted_ht_enabled=False,
                assisted_ht_dt=0.0,
                balanced_cc_enabled=False,
                # DIRECT_UTILITY_ORDER (R4.6) is read by direct targeting.
                utility_order="price",
            ),
            targeting=SimpleNamespace(area_cost_enabled=False),
            costing=SimpleNamespace(annual_op_time=8300.0, carbon_price=0.0),
        ),
    )
    monkeypatch.setattr(direct, "get_process_heat_cascade", fake_cascade)
    monkeypatch.setattr(direct, "get_additional_GCCs", lambda pt, **_kwargs: pt)
    monkeypatch.setattr(direct, "get_utility_targets", lambda **_kwargs: None)
    monkeypatch.setattr(
        direct,
        "_create_net_hot_and_cold_stream_collections_for_site_analysis",
        lambda **_kwargs: (StreamCollection(), StreamCollection()),
    )
    monkeypatch.setattr(direct, "_save_graph_data", lambda *_args: {})
    monkeypatch.setattr(
        direct.DirectIntegrationTarget,
        "model_validate",
        staticmethod(lambda data: data),
    )

    result = direct.compute_direct_integration_targets(zone)

    assert result["heat_recovery_target"] == pytest.approx(50.0)
    assert result["heat_recovery_limit"] == pytest.approx(100.0)
    assert result["degree_of_int"] == pytest.approx(0.5)
    assert result["pt_real"] is real_aligned


def test_save_graph_data_rounds_graph_copies_without_mutating_problem_tables():
    temperatures = [200.00004, 200.00001, 100.00003]
    enthalpies = [10.00006, 0.0, 5.00004]
    pt = ProblemTable(
        {
            ProblemTableLabel.T: temperatures,
            ProblemTableLabel.H_NET_A: enthalpies,
        }
    )
    pt_real = ProblemTable(
        {
            ProblemTableLabel.T: temperatures,
            ProblemTableLabel.H_NET: enthalpies,
        }
    )
    pt_before = pt.data.copy()
    pt_real_before = pt_real.data.copy()

    graphs = direct._save_graph_data(pt, pt_real)

    np.testing.assert_array_equal(pt.data, pt_before)
    np.testing.assert_array_equal(pt_real.data, pt_real_before)
    assert graphs[GraphType.GCC.value][ProblemTableLabel.T].tolist() == [
        200.0,
        200.0,
        100.0,
    ]
    assert graphs[GraphType.GCC.value][ProblemTableLabel.H_NET_A].tolist() == [
        10.0001,
        0.0,
        5.0,
    ]


def test_initialise_utility_index_returns_first_available():
    u1 = Stream("U1", 200, 250, heat_flow=0.0)
    u2 = Stream("U2", 200, 250, heat_flow=75.0)
    idx = _initialise_utility_index([u1, u2], [u1.heat_flow, u2.heat_flow])
    assert idx == 1


def test_utility_targeting_respects_maximum_heat_flow_before_fallback() -> None:
    capped_hot = Stream(
        "Capped steam",
        250.0,
        200.0,
        heat_flow=0.0,
        maximum_heat_flow=30.0,
        is_process_stream=False,
    )
    fallback_hot = Stream(
        "HU",
        300.0,
        299.99,
        heat_flow=0.0,
        is_process_stream=False,
    )
    hot = _assign_utility(
        T_vals=np.asarray([250.0, 150.0, 50.0]),
        H_vals=np.asarray([100.0, 50.0, 0.0]),
        u_ls=StreamCollection([fallback_hot, capped_hot]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    assert hot.get_stream_by_name("Capped steam").heat_flow.value == pytest.approx(30.0)
    assert hot.get_stream_by_name("HU").heat_flow.value == pytest.approx(70.0)


@given(cap=st.floats(min_value=0.0, max_value=100.0))
def test_utility_targeting_capacity_property(cap) -> None:
    named = Stream(
        "Named",
        300.0,
        299.99,
        heat_flow=0.0,
        maximum_heat_flow=cap,
        is_process_stream=False,
    )
    fallback = Stream(
        "HU",
        310.0,
        309.99,
        heat_flow=0.0,
        is_process_stream=False,
    )
    result = _assign_utility(
        T_vals=np.asarray([250.0, 150.0, 50.0]),
        H_vals=np.asarray([100.0, 50.0, 0.0]),
        u_ls=StreamCollection([fallback, named]),
        pinch_row=2,
        is_hot_ut=True,
        is_real_temperatures=False,
        idx=None,
    )

    named_duty = float(result.get_stream_by_name("Named").heat_flow.value)
    fallback_duty = float(result.get_stream_by_name("HU").heat_flow.value)
    assert named_duty <= cap + 1e-9
    assert named_duty + fallback_duty == pytest.approx(100.0)


def test_add_net_segment_period_consumes_residuals():
    u1 = Stream("U1", 200, 250, heat_flow=120.0)
    u2 = Stream("U2", 200, 250, heat_flow=80.0)
    residuals = [u1.heat_flow[0], u2.heat_flow[0]]
    net_streams = StreamCollection()
    next_idx, next_k = _add_net_segment_period(
        400,
        300,
        0,
        150,
        [u1, u2],
        residuals,
        net_streams,
        k=1,
    )
    assert next_idx == 1
    assert next_k == 2
    assert abs(residuals[0]) < tol
    assert abs(residuals[1] - 50) < tol
    assert len(net_streams) == 2
    assert net_streams[0].name == "Segment 1"
    assert net_streams[1].name == "Segment 1-1"


def test_net_utility_helpers_cover_empty_invalid_and_zero_residual_paths():
    assert _find_next_available_utility(0, StreamCollection(), []) == -1
    assert _add_net_segment_period(
        400.0,
        300.0,
        -1,
        100.0,
        StreamCollection(),
        [],
        StreamCollection(),
        k=1,
    ) == (-1, 1)

    utility = Stream("U1", 200, 250, heat_flow=50.0)
    with pytest.raises(ValueError, match="Infeasible temperature interval"):
        _create_net_hot_and_cold_stream_collections_for_site_analysis(
            T_vals=np.array([300.0, 300.0]),
            H_vals=np.array([0.0, 50.0]),
            hot_utilities=StreamCollection([utility]),
            cold_utilities=StreamCollection(),
        )


def test_add_net_segment_period_skips_depleted_current_utility():
    u1 = Stream("U1", 200, 250, heat_flow=0.0)
    u2 = Stream("U2", 200, 250, heat_flow=80.0)
    residuals = [0.0, 80.0]
    net_streams = StreamCollection()

    next_idx, next_k = _add_net_segment_period(
        400.0,
        300.0,
        0,
        40.0,
        [u1, u2],
        residuals,
        net_streams,
        k=1,
    )

    assert next_idx == 1
    assert next_k == 2
    assert residuals == [0.0, 40.0]
    assert len(net_streams) == 1


def test_direct_target_reports_utility_cost_of_its_utilities() -> None:
    """basic_pinch needs 750 kW HU at 30 $/MWh and 1000 kW CU at 10 $/MWh.

    Its steam was 10 $/MWh until row 5.1 of the 2026-12-01 review priced a
    heat pump's heat at the case's own steam: at 10 against electricity at
    100 no heat pump paid (decided 2026-12-03). 17.5 before.
    """
    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json", project_name="x"
    )

    target = problem.target.direct_heat_integration()

    assert target.utility_cost == pytest.approx(32.5, rel=1e-6)


def test_utilities_reach_every_temperature_with_assisted_and_vertical_on() -> None:
    # Hot streams less cold streams, summed down the shifted temperatures: the
    # net was taken against the vertical curve, which left LP steam with heat
    # that MP has to give above 115 degC, 25 kW short.
    streams = [
        ("C1", 80.0, 210.0, 2400.0),
        ("H1", 110.0, 70.0, 700.0),
        ("C2", 40.0, 250.0, 1800.0),
        ("H2", 190.0, 100.0, 1200.0),
    ]
    utilities = [
        ("Oil", "Hot", 420.0, 419.0, 45.0),
        ("HP", "Hot", 230.0, 229.9, 30.0),
        ("MP", "Hot", 170.0, 169.9, 22.0),
        ("LP", "Hot", 120.0, 119.9, 12.0),
        ("CW", "Cold", 18.0, 19.0, 2.0),
    ]
    target = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": name,
                    "t_supply": {"value": supply, "unit": "degC"},
                    "t_target": {"value": end, "unit": "degC"},
                    "heat_flow": {"value": duty, "unit": "kW"},
                    "dt_cont": {"value": 5.0, "unit": "K"},
                }
                for name, supply, end, duty in streams
            ],
            "utilities": [
                {
                    "name": name,
                    "type": side,
                    "t_supply": {"value": supply, "unit": "degC"},
                    "t_target": {"value": end, "unit": "degC"},
                    "dt_cont": {"value": 5.0, "unit": "K"},
                    "price": {"value": price, "unit": "$/MWh"},
                }
                for name, side, supply, end, price in utilities
            ],
            "options": {
                "DIRECT_ASSISTED_HT_ENABLED": True,
                "DIRECT_VERTICAL_GCC_ENABLED": True,
            },
        }
    ).target.direct_heat_integration()

    duties = {
        u.name: float(u.heat_flow.value)
        for u in (*target.hot_utilities, *target.cold_utilities)
    }
    everything = streams + [
        (name, supply, end, duties[name]) for name, _, supply, end, _ in utilities
    ]

    def net_heat_above(level: float) -> float:
        total = 0.0
        for _, supply, end, duty in everything:
            shift = -5.0 if supply > end else 5.0
            low, high = sorted((supply + shift, end + shift))
            given_off = np.clip((high - level) / (high - low), 0.0, 1.0) * duty
            total += given_off if supply > end else -given_off
        return total

    levels = [t + s for _, *ends, _ in everything for t in ends for s in (-5.0, 5.0)]
    assert min(map(net_heat_above, levels)) == pytest.approx(0.0, abs=1e-6)


def test_area_target_total_cost_adds_annual_utility_cost_to_capital() -> None:
    """Yee and Grossmann: no discounting over one year, 1000 h operation."""
    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/Four-stream-Yee-and-Grossmann-1990-1.json",
        project_name="x",
    )

    target = problem.target.heat_exchanger_area_and_cost()

    # Annualised capital equals capital cost here; 67.5 $/h for 1000 h.
    assert target.utility_cost == pytest.approx(67.5, rel=1e-9)
    assert target.total_cost == pytest.approx(
        target.capital_cost + 67.5 * 1000.0, rel=1e-9
    )


def test_area_target_reports_its_annualised_capital_cost() -> None:
    """Yee and Grossmann: no discounting over one year, so the annualised
    capital is the capital, and the total is that plus the utility cost."""
    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/Four-stream-Yee-and-Grossmann-1990-1.json",
        project_name="x",
    )

    target = problem.target.heat_exchanger_area_and_cost()

    assert target.annualized_capital_cost == pytest.approx(
        target.capital_cost, rel=1e-9
    )
    assert target.total_cost == pytest.approx(
        target.annualized_capital_cost + 67.5 * 1000.0, rel=1e-9
    )
