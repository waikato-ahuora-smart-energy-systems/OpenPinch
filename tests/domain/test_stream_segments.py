from __future__ import annotations

import importlib.util
import pickle
from copy import deepcopy

import numpy as np
import pytest
from hypothesis import given, seed, settings
from hypothesis import strategies as st

import OpenPinch
from OpenPinch import PinchProblem
from OpenPinch.analysis.targeting.cascade import (
    create_problem_table_with_t_int,
    problem_table_algorithm,
)
from OpenPinch.application._problem.input.construction import prepare_problem
from OpenPinch.application._problem.input.validation import validate_problem_inputs
from OpenPinch.application.workspace import PinchWorkspace
from OpenPinch.contracts.input import TargetInput
from OpenPinch.domain.configuration import MIN_SEGMENT_SPAN, tol
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.stream_linearisation import align_temperature_heat_profiles
from OpenPinch.domain.stream_segment import StreamSegment
from tests.strategies.stream_segments import segmented_streams


def _hot_segments() -> list[StreamSegment]:
    return [
        StreamSegment(
            name="S1",
            supply_temperature=200.0,
            target_temperature=150.0,
            heat_flow=50.0,
        ),
        StreamSegment(
            name="S2",
            supply_temperature=150.0,
            target_temperature=100.0,
            heat_flow=100.0,
        ),
    ]


def test_segmented_parent_derives_aggregates_and_owns_ordered_children():
    stream = Stream(name="Variable CP", segments=_hot_segments())

    assert stream.has_segments
    assert stream.segment_count == 2
    assert isinstance(stream.segments, tuple)
    assert [segment.name for segment in stream.segments] == ["S1", "S2"]
    assert all(segment.parent is stream for segment in stream.segments)
    assert float(stream.supply_temperature) == pytest.approx(200.0)
    assert float(stream.target_temperature) == pytest.approx(100.0)
    assert float(stream.heat_flow) == pytest.approx(150.0)
    assert float(stream.heat_capacity_flowrate) == pytest.approx(1.5)


def test_segmented_parent_rejects_discontinuity_without_reordering():
    with pytest.raises(ValueError, match="target temperature must match"):
        Stream(
            name="Gap",
            segments=[
                StreamSegment(
                    supply_temperature=200.0, target_temperature=160.0, heat_flow=40.0
                ),
                StreamSegment(
                    supply_temperature=150.0, target_temperature=100.0, heat_flow=100.0
                ),
            ],
        )


def test_segmented_parent_rejects_an_explicit_empty_profile():
    with pytest.raises(ValueError, match="at least one segment"):
        Stream(name="Empty", segments=[])


def test_segment_mutation_is_transactional_and_updates_parent_revision():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    original_revision = stream._numeric_revision

    with pytest.raises(ValueError, match="target temperature must match"):
        stream.segments[0].target_temperature = 140.0

    assert float(stream.segments[0].target_temperature) == pytest.approx(150.0)
    stream.segments[0].heat_flow = 60.0
    assert float(stream.heat_flow) == pytest.approx(160.0)
    assert stream._numeric_revision > original_revision


def test_stream_owned_values_reject_in_place_mutation_and_explicit_update_commits():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    original_revision = stream._numeric_revision

    with pytest.raises(TypeError, match="Stream-owned Value is read-only"):
        stream.segments[0].target_temperature.value = 140.0
    with pytest.raises(TypeError, match="Stream-owned Value is read-only"):
        stream.segments[0].heat_flow[0] = 60.0
    with pytest.raises(TypeError, match="Stream-owned Value is read-only"):
        stream.heat_flow.unit = "MW"

    assert float(stream.segments[0].target_temperature) == pytest.approx(150.0)
    assert float(stream.heat_flow) == pytest.approx(150.0)
    assert stream._numeric_revision == original_revision

    stream.update_segment(0, heat_flow=60.0)

    assert float(stream.segments[0].heat_flow) == pytest.approx(60.0)
    assert float(stream.heat_flow) == pytest.approx(160.0)
    assert stream._numeric_revision > original_revision


def test_sparse_batch_segment_mutation_commits_once_and_preserves_order(monkeypatch):
    stream = Stream(name="Variable CP", segments=_hot_segments())
    original_names = [segment.name for segment in stream.segments]
    replace_calls = 0
    original_replace = stream.replace_segments

    def counted_replace(segments):
        nonlocal replace_calls
        replace_calls += 1
        original_replace(segments)

    monkeypatch.setattr(stream, "replace_segments", counted_replace)

    stream.update_segments(
        {
            0: {"heat_flow": 60.0, "heat_transfer_coefficient": 2.0},
            1: {"heat_flow": 120.0},
        }
    )

    assert replace_calls == 1
    assert [segment.name for segment in stream.segments] == original_names
    assert [float(segment.heat_flow) for segment in stream.segments] == pytest.approx(
        [60.0, 120.0]
    )
    assert float(stream.heat_flow) == pytest.approx(180.0)


def test_batch_segment_mutation_validates_every_update_before_commit():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    original_segments = stream.segments
    original_revision = stream._numeric_revision

    with pytest.raises(ValueError, match="controlled by parent"):
        stream.update_segments({0: {"heat_flow": 60.0}, 1: {"is_active": False}})

    assert stream.segments == original_segments
    assert stream._numeric_revision == original_revision
    assert [float(segment.heat_flow) for segment in stream.segments] == pytest.approx(
        [50.0, 100.0]
    )


def test_batch_segment_mutation_rejects_bad_indexes_and_empty_mapping_is_noop():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    original_segments = stream.segments
    original_revision = stream._numeric_revision

    stream.update_segments({})
    assert stream.segments is original_segments
    assert stream._numeric_revision == original_revision

    with pytest.raises(IndexError, match="out of range"):
        stream.update_segments({2: {"heat_flow": 10.0}})
    with pytest.raises(TypeError, match="indexes must be integers"):
        stream.update_segments({"0": {"heat_flow": 10.0}})

    assert stream.segments is original_segments
    assert stream._numeric_revision == original_revision


def test_segmented_parent_price_is_duty_weighted_and_cost_conserves_children():
    stream = Stream(
        name="Priced utility",
        is_process_stream=False,
        segments=[
            StreamSegment(
                supply_temperature=200.0,
                target_temperature=150.0,
                heat_flow=50.0,
                price=20.0,
                is_process_stream=False,
            ),
            StreamSegment(
                supply_temperature=150.0,
                target_temperature=100.0,
                heat_flow=100.0,
                price=80.0,
                is_process_stream=False,
            ),
        ],
    )

    assert float(stream.price) == pytest.approx(60.0)
    assert float(stream.utility_cost) == pytest.approx(9.0)
    assert float(stream.utility_cost) == pytest.approx(
        sum(float(segment.utility_cost) for segment in stream.segments)
    )


def test_segmented_parent_explicit_price_broadcasts_but_child_can_diverge():
    stream = Stream(
        name="Priced utility",
        price=40.0,
        is_process_stream=False,
        segments=[
            StreamSegment(
                supply_temperature=200.0,
                target_temperature=150.0,
                heat_flow=50.0,
                price=20.0,
                is_process_stream=False,
            ),
            StreamSegment(
                supply_temperature=150.0,
                target_temperature=100.0,
                heat_flow=100.0,
                price=80.0,
                is_process_stream=False,
            ),
        ],
    )

    assert [float(segment.price) for segment in stream.segments] == pytest.approx(
        [40.0, 40.0]
    )
    stream.update_segment(0, price=10.0)
    assert [float(segment.price) for segment in stream.segments] == pytest.approx(
        [10.0, 40.0]
    )
    assert float(stream.price) == pytest.approx(30.0)

    stream.price = 25.0
    assert [float(segment.price) for segment in stream.segments] == pytest.approx(
        [25.0, 25.0]
    )


def test_segmented_parent_multiperiod_price_and_cost_are_derived_per_period():
    stream = Stream(
        name="Multiperiod priced utility",
        is_process_stream=False,
        segments=[
            StreamSegment(
                supply_temperature=[200.0, 210.0],
                target_temperature=[150.0, 160.0],
                heat_flow=[50.0, 100.0],
                price=[20.0, 40.0],
                is_process_stream=False,
            ),
            StreamSegment(
                supply_temperature=[150.0, 160.0],
                target_temperature=[100.0, 110.0],
                heat_flow=[100.0, 100.0],
                price=[80.0, 20.0],
                is_process_stream=False,
            ),
        ],
    )

    np.testing.assert_allclose(stream.price.period_values, [60.0, 30.0])
    np.testing.assert_allclose(stream.utility_cost.period_values, [9.0, 6.0])
    stream.set_value_attr_at_idx("price", 50.0, idx=1)
    np.testing.assert_allclose(stream.price.period_values, [60.0, 50.0])
    for segment in stream.segments:
        np.testing.assert_allclose(
            segment.price.period_values[:,],
            [float(segment.price.period_values[0]), 50.0],
        )


def test_multiperiod_continuity_is_enforced_for_every_period():
    with pytest.raises(ValueError, match="in every period"):
        Stream(
            name="Multiperiod gap",
            segments=[
                StreamSegment(
                    supply_temperature=[200.0, 210.0],
                    target_temperature=[150.0, 160.0],
                    heat_flow=[50.0, 50.0],
                ),
                StreamSegment(
                    supply_temperature=[150.0, 159.0],
                    target_temperature=[100.0, 110.0],
                    heat_flow=[100.0, 100.0],
                ),
            ],
        )


def test_copy_and_expanded_numeric_view_preserve_parent_identity():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    copied = deepcopy(stream)
    collection = StreamCollection()
    collection.add(copied, key="Site.Variable CP")

    view = collection.segment_numeric_view()
    assert copied.segments[0].parent is copied
    assert view.parent_index.tolist() == [0, 0]
    assert view.segment_index.tolist() == [0, 1]
    assert view.parent_name.tolist() == ["Variable CP", "Variable CP"]
    assert view.parent_key.tolist() == ["Site.Variable CP", "Site.Variable CP"]
    assert view.period_index.tolist() == [0, 0]
    assert collection.to_dict()["name"] == ["Variable CP"]
    expanded = collection.to_dict(expand_segments=True)
    assert expanded["parent_name"] == [
        "Variable CP",
        "Variable CP",
    ]
    assert expanded["parent_key"] == ["Site.Variable CP", "Site.Variable CP"]
    assert expanded["segment_identity"] == [
        "Site.Variable CP.S1",
        "Site.Variable CP.S2",
    ]


def test_expanded_numeric_view_replaces_stale_cache_signatures():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    collection = StreamCollection([stream])

    first = collection.segment_numeric_view()
    stream.update_segment(0, heat_flow=60.0)
    second = collection.segment_numeric_view()

    assert second is not first
    assert second.heat_flow.tolist() == pytest.approx([60.0, 100.0])
    assert len(collection._numeric_cache) == 1


def test_segmented_parent_dt_cont_assignment_propagates_and_invalidates_view():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    stream.delta_t_contribution_multiplier = 2.0
    collection = StreamCollection([stream])
    before = collection.segment_numeric_view()

    stream.delta_t_contribution = 7.5

    after = collection.segment_numeric_view()
    assert after is not before
    assert float(stream.delta_t_contribution) == pytest.approx(7.5)
    assert float(stream.effective_delta_t_contribution) == pytest.approx(15.0)
    assert [
        float(segment.delta_t_contribution) for segment in stream.segments
    ] == pytest.approx([7.5, 7.5])
    assert [
        float(segment.effective_delta_t_contribution) for segment in stream.segments
    ] == pytest.approx([15.0, 15.0])
    np.testing.assert_allclose(after.dt_cont, [7.5, 7.5])
    np.testing.assert_allclose(
        after.t_min_star,
        [float(segment.shifted_minimum_temperature) for segment in stream.segments],
    )


def test_segmented_parent_indexed_dt_cont_assignment_propagates_one_period():
    stream = Stream(
        name="Multiperiod variable CP",
        segments=[
            StreamSegment(
                supply_temperature=[200.0, 210.0],
                target_temperature=[150.0, 160.0],
                heat_flow=[50.0, 60.0],
                delta_t_contribution=[1.0, 2.0],
            ),
            StreamSegment(
                supply_temperature=[150.0, 160.0],
                target_temperature=[100.0, 110.0],
                heat_flow=[100.0, 120.0],
                delta_t_contribution=[3.0, 4.0],
            ),
        ],
    )

    stream.set_value_attr_at_idx("delta_t_contribution", 9.0, idx=1)

    np.testing.assert_allclose(stream.delta_t_contribution.period_values, [1.0, 9.0])
    np.testing.assert_allclose(
        stream.segments[0].delta_t_contribution.period_values, [1.0, 9.0]
    )
    np.testing.assert_allclose(
        stream.segments[1].delta_t_contribution.period_values, [3.0, 9.0]
    )
    np.testing.assert_allclose(
        StreamCollection([stream]).segment_numeric_view().dt_cont,
        [1.0, 3.0],
    )
    np.testing.assert_allclose(
        StreamCollection([stream]).segment_numeric_view(1).dt_cont,
        [9.0, 9.0],
    )


def test_segmented_parent_dt_cont_assignment_rolls_back_before_commit(monkeypatch):
    stream = Stream(name="Variable CP", segments=_hot_segments())
    collection = StreamCollection([stream])
    before_view = collection.segment_numeric_view()
    before_segments = stream.segments
    before_parent_revision = stream._numeric_revision
    before_segment_revisions = [
        segment._numeric_revision for segment in stream.segments
    ]

    def reject_candidates(_segments):
        raise ValueError("candidate validation failed")

    monkeypatch.setattr(stream, "_validate_segments", reject_candidates)

    with pytest.raises(ValueError, match="candidate validation failed"):
        stream.delta_t_contribution = 8.0

    assert stream.segments == before_segments
    assert all(
        actual is expected
        for actual, expected in zip(stream.segments, before_segments, strict=True)
    )
    assert float(stream.delta_t_contribution) == pytest.approx(0.0)
    assert [
        float(segment.delta_t_contribution) for segment in stream.segments
    ] == pytest.approx([0.0, 0.0])
    assert stream._numeric_revision == before_parent_revision
    assert [segment._numeric_revision for segment in stream.segments] == (
        before_segment_revisions
    )
    assert collection.segment_numeric_view() is before_view


def test_flat_stream_dt_cont_mutation_contract_is_unchanged():
    stream = Stream(
        name="Flat",
        supply_temperature=[200.0, 210.0],
        target_temperature=[100.0, 110.0],
        heat_flow=[100.0, 120.0],
        delta_t_contribution=[1.0, 2.0],
    )

    stream.set_value_attr_at_idx("delta_t_contribution", 4.0, idx=1)
    np.testing.assert_allclose(stream.delta_t_contribution.period_values, [1.0, 4.0])

    stream.delta_t_contribution = 6.0
    np.testing.assert_allclose(stream.delta_t_contribution.period_values, [6.0, 6.0])


@seed(20260715)
@given(
    segmented_streams(),
    st.floats(
        min_value=0.0,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=30)
def test_segmented_parent_dt_cont_assignment_invariant(stream, contribution):
    collection = StreamCollection([stream])

    stream.delta_t_contribution = contribution

    assert float(stream.delta_t_contribution) == pytest.approx(contribution)
    assert all(
        float(segment.delta_t_contribution) == pytest.approx(contribution)
        for segment in stream.segments
    )
    np.testing.assert_allclose(
        collection.segment_numeric_view().dt_cont,
        np.full(stream.segment_count, contribution),
    )


def test_attached_segment_rejects_parent_controlled_metadata_changes():
    stream = Stream(name="Variable CP", segments=_hot_segments())

    with pytest.raises(ValueError, match="controlled by its parent"):
        stream.segments[0].is_active = False
    with pytest.raises(ValueError, match="controlled by its parent"):
        stream.segments[0].is_process_stream = False
    with pytest.raises(ValueError, match="controlled by its parent"):
        stream.segments[0].delta_t_contribution_multiplier = 2.0
    with pytest.raises(ValueError, match="controlled by its parent"):
        stream.segments[0].set_period_context(
            period_ids={"peak": 0},
            weights=np.asarray([1.0]),
            num_periods=1,
        )

    assert stream.segments[0].is_active is True
    assert stream.segments[0].is_process_stream is True


def test_replacement_segments_inherit_existing_period_context():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    stream.set_period_context(
        period_ids={"winter": 0, "summer": 1},
        weights=np.asarray([0.4, 0.6]),
        num_periods=2,
    )

    stream.replace_segments(_hot_segments())

    assert all(
        segment.period_ids == {"winter": 0, "summer": 1} for segment in stream.segments
    )
    assert stream.num_periods == 2
    assert stream.heat_flow.num_periods == 2
    assert all(segment.num_periods == 2 for segment in stream.segments)


def test_segmented_period_context_can_be_cleared_consistently():
    stream = Stream(name="Variable CP", segments=_hot_segments())
    stream.set_period_context(
        period_ids={"winter": 0, "summer": 1},
        weights=[0.4, 0.6],
        num_periods=2,
    )

    stream.set_period_context(None, None, None)

    assert stream.period_ids is None
    assert stream.weights is None
    assert stream.num_periods is None
    assert all(segment.period_ids is None for segment in stream.segments)
    assert all(segment.weights is None for segment in stream.segments)


def test_segmented_parent_rejects_nonpositive_segment_htc():
    with pytest.raises(ValueError, match="HTC must be positive"):
        Stream(
            name="Invalid HTC",
            segments=[
                StreamSegment(
                    supply_temperature=200.0,
                    target_temperature=150.0,
                    heat_flow=50.0,
                    heat_transfer_coefficient=0.0,
                )
            ],
        )


def test_segmented_utility_inversion_reverses_the_ordered_profile():
    utility = Stream(
        name="Segmented utility",
        is_process_stream=False,
        segments=_hot_segments(),
    )

    utility.invert()

    assert utility.is_process_stream is True
    assert float(utility.supply_temperature) == pytest.approx(100.0)
    assert float(utility.target_temperature) == pytest.approx(200.0)
    assert [float(segment.supply_temperature) for segment in utility.segments] == [
        100.0,
        150.0,
    ]
    assert [float(segment.target_temperature) for segment in utility.segments] == [
        150.0,
        200.0,
    ]
    assert all(segment.parent is utility for segment in utility.segments)


def test_an_idle_segmented_utility_is_inverted_without_a_duty():
    # A region inverts the utilities of its sites, and one that a site does not
    # use has no duty on its segments: it was refused, and so was the region.
    utility = Stream(
        name="Segmented utility",
        is_process_stream=False,
        segments=_hot_segments(),
    )
    utility._set_segmented_total_heat_flow_at_idx(0.0, idx=None)

    utility.invert()

    assert [float(segment.supply_temperature) for segment in utility.segments] == [
        100.0,
        150.0,
    ]
    assert float(utility.heat_flow) == 0.0


def test_pickle_round_trip_preserves_order_ownership_and_continuity():
    original = Stream(name="Variable CP", segments=_hot_segments())

    restored = pickle.loads(pickle.dumps(original))

    assert type(restored) is Stream
    assert all(type(segment) is StreamSegment for segment in restored.segments)
    assert [segment.name for segment in restored.segments] == ["S1", "S2"]
    assert all(segment.parent is restored for segment in restored.segments)
    assert float(restored.segments[0].target_temperature) == pytest.approx(
        float(restored.segments[1].supply_temperature)
    )


def test_copy_and_pickle_preserve_independent_segment_prices_and_parent_cost():
    original = Stream(
        name="Priced utility",
        is_process_stream=False,
        segments=[
            StreamSegment(
                supply_temperature=200.0,
                target_temperature=150.0,
                heat_flow=50.0,
                price=20.0,
                is_process_stream=False,
            ),
            StreamSegment(
                supply_temperature=150.0,
                target_temperature=100.0,
                heat_flow=100.0,
                price=80.0,
                is_process_stream=False,
            ),
        ],
    )

    for restored in (deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert [float(segment.price) for segment in restored.segments] == pytest.approx(
            [20.0, 80.0]
        )
        assert float(restored.price) == pytest.approx(60.0)
        assert float(restored.utility_cost) == pytest.approx(9.0)


@seed(20260715)
@given(
    segmented_streams(),
    st.floats(
        min_value=0.0,
        max_value=500.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=30)
def test_segment_price_and_parent_cost_conservation_invariant(stream, base_price):
    stream.update_segments(
        {index: {"price": base_price + index} for index in range(stream.segment_count)}
    )

    duties = np.asarray([float(segment.heat_flow) for segment in stream.segments])
    prices = np.asarray([float(segment.price) for segment in stream.segments])
    expected_price = float(np.sum(duties * prices) / np.sum(duties))
    expected_cost = float(np.sum(duties * prices) / 1000.0)
    assert float(stream.price) == pytest.approx(expected_price)
    assert float(stream.utility_cost) == pytest.approx(expected_cost)
    assert float(stream.utility_cost) == pytest.approx(
        sum(float(segment.utility_cost) for segment in stream.segments)
    )


def test_stream_segment_is_private_and_preserves_internal_model_name():
    assert not hasattr(OpenPinch, "StreamSegment")
    assert importlib.util.find_spec("OpenPinch.classes") is None
    assert not hasattr(
        __import__("OpenPinch.domain.stream", fromlist=["*"]), "StreamSegment"
    )
    assert Stream.__module__ == "OpenPinch.domain.stream"
    assert StreamSegment.__module__ == "OpenPinch.domain.stream_segment"


def test_workspace_bundle_and_case_copy_preserve_nested_segment_order(tmp_path):
    payload = {
        "streams": [
            {
                "zone": "Site",
                "name": "Variable CP",
                "segments": [
                    {"name": "S1", "t_supply": 200, "t_target": 150, "heat_flow": 50},
                    {"name": "S2", "t_supply": 150, "t_target": 100, "heat_flow": 100},
                ],
            }
        ],
        "utilities": [],
    }
    workspace = PinchWorkspace(payload, project_name="Site")
    workspace.scenario("copied", base="baseline", activate=False)

    restored = PinchWorkspace.load_bundle(
        workspace.save_bundle(tmp_path / "segmented-workspace.json")
    )
    stream = next(iter(restored.case("copied").master_zone.process_streams))

    assert [segment.name for segment in stream.segments] == ["S1", "S2"]
    assert all(segment.parent is stream for segment in stream.segments)


def test_structured_segment_input_creates_one_prepared_parent():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Variable CP",
                    "segments": [
                        {"t_supply": 200, "t_target": 150, "heat_flow": 50},
                        {"t_supply": 150, "t_target": 100, "heat_flow": 100},
                    ],
                }
            ]
        }
    )

    zone = prepare_problem(streams=inputs.streams, project_name="Site")
    stream = next(iter(zone.process_streams))
    assert len(zone.process_streams) == 1
    assert stream.segment_count == 2
    assert float(stream.heat_flow) == pytest.approx(150.0)


def test_structured_segmented_utility_preserves_child_price_overrides():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot process",
                    "t_supply": 200,
                    "t_target": 100,
                    "heat_flow": 100,
                },
                {
                    "zone": "Site",
                    "name": "Cold process",
                    "t_supply": 50,
                    "t_target": 150,
                    "heat_flow": 100,
                },
            ],
            "utilities": [
                {
                    "name": "Segmented steam",
                    "type": "Hot",
                    "price": 40,
                    "segments": [
                        {
                            "t_supply": 250,
                            "t_target": 220,
                            "heat_flow": 50,
                            "price": 20,
                        },
                        {
                            "t_supply": 220,
                            "t_target": 180,
                            "heat_flow": 100,
                        },
                    ],
                }
            ],
        }
    )

    zone = prepare_problem(
        streams=inputs.streams,
        utilities=inputs.utilities,
        project_name="Site",
    )
    utility = next(
        stream for stream in zone.hot_utilities if stream.name == "Segmented steam"
    )

    assert utility.segment_count == 2
    assert utility.is_process_stream is False
    assert [float(segment.price) for segment in utility.segments] == pytest.approx(
        [20.0, 40.0]
    )
    assert float(utility.price) == pytest.approx(100.0 / 3.0)
    assert float(utility.utility_cost) == pytest.approx(5.0)


def test_structured_utility_profile_uses_one_parent_price_for_all_segments():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot process",
                    "t_supply": 200,
                    "t_target": 100,
                    "heat_flow": 100,
                },
                {
                    "zone": "Site",
                    "name": "Cold process",
                    "t_supply": 50,
                    "t_target": 150,
                    "heat_flow": 100,
                },
            ],
            "utilities": [
                {
                    "name": "Profile steam",
                    "type": "Hot",
                    "price": 30,
                    "profile": {
                        "points": [
                            {"temperature": 250, "cumulative_heat": 0},
                            {"temperature": 220, "cumulative_heat": 50},
                            {"temperature": 180, "cumulative_heat": 150},
                        ]
                    },
                }
            ],
        }
    )

    zone = prepare_problem(
        streams=inputs.streams,
        utilities=inputs.utilities,
        project_name="Site",
    )
    utility = next(
        stream for stream in zone.hot_utilities if stream.name == "Profile steam"
    )

    assert utility.has_segments
    assert all(
        float(segment.price) == pytest.approx(30.0) for segment in utility.segments
    )
    assert float(utility.price) == pytest.approx(30.0)


def test_adjacent_flat_rows_remain_independent_physical_streams():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Flat leg 1",
                    "t_supply": 200,
                    "t_target": 150,
                    "heat_flow": 50,
                },
                {
                    "zone": "Site",
                    "name": "Flat leg 2",
                    "t_supply": 150,
                    "t_target": 100,
                    "heat_flow": 100,
                },
            ]
        }
    )

    streams = prepare_problem(
        streams=inputs.streams,
        project_name="Site",
    ).process_streams

    assert len(streams) == 2
    assert all(not stream.has_segments for stream in streams)


def test_profile_input_is_authoritative_and_validates_duplicate_aggregate():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Variable CP",
                    "t_supply": 200,
                    "t_target": 100,
                    "heat_flow": 150,
                    "profile": {
                        "points": [
                            {"temperature": 200, "cumulative_heat": 0},
                            {"temperature": 150, "cumulative_heat": 50},
                            {"temperature": 100, "cumulative_heat": 150},
                        ]
                    },
                }
            ]
        }
    )

    stream = next(
        iter(
            prepare_problem(streams=inputs.streams, project_name="Site").process_streams
        )
    )
    assert stream.segment_count == 2

    inputs.streams[0].heat_flow = 149.0
    with pytest.raises(ValueError, match="authoritative profile"):
        prepare_problem(streams=inputs.streams, project_name="Site")


def test_problem_table_matches_equivalent_flat_segments():
    flat = StreamCollection(
        [
            Stream(
                name="S1", supply_temperature=200, target_temperature=150, heat_flow=50
            ),
            Stream(
                name="S2", supply_temperature=150, target_temperature=100, heat_flow=100
            ),
        ]
    )
    nested = StreamCollection([Stream(name="Parent", segments=_hot_segments())])

    flat_pt = problem_table_algorithm(
        create_problem_table_with_t_int(flat),
        flat.get_hot_streams(),
        flat.get_cold_streams(),
    )
    nested_pt = problem_table_algorithm(
        create_problem_table_with_t_int(nested),
        nested.get_hot_streams(),
        nested.get_cold_streams(),
    )
    assert np.allclose(flat_pt.data, nested_pt.data, equal_nan=True)


def test_multiperiod_profile_alignment_uses_stable_union_fraction_grid():
    first, second = align_temperature_heat_profiles(
        [
            [[0.0, 200.0], [25.0, 175.0], [100.0, 100.0]],
            [[0.0, 210.0], [50.0, 160.0], [80.0, 130.0], [100.0, 110.0]],
        ]
    )

    assert first.shape == second.shape == (5, 2)
    np.testing.assert_allclose(first[:, 0], [0.0, 25.0, 50.0, 80.0, 100.0])
    np.testing.assert_allclose(second[:, 0], [0.0, 25.0, 50.0, 80.0, 100.0])


def test_profile_alignment_merges_breakpoints_that_differ_only_by_rounding():
    first, second = align_temperature_heat_profiles(
        [
            [[0.0, 200.0], [7.0, 150.0], [15.0, 100.0]],
            [[0.0, 210.0], [np.nextafter(7.0, 8.0), 160.0], [15.0, 110.0]],
        ]
    )

    assert first.shape == second.shape == (3, 2)
    np.testing.assert_allclose(first, [[0.0, 200.0], [7.0, 150.0], [15.0, 100.0]])
    np.testing.assert_allclose(second, [[0.0, 210.0], [7.0, 160.0], [15.0, 110.0]])


def test_profile_alignment_measures_each_breakpoint_from_the_last_one_kept():
    aligned = align_temperature_heat_profiles(
        [
            [[0.0, 200.0], [50.0, 150.0], [100.0, 100.0]],
            [[0.0, 210.0], [50.00000006, 160.0], [100.0, 110.0]],
            [[0.0, 220.0], [50.00000012, 170.0], [100.0, 120.0]],
        ]
    )

    assert aligned[0].shape == (4, 2)


def test_profile_alignment_keeps_exact_end_points_when_merging_at_the_end():
    first, second = align_temperature_heat_profiles(
        [
            [[0.0, 200.0], [15.0 * (1.0 - 1e-13), 101.0], [15.0, 100.0]],
            [[0.0, 210.0], [15.0, 110.0]],
        ]
    )

    assert first.shape == second.shape == (2, 2)
    np.testing.assert_allclose(first[-1], [15.0, 100.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(second[-1], [15.0, 110.0], rtol=0.0, atol=1e-12)


def test_profile_alignment_keeps_breakpoints_a_small_real_duty_apart():
    first, second = align_temperature_heat_profiles(
        [
            [[0.0, 200.0], [50.0, 150.0], [100.0, 100.0]],
            [[0.0, 210.0], [50.0 + 1e-5, 160.0], [100.0, 110.0]],
        ]
    )

    assert first.shape == second.shape == (4, 2)


def test_profile_alignment_holds_every_segment_to_the_minimum_span():
    # The periods break 0.001 kW apart: cut at both, each period would get a
    # 0.0002 K segment, which a segmented stream refuses. A breakpoint slides
    # along the period's own straight piece instead, so no profile changes.
    profiles = [
        [[0.0, 100.0], [50.0, 90.0], [100.0, 80.0]],
        [[0.0, 100.0], [50.001, 90.0], [100.0, 80.0]],
    ]

    aligned = align_temperature_heat_profiles(profiles)

    for profile, points in zip(profiles, aligned):
        profile = np.asarray(profile)
        assert np.all(np.abs(np.diff(points[:, 1])) >= MIN_SEGMENT_SPAN * (1 - 1e-9))
        np.testing.assert_allclose(
            points[:, 1], np.interp(points[:, 0], profile[:, 0], profile[:, 1])
        )


def test_profile_alignment_drops_the_breakpoint_that_moves_its_profile_least():
    # The first period's last piece spans 0.0025 K, too little for the three
    # segments the other periods' breakpoints cut it into. Dropping the third
    # period's breakpoint moves that profile 0.0005 K; dropping the second's
    # would move it 7 K.
    first, second, third = align_temperature_heat_profiles(
        [
            [[0.0, 100.0], [50.0, 90.0], [100.0, 89.9975]],
            [[0.0, 100.0], [60.0, 95.0], [100.0, 80.0]],
            [[0.0, 100.0], [80.0, 90.0005], [100.0, 87.5]],
        ]
    )

    for points in (first, second, third):
        assert len(points) == 4
        assert np.all(np.abs(np.diff(points[:, 1])) >= MIN_SEGMENT_SPAN * (1 - 1e-9))
    assert [60.0, 95.0] in second.tolist()


def test_profile_alignment_keeps_a_breakpoint_a_piece_holds_to_rounding():
    # 100 - 99.998 is 0.001999999999995 K: rounding, not a piece too narrow
    # for two segments, so the second period keeps its kink.
    first, second = align_temperature_heat_profiles(
        [
            [[0.0, 100.0], [100.0, 99.998]],
            [[0.0, 110.0], [50.0, 105.0], [100.0, 80.0]],
        ]
    )

    assert [50.0, 105.0] in second.tolist()
    assert np.all(np.abs(np.diff(first[:, 1])) >= MIN_SEGMENT_SPAN * (1 - 1e-9))


def test_profile_alignment_leaves_a_single_profile_unchanged():
    profile = np.asarray([[0.0, 200.0], [1.0 / 3.0, 175.0], [100.0, 100.0]])

    (aligned,) = align_temperature_heat_profiles([profile])

    np.testing.assert_array_equal(aligned, profile)


def test_profile_alignment_rejects_heat_coordinate_reversal():
    with pytest.raises(ValueError, match="strictly monotonic"):
        align_temperature_heat_profiles([[[0.0, 200.0], [50.0, 150.0], [40.0, 100.0]]])


def test_structured_profile_rejects_nonincreasing_cumulative_heat_with_path():
    data = {
        "streams": [
            {
                "zone": "Site",
                "name": "Invalid profile",
                "profile": {
                    "points": [
                        {"temperature": 200, "cumulative_heat": 0},
                        {"temperature": 150, "cumulative_heat": 50},
                        {"temperature": 100, "cumulative_heat": 40},
                    ]
                },
            }
        ]
    }

    with pytest.raises(
        ValueError,
        match=r"streams\[0\]\.profile\.points\[2\]\.cumulative_heat",
    ):
        validate_problem_inputs(data)

    inputs = TargetInput.model_validate(data)
    with pytest.raises(ValueError, match="cumulative heat must increase strictly"):
        prepare_problem(streams=inputs.streams, project_name="Site")


def test_profile_preparation_rejects_raw_temperature_reversal_before_linearising():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Reversing profile",
                    "profile": {
                        "linearisation_tolerance": 1000.0,
                        "points": [
                            {"temperature": 200, "cumulative_heat": 0},
                            {"temperature": 150, "cumulative_heat": 50},
                            {"temperature": 180, "cumulative_heat": 100},
                            {"temperature": 100, "cumulative_heat": 150},
                        ],
                    },
                }
            ]
        }
    )

    with pytest.raises(ValueError, match="preserve one direction"):
        prepare_problem(streams=inputs.streams, project_name="Site")


def test_profile_preparation_applies_minimum_span_to_isothermal_leg():
    data = {
        "streams": [
            {
                "zone": "Site",
                "name": "Near-isothermal profile",
                "profile": {
                    "points": [
                        {"temperature": 200, "cumulative_heat": 0},
                        {"temperature": 150, "cumulative_heat": 50},
                        {"temperature": 150, "cumulative_heat": 100},
                        {"temperature": 100, "cumulative_heat": 150},
                    ]
                },
            }
        ]
    }
    inputs = validate_problem_inputs(data)

    stream = next(
        iter(
            prepare_problem(
                streams=inputs.streams,
                project_name="Site",
            ).process_streams
        )
    )

    assert stream.segment_count >= 2
    assert all(
        abs(float(segment.supply_temperature) - float(segment.target_temperature))
        >= 0.01 - tol
        for segment in stream.segments
    )


def test_structured_multiperiod_profile_linearises_onto_one_stable_union_grid():
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Calculated multiperiod profile",
                    "profile": {
                        "linearisation_tolerance": 0.1,
                        "points": [
                            {
                                "cumulative_heat": {"values": [0, 0]},
                                "temperature": {"values": [200, 200]},
                            },
                            {
                                "cumulative_heat": {"values": [25, 25]},
                                "temperature": {"values": [175, 190]},
                            },
                            {
                                "cumulative_heat": {"values": [50, 50]},
                                "temperature": {"values": [150, 150]},
                            },
                            {
                                "cumulative_heat": {"values": [75, 75]},
                                "temperature": {"values": [125, 110]},
                            },
                            {
                                "cumulative_heat": {"values": [100, 100]},
                                "temperature": {"values": [100, 100]},
                            },
                        ],
                    },
                }
            ]
        }
    )

    stream = next(
        iter(
            prepare_problem(
                streams=inputs.streams,
                project_name="Site",
            ).process_streams
        )
    )

    assert stream.segment_count > 1
    assert all(
        segment.supply_temperature.num_periods == 2 for segment in stream.segments
    )
    assert all(
        np.allclose(
            left.target_temperature.period_values,
            right.supply_temperature.period_values,
        )
        for left, right in zip(stream.segments[:-1], stream.segments[1:])
    )


def test_structured_multiperiod_profile_with_near_coincident_breakpoints_loads():
    # The second period breaks 0.001 kW later; 0.10.2 accepted this profile.
    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Near coincident breakpoints",
                    "profile": {
                        "points": [
                            {
                                "cumulative_heat": {"values": [0, 0]},
                                "temperature": {"values": [100, 100]},
                            },
                            {
                                "cumulative_heat": {"values": [50, 50.001]},
                                "temperature": {"values": [90, 90]},
                            },
                            {
                                "cumulative_heat": {"values": [100, 100]},
                                "temperature": {"values": [60, 60]},
                            },
                        ],
                    },
                }
            ]
        }
    )

    stream = next(
        iter(
            prepare_problem(streams=inputs.streams, project_name="Site").process_streams
        )
    )

    np.testing.assert_allclose(stream.heat_flow.period_values, [100.0, 100.0])


def test_scalar_segmented_utility_total_duty_changes_only_selected_period():
    collection = StreamCollection()
    collection.set_period_context({"a": 0, "b": 1, "c": 2}, [1.0, 1.0, 1.0], 3)
    utility = Stream(name="HU", segments=_hot_segments(), is_process_stream=False)
    collection.add(utility)

    utility._set_segmented_total_heat_flow_at_idx(30.0, idx=2)

    np.testing.assert_allclose(
        utility.heat_flow.period_values, np.array([150.0, 150.0, 30.0])
    )
    np.testing.assert_allclose(
        utility.segments[0].heat_flow.period_values, np.array([50.0, 50.0, 10.0])
    )
    np.testing.assert_allclose(
        utility.segments[1].heat_flow.period_values, np.array([100.0, 100.0, 20.0])
    )


def test_an_idle_segmented_utility_takes_another_contribution():
    # A target may leave a utility unused. Its segments then have no duty,
    # which only a change of the duties themselves has to answer for.
    utility = Stream(name="HU", segments=_hot_segments(), is_process_stream=False)
    utility._set_segmented_total_heat_flow_at_idx(0.0, idx=0)

    utility.update_segments(
        {0: {"delta_t_contribution": 2.0}, 1: {"delta_t_contribution": 3.0}}
    )

    assert [s.delta_t_contribution.value for s in utility.segments] == [2.0, 3.0]
    assert utility.heat_flow.value == 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        utility.update_segment(0, heat_flow=0.0)


def test_a_stream_in_segments_may_be_off_in_a_period():
    # The feed takes 700 kW; the hot stream spares it 130 kW while it runs.
    def segment(supply, target, duties):
        return {
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": duties, "unit": "kW"},
        }

    problem = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "P",
                    "name": "Feed",
                    "t_supply": 20.0,
                    "t_target": 90.0,
                    "heat_flow": 700.0,
                },
                {
                    "zone": "P",
                    "name": "H",
                    "segments": [
                        segment(150.0, 140.0, [50.0, 0.0]),
                        segment(140.0, 120.0, [80.0, 0.0]),
                    ],
                },
            ],
            "utilities": [],
            "options": {
                "PROBLEM_PERIOD_IDS": ["on", "off"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 1.0],
            },
        }
    )

    hot_utility = [
        float(problem.target.direct_heat_integration(period_id=p).hot_utility_target)
        for p in ("on", "off")
    ]

    assert hot_utility == pytest.approx([570.0, 700.0])


def test_one_segment_of_a_stream_may_rest_in_a_period():
    # A vapour that arrives saturated in the second period has no superheat
    # to give there: its condensing is all of its heat.
    def segment(supply, target, duties):
        ends = {"t_supply": supply, "t_target": target}
        return {**ends, "heat_flow": {"values": duties, "unit": "kW"}}

    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Vapour",
                    "segments": [
                        segment(150.0, 120.0, [50.0, 0.0]),
                        segment(120.0, 119.0, [80.0, 90.0]),
                    ],
                }
            ]
        }
    )

    stream = next(
        iter(
            prepare_problem(streams=inputs.streams, project_name="Site").process_streams
        )
    )

    np.testing.assert_allclose(stream.heat_flow.period_values, [130.0, 90.0])


def test_a_stream_given_as_a_profile_may_be_off_in_a_period():
    # Off, it keeps the temperatures given there, and its corner: where it
    # gives no heat, the running period's heats say where that lies.
    def point(heats, temperatures):
        return {
            "cumulative_heat": {"values": heats, "unit": "kW"},
            "temperature": {"values": temperatures, "unit": "degC"},
        }

    inputs = TargetInput.model_validate(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Condensate",
                    "profile": {
                        "points": [
                            point([0.0], [150.0, 160.0]),
                            point([80.0, 0.0], [140.0, 150.0]),
                            point([130.0, 0.0], [90.0, 100.0]),
                        ]
                    },
                }
            ]
        }
    )

    stream = next(
        iter(
            prepare_problem(streams=inputs.streams, project_name="Site").process_streams
        )
    )

    duties = [segment.heat_flow.period_values for segment in stream.segments]
    outlets = [segment.target_temperature.period_values for segment in stream.segments]
    np.testing.assert_allclose(duties, [[80.0, 0.0], [50.0, 0.0]])
    np.testing.assert_allclose(outlets, [[140.0, 150.0], [90.0, 100.0]])


def test_a_utility_in_segments_keeps_a_shape_in_every_period():
    # A utility's segments say how its heat is spread, which no heat does not.
    def segment(supply, target, duties):
        return {
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": duties, "unit": "kW"},
        }

    with pytest.raises(
        ValueError, match=r"utilities\[0\]\.segments\[0\]\.heat_flow. - Seg"
    ):
        validate_problem_inputs(
            {
                "streams": [
                    {
                        "zone": "P",
                        "name": "Feed",
                        "t_supply": 20.0,
                        "t_target": 90.0,
                        "heat_flow": 700.0,
                    }
                ],
                "options": {"PROBLEM_PERIOD_IDS": ["on", "off"]},
                "utilities": [
                    {
                        "name": "Oil",
                        "type": "Hot",
                        "segments": [
                            segment(290.0, 275.0, [500.0, 0.0]),
                            segment(275.0, 260.0, [500.0, 0.0]),
                        ],
                    }
                ],
            }
        )


def test_segment_period_setter_changes_only_the_named_period():
    stream = Stream(
        name="H",
        segments=[
            StreamSegment(
                name="S1",
                supply_temperature=200.0,
                target_temperature=150.0,
                heat_flow=50.0,
            ),
            StreamSegment(
                name="S2",
                supply_temperature=150.0,
                target_temperature=100.0,
                heat_flow=100.0,
            ),
        ],
    )
    collection = StreamCollection()
    collection.set_period_context({"a": 0, "b": 1, "c": 2}, [1.0, 1.0, 1.0], 3)
    collection.add(stream)

    stream.segments[1].set_attr_for_period("heat_flow", 10.0, period_id="c")

    assert stream.segments[1].heat_flow.period_values == pytest.approx(
        [100.0, 100.0, 10.0]
    )
    assert stream.heat_flow.period_values == pytest.approx([150.0, 150.0, 60.0])


def test_deepcopy_of_a_collection_isolates_segmented_streams():
    collection = StreamCollection(
        [Stream(name="Variable CP", segments=_hot_segments())]
    )
    shared_weights = collection["Variable CP"].weights

    copied = deepcopy(collection)
    stream = copied["Variable CP"]

    assert stream.segments[0].parent is stream
    assert stream.segments[0] is not collection["Variable CP"].segments[0]
    assert stream.weights is not shared_weights
    stream.update_segment(0, heat_flow=75.0)
    assert stream.heat_flow.value == pytest.approx(175.0)
    assert collection["Variable CP"].heat_flow.value == pytest.approx(150.0)
    assert collection["Variable CP"].segments[0].heat_flow.value == pytest.approx(50.0)
