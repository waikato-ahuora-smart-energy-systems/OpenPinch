"""Realising heuristic pinch design proposals with the pinch side models.

Each side proposal is solved with only its matches allowed, the sides are
amalgamated, stage-reduced and verified, and a proposal the side model cannot
solve is dropped, not raised.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.heuristic.enumeration import (
    SideProposal,
    propose_side_topologies,
)
from OpenPinch.analysis.heat_exchanger_networks.heuristic.side_streams import (
    pinch_side,
)
from OpenPinch.analysis.heat_exchanger_networks.models.problem import (
    InternalHeatExchangerNetworkProblem,
    _side_topology,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
    network_structure_signature,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    nominal_approach_temperature,
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition import (
    build_pinch_design_decomposition,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind
from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
    _segmented_problem,
)
from tests.support.paths import REPOSITORY_ROOT

FOUR_STREAM_JSON = (
    REPOSITORY_ROOT
    / "tests/fixtures/openhens/Four-stream-Yee-and-Grossmann-1990-1.json"
)

pytestmark = pytest.mark.synthesis


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _problem(pinch: PinchProblem, dTmin: float, limit: int):
    return InternalHeatExchangerNetworkProblem(
        solver_arrays=problem_to_solver_arrays(pinch, dTmin),
        framework="PDM",
        solver="highs",
        dTmin=dTmin,
        pinch_decompositions={
            side: build_pinch_design_decomposition(pinch, dTmin, pinch_location=side)
            for side in ("above", "below")
        },
        heuristic_network_limit=limit,
    )


def _four_stream() -> PinchProblem:
    return PinchProblem(
        source=json.loads(FOUR_STREAM_JSON.read_text(encoding="utf-8")),
        project_name="Four-stream",
    )


def _networks(problem):
    return [problem.extract_network(run_id="heuristic")] + [
        variant.extract_network(run_id="heuristic") for variant in problem.pdm_variants
    ]


def _hot_utility(network) -> float:
    return sum(
        max(state.duty for state in exchanger.period_states)
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY
    )


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_four_stream_proposal_realises_the_textbook_network_at_target():
    problem = _problem(_four_stream(), 14.0, limit=10)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    # The textbook network comes first. The split fallback also finds a
    # four-unit design, its parallel match's duty bounded exactly where
    # bisection stopped short.
    network, *others = _networks(problem)
    assert len(others) == 1
    assert verify_network_feasibility(network) == ()
    # The four-stream hot utility target at 14 K, with two recovery matches
    # below the pinch and one above.
    assert _hot_utility(network) == pytest.approx(510.0, rel=1e-4)
    recovery = [e for e in network.exchangers if e.kind is HeatExchangerKind.RECOVERY]
    assert len(recovery) == 3
    assert problem.heuristic_report["networks"] == 2


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_alternative_proposals_realise_as_distinct_verified_networks():
    pinch = PinchProblem("basic_pinch.json")
    pinch.target.all_heat_integration()
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=10)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    networks = _networks(problem)
    assert len(networks) >= 2
    assert len({network_structure_signature(n) for n in networks}) == len(networks)
    target = problem.above.HU_target_by_period[0]
    for variant in [problem, *problem.pdm_variants]:
        assert variant.case.verify()[0]
    for network in networks:
        assert verify_network_feasibility(network) == ()
        assert _hot_utility(network) == pytest.approx(target, rel=1e-4)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_proposal_the_side_model_cannot_solve_is_dropped():
    problem = _problem(_four_stream(), 14.0, limit=10)
    problem.load_model()
    # Above the pinch the hot stream has no cooler, so it needs a match.
    heater_only = SideProposal(
        location="above",
        stages=1,
        matches=(),
        heaters=((0, 0),),
        coolers=(),
        complete=False,
    )

    assert problem._realise_side("above", heater_only, 0) is None


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_dropped_proposal_is_not_logged_as_an_error(caplog):
    # Proposals the side model cannot solve are dropped by design in a normal
    # run, so they are not errors to the user.
    problem = _problem(_four_stream(), 14.0, limit=10)
    problem.load_model()
    heater_only = SideProposal(
        location="above",
        stages=1,
        matches=(),
        heaters=((0, 0),),
        coolers=(),
        complete=False,
    )

    with caplog.at_level("DEBUG"):
        problem._realise_side("above", heater_only, 0)

    failed = [record for record in caplog.records if "[Failed]" in record.message]
    assert failed and all(record.levelname == "DEBUG" for record in failed)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_segmented_streams_realise_through_the_piecewise_side_model():
    problem = _problem(_segmented_problem(cold_second_duty=200.0), 10.0, limit=5)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    for network in _networks(problem):
        assert verify_network_feasibility(network) == ()
        assert _hot_utility(network) == pytest.approx(100.0, rel=1e-4)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_multiperiod_proposals_share_one_topology_across_periods():
    pinch = PinchProblem("crude_preheat_train_multiperiod.json")
    pinch.target.all_heat_integration(period_id="turndown")
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=4)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    for network in _networks(problem):
        assert verify_network_feasibility(network) == ()
        assert all(len(e.period_states) == 3 for e in network.exchangers)


def _fixture(name: str) -> PinchProblem:
    payload = json.loads(
        (REPOSITORY_ROOT / f"tests/fixtures/openhens/{name}-1.json").read_text(
            encoding="utf-8"
        )
    )
    return PinchProblem(source=payload, project_name=name)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
@pytest.mark.parametrize(
    "name",
    [
        # One cold stream at the pinch above it splits three ways: the split
        # branches mix at one temperature, so each match also needs the next
        # stage out.
        "Six-stream-Yee-and-Grossmann-1990",
        # A hot stream just above the pinch needs the coldest cold slices,
        # which a hot stream far above it took first.
        "Six-stream-Spray-Dryer-2025",
    ],
)
def test_the_heuristic_realises_networks_on_literature_cases(name):
    pinch = _fixture(name)
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=5)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    assert all(count > 0 for count in problem.heuristic_report["realised"].values())
    for network in _networks(problem):
        assert verify_network_feasibility(network) == ()


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_every_heuristic_network_holds_the_utility_targets():
    # The first network of a task was stage-reduced a second time, by its
    # share of recovery, and missed the hot utility target by 801 kW on
    # Ten-stream Ahmad at multiplier 1.5; the task's other networks hit it.
    pinch = _fixture("Ten-stream-Ahmad-1985")
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.5)
    problem = _problem(pinch, dTmin, limit=10)

    solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    hot = [_hot_utility(network) for network in _networks(problem)]
    assert max(hot) == pytest.approx(min(hot), rel=1e-6)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_proposals_realising_the_same_side_network_are_paired_once():
    # Several below-pinch proposals of Kim's five streams solve to one side
    # network; amalgamating each pairing only to drop it as a repeat cost
    # most of the realisation time.
    pinch = PinchProblem(
        source=json.loads(
            (
                REPOSITORY_ROOT
                / "tests/fixtures/openhens/Five-stream-Kim-et-al-2017-1.json"
            ).read_text(encoding="utf-8")
        ),
        project_name="Five-stream",
    )
    pinch.target.all_heat_integration()
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=10)

    problem.get_solution(print_output=False)

    report = problem.heuristic_report
    assert report["repeated_sides"]["below"] >= 1
    assert report["pairs"] == report["realised"]["above"] * report["realised"]["below"]
    # Was at most 1. A side network is now paired once with an empty stage
    # and once without, as only the first is re-solved at stage reduction;
    # here both give the same four networks, at 8 pairings against 5.
    assert report["repeated"] <= 4
    networks = _networks(problem)
    assert len({network_structure_signature(n) for n in networks}) == len(networks)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_repeated_side_stands_in_when_its_first_pairing_fails(monkeypatch):
    # Repeats share their matches but not always their duties: when the
    # first side's pairing fails, a repeat may still amalgamate.
    pinch = PinchProblem(
        source=json.loads(
            (
                REPOSITORY_ROOT
                / "tests/fixtures/openhens/Five-stream-Kim-et-al-2017-1.json"
            ).read_text(encoding="utf-8")
        ),
        project_name="Five-stream",
    )
    pinch.target.all_heat_integration()
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=10)
    first_below: dict = {}
    pdm_variant = InternalHeatExchangerNetworkProblem._pdm_variant

    def first_below_side_fails(self, above, below):
        if first_below.setdefault(_side_topology(below), below) is below:
            return None
        return pdm_variant(self, above, below)

    monkeypatch.setattr(
        InternalHeatExchangerNetworkProblem, "_pdm_variant", first_below_side_fails
    )

    problem.get_solution(print_output=False)

    assert problem.heuristic_report["repeated_sides"]["below"] >= 1
    assert problem.heuristic_report["networks"] >= 1


def _solved_side(recovery_by_stage: list[float]):
    """A two-by-two solved side with one match, hot 1 to cold 0, by stage."""

    stages = len(recovery_by_stage)
    return SimpleNamespace(
        S=stages,
        I=2,
        J=2,
        tol=1e-6,
        Q_r=[
            [[0.0] * stages, [0.0] * stages],
            [list(recovery_by_stage), [0.0] * stages],
        ],
        Q_h=[[0.0], [0.0]],
        Q_c=[[216.0], [264.0]],
    )


def test_a_side_with_an_empty_stage_is_not_a_repeat_of_one_without():
    # Only a pairing with an empty stage is re-solved at stage reduction,
    # which can rebalance the other side's duties into another network.
    assert _side_topology(_solved_side([2200.0])) != _side_topology(
        _solved_side([2200.0, 0.0])
    )


def test_where_a_side_leaves_its_empty_stage_does_not_matter():
    # Stage reduction drops empty stages wherever they are.
    assert _side_topology(_solved_side([0.0, 2200.0])) == _side_topology(
        _solved_side([2200.0, 0.0])
    )


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_side_whose_pairing_is_re_solved_gives_its_own_network():
    # Escobar's two below-pinch proposals solve to one side network, but the
    # two-stage one leaves a stage empty: its pairing is re-solved at stage
    # reduction, which needs no heater on the first cold stream. Dropping it
    # as a repeat lost the parent of the best evolved network.
    pinch = _fixture("Four-stream-Escobar-and-Trierweiler-2013")
    problem = _problem(pinch, 12.0, limit=50)

    problem.get_solution(print_output=False)

    heaters = sorted(
        sum(e.kind is HeatExchangerKind.HOT_UTILITY for e in network.exchangers)
        for network in _networks(problem)
    )
    assert heaters == [1, 2]


def _recording_side_factory(built: list, *, stop_at_limit: bool = False):
    """The side model factory, recording each model's arguments; with
    ``stop_at_limit`` every solve reports a time-limited stop."""

    from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
        PinchDecompModel,
    )

    def factory(**kwargs):
        model = PinchDecompModel(**kwargs)
        built.append(kwargs)
        if stop_at_limit and "heuristic" in kwargs["name"]:
            optimise = model.optimise

            def stopped(*args, **kw):
                optimise(*args, **kw)
                model.solver_run = replace(
                    model.solver_run, termination_condition="maxTimeLimit"
                )

            model.optimise = stopped
        return model

    return factory


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_heuristic_side_solve_is_time_limited():
    # A side proposal is a MIP over its allowed matches, and HiGHS did not
    # close one of the spray dryer's in hours.
    built: list = []
    problem = _problem(_four_stream(), 14.0, limit=10)

    problem.get_solution(
        print_output=False,
        model_factories={"pinch_design_method": _recording_side_factory(built)},
    )

    sides = [kwargs for kwargs in built if "heuristic" in kwargs["name"]]
    assert sides
    for kwargs in sides:
        assert kwargs["solver_options"]["time_limit"] == (
            backend.HEURISTIC_SIDE_TIME_LIMIT
        )


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_heuristic_side_stopped_at_its_limit_is_dropped():
    # Its incumbent need not hold the side's minimum utility.
    problem = _problem(_four_stream(), 14.0, limit=10)
    problem.load_model(
        model_factories={
            "pinch_design_method": _recording_side_factory([], stop_at_limit=True)
        }
    )
    proposal = propose_side_topologies(pinch_side(problem.below), limit=1)[0]

    assert problem._realise_side("below", proposal, 0) is None


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_heuristic_stage_returns_its_first_network_past_its_time_limit(
    monkeypatch, caplog
):
    # Past the stage's wall-clock limit each side stops at its first realised
    # proposal and the pairing at its first network, with a warning.
    pinch = PinchProblem("basic_pinch.json")
    pinch.target.all_heat_integration()
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    monkeypatch.setattr(backend, "HEURISTIC_STAGE_TIME_LIMIT", 0.0)
    problem = _problem(pinch, dTmin, limit=10)

    with caplog.at_level("WARNING"):
        solved = problem.get_solution(print_output=False)

    assert solved is not None and solved.mSuccess == 1
    report = problem.heuristic_report
    assert report["time_limited"] is True
    assert report["realised"] == {"above": 1, "below": 1}
    assert report["networks"] == 1 and problem.pdm_variants == []
    assert verify_network_feasibility(_networks(problem)[0]) == ()
    assert "time limit" in caplog.text


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_heuristic_stage_within_its_time_limit_is_not_cut_short():
    pinch = PinchProblem("basic_pinch.json")
    pinch.target.all_heat_integration()
    dTmin = nominal_approach_temperature(pinch.master_zone.config, 1.0)
    problem = _problem(pinch, dTmin, limit=10)

    problem.get_solution(print_output=False)

    assert problem.heuristic_report["time_limited"] is False
    assert problem.heuristic_report["networks"] >= 2
