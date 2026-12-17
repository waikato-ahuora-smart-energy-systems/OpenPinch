"""Retrofit rating checked against Hallberg and Scribner (2009), Example 2.

The case is their crude unit ("Heat Exchanger Network Retrofit Comparison",
University of Oklahoma design report, 2009; adapted from Barbaro and
Bagajewicz, 2005): 13 process streams, eight with several segments (Table
3), the existing network from Fig. 2 with the areas of Table 4, and the
utilities of Table 5. The report's figure names HU11, HU12 and CU4 to CU6
are the table's HU1, HU2 and CU1 to CU3. The report gives no retrofitted
utility for this example, so only the existing network is checked.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
    require_synthesis_dependency,
)
from OpenPinch.application.problem import PinchProblem
from tests.support.paths import FIXTURES_ROOT

CASE_JSON = (
    FIXTURES_ROOT / "retrofit" / "Thirteen-stream-Hallberg-and-Scribner-2009-crude.json"
)

# Text, p. 11 of the report: base hot and cold utility (kW).
PUBLISHED_HOT_UTILITY = 67_964.0
PUBLISHED_COLD_UTILITY = 75_051.0

# Fig. 2, in stages (hot streams run stage 1 to 5, cold streams 5 to 1):
# C1 meets E12, E1, E5, E6, then heater E9; C2 meets E10, E11, then E18.
# No splits. Areas in m2 from Table 4.
EXISTING = {
    "recovery": [
        {"hot": "H3", "cold": "C2", "stage": 1, "area": 685.70, "id": "E11"},
        {"hot": "H8", "cold": "C1", "stage": 1, "area": 19.55, "id": "E6"},
        {"hot": "H5", "cold": "C2", "stage": 2, "area": 93.70, "id": "E10"},
        {"hot": "H5", "cold": "C1", "stage": 3, "area": 26.30, "id": "E5"},
        {"hot": "H3", "cold": "C1", "stage": 4, "area": 4303.20, "id": "E1"},
        {"hot": "H5", "cold": "C1", "stage": 5, "area": 40.00, "id": "E12"},
    ],
    "heaters": [
        {"stream": "C1", "utility": "HU1", "area": 1211.22, "id": "E9"},
        {"stream": "C3", "utility": "HU1", "area": 52.24, "id": "E17"},
        {"stream": "C2", "utility": "HU2", "area": 979.62, "id": "E18"},
    ],
    "coolers": [
        {"stream": "H7", "utility": "CU1", "area": 63.80, "id": "E2"},
        {"stream": "H8", "utility": "CU1", "area": 33.17, "id": "E3"},
        {"stream": "H5", "utility": "CU1", "area": 4.07, "id": "E4"},
        {"stream": "H2", "utility": "CU1", "area": 5.87, "id": "E7"},
        {"stream": "H6", "utility": "CU1", "area": 146.59, "id": "E8"},
        {"stream": "H9", "utility": "CU1", "area": 182.39, "id": "E13"},
        {"stream": "H4", "utility": "CU2", "area": 101.47, "id": "E14"},
        {"stream": "H1", "utility": "CU3", "area": 93.87, "id": "E15"},
        {"stream": "H10", "utility": "CU1", "area": 288.97, "id": "E16"},
    ],
}


def _live_solver_available() -> bool:
    try:
        require_synthesis_dependency("pyomo.environ", purpose="retrofit test")
        require_solver_binary("ipopt", purpose="retrofit test")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


_needs_live_solver = pytest.mark.skipif(
    "not _live_solver_available()",
    reason="needs the ipopt binary and the pyomo package",
)


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_the_existing_segmented_network_rates_close_to_its_published_utilities():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))

    # The published areas are slightly short of the published duties (E6
    # most), so the rating needs 5 % on every installed area, not the 2 %
    # default.
    result = problem.design.retrofit(EXISTING, max_modifications=0, area_tolerance=0.05)

    base = result.frontier[0]
    assert base.hot_utility == pytest.approx(PUBLISHED_HOT_UTILITY, rel=0.015)
    assert base.cold_utility == pytest.approx(PUBLISHED_COLD_UTILITY, rel=0.005)


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_a_segmented_rating_given_more_area_still_solves():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))

    # Review finding 28: at 10 % a cooler on a segmented stream runs dry, and
    # its boundary approach, held by q * approach = gap, could not hold at
    # zero duty (the smooth clip leaves gap at 6.5e-4): Ipopt reported the
    # rating infeasible, where more area can only relieve it.
    rated = problem.design.optimise_duties(
        EXISTING, objective="rating", area_tolerance=0.05
    )
    wider = problem.design.optimise_duties(
        EXISTING, objective="rating", area_tolerance=0.1
    )

    assert wider.total_hot_utility <= rated.total_hot_utility + 1e-3


def test_a_segmented_stream_has_a_flowrate_in_the_retrofit_screens():
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        _stream_ends,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        problem_to_solver_arrays,
    )

    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))
    problem.target.direct_heat_integration()
    arrays = problem_to_solver_arrays(problem, 10.0)

    ends = _stream_ends(arrays)

    # Eight of the thirteen streams have several segments. Their flowrate in
    # the arrays is a zero placeholder; the screens need duty over span, or
    # every match on them (the crude feed C1 among them) screens to nothing.
    assert all(flow > 0.0 for _supply, _target, flow in ends.values())
    (name,) = [key for key in ends if key.endswith("C1")]
    index = arrays.axis_maps["cold_process_streams"][name]
    duty = arrays.arrays["cold_segment_duty_period"][0][index].sum()
    supply, target, flow = ends[name]
    assert flow * (target - supply) == pytest.approx(duty, rel=1e-9)


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_a_search_on_the_segmented_case_finishes_and_tries_the_crude_feed():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))

    # A candidate whose duty the model cannot place on a segment profile is
    # dropped; it must not end the search.
    result = problem.design.retrofit(
        EXISTING, max_modifications=1, area_tolerance=0.05, new_unit_cost=0.0
    )

    assert len(result.frontier) == 2
    assert result.frontier[1].hot_utility < result.frontier[0].hot_utility


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_a_candidate_whose_duty_misses_its_segment_profile_is_dropped():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))

    # At the second step one candidate's solved duty runs past a stream's
    # segment profile ("Exchanger duty exceeds an available parent segment
    # profile"). That candidate is dropped; the search goes on.
    result = problem.design.retrofit(
        EXISTING, max_modifications=2, area_tolerance=0.05, new_unit_cost=0.0
    )

    assert len(result.frontier) == 3


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_a_held_unit_pays_for_the_slice_area_it_needs_beyond_its_installed_area():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))
    installed = {e["id"]: e["area"] for kind in EXISTING.values() for e in kind}

    # At the first step E1 carried a duty that needs 5,128.4 m2 by its slices
    # against 4,303.2 m2 installed (4,518.4 with the tolerance), priced no
    # addition (review finding 2, decided 2026-12-01; seen failing on develop
    # at 1d1bdac4). The solve now holds the slices within the installed area
    # and what it adds, at Chen's LMTD; the report's exact LMTD is about
    # 1e-4 away (0.37 m2 on E1), hence the relative allowance.
    result = problem.design.retrofit(
        EXISTING, max_modifications=1, area_tolerance=0.05, area_addition_cost=8650.0
    )

    for design in result.frontier:
        added: dict[str, float] = {}
        for m in design.modifications:
            added[m.exchanger_id] = added.get(m.exchanger_id, 0.0) + m.added_area
        for e in design.network.exchangers:
            if e.exchanger_id in installed and e.segment_design_area is not None:
                usable = installed[e.exchanger_id] * 1.05 + added.get(
                    e.exchanger_id, 0.0
                )
                assert e.segment_design_area <= usable * (1.0 + 1e-3), e.exchanger_id


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_a_slice_shortfall_beyond_the_added_area_cap_rules_the_design_out():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))
    installed = {e["id"]: e["area"] for kind in EXISTING.values() for e in kind}

    # With no area to be added to existing units, a design that keeps E1 at
    # a duty its slices need more area for is not allowed (raised by the
    # review of #584).
    result = problem.design.retrofit(
        EXISTING,
        max_modifications=1,
        area_tolerance=0.05,
        area_addition_cost=8650.0,
        max_added_area_fraction=0.0,
    )

    for design in result.frontier:
        for m in design.modifications:
            if m.exchanger_id in installed:
                assert m.added_area <= 1e-6, m.exchanger_id


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_no_unit_pays_for_an_area_addition_its_slices_do_not_need():
    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))
    installed = {e["id"]: e["area"] for kind in EXISTING.values() for e in kind}

    # The solve holds each unit's slices within its area, at Chen's LMTD; the
    # report sizes them at the exact LMTD, about 1e-4 apart. Priced again
    # after the solve, that gap was an area addition: 0.37 m2 on E1, at the
    # 8,650 $ fixed cost of an addition.
    result = problem.design.retrofit(
        EXISTING, max_modifications=1, area_tolerance=0.05, area_addition_cost=8650.0
    )

    for design in result.frontier:
        needed = {
            e.exchanger_id: e.segment_design_area
            for e in design.network.exchangers
            if e.segment_design_area is not None
        }
        for m in design.modifications:
            if m.kind == "area_addition" and m.exchanger_id in needed:
                usable = installed[m.exchanger_id] * 1.05 * (1.0 + 1e-3)
                assert needed[m.exchanger_id] > usable, m.exchanger_id


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.performance
@_needs_live_solver
def test_a_segmented_retrofit_step_with_slice_areas_takes_under_a_minute():
    import time

    problem = PinchProblem(json.loads(CASE_JSON.read_text(encoding="utf-8")))

    # Sizing by slices in the solve first took 257 s here (two candidate
    # solves ran to Ipopt's 3,000 iterations); develop's lumped areas 10 s.
    start = time.perf_counter()
    problem.design.retrofit(
        EXISTING, max_modifications=1, area_tolerance=0.05, new_unit_cost=0.0
    )

    assert time.perf_counter() - start < 60.0
