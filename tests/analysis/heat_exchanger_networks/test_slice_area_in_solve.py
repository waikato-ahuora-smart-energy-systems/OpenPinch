"""The fixed-structure solve sizes a segmented exchanger by its slices
(review finding 2, decided 2026-12-01: exact slices in every goal).

The solve sized each exchanger as one lumped unit (mean film coefficients and
the Chen LMTD of its end approaches) and only the report cut it into slices,
so on a segmented stream the area it minimised was not the area it reported.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    slices as fs_slices,
)
from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    FixedStructureSpec,
    RecoveryMatch,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_transfer import (
    log_mean_temperature_difference as exact_lmtd,
)
from tests.support.scipy_nlp import scipy_fixed_structure_model


def _kinked_problem() -> PinchProblem:
    """H1 gives 100 kW from 200 to 150 C (CP 2), then 300 kW to 100 C (CP 6);
    C1 takes 400 kW from 60 to 160 C (CP 4). Counter-current, the ends both
    approach 40 K but the kink pinches at 15 K inside the exchanger."""
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 100.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 300.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 400.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )


def test_a_kinked_exchanger_is_sized_in_the_solve_by_its_slices():
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = scipy_fixed_structure_model()(
        name="slices",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
        # No heating: the match takes all 400 kW.
        max_hot_utility=0.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    result = model.recovery_results[0]
    assert result.periods[0].duty == pytest.approx(400.0, abs=0.5)
    # With U = 0.5 the slices need 400 / (0.5 * 25.49) = 31.4 m2; lumped,
    # 400 / (0.5 * 40) = 20 m2.
    solved_area = model.area_r[0].value[0]
    assert solved_area == pytest.approx(result.area, rel=0.01)


def test_a_rated_kinked_exchanger_carries_what_its_slices_fit_in_its_area():
    # Lumped, 25 m2 carried all 400 kW (20 m2 needed); by slices that duty
    # needs 31.4 m2, and 25 m2 carries about 380 kW.
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: 25.0},
        utility_areas={0: 1000.0, 1: 1000.0},
    )
    model = scipy_fixed_structure_model()(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="rating",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    match = model.recovery_results[0].periods[0]
    assert match.duty > 300.0
    # The solve sizes each slice at Chen's LMTD, the report at the exact one:
    # about 1e-4 apart here (25.0027 m2 reported at the cap).
    assert match.required_area <= 25.0 * (1.0 + 1e-3)


def test_a_kinked_exchanger_rated_at_its_design_area_carries_its_design_duty():
    # At 400 kW the slices are 100 kW from 40 to 15 K and 300 kW from 15 to
    # 40 K, U = 0.5: 31.39 m2 at the exact LMTD. The design point carries the
    # recorded slice area and temperatures, so the cap is calibrated to carry
    # the design duty; uncalibrated it carried 399.96 kW, and on CI's Linux a
    # designed condensing-stream network could not be rated at all.
    exact = 400.0 / (0.5 * exact_lmtd(40.0, 15.0))
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    point = (400.0, 40.0, 40.0, exact, 473.15, 373.15, 333.15, 433.15, 1.0, 1.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: exact},
        utility_areas={0: 1000.0, 1: 1000.0},
        recovery_design_points={0: {0: point}},
    )
    model = scipy_fixed_structure_model()(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="rating",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    assert model.recovery_results[0].periods[0].duty == pytest.approx(400.0, abs=0.01)


@pytest.mark.solver
def test_a_reverse_kinked_exchanger_rated_at_its_design_area_carries_its_duty():
    # H1 gives 300 kW from 200 to 150 C (CP 6), then 100 kW to 100 C (CP 2);
    # C1 takes all 400 kW from 80 to 180 C, so the match's duty is fixed.
    # The solver rounds the kink, which puts its slice area 3e-4 above the
    # same slices at Chen's LMTD: calibrated to the recorded slices alone,
    # the design area could not carry the design duty (as on CI's Linux for
    # a designed condensing-stream network); calibrated in the solver's own
    # geometry it carries it exactly. On Ipopt: the SciPy stand-in cannot
    # solve this rating at any area.
    from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
        FixedStructureModel,
    )

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 300.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 100.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 80.0,
                    "t_target": 180.0,
                    "heat_flow": 400.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    # Slices: 300 kW from 20 to 45 K, 100 kW from 45 to 20 K, U = 0.5.
    exact = 400.0 / (0.5 * exact_lmtd(20.0, 45.0))
    arrays = problem_to_solver_arrays(problem, 10.0)
    point = (400.0, 20.0, 20.0, exact, 473.15, 373.15, 353.15, 453.15, 1.0, 1.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: exact},
        utility_areas={0: 1000.0, 1: 1000.0},
        recovery_design_points={0: {0: point}},
    )
    model = FixedStructureModel(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="rating",
        default_approach=10.0,
        max_hot_utility=0.0,
    )

    try:
        model.optimise(print_output=False)
        assert model.mSuccess == 1
        duty = model.recovery_results[0].periods[0].duty
        assert duty == pytest.approx(400.0, abs=0.01)
    finally:
        model.cleanup()


def test_a_retrofitted_kinked_exchanger_adds_the_area_its_slices_need():
    # Lumped, 25 m2 carried all 400 kW with nothing added, where the slices
    # need 31.4 m2 (the shortfall #584 priced after the solve).
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: 25.0},
        utility_areas={0: 1000.0, 1: 1000.0},
        enlargeable_recovery=frozenset({0}),
    )
    model = scipy_fixed_structure_model()(
        name="retrofit",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="retrofit",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    result = model.recovery_results[0]
    match = result.periods[0]
    assert match.duty > 300.0
    # Chen's LMTD in the solve, the exact one in the report (as rating).
    assert match.required_area <= (25.0 + result.added_area) * (1.0 + 1e-3)


def test_a_small_kinked_exchanger_beside_a_large_stream_is_sized_by_its_slices():
    # The kinked match at a hundredth of its duty (4 kW), beside an unrelated
    # 50,000 kW stream. Smoothed over a share of the largest load (5 kW), its
    # overlaps were sized at 0.345 m2 against 0.314 m2 by its slices (raised
    # by the review of #585).
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 1.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 3.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 4.0,
                },
                {
                    "zone": "Site",
                    "name": "H2",
                    "t_supply": 300.0,
                    "t_target": 250.0,
                    "heat_flow": 50000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 350.0, "t_target": 349.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    hot = arrays.axis_maps["hot_process_streams"]
    h1 = next(i for name, i in hot.items() if name.endswith("H1"))
    h2 = next(i for name, i in hot.items() if name.endswith("H2"))
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=h1, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=h1, utility=0, after_stage=0),
            UtilityMatch(side="cold", stream=h2, utility=0, after_stage=0),
        ),
    )
    model = scipy_fixed_structure_model()(
        name="small",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    result = model.recovery_results[0]
    assert result.periods[0].duty == pytest.approx(4.0, abs=1e-3)
    assert model.area_r[0].value[0] == pytest.approx(result.area, rel=0.01)


def test_the_solvers_slice_area_is_rebuilt_from_a_solved_point():
    # A design point is calibrated against the solver's own slice area there,
    # whose rounded kinks put it a few tenths of a percent from the exact
    # slices'. Rebuilt from the duty and temperatures of a solved point, it
    # is the area the solve found.

    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = scipy_fixed_structure_model()(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )
    model.optimise()
    period = model.recovery_results[0].periods[0]
    point = (period.duty, *period.approach, period.required_area)
    point += (period.source_inlet, period.source_outlet)
    point += (period.sink_inlet, period.sink_outlet, None, None)

    rebuilt = fs_slices._design_slice_area(model, ("recovery", 0), 0, point)

    assert rebuilt == pytest.approx(model.area_r[0].value[0], rel=1e-5)


def test_a_slice_area_is_rebuilt_with_an_outlet_at_a_kink():
    # C1 takes 100 kW, so the match leaves H1 at its kink (150 C), where the
    # solver's rounded heat and the exact one part: rebuilt on the exact
    # inverse, the area was 1e-4 off the solver's (review of #585).

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 100.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 300.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 85.0,
                    "heat_flow": 100.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),),
    )
    model = scipy_fixed_structure_model()(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )
    model.optimise()
    period = model.recovery_results[0].periods[0]
    point = (period.duty, *period.approach, period.required_area)
    point += (period.source_inlet, period.source_outlet)
    point += (period.sink_inlet, period.sink_outlet, None, None)

    rebuilt = fs_slices._design_slice_area(model, ("recovery", 0), 0, point)

    assert rebuilt == pytest.approx(model.area_r[0].value[0], rel=1e-5)


@pytest.mark.solver
def test_a_split_streams_slice_area_is_rebuilt_without_recorded_splits():
    # H1 splits between C1 and C2 in one stage. A record need not carry the
    # split fractions; taken as 1 the rebuilt areas were 30 % off the
    # solver's. Each side's flow fraction follows from its recorded inlet
    # and outlet and the duty, as the solve's heat balance holds it. Solved
    # with Ipopt, so the areas compared are the production solver's.
    from pyomo.environ import value

    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 100.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 300.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 110.0,
                    "heat_flow": 200.0,
                },
                {
                    "zone": "Site",
                    "name": "C2",
                    "t_supply": 70.0,
                    "t_target": 120.0,
                    "heat_flow": 150.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    cold = arrays.axis_maps["cold_process_streams"]
    c1 = next(i for name, i in cold.items() if name.endswith("C1"))
    c2 = next(i for name, i in cold.items() if name.endswith("C2"))
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(
            RecoveryMatch(hot=0, cold=c1, stage=0),
            RecoveryMatch(hot=0, cold=c2, stage=0),
        ),
        utilities=(UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),),
    )
    model = fixed_structure.FixedStructureModel(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )

    try:
        model.optimise(print_output=False)
        assert model.mSuccess == 1
        for r in range(2):
            period = model.recovery_results[r].periods[0]
            point = (period.duty, *period.approach, period.required_area)
            point += (period.source_inlet, period.source_outlet)
            point += (period.sink_inlet, period.sink_outlet, None, None)

            rebuilt = fs_slices._design_slice_area(model, ("recovery", r), 0, point)

            assert rebuilt == pytest.approx(value(model.area_r[r]), rel=1e-5)
    finally:
        model.cleanup()


def test_a_heaters_slice_area_is_rebuilt_from_a_solved_point():
    # As for a recovery match: a heater on the kinked cold stream, from steam
    # at 200 C, whose temperature runs linearly in duty.

    arrays = problem_to_solver_arrays(_kinked_cold_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = scipy_fixed_structure_model()(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )
    model.optimise()
    period = model.utility_results[1].periods[0]
    point = (period.duty, *period.approach, period.required_area)
    point += (period.source_inlet, period.source_outlet)
    point += (period.sink_inlet, period.sink_outlet, None, None)

    rebuilt = fs_slices._design_slice_area(model, ("utility", 1), 0, point)

    assert rebuilt == pytest.approx(model.area_u[1].value[0], rel=1e-5)


@pytest.mark.solver
def test_a_segmented_utilitys_slice_area_is_rebuilt_from_a_solved_point():
    # As for a recovery match: a heater fed by hot oil in two segments, whose
    # flow scale follows from the duty and its outlet. On Ipopt: the SciPy
    # stand-in takes no step from this model's start.
    from pyomo.environ import value

    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 100.0,
                    "heat_flow": 100.0,
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 150.0,
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "segments": [
                        {
                            "t_supply": 250.0,
                            "t_target": 225.0,
                            "heat_flow": 50.0,
                            "htc": 2.0,
                        },
                        {
                            "t_supply": 225.0,
                            "t_target": 200.0,
                            "heat_flow": 100.0,
                            "htc": 1.0,
                        },
                    ],
                },
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = fixed_structure.FixedStructureModel(
        name="oil",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )

    try:
        model.optimise(print_output=False)
        assert model.mSuccess == 1
        period = model.utility_results[1].periods[0]
        point = (period.duty, *period.approach, period.required_area)
        point += (period.source_inlet, period.source_outlet)
        point += (period.sink_inlet, period.sink_outlet, None, None)

        rebuilt = fs_slices._design_slice_area(model, ("utility", 1), 0, point)

        assert rebuilt == pytest.approx(value(model.area_u[1]), rel=1e-5)
    finally:
        model.cleanup()


def _kinked_cold_problem() -> PinchProblem:
    """C1 takes 100 kW from 60 to 110 C (CP 2), then 300 kW to 160 C (CP 6);
    steam at 200 C."""
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 100.0,
                    "heat_flow": 100.0,
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "segments": [
                        {"t_supply": 60.0, "t_target": 110.0, "heat_flow": 100.0},
                        {"t_supply": 110.0, "t_target": 160.0, "heat_flow": 300.0},
                    ],
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 200.0, "t_target": 199.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )


def test_a_kinked_match_rated_at_its_design_area_stays_at_its_design_duty():
    # Designed at 380 kW: H1 gives 100 kW from 200 to 150 C and 280 kW on to
    # 103.33 C; C1 is heated from 60 to 155 C. Slices: 100 kW from 45 to
    # 20 K and 280 kW from 20 to 43.33 K, U = 0.5. The cap is calibrated in
    # the solver's own rounded geometry at the design point, so the design
    # area carries the design duty and no more: with a 1 % room for the
    # rounding, rating ran it at 380.8 kW (review of #585, decided
    # 2026-12-02: exact calibration).
    hot_out = 150.0 - 280.0 / 6.0
    exact = 100.0 / (0.5 * exact_lmtd(45.0, 20.0)) + 280.0 / (
        0.5 * exact_lmtd(20.0, hot_out - 60.0)
    )
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    point = (380.0, 45.0, hot_out - 60.0, exact)
    point += (473.15, hot_out + 273.15, 333.15, 428.15, 1.0, 1.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: exact},
        utility_areas={0: 1000.0, 1: 1000.0},
        recovery_design_points={0: {0: point}},
    )
    model = scipy_fixed_structure_model()(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="rating",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    assert model.recovery_results[0].periods[0].duty == pytest.approx(380.0, abs=0.01)


def test_a_rated_unit_reports_at_least_its_slice_area():
    # The design point records 25 m2 at 380 kW, where the exact slices need a
    # little more, so the rated slices can need more than installed. A
    # network's exchanger may not have less area than its slices: on CI's
    # Linux a rated condensing-stream network failed that check (review of
    # #585).
    hot_out = 150.0 - 280.0 / 6.0 + 273.15
    point = (380.0, 45.0, hot_out - 333.15, 25.0, 473.15, hot_out, 333.15, 428.15)
    point += (1.0, 1.0)
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: 25.0},
        utility_areas={0: 1000.0, 1: 1000.0},
        recovery_design_points={0: {0: point}},
    )
    model = scipy_fixed_structure_model()(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="rating",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    result = model.recovery_results[0]
    assert result.area >= result.periods[0].required_area - 1e-9


def test_a_retrofit_slice_caps_slope_in_installed_area_leaves_out_its_factor():
    # The calibrated cap is capacity >= factor * slices: one more m2 installed
    # moves it by the widening (and enhancement) alone, so the area value the
    # search ranks units by must not carry the factor (raised by the review
    # of #585; it recorded 0.519). A design point whose slices are recorded
    # at half their area gives a factor of about 0.5.
    exact = 400.0 / (0.5 * exact_lmtd(40.0, 15.0))
    point = (400.0, 40.0, 40.0, exact / 2.0, 473.15, 373.15, 333.15, 433.15)
    point += (1.0, 1.0)
    arrays = problem_to_solver_arrays(_kinked_problem(), 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
        recovery_areas={0: 25.0},
        utility_areas={0: 1000.0, 1: 1000.0},
        recovery_design_points={0: {0: point}},
        area_tolerance=0.05,
    )
    model = scipy_fixed_structure_model()(
        name="retrofit",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="retrofit",
        default_approach=10.0,
    )

    ((_constraint, slope, thetas, _mean),) = model.area_caps[("recovery", 0)]

    assert thetas is None
    assert slope == pytest.approx(1.05)


def test_a_heater_on_a_kinked_stream_is_sized_in_the_solve_by_its_slices():
    # C1 takes 100 kW from 60 to 110 C (CP 2), then 300 kW to 160 C (CP 6),
    # all from steam at 200 C: the ends approach 40 and 140 K, the kink 90 K.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 100.0,
                    "heat_flow": 100.0,
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "segments": [
                        {"t_supply": 60.0, "t_target": 110.0, "heat_flow": 100.0},
                        {"t_supply": 110.0, "t_target": 160.0, "heat_flow": 300.0},
                    ],
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 200.0, "t_target": 199.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = scipy_fixed_structure_model()(
        name="heater",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    heater = model.utility_results[1]
    assert heater.periods[0].duty == pytest.approx(400.0, abs=0.5)
    # With U = 0.5 the slices need 11.5 m2; lumped (Chen LMTD of 40 and
    # 140 K), 10.0 m2.
    assert model.area_u[1].value[0] == pytest.approx(heater.area, rel=0.01)


@pytest.mark.solver
def test_a_segmented_utility_is_sized_in_the_solve_by_its_slices():
    # Hot oil gives its first 50 kW from 250 to 225 C at a film coefficient
    # of 2, the next 100 kW to 200 C at 1; C1 takes 150 kW from 60 to 160 C.
    # Lumped, the solve sized the heater at the oil's mean coefficient (2.04
    # m2 against 1.75 by slices). On Ipopt: the SciPy stand-in takes no step
    # from this model's start.
    from pyomo.environ import value

    from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
        FixedStructureModel,
    )

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 100.0,
                    "heat_flow": 100.0,
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 150.0,
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "segments": [
                        {
                            "t_supply": 250.0,
                            "t_target": 225.0,
                            "heat_flow": 50.0,
                            "htc": 2.0,
                        },
                        {
                            "t_supply": 225.0,
                            "t_target": 200.0,
                            "heat_flow": 100.0,
                            "htc": 1.0,
                        },
                    ],
                },
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(),
        utilities=(
            UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
        ),
    )
    model = FixedStructureModel(
        name="oil",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )

    try:
        model.optimise(print_output=False)
        assert model.mSuccess == 1
        heater = model.utility_results[1]
        assert heater.periods[0].duty == pytest.approx(150.0, abs=0.5)
        assert value(model.area_u[1]) == pytest.approx(heater.area, rel=0.01)
    finally:
        model.cleanup()


@pytest.mark.solver
def test_a_network_designed_on_cut_streams_is_rated_at_its_own_areas():
    # Two hot and two cold streams, each one straight line entered in two
    # segments. The design recovers 1,121.9 kW; its rating was refused as
    # infeasible, after Ipopt's other starts too (review of 2026-12-25,
    # V-40, the checker's seed 214).
    def stream(name, htc, *ends, duty):
        parts = zip(ends[:-1], ends[1:])
        return {
            "zone": "Site",
            "name": name,
            "segments": [
                {
                    "t_supply": start,
                    "t_target": end,
                    "heat_flow": duty,
                    "htc": htc,
                    "dt_cont": 5.0,
                }
                for start, end in parts
            ],
        }

    def utility(name, side, supply, target, price, htc):
        return {
            "name": name,
            "type": side,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
            "htc": htc,
        }

    problem = PinchProblem(
        {
            "streams": [
                stream("H1", 0.5, 143.3, 102.1, 60.9, duty=1154.0),
                stream("H2", 0.5, 194.1, 145.25, 96.4, duty=517.9),
                stream("C1", 0.5, 72.9, 116.9, 160.9, duty=212.3),
                stream("C2", 2.0, 77.7, 119.7, 161.7, duty=348.7),
            ],
            "utilities": [
                utility("ST", "Hot", 260.0, 259.9, 40.0, 5.0),
                utility("CW", "Cold", 20.0, 25.0, 5.0, 1.0),
            ],
            "options": {
                "HENS_DT_CONT_MULTIPLIERS": [0.75],
                "HENS_MAX_PARALLEL": 1,
            },
        }
    )
    designed = problem.design.pinch_design().selected_network

    rated = problem.design.optimise_duties(
        designed, objective="rating"
    ).selected_network

    def recovered(network):
        return sum(
            state.duty
            for exchanger in network.exchangers
            if exchanger.kind.value == "recovery"
            for state in exchanger.period_states
        )

    assert recovered(designed) == pytest.approx(1121.9, abs=1.0)
    assert recovered(rated) == pytest.approx(recovered(designed), rel=1e-3)
