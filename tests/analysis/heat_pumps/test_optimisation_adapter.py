"""Behavioural tests for the HPR-to-optimisation boundary."""

from __future__ import annotations

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
from OpenPinch.analysis.heat_pumps.common.bundles import (
    INFEASIBLE_HEAT_PUMP_REASON,
    INFEASIBLE_REFRIGERATION_REASON,
    HPRBackendResult,
    HPRThermoArtifacts,
)
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain import progress
from OpenPinch.domain.enums import BB_Minimiser, HeatPumpAndRefrigerationCycle
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.value import Value
from OpenPinch.optimisation.errors import NoOptimisationCandidatesError
from OpenPinch.optimisation.models import (
    OptimisationCandidate,
    OptimisationMethod,
    OptimisationResult,
)

from .helpers import _base_args


def _result(
    objective: float,
    *,
    success: bool = True,
) -> HPRBackendResult:
    return HPRBackendResult(
        obj=objective,
        utility_tot=objective,
        w_net=objective,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        success=success,
        artifacts=HPRThermoArtifacts(hpr_streams=StreamCollection()),
    )


def _quadratic_hpr_objective(point, _args, debug=False) -> HPRBackendResult:
    objective = float((point[0] - 0.25) ** 2)
    return _result(objective)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (None, ()),
        ([], ()),
        (1.5, ((1.5,),)),
        ([1.0, 2.0], ((1.0, 2.0),)),
        (np.array([[1.0], [2.0]]), ((1.0,), (2.0,))),
    ],
)
def test_initial_points_are_normalised_without_mutable_shape_state(values, expected):
    assert adapter.normalise_initial_points(values) == expected


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, OptimisationMethod.DUAL_ANNEALING),
        ("dual_annealing", OptimisationMethod.DUAL_ANNEALING),
        ("cmaes", OptimisationMethod.CMA_ES),
        ("bo", OptimisationMethod.BAYESIAN),
        ("rbf_surrogate", OptimisationMethod.RBF),
        (OptimisationMethod.RBF, OptimisationMethod.RBF),
        (BB_Minimiser.DA, OptimisationMethod.DUAL_ANNEALING),
        (BB_Minimiser.CMAES, OptimisationMethod.CMA_ES),
        (BB_Minimiser.BO, OptimisationMethod.BAYESIAN),
        (BB_Minimiser.RBF, OptimisationMethod.RBF),
    ],
)
def test_exact_configured_backend_identifiers_resolve_to_package_methods(
    configured, expected
):
    assert adapter._resolve_hpr_optimisation_method(configured) is expected


@pytest.mark.parametrize(
    "configured",
    ["rbf", "dual-annealing", "DUAL_ANNEALING", " dual_annealing", "bo "],
)
def test_noncanonical_backend_identifiers_are_rejected(configured):
    with pytest.raises(ValueError, match="Unsupported optimiser identifier"):
        adapter._resolve_hpr_optimisation_method(configured)


@pytest.mark.parametrize("configured", [1, 1.5, object()])
def test_non_string_backend_identifiers_are_rejected(configured):
    with pytest.raises(TypeError, match="must be a string or enum value"):
        adapter._resolve_hpr_optimisation_method(configured)


def test_legacy_hpr_method_normaliser_is_absent():
    assert not hasattr(adapter, "normalise_hpr_method")
    assert "normalise_hpr_method" not in adapter.__all__


def test_adapter_executes_reusable_optimiser_without_legacy_wrapper():
    candidates = adapter.run_hpr_candidate_search(
        objective=_quadratic_hpr_objective,
        initial_points=np.array([0.75]),
        bounds=[(0.0, 1.0)],
        args=_base_args(max_multi_start=1, bb_minimiser="dual_annealing"),
    )

    assert candidates
    assert candidates[0].objective < 1e-8
    assert candidates[0].point[0] == pytest.approx(0.25, abs=1e-4)


def test_explicit_failed_backend_result_becomes_finite_search_penalty():
    observed = {}

    def fake_run(problem, *, method, options):
        observed["objective"] = problem.objective(
            np.array([0.5]),
            *problem.args,
        )
        return OptimisationResult(
            method=method,
            candidates=(
                OptimisationCandidate(
                    objective=observed["objective"],
                    point=(0.5,),
                ),
            ),
        )

    candidates = adapter.run_hpr_candidate_search(
        objective=lambda _x, _args, debug=False: HPRBackendResult.failure(),
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_base_args(),
        optimiser=fake_run,
    )

    assert observed["objective"] == pytest.approx(1e30)
    assert candidates[0].objective == pytest.approx(1e30)


_NOT_SWEPT = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value


def _two_basin_hpr_objective(point, _args, debug=False) -> HPRBackendResult:
    """A shallow basin at 0.2 and a deeper one at 0.7, with a rise between:
    a heat pump level between two kinks of a composite curve."""
    x = float(point[0])
    return _result(min((x - 0.2) ** 2 + 0.05, (x - 0.7) ** 2))


def _stops_in_the_shallow_basin(*_args, **_kwargs):
    return OptimisationResult(
        method=OptimisationMethod.RBF,
        candidates=(OptimisationCandidate(objective=0.05, point=(0.2,)),),
    )


def test_a_carnot_search_sweeps_its_best_point_out_of_a_shallow_basin():
    # On the basic pinch case a cascade Carnot target stopped at 231.4 kW of
    # work at one search seed and 217.0 kW at the next: the first was a
    # basin 0.3 % deep, one condenser level short of the optimum.
    candidates = adapter.run_hpr_candidate_search(
        objective=_two_basin_hpr_objective,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=_stops_in_the_shallow_basin,
    )

    assert candidates[0].point == pytest.approx((0.7,), abs=1e-6)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-9)


def test_a_carnot_search_of_one_run_is_swept_too():
    # Changed in review row R1.1 (finding 1): a search of one run was not
    # swept, to keep it quick, and the heat pump guide's one-run Carnot call
    # on basic_pinch then stopped on the machine off and raised, where a
    # sweep finds the paying design. A sweep's evaluations stay within the
    # search budget, which still bounds a quick target.
    candidates = adapter.run_hpr_candidate_search(
        objective=_two_basin_hpr_objective,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate", max_multi_start=1),
        optimiser=_stops_in_the_shallow_basin,
    )

    assert candidates[0].point == pytest.approx((0.7,), abs=1e-6)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-9)


def test_a_carnot_search_sweeps_again_from_each_polished_point(monkeypatch):
    # On the real objective a better condenser level pays only once the
    # evaporator levels have moved with it. A sweep moves one variable; the
    # polish that follows moves them together, and the next sweep pass
    # starts from where the polish ended, not from where the last one did.
    from types import SimpleNamespace

    starts = []

    def sweep(objective, point, bounds, **_options):
        starts.append(tuple(point))
        reached = (0.5,) if len(starts) == 1 else tuple(point)
        return reached, objective(reached)

    def polish(objective, point, **_options):
        return SimpleNamespace(x=np.array([0.6]), fun=objective((0.6,)))

    monkeypatch.setattr(adapter, "sweep_coordinates", sweep)
    monkeypatch.setattr(adapter, "minimize", polish)

    def stops_at_one_fifth(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.8, point=(0.2,)),),
        )

    adapter.run_hpr_candidate_search(
        objective=lambda x, _args, debug=False: _result(1.0 - float(x[0])),
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_at_one_fifth,
    )

    assert starts == [(0.2,), (0.6,)]


def test_a_carnot_search_descends_again_from_its_revived_best_point():
    # A design with an idle level is flat in that level's temperature and in
    # its duty alike, so neither a sweep nor a polish brings the level back:
    # the deeper basin needs both moved at once. The search descends again
    # from the point its revival hook gives, and keeps what is better.
    def joint_basin(point, _args, debug=False) -> HPRBackendResult:
        x, y = (float(value) for value in point)
        if x > 0.8 and y > 0.8:
            return _result((x - 0.9) ** 2 + (y - 0.9) ** 2)
        return _result(0.05)

    def stops_on_the_plateau(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.05, point=(0.2, 0.2)),),
        )

    def revive(point, _args, _objective):
        return None if min(point) > 0.8 else (0.85, 0.85)

    candidates = adapter.run_hpr_candidate_search(
        objective=joint_basin,
        initial_points=None,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_on_the_plateau,
        revive=revive,
    )

    assert candidates[0].point == pytest.approx((0.9, 0.9), abs=1e-4)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-8)


def test_a_carnot_search_descends_from_the_best_of_several_revived_points():
    # Idle levels can be revived at each corner of their profiles: the
    # search ranks the points its revival hook gives and descends from the
    # best one.
    def joint_basin(point, _args, debug=False) -> HPRBackendResult:
        x, y = (float(value) for value in point)
        if x > 0.8 and y > 0.8:
            return _result((x - 0.9) ** 2 + (y - 0.9) ** 2)
        return _result(0.05)

    def stops_on_the_plateau(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.05, point=(0.2, 0.2)),),
        )

    def revive(point, _args, _objective):
        return [] if min(point) > 0.8 else [(0.1, 0.1), (0.85, 0.85)]

    candidates = adapter.run_hpr_candidate_search(
        objective=joint_basin,
        initial_points=None,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_on_the_plateau,
        revive=revive,
    )

    assert candidates[0].point == pytest.approx((0.9, 0.9), abs=1e-4)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-8)


def test_a_carnot_search_revives_with_each_of_its_revival_hooks_in_turn():
    # Idle levels are revived where they were placed and at the corners of
    # their profiles: each hook is tried, in turn, once the one before it
    # finds nothing better.
    def joint_basin(point, _args, debug=False) -> HPRBackendResult:
        x, y = (float(value) for value in point)
        if x > 0.8 and y > 0.8:
            return _result((x - 0.9) ** 2 + (y - 0.9) ** 2)
        return _result(0.05)

    def stops_on_the_plateau(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.05, point=(0.2, 0.2)),),
        )

    def finds_nothing(_point, _args, _objective):
        return None

    def revive(point, _args, _objective):
        return None if min(point) > 0.8 else (0.85, 0.85)

    candidates = adapter.run_hpr_candidate_search(
        objective=joint_basin,
        initial_points=None,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_on_the_plateau,
        revive=(finds_nothing, revive),
    )

    assert candidates[0].point == pytest.approx((0.9, 0.9), abs=1e-4)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-8)


def test_a_carnot_search_refines_its_best_point_in_other_coordinates():
    # A refrigerator's condenser split reaches its sink duty only in a
    # narrow window: the search descends again in coordinates that widen it
    # (``refine``), with its own sweep and polish, and keeps what is better.
    def joint_basin(point, _args, debug=False) -> HPRBackendResult:
        x, y = (float(value) for value in point)
        if x > 0.8 and y > 0.8:
            return _result((x - 0.9) ** 2 + (y - 0.9) ** 2)
        return _result(0.05)

    def stops_on_the_plateau(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.05, point=(0.2, 0.2)),),
        )

    def refine(point, value, _args, objective, descend):
        # Along the diagonal both coordinates move at once.
        def diagonal(u):
            return objective((u[0], u[0]))

        reached, reached_value = descend(diagonal, (point[0], point[0]))
        return (reached[0], reached[0]), reached_value

    candidates = adapter.run_hpr_candidate_search(
        objective=joint_basin,
        initial_points=None,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_on_the_plateau,
        refine=refine,
    )

    assert candidates[0].point == pytest.approx((0.9, 0.9), abs=1e-4)
    assert candidates[0].objective == pytest.approx(0.0, abs=1e-8)


def test_a_carnot_search_refines_after_each_of_its_revival_hooks():
    # Refined only after both revivals, one crude_preheat_train refrigeration
    # seed ended 0.8 % worse than with the first revival alone: the refine
    # started elsewhere. Refined after each hook, the search first takes the
    # steps it took with one hook, and later steps only keep what is better.
    events = []

    def stops_at_one_fifth(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.2, point=(0.2,)),),
        )

    def hook(name):
        def revive(_point, _args, _objective):
            events.append(name)
            return None

        return revive

    def refine(point, value, _args, _objective, _descend):
        events.append("refine")
        return tuple(point), value

    adapter.run_hpr_candidate_search(
        objective=lambda x, _args, debug=False: _result(float(x[0])),
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_at_one_fifth,
        revive=(hook("first"), hook("second")),
        refine=refine,
    )

    assert events == ["first", "refine", "second", "refine"]


def test_a_carnot_search_follows_a_kinked_valley_to_its_least():
    # On basic_pinch the levels sit where a profile corner and the minimum
    # stage lift meet: a kinked valley no coordinate sweep or SLSQP polish
    # follows, so one seed stopped 0.6 % short. A Nelder-Mead polish from the
    # best point moves along it.
    def valley(point, _args, debug=False) -> HPRBackendResult:
        x, y = (float(value) for value in point)
        return _result(abs(x - y) + 0.1 * abs(x + y - 1.0))

    def stops_in_the_valley(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.06, point=(0.2, 0.2)),),
        )

    candidates = adapter.run_hpr_candidate_search(
        objective=valley,
        initial_points=None,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=stops_in_the_valley,
    )

    assert candidates[0].objective < 1e-4


def test_a_search_runs_first_from_its_best_warm_start():
    # A one-run search runs from one warm start only. A Carnot heat pump on
    # basic_pinch has two (the condensers at their most duty with the
    # evaporators at the bottom of the source, and with them where the
    # source holds that duty); from the first it fell onto the machine off,
    # from the second it designs (review finding 1).
    seen = []

    def records_its_start(problem, **_kwargs):
        seen.append(tuple(problem.initial_points[0]))
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=1.0, point=(0.9,)),),
        )

    adapter.run_hpr_candidate_search(
        objective=lambda point, _args, debug=False: _result(float(point[0])),
        initial_points=[(0.9,), (0.1,)],
        bounds=[(0.0, 1.0)],
        args=_base_args(
            hpr_type="Cascade vapour compression cycles",
            bb_minimiser="rbf_surrogate",
            max_multi_start=1,
        ),
        optimiser=records_its_start,
    )

    assert seen == [(0.1,)]


def test_a_carnot_search_reports_its_sweep_as_one_step():
    # A sweep tries a hundred values per coordinate: reported as a step of
    # its own, not as a run of the search repeated at every value.
    events = []
    with progress.reporting(events.append, min_interval=0):
        adapter.run_hpr_candidate_search(
            objective=_two_basin_hpr_objective,
            initial_points=None,
            bounds=[(0.0, 1.0)],
            args=_base_args(bb_minimiser="rbf_surrogate"),
            optimiser=_stops_in_the_shallow_basin,
        )

    steps = [(event.stage, event.done, event.total, event.unit) for event in events]
    assert steps[-2:] == [("sweep", 0, 1, "sweeps"), ("sweep", 1, 1, "sweeps")]
    assert events[-1].best_objective == pytest.approx(0.0, abs=1e-9)


def test_warm_start_is_ranked_with_backend_candidates():
    def optimiser(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=0.8, point=(0.8,)),),
        )

    candidates = adapter.run_hpr_candidate_search(
        objective=lambda x, _args, debug=False: _result(float(x[0])),
        initial_points=np.array([0.2]),
        bounds=[(0.0, 1.0)],
        args=_base_args(bb_minimiser="rbf_surrogate"),
        optimiser=optimiser,
    )

    by_point = {candidate.point: candidate.objective for candidate in candidates}
    assert by_point[(0.2,)] == pytest.approx(0.2)
    assert by_point[(0.8,)] == pytest.approx(0.8)
    assert candidates == tuple(sorted(candidates))
    # Serial polishing may improve the result; neither original point is lost.
    assert candidates[0].objective <= 0.2


def test_no_backend_candidate_uses_valid_warm_start():
    def no_candidates(*_args, **_kwargs):
        raise NoOptimisationCandidatesError("none")

    candidates = adapter.run_hpr_candidate_search(
        objective=lambda x, _args, debug=False: _result(float(x[0])),
        initial_points=np.array([0.3]),
        bounds=[(0.0, 1.0)],
        # A vapour compression search: a Carnot search also sweeps its best
        # point, which would add the points the sweep tries.
        args=_base_args(hpr_type=_NOT_SWEPT),
        optimiser=no_candidates,
    )

    assert candidates == (OptimisationCandidate(objective=0.3, point=(0.3,)),)


def test_unexpected_optimiser_error_propagates_even_with_warm_start():
    def broken_optimizer(*_args, **_kwargs):
        raise RuntimeError("optimizer exploded")

    with pytest.raises(RuntimeError, match="optimizer exploded"):
        adapter.run_hpr_candidate_search(
            objective=lambda x, _args, debug=False: _result(float(x[0])),
            initial_points=np.array([0.3]),
            bounds=[(0.0, 1.0)],
            args=_base_args(),
            optimiser=broken_optimizer,
        )


def test_unexpected_objective_error_propagates_through_adapter():
    def evaluate_once(problem, *, method, options):
        problem.objective(np.array([0.5]), *problem.args)
        raise AssertionError("unreachable")

    with pytest.raises(RuntimeError, match="thermodynamic failure"):
        adapter.run_hpr_candidate_search(
            objective=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("thermodynamic failure")
            ),
            initial_points=None,
            bounds=[(0.0, 1.0)],
            args=_base_args(),
            optimiser=evaluate_once,
        )


def test_fallback_shared_objective_is_weighted_when_costs_are_absent():
    weighted, objective = adapter.aggregate_hpr_period_results(
        {
            "p0": _result(10.0),
            "p1": _result(20.0),
        },
        [1.0, 3.0],
    )

    assert objective == pytest.approx(17.5)
    assert weighted.obj == pytest.approx(17.5)


def test_a_per_kw_shared_objective_is_the_years_cost_over_its_duty():
    # Decided 2026-12-14: the year is the sum of each period's cost, not an
    # average of its per-kW ratios, which let a 10 kW period's kilowatts count
    # ten times a 100 kW period's. (10 x 100 + 20 x 10) / (100 + 10).
    weighted, objective = adapter.aggregate_hpr_period_results(
        {"p0": _result(10.0), "p1": _result(20.0)},
        [1.0, 1.0],
        idle_weight=2.0,
        duties=[100.0, 10.0],
    )

    assert objective == pytest.approx(1200.0 / 110.0)
    assert weighted.obj == pytest.approx(1200.0 / 110.0)


def test_shared_objective_includes_peak_utility_capital():
    def costed(operating, capital, utility_capital):
        return _result(0.0).with_updates(
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_capital_cost=Value(10.0 * capital, "$"),
            hpr_annualized_capital_cost=Value(capital, "$/y"),
            hpr_utility_annualized_capital_cost=Value(utility_capital, "$/y"),
            hpr_total_annualized_cost=Value(
                operating + capital + utility_capital, "$/y"
            ),
        )

    weighted, objective = adapter.aggregate_hpr_period_results(
        {"base": costed(100.0, 50.0, 30.0), "peak": costed(300.0, 50.0, 80.0)},
        [3.0, 1.0],
    )

    # Operating cost is weighted; capital, utility capital included, is
    # sized for the peak period.
    assert weighted.hpr_utility_annualized_capital_cost.value == pytest.approx(80.0)
    assert objective == pytest.approx(150.0 + 50.0 + 80.0)
    assert weighted.hpr_total_annualized_cost.value == pytest.approx(objective)


def test_shared_objective_sizes_each_utility_for_its_own_peak():
    def costed(operating, hot_capital, refrigeration_capital):
        return _result(0.0).with_updates(
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_capital_cost=Value(500.0, "$"),
            hpr_annualized_capital_cost=Value(50.0, "$/y"),
            hpr_hot_utility_annualized_capital_cost=Value(hot_capital, "$/y"),
            hpr_refrigeration_annualized_capital_cost=Value(
                refrigeration_capital, "$/y"
            ),
            hpr_utility_annualized_capital_cost=Value(
                hot_capital + refrigeration_capital, "$/y"
            ),
        )

    # Hot-utility demand peaks in winter and refrigeration in summer; both
    # plants must be sized for their own peak, not for the larger period total.
    weighted, objective = adapter.aggregate_hpr_period_results(
        {"winter": costed(100.0, 70.0, 10.0), "summer": costed(100.0, 20.0, 50.0)},
        [1.0, 1.0],
    )

    assert weighted.hpr_hot_utility_annualized_capital_cost.value == pytest.approx(70.0)
    assert weighted.hpr_refrigeration_annualized_capital_cost.value == (
        pytest.approx(50.0)
    )
    assert weighted.hpr_utility_annualized_capital_cost.value == pytest.approx(120.0)
    assert objective == pytest.approx(100.0 + 50.0 + 120.0)
    assert weighted.hpr_total_annualized_cost.value == pytest.approx(objective)


def test_shared_objective_sizes_each_machine_for_its_own_peak():
    def costed(machine_capital, machine_annualized):
        return _result(0.0).with_updates(
            hpr_operating_cost=Value(100.0, "$/y"),
            hpr_capital_cost=Value(sum(machine_capital), "$"),
            hpr_annualized_capital_cost=Value(sum(machine_annualized), "$/y"),
            hpr_machine_capital_costs=machine_capital,
            hpr_machine_annualized_capital_costs=machine_annualized,
        )

    # Parallel machine A peaks in winter and machine B in summer.
    weighted, objective = adapter.aggregate_hpr_period_results(
        {
            "winter": costed((100.0, 10.0), (10.0, 1.0)),
            "summer": costed((10.0, 100.0), (1.0, 10.0)),
        },
        [1.0, 1.0],
    )

    assert weighted.hpr_machine_capital_costs == (100.0, 100.0)
    assert weighted.hpr_capital_cost.value == pytest.approx(200.0)
    assert weighted.hpr_annualized_capital_cost.value == pytest.approx(20.0)
    assert objective == pytest.approx(100.0 + 20.0)


def test_accounting_applies_refrigeration_penalty_and_scalar_objective():
    external_heat, external_cold, penalty, objective = adapter.build_hpr_accounting(
        work=10.0,
        Q_ext_heat=0.0,
        Q_ext_cold=5.0,
        args=_base_args(
            is_heat_pumping=False,
            heat_to_power_ratio=0.0,
            refrigeration_to_power_ratio=0.0,
            cooling_water_to_power_ratio=0.0,
            eta_penalty=0.0,
            rho_penalty=2.0,
        ),
        penalise_external_cold_when_refrigerating=True,
    )

    assert external_heat == pytest.approx(0.0)
    assert external_cold == pytest.approx(5.0)
    # rho * (r + r^2) with r = 5 / 200, priced at 200 kW x max(ratio, 1).
    r = 5.0 / 200.0
    assert penalty == pytest.approx(2.0 * (r + r**2) * 200.0)
    assert objective == pytest.approx((10.0 + penalty) / 200.0)
    assert adapter.calc_hpr_obj(
        10.0,
        5.0,
        0.0,
        100.0,
        heat_to_power_ratio=2.0,
        penalty=1.0,
    ) == pytest.approx(0.21)


def test_result_translation_attaches_ambient_streams_and_validates_output():
    result = adapter.solve_hpr_placement(
        f_obj=lambda x, _args, debug=False: _result(float(x[0])),
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_base_args(),
        candidate_search=lambda **_kwargs: (
            OptimisationCandidate(objective=0.2, point=(0.2,)),
        ),
    )
    output = adapter.translate_hpr_output(result)

    assert result.success is True
    assert isinstance(result.amb_streams, StreamCollection)
    assert output.obj == pytest.approx(0.2)
    assert output.success is True


def test_the_output_carries_each_machines_internal_capital():
    # The solver attaches the ambient streams; none here.
    result = _result(0.2).with_updates(
        amb_streams=StreamCollection(), hpr_machine_internal_capital_costs=(5.0,)
    )

    output = adapter.translate_hpr_output(result)

    assert output.hpr_machine_internal_capital_costs == (5.0,)


def test_solver_resolves_only_the_best_ranked_candidate():
    def candidate_search(**_kwargs):
        return (
            OptimisationCandidate(objective=0.2, point=(0.2,)),
            OptimisationCandidate(objective=0.8, point=(0.8,)),
        )

    calls = []

    def objective(point, _args, debug=False):
        calls.append(float(point[0]))
        return _result(float(point[0]))

    result = adapter.solve_hpr_placement(
        f_obj=objective,
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_base_args(),
        candidate_search=candidate_search,
    )

    assert result.obj == pytest.approx(0.2)
    assert calls == [0.2]


def _zero_duty_result() -> HPRBackendResult:
    return HPRBackendResult.failure(reason=adapter.ZERO_USEFUL_DUTY_REASON)


def _solve_ranked(objectives_by_point):
    ranked = tuple(
        OptimisationCandidate(objective=rank, point=(point,))
        for rank, point in enumerate(objectives_by_point)
    )
    calls = []

    def objective(point, _args, debug=False):
        calls.append(float(point[0]))
        return objectives_by_point[float(point[0])]()

    def solve():
        return adapter.solve_hpr_placement(
            f_obj=objective,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=_base_args(),
            candidate_search=lambda **_kwargs: ranked,
        )

    return solve, calls


def test_no_beneficial_heat_pump_when_the_best_valid_design_has_zero_duty():
    solve, calls = _solve_ranked(
        {
            0.1: lambda: _result(0.1, success=False),
            0.2: _zero_duty_result,
            0.3: lambda: _result(0.3),
        }
    )

    with pytest.raises(
        adapter.HPRTargetingError, match="no heat pump design"
    ) as caught:
        solve()

    diagnostics = caught.value.diagnostics
    assert (
        adapter.HPRFailureCategory.NO_BENEFICIAL_HEAT_PUMP
        in diagnostics.category_counts
    )
    last = diagnostics.representative_failures[-1]
    assert last.reason_code == "candidate.no_beneficial_heat_pump"
    # The infeasible design is skipped; the worse heat pump is never returned.
    assert calls == [0.1, 0.2]


def test_heat_pump_ranked_above_zero_duty_is_returned():
    solve, _ = _solve_ranked({0.1: lambda: _result(0.1), 0.2: _zero_duty_result})

    assert solve().obj == pytest.approx(0.1)


def test_search_reports_warm_starts_then_multistart_runs_with_the_best_objective():
    def optimiser(problem, *, method, options):
        for x in (0.9, 0.5 - 0.1 * options.seed):
            problem.objective(np.array([x]), *problem.args)
        raise NoOptimisationCandidatesError("none")

    events = []
    with progress.reporting(events.append, min_interval=0):
        adapter.run_hpr_candidate_search(
            objective=lambda x, _args, debug=False: _result(float(x[0])),
            initial_points=np.array([0.7]),
            bounds=[(0.0, 1.0)],
            # Not a Carnot search, whose sweep reports after the runs.
            args=_base_args(max_multi_start=2, hpr_type=_NOT_SWEPT),
            optimiser=optimiser,
        )

    assert [(event.stage, event.done, event.total, event.unit) for event in events] == [
        ("warm_starts", 1, 1, "starts"),
        ("search", 0, 2, "runs"),
        ("search", 0, 2, "runs"),
        ("search", 0, 2, "runs"),
        ("search", 1, 2, "runs"),
        ("search", 1, 2, "runs"),
        ("search", 1, 2, "runs"),
        ("search", 2, 2, "runs"),
    ]
    assert [event.best_objective for event in events] == pytest.approx(
        [0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 0.4, 0.4]
    )
    assert {event.analysis for event in events} == {"hpr_targeting"}
    assert events[-1].message.endswith("4 evaluations")


def test_candidate_checks_report_candidates_checked_of_ranked_candidates():
    solve, _ = _solve_ranked(
        {
            0.1: lambda: _result(0.1, success=False),
            0.2: lambda: _result(0.2),
            0.3: lambda: _result(0.3),
        }
    )
    events = []

    with progress.reporting(events.append, min_interval=0):
        solve()

    assert [
        (event.stage, event.done, event.total, event.best_objective) for event in events
    ] == [("candidates", 1, 3, None), ("candidates", 2, 3, 0.2)]


def test_a_refrigerator_still_carrying_a_penalty_is_not_a_target():
    args = _base_args(
        is_heat_pumping=False,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
    )

    def penalised(point, _args, debug=False):
        return _result(100.0).with_updates(feasibility_penalty=1.0)

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=penalised,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=100.0, point=(0.5,)),
            ),
        )

    assert any(
        failure.summary == INFEASIBLE_REFRIGERATION_REASON
        for failure in raised.value.diagnostics.representative_failures
    )


def test_a_heat_pump_still_carrying_a_penalty_gives_way_to_the_next_candidate():
    args = _base_args(hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value)
    results = {
        0.1: _result(100.0).with_updates(feasibility_penalty=1.0),
        0.2: _result(120.0),
    }

    result = adapter.solve_hpr_placement(
        f_obj=lambda point, _args, debug=False: results[float(point[0])],
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=args,
        candidate_search=lambda **_kwargs: (
            OptimisationCandidate(objective=100.0, point=(0.1,)),
            OptimisationCandidate(objective=120.0, point=(0.2,)),
        ),
    )

    assert result.obj == pytest.approx(120.0)


def test_a_heat_pump_still_carrying_a_penalty_is_not_a_target():
    args = _base_args(hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value)

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
                feasibility_penalty=1.0
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=100.0, point=(0.5,)),
            ),
        )

    assert any(
        failure.summary == INFEASIBLE_HEAT_PUMP_REASON
        for failure in raised.value.diagnostics.representative_failures
    )


def test_a_carnot_heat_pump_screen_keeps_its_penalised_design():
    # A Carnot design only seeds or screens; its objective is not a cost.
    result = adapter.solve_hpr_placement(
        f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
            feasibility_penalty=1.0
        ),
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_base_args(),
        candidate_search=lambda **_kwargs: (
            OptimisationCandidate(objective=100.0, point=(0.5,)),
        ),
    )

    # Kept as the target; its reported objective leaves out the penalty, 1 kW
    # over the 200 kW target (review finding 75, G-HPC-16).
    assert result.success is True
    assert result.obj == pytest.approx(100.0 - 1.0 / 200.0)


def test_a_carnot_design_that_serves_no_duty_is_not_a_target():
    # A Carnot heat pump with no source (a threshold problem with ambient
    # air off) came back as a successful target of 0 kW; the vapour
    # compression target of the same case raises.
    def idle(point, _args, debug=False):
        return _result(0.5).with_updates(
            Q_cond=np.array([0.0, 0.0]), Q_evap=np.array([0.0, 0.0])
        )

    with pytest.raises(HPRTargetingError, match="improves on the baseline"):
        adapter.solve_hpr_placement(
            f_obj=idle,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=_base_args(),
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=0.5, point=(0.5,)),
            ),
        )


def test_a_carnot_refrigerator_short_of_its_duty_is_still_a_target():
    # A Carnot target serves what its model can: on the basic pinch case a
    # refrigerator reaches 487 of 1,000 kW at a full search. It is kept, and
    # the public target warns of the shortfall.
    def short(point, _args, debug=False):
        return _result(0.5).with_updates(
            Q_cond=np.array([150.0]), Q_evap=np.array([90.0])
        )

    result = adapter.solve_hpr_placement(
        f_obj=short,
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_base_args(is_heat_pumping=False, Q_hpr_target=200.0),
        candidate_search=lambda **_kwargs: (
            OptimisationCandidate(objective=0.5, point=(0.5,)),
        ),
    )

    assert result.obj == pytest.approx(0.5)


def test_a_carnot_payback_is_reported_less_its_penalty_in_years():
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
        Q_hpr_target=200.0,
    )
    design = _result(5.0).with_updates(feasibility_penalty=1.0)

    assert adapter.reported_objective(design, args).obj == pytest.approx(4.0)


def test_a_carnot_payback_search_starts_from_the_least_work_design_too():
    # Payback has many shallow basins, and few designs serve a refrigerator's
    # cold load within its limits. The least-work design is one of them and is
    # found easily, so the payback search starts from it as well (C-13).
    def objective(point, args, debug=False):
        away = abs(point[0] - 0.7321)
        if args.objective == "least_work":
            return _result(away**2)
        return _result(1.0 if away < 1e-3 else 5.0)

    candidates = adapter.run_hpr_candidate_search(
        objective=objective,
        initial_points=[[0.1]],
        bounds=[(0.0, 1.0)],
        args=_base_args(
            hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
            objective="payback",
            max_multi_start=1,
        ),
    )

    assert min(candidate.objective for candidate in candidates) == 1.0


def test_a_limited_payback_search_starts_from_the_least_work_with_what_is_left():
    # Both searches count towards the one limit (Codex on #880).
    from OpenPinch.contracts.hpr import HPRSearchBudget

    ranked = []

    def objective(point, args, debug=False):
        ranked.append(args.objective)
        away = abs(point[0] - 0.7321)
        if args.objective == "least_work":
            return _result(away**2)
        return _result(1.0 if away < 1e-3 else 5.0)

    def stops_early(*_args, **_kwargs):
        return OptimisationResult(
            method=OptimisationMethod.RBF,
            candidates=(OptimisationCandidate(objective=5.0, point=(0.2,)),),
        )

    candidates = adapter.run_hpr_candidate_search(
        objective=objective,
        initial_points=[[0.1]],
        bounds=[(0.0, 1.0)],
        args=_base_args(
            hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
            objective="payback",
            max_multi_start=1,
            search_budget=HPRSearchBudget(maximum_evaluations=3000),
        ),
        optimiser=stops_early,
    )

    first = ranked.index("least_work")
    assert set(ranked[:first]) == {"payback"}
    assert min(candidate.objective for candidate in candidates) == 1.0
    assert candidates.diagnostics.evaluated_count == len(ranked) <= 3000


@pytest.mark.parametrize(
    ("served", "limit", "first"),
    [(200.0, 20, 20), (100.0, 20, 6), (100.0, 600, 300), (100.0, 1010, 707)],
)
def test_a_limited_carnot_payback_search_goes_before_the_least_work_one(
    served, limit, first
):
    # With few evaluations the least-work start was all the payback search saw:
    # 3.69 or 26.5 years where its own starts lead to 1.64. Where they lead to
    # no design that serves the load, 3 in 10 evaluations are kept for that
    # start, and of a small limit 300 or up to 7 in 10: another refrigerator
    # was refused (second check of #880).
    from OpenPinch.contracts.hpr import HPRSearchBudget

    ranked = []

    def objective(point, args, debug=False):
        ranked.append(args.objective)
        return _result(1.0 + abs(point[0] - 0.7321)).with_updates(
            Q_cond=np.array([served]),
            Q_evap=np.array([0.75 * served]),
            Q_ext_heat=200.0 - served,
        )

    candidates = adapter.run_hpr_candidate_search(
        objective=objective,
        initial_points=[[0.1]],
        bounds=[(0.0, 1.0)],
        args=_base_args(
            hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
            objective="payback",
            max_multi_start=1,
            search_budget=HPRSearchBudget(maximum_evaluations=limit),
        ),
    )

    assert ranked[:first] == ["payback"] * first
    assert ranked[first : first + 1] == ["least_work"] * (first < limit)
    assert len(ranked) == candidates.diagnostics.evaluated_count <= limit
    assert adapter.search_exhausted(candidates)


def test_a_carnot_design_whose_penalty_takes_its_whole_saving_never_pays_back():
    # It serves its load, but nothing of the saving is left after another
    # penalty: reported without it, it paid back in 10 years.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
        Q_hpr_target=200.0,
    )
    design = _result(1200.0).with_updates(
        feasibility_penalty=1190.0, Q_cond=np.array([200.0]), Q_evap=np.array([150.0])
    )

    assert not adapter.reject_penalised_design(design, args).success


def test_a_capital_priced_carnot_target_reports_its_cost_less_its_penalty():
    # Under "total_annualised_cost" a Carnot objective and its penalty are
    # both in $/y, so the reported cost drops the penalty itself, not the
    # penalty per kW of the target.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="total_annualised_cost",
        Q_hpr_target=200.0,
    )
    design = _result(1000.0).with_updates(feasibility_penalty=100.0)

    assert adapter.reported_objective(design, args).obj == pytest.approx(900.0)


def test_a_least_work_vapour_design_holds_its_penalty_per_unit_of_duty():
    # "least_work" is a ratio over the targeted duty with its penalty in
    # power: 1e-4 kW over 200 kW is 5e-7 of a unit objective, inside 1e-6.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="least_work",
        Q_hpr_target=200.0,
    )
    design = _result(1.0).with_updates(feasibility_penalty=1e-4)

    assert adapter.reject_penalised_design(design, args).success


def test_an_operating_cost_vapour_design_holds_its_penalty_per_unit_of_duty():
    # HPR_OBJECTIVE "operating_cost" is a ratio over the targeted duty with
    # the penalty in power: 1e-4 kW over 200 kW is 5e-7 of a unit
    # objective, inside the 1e-6 tolerance.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="operating_cost",
        Q_hpr_target=200.0,
    )
    design = _result(1.0).with_updates(feasibility_penalty=1e-4)

    assert adapter.reject_penalised_design(design, args).success


def test_an_operating_cost_vapour_design_below_one_kw_holds_its_true_penalty():
    # The objective divides by the targeted duty itself (Codex review on
    # #758): 5e-7 kW over 0.001 kW is 5e-4 of a unit objective, 500 times
    # the tolerance, which a divisor held to 1 kW let through.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="operating_cost",
        Q_hpr_target=0.001,
    )
    design = _result(1.0).with_updates(feasibility_penalty=5e-7)

    assert not adapter.reject_penalised_design(design, args).success


def test_a_heat_pump_short_of_its_enforced_duty_says_what_it_serves():
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        enforce_heating_duty=True,
        Q_hpr_target=200.0,
    )

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            # 50 kW of the duty is left to hot utility (no allowance here).
            f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
                feasibility_penalty=1.0, Q_ext_heat=50.0
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=100.0, point=(0.5,)),
            ),
        )

    (failure,) = [
        f
        for f in raised.value.diagnostics.representative_failures
        if f.summary.startswith(INFEASIBLE_HEAT_PUMP_REASON)
    ]
    assert "serves 150 of the 200 kW heating duty it must meet" in failure.summary


def test_a_carnot_target_short_of_its_fixed_load_is_not_a_target():
    # A Carnot design keeps its other penalties, but one that leaves part of
    # a fixed load to hot utility was accepted and reported its work over the
    # whole target (Codex review of #762): it serves 150 of 200 kW.
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="least_work",
        Q_hpr_target=200.0,
    )
    design = _result(1.0).with_updates(
        feasibility_penalty=1.0,
        Q_ext_heat=50.0,
        Q_cond=np.array([150.0]),
        Q_evap=np.array([110.0]),
    )

    failure = adapter.reject_penalised_design(design, args)

    assert "serves 150 of the 200 kW heating duty it must meet" in str(
        failure.failure_reason
    )


def test_a_design_over_its_capital_budget_says_by_how_much():
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        capital_budget=500.0,
        Q_hpr_target=200.0,
    )
    design = _result(1.0).with_updates(
        feasibility_penalty=1.0, hpr_capital_cost=Value(1000.0, "$")
    )

    failure = adapter.reject_penalised_design(design, args)

    assert "1000 $ of installed capital, over the 500 $ HPR_CAPITAL_BUDGET" in str(
        failure.failure_reason
    )


def test_a_least_work_heat_pump_short_of_its_duty_says_what_it_serves():
    # "least_work" fixes the load itself, so a design short of it fails as
    # an enforced one does, with HPR_ENFORCE_HEATING_DUTY off. Four figures
    # gave this one as "serves 1.801e+05 of the 1.801e+05 kW" (D-22).
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="least_work",
        enforce_heating_duty=False,
        Q_hpr_target=180_100.5,
    )
    # 20.5 kW of the duty is left to hot utility (no allowance here).
    design = _result(1.0).with_updates(feasibility_penalty=1.0, Q_ext_heat=20.5)

    failure = adapter.reject_penalised_design(design, args)

    assert "serves 180080 of the 180100.5 kW heating duty it must meet" in (
        failure.failure_reason
    )


def test_a_search_short_of_its_enforced_duty_says_so_in_its_message():
    # Hospital and pulp mill failed as "failed to return an optimal result";
    # how far short the designs were was only in the diagnostics. The
    # message names the most any design served (150 kW here, not 120): the
    # targeted duty less the hot utility left beyond the allowance (0 here).
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        enforce_heating_duty=True,
        Q_hpr_target=200.0,
    )
    hot_utility_left = {0.5: 50.0, 0.7: 80.0}

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
                feasibility_penalty=1.0,
                Q_ext_heat=hot_utility_left[float(point[0])],
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=100.0, point=(0.7,)),
                OptimisationCandidate(objective=101.0, point=(0.5,)),
            ),
        )

    assert "the most served is 150 of 200 kW" in str(raised.value)


def test_a_least_work_search_short_of_its_duty_names_least_work():
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="least_work",
        enforce_heating_duty=False,
        Q_hpr_target=200.0,
    )

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(1.0).with_updates(
                feasibility_penalty=1.0, Q_ext_heat=50.0
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=1.0, point=(0.5,)),
            ),
        )

    assert (
        "No design serves the whole heating duty HPR_OBJECTIVE 'least_work' "
        "requires: the most served is 150 of 200 kW"
    ) in str(raised.value)


def test_a_payback_search_short_of_its_duty_says_by_how_much():
    # Payback fixes the load, but the message named HPR_ENFORCE_HEATING_DUTY
    # and gave "1.79e+05 of 1.801e+05 kW" (D-22).
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        objective="payback",
        enforce_heating_duty=False,
        Q_hpr_target=180_100.5,
    )

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(1.0).with_updates(
                feasibility_penalty=1.0, Q_ext_heat=1100.5
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=1.0, point=(0.5,)),
            ),
        )

    assert (
        "No design serves the whole heating duty HPR_OBJECTIVE 'payback' "
        "requires: the most served is 179000 of 180100.5 kW, 1100.5 kW short."
    ) in str(raised.value)


def test_a_fixed_load_over_the_fluids_limit_is_refused_with_that_limit():
    # Designs of ammonia at 101 C serve the whole load over the 60 bar limit.
    # The refusal says only that they "carry another feasibility penalty,
    # such as a stage outside its limits", not which fluid or limit (C-07).
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        enforce_heating_duty=True,
        Q_hpr_target=500.0,
        n_cond=1,
        n_evap=1,
        T_cold=np.array([101.1, 101.0]),
        H_cold=np.array([500.0, 0.0]),
        T_hot=np.array([69.0, 68.9]),
        H_hot=np.array([0.0, -800.0]),
        refrigerant_ls=["AMMONIA"],
        max_discharge_pressure=60e5,
    )

    with pytest.raises(HPRTargetingError, match="AMMONIA would condense at 63.8 bar"):
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
                feasibility_penalty=1.0, Q_ext_heat=0.0
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=1.0, point=(0.5,)),
            ),
        )


def test_a_design_meeting_its_enforced_duty_is_not_called_short_of_it():
    # Pulp mill: designs that left no hot utility were rejected for another
    # penalty, and the message read "the most served is 1.555e+05 of
    # 1.555e+05 kW".
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        enforce_heating_duty=True,
        Q_hpr_target=200.0,
    )

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            f_obj=lambda point, _args, debug=False: _result(100.0).with_updates(
                feasibility_penalty=1.0, Q_ext_heat=0.0
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=100.0, point=(0.5,)),
            ),
        )

    message = str(raised.value)
    assert "the most served" not in message
    assert "serve the whole heating duty" in message
    assert "outside its limits" in message


def test_a_search_whose_fluid_cannot_work_says_so():
    # Review finding 75 (G-HPC-8): water on a 47 to 93 C lift (suction below
    # 0.5 bar), CO2 above 140 bar and water refrigeration below the triple
    # point were reported as no heat pump design that improves on the
    # baseline, in heat pump words for refrigeration too.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON
    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        no_design_message,
    )

    args = SimpleNamespace(
        hpr_type="Cascade vapour compression cycles",
        is_heat_pumping=False,
        refrigerant_ls=["WATER"],
    )
    unsolved = SimpleNamespace(
        failure_reason="Cascade vapour-compression cycle failed to solve."
    )
    idle = SimpleNamespace(failure_reason=ZERO_USEFUL_DUTY_REASON)

    message = no_design_message(args, [(0, unsolved), (1, unsolved), (2, idle)])

    assert "refrigeration design" in message
    assert "heat pump design" not in message
    assert "WATER" in message
    assert "2 candidates" in message
    assert "failed to solve" in message


def test_a_search_whose_fluid_breaks_a_limit_names_the_limit():
    # 500 kW boiling at 100 C beside 800 kW condensing at 70 C: ammonia
    # condenses at 63.8 bar at 101 C, over its 60 bar limit, and the target
    # said that no heat pump improves on the baseline; at 100 bar one saves
    # half the bill (C-07).
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        n_cond=1,
        n_evap=1,
        T_cold=np.array([101.1, 101.0]),
        H_cold=np.array([500.0, 0.0]),
        T_hot=np.array([69.0, 68.9]),
        H_hot=np.array([0.0, -800.0]),
        refrigerant_ls=["AMMONIA"],
        max_discharge_pressure=60e5,
    )
    idle = HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)

    message = adapter.no_design_message(args, [(0, idle)])

    assert "improves on the baseline" not in message
    assert (
        "AMMONIA would condense at 63.8 bar at 101 degC, above "
        "HPR_MAX_DISCHARGE_PRESSURE (60 bar)"
    ) in message


def test_a_shared_machine_blames_the_fluid_only_where_no_period_can_run_it():
    # Ammonia is over its 60 bar limit on the base period's 101 C and far
    # below it on the summer's 60 C: the year has a machine to price, so it
    # is the price that turned it down. The message read the first period.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    base, summer = (
        _base_args(
            hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
            n_cond=1,
            n_evap=1,
            T_cold=np.array([T_sink + 0.1, T_sink]),
            H_cold=np.array([500.0, 0.0]),
            T_hot=np.array([40.0, 39.9]),
            H_hot=np.array([0.0, -800.0]),
            refrigerant_ls=["AMMONIA"],
            max_discharge_pressure=60e5,
        )
        for T_sink in (101.0, 60.0)
    )
    year = SimpleNamespace(
        hpr_type=base.hpr_type,
        period_cases=[SimpleNamespace(args=base), SimpleNamespace(args=summer)],
    )
    idle = HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)

    message = adapter.no_design_message(year, [(0, idle)], multiperiod=True)

    assert "improves on the baseline" in message


def test_the_years_cop_is_heat_delivered_over_electricity_consumed():
    # Review finding 75 (G-HPT-8): the weighted COP was a time-weighted mean
    # counting an idle period as COP 1.0 (3.635 = 0.2 x 1.0 + 0.6 x 3.816 +
    # 0.2 x 5.729 where the year's heat over its work is 4.36). The user's
    # definition (2026-12-07): heat delivered in kWh over electricity in kWh.
    def running(cop, work):
        return _result(0.0).with_updates(cop_h=cop, w_net=work)

    weighted, _objective = adapter.aggregate_hpr_period_results(
        {
            "idle": running(1.0, 0.0),
            "base": running(3.816, 100.0),
            "peak": running(5.729, 40.0),
        },
        [0.2, 0.6, 0.2],
    )

    heat = 0.6 * 3.816 * 100.0 + 0.2 * 5.729 * 40.0
    work = 0.6 * 100.0 + 0.2 * 40.0
    assert weighted.cop_h == pytest.approx(heat / work, rel=1e-12)


def test_a_carnot_target_reports_its_objective_without_the_penalty():
    # Review finding 75 (G-HPC-16): a successful Carnot target's obj carried
    # its feasibility penalty (a cold room reported 3.51, of which the cost
    # ratio was 0.47). The search still minimises with it; the target reports
    # the cost ratio: here 0.5 less 60 kW of penalty over the 200 kW target.
    penalised = _result(0.5).with_updates(feasibility_penalty=60.0)

    result = adapter.solve_hpr_placement(
        f_obj=lambda x, _args, debug=False: penalised,
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_base_args(),
        candidate_search=lambda **_kwargs: (
            OptimisationCandidate(objective=0.5, point=(0.2,)),
        ),
    )

    assert result.obj == pytest.approx(0.5 - 60.0 / 200.0)
    assert result.feasibility_penalty == pytest.approx(60.0)


def test_a_search_stopped_by_its_budget_that_finds_nothing_names_the_budget():
    # Review finding 17: the guide's 50 evaluation search said only that no
    # heat pump improves on the baseline; the budget it stopped at was in
    # the diagnostics alone, so a cut-short search read as no heat pump.
    from OpenPinch.contracts.hpr import HPRFailureCategory, HPRSearchBudget

    args = _base_args(
        hpr_type="Cascade vapour compression cycles",
        bb_minimiser="rbf_surrogate",
        max_multi_start=1,
        search_budget=HPRSearchBudget(maximum_iterations=5, maximum_evaluations=3),
    )

    def stopped_at_its_budget(**kwargs):
        # The search as run, its diagnostics marking the budget spent.
        found = adapter.run_hpr_candidate_search(**kwargs)
        return adapter._HPRSearchCandidates(
            tuple(found),
            found.diagnostics.model_copy(
                update={"category_counts": {HPRFailureCategory.BUDGET_EXHAUSTION: 1}}
            ),
            found.designs,
        )

    with pytest.raises(HPRTargetingError) as raised:
        adapter.solve_hpr_placement(
            lambda _x, _args, **_kwargs: HPRBackendResult.failure(
                reason=adapter.ZERO_USEFUL_DUTY_REASON
            ),
            [(0.5,)],
            [(0.0, 1.0)],
            args,
            candidate_search=stopped_at_its_budget,
        )

    assert "3 evaluation budget" in str(raised.value)


def test_a_refrigerator_with_air_off_says_its_condenser_has_only_the_process():
    # Review finding 75 (E-HEN-14): with ambient air off a vapour
    # compression refrigerator on the dairy case failed with "failed to
    # return an optimal result" alone; its condenser can reject only to the
    # process's sinks, which cannot take the heat.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        no_design_message,
    )

    args = SimpleNamespace(
        hpr_type="Cascade vapour compression cycles",
        is_heat_pumping=False,
        ambient_air_enabled=False,
        refrigerant_ls=["AMMONIA"],
    )
    unsolved = SimpleNamespace(failure_reason="candidate infeasible")

    message = no_design_message(args, [(0, unsolved)])

    assert "failed to return an optimal result" in message
    assert "HPR_AMBIENT_AIR_ENABLED" in message


def test_a_design_is_told_apart_by_the_fluids_its_stages_ran_on():
    # By position the second stage is ammonia; it ran on water.
    result = _result(1.0).model_copy(
        update={"w_hpr": np.array([5.0, 5.0]), "refrigerants": ("WATER", "WATER")}
    )
    args = _base_args(
        hpr_type="Cascade vapour compression cycles",
        refrigerant_ls=["WATER", "AMMONIA"],
    )

    assert adapter._design_signature(result, args) == ((0, "WATER"), (1, "WATER"))


def test_a_refrigerator_with_cooling_water_is_not_sent_to_ambient_air():
    # Its condensers can reject to the case's cooling water, so air that is off
    # does not tell why no design was found.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.bill import Water

    args = SimpleNamespace(
        hpr_type="Cascade vapour compression cycles",
        is_heat_pumping=False,
        ambient_air_enabled=False,
        refrigerant_ls=["AMMONIA"],
        bill=SimpleNamespace(water=Water(20.0, 25.0, 5.0)),
    )
    unsolved = SimpleNamespace(failure_reason="candidate infeasible")

    message = adapter.no_design_message(args, [(0, unsolved)])

    assert "failed to return an optimal result" in message
    assert "HPR_AMBIENT_AIR_ENABLED" not in message


def test_the_years_heat_to_cooling_water_is_its_periods_mean():
    # A refrigerator that rejects 500 kW a quarter of the year and 100 kW the
    # rest.
    periods = {
        name: _result(1.0).model_copy(update={"Q_water_condenser": duty})
        for name, duty in (("summer", 500.0), ("winter", 100.0))
    }

    year, _objective = adapter.aggregate_hpr_period_results(periods, [0.25, 0.75])

    assert year.Q_water_condenser == pytest.approx(200.0)
