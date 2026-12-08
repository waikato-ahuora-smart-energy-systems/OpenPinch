"""Optimiser options that passed validation and then hung, failed in scipy
or numpy, or degraded silently (review finding 79)."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.optimisation.errors import InvalidOptimisationProblemError
from OpenPinch.optimisation.models import OptimisationProblem
from OpenPinch.optimisation.service import run_multistart_minimisation


def _sphere(x: np.ndarray) -> float:
    return float(np.sum((np.asarray(x) - 0.3) ** 2))


def _problem() -> OptimisationProblem:
    return OptimisationProblem(objective=_sphere, bounds=((-1.0, 1.0), (-1.0, 1.0)))


@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        # Dual annealing never returned (G-PRES-10).
        ("dual_annealing", {"maxiter": 0}, "maxiter must be at least one"),
        # numpy raised its own ValueError (G-HPC-15).
        ("dual_annealing", {"seed": -1}, "seed must be a non-negative integer"),
    ],
)
def test_an_option_no_search_can_use_is_refused(method, options, message):
    with pytest.raises(InvalidOptimisationProblemError, match=message):
        run_multistart_minimisation(_problem(), method=method, options=options)


@pytest.mark.parametrize("method", ["dual_annealing", "cmaes", "bo", "rbf_surrogate"])
def test_whole_number_floats_are_read_as_integers(method):
    # seed=1.0 and maxiter=20.0 passed validation and then failed inside
    # scipy or numpy (G-PRES-19).
    result = run_multistart_minimisation(
        _problem(),
        method=method,
        options={"seed": 1.0, "maxiter": 20.0, "maxfun": 30.0, "local_method": None},
    )

    assert result.candidates


@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        # The fit error was swallowed and the search went space-filling.
        ("rbf_surrogate", {"kernel": "no_such_kernel"}, "kernel must be one of"),
        # Clamped silently to 4 and 1e-12.
        ("cmaes", {"popsize": -3}, "popsize must be at least 4"),
        ("cmaes", {"sigma0": 0.0}, "sigma0 must be a finite positive number"),
        # Passed on twice: "got multiple values for keyword argument".
        ("dual_annealing", {"args": (1,)}, "Unsupported dual_annealing option"),
        ("dual_annealing", {"constraints": ()}, "Unsupported dual_annealing option"),
    ],
)
def test_a_method_option_that_would_fail_or_be_clamped_is_refused(
    method, options, message
):
    # G-PRES-19.
    with pytest.raises(InvalidOptimisationProblemError, match=message):
        run_multistart_minimisation(_problem(), method=method, options=options)


def test_dual_annealing_on_an_all_nan_objective_raises_the_documented_error():
    # It raised scipy's ValueError; the other backends raise
    # InvalidObjectiveValueError (G-HPC-15).
    from OpenPinch.optimisation.errors import InvalidObjectiveValueError

    problem = OptimisationProblem(
        objective=lambda x: float("nan"), bounds=((-1.0, 1.0), (-1.0, 1.0))
    )

    with pytest.raises(InvalidObjectiveValueError):
        run_multistart_minimisation(
            problem, method="dual_annealing", options={"maxfun": 20}
        )


@pytest.mark.parametrize("method", ["cmaes", "bo", "rbf_surrogate"])
def test_a_narrow_box_is_searched(method):
    # A box 0.008 wide at 1000 passed np.allclose, so one call was made and
    # the lower corner returned, f = 7.2e-5 (G-PRES-16).
    calls = []

    def objective(x):
        calls.append(x)
        return float(np.sum((np.asarray(x) - 1000.006) ** 2))

    problem = OptimisationProblem(
        objective=objective, bounds=((1000.0, 1000.008), (1000.0, 1000.008))
    )

    result = run_multistart_minimisation(
        problem, method=method, options={"maxfun": 60, "local_method": None}
    )

    assert len(calls) > 1
    assert result.candidates[0].objective < 7.2e-5


def test_cma_es_evaluates_the_starts_it_is_given():
    # A start at the optimum (f = 0) was never evaluated, and the best
    # returned was 4.79 (G-PRES-17).
    def rosenbrock(x):
        x = np.asarray(x)
        return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

    problem = OptimisationProblem(
        objective=rosenbrock,
        bounds=((-2.0, 2.0), (-2.0, 2.0)),
        initial_points=((1.0, 1.0),),
    )

    result = run_multistart_minimisation(
        problem, method="cmaes", options={"maxfun": 12, "local_method": None}
    )

    assert result.candidates[0].objective == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("local_method", [None, "L-BFGS-B"])
def test_constraints_a_polish_cannot_hold_are_warned(local_method):
    # With x0 + x1 >= 2 the sphere's best is 0.98, but these returned 1.75
    # with no word from the package (G-PRES-20).
    from scipy.optimize import LinearConstraint

    problem = OptimisationProblem(
        objective=lambda x: float(np.sum(np.asarray(x) ** 2)),
        bounds=((-2.0, 2.0), (-2.0, 2.0)),
        constraints=(LinearConstraint([[1.0, 1.0]], lb=2.0),),
    )

    from contextlib import suppress

    from OpenPinch.optimisation.errors import NoOptimisationCandidatesError

    with pytest.warns(UserWarning, match="not optimised against the constraints"):
        # Without a polish the search may end with no feasible candidate.
        with suppress(NoOptimisationCandidatesError):
            run_multistart_minimisation(
                problem,
                method="dual_annealing",
                options={"maxfun": 40, "local_method": local_method},
            )


@pytest.mark.parametrize("seed", range(5))
def test_cma_es_searches_a_box_of_very_different_widths(seed):
    # It started isotropic in the box's own units, so with widths 1, 1e3 and
    # 1e6 it stopped early: 0.090, 0.0012, 0.0064, 0.0001 and 0.42 for seeds
    # 0 to 4, against 0 on the unit box (G-PRES-21).
    widths = np.array([1.0, 1e3, 1e6])

    def scaled_sphere(x):
        return float(np.sum((np.asarray(x) / widths - 0.3) ** 2))

    problem = OptimisationProblem(
        objective=scaled_sphere, bounds=tuple((0.0, w) for w in widths)
    )

    result = run_multistart_minimisation(
        problem, method="cmaes", options={"local_method": None, "seed": seed}
    )

    assert result.candidates[0].objective < 1e-6


def test_an_objective_error_under_dual_annealing_propagates_unchanged():
    # An objective's own ValueError naming NaN was relabelled as "no finite
    # value" (Codex review of #701).
    calls = []

    def objective(x):
        calls.append(x)
        if len(calls) > 3:
            raise ValueError("array must not contain infs or NaNs")
        return float(np.sum(np.asarray(x) ** 2))

    problem = OptimisationProblem(objective=objective, bounds=((-1.0, 1.0),) * 2)

    with pytest.raises(ValueError, match="array must not contain infs") as raised:
        run_multistart_minimisation(
            problem, method="dual_annealing", options={"maxfun": 20}
        )
    assert type(raised.value) is ValueError
