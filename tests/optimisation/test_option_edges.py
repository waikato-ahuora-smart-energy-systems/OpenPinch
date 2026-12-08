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
