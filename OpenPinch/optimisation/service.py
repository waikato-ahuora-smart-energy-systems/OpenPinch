"""Method selection and validation for reusable scalar minimisation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping

import numpy as np

from .backends.bayesian import _get_bo_multiminima_in_parallel
from .backends.cma_es import _get_cma_multiminima_in_parallel
from .backends.dual_annealing import _get_da_multiminima_in_parallel
from .backends.protocol import OptimisationBackend
from .backends.rbf import _get_rbf_surrogate_multiminima_in_parallel
from .errors import (
    InvalidObjectiveValueError,
    InvalidOptimisationProblemError,
    NoOptimisationCandidatesError,
)
from .feasibility import constraint_items, is_feasible, validate_constraints
from .models import (
    LOCAL_METHODS,
    OptimisationCandidate,
    OptimisationMethod,
    OptimisationOptions,
    OptimisationProblem,
    OptimisationResult,
)

# ``args`` and ``constraints`` come from the problem: as options they were
# passed twice (review finding 79).
_COMMON_OPTION_NAMES = frozenset(
    {
        "n_runs",
        "maxiter",
        "seed",
        "maxfun",
        "cluster_tol",
        "max_minima",
        "local_method",
    }
)
_METHOD_OPTION_NAMES = {
    OptimisationMethod.DUAL_ANNEALING: frozenset(
        {
            "initial_temp",
            "restart_temp_ratio",
            "visit",
            "accept",
        }
    ),
    OptimisationMethod.CMA_ES: frozenset(
        {"maxfevals", "popsize", "sigma0", "tolx", "tolfun"}
    ),
    OptimisationMethod.BAYESIAN: frozenset(
        {
            "maxfevals",
            "n_init",
            "acq_candidates",
            "lengthscale",
            "noise",
            "xi",
        }
    ),
    OptimisationMethod.RBF: frozenset(
        {
            "maxfevals",
            "n_init",
            "n_candidates",
            "kernel",
            "epsilon",
            "smoothing",
            "degree",
            "distance_tol",
        }
    ),
}


# Basins requested from a backend per candidate finally kept.
_BACKEND_MINIMA_FACTOR = 4


def run_multistart_minimisation(
    problem: OptimisationProblem,
    *,
    method: OptimisationMethod | str = OptimisationMethod.DUAL_ANNEALING,
    options: OptimisationOptions | Mapping[str, object] | None = None,
) -> OptimisationResult:
    """Run one backend and return finite, bounded, feasible candidates in order."""
    method = _normalise_method(method)
    options = _normalise_options(options)
    feasibility_tolerance = _validate_feasibility_tolerance(
        options.feasibility_tolerance
    )
    bounds, initial_points = _validate_problem(problem)
    backend_kwargs = options.to_backend_kwargs()
    _validate_options(method, backend_kwargs)
    backend_kwargs = _with_integer_options(backend_kwargs)
    validate_constraints(problem.constraints)
    _warn_of_unheld_constraints(problem.constraints, backend_kwargs["local_method"])

    backend = _resolve_backend(method)
    # Ask for more basins than kept: non-finite and infeasible candidates are
    # dropped first, and only then is the list cut to max_minima.
    requested_minima = backend_kwargs.get("max_minima")
    if requested_minima is not None:
        backend_kwargs = {
            **backend_kwargs,
            "max_minima": _BACKEND_MINIMA_FACTOR * int(requested_minima),
        }
    points, objectives = backend(
        feasibility_tolerance=feasibility_tolerance,
        func=problem.objective,
        bounds=bounds,
        x0_ls=initial_points,
        args=problem.args,
        constraints=problem.constraints,
        **backend_kwargs,
    )
    candidates = tuple(
        candidate
        for candidate in _normalise_candidates(points, objectives, len(bounds))
        if _is_feasible_candidate(
            np.asarray(candidate.point, dtype=float),
            bounds=bounds,
            constraints=problem.constraints,
            tolerance=feasibility_tolerance,
        )
    )
    if requested_minima is not None:
        candidates = candidates[: int(requested_minima)]
    if not candidates:
        raise NoOptimisationCandidatesError(
            f"{method.value} completed without a finite feasible candidate."
        )
    return OptimisationResult(method=method, candidates=candidates)


def _normalise_method(method: OptimisationMethod | str) -> OptimisationMethod:
    if isinstance(method, OptimisationMethod):
        return method
    try:
        return OptimisationMethod(str(method))
    except ValueError as exc:
        supported = ", ".join(item.value for item in OptimisationMethod)
        raise InvalidOptimisationProblemError(
            f"Unsupported optimisation method {method!r}. "
            f"Supported methods: {supported}."
        ) from exc


def _normalise_options(
    options: OptimisationOptions | Mapping[str, object] | None,
) -> OptimisationOptions:
    if options is None:
        return OptimisationOptions()
    if isinstance(options, OptimisationOptions):
        return options
    if isinstance(options, Mapping):
        return OptimisationOptions.from_mapping(options)
    raise InvalidOptimisationProblemError(
        "options must be OptimisationOptions, a mapping, or None."
    )


def _validate_problem(
    problem: OptimisationProblem,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not callable(problem.objective):
        raise InvalidOptimisationProblemError("objective must be callable.")
    bounds = np.asarray(problem.bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1:] != (2,) or bounds.shape[0] == 0:
        raise InvalidOptimisationProblemError(
            "bounds must contain at least one (lower, upper) pair."
        )
    if not np.isfinite(bounds).all():
        raise InvalidOptimisationProblemError("bounds must be finite.")
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise InvalidOptimisationProblemError(
            "each lower bound must be less than or equal to its upper bound."
        )

    if not problem.initial_points:
        return bounds, None
    initial_points = np.asarray(problem.initial_points, dtype=float)
    if initial_points.ndim != 2 or initial_points.shape[1] != bounds.shape[0]:
        raise InvalidOptimisationProblemError(
            "every initial point must match the number of bounds."
        )
    if not np.isfinite(initial_points).all():
        raise InvalidOptimisationProblemError("initial points must be finite.")
    if np.any(initial_points < bounds[:, 0]) or np.any(initial_points > bounds[:, 1]):
        raise InvalidOptimisationProblemError(
            "initial points must lie within the supplied bounds."
        )
    return bounds, initial_points


def _validate_options(
    method: OptimisationMethod,
    backend_kwargs: Mapping[str, object],
) -> None:
    allowed = _COMMON_OPTION_NAMES | _METHOD_OPTION_NAMES[method]
    unknown = sorted(set(backend_kwargs) - allowed)
    if unknown:
        names = ", ".join(unknown)
        raise InvalidOptimisationProblemError(
            f"Unsupported {method.value} option(s): {names}."
        )
    if _integer_option(backend_kwargs, "n_runs") < 1:
        raise InvalidOptimisationProblemError("n_runs must be at least one.")
    # 0 left dual annealing spinning forever (review finding 79).
    if _integer_option(backend_kwargs, "maxiter") < 1:
        raise InvalidOptimisationProblemError("maxiter must be at least one.")
    if _integer_option(backend_kwargs, "maxfun") < 1:
        raise InvalidOptimisationProblemError("maxfun must be positive.")
    if _integer_option(backend_kwargs, "seed") < 0:
        raise InvalidOptimisationProblemError("seed must be a non-negative integer.")
    cluster_tol = backend_kwargs["cluster_tol"]
    if (
        isinstance(cluster_tol, bool)
        or not isinstance(cluster_tol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(cluster_tol))
        or float(cluster_tol) < 0.0
    ):
        raise InvalidOptimisationProblemError(
            "cluster_tol must be a finite non-negative number."
        )
    if backend_kwargs["max_minima"] is not None and (
        _integer_option(backend_kwargs, "max_minima") < 1
    ):
        raise InvalidOptimisationProblemError("max_minima must be positive or None.")
    _validate_method_options(backend_kwargs)
    local_method = backend_kwargs["local_method"]
    if local_method is not None and str(local_method).upper() not in {
        name.upper() for name in LOCAL_METHODS
    }:
        names = ", ".join(LOCAL_METHODS)
        raise InvalidOptimisationProblemError(
            f"local_method must be None or one of: {names}."
        )


# Local methods that optimise against constraints.
_CONSTRAINED_LOCAL_METHODS = frozenset({"SLSQP", "COBYLA", "COBYQA", "TRUST-CONSTR"})


def _warn_of_unheld_constraints(constraints, local_method) -> None:
    """Warn when only feasibility filtering, not optimisation, will see the
    constraints: the global searches do not, and nor does a local method
    other than SLSQP, COBYLA, COBYQA or trust-constr (review finding 79)."""
    if not constraint_items(constraints):
        return
    if local_method is not None and str(local_method).upper() in (
        _CONSTRAINED_LOCAL_METHODS
    ):
        return
    warnings.warn(
        "The candidates are not optimised against the constraints: the "
        f"search does not take them and local_method={local_method!r} does "
        "not either, so infeasible candidates are only dropped. Use SLSQP, "
        "COBYLA, COBYQA or trust-constr.",
        UserWarning,
        stacklevel=3,
    )


# The kernels scipy's RBFInterpolator takes.
_RBF_KERNELS = (
    "cubic",
    "gaussian",
    "inverse_multiquadric",
    "inverse_quadratic",
    "linear",
    "multiquadric",
    "quintic",
    "thin_plate_spline",
)


def _validate_method_options(backend_kwargs: Mapping[str, object]) -> None:
    """Refuse method options a backend would swallow or clamp silently: an
    unknown RBF kernel turned the search space-filling, and CMA-ES held
    ``popsize`` to 4 and ``sigma0`` to 1e-12 (review finding 79)."""
    kernel = backend_kwargs.get("kernel")
    if kernel is not None and kernel not in _RBF_KERNELS:
        raise InvalidOptimisationProblemError(
            "kernel must be one of: " + ", ".join(_RBF_KERNELS) + "."
        )
    if (
        backend_kwargs.get("popsize") is not None
        and _integer_option(backend_kwargs, "popsize") < 4
    ):
        raise InvalidOptimisationProblemError("popsize must be at least 4.")
    sigma0 = backend_kwargs.get("sigma0")
    if sigma0 is not None and (
        isinstance(sigma0, bool)
        or not isinstance(sigma0, (int, float, np.integer, np.floating))
        or not math.isfinite(float(sigma0))
        or float(sigma0) <= 0.0
    ):
        raise InvalidOptimisationProblemError(
            "sigma0 must be a finite positive number."
        )


# Options a backend reads as integers.
_INTEGER_OPTION_NAMES = frozenset(
    {"n_runs", "maxiter", "seed", "maxfun", "max_minima", "maxfevals", "popsize"}
    | {"n_init", "acq_candidates", "n_candidates"}
)


def _with_integer_options(backend_kwargs: dict) -> dict:
    """``backend_kwargs`` with each integer option given as a whole-number
    float (``seed=1.0``) as an int: scipy and numpy refused the float
    (review finding 79)."""
    return {
        name: (
            _integer_option(backend_kwargs, name)
            if name in _INTEGER_OPTION_NAMES and value is not None
            else value
        )
        for name, value in backend_kwargs.items()
    }


def _integer_option(backend_kwargs: Mapping[str, object], name: str) -> int:
    """Return an integral option value, rejecting text, booleans and fractions."""
    value = backend_kwargs[name]
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    raise InvalidOptimisationProblemError(f"{name} must be an integer.")


def _validate_feasibility_tolerance(value: object) -> float:
    """Return a finite, non-negative post-solve feasibility tolerance."""
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidOptimisationProblemError(
            "feasibility_tolerance must be a finite non-negative number."
        ) from exc
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise InvalidOptimisationProblemError(
            "feasibility_tolerance must be a finite non-negative number."
        )
    return tolerance


def _resolve_backend(method: OptimisationMethod) -> OptimisationBackend:
    if method is OptimisationMethod.DUAL_ANNEALING:
        return _get_da_multiminima_in_parallel
    if method is OptimisationMethod.CMA_ES:
        return _get_cma_multiminima_in_parallel
    if method is OptimisationMethod.BAYESIAN:
        return _get_bo_multiminima_in_parallel
    if method is OptimisationMethod.RBF:
        return _get_rbf_surrogate_multiminima_in_parallel
    raise AssertionError(f"Unhandled optimisation method: {method!r}")


def _normalise_candidates(
    points,
    objectives,
    dimension: int,
) -> tuple[OptimisationCandidate, ...]:
    points = np.asarray(points, dtype=float)
    objectives = np.asarray(objectives, dtype=float)
    if points.size == 0 and objectives.size == 0:
        return ()
    if points.ndim != 2 or points.shape[1] != dimension:
        raise InvalidObjectiveValueError(
            "The backend returned candidate points with an invalid shape."
        )
    if objectives.ndim != 1 or objectives.shape[0] != points.shape[0]:
        raise InvalidObjectiveValueError(
            "The backend returned objectives with an invalid shape."
        )

    candidates: list[OptimisationCandidate] = []
    for point, objective in zip(points, objectives, strict=True):
        objective = float(objective)
        if not math.isfinite(objective) or not np.isfinite(point).all():
            # One failed evaluation is not a failed run: skip it.
            continue
        candidates.append(
            OptimisationCandidate(
                objective=objective,
                point=tuple(float(value) for value in point),
            )
        )
    if not candidates:
        raise InvalidObjectiveValueError(
            "The backend returned only non-finite points or objectives."
        )
    return tuple(sorted(candidates))


def _is_feasible_candidate(
    point: np.ndarray,
    *,
    bounds: np.ndarray,
    constraints,
    tolerance: float,
) -> bool:
    """Return whether one finite point satisfies bounds and supplied constraints."""
    return is_feasible(
        point, bounds=bounds, constraints=constraints, tolerance=tolerance
    )


__all__ = ["run_multistart_minimisation"]
