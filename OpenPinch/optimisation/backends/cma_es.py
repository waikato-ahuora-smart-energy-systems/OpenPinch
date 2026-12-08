"""CMA-ES multi-start backend."""

import math
from typing import Callable, Optional

import numpy as np

from ..candidates import _evaluate_scalar_objective
from ..feasibility import DEFAULT_FEASIBILITY_TOLERANCE
from ._multistart import run_multistart


def _get_cma_multiminima_in_parallel(
    func,
    bounds,
    x0_ls=None,
    args=(),
    constraints=(),
    n_runs=1,
    maxiter=300,
    seed=0,
    maxfun=1_000_000,
    maxfevals=None,
    popsize=None,
    sigma0=None,
    cluster_tol=0.01,
    max_minima=4,
    local_method="SLSQP",
    feasibility_tolerance=DEFAULT_FEASIBILITY_TOLERANCE,
    tolx=1e-8,
    tolfun=1e-10,
):
    """Return deduplicated local minima from multi-start CMA-ES.

    Reference
    ----------
    This pure-Python implementation follows the standard rank-mu CMA-ES update
    equations described in:

    - Hansen, N. and Ostermeier, A. (2001), "Completely Derandomized
      Self-Adaptation in Evolution Strategies", Evolutionary Computation.
      DOI: 10.1162/106365601750190398
      Source: https://pubmed.ncbi.nlm.nih.gov/11382355/
    - Hansen, N. (2016), "The CMA Evolution Strategy: A Tutorial".
      DOI: 10.48550/arXiv.1604.00772
      Source: https://arxiv.org/abs/1604.00772
    """
    effective_maxfevals = maxfevals if maxfevals is not None else maxfun
    return run_multistart(
        _run_cma_single,
        func=func,
        bounds=bounds,
        x0_ls=x0_ls,
        args=args,
        constraints=constraints,
        n_runs=n_runs,
        cluster_tol=cluster_tol,
        max_minima=max_minima,
        local_method=local_method,
        feasibility_tolerance=feasibility_tolerance,
        maxiter=maxiter,
        seed=seed,
        maxfevals=effective_maxfevals,
        popsize=popsize,
        sigma0=sigma0,
        tolx=tolx,
        tolfun=tolfun,
    )


def _run_cma_single(
    run: int,
    func: Callable,
    bounds: np.ndarray,
    x0_ls: Optional[np.ndarray],
    args: tuple,
    maxiter: int,
    seed: int,
    maxfevals: int,
    popsize: Optional[int],
    sigma0: Optional[float],
    tolx: float,
    tolfun: float,
) -> tuple[list[np.ndarray], list[float]]:
    """Execute one CMA-ES run and record improving generation-best candidates."""
    rng = np.random.default_rng(seed + run)
    bounds = np.asarray(bounds, dtype=float)
    lb = bounds[:, 0]
    ub = bounds[:, 1]
    n_dim = lb.size

    given_start = x0_ls is not None and np.shape(x0_ls)[0] > 0
    if given_start:
        mean = np.array(x0_ls[run % np.shape(x0_ls)[0]], dtype=float)
    else:
        mean = rng.uniform(lb, ub)
    mean = np.clip(mean, lb, ub)

    # Exactly equal only: np.allclose took a box 0.008 wide at 1000 as
    # fixed (review finding 79).
    if np.array_equal(ub, lb):
        f_fixed = _evaluate_scalar_objective(func, mean, args)
        return [mean], [f_fixed]

    lambda_pop = (
        int(popsize) if popsize is not None else (4 + int(3 * np.log(n_dim + 1)))
    )
    lambda_pop = max(4, lambda_pop)
    mu = lambda_pop // 2
    base_weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    base_weights = base_weights / np.sum(base_weights)

    step0 = _default_cma_sigma(bounds) if sigma0 is None else float(sigma0)
    sigma = max(step0, 1e-12)

    # The search starts shaped like the box: isotropic in the box's units, a
    # box with widths 1, 1e3 and 1e6 stopped early (review finding 79). An
    # equal-width box, the unit box among them, starts isotropic as before.
    D = _box_shape(lb, ub)
    C = np.diag(D * D)
    B = np.eye(n_dim)
    pc = np.zeros(n_dim)
    ps = np.zeros(n_dim)
    chi_n = np.sqrt(n_dim) * (1.0 - 1.0 / (4.0 * n_dim) + 1.0 / (21.0 * n_dim * n_dim))

    run_minima_x = []
    run_minima_f = []
    best_f = np.inf
    eval_count = 0
    if given_start:
        # A given start is a candidate too: one at the optimum was never
        # evaluated (review finding 79). It counts against the budget.
        start_f = _evaluate_scalar_objective(func, mean, args)
        eval_count = 1
        run_minima_x.append(mean.copy())
        run_minima_f.append(start_f)
        # A non-finite start sets no bar for the generations to beat.
        best_f = start_f if np.isfinite(start_f) else np.inf
    stall_generations = max(20, 5 * n_dim)
    stall_counter = 0

    for generation in range(int(maxiter)):
        remaining = None if maxfevals is None else int(maxfevals) - eval_count
        if remaining is not None and remaining <= 0:
            break

        n_eval = lambda_pop if remaining is None else min(lambda_pop, remaining)
        if n_eval < 2:
            break

        arz = rng.standard_normal((n_dim, n_eval))
        ary = _exact_matmul(B, D[:, np.newaxis] * arz)
        arx = np.clip(
            mean[:, np.newaxis] + sigma * ary, lb[:, np.newaxis], ub[:, np.newaxis]
        )

        fitness = np.empty(n_eval, dtype=float)
        for i in range(n_eval):
            fitness[i] = _evaluate_scalar_objective(func, arx[:, i], args)
        eval_count += n_eval

        order = np.argsort(fitness)
        gen_best_idx = int(order[0])
        gen_best_f = float(fitness[gen_best_idx])
        gen_best_x = np.array(arx[:, gen_best_idx], dtype=float)
        if gen_best_f + tolfun < best_f:
            best_f = gen_best_f
            stall_counter = 0
            run_minima_x.append(gen_best_x)
            run_minima_f.append(gen_best_f)
        else:
            stall_counter += 1

        n_select = min(mu, n_eval)
        weights = np.array(base_weights[:n_select], dtype=float)
        weights = weights / np.sum(weights)
        mueff = 1.0 / np.sum(weights**2)

        cc = (4.0 + mueff / n_dim) / (n_dim + 4.0 + 2.0 * mueff / n_dim)
        cs = (mueff + 2.0) / (n_dim + mueff + 5.0)
        c1 = 2.0 / ((n_dim + 1.3) ** 2 + mueff)
        cmu = min(
            1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n_dim + 2.0) ** 2 + mueff)
        )
        damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (n_dim + 1.0)) - 1.0) + cs

        old_mean = mean.copy()
        x_sel = arx[:, order[:n_select]]
        y_sel = (x_sel - old_mean[:, np.newaxis]) / sigma
        y_w = _exact_matmul(y_sel, weights)
        mean = np.clip(old_mean + sigma * y_w, lb, ub)

        invsqrtC_y = _exact_matmul(B, _exact_matmul(B.T, y_w) / D)
        ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * invsqrtC_y
        norm_ps = math.sqrt(_exact_dot(ps, ps))
        hsig_cond = (
            norm_ps / np.sqrt(1.0 - (1.0 - cs) ** (2.0 * (generation + 1))) / chi_n
        )
        hsig = 1.0 if hsig_cond < (1.4 + 2.0 / (n_dim + 1.0)) else 0.0

        pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mueff) * y_w
        rank_mu = _exact_matmul(y_sel * weights[np.newaxis, :], y_sel.T)

        C = (
            (1.0 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
            + cmu * rank_mu
        )
        C = 0.5 * (C + C.T)

        sigma *= np.exp((cs / damps) * (norm_ps / chi_n - 1.0))

        eigvals, eigvecs = _symmetric_eigh(C)
        eigvals = np.maximum(eigvals, 1e-20)
        D = np.sqrt(eigvals)
        B = eigvecs

        if sigma * np.max(D) < tolx:
            break
        if stall_counter >= stall_generations:
            break

    if not run_minima_x:
        f_mean = _evaluate_scalar_objective(func, mean, args)
        run_minima_x.append(np.array(mean, dtype=float))
        run_minima_f.append(float(f_mean))
    else:
        run_minima_x.append(np.array(run_minima_x[-1], dtype=float))
        run_minima_f.append(float(run_minima_f[-1]))

    return run_minima_x, run_minima_f


# CMA-ES samples through its covariance's eigendecomposition, so a last-bit
# difference there changes every later candidate. LAPACK and BLAS builds
# (macOS, Linux, Pyodide) differ in those bits and in eigenvector signs; these
# helpers use only correctly rounded float operations, so every platform
# samples the same points from the same inputs.


def _exact_dot(a, b) -> float:
    """Return the correctly rounded dot product of two vectors."""
    return math.fsum(float(x) * float(y) for x, y in zip(a, b))


def _exact_matmul(a, b) -> np.ndarray:
    """Return ``a @ b`` with each entry a correctly rounded dot product."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if b.ndim == 1:
        return np.array([_exact_dot(row, b) for row in a], dtype=float)
    return np.array([[_exact_dot(row, col) for col in b.T] for row in a], dtype=float)


def _round_robin_pairs(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split every index pair into n - 1 rounds of disjoint pairs (p < q)."""
    players = list(range(n + n % 2))
    rounds = []
    for _ in range(len(players) - 1):
        pairs = [
            (min(players[i], players[-1 - i]), max(players[i], players[-1 - i]))
            for i in range(len(players) // 2)
        ]
        pairs = [pair for pair in pairs if pair[1] < n]
        rounds.append(
            (
                np.array([p for p, _ in pairs], dtype=int),
                np.array([q for _, q in pairs], dtype=int),
            )
        )
        players = [players[0], players[-1], *players[1:-1]]
    return rounds


def _symmetric_eigh(matrix, max_sweeps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecompose a symmetric matrix by parallel Jacobi rotations.

    Each round rotates disjoint index pairs together with elementwise numpy
    operations, so a sweep costs n - 1 rounds rather than n^2 / 2 interpreted
    rotations. Eigenvalues ascend; each eigenvector's largest-magnitude entry
    is positive.
    """
    a = np.array(matrix, dtype=float)
    n = len(a)
    v = np.eye(n)
    eps = np.finfo(float).eps
    rounds = _round_robin_pairs(n)
    for _ in range(max_sweeps):
        rotated = False
        for p, q in rounds:
            apq, app, aqq = a[p, q], a[p, p], a[q, q]
            active = np.abs(apq) > eps * np.sqrt(np.abs(app * aqq))
            if not active.any():
                continue
            rotated = True
            p, q = p[active], q[active]
            apq, app, aqq = apq[active], app[active], aqq[active]
            theta = (aqq - app) / (2.0 * apq)
            t = np.copysign(1.0, theta) / (np.abs(theta) + np.sqrt(theta * theta + 1.0))
            c = 1.0 / np.sqrt(t * t + 1.0)
            s = t * c
            x, y = a[:, p], a[:, q]
            a[:, p] = c * x - s * y
            a[:, q] = s * x + c * y
            x, y = a[p], a[q]
            a[p] = c[:, np.newaxis] * x - s[:, np.newaxis] * y
            a[q] = s[:, np.newaxis] * x + c[:, np.newaxis] * y
            a[p, q] = 0.0
            a[q, p] = 0.0
            x, y = v[:, p], v[:, q]
            v[:, p] = c * x - s * y
            v[:, q] = s * x + c * y
        if not rotated:
            break
    values = a.diagonal().copy()
    vectors = v
    order = np.argsort(values, kind="stable")
    values, vectors = values[order], vectors[:, order]
    largest = np.abs(vectors).argmax(axis=0)
    vectors *= np.where(vectors[largest, range(n)] < 0.0, -1.0, 1.0)
    return values, vectors


def _box_shape(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Each coordinate's width over the mean width, 1 for a fixed or
    unbounded one: the initial covariance's square-root diagonal."""
    widths = ub - lb
    usable = np.isfinite(widths) & (widths > 0)
    if not usable.any():
        return np.ones(lb.size)
    mean_width = float(np.mean(widths[usable]))
    return np.where(usable, widths / mean_width, 1.0)


def _default_cma_sigma(bounds: np.ndarray) -> float:
    """Return a dimension-scaled default initial CMA-ES step size."""
    widths = (
        np.asarray(bounds, dtype=float)[:, 1] - np.asarray(bounds, dtype=float)[:, 0]
    )
    finite_widths = widths[np.isfinite(widths) & (widths > 0)]
    if finite_widths.size == 0:
        return 1.0
    return float(0.3 * np.mean(finite_widths))
