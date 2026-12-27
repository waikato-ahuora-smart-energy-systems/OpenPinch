# Scalar Optimisation

## Overview
Reusable bounded scalar minimisation that returns several ranked local minima rather than one point. `service.py` validates a problem and options, calls one of four backends in [backends](./backends/README.md), then keeps only finite, in-bounds, constraint-feasible candidates. The package imports nothing from other OpenPinch packages; `OpenPinch/analysis/utility_placement`, `OpenPinch/analysis/heat_pumps` and `OpenPinch/analysis/orc` call it.

## Interface
- `run_multistart_minimisation` (`service.py`): validate, run the chosen backend, filter and return an `OptimisationResult`.
- `OptimisationProblem`, `OptimisationOptions`, `OptimisationCandidate`, `OptimisationResult`, `OptimisationMethod`, `ScalarObjective`, `LOCAL_METHODS` (`models.py`): frozen inputs and outputs; `OptimisationOptions.from_mapping` splits generic keys from backend options.
- `OptimisationError`, `InvalidOptimisationProblemError`, `InvalidObjectiveValueError`, `NoOptimisationCandidatesError` (`errors.py`): failure types.
- `is_feasible`, `validate_constraints`, `constraint_items`, `DEFAULT_FEASIBILITY_TOLERANCE` (`feasibility.py`): bounds and scipy-style constraint checks.
- `TaskScopedObjective`, `TaskPhase` (`execution.py`): protocol for objectives that hold per-task state.
- `_collect_candidates_in_parallel` (`execution.py`): run backend runs in worker processes when a batch is slow enough to justify them, serially otherwise.
- `_cluster_candidates`, `_polish_candidates`, `_postprocess_candidates`, `_evaluate_scalar_objective` (`candidates.py`): shared ranking, clustering and local polishing, listed in `__all__` for the backends.
- `sweep_coordinates(objective, point, bounds, points=, rounds=)`, `SWEEP_POINTS`, `SWEEP_ROUNDS` (`candidates.py`): improve a point one coordinate at a time by trying `points` evenly spaced values across its bounds, then `points` more between the grid values beside the best, for up to `rounds` passes or until a pass moves nothing; returns the point and its objective. It steps over a rise between two basins along one coordinate and finds an optimum at a kink; it costs up to `2 * rounds * points` evaluations per coordinate, so it is for cheap objectives.
- Subdirectories: [backends](./backends/README.md) - the four search backends and their multistart plumbing.

## Invariants
- Bounds must be a non-empty `(lower, upper)` list that is finite with `lower <= upper`; initial points must match the dimension and lie inside the bounds [service.py:_validate_problem].
- Backend options outside the common set plus the method's own set are rejected before any solve [service.py:_validate_options].
- `local_method` must be `None` or one of `LOCAL_METHODS`, all of which honour bounds [models.py:LOCAL_METHODS] [service.py:_validate_options].
- Integer options reject booleans, text and non-integral numbers; a whole-number float is passed to the backend as an int. `maxiter`, `maxfun` and `n_runs` are at least 1 and `seed` at least 0 [service.py:_integer_option, _with_integer_options, _validate_options].
- Constraints are validated before the solve. The global searches do not take them; only a local method of SLSQP, COBYLA, COBYQA or trust-constr optimises against them, and with any other (or `None`) a `UserWarning` says that infeasible candidates are only dropped [service.py:run_multistart_minimisation, _warn_of_unheld_constraints] [feasibility.py:validate_constraints].
- `args` and `constraints` come from the problem and are not options. The RBF `kernel` must be one scipy's `RBFInterpolator` takes, CMA-ES `popsize` at least 4 and `sigma0` finite and positive; none is clamped or swallowed by a backend [service.py:_validate_method_options].
- The backend is asked for `4 * max_minima` basins, because infeasible and non-finite ones are dropped before the list is cut to `max_minima` [service.py:run_multistart_minimisation].
- Candidates are ordered by objective, then coordinates; non-finite ones are skipped, and all-non-finite output raises `InvalidObjectiveValueError` (dual annealing raises it when scipy stops on an objective that is never finite), and `NoOptimisationCandidatesError` is raised when no finite, in-bounds, constraint-feasible candidate remains [models.py:OptimisationCandidate] [service.py:_normalise_candidates] [service.py:run_multistart_minimisation].
- `feasibility_tolerance` is not part of `to_backend_kwargs`; the service passes it separately [models.py:OptimisationOptions] [service.py:run_multistart_minimisation].
- `maxfun` caps the objective calls of each search run (BO, RBF and CMA-ES take `maxfevals` in its place when given, even when larger); the local polish of the clustered candidates is not counted, so with the default SLSQP polish `maxfun=50` made 399 to 1,248 calls per run in the review. `OptimisationResult` does not say whether a run stopped at its budget [candidates.py:_polish_candidates] [models.py:OptimisationResult].
- A polish is kept only if it succeeds, is finite, and is not less feasible or (when equally feasible) worse than its start; only numerical solver errors are swallowed [candidates.py:_polish_single_candidate].
- Clustering normalises by the bound span and treats a zero span as one [candidates.py:_cluster_candidates].
- A `TaskScopedObjective` gets `for_task` calls in the parent in task order, runs each copy serially or in a worker, and receives every `task_report()` through `merge_task_reports` in task order [execution.py:_run_objective_tasks].
- An exception raised by the objective propagates unchanged, whether it ran in a worker or this process, and only once tasks already running in workers have finished [execution.py:_map_in_process_pool] [execution.py:_map_with_late_pool].
- Under spawn and forkserver a batch runs in this process until `_POOL_PATIENCE_SECONDS` (1 s) pass, because each worker imports OpenPinch before its first task, which costs seconds. Only then does a pool of `workers - 1` start, this process being the other worker, and a worker gets a task only after it has finished importing, so a batch is never held up by importing workers. A batch shorter than a worker's import (10 to 12 s seen on a loaded spawn machine) is therefore run almost wholly in this process: the review measured workers running 2 of 20 tasks for CMA-ES and none for the other backends [execution.py:_map_with_late_pool].
- Under fork, workers start in milliseconds, so a batch of two or more tasks starts its pool at once. Forking is safe here only because no objective run in these pools starts a MILP solver: a forked worker hangs in HiGHS once the parent has solved with it. HEN synthesis, which does, never forks [execution.py:_map_in_process_pool] [../analysis/heat_exchanger_networks/execution/executor.py:_process_pool].
- Results keep task order and do not depend on where a task ran: each task is independent, and workers get tasks pickled when the batch began, before this process changes any state they share. A task the pool lost, or that its shutdown cancelled before it started, reruns in this process [execution.py:_map_with_late_pool].

## Side Effects
- Spawns `ProcessPoolExecutor` workers; falls back to serial execution on Emscripten, an unpicklable task, a pool that cannot start or breaks, a `__main__` script with no main guard, or a `__main__` with no spec name whose `__file__` names no file, such as `<stdin>` [execution.py:_pool_worker_count] [execution.py:_map_in_process_pool] [execution.py:_map_with_late_pool].
- Under spawn and forkserver, starts a timer thread per batch, which outlives the batch if a pool it started is not up yet; that thread starts, feeds and stops the pool, while objectives still run on the calling thread [execution.py:_map_with_late_pool].
- A batch can return while its pool's workers are still importing; they then exit by themselves, so interpreter exit can wait for them for up to the import time [execution.py:_map_with_late_pool].
- Checks that the main script file exists, then reads and parses it to look for a main guard, when the start method (the caller's `start_method`, else the interpreter's) is not fork. A main module run with `python -m` from a zip is read through its loader instead [execution.py:_main_module_blocks_workers].
- Logs warnings and debug messages through `logging` [execution.py:_map_in_process_pool] [candidates.py:_polish_single_candidate].
- Calls `scipy.optimize.minimize` for polishing [candidates.py:_polish_single_candidate].
- `merge_task_reports` mutates the caller's objective [execution.py:_run_objective_tasks].

## Verification
- Run: `uv run --no-sync pytest tests/optimisation`
