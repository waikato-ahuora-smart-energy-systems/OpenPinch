"""Execution primitives shared by scalar optimisation backends."""

from __future__ import annotations

import ast
import logging
import multiprocessing
import os
import pickle
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from functools import partial
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

# Raised while a pool starts or tasks are submitted: the objective has not run.
_POOL_STARTUP_ERRORS = (OSError, RuntimeError)

# Spawn and forkserver workers import OpenPinch (seconds) before their first
# task, so a batch shorter than this never starts a pool.
_POOL_PATIENCE_SECONDS = 1.0


TaskPhase = Literal["search", "polish"]


@runtime_checkable
class TaskScopedObjective(Protocol):
    """Objective whose mutable state is scoped to one optimiser task.

    For a batch of ``count`` tasks the optimiser calls ``for_task(index,
    count, phase=...)`` in the parent, runs task ``index`` with that copy
    (serially or in a worker process), and finally passes every copy's
    ``task_report()`` to ``merge_task_reports`` in task order. Serial and
    pooled runs therefore see identical objective state. ``phase`` is
    ``"search"`` for the global-search runs and ``"polish"`` for the local
    polish of their best candidates, so a budgeted objective can keep some
    capacity back for polishing.
    """

    def __call__(self, x, *args) -> float: ...

    def for_task(
        self, index: int, count: int, *, phase: TaskPhase = "search"
    ) -> TaskScopedObjective: ...

    def task_report(self) -> object: ...

    def merge_task_reports(self, reports: Sequence[object]) -> None: ...


def _is_picklable(obj: object) -> bool:
    """Return whether ``obj`` can be sent to a process-pool worker."""
    try:
        ForkingPickler.dumps(obj)
    except Exception:
        # Whatever pickling raises, the object cannot reach a worker.
        return False
    return True


def _is_main_guard(node: ast.stmt) -> bool:
    """Return whether ``node`` is ``if __name__ == "__main__":``."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    operands = (test.left, *test.comparators)
    return (
        len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and any(
            isinstance(item, ast.Name) and item.id == "__name__" for item in operands
        )
        and any(
            isinstance(item, ast.Constant) and item.value == "__main__"
            for item in operands
        )
    )


def _main_module_blocks_workers(start_method: str | None = None) -> str | None:
    """Return why spawned workers cannot run the main module, or ``None``.

    ``start_method`` is the one the workers start by, by default the
    interpreter's.

    Under the spawn and forkserver start methods each worker runs the main
    module again from its ``__file__``. A script with no main guard then
    repeats its whole run in every worker, and a main module read from
    stdin or a string (``__file__`` of ``"<stdin>"``) cannot be rerun at
    all. A main module with no ``__file__`` (Jupyter, ``python -c``) is not
    rerun. One with a spec name (``python -m``, a zipapp) is imported by
    that name, so its path need not be a file: a ``__main__`` name is not
    rerun, and any other is rerun from the source its loader gives.
    """
    if (start_method or multiprocessing.get_start_method()) == "fork":
        return None
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if not path:
        return None
    spec = getattr(main, "__spec__", None)
    name = getattr(spec, "name", None)
    if name is None and not Path(path).is_file():
        return (
            f"worker processes cannot rerun the main module from {path!r}. "
            "Run the code from a script file or a notebook to use worker "
            "processes."
        )
    if not str(path).endswith(".py"):
        return None
    try:
        source = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # ``python -m mod`` from a zip: workers rerun ``mod`` by name.
        if name is None or name == "__main__" or name.endswith(".__main__"):
            return None
        try:
            source = spec.loader.get_source(name)
        except (AttributeError, ImportError, OSError, UnicodeDecodeError):
            return None
        if source is None:
            return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    if any(_is_main_guard(node) for node in tree.body):
        return None
    return (
        "the main script has no main guard, so every worker process would "
        "rerun it. Put the script's entry code under "
        '`if __name__ == "__main__":` to use worker processes.'
    )


def _pool_worker_count(requested: int, task_count: int) -> int:
    """Return the worker processes to start; 1 means run serially."""
    if sys.platform == "emscripten":
        # Pyodide has no process pools.
        return 1
    workers = min(int(requested), task_count, os.cpu_count() or 1)
    if workers > 1 and (reason := _main_module_blocks_workers()):
        logger.warning("Running optimisation tasks serially: %s", reason)
        return 1
    return workers


def _worker_ready() -> None:
    """Do nothing; a worker that returns this has finished importing."""


def _run_pickled_task(payload: bytes) -> object:
    fn, item = pickle.loads(payload)
    return fn(item)


def _map_with_late_pool(
    fn: Callable,
    items: list,
    *,
    workers: int,
    pool_executor_cls,
    broken_pool_exc,
) -> list:
    """Return ``[fn(item) for item in items]``, with a pool only for slow batches.

    This process runs the tasks in order. If some remain after
    ``_POOL_PATIENCE_SECONDS``, a timer thread starts a pool of ``workers - 1``
    and gives each worker a task once it has finished importing, so importing
    workers never hold a task up. Tasks a broken pool lost, or that its shutdown
    cancelled before they started, rerun here.
    """
    # Pickled now: a task running here may change state the others share.
    try:
        payloads = [bytes(ForkingPickler.dumps((fn, item))) for item in items]
    except Exception:
        # Whatever pickling raises, the task cannot reach a worker.
        logger.debug("Optimisation task is not picklable; running serially.")
        return [fn(item) for item in items]
    lock = threading.Lock()
    unclaimed = deque(range(len(items)))
    futures: dict[int, Future] = {}
    free_workers = threading.Semaphore(0)

    def free_a_worker(_finished: Future) -> None:
        # Only this: a breaking pool calls back holding a lock that submit needs.
        free_workers.release()

    def run_pool() -> None:
        with lock:
            size = min(workers - 1, len(unclaimed))
        if size < 1:
            return
        pool = None
        try:
            pool = pool_executor_cls(max_workers=size)
            for _ in range(size):
                pool.submit(_worker_ready).add_done_callback(free_a_worker)
            while True:
                free_workers.acquire()
                with lock:
                    if not unclaimed:
                        return
                    # Left unclaimed if this raises, so this process takes it.
                    future = pool.submit(_run_pickled_task, payloads[unclaimed[0]])
                    futures[unclaimed.popleft()] = future
                future.add_done_callback(free_a_worker)
        except _POOL_STARTUP_ERRORS as exc:
            logger.warning(
                "Process pool unavailable (%s); running tasks serially.", exc
            )
        finally:
            if pool is not None:
                # Workers still importing finish that and exit by themselves.
                pool.shutdown(wait=False, cancel_futures=True)

    def next_index() -> int | None:
        with lock:
            return unclaimed.popleft() if unclaimed else None

    timer = threading.Timer(_POOL_PATIENCE_SECONDS, run_pool)
    timer.start()
    results: dict[int, object] = {}
    try:
        while (index := next_index()) is not None:
            results[index] = fn(items[index])
        with lock:
            unclaimed.clear()
            in_pool = sorted(futures.items())
        reason = None
        for index, future in in_pool:
            try:
                results[index] = future.result()
            except CancelledError:
                # An objective's own CancelledError is not a cancelled future.
                if not future.cancelled():
                    raise
                # run_pool shut the pool down before this task started.
                continue
            except broken_pool_exc as exc:
                reason = exc
        if reason is not None:
            logger.warning(
                "Process pool unavailable (%s); running tasks serially.", reason
            )
        for index, item in enumerate(items):
            if index not in results:
                results[index] = fn(item)
    finally:
        # Not joined: starting a first forkserver worker blocks until the server
        # has imported the main script. run_pool stops the pool when that ends.
        timer.cancel()
        with lock:
            unclaimed.clear()
            submitted = list(futures.values())
        free_workers.release()
        # An exception must not leave tasks running after the caller has it. Not
        # concurrent.futures.wait: it never returns for a future shutdown cancelled.
        for future in submitted:
            with suppress(CancelledError):
                future.exception()
    return [results[index] for index in range(len(items))]


def _map_in_process_pool(
    fn: Callable,
    items: Sequence,
    *,
    max_workers: int,
    pool_executor_cls=ProcessPoolExecutor,
    broken_pool_exc=BrokenProcessPool,
) -> list:
    """Return ``[fn(item) for item in items]``, in a process pool when possible.

    The pool is skipped when one worker suffices or ``fn`` cannot be pickled,
    and abandoned for a serial rerun when it cannot start or breaks. An
    exception raised by ``fn`` itself propagates unchanged.
    """
    items = list(items)
    workers = _pool_worker_count(max_workers, len(items))
    if workers <= 1:
        return [fn(item) for item in items]
    # Items of one batch share their types, so the first stands for the rest.
    if not _is_picklable((fn, items[0])):
        logger.debug("Optimisation task is not picklable; running serially.")
        return [fn(item) for item in items]

    if multiprocessing.get_start_method() != "fork":
        return _map_with_late_pool(
            fn,
            items,
            workers=workers,
            pool_executor_cls=pool_executor_cls,
            broken_pool_exc=broken_pool_exc,
        )

    started = False
    try:
        with pool_executor_cls(max_workers=workers) as pool:
            pending = pool.map(fn, items)
            started = True
            return list(pending)
    except broken_pool_exc as exc:
        reason = exc
    except _POOL_STARTUP_ERRORS as exc:
        if started:
            raise
        reason = exc
    logger.warning("Process pool unavailable (%s); running tasks serially.", reason)
    return [fn(item) for item in items]


def _call_with_task_objective(task: Callable, item_and_func: tuple) -> object:
    item, func = item_and_func
    return task(item, func=func)


def _call_with_scoped_objective(task: Callable, item_and_func: tuple) -> tuple:
    item, func = item_and_func
    return task(item, func=func), func.task_report()


def _run_objective_tasks(
    task: Callable,
    items: Iterable,
    *,
    func: Callable,
    max_workers: int,
    phase: TaskPhase = "search",
    pool_executor_cls=ProcessPoolExecutor,
    broken_pool_exc=BrokenProcessPool,
) -> list:
    """Return ``task(item, func=...)`` for each item, scoping ``func`` per task."""
    items = list(items)
    if not isinstance(func, TaskScopedObjective):
        return _map_in_process_pool(
            partial(_call_with_task_objective, task),
            [(item, func) for item in items],
            max_workers=max_workers,
            pool_executor_cls=pool_executor_cls,
            broken_pool_exc=broken_pool_exc,
        )

    count = len(items)
    outputs = _map_in_process_pool(
        partial(_call_with_scoped_objective, task),
        [
            (item, func.for_task(index, count, phase=phase))
            for index, item in enumerate(items)
        ],
        max_workers=max_workers,
        pool_executor_cls=pool_executor_cls,
        broken_pool_exc=broken_pool_exc,
    )
    func.merge_task_reports([report for _, report in outputs])
    return [result for result, _ in outputs]


def _collect_candidates_in_parallel(
    run_fn: Callable[..., tuple[list[np.ndarray], list[float]]],
    n_runs: int,
    pool_executor_cls=ProcessPoolExecutor,
    broken_pool_exc=BrokenProcessPool,
    func: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute backend runs in parallel, falling back for process limitations.

    With ``func`` given, each run is called as ``run_fn(run, func=...)`` so a
    :class:`TaskScopedObjective` gets one scoped copy per run.
    """
    all_x: list[np.ndarray] = []
    all_f: list[float] = []
    run_count = max(1, int(n_runs))

    if func is None:
        run_results = _map_in_process_pool(
            run_fn,
            range(run_count),
            max_workers=run_count,
            pool_executor_cls=pool_executor_cls,
            broken_pool_exc=broken_pool_exc,
        )
    else:
        run_results = _run_objective_tasks(
            run_fn,
            range(run_count),
            func=func,
            max_workers=run_count,
            pool_executor_cls=pool_executor_cls,
            broken_pool_exc=broken_pool_exc,
        )

    for run_minima_x, run_minima_f in run_results:
        all_x.extend(run_minima_x)
        all_f.extend(run_minima_f)

    return np.asarray(all_x), np.asarray(all_f)


__all__ = ["TaskPhase", "TaskScopedObjective", "_collect_candidates_in_parallel"]
