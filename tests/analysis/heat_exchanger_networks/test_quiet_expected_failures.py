"""A model expecting failures keeps Pyomo's load warning off the console.

Each failed evolution trial printed Pyomo's "Loading a SolverResults object
with a warning status" block; a design run's console was full of them.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.models._base import execution
from OpenPinch.analysis.heat_exchanger_networks.solver import backend


def _failing_solve(model, *, solver_name):
    logging.getLogger("pyomo.core").warning(
        "Loading a SolverResults object with a warning status into model"
    )
    return backend.SolverRun(
        name=solver_name,
        extension="pyomo",
        status=0,
        objective_value=None,
        solve_time=0.0,
        failure_reason="Solver termination condition: infeasible",
    )


def test_a_model_expecting_failures_drops_pyomos_load_warning(monkeypatch, caplog):
    monkeypatch.setattr(backend, "solve_pyomo_model", _failing_solve)
    model = SimpleNamespace(
        name="trial",
        solver="ipopt",
        m=SimpleNamespace(_path=None),
        failure_log_level=logging.DEBUG,
    )

    with caplog.at_level(logging.WARNING, logger="pyomo.core"):
        execution._solve_and_post_process(model, print_output=False)

    assert model.mSuccess == 0
    assert not [r for r in caplog.records if r.name == "pyomo.core"]


def test_a_model_not_expecting_failures_keeps_pyomos_load_warning(monkeypatch, caplog):
    monkeypatch.setattr(backend, "solve_pyomo_model", _failing_solve)
    model = SimpleNamespace(
        name="design", solver="ipopt", m=SimpleNamespace(_path=None)
    )

    with caplog.at_level(logging.WARNING, logger="pyomo.core"):
        execution._solve_and_post_process(model, print_output=False)

    assert [r for r in caplog.records if r.name == "pyomo.core"]
