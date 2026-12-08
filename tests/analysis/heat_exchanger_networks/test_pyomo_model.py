"""Native Pyomo model builder used by the pinch-design models."""

from __future__ import annotations

from pathlib import Path

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import (
    PyomoModel,
)

pyo = pytest.importorskip("pyomo.environ")

pytestmark = pytest.mark.synthesis


def test_var_has_its_bounds_start_value_and_domain():
    model = PyomoModel()

    duty = model.Var(value=2.0, lb=0.0, ub=10.0)
    binary = model.Var(value=1, lb=0, ub=1, integer=True)

    assert duty.value == pytest.approx(2.0)
    assert (duty.lb, duty.ub) == (0.0, 10.0)
    assert duty.domain is pyo.Reals
    assert binary.domain is pyo.Integers
    assert (binary.lb, binary.ub) == (0, 1)


def test_param_is_a_fixed_value_that_can_be_changed():
    model = PyomoModel()

    selector = model.Param(value=1.0)
    selector.fix(0.0)

    assert selector.fixed
    assert pyo.value(selector) == pytest.approx(0.0)


def test_params_come_from_preallocated_blocks_and_unused_entries_stay_out(
    tmp_path,
):
    # Adding to a VarList one parameter at a time cost several seconds per
    # large design; parameters are handed out from blocks allocated ahead.
    model = PyomoModel()
    x = model.Var(value=1.0, lb=0.0, ub=5.0)
    parameters = [model.Param(value=float(index)) for index in range(3)]
    model.Equation(x >= parameters[2])
    model.Minimize(x)

    block = parameters[0].parent_component()
    assert all(parameter.parent_component() is block for parameter in parameters)
    assert len(block) > len(parameters)
    assert [pyo.value(parameter) for parameter in parameters] == [0.0, 1.0, 2.0]
    assert all(parameter.fixed for parameter in parameters)
    model.model.write(str(tmp_path / "model.nl"))


def test_a_parameter_block_is_fixed_as_a_whole_when_allocated():
    # Fixing each parameter as it is handed out cost about a microsecond
    # apiece, several seconds over a pulp mill design's 14 million
    # parameters; fixing the block at once is ten times cheaper.
    model = PyomoModel()

    parameter = model.Param(value=2.0)

    block = parameter.parent_component()
    assert all(entry.fixed for entry in block.values())
    assert pyo.value(parameter) == pytest.approx(2.0)


def test_building_a_model_looks_pyomo_up_only_once(monkeypatch):
    # Looking the module up on every variable cost about a second per pulp
    # mill design.
    from OpenPinch.analysis.heat_exchanger_networks.solver import pyomo_model

    model = PyomoModel()
    monkeypatch.setattr(pyomo_model, "_pyomo", lambda: pytest.fail("looked up"))

    x = model.Var(value=1.0, lb=0.0, ub=5.0)
    z = model.Var(value=1, lb=0, ub=1, integer=True)
    parameters = [model.Param(value=float(index)) for index in range(100)]
    model.Equation(x <= model.sum([z, *parameters]))
    model.Minimize(x)

    assert z.domain is pyo.Integers


def test_equations_become_constraints_of_the_model():
    model = PyomoModel()
    x = model.Var(value=0.0, lb=0.0, ub=5.0)
    y = model.Var(value=0.0, lb=0.0, ub=5.0)

    model.Equation(x + y >= 4)
    model.Equations([x <= 3, y <= 3])

    constraints = list(model.model.component_data_objects(pyo.Constraint))
    assert len(constraints) == 3


def test_model_has_exactly_one_objective():
    model = PyomoModel()
    x = model.Var(value=0.0, lb=0.0, ub=5.0)

    model.Maximize(x)

    objectives = list(model.model.component_data_objects(pyo.Objective))
    assert len(objectives) == 1
    assert objectives[0].sense == pyo.maximize
    # Solvers reading a model with two objectives silently use only the
    # first, so a second one is an error rather than a dropped term.
    with pytest.raises(ValueError, match="one objective"):
        model.Minimize(x)


def test_sum_of_many_terms_builds_without_recursion(caplog):
    model = PyomoModel()
    terms = [model.Var(value=1.0) for _ in range(5000)]

    with caplog.at_level("WARNING", logger="pyomo"):
        total = model.sum(terms)
    assert "deprecated" not in caplog.text
    model.Equation(total >= 0)

    assert pyo.value(total) == pytest.approx(5000.0)


def test_intermediate_is_the_expression_itself():
    model = PyomoModel()
    x = model.Var(value=3.0)

    doubled = model.Intermediate(2 * x)

    assert pyo.value(doubled) == pytest.approx(6.0)


def _solver_available(solver_name: str) -> bool:
    try:
        backend.require_solver_backend(solver_name)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _bounded_model(lower_sum: float) -> tuple[PyomoModel, object, object]:
    model = PyomoModel()
    x = model.Var(value=1.0, lb=0.0, ub=10.0)
    y = model.Var(value=1.0, lb=0.0, ub=10.0)
    model.Equation(x + y >= lower_sum)
    model.Minimize(x + 3 * y)
    return model, x, y


@pytest.mark.solver
# A string condition is evaluated when the test runs, so collecting this module
# does not import the solver packages.
@pytest.mark.skipif(
    "not _solver_available('ipopt-pyomo')", reason="needs the ipopt binary"
)
def test_pyomo_solve_loads_values_and_records_the_run():
    model, x, y = _bounded_model(4.0)

    backend.configure_pyomo_solver(model, "ipopt-pyomo")
    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.failure_reason is None
    assert run.status == 1
    assert run.termination_condition == "optimal"
    assert run.converged
    assert run.objective_value == pytest.approx(4.0, abs=1e-6)
    assert x.value == pytest.approx(4.0, abs=1e-6)
    assert y.value == pytest.approx(0.0, abs=1e-6)


@pytest.mark.solver
@pytest.mark.skipif(
    "not _solver_available('ipopt-pyomo')", reason="needs the ipopt binary"
)
def test_pyomo_solve_reports_an_infeasible_model_as_failed():
    model, _x, _y = _bounded_model(40.0)

    backend.configure_pyomo_solver(model, "ipopt-pyomo")
    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.status == 0
    assert "infeasible" in run.failure_reason


@pytest.mark.solver
@pytest.mark.skipif("not _solver_available('couenne')", reason="needs couenne")
def test_pyomo_solver_options_go_to_an_option_file_removed_on_cleanup():
    model, x, _y = _bounded_model(4.0)

    run = backend.configure_pyomo_solver(
        model, "couenne", solver_options={"max_iter": 50}
    )
    solved = backend.solve_pyomo_model(model, solver_name="couenne")
    option_file = Path(run.option_file)

    assert option_file.name == "couenne.opt"
    assert option_file.read_text(encoding="utf-8") == (
        "feasibility_bt no\naggressive_fbbt no\noptimality_bt no\nmax_iter 50\n"
    )
    assert solved.failure_reason is None
    assert solved.option_file == run.option_file
    assert x.value == pytest.approx(4.0, abs=1e-6)
    backend.cleanup_model_run_directory(model)
    assert not option_file.parent.exists()


@pytest.mark.parametrize("termination", ["noSolution", "unbounded"])
def test_pyomo_solve_without_a_solution_is_failed(monkeypatch, termination):
    # A warning that carries no solution must not be read as a solved network:
    # the variables would still hold their start values.
    model, _x, _y = _bounded_model(4.0)
    results = type(
        "Results",
        (),
        {"solver": type("Solver", (), {"status": "warning"})()},
    )()
    results.solver.termination_condition = termination

    class _Solver:
        def solve(self, *_args, **_kwargs):
            return results

    monkeypatch.setattr(pyo, "SolverFactory", lambda _name: _Solver())

    run = backend.solve_pyomo_model(model, solver_name="couenne")

    assert run.status == 0
    assert run.objective_value is None
    assert termination in run.failure_reason


@pytest.mark.parametrize("termination", ["maxIterations", "maxTimeLimit", "unknown"])
def test_an_early_stop_without_a_solution_is_failed(monkeypatch, termination):
    # Couenne or Ipopt stopping early before finding a point returns no
    # solution; the variables would still hold their start values.
    model, _x, _y = _bounded_model(4.0)
    results = type(
        "Results",
        (),
        {"solver": type("Solver", (), {"status": "warning"})()},
    )()
    results.solver.termination_condition = termination
    results.problem = type("Problem", (), {"upper_bound": float("inf")})()
    results.solution = []

    class _Solver:
        options: dict = {}

        def solve(self, *_args, **_kwargs):
            return results

    monkeypatch.setattr(pyo, "SolverFactory", lambda _name: _Solver())

    run = backend.solve_pyomo_model(model, solver_name="couenne")

    assert run.status == 0
    assert run.objective_value is None
    assert termination in run.failure_reason


@pytest.mark.parametrize(
    ("solver_name", "binary"), [("ipopt-pyomo", "ipopt"), ("couenne", "couenne")]
)
def test_a_solve_runs_the_executable_its_configuration_found(
    monkeypatch, solver_name, binary
):
    # Importing IDAES (to look for Couenne) puts its older Ipopt first on
    # PATH, so the solve must not look the executable up on PATH again.
    model, _x, _y = _bounded_model(4.0)
    seen = {}

    class _Solver:
        options: dict = {}

        def solve(self, *_args, **_kwargs):
            raise RuntimeError("not solved")

    def factory(_name, **kwargs):
        seen.update(kwargs)
        return _Solver()

    monkeypatch.setattr(
        backend, "require_solver_backend", lambda _name: f"/opt/bin/{binary}"
    )
    monkeypatch.setattr(backend, "_require_pyomo_solver_available", lambda *_a: None)
    monkeypatch.setattr(pyo, "SolverFactory", factory)

    backend.configure_pyomo_solver(model, solver_name)
    backend.solve_pyomo_model(model, solver_name=solver_name)
    backend.cleanup_model_run_directory(model)

    assert seen["executable"] == f"/opt/bin/{binary}"


@pytest.mark.solver
@pytest.mark.skipif(
    "not _solver_available('ipopt-pyomo')", reason="needs the ipopt binary"
)
def test_an_iteration_limited_ipopt_solve_keeps_its_point():
    model, x, _y = _bounded_model(4.0)

    backend.configure_pyomo_solver(model, "ipopt-pyomo", solver_options={"max_iter": 1})
    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.termination_condition == "maxIterations"
    assert run.status == 1
    assert not run.converged
    assert x.value is not None


def _highs_available() -> bool:
    return _solver_available("highs")


def _binary_model() -> tuple[PyomoModel, object, object]:
    # Covering a demand of 3 needs the unit switched on.
    model = PyomoModel()
    duty = model.Var(value=0.0, lb=0.0, ub=10.0)
    unit = model.Var(value=0, lb=0, ub=1, integer=True)
    model.Equation(duty >= 3.0)
    model.Equation(duty <= 10.0 * unit)
    model.Minimize(duty + 0.5 * unit)
    return model, duty, unit


def test_highs_needs_highspy_and_no_solver_binary(monkeypatch):
    def missing_binary(binary_name: str, *, purpose: str | None = None) -> str:
        raise MissingSynthesisSolverError(f"{binary_name} is missing")

    monkeypatch.setattr(backend, "require_solver_binary", missing_binary)
    monkeypatch.setattr(
        backend,
        "require_synthesis_dependency",
        lambda import_name, **_kwargs: (
            pytest.fail(import_name)
            if import_name == "highspy"
            else pytest.importorskip(import_name)
        ),
    )

    with pytest.raises(pytest.fail.Exception, match="highspy"):
        backend.require_solver_backend("highs")


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_highs_solves_a_milp_with_options_and_no_option_file():
    model, duty, unit = _binary_model()

    run = backend.configure_pyomo_solver(
        model, "highs", solver_options={"time_limit": 30.0}
    )
    solved = backend.solve_pyomo_model(model, solver_name="highs")

    assert run.option_file is None
    assert model._path is None
    assert solved.failure_reason is None
    assert solved.status == 1
    assert solved.termination_condition == "optimal"
    assert solved.solver_options == {"time_limit": 30.0}
    assert solved.objective_value == pytest.approx(3.5)
    assert (duty.value, unit.value) == pytest.approx((3.0, 1.0))


def test_is_linear_checks_constraints_and_objective():
    model = PyomoModel()
    x = model.Var(value=1.0, lb=0.0, ub=5.0)
    z = model.Var(value=1, lb=0, ub=1, integer=True)
    fixed = model.Param(value=2.0)
    model.Equation(x <= 5.0 * z)
    # A fixed parameter times a variable is still linear.
    model.Equation(fixed * x >= 1.0)
    model.Minimize(x)

    assert model.is_linear()

    model.Equation(x * (1 - z) == 0.0)

    assert not model.is_linear()


@pytest.mark.parametrize(
    ("user_options", "expected"),
    [
        # An acceptable level of 1e-4 over 5 iterations made Nine-stream's
        # failing evolution solves converge (25/30 to 30/30) with the same
        # networks; the 120 s time cap is a guard, never reached in the
        # EVM benchmark (2026-11-15). It is CPU time since row 10.4: a wall-clock
        # cap cut solves short under load (review finding 10). tol 1e-6 did as well, but made a duty
        # optimisation's restoration fail and a Four-stream network dearer.
        (
            None,
            {
                "bound_push": 1e-6,
                "bound_frac": 1e-6,
                "acceptable_tol": 1e-4,
                "acceptable_iter": 5,
                "max_cpu_time": 120.0,
            },
        ),
        (
            {"bound_push": 1e-2, "max_iter": 50},
            {
                "bound_push": 1e-2,
                "bound_frac": 1e-6,
                "acceptable_tol": 1e-4,
                "acceptable_iter": 5,
                "max_cpu_time": 120.0,
                "max_iter": 50,
            },
        ),
    ],
)
def test_ipopt_pyomo_starts_close_to_its_bounds_by_default(
    monkeypatch, user_options, expected
):
    # Ipopt's default push of 1e-2 is relative to the bound, about 3.5 K at
    # 350 K, which moves warm-started temperatures off their solved values.
    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    monkeypatch.setattr(backend, "_require_pyomo_solver_available", lambda *_args: None)
    model, _x, _y = _bounded_model(4.0)

    run = backend.configure_pyomo_solver(
        model, "ipopt-pyomo", solver_options=user_options
    )

    assert run.solver_options == expected
    # Options go on Ipopt's command line, so parallel evolution solves need
    # no option file and no working-directory lock.
    assert run.option_file is None
    assert model._path is None


def _requirements(monkeypatch, solver_name: str) -> list[str]:
    """The packages and executables ``solver_name`` asks for."""
    asked: list[str] = []

    def binary(binary_name: str, *, purpose: str | None = None) -> str:
        asked.append(f"binary {binary_name}")
        return f"/bin/{binary_name}"

    def dependency(import_name: str, **_kwargs):
        asked.append(f"module {import_name}")

    monkeypatch.setattr(backend, "require_solver_binary", binary)
    monkeypatch.setattr(backend, "require_synthesis_dependency", dependency)
    backend.require_solver_backend(solver_name)
    return asked


def test_mindtpy_needs_highs_and_the_ipopt_binary(monkeypatch):
    # Outer approximation: HiGHS solves the MILP masters, Ipopt the NLPs.
    assert _requirements(monkeypatch, "mindtpy") == [
        "module highspy",
        "binary ipopt",
        "module pyomo.environ",
    ]


def test_mindtpy_keeps_integers():
    assert "mindtpy" in backend.INTEGER_SOLVERS


def test_scip_is_no_longer_a_solver():
    with pytest.raises(backend.MissingSynthesisSolverError, match="'scip'"):
        backend.require_solver_backend("scip")


def _minlp_model() -> tuple[PyomoModel, object]:
    # A cube root, as in the stage-wise area terms, with a binary choice.
    model = PyomoModel()
    x = model.Var(value=2.0, lb=0.1, ub=10.0)
    z = model.Var(value=0, lb=0, ub=1, integer=True)
    model.Equation(x >= 3.0 * z + 1.0)
    model.Equation((x * x) ** (1 / 3) >= 1.5)
    model.Minimize(x + 2.0 * z)
    return model, x


@pytest.mark.solver
@pytest.mark.skipif(
    "not _solver_available('mindtpy')", reason="needs highspy and ipopt"
)
def test_mindtpy_solves_a_minlp_by_outer_approximation():
    model, x = _minlp_model()

    backend.configure_pyomo_solver(model, "mindtpy")
    solved = backend.solve_pyomo_model(model, solver_name="mindtpy")

    assert solved.status == 1
    assert solved.solver_options == {
        "strategy": "OA",
        "mip_solver": "appsi_highs",
        "nlp_solver": "ipopt",
    }
    assert solved.objective_value == pytest.approx(1.5**1.5, rel=1e-4)
    assert x.value == pytest.approx(1.5**1.5, rel=1e-4)


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_marked_model_is_warm_started_from_its_current_values(monkeypatch):
    # A fewest-units re-solve starts from the minimum-utility network, which
    # is feasible, so HiGHS has an incumbent from the start.
    model, duty, unit = _binary_model()
    duty.set_value(3.0)
    unit.set_value(1)
    model.warm_start = True
    seen = {}
    factory = pyo.SolverFactory

    def recording_factory(name):
        solver = factory(name)
        solve = solver.solve

        def recorded(*args, **kwargs):
            seen.update(kwargs)
            return solve(*args, **kwargs)

        solver.solve = recorded
        return solver

    monkeypatch.setattr(pyo, "SolverFactory", recording_factory)
    backend.configure_pyomo_solver(model, "highs")
    solved = backend.solve_pyomo_model(model, solver_name="highs")

    assert seen.get("warmstart") is True
    assert solved.objective_value == pytest.approx(3.5)


@pytest.mark.parametrize(("incumbent", "status"), [(3.5, 1), (None, 0)])
def test_a_time_limited_solve_with_an_incumbent_is_kept(monkeypatch, incumbent, status):
    # HiGHS reports a solve stopped at its time limit as "aborted" even when
    # it found a solution; that solution is usable, though not converged.
    model, _x, _y = _bounded_model(4.0)
    results = type(
        "Results",
        (),
        {"solver": type("Solver", (), {"status": "aborted"})()},
    )()
    results.solver.termination_condition = "maxTimeLimit"
    # Pyomo's HiGHS interface reports the incumbent as the best bound.
    results.problem = type("Problem", (), {"upper_bound": incumbent})()
    results.solution = []

    class _Solver:
        options: dict = {}

        def solve(self, *_args, **_kwargs):
            return results

    monkeypatch.setattr(pyo, "SolverFactory", lambda _name: _Solver())

    run = backend.solve_pyomo_model(model, solver_name="highs")

    assert run.status == status
    assert not run.converged


def _missing_backends(monkeypatch, *missing):
    real = backend.require_solver_backend

    def require(solver_name):
        if solver_name in missing:
            raise backend.MissingSynthesisSolverError(f"{solver_name} missing")
        if solver_name == "mindtpy":
            return
        real(solver_name)

    monkeypatch.setattr(backend, "require_solver_backend", require)


def test_a_missing_default_couenne_falls_back_to_mindtpy(monkeypatch):
    # Couenne is an optional extra; MindtPy needs only HiGHS and Ipopt,
    # which come with the synthesis extra.
    _missing_backends(monkeypatch, "couenne")

    with pytest.warns(RuntimeWarning, match="couenne.*mindtpy"):
        solver = backend.stage_solver("couenne", default="couenne")

    assert solver == "mindtpy"


def test_an_explicit_stage_solver_is_kept_even_when_missing(monkeypatch):
    _missing_backends(monkeypatch, "couenne", "highs")

    assert backend.stage_solver("couenne", default="highs") == "couenne"


def test_an_installed_default_stage_solver_is_kept(monkeypatch):
    _missing_backends(monkeypatch)
    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)

    assert backend.stage_solver("highs", default="highs") == "highs"


def test_a_missing_default_is_kept_when_mindtpy_is_missing_too(monkeypatch, recwarn):
    # Without MindtPy there is nothing to fall back to: the configured solver
    # stays, so the missing-Couenne skip to network evolution still applies.
    _missing_backends(monkeypatch, "couenne")
    real = backend.require_solver_backend

    def require(solver_name):
        if solver_name == "mindtpy":
            raise backend.MissingSynthesisDependencyError("highspy missing")
        real(solver_name)

    monkeypatch.setattr(backend, "require_solver_backend", require)

    assert backend.stage_solver("couenne", default="couenne") == "couenne"
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_a_constraint_has_no_dual_until_duals_are_imported_and_solved():
    model = PyomoModel()
    x = model.Var(value=1.0, lb=0.0)
    constraint = model.Equation(x >= 1.0)

    assert model.dual(constraint) is None
    model.import_duals()
    assert model.dual(constraint) is None


@pytest.mark.solver
@pytest.mark.skipif(
    "not _solver_available('ipopt-pyomo')", reason="needs the ipopt binary"
)
def test_ipopt_returns_the_dual_of_a_binding_constraint():
    model = PyomoModel()
    x = model.Var(value=1.0, lb=0.0, ub=10.0)
    y = model.Var(value=1.0, lb=0.0, ub=10.0)
    binding = model.Equation(x + y >= 4.0)
    slack = model.Equation(x <= 9.0)
    model.Minimize(x + 3 * y)
    model.import_duals()

    backend.configure_pyomo_solver(model, "ipopt-pyomo")
    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.converged
    # Raising the bound by 1 raises the cost by 1 (x carries it).
    assert abs(model.dual(binding)) == pytest.approx(1.0, abs=1e-6)
    assert model.dual(slack) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("builder", ["Var", "Param", "Intermediate"])
def test_model_components_take_no_name(builder):
    # Names were never stored, yet building their strings cost about 4 s of
    # CPU per pulp mill design.
    model = PyomoModel()
    arguments = {"Intermediate": (1.0,)}.get(builder, ())

    with pytest.raises(TypeError, match="name"):
        getattr(model, builder)(*arguments, name="unused")


def test_variables_come_from_preallocated_blocks_and_unused_entries_stay_out(
    tmp_path,
):
    # Adding to a VarList one variable at a time cost about 1.2 us more per
    # variable than handing out entries of a block, several seconds over a
    # pulp mill design's 3 million variables.
    model = PyomoModel()
    variables = [model.Var(value=float(index), lb=0.0, ub=5.0) for index in range(3)]
    binary = model.Var(value=1, lb=0, ub=1, integer=True)
    model.Equation(variables[2] + binary >= 1)
    model.Minimize(variables[2])

    block = variables[0].parent_component()
    assert all(entry.parent_component() is block for entry in [*variables, binary])
    assert len(block) > len(variables) + 1
    assert [variable.value for variable in variables] == [0.0, 1.0, 2.0]
    assert binary.domain is pyo.Integers
    assert block[len(variables) + 1].domain is pyo.Reals
    model.model.write(str(tmp_path / "model.nl"))
    # The NL header's second line starts with the variable count.
    header = (tmp_path / "model.nl").read_text().splitlines()[1].split()
    assert int(header[0]) == 2


def test_a_wall_clock_stop_is_recorded_as_a_time_limit(monkeypatch):
    # Review finding 76 (G-HENS-10b): Pyomo reads every limit stop of an ASL
    # solver (codes 400 to 499) as maxIterations, so Ipopt's wall-clock stop
    # was recorded and reported as an iteration limit. Its message says which.
    model, _x, _y = _bounded_model(4.0)
    results = type(
        "Results",
        (),
        {"solver": type("Solver", (), {"status": "warning"})()},
    )()
    results.solver.termination_condition = "maxIterations"
    results.solver.message = "Ipopt 3.14.17: Maximum Wallclock Time Exceeded."
    results.problem = type("Problem", (), {"upper_bound": float("inf")})()
    results.solution = []

    class _Solver:
        options: dict = {}

        def solve(self, *_args, **_kwargs):
            return results

    monkeypatch.setattr(pyo, "SolverFactory", lambda _name: _Solver())

    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.termination_condition == "maxTimeLimit"
