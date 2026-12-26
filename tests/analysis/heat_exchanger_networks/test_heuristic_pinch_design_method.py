"""The heuristic pinch design method, the default pinch design method.

Heuristic networks are labelled with their own method, fan out like the
extra PDM networks, seed network evolution and never go to the thermal
derivative method. The MILP pinch design method runs from search depth 2,
when ``HENS_PDM_MILP`` is set, or when ``HENS_HEURISTIC_PDM_NETWORKS`` is 0.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import OpenPinch.analysis.heat_exchanger_networks.targeting.open_hens_method as workflow_module
from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    LocalSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
    FakeSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
    network_structure_signature,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.heuristic_pinch_design_method import (
    build_heuristic_pinch_design_method_tasks,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method import (
    build_network_evolution_method_tasks_from_pinch_design_method,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
    _execute_pinch_design_method_workflow,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerNetworkDesignMethod
from tests.analysis.heat_exchanger_networks.test_full_sequence import (
    _small_payload,
)
from tests.support.paths import REPOSITORY_ROOT

HEURISTIC = HeatExchangerNetworkDesignMethod.HeuristicPinchDesign
MILP = HeatExchangerNetworkDesignMethod.PinchDesign
FOUR_STREAM_JSON = (
    REPOSITORY_ROOT
    / "tests/fixtures/openhens/Four-stream-Yee-and-Grossmann-1990-1.json"
)


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


BASIC_PINCH_JSON = REPOSITORY_ROOT / "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def _small_problem_with_options(options: dict) -> PinchProblem:
    """The small test problem with the default pinch design options."""
    payload = _small_payload()
    del payload["options"]["HENS_HEURISTIC_PDM_NETWORKS"]
    payload["options"] |= options
    return PinchProblem(source=payload, project_name="HENS Demo")


def _pinch_problem(source, options: dict) -> PinchProblem:
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["options"] = payload.get("options", {}) | {
        # The heuristic alone.
        "HENS_SEARCH_DEPTH": 1,
        "HENS_SOLVER_PDM": "highs",
        "HENS_MAX_PARALLEL": 1,
        **options,
    }
    pinch = PinchProblem(source=payload, project_name="heuristic")
    pinch.target.all_heat_integration()
    return pinch


def test_tasks_run_one_per_multiplier_with_the_network_cap():
    settings = replace(
        workflow_settings_from_problem(
            _small_problem_with_options({"HENS_DT_CONT_MULTIPLIERS": [0.5, 1.0]})
        ),
        heuristic_pdm_networks=4,
    )

    tasks = build_heuristic_pinch_design_method_tasks(settings)

    assert [task.method for task in tasks] == [HEURISTIC, HEURISTIC]
    assert [task.dt_cont_multiplier for task in tasks] == [0.5, 1.0]
    assert all(task.settings["heuristic_networks"] == 4 for task in tasks)


def test_the_heuristic_gives_fifty_networks_and_depth_two_adds_the_milp():
    settings = workflow_settings_from_problem(_small_problem_with_options({}))
    shallow = workflow_settings_from_problem(
        _small_problem_with_options({"HENS_SEARCH_DEPTH": 1})
    )

    assert settings.heuristic_pdm_networks == 50
    assert settings.pdm_milp is True
    assert shallow.pdm_milp is False
    assert shallow.runs_milp_pinch_design is False
    assert replace(shallow, pdm_milp=True).runs_milp_pinch_design
    # With no heuristic networks the MILP runs, or there would be no pinch
    # design networks at all.
    assert replace(shallow, heuristic_pdm_networks=0).runs_milp_pinch_design


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_standalone_run_gives_distinct_verified_networks_labelled_heuristic():
    problem = _pinch_problem(
        FOUR_STREAM_JSON, {"HENS_DT_CONT_MULTIPLIERS": [0.6, 1.0, 1.4]}
    )
    settings = workflow_settings_from_problem(problem)

    result = _execute_pinch_design_method_workflow(
        problem, settings, executor=LocalSynthesisExecutor()
    )

    solved = [o for o in result.outcomes if o.status == "success"]
    assert len(solved) >= 2
    assert all(o.task.method == HEURISTIC for o in result.outcomes)
    assert all(o.network.method == HEURISTIC.value for o in solved)
    keys = {
        (o.task.dt_cont_multiplier, network_structure_signature(o.network))
        for o in solved
    }
    assert len(keys) == len(solved)
    for outcome in solved:
        assert verify_network_feasibility(outcome.network) == ()
    assert result.accepted_result.method == HEURISTIC
    assert result.accepted_result.design_method == MILP


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_extra_heuristic_networks_get_their_own_variant_tasks():
    problem = _pinch_problem(BASIC_PINCH_JSON, {"HENS_DT_CONT_MULTIPLIERS": [1.0]})
    executor = LocalSynthesisExecutor()

    result = _execute_pinch_design_method_workflow(
        problem, workflow_settings_from_problem(problem), executor=executor
    )

    variants = [o for o in result.outcomes if "heuristic_variant" in o.task.settings]
    assert variants and all(o.status == "success" for o in variants)
    assert len({o.task.task_id for o in result.outcomes}) == len(result.outcomes)
    for outcome in variants:
        assert outcome.task.task_id in executor.problems_by_task_id


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_heuristic_outcomes_seed_evolution_and_skip_the_derivative_method(depth):
    problem = _small_problem_with_options(
        {"HENS_SEARCH_DEPTH": depth, "HENS_DT_CONT_MULTIPLIERS": [1.0]}
    )
    settings = replace(
        workflow_settings_from_problem(problem), heuristic_pdm_networks=3
    )
    executor = FakeSynthesisExecutor()

    result = workflow_module.execute_open_hens_method(
        problem, settings, executor=executor
    )

    assert (MILP in executor.stage_order) == (depth >= 2)
    heuristic_ids = {t.task_id for t in result.tasks if t.method == HEURISTIC}
    assert heuristic_ids
    evolution_parents = {
        t.parent_task_id
        for t in result.tasks
        if t.method == HeatExchangerNetworkDesignMethod.NetworkEvolution
    }
    assert heuristic_ids <= evolution_parents
    derivative_parents = {
        t.parent_task_id
        for t in result.tasks
        if t.method == HeatExchangerNetworkDesignMethod.ThermalDerivative
    }
    assert not heuristic_ids & derivative_parents


def test_the_milp_option_runs_the_milp_before_the_heuristic():
    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_PDM_MILP": True}
    )
    executor = FakeSynthesisExecutor()

    result = workflow_module.execute_open_hens_method(
        problem, workflow_settings_from_problem(problem), executor=executor
    )

    assert executor.stage_order[:2] == [MILP, HEURISTIC]
    milp_ids = {t.task_id for t in result.tasks if t.method == MILP}
    derivative_parents = {
        t.parent_task_id
        for t in result.tasks
        if t.method == HeatExchangerNetworkDesignMethod.ThermalDerivative
    }
    assert milp_ids & derivative_parents


def test_without_a_network_cap_the_workflow_runs_only_the_milp():
    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_HEURISTIC_PDM_NETWORKS": 0}
    )
    executor = FakeSynthesisExecutor()

    workflow_module.execute_open_hens_method(
        problem, workflow_settings_from_problem(problem), executor=executor
    )

    assert executor.stage_order[0] == MILP
    assert HEURISTIC not in executor.stage_order


def test_evolution_takes_heuristic_parents_at_every_tier():
    problem = _small_problem_with_options(
        {"HENS_SEARCH_DEPTH": 4, "HENS_DT_CONT_MULTIPLIERS": [1.0]}
    )
    settings = replace(
        workflow_settings_from_problem(problem), heuristic_pdm_networks=2
    )
    (outcome,) = FakeSynthesisExecutor().execute(
        build_heuristic_pinch_design_method_tasks(settings),
        problem=problem,
        parent_outcomes={},
        max_parallel=1,
    )

    (task,) = build_network_evolution_method_tasks_from_pinch_design_method(
        (outcome,), settings=settings
    )

    assert task.parent_task_id == outcome.task.task_id
    assert task.method == HeatExchangerNetworkDesignMethod.NetworkEvolution


def _heuristic_outcomes(settings, problem, costs_by_multiplier):
    """Copies of one heuristic outcome with the given costs per multiplier."""
    (outcome,) = FakeSynthesisExecutor().execute(
        build_heuristic_pinch_design_method_tasks(
            replace(settings, dt_cont_multipliers=(1.0,))
        ),
        problem=problem,
        parent_outcomes={},
        max_parallel=1,
    )
    return tuple(
        outcome.model_copy(
            update={
                "task": outcome.task.model_copy(
                    update={
                        "task_id": f"heuristic-{multiplier}-{index}",
                        "dt_cont_multiplier": multiplier,
                    }
                ),
                "objective_value": cost,
            }
        )
        for multiplier, costs in costs_by_multiplier.items()
        for index, cost in enumerate(costs)
    )


def test_only_the_cheapest_heuristic_networks_per_multiplier_seed_evolution():
    problem = _small_problem_with_options({"HENS_DT_CONT_MULTIPLIERS": [1.0]})
    settings = replace(
        workflow_settings_from_problem(problem), heuristic_pdm_evolution_seeds=2
    )
    outcomes = _heuristic_outcomes(
        settings, problem, {1.0: (30.0, 10.0, 40.0, 20.0), 1.5: (50.0,)}
    )

    tasks = build_network_evolution_method_tasks_from_pinch_design_method(
        outcomes, settings=settings
    )

    assert [task.parent_task_id for task in tasks] == [
        "heuristic-1.0-1",
        "heuristic-1.0-3",
        "heuristic-1.5-0",
    ]


def test_heuristic_evolution_seeds_come_from_the_depth_unless_set():
    def seeds(options):
        return workflow_settings_from_problem(
            _small_problem_with_options(options)
        ).heuristic_pdm_evolution_seeds

    assert seeds({}) == 3
    assert seeds({"HENS_SEARCH_DEPTH": 3}) == 20
    assert seeds({"HENS_SEARCH_DEPTH": 4}) == 50
    assert seeds({"HENS_SEARCH_DEPTH": 4, "HENS_HEURISTIC_PDM_EVOLUTION_SEEDS": 5}) == 5


def test_heuristic_tasks_build_pinch_design_problems_with_the_cap():
    problem = _small_problem_with_options({"HENS_DT_CONT_MULTIPLIERS": [1.0]})
    problem.target.all_heat_integration()
    settings = replace(
        workflow_settings_from_problem(problem), heuristic_pdm_networks=5
    )
    (task,) = build_heuristic_pinch_design_method_tasks(settings)

    internal = LocalSynthesisExecutor()._build_problem(
        task, problem=problem, parent_outcomes={}
    )

    assert internal.framework == "PDM"
    assert internal.heuristic_network_limit == 5
    assert internal.pdm_network_limits == (0, 0)
    assert set(internal.pinch_decompositions) == {"above", "below"}
    # HiGHS realises the heuristic sides when it is installed.
    assert internal.solver == (
        "highs"
        if _highs_available()
        else str(problem.master_zone.config.hens.solver_pdm)
    )


@pytest.mark.parametrize(
    ("options", "stages"),
    [
        ({"HENS_SEARCH_DEPTH": 1}, [HEURISTIC]),
        ({"HENS_SEARCH_DEPTH": 1, "HENS_PDM_MILP": True}, [MILP, HEURISTIC]),
        ({}, [MILP, HEURISTIC]),
    ],
)
def test_the_pinch_design_service_runs_the_heuristic_and_optionally_the_milp(
    options, stages
):
    from OpenPinch.analysis.heat_exchanger_networks.service import (
        heat_exchanger_network_synthesis_service,
    )

    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], **options}
    )
    executor = FakeSynthesisExecutor()

    result = heat_exchanger_network_synthesis_service(
        problem, method=MILP.value, executor=executor
    )

    assert executor.stage_order == stages
    assert result.design_method == MILP


def test_the_heuristic_is_not_a_design_method_of_its_own():
    from OpenPinch.analysis.heat_exchanger_networks.service import (
        heat_exchanger_network_synthesis_service,
    )

    problem = _small_problem_with_options({"HENS_DT_CONT_MULTIPLIERS": [1.0]})

    with pytest.raises(ValueError, match="pinch_design_method"):
        heat_exchanger_network_synthesis_service(
            problem, method=HEURISTIC, executor=FakeSynthesisExecutor()
        )


def test_the_network_cap_comes_from_the_configuration():
    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_HEURISTIC_PDM_NETWORKS": 4}
    )
    executor = FakeSynthesisExecutor()

    settings = workflow_settings_from_problem(problem)
    workflow_module.execute_open_hens_method(problem, settings, executor=executor)

    assert settings.heuristic_pdm_networks == 4
    assert HEURISTIC in executor.stage_order
    assert (
        workflow_settings_from_problem(
            _small_problem_with_options({})
        ).heuristic_pdm_networks
        == 50
    )


def test_the_pinch_design_accessor_runs_the_heuristic_method(monkeypatch):
    import OpenPinch.analysis.heat_exchanger_networks.targeting.heuristic_pinch_design_method as heuristic_module

    monkeypatch.setattr(
        heuristic_module, "LocalSynthesisExecutor", FakeSynthesisExecutor
    )
    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_SEARCH_DEPTH": 1}
    )

    design = problem.design.pinch_design()

    assert design.selected_network.method == HEURISTIC
    assert not hasattr(problem.design, "heuristic_pinch_design")


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_default_pinch_design_gives_a_network_where_the_heuristic_cannot():
    # Six-stream Yee and Grossmann: no heuristic proposal is realised at the
    # default multipliers, so the MILP runs in its place.
    payload = json.loads(
        (
            REPOSITORY_ROOT
            / "tests/fixtures/openhens/Six-stream-Yee-and-Grossmann-1990-1.json"
        ).read_text(encoding="utf-8")
    )
    for key in ("HENS_DT_CONT_MULTIPLIERS", "HENS_SOLVER_PDM"):
        payload["options"].pop(key, None)
    payload["options"] |= {"HENS_OUTPUT_FORMATS": [], "HENS_MAX_PARALLEL": 1}
    problem = PinchProblem(source=payload, project_name="six-stream")

    design = problem.design.heat_exchanger_network(depth=0)

    assert design.selected_network.exchangers
    assert verify_network_feasibility(design.selected_network) == ()


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_heuristic_realises_its_sides_with_highs_whatever_the_pdm_solver(
    monkeypatch,
):
    from OpenPinch.analysis.heat_exchanger_networks.solver import dependencies

    real = dependencies.require_solver_binary

    def no_couenne(binary_name, *, purpose=None):
        if binary_name == "couenne":
            raise MissingSynthesisSolverError("couenne was not found on PATH")
        return real(binary_name, purpose=purpose)

    monkeypatch.setattr(backend, "require_solver_binary", no_couenne)
    problem = _pinch_problem(
        FOUR_STREAM_JSON,
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_SOLVER_PDM": "couenne"},
    )

    design = problem.design.heat_exchanger_network(depth=0)

    assert design.selected_network.method == HEURISTIC.value


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_heuristic_tasks_report_and_configure_the_solver_they_use():
    from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
        _solver_options_for_task,
    )

    problem = _small_problem_with_options(
        {
            "HENS_DT_CONT_MULTIPLIERS": [1.0],
            "HENS_SOLVER_PDM": "couenne",
            "HENS_SOLVER_OPTIONS_PDM": {"max_iter": 50},
        }
    )
    settings = workflow_settings_from_problem(problem)
    (task,) = build_heuristic_pinch_design_method_tasks(settings)
    task = task.model_copy(
        update={"settings": {**task.settings, "solver_options": {"max_iter": 9}}}
    )

    assert settings.solver_for(HEURISTIC) == "highs"
    assert settings.solver_for(MILP) == "couenne"
    # Options for the configured solver never reach HiGHS.
    assert _solver_options_for_task(problem, task) == {}


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_heuristic_side_needing_a_missing_solver_is_dropped(monkeypatch):
    from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
        PinchDecompModel,
    )

    real_init = PinchDecompModel.__init__

    def segmented_side_without_couenne(self, *args, **kwargs):
        if "heuristic" in kwargs.get("name", ""):
            raise MissingSynthesisSolverError("couenne was not found on PATH")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(PinchDecompModel, "__init__", segmented_side_without_couenne)
    problem = _pinch_problem(FOUR_STREAM_JSON, {"HENS_DT_CONT_MULTIPLIERS": [1.0]})
    settings = workflow_settings_from_problem(problem)
    (task,) = build_heuristic_pinch_design_method_tasks(settings)
    internal = LocalSynthesisExecutor()._build_problem(
        task, problem=problem, parent_outcomes={}
    )

    assert internal.get_solution(print_output=False) is None
    assert "heuristic" in internal.solution_failure_reason


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_highs_available() and _ipopt_available())", reason="needs HiGHS and Ipopt"
)
def test_default_synthesis_evolves_nine_stream_linnhoff_ahmad():
    # Every evolved network failed verification here: a heater the parent
    # did not use was switched off but still carried duty.
    payload = json.loads(
        (
            REPOSITORY_ROOT
            / "tests/fixtures/openhens/Nine-stream-Linnhoff-and-Ahmad-1999-1.json"
        ).read_text(encoding="utf-8")
    )
    for key in ("HENS_DT_CONT_MULTIPLIERS", "HENS_SOLVER_PDM"):
        payload["options"].pop(key, None)
    payload["options"] |= {"HENS_OUTPUT_FORMATS": [], "HENS_MAX_PARALLEL": 1}
    problem = PinchProblem(source=payload, project_name="nine-stream")

    design = problem.design.heat_exchanger_network(width=0, depth=1)

    assert design.result.method == HeatExchangerNetworkDesignMethod.NetworkEvolution
    assert verify_network_feasibility(design.selected_network) == ()


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_highs_available() and _ipopt_available())", reason="needs HiGHS and Ipopt"
)
def test_evolution_can_add_a_utility_the_parent_did_not_use():
    # Evolution from a parent with no heater or cooler on a stream must still
    # be able to give it one. Bounding a switched-off unit's duty without
    # switching idle-safe units back on made the spray dryer 29% costlier
    # (10.65 M against 8.26 M).
    payload = json.loads(
        (
            REPOSITORY_ROOT
            / "tests/fixtures/openhens/Six-stream-Spray-Dryer-2025-1.json"
        ).read_text(encoding="utf-8")
    )
    for key in ("HENS_DT_CONT_MULTIPLIERS", "HENS_SOLVER_PDM"):
        payload["options"].pop(key, None)
    payload["options"] |= {"HENS_OUTPUT_FORMATS": [], "HENS_MAX_PARALLEL": 1}
    problem = PinchProblem(source=payload, project_name="spray-dryer")

    design = problem.design.heat_exchanger_network(depth=1)

    assert design.selected_network.total_annual_cost < 8.5e6
    assert verify_network_feasibility(design.selected_network) == ()


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_highs_available() and _ipopt_available())", reason="needs HiGHS and Ipopt"
)
def test_default_synthesis_finds_escobars_cheapest_network():
    # Dropping a heuristic side as a repeat lost the parent of this network:
    # evolution from the network left gave 358,065, 1.6 % dearer. Evolution
    # taking a heater or cooler out brought it from 352,267 to 351,397.
    payload = json.loads(
        (
            REPOSITORY_ROOT
            / "tests/fixtures/openhens/Four-stream-Escobar-and-Trierweiler-2013-1.json"
        ).read_text(encoding="utf-8")
    )
    payload["options"] |= {"HENS_OUTPUT_FORMATS": [], "HENS_MAX_PARALLEL": 1}
    problem = PinchProblem(source=payload, project_name="escobar")

    design = problem.design.heat_exchanger_network()

    assert design.selected_network.total_annual_cost == pytest.approx(
        351_397.33, rel=1e-4
    )
    assert verify_network_feasibility(design.selected_network) == ()


def test_a_heuristic_network_without_an_objective_value_sorts_last():
    """A success with no objective value is dropped before a costed one, and
    does not stop the run."""
    from OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method import (
        _cheapest_heuristic_seeds,
    )
    from OpenPinch.contracts.synthesis.task import (
        HeatExchangerNetworkSynthesisTask,
        HeatExchangerNetworkSynthesisTaskOutcome,
    )
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    def outcome(name, objective):
        return HeatExchangerNetworkSynthesisTaskOutcome(
            task=HeatExchangerNetworkSynthesisTask(
                run_id=name,
                method="heuristic_pinch_design_method",
                dt_cont_multiplier=1.0,
            ),
            status="success",
            network=HeatExchangerNetwork(run_id=name),
            objective_value=objective,
        )

    uncosted, costed = outcome("uncosted", None), outcome("costed", 10.0)

    assert _cheapest_heuristic_seeds((uncosted, costed), 1) == (costed,)


def test_the_workflow_runs_every_stage_in_one_executor_session():
    """So a run with worker processes starts their pool once."""
    from contextlib import contextmanager

    class SessionExecutor(FakeSynthesisExecutor):
        def __init__(self):
            super().__init__()
            self.sessions = 0
            self.open = False
            self.stages_in_session = []

        @contextmanager
        def session(self):
            self.sessions += 1
            self.open = True
            try:
                yield self
            finally:
                self.open = False

        def execute(self, tasks, **kwargs):
            self.stages_in_session.append(self.open)
            return super().execute(tasks, **kwargs)

    problem = _small_problem_with_options(
        {"HENS_DT_CONT_MULTIPLIERS": [1.0], "HENS_PDM_MILP": True}
    )
    executor = SessionExecutor()

    workflow_module.execute_open_hens_method(
        problem, workflow_settings_from_problem(problem), executor=executor
    )

    assert executor.sessions == 1
    assert len(executor.stages_in_session) > 1
    assert all(executor.stages_in_session)
    assert not executor.open


def test_the_workflows_run_time_covers_closing_the_session(monkeypatch):
    """Closing a session joins its worker processes while the caller still
    waits, so the reported run time includes it."""
    from contextlib import contextmanager

    clock = [0.0]
    monkeypatch.setattr(workflow_module, "perf_counter", lambda: clock[0])

    class SlowToClose(FakeSynthesisExecutor):
        @contextmanager
        def session(self):
            try:
                yield self
            finally:
                clock[0] += 5.0

    problem = _small_problem_with_options({"HENS_DT_CONT_MULTIPLIERS": [1.0]})

    result = workflow_module.execute_open_hens_method(
        problem, workflow_settings_from_problem(problem), executor=SlowToClose()
    )

    assert result.total_run_time == pytest.approx(5.0)


def _fahrenheit_problem(streams, *, decimals: int | None = None) -> PinchProblem:
    """A case with its temperatures in whole degF, given in degC at full
    precision or rounded to ``decimals``."""

    def degc(fahrenheit: float) -> float:
        value = (fahrenheit - 32.0) * 5.0 / 9.0
        return value if decimals is None else round(value, decimals)

    common = {"dt_cont": 5.0, "htc": 1.0}
    records = [
        common
        | {
            "zone": "P",
            "name": name,
            "segments": [
                {"t_supply": degc(supply), "t_target": degc(target), "heat_flow": heat}
                for supply, target, heat in segments
            ],
        }
        for name, segments in streams.items()
    ]
    utilities = [
        common
        | {
            "name": name,
            "type": kind,
            "t_supply": degc(supply),
            "t_target": degc(target),
            "price": {"value": price, "unit": "$/MWh"},
        }
        for name, kind, supply, target, price in (
            ("ST", "Hot", 520.0, 519.0, 40.0),
            ("CW", "Cold", 50.0, 51.0, 5.0),
        )
    ]
    return PinchProblem(
        {"streams": records, "utilities": utilities, "options": {}},
        project_name="Site",
    )


@pytest.mark.solver
@pytest.mark.skipif("not _highs_available()", reason="needs HiGHS")
def test_a_case_in_whole_degrees_fahrenheit_is_designed():
    # The targets rest on a temperature grid rounded to 1e-6 K. Held as a hard
    # lower bound, a target a few 1e-6 kW above a side's own heat balance made
    # every proposal infeasible.
    streams = {
        "H1": [(432.0, 329.0, 20.0 * 103.0 / 1.8)],
        "H2": [(411.0, 149.0, 20.0 * 262.0 / 1.8)],
        "C1": [(96.0, 375.0, 12.0 * 279.0 / 1.8)],
        "C2": [(199.0, 406.0, 5.0 * 207.0 / 1.8)],
    }

    exact = _fahrenheit_problem(streams).design.pinch_design()
    rounded = _fahrenheit_problem(streams, decimals=6).design.pinch_design()

    assert exact.selected_network.total_annual_cost == pytest.approx(
        rounded.selected_network.total_annual_cost, rel=1e-6
    )


@pytest.mark.solver
@pytest.mark.skipif("not _highs_available()", reason="needs HiGHS")
def test_a_stream_with_a_corner_at_the_pinch_is_designed():
    # The hot stream turns from 10 to 60 kW/K at the pinch. The pinch read from
    # the rounded grid fell just past that corner, and the sliver between them
    # was refused as a segment without a direction.
    streams = {
        "H1": [(176.0, 120.0, 10.0 * 56.0 / 1.8), (120.0, 95.0, 60.0 * 25.0 / 1.8)],
        "C1": [(59.0, 212.0, 30.0 * 153.0 / 1.8)],
    }

    exact = _fahrenheit_problem(streams).design.pinch_design()
    rounded = _fahrenheit_problem(streams, decimals=6).design.pinch_design()

    assert exact.selected_network.total_annual_cost == pytest.approx(
        rounded.selected_network.total_annual_cost, rel=1e-6
    )


@pytest.mark.solver
@pytest.mark.skipif("not _highs_available()", reason="needs HiGHS")
def test_an_approach_multiplier_with_many_decimals_is_designed():
    # A multiplier of 4/3 puts the shifted temperatures off the rounded grid.
    problem = PinchProblem(FOUR_STREAM_JSON)

    exact = problem.design.pinch_design(dt_cont_multipliers=[4.0 / 3.0])
    rounded = problem.design.pinch_design(dt_cont_multipliers=[1.3333333])

    assert exact.selected_network.total_annual_cost == pytest.approx(
        rounded.selected_network.total_annual_cost, rel=1e-6
    )
