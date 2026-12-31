"""Scalar-period and workspace-batch HPR backend propagation contracts."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import pytest
from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st

from OpenPinch import PinchProblem, PinchWorkspace
from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.heat_pumps.common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HPRBackendResult,
)
from OpenPinch.analysis.heat_pumps.optimisation_adapter import raise_hpr_targeting_error
from OpenPinch.application._problem.accessors.target import TargetAccessor
from OpenPinch.application._problem.periods.aggregation import summary_results
from OpenPinch.contracts.output import TargetOutput
from OpenPinch.contracts.reporting import PinchTemp, TargetResults
from tests.analysis.heat_pumps.test_hpr_target_basis import _target
from tests.contracts.test_hpr_target_simulation_record import _record
from tests.support.search import give_heat_pump_design


def _two_period_payload() -> dict:
    return {
        "streams": [
            {
                "zone": "Site/AreaA",
                "name": "HotA",
                "t_supply": {"values": [160.0, 170.0], "unit": "degC"},
                "t_target": {"values": [80.0, 90.0], "unit": "degC"},
                "heat_flow": {"values": [100.0, 120.0], "unit": "kW"},
                "dt_cont": 10.0,
                "htc": 1.0,
            },
            {
                "zone": "Site/AreaA",
                "name": "ColdA",
                "t_supply": {"values": [30.0, 35.0], "unit": "degC"},
                "t_target": {"values": [120.0, 130.0], "unit": "degC"},
                "heat_flow": {"values": [80.0, 90.0], "unit": "kW"},
                "dt_cont": 10.0,
                "htc": 1.0,
            },
        ],
        "utilities": [],
        "zone_tree": {
            "name": "Site",
            "type": "Site",
            "children": [{"name": "AreaA", "type": "Process Zone"}],
        },
        "options": {"PROBLEM_PERIOD_IDS": ["base", "peak"]},
    }


def _report_row(record):
    return TargetResults(
        scope="Site/AreaA",
        zone_type="Process Zone",
        integration_type="Process",
        target_method="Heat Pump",
        period_idx=0 if record.period_id == "base" else 1,
        period_id=record.period_id,
        Qh=0.0,
        Qc=0.0,
        Qr=0.0,
        pinch_temp=PinchTemp(),
        hpr_cycle="Cascade vapour compression cycles",
        hpr_simulation_backend=record.simulation_backend,
        hpr_target_simulation_record=record,
        hpr_success=True,
    )


def test_independent_all_periods_preserve_order_backend_and_one_record_per_call(
    monkeypatch,
) -> None:
    problem = PinchProblem(_two_period_payload(), project_name="Site")
    sessions: list[str] = []

    def fake_target(self, *, period_id=None, simulation_backend="coolprop", **_kwargs):
        sessions.append(period_id)
        record = _record(
            simulation_backend=simulation_backend,
            mode="heat_pump",
            period_id=period_id,
        )
        self._problem._results = TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[_report_row(record)],
        )
        return _target(record)

    monkeypatch.setattr(TargetAccessor, "vapour_compression_heat_pump", fake_target)

    outputs = problem.target.all_periods.vapour_compression_heat_pump(
        simulation_backend="tespy",
        workers=1,
    )

    assert list(outputs) == ["base", "peak"]
    assert sessions == ["base", "peak"]
    records = [
        outputs[period].targets[0].hpr_target_simulation_record for period in outputs
    ]
    assert [record.period_id for record in records] == ["base", "peak"]
    assert [record.simulation_backend for record in records] == ["tespy", "tespy"]
    assert records[0] is not records[1]


@seed(20260715)
@settings(
    max_examples=4,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(backend=st.sampled_from(("coolprop", "tespy")))
def test_generated_scalar_period_backend_records_are_ordered_and_nonmutating(
    monkeypatch,
    backend: str,
) -> None:
    problem = PinchProblem(_two_period_payload(), project_name="Site")
    original_zone = problem._master_zone
    original_results = problem._results
    original_spec = problem._last_target_run_spec

    def fake_target(self, *, period_id=None, simulation_backend="coolprop", **_kwargs):
        record = _record(
            simulation_backend=simulation_backend,
            mode="heat_pump",
            period_id=period_id,
        )
        self._problem._results = TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[_report_row(record)],
        )
        return _target(record)

    monkeypatch.setattr(TargetAccessor, "vapour_compression_heat_pump", fake_target)
    outputs = problem.target.all_periods.vapour_compression_heat_pump(
        simulation_backend=backend,
        workers=1,
    )

    assert list(outputs) == ["base", "peak"]
    assert [
        outputs[period].targets[0].hpr_target_simulation_record.simulation_backend
        for period in outputs
    ] == [backend, backend]
    assert problem._master_zone is original_zone
    assert problem._results is original_results
    assert problem._last_target_run_spec is original_spec


@seed(20260715)
@settings(max_examples=6, deadline=None)
@given(order=st.permutations(("baseline", "scenario", "third")))
def test_workspace_batch_preserves_generated_order_backend_and_failure_isolation(
    order,
) -> None:
    workspace = PinchWorkspace(_two_period_payload(), project_name="Site")
    workspace.scenario("scenario", activate=False)
    workspace.scenario("third", activate=False)
    active = workspace.active_case_name
    owners = {id(workspace.case(name)): name for name in workspace.list_cases()}
    seen: list[tuple[str, str]] = []

    def fake_target(self, *, simulation_backend="coolprop", **_kwargs):
        name = owners[id(self._problem)]
        seen.append((name, simulation_backend))
        if name == "scenario":
            raise RuntimeError("isolated case failure")
        return _target(
            _record(
                simulation_backend=simulation_backend,
                mode="heat_pump",
                period_id="base",
            )
        )

    with patch.object(TargetAccessor, "vapour_compression_heat_pump", fake_target):
        outcome = workspace.cases(order).target.vapour_compression_heat_pump(
            simulation_backend="tespy",
            period_id="base",
        )

    expected_results = tuple(name for name in order if name != "scenario")
    assert tuple(outcome.results) == expected_results
    assert tuple(outcome.errors) == ("scenario",)
    assert all(
        target.hpr_details.target_simulation_record.simulation_backend == "tespy"
        for target in outcome.results.values()
    )
    assert seen == [(name, "tespy") for name in order]
    assert workspace.active_case_name == active


def test_a_heat_pump_with_nothing_to_heat_answers_with_the_reason() -> None:
    # Row S7.3: it returned None, with no word of why.
    problem = PinchProblem("zonal_site.json")
    base = problem.target.direct_heat_integration()

    with pytest.warns(UserWarning, match=r"Site has no heating to serve \(0 kW\)"):
        target = problem.target.carnot_heat_pump()

    assert target.no_machine_reason == "Site has no heating to serve (0 kW)."
    assert target.hpr_work == target.hpr_capital_cost == 0.0
    assert not target.hpr_hot_streams
    assert target.utility_cost == pytest.approx(base.utility_cost)
    assert target.cold_utility_target == pytest.approx(base.cold_utility_target)


def _washing(periods: dict[str, float], *, shared: bool = True) -> PinchProblem:
    """Warm water of 1,000 kW beside a wash that takes ``periods``' kW."""

    def stream(name, supply, target, duty):
        temperatures = {"t_supply": supply, "t_target": target}
        return {"zone": "Site", "name": name, "heat_flow": duty, **temperatures}

    def utility(name, kind, supply, target, price):
        temperatures = {"t_supply": supply, "t_target": target}
        return {"name": name, "type": kind, "price": price, **temperatures}

    wash = {"values": list(periods.values()), "unit": "kW"}
    return PinchProblem(
        {
            "streams": [
                stream("Warm water", 60.0, 40.0, 1000.0),
                stream("Wash", 65.0, 85.0, wash),
            ],
            "utilities": [
                utility("Steam", "Hot", 150.0, 149.9, 60.0),
                utility("Water", "Cold", 20.0, 25.0, 1.0),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": list(periods),
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": shared,
                "HPR_AMBIENT_AIR_ENABLED": False,
            },
        }
    )


def test_an_idle_period_of_a_shared_machine_says_where_it_runs(monkeypatch) -> None:
    # It returned None.
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"run": 500.0, "off": 0.0})

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        target = problem.target.carnot_heat_pump(
            condensers=1, evaporators=1, period_id="off"
        )

    assert target.no_machine_reason == (
        "Site in period 'off' has no heating to serve (0 kW). "
        "The first period with heating to serve is 'run'."
    )
    assert target.period_id == "off"
    assert target.hpr_work == 0.0


def test_a_shared_machine_answers_for_the_first_period_with_a_load(
    monkeypatch,
) -> None:
    # Without a period named, it returned None where the first is a shutdown.
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"off": 0.0, "run": 500.0})

    with pytest.warns(UserWarning, match="nothing to serve in period 'off'") as said:
        target = problem.target.carnot_heat_pump(condensers=1, evaporators=1)

    assert len(said) == 1
    assert "this target is for period 'run'" in str(said[0].message)
    assert target.period_id == "run"
    assert target.no_machine_reason is None
    named = problem.target.carnot_heat_pump(
        condensers=1, evaporators=1, period_id="run"
    )
    assert target.hpr_work == pytest.approx(named.hpr_work)


@pytest.mark.parametrize("named", [{}, {"period_id": "run"}], ids=["unnamed", "named"])
def test_a_shared_machine_stays_in_the_period_that_it_answered_for(monkeypatch, named):
    # Without a period named, the machine was filed under the shutdown, and the
    # heat targets of the two calls after it took it out of the year (Codex on
    # #880).
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"off": 0.0, "run": 500.0})
    with warnings.catch_warnings(action="ignore"):
        problem.target.carnot_heat_pump(condensers=1, evaporators=1, **named)

    problem.target.direct_heat_integration(period_id="off")
    problem.target.all_periods.direct_heat_integration()

    rows = summary_results(problem, periods="all_with_weighted_average").targets
    assert [row.period_id for row in rows if row.target_method == "Heat Pump"] == [
        "run",
        "weighted_average",
    ]


def test_a_shared_machine_of_every_zone_answers_for_the_period_its_site_runs_in(
    monkeypatch,
) -> None:
    # With the shutdown listed first every zone was reported without a machine.
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"off": 0.0, "run": 500.0})

    with pytest.warns(UserWarning, match="nothing to serve in period 'off'") as said:
        target = problem.target.carnot_heat_pump(
            condensers=1, evaporators=1, include_subzones=True
        )

    assert len(said) == 1
    assert "in period 'off' has no heating" not in str(said[0].message)
    assert target.period_id == "run"
    assert target.no_machine_reason is None
    assert {row.period_id for row in problem.results.targets} == {"run"}


@pytest.mark.parametrize("shared", [True, False])
def test_where_no_machine_pays_the_reason_names_period_and_load(
    monkeypatch, shared
) -> None:
    # Over several periods it raised, as over one.
    def finds_none(args=None, *, period_cases=(), **_kwargs):
        raise_hpr_targeting_error(
            args=args or period_cases[0].solver_case.args,
            message="found no heat pump design that improves on the baseline.",
            failures=((0, HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)),),
            evaluated_count=1,
            warm_start_evaluated=False,
        )

    monkeypatch.setattr(service, "_placement_handler", lambda _type: finds_none)
    monkeypatch.setattr(service, "get_multiperiod_hpr_targets", finds_none)
    problem = _washing({"slow": 200.0, "run": 500.0}, shared=shared)

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        target = problem.target.carnot_heat_pump(period_id="run")

    assert target.no_machine_reason.startswith(
        "Site in period 'run', with 500 kW of heating to serve: "
    )
    assert "improves on the baseline" in target.no_machine_reason
    assert target.hot_utility_target == pytest.approx(500.0)
    assert float(target.hpr_total_annualized_cost) == pytest.approx(
        target.utility_cost * problem.master_zone.config.costing.annual_op_time
    )


def test_reports_say_why_a_target_has_no_machine(tmp_path) -> None:
    problem = _washing({"run": 500.0, "off": 0.0}, shared=False)
    with pytest.warns(UserWarning):
        reason = problem.target.carnot_heat_pump(period_id="off").no_machine_reason

    (row,) = (row for row in problem.results.targets if row.no_machine_reason)
    assert row.no_machine_reason == reason
    # No design was ranked.
    assert row.hpr_objective is None
    compact = problem.summary_frame()
    assert list(compact["No Machine Reason"].dropna()) == [reason]
    detailed = problem.summary_frame(detailed=True)
    assert list(detailed["No Machine Reason"].dropna()) == [reason]
    assert reason in problem.report().warnings
    problem.export_excel(tmp_path)


def test_a_heat_pump_whose_steam_drives_no_turbine_is_still_a_machine(
    monkeypatch,
) -> None:
    # The turbine's reason marked the heat pump as absent (Codex on #880).
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"run": 500.0}, shared=False)
    heat_pump = problem.target.carnot_heat_pump(condensers=1, evaporators=1)

    with pytest.warns(UserWarning, match="has no turbine work: 'Steam' needs steam"):
        target = problem.target.cogeneration(
            base_target=heat_pump, options={"POWER_TURB_P_IN": 2.0}
        )

    assert target.no_machine_reason is None
    assert "has no turbine work" in target.turbine_diagnostics[0]
    added = problem.with_heat_pump_streams(target).to_problem_json()["streams"]
    assert len(added) > len(problem.to_problem_json()["streams"])


@pytest.mark.parametrize("shared", [True, False])
def test_a_year_without_a_machine_says_why_for_each_period(shared) -> None:
    problem = _washing({"night": 0.0, "off": 0.0}, shared=shared)
    with pytest.warns(UserWarning, match="2 of 2 targets have no machine"):
        problem.target.all_periods.carnot_heat_pump()

    year = problem._summary_results(periods="weighted_average")
    (row,) = (row for row in year.targets if row.target_method == "Heat Pump")
    assert row.no_machine_reason == (
        "Site in period 'night' has no heating to serve (0 kW). "
        "Site in period 'off' has no heating to serve (0 kW)."
    )
    assert row.hpr_work.value == 0.0
