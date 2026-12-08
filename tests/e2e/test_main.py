"""End-to-end tests for the package-root application workflow."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from OpenPinch import PinchProblem, PinchWorkspace
from tests.e2e.cases import STANDARD_PROBLEM_INPUTS, standard_problem_paths
from tests.support.paths import REPOSITORY_ROOT

EXAMPLE_INPUTS = STANDARD_PROBLEM_INPUTS


def _scalar_value(value: dict[str, object]) -> float:
    return float(value["value"])


def test_root_workflow_preserves_validation_failure_shape() -> None:
    with pytest.raises(ValueError, match="Field 'streams' - Field required"):
        PinchProblem({})


def test_pinch_problem_returns_stable_target_output_structure() -> None:
    data = json.loads((EXAMPLE_INPUTS / "p_illustrative.json").read_text())
    problem = PinchProblem(data, project_name="Contract")

    problem.target.direct_heat_integration()
    dumped = problem.results.model_dump(mode="json")

    assert list(dumped) == ["name", "period_id", "targets", "graphs", "design"]
    assert dumped["name"] == "Contract"
    assert len(dumped["targets"]) == 1
    assert dumped["targets"][0]["scope"] == "Contract"
    assert dumped["targets"][0]["zone_type"] == "Site"
    assert dumped["targets"][0]["integration_type"] == "Process"
    assert dumped["targets"][0]["target_method"] == "Heat Exchange"
    assert "name" not in dumped["targets"][0]
    assert _scalar_value(dumped["targets"][0]["Qh"]) == pytest.approx(749.9999950000001)
    assert _scalar_value(dumped["targets"][0]["Qc"]) == pytest.approx(1000.0)
    assert _scalar_value(dumped["targets"][0]["Qr"]) == pytest.approx(5150.000005)


def test_workspace_uses_case_vocabulary() -> None:
    data = json.loads((EXAMPLE_INPUTS / "p_illustrative.json").read_text())
    workspace = PinchWorkspace(data, project_name="Contract")

    workspace.case("baseline").target.direct_heat_integration()
    scenario = workspace.scenario("tight", dt_cont_multiplier=0.8)
    scenario.target.direct_heat_integration()

    assert workspace.list_cases() == ["baseline", "tight"]
    assert not workspace.compare_cases("baseline", "tight").empty


@pytest.mark.parametrize(
    "problem_path",
    standard_problem_paths(),
    ids=lambda path: path.name,
)
def test_problem_pipeline_solves_every_shipped_example(problem_path: Path) -> None:
    project_name = problem_path.stem.removeprefix("p_")
    problem = PinchProblem(
        json.loads(problem_path.read_text()), project_name=project_name
    )
    problem.target.direct_heat_integration()
    actual = problem.results.model_dump(mode="json")

    assert actual["name"] == project_name
    assert actual["targets"]
    for actual_target in actual["targets"]:
        for field in ("Qh", "Qc", "Qr"):
            value = _scalar_value(actual_target[field])
            assert math.isfinite(value)
            assert value >= 0.0

    # The root's targets close its energy balance: recovery and cold utility
    # take every hot stream's duty, recovery and hot utility give every cold
    # stream's. It asserted only finite and non-negative values (review
    # finding 81, G-CI-9).
    root = next(t for t in actual["targets"] if t["scope"] == project_name)
    assert root["Qh"]["unit"] == root["Qc"]["unit"] == root["Qr"]["unit"] == "kW"
    hot = sum(float(s.heat_flow.to("kW").value) for s in problem.hot_streams)
    cold = sum(float(s.heat_flow.to("kW").value) for s in problem.cold_streams)
    qh, qc, qr = (_scalar_value(root[field]) for field in ("Qh", "Qc", "Qr"))
    assert qr + qc == pytest.approx(hot, rel=1e-6, abs=1e-3)
    assert qr + qh == pytest.approx(cold, rel=1e-6, abs=1e-3)


def test_root_import_does_not_require_optional_feature_packages() -> None:
    blocked = {
        "idaes",
        "kaleido",
        "openpyxl",
        "plotly",
        "pyomo",
        "streamlit",
        "tespy",
        "wakepy",
    }
    script = f"""
import builtins
blocked = {blocked!r}
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.', 1)[0] in blocked:
        raise ModuleNotFoundError(name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from OpenPinch import PinchProblem, PinchWorkspace
assert PinchProblem and PinchWorkspace
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
