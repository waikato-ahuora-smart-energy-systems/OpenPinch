"""Contracts for the GitHub Actions workflows (CI, release, version bump)."""

import json
import re
import tomllib

import yaml

from scripts import optional_install_smoke
from tests.support.paths import REPOSITORY_ROOT

WORKFLOW_DIR = REPOSITORY_ROOT / ".github" / "workflows"


def workflow(name):
    # BaseLoader keeps GitHub's `on` key instead of YAML 1.1's bool coercion.
    return yaml.load((WORKFLOW_DIR / name).read_text(), Loader=yaml.BaseLoader)


def runs(job):
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def test_only_the_pipeline_workflows_exist():
    assert sorted(p.name for p in WORKFLOW_DIR.iterdir()) == [
        "bump-version.yml",
        "ci.yml",
        "release.yml",
    ]


def test_ci_triggers_and_single_required_check():
    ci = workflow("ci.yml")
    assert set(ci["on"]) == {
        "pull_request",
        "push",
        "workflow_dispatch",
        "workflow_call",
    }
    # A stacked pull request (based on another claude/ branch) gets the
    # standard profile too.
    assert ci["on"]["pull_request"]["branches"] == ["develop", "main", "claude/**"]
    assert ci["on"]["push"]["branches"] == ["develop"]
    # Metadata edits must never re-run (and so never re-report) the gate.
    assert "types" not in ci["on"]["pull_request"]
    assert ci["permissions"] == {"contents": "read"}

    gate = ci["jobs"]["ci-ok"]
    # Main-bound runs report under their own name so a standard-profile run on
    # the same commit (push to develop) can never satisfy main's branch rule.
    assert gate["name"] == (
        "${{ (github.base_ref == 'main' || github.ref == 'refs/heads/main') "
        "&& 'CI OK (main)' || 'CI OK' }}"
    )
    assert gate["if"] == "${{ always() }}"
    assert set(gate["needs"]) == set(ci["jobs"]) - {"ci-ok"}
    assert '"solver"' in runs(gate) and '"version"' in runs(gate)
    assert """'. + ["compat"]'""" in runs(gate)
    (required,) = re.findall(r"^required='(.*)'$", runs(gate), re.MULTILINE)
    # audit stays informational; every other always-on lane blocks a merge.
    assert json.loads(required) == [
        "lint",
        "tests",
        "build",
        "smoke",
        "pyodide",
        "solver",
    ]


def test_main_only_lanes():
    jobs = workflow("ci.yml")["jobs"]
    assert "refs/heads/main" in jobs["compat"]["if"]
    assert "github.base_ref == 'main'" in jobs["compat"]["if"]
    assert jobs["version"]["if"] == (
        "${{ github.event_name == 'pull_request' && github.base_ref == 'main' }}"
    )
    assert "check_release_version.py --base-pyproject" in runs(jobs["version"])


def test_solver_tests_run_on_every_pull_request_and_notebooks_only_for_main():
    """Solver-backed changes are tested before they merge into develop; the
    packaged notebook runs, most of the lane's time, wait for main."""
    solver = workflow("ci.yml")["jobs"]["solver"]
    assert "if" not in solver
    (step,) = [s for s in solver["steps"] if s.get("name") == "Solver tests"]
    assert step["env"]["MARKERS"] == (
        "${{ (github.base_ref == 'main' || github.ref == 'refs/heads/main') "
        "&& 'solver' || 'solver and not tutorial_profile' }}"
    )
    assert '-m "$MARKERS"' in step["run"]


def test_every_ci_lane_is_present():
    jobs = workflow("ci.yml")["jobs"]
    include = jobs["tests"]["strategy"]["matrix"]["include"]
    # One Python on every change; the rest of the matrix is for release.
    assert {row["lane"] for row in include} == {
        "unit",
        "docs",
        "tespy",
        "notebooks-hpr",
    }
    markers = {row["lane"]: row["markers"] for row in include}
    compat = jobs["compat"]["strategy"]["matrix"]["include"]
    assert {row["lane"] for row in compat} == {
        "unit-py312",
        "unit-py313",
        "floors",
        "performance",
    }
    compat_markers = {row["lane"]: row["markers"] for row in compat}
    # Every supported Python minor version runs the unit selection.
    pythons = {row["lane"]: row.get("python") for row in compat}
    assert pythons["unit-py312"] == "3.12"
    assert pythons["unit-py313"] == "3.13"
    assert compat_markers["unit-py312"] == markers["unit"]
    assert compat_markers["unit-py313"] == markers["unit"]
    # The floors lane runs the unit selection at the lowest allowed versions.
    assert compat_markers["floors"] == markers["unit"]
    # The release lanes keep the worker processes the other lanes skip.
    assert jobs["compat"]["env"]["OPENPINCH_TEST_REAL_POOLS"] == "1"
    # The unit lane shares the runner's cores between test workers.
    assert "-n auto" in runs(jobs["tests"])
    # HPR tutorial notebooks run once, in their own long-timeout lane.
    assert markers["tespy"] == "tespy and not tutorial_profile"
    assert markers["notebooks-hpr"] == "tespy and tutorial_profile"
    smoke = jobs["smoke"]["strategy"]["matrix"]
    assert set(smoke["surface"]) == {
        "core",
        "dashboard",
        "notebook",
        "brayton_cycle",
        "tespy",
        "synthesis",
        "highs",
        "couenne",
        "full",
    }
    assert {row["os"] for row in smoke["include"]} == {"windows-latest", "macos-latest"}
    assert "SOURCE_DATE_EPOCH" in runs(jobs["build"])


def test_floors_lane_resolves_afresh_instead_of_keeping_the_locked_versions():
    steps = workflow("ci.yml")["jobs"]["compat"]["steps"]
    floors = next(step for step in steps if step.get("if") == "${{ matrix.floors }}")
    command = " ".join(floors["run"].split())

    # Without --upgrade, uv keeps the locked versions the sync installed,
    # since they satisfy the ranges, and the lane tests nothing below them.
    assert "--resolution lowest-direct" in command
    assert "--upgrade" in command


def test_every_extra_has_a_smoke_surface_the_script_accepts():
    jobs = workflow("ci.yml")["jobs"]
    surfaces = set(jobs["smoke"]["strategy"]["matrix"]["surface"])
    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text())
    assert surfaces == {"core", *pyproject["project"]["optional-dependencies"]}
    parser = optional_install_smoke.build_parser()
    for surface in surfaces:
        assert parser.parse_args([surface]).surface == surface
    # full contains the tespy extra, so its wheel runs the tespy artifact path.
    assert (
        "full) uv run --no-sync python scripts/artifact_install_smoke.py --surface tespy"
        in runs(jobs["smoke"])
    )


def test_full_smoke_runs_every_other_optional_surface(monkeypatch):
    checked = []
    surfaces = (
        "dashboard",
        "notebook",
        "brayton_cycle",
        "tespy",
        "synthesis",
        "highs",
        "couenne",
    )
    for surface in surfaces:
        monkeypatch.setattr(
            optional_install_smoke,
            f"_check_{surface}_surface",
            lambda surface=surface: checked.append(surface),
        )
    assert optional_install_smoke.main(["full"]) == 0
    assert sorted(checked) == sorted(surfaces)


def test_pyodide_shards_cover_the_presentation_tests():
    matrix = workflow("ci.yml")["jobs"]["pyodide"]["strategy"]["matrix"]
    shards = {row["shard"]: row["paths"].split() for row in matrix["include"]}
    assert "tests/presentation" in shards["core"]


def test_pyodide_heat_pump_shards_cover_the_directory_between_them():
    matrix = workflow("ci.yml")["jobs"]["pyodide"]["strategy"]["matrix"]
    shards = {row["shard"]: row["paths"].split() for row in matrix["include"]}
    targets = shards["heat-pump-targets"]
    assert targets
    assert all((REPOSITORY_ROOT / path).is_file() for path in targets)
    assert shards["heat-pumps"] == [
        "tests/analysis/heat_pumps",
        *(f"--ignore={path}" for path in targets),
    ]


def test_pyodide_application_shards_split_the_heat_pump_tests_out():
    # One shard of the application tests ran past its 20 minutes on a slow
    # runner; the heat pump ones, about two thirds of the time, run apart.
    matrix = workflow("ci.yml")["jobs"]["pyodide"]["strategy"]["matrix"]
    shards = {row["shard"]: row["paths"].split() for row in matrix["include"]}
    heat_pumps = sorted(
        str(path.relative_to(REPOSITORY_ROOT))
        for path in (REPOSITORY_ROOT / "tests/application").glob("test_hpr_*.py")
    )

    # The heat pump shard itself ran 16 to 20 minutes and timed out the
    # 0.10.1 release run on main, so its files are split over two shards.
    screens = shards["application-heat-pumps"]
    workflows = shards["application-heat-pump-workflows"]
    assert screens and workflows
    assert sorted(screens + workflows) == heat_pumps
    application = shards["application"]
    assert all(f"--ignore={path}" in application for path in heat_pumps)


def test_pyodide_job_runs_the_runner_test_once_its_node_packages_are_installed():
    # The runner test skips without scripts/pyodide/node_modules, which only
    # the Pyodide job installs, so it runs there (on CPython, in one shard)
    # and fails if it was skipped.
    steps = workflow("ci.yml")["jobs"]["pyodide"]["steps"]
    names = [step.get("name") for step in steps]
    install = names.index("Install Pyodide")
    runner = next(
        i
        for i, step in enumerate(steps)
        if "tests/packaging/test_pyodide_runner.py" in step.get("run", "")
    )
    assert runner > install
    assert steps[runner]["if"] == "${{ matrix.shard == 'core' }}"
    assert "skipped" in steps[runner]["run"]


def test_release_publishes_the_bytes_ci_built():
    release = workflow("release.yml")
    assert release["on"]["push"]["branches"] == ["main"]
    assert release["permissions"] == {"contents": "read"}
    assert release["concurrency"]["cancel-in-progress"] == "false"
    jobs = release["jobs"]
    assert jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["plan"]["needs"] == "ci"
    assert "scripts/release_plan.py" in runs(jobs["plan"])

    pypi = jobs["pypi"]
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    assert "actions/checkout" not in str(pypi["steps"])  # no repo code runs here
    downloads = [s for s in pypi["steps"] if "download-artifact" in s.get("uses", "")]
    assert downloads[0]["with"]["name"] == "dist"
    publish = [s for s in pypi["steps"] if "pypi-publish" in s.get("uses", "")]
    assert publish[0]["with"] == {"skip-existing": "true"}

    github_release = jobs["github-release"]
    assert github_release["needs"] == ["plan", "pypi"]
    assert github_release["permissions"] == {"contents": "write"}
    assert '--target "$GITHUB_SHA"' in runs(github_release)
    # An interrupted release is completed on re-run, then verified.
    assert "--draft=false" in runs(github_release)
    assert "gh release view" in runs(github_release)


def test_only_the_bump_job_keeps_checkout_credentials():
    for name in ("ci.yml", "release.yml", "bump-version.yml"):
        for job_id, job in workflow(name)["jobs"].items():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/checkout@"):
                    keep = "true" if name == "bump-version.yml" else "false"
                    assert step["with"]["persist-credentials"] == keep, job_id


def test_version_bump_runs_once_per_release_cycle():
    data = workflow("bump-version.yml")
    assert data["on"] == {"push": {"branches": ["develop"]}}
    assert data["permissions"] == {"contents": "read"}
    job = data["jobs"]["bump"]
    assert job["permissions"] == {"contents": "write"}
    script = runs(job)
    # Only bump while develop still carries main's (released) version.
    assert "origin/main:pyproject.toml" in script
    assert '[ "$current" = "$released" ]' in script
    assert "uv version --bump patch" in script
    assert ".bumpversion.toml" in script
    assert "check_lockfile_version.py" in script
    assert "git push origin HEAD:develop" in script


def test_version_bump_hint_uses_a_tool_a_synced_checkout_can_run():
    # bump-my-version is in no dependency group, so `uv run` cannot find it.
    script = runs(workflow("ci.yml")["jobs"]["version"])
    assert "uvx bump-my-version bump patch" in script
    assert "uv run bump-my-version" not in script


def test_dependabot_watches_actions_and_the_uv_lock():
    config = yaml.safe_load((WORKFLOW_DIR.parent / "dependabot.yml").read_text())
    updates = {entry["package-ecosystem"]: entry for entry in config["updates"]}
    assert set(updates) == {"github-actions", "uv"}
    assert updates["github-actions"]["target-branch"] == "develop"
    # Security updates only honour default-branch entries (develop is the
    # repository's default branch), so the uv entry must not set target-branch.
    assert "target-branch" not in updates["uv"]
    # Version updates must not widen the dependency ranges users install with.
    assert updates["uv"]["versioning-strategy"] == "lockfile-only"


def test_a_failed_dependency_audit_cannot_fail_the_ci_run():
    # The audit is informational, outside CI OK, but a failed job still
    # failed the run: run 47025880637 on develop (audit timed out, CI OK
    # green) concluded "failure". release.yml calls ci.yml, and a called
    # workflow that fails fails its caller's job, so `plan` (needs: ci)
    # would skip and the release would not publish (review finding 70).
    # The audit step may fail without failing its job, and a later step
    # says so on the run as a warning; failing the job would fail the run,
    # and continue-on-error on the job would report it to CI OK as success.
    audit = workflow("ci.yml")["jobs"]["audit"]
    steps = audit["steps"]
    check = next(step for step in steps if "pip-audit" in step.get("run", ""))
    after = steps[steps.index(check) + 1 :]

    assert check.get("continue-on-error") == "true"
    assert "continue-on-error" not in audit
    # Run 47025880637's audit was cut off by the job's own timeout, which
    # fails the job whatever its steps allow: the step times out first.
    assert int(check["timeout-minutes"]) < int(audit["timeout-minutes"])
    assert any(
        f"steps.{check['id']}.outcome" in step.get("if", "")
        and "::warning" in step.get("run", "")
        for step in after
    )
