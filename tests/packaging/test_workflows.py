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
    # No run after a merge into develop: the pull request's run is the
    # check, and a breakage that only shows once branches combine surfaces
    # at release (pushes to main run CI through release.yml).
    assert set(ci["on"]) == {
        "pull_request",
        "workflow_dispatch",
        "workflow_call",
    }
    # A stacked pull request (based on another claude/ branch) gets the
    # standard profile too.
    assert ci["on"]["pull_request"]["branches"] == ["develop", "main", "claude/**"]
    # Metadata edits must never re-run (and so never re-report) the gate.
    assert "types" not in ci["on"]["pull_request"]
    assert ci["permissions"] == {"contents": "read"}

    gate = ci["jobs"]["ci-ok"]
    # Main-bound runs report under their own name so a standard-profile run on
    # the same commit (a manual run on develop) can never satisfy main's rule.
    assert gate["name"] == (
        "${{ (github.base_ref == 'main' || github.ref == 'refs/heads/main') "
        "&& 'CI OK (main)' || 'CI OK' }}"
    )
    assert gate["if"] == "${{ always() }}"
    assert set(gate["needs"]) == set(ci["jobs"]) - {"ci-ok"}
    assert '"solver"' in runs(gate) and '"version"' in runs(gate)
    assert """'. + ["compat","smoke-platforms"]'""" in runs(gate)
    (required,) = re.findall(r"^required='(.*)'$", runs(gate), re.MULTILINE)
    # audit stays informational; every other always-on lane blocks a merge.
    assert json.loads(required) == [
        "lint",
        "tests",
        "build",
        "smoke",
        "solver",
    ]


def test_ci_has_no_pyodide_lane():
    # The Pyodide (WebAssembly) test lane and its runner were removed to save
    # Actions minutes.
    assert "pyodide" not in workflow("ci.yml")["jobs"]
    assert not (REPOSITORY_ROOT / "scripts" / "pyodide").exists()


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
    packaged notebook runs, longer than all the other solver tests, wait for
    main, where they take a job of their own beside them."""
    solver = workflow("ci.yml")["jobs"]["solver"]
    assert "if" not in solver
    assert solver["strategy"]["matrix"]["lane"] == (
        "${{ fromJSON((github.base_ref == 'main' || github.ref == 'refs/heads/main') "
        """&& '["solver", "notebooks-solver"]' || '["solver"]') }}"""
    )
    # One lane's failure must not cancel the other's report.
    assert solver["strategy"]["fail-fast"] == "false"
    (step,) = [s for s in solver["steps"] if s.get("name") == "Solver tests"]
    # Together the two selections are every solver test.
    assert step["env"]["MARKERS"] == (
        "${{ matrix.lane == 'solver' && 'solver and not tutorial_profile' "
        "|| 'solver and tutorial_profile' }}"
    )
    assert '-m "$MARKERS"' in step["run"]
    # The solver tests share the runner's cores. A notebook's long solves count
    # processor time against their limits, so the notebooks run one by one.
    assert step["env"]["WORKERS"] == "${{ matrix.lane == 'solver' && 'auto' || '0' }}"
    assert '-n "$WORKERS"' in step["run"]


def test_main_bound_unit_runs_publish_the_test_map():
    # The full unit run on the way to main records which tests ran which
    # source file, for the pull requests into develop that follow.
    tests = workflow("ci.yml")["jobs"]["tests"]
    (run,) = [s for s in tests["steps"] if s.get("name") == "Run pytest"]
    assert run["env"]["FULL"] == (
        "${{ github.base_ref == 'main' || github.ref == 'refs/heads/main' }}"
    )
    script = " ".join(run["run"].split())
    assert (
        '[ "$FULL" = true ] && recorder=(-p scripts.record_test_map '
        '--test-map-records="$records")'
    ) in script
    assert '--cov=OpenPinch --cov-branch "${recorder[@]}"' in script
    assert (
        'select_tests.py build --records "$records" --output reports/test-map.json'
    ) in script
    (upload,) = [
        s for s in tests["steps"] if s.get("with", {}).get("name") == "test-map"
    ]
    assert upload["if"] == (
        "${{ matrix.lane == 'unit' && (github.base_ref == 'main' "
        "|| github.ref == 'refs/heads/main') }}"
    )
    assert upload["with"]["path"] == "reports/test-map.json"
    # Releases come every few days; the map must outlive the gap.
    assert upload["with"]["retention-days"] == "30"


def test_the_test_map_run_measures_coverage_on_the_default_core():
    # The C tracer costs three quarters more CPU time than coverage's default
    # core, which per-test contexts would switch off. The recorder needs
    # neither.
    tests = workflow("ci.yml")["jobs"]["tests"]
    (run,) = [s for s in tests["steps"] if s.get("name") == "Run pytest"]
    assert "COVERAGE_CORE" not in run["run"]
    assert "--cov-context" not in run["run"]


def test_unit_lane_on_a_pull_request_into_develop_runs_the_selected_tests():
    ci = workflow("ci.yml")
    tests = ci["jobs"]["tests"]
    # Downloading the map from a release run needs actions: read, and the
    # release workflow, which calls CI, must grant it too.
    assert tests["permissions"] == {"contents": "read", "actions": "read"}
    release_ci = workflow("release.yml")["jobs"]["ci"]
    assert release_ci["permissions"] == {"contents": "read", "actions": "read"}
    # The selection diffs the change against its base branch, so the unit
    # lane needs full history. In an expression 0 is falsy, so `&& 0 || 1`
    # always gave 1: the depth must be the string '0'.
    checkout = tests["steps"][0]
    assert checkout["with"]["fetch-depth"] == (
        "${{ matrix.lane == 'unit' && '0' || '1' }}"
    )

    (choose,) = [
        s
        for s in tests["steps"]
        if s.get("name") == "Choose the unit tests this change can affect"
    ]
    assert choose["if"] == (
        "${{ matrix.lane == 'unit' && github.event_name == 'pull_request' "
        "&& github.base_ref != 'main' }}"
    )
    script = " ".join(choose["run"].split())
    assert "--workflow release.yml --branch main --status success" in script
    assert "--name test-map" in script
    assert 'select_tests.py select --map "$map" --base "origin/$BASE_REF"' in script

    (run,) = [s for s in tests["steps"] if s.get("name") == "Run pytest"]
    # A subset cannot meet the coverage floor: full runs enforce it.
    assert "selected-tests.txt" in run["run"]
    assert 'pytest -n auto "${args[@]}" "${selected[@]}"' in run["run"]


def test_the_heat_pump_notebooks_share_the_runners_cores():
    # Five notebooks of mostly one-core searches: one after another they take
    # the sum of their times, side by side about the longest one's.
    tests = workflow("ci.yml")["jobs"]["tests"]
    (run,) = [s for s in tests["steps"] if s.get("name") == "Run pytest"]
    assert '[ "$LANE" = notebooks-hpr ] && args+=(-n auto)' in run["run"]


def test_timeouts_leave_headroom_over_the_slowest_successful_run():
    # About 1.5 to 2 times the slowest success from 2026-11-20 to 12-04, so a
    # hang costs minutes, not hours: one solver run hung for its whole 120.
    # Slowest successes: unit 16.3 (main-bound runs also record contexts),
    # tespy 3.6, notebooks-hpr 1.9, solver 27.7 (with the notebook runs on
    # the way to main), floors 20.2, unit-py312 20.0, performance 8.9, build
    # 1.6, one-job smoke 1.7, macOS smoke 3.1. Performance since 2026-12-13:
    # its 20 minutes ran out on the release run of 0.11.1, with the default
    # vapour compression call on basic_pinch past 14 minutes (about 290 s
    # locally, 35 s before #748 and #749 made it search); 45 minutes.
    # notebooks-hpr took 9.7 on 2026-12-25 with a fifth notebook, and about 13
    # if one worker gets its two longest (6.4 and 6.0): 20 minutes.
    # unit took 25.7 on the way to main on 2026-12-25, and its 30 minutes ran
    # out the next day with every test so far passing: 45 minutes.
    jobs = workflow("ci.yml")["jobs"]
    lanes = {
        row["lane"]: row["timeout"]
        for job in ("tests", "compat")
        for row in jobs[job]["strategy"]["matrix"]["include"]
    }
    assert lanes == {
        "unit": "45",
        "tespy": "10",
        "notebooks-hpr": "20",
        "unit-py312": "35",
        "unit-py313": "35",
        "floors": "35",
        "performance": "45",
    }
    timeouts = {name: job.get("timeout-minutes") for name, job in jobs.items()}
    assert timeouts["solver"] == "45"
    assert timeouts["build"] == "5"
    assert timeouts["smoke"] == "10"
    assert timeouts["smoke-platforms"] == "10"
    assert timeouts["lint"] == "15"


def test_every_ci_lane_is_present():
    jobs = workflow("ci.yml")["jobs"]
    include = jobs["tests"]["strategy"]["matrix"]["include"]
    # One Python on every change; the rest of the matrix is for release.
    assert {row["lane"] for row in include} == {
        "unit",
        "tespy",
        "notebooks-hpr",
    }
    # The docs build and the dependency audit take under a minute each and
    # were billed a whole one as their own jobs: they run in the lint job,
    # even after a lint failure, so each reports.
    assert "audit" not in jobs
    lint = jobs["lint"]["steps"]
    (docs,) = [step for step in lint if "-m docs" in step.get("run", "")]
    assert docs["if"] == "${{ !cancelled() }}"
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
    # The unit lane shares the runner's cores between test workers, and so do
    # its release lanes. A benchmark is timed on a core of its own.
    assert "-n auto" in runs(jobs["tests"])
    workers = {row["lane"]: row["workers"] for row in compat}
    assert workers == {
        "unit-py312": "auto",
        "unit-py313": "auto",
        "floors": "auto",
        "performance": "0",
    }
    assert '-n "$WORKERS"' in runs(jobs["compat"])
    # HPR tutorial notebooks run once, in their own lane.
    assert markers["tespy"] == "tespy and not tutorial_profile"
    assert markers["notebooks-hpr"] == "tespy and tutorial_profile"
    # One Linux job smoke-tests every surface: as a matrix, nine jobs of
    # under a minute each were billed a whole minute apiece.
    smoke = jobs["smoke"]
    assert "strategy" not in smoke
    assert smoke["runs-on"] == "ubuntu-latest"
    assert smoke["env"]["SURFACES"].split() == [
        "core",
        "dashboard",
        "notebook",
        "brayton_cycle",
        "tespy",
        "synthesis",
        "highs",
        "couenne",
        "full",
    ]
    assert "SOURCE_DATE_EPOCH" in runs(jobs["build"])


def test_windows_and_macos_smoke_run_only_when_headed_for_main():
    # Billed at about 2 and 10 times Linux, so a release runs them, not every
    # pull request; CI OK (main) requires them.
    job = workflow("ci.yml")["jobs"]["smoke-platforms"]
    assert job["if"] == (
        "${{ github.base_ref == 'main' || github.ref == 'refs/heads/main' }}"
    )
    assert job["strategy"]["matrix"]["os"] == ["windows-latest", "macos-latest"]
    assert "optional_install_smoke.py core" in runs(job)
    assert "artifact_install_smoke.py --surface core" in runs(job)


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
    surfaces = set(jobs["smoke"]["env"]["SURFACES"].split())
    pyproject = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text())
    assert surfaces == {"core", *pyproject["project"]["optional-dependencies"]}
    parser = optional_install_smoke.build_parser()
    for surface in surfaces:
        assert parser.parse_args([surface]).surface == surface
    # full contains the tespy extra, so its wheel runs the tespy artifact path.
    assert "full) artifact=tespy" in runs(jobs["smoke"])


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


def test_version_bump_pushes_with_the_deploy_key():
    # Since the develop ruleset (2026-12-01) requires a pull request and CI OK,
    # GITHUB_TOKEN's push is refused and Actions cannot be a bypass actor; a
    # deploy key can, and is on the ruleset's bypass list.
    job = workflow("bump-version.yml")["jobs"]["bump"]
    (checkout,) = (
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["ssh-key"] == "${{ secrets.VERSION_BUMP_DEPLOY_KEY }}"


def test_version_bump_stops_with_a_clear_message_without_the_deploy_key():
    # Without the secret, checkout falls back to GITHUB_TOKEN and the push is
    # refused only at the end, with the ruleset's message.
    first = workflow("bump-version.yml")["jobs"]["bump"]["steps"][0]
    assert first["env"] == {
        "HAS_DEPLOY_KEY": "${{ secrets.VERSION_BUMP_DEPLOY_KEY != '' }}"
    }
    assert '[ "$HAS_DEPLOY_KEY" = "true" ]' in first["run"]
    assert "VERSION_BUMP_DEPLOY_KEY" in first["run"]
    assert "exit 1" in first["run"]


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
    audit = workflow("ci.yml")["jobs"]["lint"]
    steps = audit["steps"]
    check = next(step for step in steps if "pip-audit" in step.get("run", ""))
    assert check["if"] == "${{ !cancelled() }}"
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
