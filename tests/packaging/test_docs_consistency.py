"""Structural checks for the user-facing documentation surface."""

from __future__ import annotations

import json
import re
from pathlib import Path

import OpenPinch
from OpenPinch.resources import list_notebooks, list_sample_cases
from tests.support.paths import REPOSITORY_ROOT

REPO_ROOT = REPOSITORY_ROOT
DOCS_ROOT = REPO_ROOT / "docs"
README = REPO_ROOT / "README.md"
RTD_CONFIG = REPO_ROOT / ".readthedocs.yaml"

GUIDES_ROOT = DOCS_ROOT / "guides"
API_ROOT = DOCS_ROOT / "api"
EXAMPLES_ROOT = DOCS_ROOT / "examples"
RETIRED_CURRENT_CONTRACT_STRINGS = (
    "OpenPinch.main",
    "OpenPinch.classes",
    "OpenPinch.services",
    "OpenPinch.lib",
    "OpenPinch.utils",
    "OpenPinch.streamlit_webviewer",
    "pinch_analysis_service",
    "/etc/zshenv",
    "target()",
    "add_component",
    "set_variant_input",
    "solve_variant",
)

STALE_DOC_STRINGS = (
    "openpinch run",
    "openpinch graph",
    "openpinch validate",
    "openpinch sample",
    "``run`` for end-to-end analysis",
    "``graph`` for HTML graph export",
    "``validate`` for payload preflight checks",
    "``sample`` for copying packaged sample cases",
)

GUIDE_REQUIRED_HEADINGS = (
    "Purpose\n-------",
    "Prerequisites\n-------------",
    "Runnable Workflow\n-----------------",
    "Expected Output\n---------------",
    "Interpretation\n--------------",
    "Next Steps\n----------",
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _guide_family(guide: str) -> str:
    """A guide and the task pages split from it (wave 11 row 11.19)."""
    pages = (guide, *SPLIT_GUIDES.get(guide, ()))
    return "\n".join(_read(GUIDES_ROOT / f"{page}.rst") for page in pages)


def _docs_text(paths: list[Path] | None = None) -> str:
    if paths is None:
        paths = [*DOCS_ROOT.rglob("*.rst"), README]
    return "\n".join(_read(path) for path in paths)


def test_current_documents_reject_retired_api_claims():
    # The release notes record removals, so they may name retired APIs.
    current = [
        path
        for path in DOCS_ROOT.rglob("*.rst")
        if path.name != "release-notes.rst" and "_build" not in path.parts
    ]
    current_documents = "\n".join(
        [_docs_text([*current, README]), _read(REPO_ROOT / "AGENTS.md")]
    )

    for stale in RETIRED_CURRENT_CONTRACT_STRINGS:
        assert stale not in current_documents


def test_rtd_configuration_keeps_strict_python314_build():
    config = _read(RTD_CONFIG)

    assert 'python: "3.14"' in config
    assert "configuration: docs/conf.py" in config
    assert "fail_on_warning: true" in config
    # Docs dependencies come from uv.lock, with the same uv version as CI.
    assert "uv sync --frozen --no-dev --group docs" in config
    ci = _read(REPO_ROOT / ".github" / "workflows" / "ci.yml")
    uv_version = re.search(r'UV_VERSION: "([^"]+)"', ci).group(1)
    assert f"asdf install uv {uv_version}" in config


def test_top_level_navigation_uses_user_first_information_architecture():
    index = _read(DOCS_ROOT / "index.rst")

    for phrase in (
        "I want to solve a case",
        "I need to understand the method",
        "I am building a reusable study",
        "getting-started",
        "overview/index",
        "fundamentals/index",
        "guides/index",
        "api/index",
        "examples/index",
        "developer/index",
    ):
        assert phrase in index

    assert index.index("getting-started") < index.index("overview/index")


def test_getting_started_is_canonical_first_run_page():
    page = _read(DOCS_ROOT / "getting-started.rst")

    assert ":orphan:" not in page
    assert "from OpenPinch import PinchProblem" in page
    assert "problem.target.all_heat_integration()" in page
    assert "PinchWorkspace" in page
    assert "Observation" in page or "observe" in page


def test_guides_use_the_public_root_workflow_and_current_vocabulary():
    guide_pages = sorted(
        path for path in GUIDES_ROOT.glob("*.rst") if path.name != "index.rst"
    )

    assert guide_pages
    for path in guide_pages:
        text = _read(path)
        assert "from OpenPinch.application" not in text
        assert "pinch_analysis_service" not in text
        assert "problem.target()" not in text
        assert "problem.add_component" not in text


def test_utility_placement_guide_documents_the_complete_public_contract():
    page = _read(GUIDES_ROOT / "utility-placement-optimisation.rst")

    for heading in GUIDE_REQUIRED_HEADINGS:
        assert heading in page
    for phrase in (
        "isothermal=4",
        "sensible=0",
        "master zone",
        "Process Zone",
        "Site",
        "Community",
        "Region",
        "existing utilities",
        "period_ids",
        "workspace.cases",
        "utility_placement_result",
        "workspace.add",
        "process_case.plot.grand_composite_curve",
        "site_case.plot.total_site_profiles",
        "standard GCC",
        "Total Site Profile",
        "kW/K",
        "at least 2",
        "19_utility_placement_optimisation.ipynb",
    ):
        assert phrase in page
    assert "problem.plot.utility_placement" not in page
    assert "residual_utility(base_target=heat_pump)" in page
    assert "utility_placement(base_target=" in page
    assert "isothermal_level_count" not in page
    assert "sensible_level_count" not in page
    assert "replacement_input" not in page
    assert "utility_placement_summary_frame" not in page
    assert "objective=" not in page
    assert "electricity_price" not in page
    assert "cogeneration_eligible" not in page
    assert "openpinch utility" not in page
    assert "command-line" not in page.lower()


def test_heat_recovery_dt_min_docs_cover_complete_public_contract() -> None:
    guide = _read(GUIDES_ROOT / "heat-recovery-dt-min.rst")
    guide_index = _read(GUIDES_ROOT / "index.rst")
    capability_matrix = _read(DOCS_ROOT / "overview" / "capability-matrix.rst")
    workflow_map = _read(DOCS_ROOT / "overview" / "workflow-map.rst")
    fundamentals = _read(DOCS_ROOT / "fundamentals" / "pinch-analysis.rst")
    problem_api = _read(API_ROOT / "pinchproblem.rst")
    workspace_api = _read(API_ROOT / "pinchworkspace.rst")
    service_layer = _read(API_ROOT / "service-layer.rst")
    notebook_series = _read(EXAMPLES_ROOT / "notebook-series.rst")

    for heading in GUIDE_REQUIRED_HEADINGS:
        assert heading in guide
    for phrase in (
        "problem.target.heat_recovery_dt_min(",
        ".target.all_periods.heat_recovery_dt_min(",
        "workspace.cases",
        "HeatRecoveryDtMinResult",
        "at_thermodynamic_limit",
        "zero_recovery_boundary",
        "solved",
        "thermodynamic limit",
        "threshold problem",
        "greatest feasible ``dt_min``",
        "positive global ``dt_min``",
        "delta_degC",
        "workers=2",
        'model_dump(mode="json")',
        "period_results",
        "Community",
        "Region",
        "EMAT",
        "02_focused_direct_and_total_site.ipynb",
        "06_multiperiod_heat_integration.ipynb",
    ):
        assert phrase in guide

    assert "heat-recovery-dt-min" in guide_index
    assert "heat_recovery_dt_min" in capability_matrix
    assert "heat_recovery_dt_min" in workflow_map
    assert "greatest feasible" in fundamentals
    assert "threshold problem" in fundamentals
    assert "HeatRecoveryDtMinResult" in problem_api
    assert "heat_recovery_dt_min" in workspace_api
    assert "calculate_heat_recovery_dt_min" in service_layer
    assert "equivalent global ``dt_min``" in notebook_series


def test_packaged_assets_are_documented_in_examples_and_guides():
    combined = _docs_text(
        [
            EXAMPLES_ROOT / "notebook-series.rst",
            EXAMPLES_ROOT / "sample-cases.rst",
            GUIDES_ROOT / "cli.rst",
            README,
        ]
    )

    for notebook_name in list_notebooks():
        assert notebook_name in combined
    for sample_case_name in list_sample_cases():
        assert sample_case_name in combined


def test_notebook_docs_keep_numbered_order_and_coverage_link():
    text = _read(EXAMPLES_ROOT / "notebook-series.rst")

    last_position = -1
    for notebook_name in list_notebooks():
        position = text.index(notebook_name)
        assert position > last_position, (
            f"notebook series has {notebook_name} out of order"
        )
        last_position = position
    assert "tutorial-coverage-map" in text


def test_public_python_surface_is_covered_by_curated_api_docs():
    combined_api = _docs_text(sorted(API_ROOT.glob("*.rst")))
    contract_page = _read(API_ROOT / "package-root.rst")

    assert OpenPinch.__all__ == ["PinchProblem", "PinchWorkspace"]
    assert "pinch_analysis_service" not in combined_api
    assert "from OpenPinch import PinchProblem, PinchWorkspace" in contract_page
    assert "process-engineer workflows begin" in contract_page.lower()
    assert "tutorial-coverage-map" in contract_page


def test_legacy_library_transition_page_is_absent_from_docs_and_navigation():
    assert not (DOCS_ROOT / "reference" / "api-lib.rst").exists()
    assert "../reference/api-lib" not in _read(API_ROOT / "index.rst")


def test_workflow_guides_do_not_recommend_concrete_application_imports():
    combined_guides = _docs_text(sorted(GUIDES_ROOT.glob("*.rst")))

    assert "from OpenPinch.application.problem import" not in combined_guides
    assert "from OpenPinch.application.workspace import" not in combined_guides


def test_architecture_docs_define_owner_directions_and_shared_optimisation():
    page = _read(DOCS_ROOT / "developer" / "architecture.rst")

    for owner in (
        "``domain``",
        "``contracts``",
        "``optimisation``",
        "``adapters``",
        "``analysis``",
        "``application``",
        "``presentation``",
    ):
        assert owner in page
    assert "Dependencies point toward domain and contracts" in page
    assert "Other services can reuse" in page
    assert "without importing any HPR module" in page
    assert "Hypothesis with seed ``20260715``" in page


def test_docs_define_stability_and_optional_dependency_boundaries():
    combined = _docs_text(
        [
            DOCS_ROOT / "overview" / "capability-matrix.rst",
            DOCS_ROOT / "overview" / "support-and-stability.rst",
            DOCS_ROOT / "developer" / "docs-conventions.rst",
            DOCS_ROOT / "developer" / "build-and-coverage.rst",
        ]
    )

    for phrase in (
        "Stable",
        "Advanced",
        "Experimental / partial",
        "openpinch[notebook]",
        "openpinch[dashboard]",
        "openpinch[synthesis]",
        "optional local audit",
    ):
        assert phrase in combined


def test_release_docs_match_the_release_workflow() -> None:
    readme = _read(REPO_ROOT / "README.md")
    guide = _read(DOCS_ROOT / "developer" / "releasing.rst")
    for phrase in (
        "release.yml",
        "CI OK",
        "bump-version.yml",
        "CI OK (main)",
        "bump-my-version bump minor",
        "Re-run failed jobs",
        "trusted publishing",
        "``pypi``",
        "SOURCE_DATE_EPOCH",
    ):
        assert phrase in guide
    assert "release.yml" in readme
    assert "CI OK (main)" in readme
    assert "bump-version.yml" in readme
    for stale in ("TestPyPI", "Prepare Release", "OpenPinch PR Gate", "patch-bump PR"):
        assert stale not in readme


def test_release_docs_describe_the_version_bump_deploy_key() -> None:
    # The develop ruleset (2026-12-01) refuses the workflow token's push; the
    # bump pushes with a deploy key the ruleset lets through.
    guide = _read(DOCS_ROOT / "developer" / "releasing.rst")
    assert "VERSION_BUMP_DEPLOY_KEY" in guide
    assert "bypass" in guide
    assert "develop`` is currently unprotected" not in guide


def test_docs_do_not_present_removed_cli_surfaces():
    combined = _docs_text()

    for stale in STALE_DOC_STRINGS:
        assert stale not in combined

    assert "openpinch notebook" in combined


def test_hen_synthesis_docs_keep_internal_cutover_and_dependency_notes():
    guide = _guide_family("heat-exchanger-network-synthesis")
    service_layer = _read(API_ROOT / "service-layer.rst")
    schemas_config = _read(API_ROOT / "schemas-and-config.rst")

    for phrase in (
        'python -m pip install "openpinch[synthesis]"',
        "idaes get-extensions",
        "problem.design.heat_exchanger_network(width=2, depth=3)",
        "HENS_SEARCH_WIDTH",
        "HENS_SEARCH_DEPTH",
        "problem.design.network_evolution(",
        "TargetOutput.design",
        'design.result.model_dump(mode="json")',
        "design.selected_network",
        "pytest -m synthesis",
        "pytest -m solver",
    ):
        assert phrase in guide

    assert "OpenPinch.analysis.heat_exchanger_networks.service" in service_layer
    assert "HeatExchangerNetworkDesignMethod" in schemas_config


def test_segmented_stream_docs_cover_input_targeting_and_hen_contracts():
    input_guide = _read(GUIDES_ROOT / "input-formats-and-validation.rst")
    hen_guide = _guide_family("heat-exchanger-network-synthesis")
    domain_model = _read(API_ROOT / "domain-model.rst")
    capability_matrix = _read(DOCS_ROOT / "overview" / "capability-matrix.rst")
    normalized_input_guide = " ".join(input_guide.split())
    normalized_hen_guide = " ".join(hen_guide.split())

    for phrase in (
        "Variable Heat-Capacity Streams",
        "segments",
        "profile",
        "target temperature must equal the next segment supply temperature",
    ):
        assert phrase in normalized_input_guide

    for phrase in (
        "Segmented Variable-Heat-Capacity Streams",
        "one physical parent",
        "does not silently substitute an average parent ``CP``",
        "segment_area_contributions",
        "maximum period-total slice area",
        "Chen area surrogate",
        "continuous NLP path",
    ):
        assert phrase in normalized_hen_guide

    assert "Runtime segment record classes are private" in domain_model
    assert "Variable heat-capacity streams" in capability_matrix


def test_heat_pump_docs_keep_advanced_workflow_boundaries():
    guide = _guide_family("heat-pump-workflows")
    fundamentals = _read(
        DOCS_ROOT / "fundamentals" / "heat-pump-and-refrigeration-methods.rst"
    )

    for phrase in (
        "problem.target.carnot_heat_pump",
        "problem.target.vapour_compression_heat_pump",
        "process.components.add_process_mvr",
        "Cascade Carnot cycles",
        "Parallel vapour compression cycles",
        "Vapour compression with MVR cascade",
        "08_carnot_heat_pump_and_refrigeration.ipynb",
        "11_process_mvr_and_cascade.ipynb",
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED",
        "three optimizations, not a joint technology-selection problem",
        "independent target for every period",
    ):
        assert phrase in guide

    assert "Simulated-cycle integration accounting" in fundamentals


def test_hpr_rtd_publishes_bounded_and_multiperiod_reliability_contracts():
    fundamentals = _read(
        DOCS_ROOT / "fundamentals" / "heat-pump-and-refrigeration-methods.rst"
    )
    reference = _read(DOCS_ROOT / "api" / "api-heat-pump.rst")
    capability = _read(DOCS_ROOT / "overview" / "capability-matrix.rst")
    support = _read(DOCS_ROOT / "overview" / "support-and-stability.rst")
    release_notes = _read(DOCS_ROOT / "release-notes.rst")

    for phrase in (
        "Bounded Search and Failure Evidence",
        "HPRFailureSummary",
        'diagnostics.model_dump(mode="json")',
        "Multiperiod Targeting Modes",
        "joint technology-selection model",
    ):
        assert phrase in fundamentals

    for phrase in (
        "Public Targeting Reliability Contract",
        "maximum_evaluations",
        "problem.components.add_process_mvr",
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED",
    ):
        assert phrase in reference

    assert "Multiperiod HPR design" in capability
    assert "typed failure diagnostics" in capability
    assert "Advanced HPR Reliability Boundary" in support
    assert "Shared-vector TESPy optimization" in support
    assert "HPR and MVR robustness and tutorial reliability" in release_notes
    assert "54 distinct assignments" in release_notes


def test_hpr_backend_and_target_owned_map_docs_publish_the_complete_boundary():
    guide = _guide_family("heat-pump-workflows")
    fundamentals = _read(
        DOCS_ROOT / "fundamentals" / "heat-pump-and-refrigeration-methods.rst"
    )
    api = _read(DOCS_ROOT / "api" / "api-heat-pump.rst")
    capability = _read(DOCS_ROOT / "overview" / "capability-matrix.rst")
    support = _read(DOCS_ROOT / "overview" / "support-and-stability.rst")
    release_notes = _read(DOCS_ROOT / "release-notes.rst")
    notebook_series = _read(EXAMPLES_ROOT / "notebook-series.rst")
    normalized_fundamentals = " ".join(fundamentals.split())

    for phrase in (
        'simulation_backend="tespy"',
        "HprPerformanceMapRequest",
        "target.hpr_performance_map",
        'model_dump(mode="json")',
        "openpinch[tespy]",
    ):
        assert phrase in guide

    for phrase in (
        "fresh design solve",
        "offdesign",
        "dew point",
        "bubble point",
        "compressor-only power",
        "no CoolProp fallback",
        "no partial map",
        "explicit N-component molar mixtures",
    ):
        assert phrase in normalized_fundamentals

    for symbol in (
        "HprTargetSimulationRecord",
        "HprPerformanceMapRequest",
        "HprPerformanceMap",
        "hpr_performance_map",
    ):
        assert symbol in api

    assert "CoolProp default; optional TESPy" in capability
    assert "openpinch[tespy]" in support
    assert "Target-owned HPR performance maps" in release_notes
    assert "Notebook 09 is the comprehensive executable target-to-map example" in guide
    assert "target-owned performance maps" in notebook_series


def test_idaes_get_extensions_follows_an_extra_that_installs_idaes():
    # Review finding 66: the README and the synthesis guide said to run
    # `idaes get-extensions` after `pip install "openpinch[synthesis]"`,
    # which does not install idaes-pse; only the couenne and full extras do,
    # and the couenne extra was named nowhere a user reads.
    import tomllib

    extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    with_idaes = {
        name
        for name, requirements in extras.items()
        if any(req.lower().startswith("idaes-pse") for req in requirements)
    }
    install = re.compile(r"openpinch\[([a-z_,\s]+)\]")
    for path in (
        README,
        GUIDES_ROOT / "heat-exchanger-network-synthesis.rst",
        API_ROOT / "cli-and-resources.rst",
        DOCS_ROOT / "developer" / "synthesis-dependency-policy.rst",
    ):
        lines = _read(path).splitlines()
        # Lines that run it: a command line, or an install line's comment.
        runs = [
            index
            for index, line in enumerate(lines)
            if "idaes get-extensions" in line
            and (line.strip().startswith("idaes") or "pip install" in line)
        ]
        for index in runs:
            installs = install.findall("\n".join(lines[: index + 1]))
            assert installs, f"{path.name}:{index + 1}: nothing installed before it"
            named = {extra.strip() for extra in installs[-1].split(",")}
            assert named & with_idaes, (
                f"{path.name}:{index + 1}: `idaes get-extensions` follows "
                f"openpinch[{installs[-1]}]"
            )
    for path in (README, GUIDES_ROOT / "heat-exchanger-network-synthesis.rst"):
        named = install.findall(_read(path))
        assert any("couenne" in extras for extras in named), path.name


def test_the_heat_pump_guides_sample_prices_are_the_samples():
    # Review finding 67: the guide's design figures were for basic_pinch with
    # steam at 10 $/MWh after the sample moved to 30 $/MWh (2026-12-03).
    import json

    sample = json.loads(
        (
            REPO_ROOT / "OpenPinch" / "tutorials" / "sample_cases" / "basic_pinch.json"
        ).read_text()
    )
    prices = {u["name"]: u["price"]["value"] for u in sample["utilities"]}
    guide = _guide_family("heat-pump-workflows")

    stated = re.search(
        r"On the basic pinch sample \(steam at (\d+) \$/MWh, cooling at (\d+)",
        guide,
    )
    assert stated is not None
    assert (float(stated[1]), float(stated[2])) == (prices["HU"], prices["CU"])


def test_the_heat_pump_guide_describes_refrigeration_in_design():
    # Wave 11 (docs survey 2026-12-10): a refrigeration target goes into a
    # design case (row 10.9), the request takes ``duty`` and ``machine``,
    # and a refrigerator's condenser air is its ``ambient_sink`` stream.
    guide = _guide_family("heat-pump-workflows")
    flat = " ".join(guide.split())

    assert "and a refrigeration target are refused" not in flat
    assert '"duty": "refrigeration"' in guide
    assert "``machine``" in guide
    assert "``ambient_sink``" in guide
    assert "``Q_amb_cold_condenser``" in guide


def test_the_docs_name_the_current_extras_unmapped_operations_and_lanes():
    # Wave 11 (docs survey 2026-12-10): the stability page names every
    # optional extra; the examples index names every unmapped operation;
    # the architecture page no longer names a Pyodide build (its CI lane
    # was removed); the dead audit plan page is gone.
    import tomllib

    extras = tomllib.loads(_read(REPO_ROOT / "pyproject.toml"))["project"][
        "optional-dependencies"
    ]
    stability = _read(DOCS_ROOT / "overview" / "support-and-stability.rst")
    for extra in ("notebook", "dashboard", "synthesis", "tespy", "couenne"):
        assert extra in extras
        assert f"openpinch[{extra}]" in stability

    examples = " ".join(_read(EXAMPLES_ROOT / "index.rst").split())
    # Notebooks 20 and 21 own heat pump network design and the ORC targets;
    # the Brayton targets are the operations left unmapped.
    assert "Brayton" in examples
    for owned in ("with_heat_pump_streams", "ORC"):
        assert owned not in examples, owned
    assert "Pyodide" not in _read(DOCS_ROOT / "developer" / "architecture.rst")
    assert not (DOCS_ROOT / "developer" / "audit-2026-10-fix-plan.rst").exists()


def test_the_decision_map_release_steps_and_guide_links_are_current():
    # Wave 11 (docs survey 2026-12-10): the decision map routes utility
    # placement and network retrofit to their notebooks; cutting a release
    # moves the Unreleased notes under the version; the network synthesis
    # guide links the heat pump guide.
    decisions = " ".join(_read(EXAMPLES_ROOT / "decision-workflows.rst").split())
    assert "notebook 19" in decisions
    # Retrofit and site design moved from notebook 16 to 22 (decision 6).
    assert "notebook 22" in decisions
    assert "notebook 16 for area addition" not in decisions
    releasing = " ".join(_read(DOCS_ROOT / "developer" / "releasing.rst").split())
    assert "Unreleased" in releasing
    hen = _guide_family("heat-exchanger-network-synthesis")
    assert ":doc:`heat-pump-workflows`" in hen


def _sphinx_config() -> dict:
    """The names docs/conf.py defines, executed as Sphinx would."""
    import runpy

    return runpy.run_path(str(DOCS_ROOT / "conf.py"))


def test_the_docs_build_is_nitpicky_with_no_dead_settings():
    # Wave 11 decision 7: nitpicky mode, no linkcheck lane. The autosummary
    # extension had no directive and the templates directory did not exist;
    # CoolProp and pint are core dependencies, so they are not mocked.
    config = _sphinx_config()

    assert config["nitpicky"] is True
    assert "sphinx.ext.autosummary" not in config["extensions"]
    assert "templates_path" not in config
    assert not {"CoolProp", "pint"} & set(config["autodoc_mock_imports"])


def test_the_api_reference_documents_every_accessor_in_one_tree():
    # Wave 11 row 11.18: problem.target, .design, .plot, .components,
    # target.all_periods and the batch accessors had no API page; the
    # contributor pages under reference/ join api/.
    accessors = _read(DOCS_ROOT / "api" / "accessors.rst")
    for owner in (
        "OpenPinch.application._problem.accessors.target.TargetAccessor",
        "OpenPinch.application._problem.accessors.target.AllPeriodsTargetAccessor",
        "OpenPinch.application._problem.accessors.design.DesignAccessor",
        "OpenPinch.presentation.graphs.problem.PlotAccessor",
        "OpenPinch.application._problem.accessors.component.ComponentAccessor",
        "OpenPinch.application._problem.output.design_view."
        "HeatExchangerNetworkDesignView",
        "OpenPinch.application.workspace.CaseBatch",
    ):
        assert f".. autoclass:: {owner}\n" in accessors, owner
    index = _read(DOCS_ROOT / "api" / "index.rst")
    assert "   accessors\n" in index
    assert not (DOCS_ROOT / "reference").exists()
    for page in ("api-analysis", "api-heat-pump", "api-classes", "api-utils"):
        assert (DOCS_ROOT / "api" / f"{page}.rst").exists(), page
        assert f"   {page}\n" in index, page


def test_the_tutorials_render_on_the_site_without_running():
    # Every packaged notebook is a page with the results of a checked run
    # (user, 2026-12-25); the docs build itself runs nothing.
    config = _sphinx_config()

    assert "myst_nb" in config["extensions"]
    assert config["nb_execution_mode"] == "off"
    pages = DOCS_ROOT / "examples" / "notebooks"
    notebooks = sorted(
        path.name
        for path in (REPO_ROOT / "OpenPinch" / "tutorials" / "notebooks").glob(
            "*.ipynb"
        )
    )
    assert sorted(path.name for path in pages.glob("*.ipynb")) == notebooks
    for name in notebooks:
        page = json.loads(_read(pages / name))
        assert any(cell.get("outputs") for cell in page["cells"]), name
    series = _read(EXAMPLES_ROOT / "notebook-series.rst")
    assert "   notebooks/*\n" in series


SPLIT_GUIDES = {
    "heat-exchanger-network-synthesis": (
        "multiperiod-network-design",
        "site-network-design",
        "network-duty-optimisation",
        "network-retrofit",
    ),
    "heat-pump-workflows": (
        "heat-pump-residual-utility",
        "heat-pumps-in-network-design",
    ),
}


def test_the_long_guides_are_split_into_task_pages():
    # Wave 11 row 11.19: the network synthesis and heat pump guides were
    # 1,375 and 1,023 lines; each task has its own page on the guide
    # template, and the guides index lists every page; ORC and energy
    # transfer get guides of their own (row 11.20).
    index = _read(GUIDES_ROOT / "index.rst")
    for guide, pages in SPLIT_GUIDES.items():
        assert len(_read(GUIDES_ROOT / f"{guide}.rst").splitlines()) < 700, guide
        for page in pages:
            text = _read(GUIDES_ROOT / f"{page}.rst")
            assert f"   {page}\n" in index, page
            for heading in ("Purpose", "Prerequisites", "Next steps"):
                assert heading in text, (page, heading)
    for page in ("organic-rankine-cycles", "energy-transfer"):
        assert f"   {page}\n" in index, page
        assert "Purpose" in _read(GUIDES_ROOT / f"{page}.rst"), page
