"""Drift guards for the public workflow and tutorial coverage manifest."""

from __future__ import annotations

import csv
import inspect
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from OpenPinch import PinchProblem, PinchWorkspace
from OpenPinch.analysis.heat_pumps.process_mvr import ProcessMVRComponent
from OpenPinch.application._problem.accessors.component import ComponentAccessor
from OpenPinch.application._problem.accessors.design import (
    DesignAccessor,
)
from OpenPinch.application._problem.accessors.target import (
    AllPeriodsTargetAccessor,
    TargetAccessor,
)
from OpenPinch.application._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from OpenPinch.application.workspace import (
    CaseBatch,
    CaseBatchAllPeriodsTargetAccessor,
    CaseBatchDesignAccessor,
    CaseBatchResult,
    CaseBatchTargetAccessor,
)
from OpenPinch.presentation.graphs.problem import PlotAccessor

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "_data" / "tutorial-coverage.csv"
OWNERS = {
    "PinchProblem": (PinchProblem, "PinchProblem"),
    "PinchWorkspace": (PinchWorkspace, "PinchWorkspace"),
    "Target": (TargetAccessor, "problem.target"),
    "All-period target": (
        AllPeriodsTargetAccessor,
        "problem.target.all_periods",
    ),
    "Components": (ComponentAccessor, "problem.components"),
    "Design": (DesignAccessor, "problem.design"),
    "Design result": (HeatExchangerNetworkDesignView, "design_result"),
    "Plot": (PlotAccessor, "problem.plot"),
    "Process MVR result": (ProcessMVRComponent, "mvr"),
    "Case batch": (CaseBatch, "batch"),
    "Batch target": (CaseBatchTargetAccessor, "batch.target"),
    "Batch all-period target": (
        CaseBatchAllPeriodsTargetAccessor,
        "batch.target.all_periods",
    ),
    "Batch design": (CaseBatchDesignAccessor, "batch.design"),
    "Batch result": (CaseBatchResult, "batch_result"),
}


UNDER_DEVELOPMENT = "unmapped; under development"


def _rows() -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _mapped_rows() -> list[dict[str, str]]:
    return [row for row in _rows() if row["coverage_status"] != UNDER_DEVELOPMENT]


def _live_operations() -> dict[str, str]:
    operations = {
        "PinchProblem.__init__": "constructor",
        "PinchWorkspace.__init__": "constructor",
    }
    for _owner_name, (owner, prefix) in OWNERS.items():
        for name, value in inspect.getmembers(owner):
            if name.startswith("_"):
                continue
            classification = (
                "property"
                if isinstance(value, property)
                else "method"
                if callable(value)
                else "accessor"
            )
            operations[f"{prefix}.{name}"] = classification
    return operations


def test_manifest_exactly_matches_live_public_inventory() -> None:
    rows = _rows()
    manifest = {row["operation"]: row["classification"] for row in rows}

    assert manifest == _live_operations()
    assert all(row["owner"] in OWNERS for row in rows)
    assert {row["coverage_status"] for row in rows} == {
        "mapped and executable",
        "mapped; documented independent replay",
        UNDER_DEVELOPMENT,
    }
    # Methods still under development stay public but no notebook shows them.
    under_development = {
        row["operation"] for row in rows if row["coverage_status"] == UNDER_DEVELOPMENT
    }
    assert under_development == {
        "problem.target.brayton_heat_pump",
        "problem.target.brayton_refrigeration",
        "batch.target.brayton_heat_pump",
        "batch.target.brayton_refrigeration",
    }
    documented_replays = {
        row["operation"]
        for row in rows
        if row["coverage_status"] == "mapped; documented independent replay"
    }
    assert documented_replays == {
        "problem.target.all_periods.carnot_heat_pump",
        "problem.target.all_periods.carnot_refrigeration",
        "problem.target.all_periods.heat_pump_and_refrigeration",
        "problem.target.all_periods.mvr_heat_pump",
        "problem.target.all_periods.vapour_compression_heat_pump",
        "problem.target.all_periods.vapour_compression_refrigeration",
    }


def test_manifest_has_complete_tutorial_and_profile_ownership() -> None:
    notebooks = {
        path.name
        for path in (ROOT / "OpenPinch" / "tutorials" / "notebooks").glob("*.ipynb")
    }
    rows = _mapped_rows()

    assert {row["primary_tutorial"] for row in rows} == notebooks
    assert all(row["primary_tutorial"] in notebooks for row in rows)
    assert all(
        row["execution_profile"] in {"base", "slow-hpr", "solver", "interactive"}
        for row in rows
    )


def test_manifest_tracks_required_semantic_dimensions_and_evidence() -> None:
    rows = _rows()
    dimensions = {
        "source_type",
        "zone_scope",
        "config_precedence",
        "placement",
        "period_scope",
        "aggregation",
        "workspace_selection",
        "hen_method",
        "plot_behavior",
        "execution_evidence",
    }

    assert dimensions <= set(rows[0])
    for dimension in dimensions:
        assert all(row[dimension] for row in rows), dimension
    combined = "\n".join(";".join(row.values()) for row in rows)
    for required_mode in (
        "packaged sample;mapping",
        "focused zone;site;total site",
        "keyword > options > stored config > default",
        "process;utility",
        "all periods",
        "per-period;weighted average",
        "named case;active case;ordered batch",
        "design_result.views",
        "return figure;explicit export",
    ):
        assert required_mode in combined


def test_rtd_coverage_summary_matches_manifest_denominator() -> None:
    summary = (ROOT / "docs" / "examples" / "tutorial-coverage-map.rst").read_text(
        encoding="utf-8"
    )
    count = len(_rows())
    mapped = len(_mapped_rows())

    assert f"**{count} operations**" in summary
    assert f"**{mapped}/{count} operations are mapped**" in summary


def test_committed_manifest_matches_generator_output() -> None:
    from scripts.generate_tutorial_coverage import render_manifest

    assert MANIFEST.read_text(encoding="utf-8") == render_manifest()


OPTION_MANIFEST = ROOT / "docs" / "_data" / "tutorial-option-coverage.csv"


def test_committed_option_manifest_matches_generator_output() -> None:
    from scripts.generate_tutorial_coverage import render_option_manifest

    assert OPTION_MANIFEST.read_text(encoding="utf-8") == render_option_manifest()


def _option_rows() -> list[dict[str, str]]:
    with OPTION_MANIFEST.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _code_source(notebook: str) -> str:
    """A notebook's code cells, joined: Markdown mentions do not count."""
    import json

    path = ROOT / "OpenPinch" / "tutorials" / "notebooks" / notebook
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    )


def test_rtd_option_summary_matches_the_option_manifest() -> None:
    summary = (ROOT / "docs" / "examples" / "tutorial-coverage-map.rst").read_text(
        encoding="utf-8"
    )
    rows = _option_rows()
    shown = sum(row["coverage_status"] == "demonstrated" for row in rows)

    assert f"**{shown}/{len(rows)} key options are demonstrated**" in summary


def test_a_demonstrated_option_is_in_its_notebooks_code() -> None:
    operations = {row["operation"] for row in _rows()}
    for row in _option_rows():
        assert row["operation"] in operations, row
        if row["coverage_status"] == "demonstrated":
            assert row["source_text"] in _code_source(row["primary_tutorial"]), row


def test_observation_operations_are_not_explicit_execution() -> None:
    modes = {row["operation"]: row["semantic_mode"] for row in _rows()}

    observations = {
        "PinchProblem.validate",
        "PinchProblem.compare_to",
        "PinchProblem.to_problem_json",
        "PinchWorkspace.compare_cases",
        "PinchWorkspace.list_cases",
        "PinchWorkspace.to_bundle",
        "batch.reports",
        "batch.summary_frames",
        "design_result.views",
        "mvr.work_for_zone",
    }
    assert {modes[name] for name in observations} == {"cached observation"}
    plots = {
        row["semantic_mode"]
        for row in _rows()
        if row["owner"] == "Plot"
        and row["operation"]
        not in {"problem.plot.export", "problem.plot.export_gallery"}
    }
    assert plots == {"cached observation"}
    assert modes["PinchWorkspace.save_bundle"] == "explicit side effect"
    assert modes["problem.target.direct_heat_integration"] == "explicit execution"
    assert modes["problem.design.heat_exchanger_network"] == "explicit execution"


def test_optional_dependencies_name_real_extras() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(pyproject["project"]["optional-dependencies"])
    rows = _rows()

    for row in rows:
        value = row["optional_dependency"].split(" (")[0]
        assert value in extras | {"none", "n/a"}, row["operation"]
    by_operation = {row["operation"]: row["optional_dependency"] for row in rows}
    assert by_operation["problem.plot.composite_curve"] == "notebook"
    assert by_operation["problem.plot.export"] == "notebook"
    assert by_operation["problem.plot.catalog"] == "none"
    assert by_operation["problem.design.heat_exchanger_network"] == "synthesis"
    assert by_operation["problem.target.vapour_compression_heat_pump"].startswith(
        "tespy"
    )
    assert by_operation["problem.target.hpr_performance_map"].startswith("tespy")
    assert by_operation["problem.components.add_process_mvr"] == "none"
    assert by_operation["problem.target.carnot_heat_pump"] == "none"


def test_execution_evidence_matches_ci_gating() -> None:
    evidence = {row["execution_profile"]: set() for row in _rows()}
    for row in _rows():
        evidence[row["execution_profile"]].add(row["execution_evidence"])
    text = "\n".join(row["execution_evidence"] for row in _rows())

    assert "opt-in executable profile: interactive" not in text
    assert "opt-in executable profile: slow-hpr" not in text
    assert "opt-in slow-hpr" not in text
    assert "routine pytest execution" in evidence["interactive"]
    assert "main-bound solver CI execution" in evidence["solver"]


def test_design_views_row_describes_every_period_without_an_average():
    row = next(row for row in _rows() if row["operation"] == "design_result.views")

    assert row["primary_tutorial"] == "17_multiperiod_hen_synthesis.ipynb"
    assert row["period_scope"] == "all periods"
    assert row["aggregation"] == "per-period"


def test_an_option_is_placed_by_the_strongest_page_that_names_it():
    from scripts.generate_tutorial_coverage import option_coverage

    rows = option_coverage(
        ["HPR_A", "HPR_B", "HPR_C", "HPR_D"],
        notebooks={"09_hp.ipynb": 'options={"HPR_A": 1, "HPR_BB": 2}'},
        guides={"guides/hp.rst": "``HPR_A`` and ``HPR_B``"},
        reference_only={"HPR_C"},
        internal={"HPR_D"},
    )

    assert rows == [
        ("HPR_A", "notebook", "09_hp.ipynb"),
        ("HPR_B", "guide", "guides/hp.rst"),
        ("HPR_C", "reference only", ""),
        ("HPR_D", "internal", ""),
    ]


@pytest.mark.parametrize(
    ("reference_only", "message"),
    [
        (set(), "HPR_NEW is in no notebook or guide"),
        ({"HPR_NEW", "HPR_OLD"}, "HPR_OLD is listed as reference only"),
    ],
)
def test_an_option_cannot_be_added_or_covered_unnoticed(reference_only, message):
    from scripts.generate_tutorial_coverage import option_coverage

    with pytest.raises(ValueError, match=message):
        option_coverage(
            ["HPR_NEW", "HPR_OLD"],
            notebooks={"09_hp.ipynb": "HPR_OLD"},
            guides={},
            reference_only=reference_only,
            internal=set(),
        )


CONFIGURATION_MANIFEST = ROOT / "docs" / "_data" / "configuration-option-coverage.csv"


def test_committed_configuration_manifest_matches_generator_output() -> None:
    from scripts.generate_tutorial_coverage import render_configuration_manifest

    text = render_configuration_manifest()

    assert text.splitlines()[0] == "option,group,coverage,first_shown_in"
    assert CONFIGURATION_MANIFEST.read_text(encoding="utf-8") == text


def test_rtd_configuration_summary_matches_the_manifest() -> None:
    page = (ROOT / "docs" / "examples" / "tutorial-coverage-map.rst").read_text(
        encoding="utf-8"
    )
    with CONFIGURATION_MANIFEST.open(newline="", encoding="utf-8") as stream:
        counts = Counter(row["coverage"] for row in csv.DictReader(stream))

    assert (
        f"**{counts['notebook']} are in a notebook, {counts['guide']} only in a "
        f"guide, {counts['reference only']} only in the reference and "
        f"{counts['internal']} are internal**"
    ) in " ".join(page.split())
