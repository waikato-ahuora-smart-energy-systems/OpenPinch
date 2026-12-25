"""Generate the operation-level tutorial coverage manifest."""

from __future__ import annotations

import csv
import inspect
import io
import json
import re
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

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
from OpenPinch.application._problem.targeting.catalog import METHOD_CATALOG
from OpenPinch.application.workspace import (
    CaseBatch,
    CaseBatchAllPeriodsTargetAccessor,
    CaseBatchDesignAccessor,
    CaseBatchResult,
    CaseBatchTargetAccessor,
)
from OpenPinch.domain.configuration_fields import (
    CONFIG_FIELD_SPECS,
    INTERNAL_METHOD_OPTION_KEYS,
)
from OpenPinch.presentation.graphs.problem import PlotAccessor

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs" / "_data" / "tutorial-coverage.csv"

NOTEBOOK_DIR = ROOT / "OpenPinch" / "tutorials" / "notebooks"
# Tutorial number -> file name and execution profile, read from each
# notebook's metadata["openpinch"] block (the single source for both).
NOTEBOOKS = {
    int(path.name[:2]): path.name for path in sorted(NOTEBOOK_DIR.glob("*.ipynb"))
}
NOTEBOOK_PROFILES = {
    number: json.loads((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))["metadata"][
        "openpinch"
    ]["profile"]
    for number, name in NOTEBOOKS.items()
}

TARGET_TUTORIALS = {
    "all_heat_integration": 1,
    "direct_heat_integration": 2,
    "indirect_heat_integration": 2,
    "total_site_heat_integration": 2,
    "heat_exchanger_area_and_cost": 7,
    "heat_recovery_dt_min": 2,
    "hpr_load_kinks": 8,
    "hpr_performance_map": 9,
    "hpr_refrigerant_screen": 8,
    "exergy": 7,
    "carnot_heat_pump": 8,
    "heat_pump_and_refrigeration": 8,
    "hpr_cycles": 8,
    "carnot_refrigeration": 8,
    "vapour_compression_heat_pump": 9,
    "vapour_compression_refrigeration": 9,
    "mvr_heat_pump": 11,
    "cogeneration": 12,
    "sun_smith_cogeneration": 12,
    "varbanov_small_turbine_cogeneration": 12,
    "varbanov_large_turbine_cogeneration": 12,
    "isentropic_cogeneration": 12,
    "cogeneration_models": 12,
    "energy_transfer": 14,
    "carnot_orc": 21,
    "organic_rankine_cycle": 21,
    "all_periods": 6,
    "utility_placement": 19,
}
ALL_PERIOD_TUTORIALS = {
    "all_heat_integration": 6,
    "direct_heat_integration": 6,
    "indirect_heat_integration": 6,
    "total_site_heat_integration": 6,
    "heat_exchanger_area_and_cost": 7,
    "heat_recovery_dt_min": 6,
    "exergy": 7,
    "energy_transfer": 14,
    "carnot_heat_pump": 10,
    "heat_pump_and_refrigeration": 10,
    "carnot_refrigeration": 10,
    "hpr_load_kinks": 6,
    "vapour_compression_heat_pump": 10,
    "vapour_compression_refrigeration": 10,
    "mvr_heat_pump": 10,
    "cogeneration": 13,
    "sun_smith_cogeneration": 13,
    "varbanov_small_turbine_cogeneration": 13,
    "varbanov_large_turbine_cogeneration": 13,
    "isentropic_cogeneration": 13,
    "utility_placement": 19,
    "carnot_orc": 21,
    "organic_rankine_cycle": 21,
}
# Public methods still under development: no notebook demonstrates them.
UNDER_DEVELOPMENT_METHODS = frozenset(
    {
        "brayton_heat_pump",
        "brayton_refrigeration",
    }
)
UNDER_DEVELOPMENT_STATUS = "unmapped; under development"
DOCUMENTED_ALL_PERIOD_HPR_METHODS = frozenset(
    {
        "heat_pump_and_refrigeration",
        "carnot_heat_pump",
        "carnot_refrigeration",
        "vapour_compression_heat_pump",
        "vapour_compression_refrigeration",
        "mvr_heat_pump",
    }
)
DESIGN_TUTORIALS = {
    "design_basis": 17,
    "heat_exchanger_network": 15,
    "network_record": 16,
    "pinch_design": 16,
    "thermal_derivative": 16,
    "network_evolution": 16,
    "optimise_duties": 16,
    "retrofit": 22,
    "retrofit_heat_pumps": 22,
    "total_site_heat_exchanger_network": 22,
}
PLOT_TUTORIALS = {
    "catalog": 1,
    "data": 1,
    "composite_curve": 1,
    "shifted_composite_curve": 1,
    "balanced_composite_curve": 1,
    "grand_composite_curve": 1,
    "real_grand_composite_curve": 1,
    "total_site_profiles": 2,
    "site_utility_grand_composite_curve": 2,
    "exergetic_grand_composite_curve": 7,
    "exergetic_net_load_profiles": 7,
    "grand_composite_curve_with_heat_pump": 8,
    "net_load_profiles_with_heat_pump": 8,
    "grand_composite_curve_with_refrigeration": 8,
    "net_load_profiles_with_refrigeration": 8,
    "energy_transfer_diagram": 14,
    "grand_composite_curve_with_orc": 21,
    "net_load_profiles_with_orc": 21,
    "net_load_profiles": 18,
    "export": 18,
    "export_gallery": 18,
}


def _public_members(owner: type) -> list[tuple[str, object]]:
    return [
        (name, value)
        for name, value in inspect.getmembers(owner)
        if not name.startswith("_")
    ]


def _classification(value: object) -> str:
    if isinstance(value, property):
        return "property"
    if callable(value):
        return "method"
    return "accessor"


SIDE_EFFECT_OPERATIONS = frozenset(
    {"export", "export_gallery", "export_excel", "save_bundle", "show_dashboard"}
)
PREPARATION_OPERATIONS = frozenset(
    {
        "activate",
        "add",
        "deactivate",
        "from_bundle",
        "load",
        "load_bundle",
        "residual_utility",
        "scenario",
        "set_case_input",
        "set_dt_cont_multiplier",
        "update_options",
        "use_case",
        "with_utilities_from",
    }
)
# Read state without running an analysis. Plots and design-result views are
# observations by owner; a plot raises on an unsolved problem rather than
# running anything.
OBSERVATION_OPERATIONS = frozenset(
    {
        "case",
        "cases",
        "catalog",
        "compare_cases",
        "compare_to",
        "data",
        "list_cases",
        "metrics",
        "reports",
        "report",
        "summary_frame",
        "summary_frames",
        "to_bundle",
        "to_problem_json",
        "validate",
        "validation_report",
        "work_for_zone",
    }
)
OBSERVATION_OWNERS = frozenset({"Plot", "Design result"})


def _mode(owner_name: str, name: str, classification: str) -> str:
    if name in SIDE_EFFECT_OPERATIONS:
        return "explicit side effect"
    if name in PREPARATION_OPERATIONS:
        return "preparation"
    if (
        classification in {"property", "accessor"}
        or name in OBSERVATION_OPERATIONS
        or owner_name in OBSERVATION_OWNERS
    ):
        return "cached observation"
    return "explicit execution"


def _optional_dependency(owner_name: str, name: str) -> str:
    """Return the extras an operation needs beyond the base install."""
    if owner_name == "Plot":
        return "none" if name in {"catalog", "data"} else "notebook"
    if name == "export_excel":
        return "notebook"
    if name == "show_dashboard":
        return "dashboard"
    if owner_name in {"Design", "Batch design", "Design result"}:
        return "synthesis"
    spec = METHOD_CATALOG.get(f"target.{name}")
    if spec is not None and spec.optional_dependencies:
        return "; ".join(spec.optional_dependencies)
    return "none"


def _profile_evidence(profile: str) -> str:
    """Return how CI runs the notebook behind a profile."""
    if profile == "slow-hpr":
        return "routine notebooks-hpr CI execution"
    if profile == "solver":
        return "main-bound solver CI execution"
    return "routine pytest execution"


def _dimensions(
    owner_name: str,
    name: str,
    tutorial_number: int,
    profile: str,
) -> dict[str, str]:
    operation = f"{owner_name}.{name}".lower()
    return {
        "source_type": (
            "packaged sample;mapping"
            if name in {"__init__", "load"}
            else "workspace bundle"
            if name in {"load_bundle", "save_bundle", "from_bundle", "to_bundle"}
            else "n/a"
        ),
        "zone_scope": (
            "focused zone;site;total site"
            if tutorial_number in {2, 14}
            else "site"
            if "target" in operation
            else "n/a"
        ),
        "config_precedence": (
            "target-owned winning record"
            if name == "hpr_performance_map"
            else "keyword > options > stored config > default"
            if owner_name
            in {
                "Target",
                "All-period target",
                "Batch target",
                "Batch all-period target",
                "Components",
                "Batch design",
                "Design",
            }
            else "stored fallback"
            if name in {"config", "update_options", "set_dt_cont_multiplier"}
            else "n/a"
        ),
        "placement": (
            "process;utility"
            if "carnot" in name
            else "process"
            if name in {"add_process_mvr", "mvr_heat_pump"}
            else "n/a"
        ),
        "period_scope": "all periods"
        if "period" in owner_name.lower() or operation == "design result.views"
        else "selected period",
        "aggregation": (
            "per-period"
            if operation == "design result.views"
            else "per-period;weighted average"
            if tutorial_number in {6, 10, 13, 17}
            else "single result"
        ),
        "workspace_selection": (
            "named case;active case;ordered batch"
            if owner_name.startswith("Batch") or owner_name == "Case batch"
            else "active case"
            if owner_name == "PinchWorkspace"
            else "n/a"
        ),
        "hen_method": (
            name
            if owner_name in {"Design", "Batch design"}
            else "ranked result inspection"
            if owner_name == "Design result"
            else "n/a"
        ),
        "plot_behavior": (
            "return figure;explicit export"
            if owner_name == "Plot" and name in {"export", "export_gallery"}
            else "return figure"
            if owner_name == "Plot"
            else "n/a"
        ),
        "execution_evidence": (
            "guarded TESPy and routine fake pytest execution"
            if name == "hpr_performance_map"
            else "documented independent replay; related shared-design scalar "
            "optimization in routine notebooks-hpr CI execution"
            if owner_name == "All-period target"
            and name in DOCUMENTED_ALL_PERIOD_HPR_METHODS
            else "detached observation contract; routine pytest execution"
            if name
            in {
                "master_zone",
                "results",
                "period_results",
                "hot_streams",
                "cold_streams",
                "hot_utilities",
                "cold_utilities",
            }
            else "retained-period chaining; routine pytest execution"
            if owner_name == "All-period target" and name == "exergy"
            else "batch delegation contract; " + _profile_evidence(profile)
            if owner_name.startswith("Batch") or owner_name == "Case batch"
            else _profile_evidence(profile)
        ),
    }


def _problem_tutorial(name: str) -> int:
    if name in {"residual_utility", "with_utilities_from", "copy", "compare"}:
        return 8
    if name == "with_heat_pump_streams":
        return 20
    if name == "utility_placement_result":
        return 19
    if name in {"period_ids", "period_results", "with_periods"}:
        return 6
    if name in {"components", "process_components"}:
        return 11
    if name == "design":
        return 15
    if name in {"compare_to", "config", "set_dt_cont_multiplier", "update_options"}:
        return 4
    if name in {
        "hot_streams",
        "cold_streams",
        "hot_utilities",
        "cold_utilities",
        "master_zone",
    }:
        return 3
    if name in {
        "target",
        "validate",
        "validation_report",
        "source_validation_report",
        "project_name",
    }:
        return 1
    return 18


def _workspace_tutorial(name: str) -> int:
    if name == "add":
        return 19
    if name in {
        "active_case_name",
        "case",
        "cases",
        "compare_cases",
        "compare_to",
        "config",
        "list_cases",
        "scenario",
        "set_dt_cont_multiplier",
        "target",
        "update_options",
        "use_case",
    }:
        return 4
    if name in {
        "from_bundle",
        "load",
        "load_bundle",
        "master_zone",
        "metrics",
        "problem_data",
        "problem_filepath",
        "report",
        "results",
        "save_bundle",
        "set_case_input",
        "summary_frame",
        "to_bundle",
        "to_problem_json",
        "validate",
        "validation_report",
    }:
        return 5
    return 18


def _rows() -> list[dict[str, str]]:
    specifications = (
        ("PinchProblem", PinchProblem, "PinchProblem", _problem_tutorial),
        ("PinchWorkspace", PinchWorkspace, "PinchWorkspace", _workspace_tutorial),
        ("Target", TargetAccessor, "problem.target", TARGET_TUTORIALS.__getitem__),
        (
            "All-period target",
            AllPeriodsTargetAccessor,
            "problem.target.all_periods",
            ALL_PERIOD_TUTORIALS.__getitem__,
        ),
        ("Components", ComponentAccessor, "problem.components", lambda _name: 11),
        ("Design", DesignAccessor, "problem.design", DESIGN_TUTORIALS.__getitem__),
        (
            "Design result",
            HeatExchangerNetworkDesignView,
            "design_result",
            lambda name: 17 if name == "views" else 15,
        ),
        ("Plot", PlotAccessor, "problem.plot", PLOT_TUTORIALS.__getitem__),
        (
            "Process MVR result",
            ProcessMVRComponent,
            "mvr",
            lambda _name: 11,
        ),
        (
            "Case batch",
            CaseBatch,
            "batch",
            lambda name: 18 if name == "export_excel" else 4,
        ),
        (
            "Batch target",
            CaseBatchTargetAccessor,
            "batch.target",
            TARGET_TUTORIALS.__getitem__,
        ),
        (
            "Batch all-period target",
            CaseBatchAllPeriodsTargetAccessor,
            "batch.target.all_periods",
            ALL_PERIOD_TUTORIALS.__getitem__,
        ),
        (
            "Batch design",
            CaseBatchDesignAccessor,
            "batch.design",
            DESIGN_TUTORIALS.__getitem__,
        ),
        ("Batch result", CaseBatchResult, "batch_result", lambda _name: 4),
    )
    rows = []
    constructor_rows = (
        ("PinchProblem", "PinchProblem.__init__", 1),
        ("PinchWorkspace", "PinchWorkspace.__init__", 4),
    )
    for owner_name, operation, tutorial_number in constructor_rows:
        profile = NOTEBOOK_PROFILES[tutorial_number]
        rows.append(
            {
                "owner": owner_name,
                "operation": operation,
                "classification": "constructor",
                "semantic_mode": "preparation",
                "primary_tutorial": NOTEBOOKS[tutorial_number],
                "secondary_tutorials": "",
                "execution_profile": profile,
                "optional_dependency": "none",
                "coverage_status": "mapped and executable",
                **_dimensions(owner_name, "__init__", tutorial_number, profile),
            }
        )
    for owner_name, owner, prefix, tutorial_for in specifications:
        for name, value in _public_members(owner):
            if name in UNDER_DEVELOPMENT_METHODS:
                rows.append(_under_development_row(owner_name, prefix, name, value))
                continue
            tutorial_number = tutorial_for(name)
            profile = NOTEBOOK_PROFILES[tutorial_number]
            classification = _classification(value)
            rows.append(
                {
                    "owner": owner_name,
                    "operation": f"{prefix}.{name}",
                    "classification": classification,
                    "semantic_mode": _mode(owner_name, name, classification),
                    "primary_tutorial": NOTEBOOKS[tutorial_number],
                    "secondary_tutorials": (
                        NOTEBOOKS[4]
                        if owner_name.startswith("Batch") and tutorial_number != 4
                        else ""
                    ),
                    "execution_profile": profile,
                    "optional_dependency": _optional_dependency(owner_name, name),
                    "coverage_status": (
                        "mapped; documented independent replay"
                        if owner_name == "All-period target"
                        and name in DOCUMENTED_ALL_PERIOD_HPR_METHODS
                        else "mapped and executable"
                    ),
                    **_dimensions(owner_name, name, tutorial_number, profile),
                }
            )
    return rows


def _under_development_row(
    owner_name: str,
    prefix: str,
    name: str,
    value: object,
) -> dict[str, str]:
    """Return the manifest row for a public method no notebook demonstrates."""
    classification = _classification(value)
    return {
        "owner": owner_name,
        "operation": f"{prefix}.{name}",
        "classification": classification,
        "semantic_mode": _mode(owner_name, name, classification),
        "primary_tutorial": "",
        "secondary_tutorials": "",
        "execution_profile": "n/a",
        "optional_dependency": "n/a",
        "coverage_status": UNDER_DEVELOPMENT_STATUS,
        **_dimensions(owner_name, name, 0, "n/a"),
        "execution_evidence": "none: under development",
    }


def render_manifest() -> str:
    """Return the manifest CSV text generated from the live public surface."""
    rows = _rows()
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


OPTION_DESTINATION = ROOT / "docs" / "_data" / "tutorial-option-coverage.csv"
# Key options of mapped operations: an operation counts as covered when any
# notebook calls it, so these track the choices that change what it does.
# Each row: operation, option, the source text that shows it, and the
# notebook number that demonstrates it (None while no notebook does).
KEY_OPTIONS = (
    ("problem.design.heat_exchanger_network", "heat_pump", "heat_pump=", 20),
    (
        "problem.design.heat_exchanger_network",
        "heat_pump_cost",
        "heat_pump_cost=",
        20,
    ),
    (
        "problem.design.heat_exchanger_network",
        'heat_pump duty "refrigeration"',
        '"duty": "refrigeration"',
        None,
    ),
    (
        "problem.design.heat_exchanger_network",
        "HENS_HEAT_PUMP_FREE",
        "HENS_HEAT_PUMP_FREE",
        20,
    ),
    (
        "problem.design.optimise_duties",
        'objective="rating"',
        'objective="rating"',
        20,
    ),
    (
        "problem.design.heat_exchanger_network",
        "overdesign_percentage",
        "overdesign_percentage=",
        17,
    ),
    (
        "problem.design.heat_exchanger_network",
        'design_basis="period"',
        'design_basis="period"',
        17,
    ),
    (
        "problem.design.total_site_heat_exchanger_network",
        'levels="placed"',
        'levels="placed"',
        22,
    ),
    ("problem.design.retrofit", "heat_pump_cycle", "heat_pump_cycle=", None),
)


def render_option_manifest() -> str:
    """Return the key-option coverage CSV text."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        ["operation", "option", "source_text", "primary_tutorial", "coverage_status"]
    )
    for operation, option, text, number in KEY_OPTIONS:
        writer.writerow(
            [
                operation,
                option,
                text,
                "" if number is None else NOTEBOOKS[number],
                "not yet demonstrated" if number is None else "demonstrated",
            ]
        )
    return stream.getvalue()


CONFIGURATION_DESTINATION = (
    ROOT / "docs" / "_data" / "configuration-option-coverage.csv"
)
# The options no notebook or guide names yet, so a reader meets them only in
# the generated reference. A new option must be shown somewhere or added here.
REFERENCE_ONLY_OPTIONS = frozenset(
    {
        # problem
        "PROBLEM_TOP_ZONE_NAME",
        "PROBLEM_TOP_ZONE_IDENTIFIER",
        "PROBLEM_PERIOD_IDS",
        "PROBLEM_PERIOD_WEIGHTS",
        # input_units
        "INPUT_UNIT_TEMPERATURE",
        "INPUT_UNIT_PRESSURE",
        "INPUT_UNIT_ENTHALPY",
        "INPUT_UNIT_DELTA_T",
        "INPUT_UNIT_HTC",
        "INPUT_UNIT_PRICE",
        # output_units
        "OUTPUT_UNIT_PERCENT",
        "OUTPUT_UNIT_UTILITY_COST",
        "OUTPUT_UNIT_WORK",
        "OUTPUT_UNIT_AREA",
        "OUTPUT_UNIT_CAPITAL_COST",
        "OUTPUT_UNIT_ANNUAL_COST",
        "OUTPUT_UNIT_EXERGY",
        "OUTPUT_UNIT_HPR_COP",
        # reporting
        "REPORTING_DECIMAL_PLACES",
        "REPORTING_DEBUG_ENABLED",
        # environment
        "ENV_PRESSURE",
        # thermal
        "THERMAL_HTC",
        # direct
        "DIRECT_BALANCED_CC_ENABLED",
        "DIRECT_ASSISTED_HT_DT",
        "DIRECT_UTILITY_ORDER",
        # costing
        "COSTING_ORC_ELE_PRICE",
        "COSTING_ORC_COOLING_PRICE",
        "COSTING_ORC_EQUIPMENT_COST",
        "COSTING_ORC_INSTALLATION_FACTOR",
        "COSTING_ORC_COST_EXP",
        "COSTING_ORC_CAPITAL_RECOVERY_ENABLED",
        # hens
        "HENS_DERIVATIVE_THRESHOLDS",
        "HENS_PDM_STAGE_PAIR_LIMIT",
        "HENS_TDM_PARENT_LIMIT",
        "HENS_STAGE_PACKING",
        "HENS_SOLVER_TDM",
        "HENS_SOLVER_OPTIONS_PDM",
        "HENS_SOLVER_OPTIONS_TDM",
        "HENS_EVM_BEAM_WIDTH",
        "HENS_LOG_LEVEL",
        "HENS_OUTPUT_FOLDER",
        "HENS_OUTPUT_FORMATS",
        "HENS_RUN_ID",
        # hpr
        "HPR_LOAD_MODE",
        "HPR_LOAD_DUTY",
        "HPR_LOAD_PERIOD_VALUES",
        "HPR_MVR_COUNT",
        "HPR_MVR_ETA_MOTOR",
        "HPR_ETA_EXP",
        "HPR_HE_ETA_II_CARNOT",
        "HPR_INTEGRATED_EXPANDER_ENABLED",
        "HPR_DT_IHX",
        "HPR_ETA_PENALTY",
        "HPR_RHO_PENALTY",
        "HPR_INITIALISE_SIMULATED_CYCLE",
        # orc
        "ORC_N_STAGES",
        "ORC_ETA_II_CARNOT",
        "ORC_DT_CONT",
        "ORC_T_COND",
        "ORC_MIN_LIFT",
        "ORC_LOAD_FRACTION",
        "ORC_MAX_MULTISTART",
        "ORC_BB_MINIMISER",
        "ORC_ETA_TURBINE",
        "ORC_ETA_PUMP",
        "ORC_MAX_SUPERHEAT",
        "ORC_RECUPERATOR_ENABLED",
        "ORC_DT_RECUPERATOR",
        # process_mvr
        "PROCESS_MVR_ETA_MOTOR",
        # power
        "POWER_TURBINE_WORK_ENABLED",
    }
)


def option_coverage(
    options: Iterable[str],
    *,
    notebooks: Mapping[str, str],
    guides: Mapping[str, str],
    reference_only: Collection[str],
    internal: Collection[str],
) -> list[tuple[str, str, str]]:
    """Return each option, how it is covered and the first page that names it."""

    def words(pages: Mapping[str, str]) -> dict[str, set[str]]:
        return {name: set(re.findall(r"\w+", text)) for name, text in pages.items()}

    pages = {"notebook": words(notebooks), "guide": words(guides)}
    rows = []
    for option in options:
        shown = next(
            (
                (kind, name)
                for kind, named in pages.items()
                for name, found in named.items()
                if option in found
            ),
            None,
        )
        if option in internal:
            rows.append((option, "internal", ""))
        elif shown is not None:
            rows.append((option, *shown))
        elif option in reference_only:
            rows.append((option, "reference only", ""))
        else:
            raise ValueError(
                f"{option} is in no notebook or guide. Show it, or add it to "
                "REFERENCE_ONLY_OPTIONS."
            )
    listed = {option for option, coverage, _ in rows if coverage == "reference only"}
    if stale := sorted(set(reference_only) - listed):
        raise ValueError(
            f"{', '.join(stale)} is listed as reference only, but a notebook or "
            "guide names it, or it no longer exists. Take it off the list."
        )
    return rows


def render_configuration_manifest() -> str:
    """Return the configuration option coverage CSV text."""
    docs = ROOT / "docs"
    rows = option_coverage(
        CONFIG_FIELD_SPECS,
        notebooks={
            name: "\n".join(
                "".join(cell["source"])
                for cell in json.loads(
                    (NOTEBOOK_DIR / name).read_text(encoding="utf-8")
                )["cells"]
                if cell["cell_type"] == "code"
            )
            for name in NOTEBOOKS.values()
        },
        guides={
            path.relative_to(docs).as_posix(): path.read_text(encoding="utf-8")
            for folder in ("guides", "fundamentals")
            for path in sorted((docs / folder).rglob("*.rst"))
        },
        reference_only=REFERENCE_ONLY_OPTIONS,
        internal=INTERNAL_METHOD_OPTION_KEYS,
    )
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["option", "group", "coverage", "first_shown_in"])
    writer.writerows(
        (option, CONFIG_FIELD_SPECS[option].group, coverage, page)
        for option, coverage, page in rows
    )
    return stream.getvalue()


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(render_manifest(), encoding="utf-8", newline="")
    OPTION_DESTINATION.write_text(
        render_option_manifest(), encoding="utf-8", newline=""
    )
    CONFIGURATION_DESTINATION.write_text(
        render_configuration_manifest(), encoding="utf-8", newline=""
    )


if __name__ == "__main__":
    main()
