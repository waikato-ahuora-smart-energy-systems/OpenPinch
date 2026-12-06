"""Ratchets on the package's import debt: today's list may shrink, never grow.

Each test compares what the source does now with an allowlist of what it did
when the ratchet was set (2026-12-06). A new violation fails the test; so does
fixing one without deleting its allowlist entry, so the lists only shrink.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from tests.architecture.test_dependency_rules import (
    PACKAGE_DIR,
    _import_target,
    _module_name,
)


def _private(part: str) -> bool:
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def _top(module: str) -> str:
    # OpenPinch.analysis.x -> analysis; OpenPinch.resources -> resources.
    return module.split(".")[1] if "." in module else module


def _imports(path: Path) -> Iterator[tuple[str, str | None]]:
    """Every OpenPinch import in ``path``: (module, imported name or None)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = _import_target(path, node)
            pairs = [(target, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            pairs = [(alias.name, None) for alias in node.names]
        else:
            continue
        for module, name in pairs:
            if module.startswith("OpenPinch"):
                yield module, name


def _sources() -> Iterator[tuple[str, str, Path]]:
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        yield path.relative_to(PACKAGE_DIR).as_posix(), _module_name(path), path


# (importing file, imported module, private name), with the importer in a
# different top-level package from the module that defines the name.
PRIVATE_NAMES_ACROSS_PACKAGES: set[tuple[str, str, str]] = {
    ("__main__.py", "OpenPinch.resources", "_names_directory"),
    (
        "analysis/heat_exchanger_networks/execution/executor.py",
        "OpenPinch.optimisation.execution",
        "_main_module_blocks_workers",
    ),
    (
        "analysis/targeting/heat_recovery_dt_min.py",
        "OpenPinch.contracts.heat_recovery_dt_min",
        "_RECOVERY_ABSOLUTE_TOLERANCE",
    ),
    (
        "analysis/targeting/heat_recovery_dt_min.py",
        "OpenPinch.contracts.heat_recovery_dt_min",
        "_RECOVERY_RELATIVE_TOLERANCE",
    ),
    (
        "application/_problem/accessors/design.py",
        "OpenPinch.analysis.heat_exchanger_networks.execution.executor",
        "_site_letdown_price",
    ),
    (
        "application/_problem/accessors/design.py",
        "OpenPinch.domain.configuration_fields",
        "_site_level_counts",
    ),
    (
        "application/_problem/accessors/plot.py",
        "OpenPinch.presentation.graphs.problem",
        "_PlotAccessor",
    ),
    (
        "application/_problem/targeting/provenance.py",
        "OpenPinch.contracts.input",
        "_is_missing_value",
    ),
    (
        "application/hpr_selection.py",
        "OpenPinch.analysis.graphs.service",
        "_create_graph_set",
    ),
    (
        "application/residual_utility.py",
        "OpenPinch.analysis.targeting.utilities",
        "_apply_utility_duties",
    ),
    (
        "application/site_level_moves.py",
        "OpenPinch.analysis.heat_exchanger_networks.site.seeds",
        "_multiplier",
    ),
    (
        "application/site_level_moves.py",
        "OpenPinch.analysis.heat_exchanger_networks.site.seeds",
        "_recovery",
    ),
    (
        "application/site_level_moves.py",
        "OpenPinch.analysis.heat_exchanger_networks.site.seeds",
        "_staged",
    ),
    (
        "application/site_level_moves.py",
        "OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition",
        "_calculate_openpinch_targets",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.targeting.direct",
        "_PreparedDirectIntegrationProfile",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.targeting.direct",
        "_PreparedUtilityLoadProfile",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.targeting.direct",
        "_prepare_direct_integration_profile",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.targeting.direct",
        "_prepare_utility_load_profile",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.utility_placement.profiles",
        "_calibrate_profile",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.utility_placement.profiles",
        "_coordinate_bounds",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.utility_placement.profiles",
        "_finite_tuple",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.utility_placement.profiles",
        "_load_profiles",
    ),
    (
        "application/utility_placement.py",
        "OpenPinch.analysis.utility_placement.profiles",
        "_process_entropy_slices",
    ),
}


def test_no_new_private_name_is_imported_across_top_level_packages():
    observed = {
        (relative, module, name)
        for relative, importer, path in _sources()
        for module, name in _imports(path)
        if name and _private(name) and _top(module) != _top(importer)
    }

    assert sorted(observed) == sorted(PRIVATE_NAMES_ACROSS_PACKAGES)


def _private_owner(module: str) -> str | None:
    """The package that owns the first private part of ``module``, if any."""
    parts = module.split(".")
    for index, part in enumerate(parts[1:], 1):
        if _private(part):
            return ".".join(parts[:index])
    return None


# (importing file, imported private module), with the importer outside the
# package that owns the private module (OpenPinch.domain for domain._stream).
PRIVATE_MODULES_OUTSIDE_THEIR_OWNER: set[tuple[str, str]] = {
    (
        "analysis/heat_exchanger_networks/duty_optimisation.py",
        "OpenPinch.analysis.heat_exchanger_networks.targeting._stage",
    ),
    (
        "analysis/heat_exchanger_networks/duty_optimisation.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
    (
        "analysis/heat_exchanger_networks/execution/executor.py",
        "OpenPinch.analysis.heat_exchanger_networks.models._stagewise.evolution",
    ),
    (
        "analysis/heat_exchanger_networks/execution/fake_executor.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
    (
        "analysis/heat_exchanger_networks/extraction/period_state.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
    (
        "analysis/heat_exchanger_networks/site/levels.py",
        "OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities",
    ),
    (
        "analysis/heat_exchanger_networks/solver/arrays.py",
        "OpenPinch.domain._stream.value_state",
    ),
    (
        "analysis/heat_exchanger_networks/solver/piecewise.py",
        "OpenPinch.domain._heat_exchanger.area",
    ),
    (
        "analysis/heat_exchanger_networks/utility_only.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
    (
        "analysis/heat_pumps/_multiperiod/preparation.py",
        "OpenPinch.domain._stream.value_state",
    ),
    (
        "analysis/heat_pumps/_process_mvr/replacement_streams.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    (
        "analysis/heat_pumps/_process_mvr/replacement_streams.py",
        "OpenPinch.domain._stream.segment",
    ),
    (
        "analysis/heat_pumps/cycles/brayton_heat_pump.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    (
        "analysis/heat_pumps/cycles/carnot_cycles.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    (
        "analysis/heat_pumps/cycles/mechanical_vapour_recompression_cycle.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    (
        "analysis/heat_pumps/cycles/vapour_compression_cycle.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    (
        "analysis/heat_pumps/direct_mvr/execution.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    (
        "analysis/heat_pumps/optimisation_adapter.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    (
        "analysis/heat_pumps/targeting/_carnot_common.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    (
        "analysis/heat_pumps/targeting/cascade_vapour_compression.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    (
        "analysis/heat_pumps/targeting/parallel_vapour_compression.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    (
        "analysis/heat_pumps/targeting/vapour_compression_mvr.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    ("analysis/numerics.py", "OpenPinch.domain._value.coercion"),
    ("analysis/targeting/area_cost.py", "OpenPinch.domain._problem_table.types"),
    ("analysis/targeting/cascade.py", "OpenPinch.domain._problem_table.intervals"),
    ("analysis/targeting/cascade.py", "OpenPinch.domain._problem_table.types"),
    ("analysis/targeting/grand_composite.py", "OpenPinch.domain._problem_table.types"),
    ("analysis/targeting/indirect.py", "OpenPinch.domain._problem_table.types"),
    ("analysis/utility_placement/profiles.py", "OpenPinch.domain._value.resolution"),
    ("analysis/utility_placement/replay.py", "OpenPinch.domain._value.resolution"),
    (
        "application/_problem/input/construction.py",
        "OpenPinch.domain._value.resolution",
    ),
    (
        "application/_problem/input/segments.py",
        "OpenPinch.domain._stream.linearisation",
    ),
    ("application/_problem/input/segments.py", "OpenPinch.domain._stream.segment"),
    ("application/_problem/input/utilities.py", "OpenPinch.domain._stream.value_state"),
    (
        "application/_problem/periods/aggregation.py",
        "OpenPinch.domain._stream.value_state",
    ),
    (
        "application/case_derivation.py",
        "OpenPinch.analysis.heat_pumps.common._shared.air",
    ),
    (
        "application/case_derivation.py",
        "OpenPinch.analysis.heat_pumps.common._shared.streams",
    ),
    ("application/case_derivation.py", "OpenPinch.domain._stream.linearisation"),
    ("application/utility_placement.py", "OpenPinch.domain._value.resolution"),
    ("contracts/heat_recovery_dt_min.py", "OpenPinch.domain._validation"),
    ("contracts/hpr_load_kinks.py", "OpenPinch.domain._validation"),
    ("contracts/hpr_refrigerant_screen.py", "OpenPinch.domain._validation"),
    ("contracts/input.py", "OpenPinch.domain._heat_exchanger.rules"),
    ("contracts/input.py", "OpenPinch.domain._validation"),
    ("contracts/utility_placement.py", "OpenPinch.domain._validation"),
    (
        "presentation/network_grid/state.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
}


def test_no_new_private_module_is_imported_from_outside_its_owner():
    modules = {importer for _relative, importer, _path in _sources()}
    observed = set()
    for relative, importer, path in _sources():
        for module, name in _imports(path):
            # ``from parent import _module`` imports the submodule, not a name.
            submodule = f"{module}.{name}" if name else None
            imported = submodule if submodule in modules else module
            owner = _private_owner(imported)
            if owner and importer != owner and not importer.startswith(owner + "."):
                observed.add((relative, imported))

    assert sorted(observed) == sorted(PRIVATE_MODULES_OUTSIDE_THEIR_OWNER)


def _module_level_imports(path: Path) -> set[str]:
    """Modules ``path`` imports when it loads: not in a function or TYPE_CHECKING."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: set[str] = set()

    def visit(nodes: list[ast.AST]) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                visit(node.orelse)
                continue
            if isinstance(node, ast.ImportFrom):
                module = _import_target(path, node)
                targets.add(module)
                targets.update(f"{module}.{alias.name}" for alias in node.names)
            elif isinstance(node, ast.Import):
                targets.update(alias.name for alias in node.names)
            visit(list(ast.iter_child_nodes(node)))

    visit(tree.body)
    return targets


def _cycles(graph: dict[str, set[str]]) -> list[frozenset[str]]:
    """The strongly connected components of more than one module (Tarjan)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: list[frozenset[str]] = []

    def connect(module: str) -> None:
        index[module] = low[module] = len(index)
        stack.append(module)
        on_stack.add(module)
        for target in sorted(graph[module]):
            if target not in index:
                connect(target)
                low[module] = min(low[module], low[target])
            elif target in on_stack:
                low[module] = min(low[module], index[target])
        if low[module] == index[module]:
            component = set()
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.add(member)
                if member == module:
                    break
            if len(component) > 1:
                found.append(frozenset(component))

    for module in sorted(graph):
        if module not in index:
            connect(module)
    return found


# Groups of modules that import each other when they load. Each works only
# while every import in it stays a plain module import.
MODULE_LEVEL_CYCLES: set[frozenset[str]] = {
    frozenset(
        {
            "OpenPinch.analysis.heat_exchanger_networks.models._base.approach",
            "OpenPinch.analysis.heat_exchanger_networks.models._base.execution",
            "OpenPinch.analysis.heat_exchanger_networks.models._base.piecewise",
        }
    ),
}


def test_no_new_module_level_import_cycle():
    modules = {importer: path for _relative, importer, path in _sources()}
    graph = {
        importer: {
            target
            for target in _module_level_imports(path)
            if target in modules and target != importer
        }
        for importer, path in modules.items()
    }

    assert set(_cycles(graph)) == MODULE_LEVEL_CYCLES


def _function_level_imports(path: Path) -> Iterator[tuple[str, str | None]]:
    """OpenPinch imports inside a function body: (module, name or None)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.ImportFrom):
                module = _import_target(path, node)
                for alias in node.names:
                    yield module, alias.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    yield alias.name, None


def _loaded_with(module: str, graph: dict[str, set[str]]) -> set[str]:
    """Modules loaded by ``module``'s top-level imports, transitively."""
    seen = {module}
    todo = [module]
    while todo:
        for target in graph[todo.pop()]:
            if target not in seen:
                seen.add(target)
                todo.append(target)
    return seen


# (file, module) for a function-level import of a module that the file's own
# top-level imports already load: deferring it saves nothing. Kept for the
# heat exchanger network code, whose files other work has in flight.
REDUNDANT_LAZY_IMPORTS: set[tuple[str, str]] = {
    (
        "analysis/heat_exchanger_networks/duty_optimisation.py",
        "OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure",
    ),
    (
        "analysis/heat_exchanger_networks/duty_optimisation.py",
        "OpenPinch.analysis.heat_exchanger_networks.solver.arrays",
    ),
    (
        "analysis/heat_exchanger_networks/execution/executor.py",
        "OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition",
    ),
    (
        "analysis/heat_exchanger_networks/models/_base/area.py",
        "OpenPinch.analysis.heat_exchanger_networks.models._base.execution",
    ),
    (
        "analysis/heat_exchanger_networks/models/_base/interior_approach.py",
        "OpenPinch.analysis.heat_exchanger_networks.models._base.execution",
    ),
    (
        "analysis/heat_exchanger_networks/models/_stagewise/verification.py",
        "OpenPinch.analysis.heat_exchanger_networks.reporting.verification",
    ),
    (
        "analysis/heat_exchanger_networks/models/problem.py",
        "OpenPinch.analysis.heat_exchanger_networks.reporting.ranking",
    ),
    (
        "analysis/heat_exchanger_networks/retrofit/search.py",
        "OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure",
    ),
    (
        "analysis/heat_exchanger_networks/retrofit/search.py",
        "OpenPinch.analysis.heat_exchanger_networks.solver.arrays",
    ),
    ("analysis/heat_exchanger_networks/site/levels.py", "OpenPinch.domain.enums"),
    (
        "analysis/heat_exchanger_networks/targeting/_stage.py",
        "OpenPinch.contracts.synthesis.topology",
    ),
    ("analysis/heat_exchanger_networks/targeting/_stage.py", "OpenPinch.domain.enums"),
    (
        "analysis/heat_exchanger_networks/utility_only.py",
        "OpenPinch.domain._heat_exchanger.period_state",
    ),
    (
        "application/_problem/accessors/design.py",
        "OpenPinch.domain.configuration_fields",
    ),
    ("application/_problem/accessors/design.py", "OpenPinch.domain.enums"),
}


def test_no_lazy_import_of_a_module_already_loaded_at_import_time():
    modules = {importer: path for _relative, importer, path in _sources()}
    graph: dict[str, set[str]] = {}
    for importer, path in modules.items():
        loaded = set()
        for target in _module_level_imports(path):
            parts = target.split(".")
            # Importing a.b.c runs a.b's __init__ too; the root OpenPinch
            # package is left out, since it imports nearly everything.
            loaded.update(".".join(parts[:i]) for i in range(2, len(parts) + 1))
        graph[importer] = {m for m in loaded if m in modules and m != importer}

    observed = set()
    for relative, importer, path in _sources():
        before = _loaded_with(importer, graph)
        for module, name in _function_level_imports(path):
            submodule = f"{module}.{name}" if name else None
            target = submodule if submodule in modules else module
            if target in modules and target in before:
                # Not when the target loads this module back: that breaks a cycle.
                if importer not in _loaded_with(target, graph):
                    observed.add((relative, target))

    assert sorted(observed) == sorted(REDUNDANT_LAZY_IMPORTS)
