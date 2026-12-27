"""Source normalization and state replacement for application problems."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from pydantic import ValidationError

from ....adapters.io.problem_sources import (
    PathLike,
    load_external_problem_source,
)
from ....adapters.io.records import validate_stream_data, validate_utility_data
from ....contracts.input import TargetInput, check_zone_tree_depth
from .validation import build_validation_context

if TYPE_CHECKING:
    from ....domain.zone import Zone
    from ...problem import PinchProblem

JsonDict = Dict[str, Any]

_PROBLEM_STATE_FIELDS = (
    "_problem_data",
    "_input_source_kind",
    "_validation_context",
    "_problem_filepath",
    "_project_name",
    "_validated_data",
    "_master_zone",
    "_process_components",
    "_results",
    "_last_target_run_spec",
    "_period_results",
    "_period_states",
    "_period_result_states",
    "_last_run_all_periods",
    "_utility_placement_result",
    "_retained_hpr_targets",
    "_retained_base_targets",
)


@dataclass(frozen=True)
class _LoadedProblemSource:
    """Normalized problem inputs and metadata produced by source loading."""

    input_data: TargetInput | JsonDict
    source_kind: str
    validation_context: dict[str, list[dict[str, Any]]]
    problem_filepath: Any | None
    project_name: Optional[str] = None


def apply_loaded_source(
    problem: "PinchProblem",
    loaded_source: _LoadedProblemSource,
) -> None:
    """Apply one normalized source bundle to a parent problem."""
    problem._problem_data = loaded_source.input_data
    problem._input_source_kind = loaded_source.source_kind
    problem._validation_context = loaded_source.validation_context
    problem._problem_filepath = loaded_source.problem_filepath
    if loaded_source.project_name is not None:
        problem._project_name = loaded_source.project_name


def rebuild_problem_state(
    problem: "PinchProblem",
    *,
    preprocessing: Callable[[], "Zone"],
) -> "Zone":
    """Revalidate, reconstruct domain state, and clear dependent caches."""
    # Cleared first so validation reads the source's records, not the old case's.
    problem._process_components = {}
    problem._validated_data = problem.validate()
    records = _detach_process_components(problem)
    problem._master_zone = preprocessing()
    problem._invalidate_analysis()
    if records:
        from ....analysis.heat_pumps.process_mvr import restore_process_components

        restore_process_components(problem, records)
    return problem._master_zone


def _detach_process_components(problem: "PinchProblem") -> list:
    """Move saved components out of the inputs; the live components now own them."""
    records = problem._validated_data.process_components
    if not records:
        return []
    problem._validated_data.process_components = []
    if isinstance(problem._problem_data, TargetInput):
        problem._problem_data = problem._problem_data.model_copy(
            update={"process_components": []}
        )
    else:
        problem._problem_data = {
            key: value
            for key, value in problem._problem_data.items()
            if key != "process_components"
        }
    return records


def replace_loaded_source(
    problem: "PinchProblem",
    loaded_source: _LoadedProblemSource,
    *,
    rebuild: Callable[[], "Zone"],
    preserve_filepath: bool = False,
) -> "Zone":
    """Apply and rebuild one source atomically, restoring prior state on failure."""
    previous = {name: getattr(problem, name) for name in _PROBLEM_STATE_FIELDS}
    try:
        apply_loaded_source(problem, loaded_source)
        if preserve_filepath:
            problem._problem_filepath = previous["_problem_filepath"]
        return rebuild()
    except Exception:
        for name, value in previous.items():
            setattr(problem, name, value)
        raise


def replace_problem_inputs(
    problem: "PinchProblem",
    problem_inputs: JsonDict,
) -> "Zone":
    """Replace canonical inputs, keeping source identity and process components."""
    # The live components are replayed below, so their handles stay valid.
    loaded_source = prepare_in_memory_problem_source(
        {k: v for k, v in problem_inputs.items() if k != "process_components"},
        source_kind=problem._input_source_kind or "target_input",
    )
    components = problem._process_components

    def rebuild_with_components() -> "Zone":
        root = problem._rebuild_problem_state()
        if components:
            from ....analysis.heat_pumps.process_mvr import replay_process_components

            replay_process_components(components, root)
            problem._process_components = components
        return root

    return replace_loaded_source(
        problem,
        loaded_source,
        rebuild=rebuild_with_components,
        preserve_filepath=True,
    )


def normalize_problem_mapping(input_data: JsonDict) -> JsonDict:
    """Return a defensive copy of one in-memory problem definition."""
    # Before the copy, which recurses through the tree.
    check_zone_tree_depth(input_data.get("zone_tree"))
    normalized = deepcopy(input_data)
    if isinstance(normalized.get("streams"), list):
        normalized["streams"] = validate_stream_data(normalized["streams"])
    if isinstance(normalized.get("utilities"), list):
        normalized["utilities"] = validate_utility_data(normalized["utilities"])
    return normalized


def prepare_in_memory_problem_source(
    source: TargetInput | JsonDict,
    *,
    source_kind: str,
) -> _LoadedProblemSource:
    """Normalize one in-memory problem definition without filesystem access."""
    if isinstance(source, TargetInput):
        input_data: TargetInput | JsonDict = deepcopy(source)
        context_data = input_data.model_dump(mode="python")
    else:
        input_data = normalize_problem_mapping(source)
        context_data = input_data

    return _LoadedProblemSource(
        input_data=input_data,
        source_kind=source_kind,
        validation_context=build_validation_context(
            context_data,
            source_kind=source_kind,
        ),
        problem_filepath=None,
    )


def load_problem_source(
    source: TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike],
    *,
    current_project_name: Optional[str],
) -> _LoadedProblemSource:
    """Load one supported problem source into a normalized input-data bundle."""
    source = _coerce_target_input(source)

    if isinstance(source, TargetInput):
        return prepare_in_memory_problem_source(source, source_kind="target_input")

    if isinstance(source, dict):
        return prepare_in_memory_problem_source(source, source_kind="target_input")

    loaded = load_external_problem_source(
        source,
        current_project_name=current_project_name,
    )
    input_data = normalize_problem_mapping(loaded.input_data)
    return _LoadedProblemSource(
        input_data=input_data,
        source_kind=loaded.source_kind,
        validation_context=build_validation_context(
            input_data,
            source_kind=loaded.source_kind,
        ),
        problem_filepath=loaded.problem_filepath,
        project_name=loaded.project_name,
    )


def find_zone_tree_node(
    zone_tree: dict[str, Any],
    zone_name: str,
) -> dict[str, Any]:
    """Return one zone-tree node addressed by absolute or relative name.

    The root's own name is matched whole before the address is split at
    "/", so a root named for a project with a slash in it is found (review
    finding 56).
    """
    root_name = str(zone_tree.get("name") or "")
    address = str(zone_name).strip()
    if root_name and address == root_name:
        return zone_tree
    if root_name and address.startswith(f"{root_name}/"):
        address = address.removeprefix(f"{root_name}/")
    path_parts = [part.strip() for part in address.split("/") if part.strip()]
    if not path_parts:
        raise ValueError("zone_name must identify a zone in the zone_tree.")

    if path_parts[0] == root_name:
        path_parts = path_parts[1:]

    node = zone_tree
    if not path_parts:
        return node

    for part in path_parts:
        children = node.get("children") or []
        next_node = next(
            (child for child in children if str(child.get("name")) == part),
            None,
        )
        if next_node is None:
            raise ValueError(f"Zone {zone_name!r} was not found in the zone_tree.")
        node = next_node
    return node


def _coerce_target_input(
    source: TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike],
) -> TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike]:
    if isinstance(source, (TargetInput, dict)):
        return source
    try:
        return TargetInput.model_validate(source)
    except ValidationError:
        return source
