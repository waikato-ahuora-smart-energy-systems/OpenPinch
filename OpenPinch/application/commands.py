"""JSON-in/JSON-out engine commands shared by the browser and backend engines."""

from __future__ import annotations

import json
import math
import sys
import threading
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Iterator, Mapping, get_type_hints
from uuid import uuid4

from pydantic import BaseModel

from ..adapters.io.file_exports import export_files
from ..adapters.io.problem_sources import (
    load_packaged_sample_case,
    load_problem_source_from_files,
)
from ..analysis.heat_pumps.performance_maps.targeting import (
    HprTargetCompatibilityError,
)
from ..analysis.orc.search import OrcTargetingError
from ..analysis.targeting.utilities import is_default_utility
from ..contracts.hpr import HPRTargetingError
from ..contracts.reporting import TargetResults
from ..contracts.workspace import (
    PinchWorkspaceBundle,
)
from ..domain.progress import reporting
from ..domain.targets import BaseTargetModel
from ..presentation.configuration import configuration_field_metadata
from ..presentation.reporting.hpr import hpr_failure_summary
from ..presentation.reporting.results import serialize_target
from ._problem.accessors._design_retrofit import UtilityChoiceError
from ._problem.input.validation import (
    InputValidationWarning,
    load_failure_report,
)
from ._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from .problem import PinchProblem
from .workspace import PinchWorkspace


@dataclass
class _Session:
    """A live problem or workspace and the targets its commands returned."""

    problem: PinchProblem | None
    targets: dict[str, BaseTargetModel] = field(default_factory=dict)
    workspace: PinchWorkspace | None = None

    def case(self, name: str | None) -> PinchProblem:
        """The problem a command runs on: a workspace case, or the problem."""
        if self.workspace is not None:
            return self.workspace.case(name)
        return self.problem


class UnknownSessionError(ValueError):
    """A request names a session this engine does not hold."""

    def __init__(self, session: str) -> None:
        super().__init__(f"Unknown session {session!r}.")
        self.session = session


# Sessions kept between commands, by session id, for the life of the engine.
_SESSIONS: dict[str, _Session] = {}


class _DefaultUtilityWarning(UserWarning):
    """A default utility added because no given utility of its kind can serve.

    ``given`` names the problem's own utilities of that kind: none at all, or
    ones that are too warm (cold) or too cool (hot), or capped, to take the
    whole duty, in which case the default is a backup beside them.
    """

    def __init__(self, name: str, kind: str, given: list[str]) -> None:
        if given:
            enough = "cold enough" if kind == "cold" else "hot enough"
            message = (
                f"None of the given {kind} utilities is {enough} and uncapped; "
                f"added the default {name!r} as a backup."
            )
        else:
            message = f"No {kind} utility given; added the default {name!r}."
        super().__init__(message)
        self.name = name
        self.kind = kind
        self.given = given


def _load_problem(source: Mapping[str, Any]) -> PinchProblem:
    if not isinstance(source, Mapping) or not (
        "data" in source or "sample_case" in source
    ):
        raise ValueError(
            'A problem must be {"data": <TargetInput JSON>} or '
            '{"sample_case": <name>}, each with an optional project_name.'
        )
    project_name = source.get("project_name", "Site")
    if "data" in source:
        if not isinstance(source["data"], Mapping):
            raise ValueError("Problem 'data' must be a JSON object.")
        problem = PinchProblem(source["data"], project_name=project_name)
    else:
        # Packaged cases only: a path here would read the engine host's files.
        problem = PinchProblem(
            load_packaged_sample_case(source["sample_case"]),
            project_name=project_name,
        )
    for kind, utilities in (
        ("hot", problem.hot_utilities),
        ("cold", problem.cold_utilities),
    ):
        given = [
            utility.name for utility in utilities if not is_default_utility(utility)
        ]
        for utility in utilities:
            if is_default_utility(utility):
                warnings.warn(
                    _DefaultUtilityWarning(utility.name, kind, given), stacklevel=1
                )
    return problem


def _load_workspace(source: Mapping[str, Any]) -> PinchWorkspace:
    """A workspace from a saved ``bundle`` or a baseline ``problem`` source."""
    if "bundle" in source:
        return PinchWorkspace.from_bundle(
            PinchWorkspaceBundle.model_validate(source["bundle"])
        )
    problem = source["problem"]
    return PinchWorkspace(
        _load_problem(problem), project_name=problem.get("project_name", "Site")
    )


def run_command(
    request: Mapping[str, Any],
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one engine command on a freshly loaded problem or a session's problem.

    ``request`` has ``command`` (``"target.<method>"``, ``"design.<method>"``,
    a deeper path such as ``"target.all_periods.<method>"``, or a problem
    command: ``validate``, ``options`` (editable fields, effective values and
    the options the case sets), ``to_problem_json``, ``streams``, ``load`` (input,
    prepared streams and zone tree), ``report``,
    ``compare``, ``residual_utility``, ``with_utilities_from``,
    ``plot_catalog``, ``export.excel`` / ``export.plots`` (files as base64)
    and ``components.add_process_mvr`` / ``inventory`` / ``activate`` /
    ``deactivate``), either ``problem`` (``{"data": <TargetInput JSON>}`` or
    ``{"sample_case": <name>}``, each with an optional ``project_name``) or
    ``session``, and optional ``arguments`` for the method. ``"open"`` loads
    ``problem`` into a new session and returns its id as ``session``;
    ``"close"`` discards ``session``. ``"import"`` reads problem data from
    ``arguments.files`` (``{name, role, content_base64}``: one ``problem``
    file, or a ``streams`` and a ``utilities`` CSV file) without building it.

    ``"open"`` with ``workspace`` (``{"problem": <source>}`` or
    ``{"bundle": <PinchWorkspaceBundle JSON>}``) opens a workspace session.
    There ``case`` names the case a command runs on (default: the active
    case), and ``workspace.<action>`` (``scenario``, ``use_case``,
    ``update_options``, ``set_dt_cont_multiplier``, ``add``,
    ``set_case_input``, ``compare_cases``, ``to_bundle`` and ``batch``) acts
    on the workspace. ``batch`` runs one command on each case, at most
    ``MAX_BATCH_CASES`` cases, and cannot run another ``batch`` or ``close``.

    The response has ``value``, the contract the method returned, and
    ``results``, the problem's ``TargetOutput`` (``None`` when no target has
    run), both as JSON-ready data. A returned case is ``{"data": ...}``, with
    its ``results`` and ``utility_placement_result`` when it has them, and in
    a session it also opens as a new ``session``. In a session a returned
    target is ``{"ref": <id>, "target": <TargetResults JSON>}``, and later
    arguments pass it as ``{"$ref": <id>}``; another session's problem is
    passed as ``{"$session": <id>}``. Outside a session targets are reported
    only in the results. A ``design.`` command also returns ``views``, the
    ``HeatExchangerNetworkView`` of its rank-1 network (ranking, totals,
    utility duties and grid layout) for each of the network's periods in
    period order, and ``view``, the first of them. Analysis that runs and
    fails (heat pump or ORC targeting) returns ``error`` (``{type, message,
    details}``) instead of raising, as does a session the engine does not hold
    (type ``unknown_session``). ``warnings`` lists the non-fatal issues the command
    met, each ``{type, message, details}``: Python warnings by category name,
    ``validation`` (one per input validation issue) and ``default_utility``
    (a default utility added on loading).
    Non-finite numbers come back as ``None``, so the response is strict JSON.

    ``progress``, when given, is called during long analyses (heat pump
    targeting, utility placement, HEN synthesis) with each progress report
    as JSON-ready data: ``analysis``, ``stage``, ``message``, ``done`` of
    ``total`` ``unit``, ``best_objective`` (the ``objective`` it measures),
    ``elapsed`` seconds and ``scope`` (the period of an all-periods run).
    Reports come at most every 0.25 s per stage. An exception it raises
    propagates out of the command, which cancels it.
    """
    with _collected_warnings() as caught:
        try:
            if progress is None:
                response = _run(request)
            else:
                with reporting(lambda event: progress(event.to_json())):
                    response = _run(request)
        except UnknownSessionError as error:
            response = {"value": None, "results": None, "error": _error_json(error)}
    return _finite({**response, "warnings": _warnings_json(caught)})


# Warnings go to the collector of the command running in the current context,
# so concurrent commands (engine worker threads) keep their own warnings.
_COLLECTOR: ContextVar[list[warnings.WarningMessage] | None] = ContextVar(
    "openpinch_command_warnings", default=None
)
_CAPTURE_LOCK = threading.Lock()
_capture: dict[str, Any] = {"depth": 0}


@contextmanager
def _collected_warnings() -> Iterator[list[warnings.WarningMessage]]:
    """Collect the warnings this call raises, in this context only.

    While any command runs, ``showwarning`` routes each warning to the
    collector of the command running in the current context, or to the
    previous ``showwarning`` for a warning raised outside a command, and every
    warning is shown ("always"). Where warning filters are per context
    (``context_aware_warnings``) each call sets its own; elsewhere they are
    process-wide and one shared ``catch_warnings`` holds them. The last
    command to finish restores the filters and ``showwarning``.
    """
    context_aware = bool(getattr(sys.flags, "context_aware_warnings", False))
    caught: list[warnings.WarningMessage] = []
    token = _COLLECTOR.set(caught)
    with _CAPTURE_LOCK:
        if _capture["depth"] == 0:
            if not context_aware:
                _capture["filters"] = warnings.catch_warnings(action="always")
                _capture["filters"].__enter__()
            _capture["showwarning"] = warnings.showwarning
            warnings.showwarning = _show_warning
        _capture["depth"] += 1
    try:
        if context_aware:
            with warnings.catch_warnings(action="always"):
                yield caught
        else:
            yield caught
    finally:
        with _CAPTURE_LOCK:
            _capture["depth"] -= 1
            if _capture["depth"] == 0:
                warnings.showwarning = _capture["showwarning"]
                if not context_aware:
                    _capture.pop("filters").__exit__(None, None, None)
        _COLLECTOR.reset(token)


def _show_warning(message, category, filename, lineno, file=None, line=None):
    caught = _COLLECTOR.get()
    if caught is None:
        _capture["showwarning"](message, category, filename, lineno, file, line)
        return
    caught.append(
        warnings.WarningMessage(message, category, filename, lineno, file, line)
    )


def _warnings_json(caught: list[warnings.WarningMessage]) -> list[dict[str, Any]]:
    """Each distinct warning once, as ``{type, message, details}``."""
    entries = []
    for warning in caught:
        if isinstance(warning.message, InputValidationWarning):
            # One entry per issue, with its path, rather than one summary.
            entries.extend(
                {
                    "type": "validation",
                    "message": issue.message,
                    "details": issue.model_dump(mode="json"),
                }
                for issue in warning.message.issues
            )
        elif isinstance(warning.message, _DefaultUtilityWarning):
            entries.append(
                {
                    "type": "default_utility",
                    "message": str(warning.message),
                    "details": {
                        "name": warning.message.name,
                        "kind": warning.message.kind,
                        "given": warning.message.given,
                    },
                }
            )
        else:
            entries.append(
                {
                    "type": warning.category.__name__,
                    "message": str(warning.message),
                    "details": None,
                }
            )
    reported = []
    for entry in entries:
        if entry not in reported:
            reported.append(entry)
    return reported


def _finite(value: Any) -> Any:
    """``value`` with NaN and infinities as ``None``: JSON has neither."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def _run(request: Mapping[str, Any]) -> dict[str, Any]:
    command = request["command"]
    if command == "import":
        return {"value": _import(**request.get("arguments", {})), "results": None}
    if command == "open":
        if "workspace" in request:
            workspace = _load_workspace(request["workspace"])
            session = uuid4().hex
            _SESSIONS[session] = _Session(None, workspace=workspace)
        else:
            session = _open(_load_problem(request["problem"]))
        return {"session": session, "value": None, "results": None}
    session = None
    if "session" in request:
        session = _SESSIONS.get(request["session"])
        if session is None:
            raise UnknownSessionError(request["session"])
        if command == "close":
            del _SESSIONS[request["session"]]
            return {"value": None, "results": None}
        if command == "workspace.batch":
            return {"value": _batch(request), "results": None}
    workspace_command = command in _WORKSPACE_COMMANDS
    if workspace_command and (session is None or session.workspace is None):
        raise ValueError(f"Command {command!r} needs a workspace session.")
    if workspace_command:
        # Workspace commands need no case: the workspace may have none yet.
        problem = None
    elif session is not None:
        problem = session.case(request.get("case"))
    else:
        try:
            problem = _load_problem(request["problem"])
        except ValueError as error:
            source = request["problem"]
            data = source.get("data") if isinstance(source, Mapping) else None
            if command != "validate" or not isinstance(data, Mapping):
                raise
            return {"value": _invalid_input_report(data, error), "results": None}
    handler = _PROBLEM_COMMANDS.get(command)
    owner: Any = problem
    if workspace_command:
        handler, owner = _WORKSPACE_COMMANDS[command], session.workspace
    if handler is not None:
        arguments = {
            name: _resolve(argument, session)
            for name, argument in request.get("arguments", {}).items()
        }
        method = partial(handler, owner)
    else:
        method = _accessor_method(problem, command)
        contracts = _contract_parameters(method)
        arguments = {}
        for name, argument in request.get("arguments", {}).items():
            argument = _resolve(argument, session)
            if name in contracts and isinstance(argument, Mapping):
                argument = contracts[name].model_validate(argument)
            arguments[name] = argument
    try:
        returned = method(**arguments)
    except _ANALYSIS_FAILURES as error:
        return {
            "value": None,
            "results": _results_json(problem),
            "error": _error_json(error),
        }
    if isinstance(returned, PinchProblem):
        # A new case, such as the optimised case from utility placement.
        value = {"data": returned.to_problem_json()}
        evidence = returned.utility_placement_result
        if evidence is not None:
            value["utility_placement_result"] = _to_json(evidence)
        if returned.results is not None:
            value["results"] = _to_json(returned.results)
        if session is not None:
            value["session"] = _open(returned)
    elif isinstance(returned, BaseTargetModel) and session is not None:
        ref = uuid4().hex
        session.targets[ref] = returned
        # By value too: a base_target command solves a detached residual
        # case, so its target is not in this problem's results.
        value = {"ref": ref, "target": _target_json(returned)}
    elif handler is not None:
        # Problem commands return JSON-ready data already.
        value = returned
    else:
        value = _to_json(returned)
    response = {"value": value, "results": _results_json(problem)}
    if isinstance(returned, HeatExchangerNetworkDesignView):
        # The ranking, totals, utility duties and grid a results screen shows.
        # One view per period; ``view`` is the first period's.
        views = [view.model_dump(mode="json") for view in returned.views()]
        response["view"], response["views"] = views[0], views
    return response


def _results_json(problem: PinchProblem | None) -> Any:
    """The problem's ``TargetOutput``; workspace commands have no problem."""
    return None if problem is None else _to_json(problem.results)


# Analysis that ran and failed, or that this engine cannot run (TESPy without
# the extra), is reported in the response; anything else (a bad request, a
# bug) raises.
_ANALYSIS_FAILURES = (
    HPRTargetingError,
    HprTargetCompatibilityError,
    OrcTargetingError,
    UtilityChoiceError,
)


def _error_json(error: Exception) -> dict[str, Any]:
    if isinstance(error, UnknownSessionError):
        # A stable code, so engines need not match the message.
        return {
            "type": "unknown_session",
            "message": str(error),
            "details": {"session": error.session},
        }
    details = None
    if isinstance(error, HPRTargetingError):
        details = hpr_failure_summary(error)
    elif isinstance(error, HprTargetCompatibilityError):
        details = {"code": error.code}
    elif isinstance(error, UtilityChoiceError):
        details = {"side": error.side, "utilities": list(error.utilities)}
    # The missing-TESPy subclass keeps the type engines already match on.
    kind = (
        "HprTargetCompatibilityError"
        if isinstance(error, HprTargetCompatibilityError)
        else type(error).__name__
    )
    return {"type": kind, "message": str(error), "details": details}


def _accessor_method(problem: PinchProblem, command: str) -> Any:
    """The public method a ``target.`` or ``design.`` command names."""
    namespace, _, path = command.partition(".")
    method = {"target": problem.target, "design": problem.design}.get(namespace)
    for name in path.split("."):
        if name.startswith("_"):
            raise ValueError(f"Unknown command {command!r}.")
        method = getattr(method, name, None)
    if not callable(method):
        raise ValueError(f"Unknown command {command!r}.")
    return method


def _import(files: list[Mapping[str, str]]) -> dict[str, Any]:
    """Problem data read from file contents, without building the problem."""
    source = load_problem_source_from_files(files)
    return {
        "data": source.input_data,
        "source_kind": source.source_kind,
        "project_name": source.project_name,
    }


def _options(problem: PinchProblem) -> dict[str, Any]:
    """The editable fields, their effective values, and the options set."""
    return {
        "fields": [
            field.model_dump(mode="json") for field in configuration_field_metadata()
        ],
        "values": json.loads(json.dumps(dict(problem.config))),
        "set": problem.to_problem_json()["options"],
    }


def _validate(problem: PinchProblem) -> dict[str, Any]:
    return {
        "input": problem.validate().model_dump(mode="json"),
        "report": problem.validation_report().model_dump(mode="json"),
    }


def _invalid_input_report(data: Mapping[str, Any], error: ValueError) -> dict[str, Any]:
    """The validation report of inline input that would not load.

    Input the report passes but the request still failed on (a bad
    ``project_name``, which the report does not see) is reported with the load
    error as its issue.
    """
    report = PinchProblem.source_validation_report(dict(data))
    if report.valid:
        report = load_failure_report(error)
    return {"input": None, "report": report.model_dump(mode="json")}


def _streams(problem: PinchProblem) -> dict[str, Any]:
    """The prepared streams and utilities, one row per segment."""
    return {
        name: getattr(problem, name).to_dict(expand_segments=True)
        for name in ("hot_streams", "cold_streams", "hot_utilities", "cold_utilities")
    }


def _load(problem: PinchProblem) -> dict[str, Any]:
    """The problem input, its prepared streams and utilities, and its zone tree."""
    return {
        "input": problem.to_problem_json(),
        "streams": _streams(problem),
        "zones": _zone_json(problem.master_zone),
    }


def _zone_json(zone: Any) -> dict[str, Any]:
    """A prepared zone with its process streams by name and its subzones."""
    return {
        "name": zone.name,
        "type": zone.type,
        "address": zone.address,
        "hot_streams": [stream.name for stream in zone.hot_streams],
        "cold_streams": [stream.name for stream in zone.cold_streams],
        "subzones": [_zone_json(subzone) for subzone in zone.subzones.values()],
    }


def _report(
    problem: PinchProblem,
    *,
    detailed: bool = False,
    include_periods: bool = False,
    include_weighted_average: bool = False,
) -> dict[str, Any]:
    """Metrics, the report and the summary table of the solved targets."""
    periods = {
        "include_periods": include_periods,
        "include_weighted_average": include_weighted_average,
    }
    summary = problem.summary_frame(detailed=detailed, **periods)
    return {
        "metrics": [
            metric.model_dump(mode="json") for metric in problem.metrics(**periods)
        ],
        "report": problem.report(**periods).model_dump(mode="json"),
        "summary": _frame_json(summary),
    }


def _component_json(component: Any) -> dict[str, Any]:
    """A process component as JSON, with streams by name."""
    return {
        "id": component.id,
        "component_type": component.component_type,
        "active": component.active,
        "affected_zone_paths": component.affected_zone_paths,
        "original_streams": [stream.name for stream in component.original_streams],
        "replacement_streams": [
            stream.name for stream in component.replacement_streams
        ],
    }


def _add_process_mvr(problem: PinchProblem, **arguments: Any) -> dict[str, Any]:
    return _component_json(problem.components.add_process_mvr(**arguments))


def _component(problem: PinchProblem, id: str) -> Any:
    component = problem.components.inventory.get(id)
    if component is None:
        raise ValueError(f"Unknown process component {id!r}.")
    return component


def _inventory(problem: PinchProblem) -> dict[str, Any]:
    return {
        id: _component_json(component)
        for id, component in problem.components.inventory.items()
    }


def _activate(problem: PinchProblem, *, id: str) -> dict[str, Any]:
    return _component_json(_component(problem, id).activate())


def _deactivate(problem: PinchProblem, *, id: str) -> dict[str, Any]:
    return _component_json(_component(problem, id).deactivate())


def _frame_json(frame: Any, *, index: bool = False) -> dict[str, Any]:
    """A DataFrame as ``{columns, data}`` (and ``index``); NaN becomes null."""
    return json.loads(frame.to_json(orient="split", index=index))


def _compare(problem: PinchProblem, **arguments: Any) -> dict[str, Any]:
    # Comparison rows are labelled by the index (metric and change rows).
    return _frame_json(problem.compare_to(**arguments), index=True)


def _compare_cases(workspace: PinchWorkspace, **arguments: Any) -> dict[str, Any]:
    return _frame_json(workspace.compare_cases(**arguments), index=True)


def _plot_catalog(problem: PinchProblem) -> dict[str, Any]:
    return _frame_json(problem.plot.catalog())


def _export_excel(problem: PinchProblem, **arguments: Any) -> dict[str, Any]:
    # Written to a private temporary directory, never a path from the request.
    return {
        "files": export_files(
            lambda directory: problem.export_excel(directory, **arguments)
        )
    }


def _export_plots(
    problem: PinchProblem,
    *,
    plot: str | None = None,
    gallery: bool = False,
    zone_name: str | None = None,
    include_plotlyjs: bool | str = True,
) -> dict[str, Any]:
    """Standalone HTML plots, optionally one type and with a gallery index.

    ``include_plotlyjs`` (``True``, ``"cdn"`` or ``"directory"``) is how the
    files load plotly.js.
    """
    method = None
    if plot is not None:
        method = getattr(problem.plot, plot, None)
        if plot.startswith("_") or not callable(method):
            raise ValueError(f"Unknown plot {plot!r}.")
    export = problem.plot.export_gallery if gallery else problem.plot.export
    return {
        "files": export_files(
            lambda directory: export(
                directory,
                zone_name=zone_name,
                plot=method,
                include_plotlyjs=include_plotlyjs,
            )
        )
    }


# Commands on the problem itself rather than on one of its accessors.
_PROBLEM_COMMANDS = {
    "validate": _validate,
    "options": _options,
    "residual_utility": PinchProblem.residual_utility,
    "with_utilities_from": PinchProblem.with_utilities_from,
    "compare": _compare,
    "plot_catalog": _plot_catalog,
    "export.excel": _export_excel,
    "export.plots": _export_plots,
    "components.add_process_mvr": _add_process_mvr,
    "components.inventory": _inventory,
    "components.activate": _activate,
    "components.deactivate": _deactivate,
    "report": _report,
    "streams": _streams,
    "load": _load,
    "to_problem_json": PinchProblem.to_problem_json,
}


# The most cases, and so commands, one ``workspace.batch`` request runs.
MAX_BATCH_CASES = 100


def _batch(request: Mapping[str, Any]) -> dict[str, Any]:
    """One command on each selected workspace case, isolating failures."""
    session = _SESSIONS[request["session"]]
    if session.workspace is None:
        raise ValueError("Command 'workspace.batch' needs a workspace session.")
    arguments = request.get("arguments", {})
    # "close" would delete the session the batch runs on (review finding 78).
    if arguments.get("command") in ("workspace.batch", "close"):
        raise ValueError(
            f"Command 'workspace.batch' cannot run {arguments['command']!r}."
        )
    cases = list(arguments.get("cases") or session.workspace.list_cases())
    if len(cases) > MAX_BATCH_CASES:
        raise ValueError(
            f"Command 'workspace.batch' runs at most {MAX_BATCH_CASES} cases "
            f"per request, not {len(cases)}."
        )
    results: dict[str, Any] = {}
    errors: dict[str, Any] = {}
    for case in cases:
        try:
            results[case] = _batch_case(request["session"], case, arguments)
        except Exception as error:  # batch isolation, as in case batches
            errors[case] = _error_json(error)
    return {"results": results, "errors": errors}


def _batch_case(
    session: str, case: str, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    return run_command(
        {
            "command": arguments["command"],
            "session": session,
            "case": case,
            "arguments": arguments.get("arguments", {}),
        }
    )


def _workspace_json(workspace: PinchWorkspace) -> dict[str, Any]:
    return {
        "cases": workspace.list_cases(),
        "active_case": workspace.active_case_name,
    }


def _workspace_action(name: str) -> Any:
    """A workspace method run for its effect; returns the case list."""

    def action(workspace: PinchWorkspace, **arguments: Any) -> dict[str, Any]:
        getattr(workspace, name)(**arguments)
        return _workspace_json(workspace)

    return action


# Commands on a workspace session.
def _set_case_input(
    workspace: PinchWorkspace, *, case_name: str, source: Any
) -> dict[str, Any]:
    """Replace one case's input; returns the case list and its report.

    ``source`` is ``{"data": <TargetInput JSON>}`` or the TargetInput JSON
    itself, never a path: a request must not read the engine host's files.
    """
    if not isinstance(source, Mapping):
        raise ValueError(
            "Case input 'source' must be a JSON object: "
            '{"data": ...} or the TargetInput JSON, not a file path.'
        )
    if "data" in source:
        source = source["data"]
        if not isinstance(source, Mapping):
            raise ValueError("Case input 'data' must be a JSON object.")
    report = workspace.set_case_input(case_name, source)
    return {**_workspace_json(workspace), "report": report.model_dump(mode="json")}


_WORKSPACE_COMMANDS = {
    "workspace.compare_cases": _compare_cases,
    "workspace.set_case_input": _set_case_input,
    "workspace.to_bundle": lambda workspace: workspace.to_bundle().model_dump(
        mode="json"
    ),
} | {
    f"workspace.{name}": _workspace_action(name)
    for name in (
        "scenario",
        "use_case",
        "update_options",
        "set_dt_cont_multiplier",
        "add",
    )
}


def _target_json(target: BaseTargetModel) -> dict[str, Any]:
    """One target as the results table reports it (``TargetResults``)."""
    return TargetResults.model_validate(serialize_target(target)).model_dump(
        mode="json"
    )


def _open(problem: PinchProblem) -> str:
    session = uuid4().hex
    _SESSIONS[session] = _Session(problem)
    return session


def _contract_parameters(method: Any) -> dict[str, type[BaseModel]]:
    """Parameters typed as a contract, which JSON arguments are validated into."""
    try:
        hints = get_type_hints(method)
    except NameError:
        # Some hints name types imported only for type checking.
        return {}
    return {
        name: hint
        for name, hint in hints.items()
        if isinstance(hint, type)
        and issubclass(hint, BaseModel)
        and not issubclass(hint, BaseTargetModel)
    }


def _resolve(argument: Any, session: _Session | None) -> Any:
    if isinstance(argument, Mapping) and set(argument) == {"$session"}:
        # Another session's problem, for commands that take a second problem.
        other = _SESSIONS.get(argument["$session"])
        if other is None:
            raise UnknownSessionError(argument["$session"])
        return other.case(None)
    if not (isinstance(argument, Mapping) and set(argument) == {"$ref"}):
        return argument
    target = None if session is None else session.targets.get(argument["$ref"])
    if target is None:
        raise ValueError(f"Unknown target reference {argument['$ref']!r}.")
    return target


def run_command_json(
    request: str, progress: Callable[[str], None] | None = None
) -> str:
    """Run a command given and answered as JSON text (the Pyodide entry point).

    ``progress`` receives each progress report as JSON text.
    """
    report = None if progress is None else lambda event: progress(json.dumps(event))
    return json.dumps(run_command(json.loads(request), progress=report))


def _to_json(value: Any) -> Any:
    if isinstance(value, HeatExchangerNetworkDesignView):
        value = value.result
    if isinstance(value, Mapping):
        return {key: _to_json(item) for key, item in value.items()}
    # A target gives its row of the results table: the results hold only the
    # last of several targets.
    if isinstance(value, BaseTargetModel):
        return _target_json(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return None
