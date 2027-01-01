"""High-level convenience wrapper around the OpenPinch targeting service."""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional

import pandas as pd
from pydantic import ValidationError

from ..contracts.input import ProcessComponentSchema, TargetInput
from ..contracts.output import TargetOutput
from ..contracts.reporting import ProblemReport, ReportMetric
from ..contracts.utility_placement import UtilityPlacementResult
from ..contracts.workspace import ValidationReport
from ..domain.configuration_fields import (
    USER_CONFIG_FIELD_SPECS,
    refuse_a_fraction_beside,
)
from ..domain.stream_collection import StreamCollection
from ..domain.targets import BaseTargetModel
from ..domain.zone import Zone
from ..presentation.reporting import workbook
from ._problem.accessors.component import _ComponentAccessorDescriptor
from ._problem.accessors.design import _DesignAccessorDescriptor
from ._problem.accessors.plot import _PlotAccessorDescriptor
from ._problem.accessors.target import _TargetAccessorDescriptor
from ._problem.input import loading as _input_loading
from ._problem.input.canonicalization import (
    _zone_label,
    canonical_problem_inputs,
    rename_canonical_root,
)
from ._problem.input.loading import (
    JsonDict,
    PathLike,
    _LoadedProblemSource,
    load_problem_source,
)
from ._problem.input.validation import (
    build_validation_report,
    load_failure_report,
)
from ._problem.input.validation import (
    format_schema_validation_error as _format_schema_validation_error,
)
from ._problem.input.validation import (
    validate_problem_semantics as _validate_problem_semantics,
)
from ._problem.output.reporting import (
    _build_numeric_summary_frame,
    build_graph_data,
    build_problem_report,
    build_problem_summary_frame,
    build_report_metrics,
    compare_problem_summaries,
)
from ._problem.output.result_extraction import extract_results
from ._problem.periods import aggregation as _period_aggregation
from ._problem.periods.aggregation import _TargetRunSpec
from ._problem.targeting import execution as _target_execution
from ._problem.targeting.dispatch import run_targeting_for_zone_and_subzones
from ._problem.targeting.state import invalidate_analysis
from .targeting import data_preprocessing_service

ZoneService = Callable[["Zone", Optional[dict[str, Any]]], "Zone"]


def _period_mode(*, include_periods: bool, include_weighted_average: bool) -> str:
    if not isinstance(include_periods, bool) or not isinstance(
        include_weighted_average, bool
    ):
        raise TypeError("period aggregation flags must be bool values.")
    if include_periods and include_weighted_average:
        return "all_with_weighted_average"
    if include_periods:
        return "all"
    if include_weighted_average:
        return "weighted_average"
    return "selected"


class PinchProblem:
    """Typed orchestrator for loading input data and running targeting."""

    _problem_filepath: Any | None
    _problem_data: Optional[JsonDict | TargetInput]
    _project_name: str
    _results: Optional[TargetOutput]
    _validated_data: Optional[TargetInput]
    _master_zone: Optional["Zone"]
    _process_components: dict[str, Any]
    _input_source_kind: str
    _validation_context: Optional[dict[str, list[dict[str, Any]]]]
    _last_target_run_spec: Optional[_TargetRunSpec]
    _suspend_target_run_recording: bool
    _period_results: dict[str, TargetOutput]
    # The prepared period states that produced ``_period_results``, kept apart
    # from ``_period_states``, which later single-period runs replace.
    _period_result_states: dict[str, Any]
    # Whether an all-periods run came after the last single-period one: the
    # one record of which run the tables, plots and exports show.
    _last_run_all_periods: bool = False
    _utility_placement_result: Any | None
    components = _ComponentAccessorDescriptor()
    design = _DesignAccessorDescriptor()
    plot = _PlotAccessorDescriptor()
    target = _TargetAccessorDescriptor()

    def __init__(
        self,
        source: (
            TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike] | None
        ) = None,
        *,
        project_name: Optional[str] = "Site",
    ) -> None:
        self._project_name = _checked_project_name(project_name)
        self._input_source_kind = "unknown"
        self._validation_context = None
        self._problem_filepath = None
        self._problem_data = None
        self._results = None
        self._validated_data = None
        self._master_zone = None
        self._process_components = {}
        self._retained_hpr_targets = {}
        self._retained_base_targets = {}
        self._last_target_run_spec = None
        self._suspend_target_run_recording = False
        self._period_results = {}
        self._period_states = {}
        self._period_result_states = {}
        from uuid import uuid4

        self._analysis_owner_id = uuid4().hex
        self._utility_placement_result = None

        if source is not None:
            self.load(source=source)

    def load(
        self,
        source: (
            TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike] | None
        ) = None,
    ) -> Optional[Zone]:
        """Load problem inputs from JSON, Excel, CSV, or an in-memory object."""
        if source is None:
            if self.problem_filepath is None:
                raise RuntimeError(
                    "No source was supplied and this problem has no reloadable path."
                )
            source = self.problem_filepath

        loaded_source = load_problem_source(
            source,
            current_project_name=self._project_name,
        )
        return _input_loading.replace_loaded_source(
            self,
            loaded_source,
            rebuild=self._rebuild_problem_state,
        )

    def _run_targeting_for_zone_and_subzones(
        self,
        zone: Optional[Zone] = None,
        direct_service_func: Optional[ZoneService] = None,
        indirect_service_func: Optional[ZoneService] = None,
        options: Optional[dict[str, Any]] = None,
        sid: str = None,
    ) -> TargetOutput:
        return _target_execution.run_problem_targeting(
            self,
            zone=zone,
            direct_service_func=direct_service_func,
            indirect_service_func=indirect_service_func,
            options=options,
            sid=sid,
            dispatch_func=run_targeting_for_zone_and_subzones,
            extract_func=extract_results,
        )

    def _execute_targeting(
        self,
        *,
        target_id: str,
        application_zone: Optional[str | Zone],
        options: Optional[dict[str, Any]],
        include_subzones: bool,
        direct_service_func: Optional[ZoneService] = None,
        indirect_service_func: Optional[ZoneService] = None,
        sid: str = None,
    ) -> BaseTargetModel:
        return _target_execution.execute_targeting(
            self,
            target_id=target_id,
            application_zone=application_zone,
            options=options,
            include_subzones=include_subzones,
            direct_service_func=direct_service_func,
            indirect_service_func=indirect_service_func,
            sid=sid,
            extract_func=extract_results,
        )

    def _execute_cogeneration_targeting(
        self,
        *,
        application_zone: Optional[str | Zone],
        options: Optional[dict[str, Any]],
        include_subzones: bool,
        service_func: Optional[ZoneService] = None,
        sid: str = None,
    ) -> BaseTargetModel:
        return _target_execution.execute_cogeneration_targeting(
            self,
            application_zone=application_zone,
            options=options,
            include_subzones=include_subzones,
            service_func=service_func,
            sid=sid,
            extract_func=extract_results,
        )

    def _execute_exergy_targeting(
        self,
        *,
        application_zone: Optional[str | Zone],
        options: Optional[dict[str, Any]],
        include_subzones: bool,
        service_func: Optional[ZoneService] = None,
        sid: str = None,
    ) -> BaseTargetModel:
        return _target_execution.execute_exergy_targeting(
            self,
            application_zone=application_zone,
            options=options,
            include_subzones=include_subzones,
            service_func=service_func,
            sid=sid,
            extract_func=extract_results,
        )

    def _resolve_target_zone(
        self,
        application_zone: Optional[str] = None,
        *,
        master_zone: Optional["Zone"] = None,
    ) -> "Zone":
        return _target_execution.resolve_target_zone(
            self,
            application_zone,
            master_zone=master_zone,
        )

    def _walk_zone_tree(self, zone: "Zone"):
        yield from _target_execution.walk_zone_tree(zone)

    def _build_execution_master_zone(self) -> "Zone":
        return _target_execution.build_execution_master_zone(self)

    @property
    def period_ids(self) -> dict[str, int]:
        """Return the canonical ``period_id -> idx`` lookup for the loaded problem."""
        master_zone = self._require_prepared_root_zone()
        return dict(master_zone.period_ids)

    @property
    def config(self) -> MappingProxyType[str, Any]:
        """Read-only snapshot of stored flat numerical configuration values."""

        config = self._require_prepared_root_zone().config
        return MappingProxyType(
            {name: deepcopy(config._values[name]) for name in USER_CONFIG_FIELD_SPECS}
        )

    @property
    def period_results(self) -> MappingProxyType[str, TargetOutput]:
        """Ordered detached outputs from the latest all-period target workflow."""
        return MappingProxyType(deepcopy(self._period_results))

    @property
    def utility_placement_result(self) -> UtilityPlacementResult | None:
        """Return the last detached placement result without running analysis."""
        return deepcopy(self._utility_placement_result)

    def _record_target_run(
        self,
        surface: str,
        *,
        options: Optional[dict[str, Any]] = None,
        zone_name: Optional[str] = None,
        include_subzones: bool = False,
    ) -> None:
        """Remember the public target accessor that produced the current result."""
        _period_aggregation.record_target_run(
            self,
            surface=surface,
            options=options,
            zone_name=zone_name,
            include_subzones=include_subzones,
        )

    def _target_outputs_for_recorded_periods(self) -> list[TargetOutput]:
        return _period_aggregation.target_outputs_for_recorded_periods(self)

    def _target_output_for_recorded_period(
        self,
        spec: _TargetRunSpec,
        period_id: str,
    ) -> TargetOutput:
        return _period_aggregation.target_output_for_recorded_period(
            self,
            spec,
            period_id,
        )

    def _summary_results(
        self,
        *,
        periods: str,
    ) -> TargetOutput:
        return _period_aggregation.summary_results(
            self,
            periods=periods,
        )

    def validate(self) -> TargetInput:
        """Validate loaded input and return a detached model without targeting."""
        if self._problem_data is None:
            raise RuntimeError("No input loaded. Call load(...) first.")
        try:
            input_data = TargetInput.model_validate(deepcopy(self._problem_data))
        except ValidationError as exc:
            raise ValueError(
                _format_schema_validation_error(
                    exc,
                    problem_data=self._problem_data,
                    context=self._validation_context or {},
                )
            ) from exc

        _validate_problem_semantics(
            input_data,
            context=self._validation_context or {},
            of_a_zone=isinstance(self, _ZoneCase),
        )
        if self._process_components:
            input_data.process_components = self._process_component_records()
        return input_data

    def _process_component_records(self) -> list[ProcessComponentSchema]:
        return [c._to_record() for c in self._process_components.values()]

    def validation_report(self) -> ValidationReport:
        """Return the validation results of the loaded input, warnings included.

        Loading rejects invalid input, so this report never holds an error. Use
        ``source_validation_report`` to get a report on input that may be invalid.
        """
        if self._problem_data is None:
            raise RuntimeError("No input loaded. Call load(...) first.")
        return build_validation_report(
            self._problem_data,
            context=self._validation_context or {},
            source_kind=self._input_source_kind or "target_input",
        )

    @classmethod
    def source_validation_report(
        cls,
        source: TargetInput | JsonDict | PathLike | tuple[PathLike, PathLike],
    ) -> ValidationReport:
        """Return the validation report of a source without raising for bad input.

        Takes any source the constructor takes. ``valid`` is true only if the
        constructor accepts the source, so input that passes the checks is also
        prepared once and discarded. A source that cannot be read or prepared is
        reported as one error issue with an empty path. Warnings are emitted as
        the constructor emits them.
        """
        problem = cls()
        # Whatever a bad source raises while loading or preparing, in any format,
        # is a finding about that source.
        try:
            loaded_source = load_problem_source(
                source,
                current_project_name=problem.project_name,
            )
            report = build_validation_report(
                loaded_source.input_data,
                context=loaded_source.validation_context,
                source_kind=loaded_source.source_kind,
            )
            if report.valid:
                _input_loading.replace_loaded_source(
                    problem,
                    loaded_source,
                    rebuild=problem._rebuild_problem_state,
                )
        except Exception as error:
            return load_failure_report(error)
        return report

    def _reporting_period_mode(
        self, *, include_periods: bool, include_weighted_average: bool
    ) -> str:
        """The period mode of a summary, metrics or report: when an
        all-periods run came last, that run period by period (review finding
        61). A comparison asks for the selected results and keeps refusing
        (review of #614)."""
        if (
            (self._results is None or self._last_run_all_periods)
            and self._period_results
            and not include_periods
            and not include_weighted_average
        ):
            return "all"
        return _period_mode(
            include_periods=include_periods,
            include_weighted_average=include_weighted_average,
        )

    def summary_frame(
        self,
        *,
        detailed: bool = False,
        include_periods: bool = False,
        include_weighted_average: bool = False,
    ) -> pd.DataFrame:
        """Return the solved target summary as a pandas DataFrame."""
        results = self._summary_results(
            periods=self._reporting_period_mode(
                include_periods=include_periods,
                include_weighted_average=include_weighted_average,
            )
        )
        return build_problem_summary_frame(results, detailed=detailed)

    def metrics(
        self,
        *,
        include_periods: bool = False,
        include_weighted_average: bool = False,
    ) -> list[ReportMetric]:
        """Return typed summary metrics for the current solved result."""
        results = self._summary_results(
            periods=self._reporting_period_mode(
                include_periods=include_periods,
                include_weighted_average=include_weighted_average,
            )
        )
        return build_report_metrics(results)

    def report(
        self,
        *,
        include_periods: bool = False,
        include_weighted_average: bool = False,
    ) -> ProblemReport:
        """Return a typed report without writing any files."""
        results = self._summary_results(
            periods=self._reporting_period_mode(
                include_periods=include_periods,
                include_weighted_average=include_weighted_average,
            )
        )
        return build_problem_report(
            project_name=self.project_name,
            validation=self.validation_report(),
            results=results,
            graph_data=self.plot._graph_data(),
        )

    def export_excel(
        self,
        destination: PathLike,
        *,
        include_periods: bool = False,
        include_weighted_average: bool = False,
    ) -> Any:
        """Export the solved target summary and problem tables to an Excel file.

        With neither flag, when an all-periods run came last, the workbook has
        that run's period sheets and weighted average, as if both flags were
        set.
        """
        if destination is None:
            raise ValueError("destination is required for Excel export.")
        if (
            (self._results is None or self._last_run_all_periods)
            and self._period_results
            and include_periods is False
            and include_weighted_average is False
        ):
            include_periods = include_weighted_average = True

        results = self._summary_results(
            periods=_period_mode(
                include_periods=include_periods,
                include_weighted_average=include_weighted_average,
            )
        )

        # All-period results come from each period's own solved zones; the
        # master zone only holds the last single-period run.
        period_zones = (
            {pid: state.root for pid, state in self._period_result_states.items()}
            if include_periods and self._period_result_states
            else None
        )
        master_zone = self._master_zone
        if (
            include_weighted_average
            and not include_periods
            and self._results is not None
            and self._results.period_id is not None
            and len(self.period_ids) > 1
        ):
            # A weighted Summary beside one period's tables: they carry
            # that period's id, as period sheets do (review finding 79).
            period_zones = {str(self._results.period_id): master_zone}
            master_zone = None
        return workbook.export_target_summary_to_excel_with_units(
            target_response=results,
            master_zone=master_zone,
            out_dir=destination,
            period_zones=period_zones,
        )

    def compare_to(
        self,
        other_problem: "PinchProblem",
        *,
        scope: Optional[str] = None,
        zone_type: Optional[str] = None,
        integration_type: Optional[str] = None,
        target_method: Optional[str] = None,
        base_label: str = "Base case",
        other_label: str = "Scenario",
    ) -> pd.DataFrame:
        """Compare numeric summary metrics of two solved problems."""
        return compare_problem_summaries(
            _build_numeric_summary_frame(self._summary_results(periods="selected")),
            _build_numeric_summary_frame(
                other_problem._summary_results(periods="selected")
            ),
            scope=scope,
            zone_type=zone_type,
            integration_type=integration_type,
            target_method=target_method,
            base_label=base_label,
            other_label=other_label,
            base_root=_root_zone_name(self),
            other_root=_root_zone_name(other_problem),
        )

    def _data_preprocessing(self) -> "Zone":
        if isinstance(self._validated_data, TargetInput) and isinstance(
            self._project_name, str
        ):
            return data_preprocessing_service(
                input_data=self._validated_data,
                project_name=self._project_name,
            )
        raise ValueError("No validated data load. Try ``load(source)``.")

    @property
    def problem_filepath(self) -> Any | None:
        """Return the filepath of the problem that was loaded or supplied."""
        return self._problem_filepath

    @property
    def problem_data(self) -> Optional[TargetInput | JsonDict]:
        """Return a detached snapshot of the raw definition and its components."""
        data = deepcopy(self._problem_data)
        if self._process_components:
            records = self._process_component_records()
            if isinstance(data, TargetInput):
                data.process_components = records
            else:
                data["process_components"] = [
                    record.model_dump(mode="python") for record in records
                ]
        return data

    @property
    def results(self) -> Optional[TargetOutput]:
        """Return the cached targeting results, if targeting has been executed."""
        return deepcopy(self._results)

    @property
    def master_zone(self) -> Optional["Zone"]:
        """Return the prepared root zone after a successful ``load()`` pass."""
        return deepcopy(self._master_zone)

    @property
    def process_components(self) -> dict[str, Any]:
        """Process components applied to the prepared model."""
        return MappingProxyType(dict(self._process_components))

    @property
    def hot_streams(self) -> StreamCollection:
        """Hot process streams on the root analysis zone."""
        return deepcopy(self._require_prepared_root_zone().hot_streams)

    @property
    def cold_streams(self) -> StreamCollection:
        """Cold process streams on the root analysis zone."""
        return deepcopy(self._require_prepared_root_zone().cold_streams)

    @property
    def hot_utilities(self) -> StreamCollection:
        """Hot utility streams on the root analysis zone."""
        return deepcopy(self._require_prepared_root_zone().hot_utilities)

    @property
    def cold_utilities(self) -> StreamCollection:
        """Cold utility streams on the root analysis zone."""
        return deepcopy(self._require_prepared_root_zone().cold_utilities)

    @property
    def project_name(self) -> str:
        """Return the project label used for the root zone and exports."""
        return self._project_name

    @project_name.setter
    def project_name(self, value: str):
        """Update the root project label and mirror it onto the loaded root zone."""
        value = _checked_project_name(value)
        changed = self._project_name != value
        self._project_name = value
        if isinstance(self._master_zone, Zone):
            # The name a rebuild gives the root: dots written as dashes.
            label = _zone_label(value)
            changed = changed or self._master_zone.name != label
            self._master_zone.name = label
            if changed:
                self._invalidate_analysis()

    def to_problem_json(self) -> JsonDict:
        """Return canonical JSON-compatible problem inputs, with any components."""
        if self._problem_data is None:
            raise RuntimeError("No problem data is available. Call load(...) first.")
        return self._canonical_problem_inputs()

    @staticmethod
    def compare(results: Mapping[str, Any]) -> "pd.DataFrame":
        """Labelled results (``{"label": target_or_design, ...}``) as one
        table, one row per label: a heat integration target's hot and cold
        utility, recovery and utility cost; an area target's as well, with
        its units, area, annualised capital and total; a heat pump target's
        with its ``summary()`` values; a design's costs, units, area, utility
        and recovery.
        Each column holds one unit, which its values carry: costs in $/y (a
        target's $/h over ``COSTING_ANNUAL_OP_TIME``), duties in kW and
        emissions in t/y.
        """
        from ._problem.output.comparison import compare_results

        return compare_results(results)

    def copy(self) -> "PinchProblem":
        """A fresh, unsolved problem from the same inputs and project name."""
        return type(self)(self.to_problem_json(), project_name=self.project_name)

    def with_periods(
        self,
        scales: Mapping[str, float],
        *,
        weights: Mapping[str, float] | None = None,
        project_name: str | None = None,
    ) -> "PinchProblem":
        """A fresh, unsolved problem of several periods from a one-period one.

        ``scales`` maps each period id, in order, to the factor its process
        streams' heat flows take (``{"base": 1.0, "turndown": 0.8}``);
        ``weights`` maps each to its share of the year.
        """
        from .workflows.case_derivation import with_periods

        return with_periods(self, scales, weights=weights, project_name=project_name)

    def single_period_case(
        self, period_id: str, *, project_name: str | None = None
    ) -> "PinchProblem":
        """A fresh, unsolved problem holding one period's data alone.

        Every per-period quantity takes that period's value, and the period
        keeps its id with a weight of one. Use it to run on one period what
        a multiperiod problem runs over all of them, ``design.pinch_design``
        for example.
        """
        from .workflows.case_derivation import single_period_case

        return single_period_case(self, period_id, project_name=project_name)

    def residual_utility(
        self, *, base_target: BaseTargetModel, project_name: str | None = None
    ) -> "PinchProblem":
        """Derive an unsolved utility case retaining a scalar HPR residual."""
        from .workflows.residual_utility import create_hpr_residual_case

        return create_hpr_residual_case(
            self, base_target=base_target, project_name=project_name
        )

    def with_utilities_from(
        self, other_problem: "PinchProblem", *, project_name: str | None = None
    ) -> "PinchProblem":
        """Copy donor utility definitions into a fresh unsolved receiver study.

        Period sets must match; arrays are aligned by period identity. Receiver
        streams and components survive; donor residuals and results are not copied.
        """
        from .workflows.case_derivation import with_utilities_from

        return with_utilities_from(self, other_problem, project_name=project_name)

    def with_heat_pump_streams(
        self,
        target: BaseTargetModel,
        *,
        zone: str | None = None,
        machine: str = "HP",
        project_name: str | None = None,
    ) -> "PinchProblem":
        """Add a heat pump target's streams to a fresh unsolved study.

        Each condenser becomes a hot stream and each evaporator a cold
        stream of ``zone``, marked with ``machine`` and its role and
        carrying ``HPR_DT_CONT``. A utility heat pump's target, solved on
        a site, adds them as two process zones of the site instead,
        ``"<machine> condenser"`` and ``"<machine> evaporator"``; ``zone``
        does not apply to it.
        """
        from .workflows.case_derivation import with_heat_pump_streams

        return with_heat_pump_streams(
            self, target, zone=zone, machine=machine, project_name=project_name
        )

    def set_dt_cont_multiplier(
        self,
        value: float,
        *,
        zone_name: Optional[str] = None,
    ) -> Zone:
        """Update one zone-tree multiplier, rebuild state and re-solve components."""
        if (
            self._validated_data is not None
            and self._validated_data.residual_basis is not None
        ):
            raise ValueError(
                "A frozen HPR residual cannot change process temperature shifts."
            )
        resolved_value = float(value)
        if not math.isfinite(resolved_value) or resolved_value < 0.0:
            warnings.warn(
                "dt_cont_multiplier must be a finite non-negative value. "
                "Used default value of 1.0 instead.",
                UserWarning,
            )
            resolved_value = 1.0
        self._require_prepared_root_zone()
        problem_inputs = self.to_problem_json()
        zone_tree = problem_inputs["zone_tree"]
        selected_zone_name = zone_name or str(zone_tree["name"])
        zone_node = _input_loading.find_zone_tree_node(
            zone_tree,
            selected_zone_name,
        )
        zone_node["dt_cont_multiplier"] = resolved_value
        return self._replace_problem_inputs(problem_inputs)

    def update_options(
        self,
        options: Dict[str, Any],
        *,
        replace: bool = False,
    ) -> Zone:
        """Update the options in-place, rebuild state and re-solve components."""
        if not isinstance(options, dict):
            raise TypeError("options must be provided as a dict.")

        problem_inputs = self.to_problem_json()
        current_options = problem_inputs.get("options") or {}
        mode = current_options.get("HPR_LOAD_MODE", "fraction")
        if not replace:
            refuse_a_fraction_beside(mode, options)
        if options.get("HPR_LOAD_MODE", mode) != mode:
            # A heat pump has one load: another mode drops the one it had.
            current_options = {
                key: value
                for key, value in current_options.items()
                if not key.startswith("HPR_LOAD_")
            }
        problem_inputs["options"] = (
            deepcopy(options)
            if replace
            else {**deepcopy(current_options), **deepcopy(options)}
        )
        self._replace_problem_inputs(problem_inputs)
        return self._master_zone

    def _canonical_problem_inputs(self) -> JsonDict:
        """Return canonical mutable problem inputs with an explicit zone tree."""
        validated = self.validate()
        problem_inputs = canonical_problem_inputs(
            validated, project_name=self.project_name
        )
        # The source still holds its own root name after a rename; the live root wins.
        if isinstance(self._master_zone, Zone):
            rename_canonical_root(problem_inputs, self._master_zone.name)
        return problem_inputs

    def __repr__(self) -> str:
        """Return a compact summary of the source and cached result state."""
        src = (
            str(self._problem_filepath)
            if self._problem_filepath is not None
            else "<in-memory or CSV tuple>"
        )
        has_results = "yes" if self._results is not None else "no"
        return f"PinchProblem(source={src}, results={has_results})"

    def show_dashboard(
        self,
        *,
        zone: Optional["Zone"] = None,
        graph_data: Optional[Dict[str, Any]] = None,
        page_title: Optional[str] = "OpenPinch Dashboard",
        value_rounding: int = 2,
        key: Optional[str] = None,
    ) -> None:
        """Launch the Streamlit dashboard for the analysed problem.

        ``key`` tells apart two dashboards on one page whose zones share an
        address; widget keys otherwise come from the zone's address alone.

        When an all-periods run (``target.all_periods``) came last, with no
        ``zone`` given, the dashboard shows each period's targets, the
        period chosen in the sidebar (review finding 33).
        """
        show_periods = (
            zone is None
            and (self._results is None or self._last_run_all_periods)
            and bool(self._period_results)
        )
        if self._results is None and not show_periods:
            raise RuntimeError(
                "No target analysis is available. Run a problem.target.<method>() "
                "workflow before rendering the dashboard."
            )
        from ..presentation.dashboard.rendering import render_streamlit_dashboard

        if show_periods:
            periods = {
                period_id: (
                    self._period_result_states[period_id].root,
                    build_graph_data(results),
                )
                for period_id, results in self._period_results.items()
            }
            first_zone, first_graph_data = next(iter(periods.values()))
            render_streamlit_dashboard(
                first_zone,
                graph_data=first_graph_data,
                page_title=page_title,
                value_rounding=value_rounding,
                key=key,
                periods=periods,
            )
            return
        active_zone = zone or self._master_zone

        dashboard_graph_data = graph_data
        if dashboard_graph_data is None:
            dashboard_graph_data = build_graph_data(self._results)

        render_streamlit_dashboard(
            active_zone,
            graph_data=dashboard_graph_data,
            page_title=page_title,
            value_rounding=value_rounding,
            key=key,
        )

    def _refresh_results_from_master_zone(self) -> TargetOutput:
        if self._master_zone is None:
            raise RuntimeError("No analysed zone is available. Run target() first.")
        self._results = TargetOutput.model_validate(extract_results(self._master_zone))
        return self._results

    def _require_prepared_root_zone(self) -> Zone:
        """Return the prepared root zone, rebuilding it lazily when possible."""
        if self._master_zone is None:
            if self._problem_data is None:
                raise RuntimeError("No input loaded. Call load(...) first.")
            return self._rebuild_problem_state()
        return self._master_zone

    def _invalidate_analysis(self) -> None:

        invalidate_analysis(self)

    def _zone_case(self, source: JsonDict) -> "PinchProblem":
        """The case ``source`` of one zone of this one."""
        return _ZoneCase(source, project_name=self.project_name)

    def _apply_loaded_source(self, loaded_source: _LoadedProblemSource) -> None:
        """Apply one normalized source bundle to this problem instance."""
        _input_loading.apply_loaded_source(self, loaded_source)

    def _rebuild_problem_state(self) -> Zone:
        """Revalidate, reconstruct the zone tree, and clear cached results."""
        return _input_loading.rebuild_problem_state(
            self,
            preprocessing=self._data_preprocessing,
        )

    def _replace_problem_inputs(self, problem_inputs: JsonDict) -> Zone:
        """Replace the current problem inputs and rebuild analysis state."""
        return _input_loading.replace_problem_inputs(
            self,
            problem_inputs,
        )


class _ZoneCase(PinchProblem):
    """One zone of another case, as are the cases made of it by its type."""


def _root_zone_name(problem: "PinchProblem") -> str | None:
    """Return the root zone name that starts every summary scope."""
    # An explicit zone_tree names the root itself, whatever the project name.
    zone = problem._master_zone
    return str(zone.name) if zone is not None else problem.project_name


def _checked_project_name(value) -> str:
    """``value`` as a project name: a string with something in it.

    None gave "No validated data load" and an empty name built a problem
    that failed only at targeting (review finding 78).
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"project_name must be a non-empty string; got {value!r}.")
    return value
