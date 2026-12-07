# Domain

## Overview
Core in-memory state of OpenPinch: unit-aware values, streams and stream collections, the problem table, zones and their solved targets, heat exchanger records, configuration and the shared enumerations. Modules here import only from each other and from third-party libraries; no module imports the analysis, application, contracts, adapters or presentation packages. Those packages build on this one, and `contracts/input.py` reuses the exchanger validation rules from `heat_exchanger_rules.py`. See `docs/api/domain-model.rst` and `docs/developer/architecture.rst`.

## Interface
- `Value` (`value.py`): scalar or multiperiod quantity on a Pint registry with unit conversion, arithmetic and `to_dict` / `from_dict`; `ureg` and `Q_` are the registry and quantity factory.
- `Stream` (`stream.py`): hot, cold or utility stream with supply and target states, derived thermodynamic values, period context and optional ordered segments.
- `StreamCollection` (`stream_collection.py`): ordered, keyed set of streams with lazy sorting, filtered subset getters, numeric views, `to_dict` and its inverse `from_dict` (one period's rows back to streams; segments are not rebuilt).
- `ProblemTable` (`problem_table.py`): NumPy-backed table with label and enum column access, pinch row search, interval insertion and in-place `update`.
- `Zone` (`zone.py`): hierarchical analysis boundary owning stream collections, subzones, targets and graphs.
- Target models (`targets.py`): `BaseTargetModel`, `UtilitySummaryTarget`, `DirectIntegrationTarget`, `ResidualUtilityTarget`, `SubzoneAggregateTarget`, `IndirectIntegrationTarget`, `EnergyTransferTarget`, `HeatPumpTargetBase` with direct and indirect heat pump and refrigeration subclasses, `DirectOrcTarget`, and the `AnyTargetModel` union.
- `AnalysisProvenance` (`analysis.py`): frozen record of an analysis's owner, method, zone address, periods, input fingerprint, prerequisite ids and canonical settings JSON.
- `NetworkHeatPump` (`heat_exchanger_network.py`): a heat pump designed into a network as streams of fixed duty: machine, cycle, condenser and evaporator duty and work (kW), COP, electricity cost and annualised capital ($/y), installed capital ($), on several periods the duties are the largest of any period and the work the period-weighted mean; `load_fraction` (the share of the available heat pump load it achieved, `None` when its target did not say), `asked_load_fraction` (the share its design or retrofit asked for, which names its size in a ranking; `None` when none was asked), and `annual_cost`, the yearly sum of electricity and annualised capital; `streams`, the machine's condenser, evaporator and ambient source streams as the stream input records of the case its network was designed on (JSON-safe mappings, each marked `heat_pump: {machine, role, placement}`), empty for a machine on a site's utility system. `HeatExchangerNetwork.heat_pumps` holds them, empty for a design without one.
- `HeatExchanger` (`heat_exchanger.py`) and `HeatExchangerNetwork` (`heat_exchanger_network.py`): validated exchanger and network records, with period-aware totals and labelled lookups; `HeatExchangerNetwork.from_structure` builds a zero-duty structure; `NetworkOverdesign` and `OverdesignPeriod` type a rated network's `overdesign` margin, with the margins an optimised search could not rate in `failed_margins`.
- `Configuration` (`configuration.py`): flat options turned into typed frozen groups (`problem`, `input_units`, `output_units`, `thermal`, `costing`, `hens`, `hpr`, `orc`, `power` and others); `tol`, `C_to_K`, `DUTY_RTOL`, `T_CRIT`, `duty_tolerance`, `heat_resolution` are the numerical constants and helpers.
- `CustomCompressorModel` (`compressor_model.py`): a user compressor efficiency function with its name; `to_dict` gives `{"custom_compressor_model": name}`, the form provenance records.
- `CONFIG_FIELD_SPECS`, `USER_CONFIG_FIELD_SPECS`, `ConfigurationFieldSpec`, `validate_configuration_options`, `validate_internal_configuration_options`, `validate_configuration_option_value`, `input_unit_options_to_map`, `output_unit_options_to_map` (`configuration_fields.py`): declarative option table and validators.
- Enumerations (`enums.py`): `ZoneType`, `TargetType`, `IntegrationType`, `TargetMethod`, `StreamType`, `StreamID`, `StreamLoc`, `FluidPhase`, `HeatExchangerKind`, `HeatExchangerNetworkLabel`, `ProblemTableLabel`, `GraphType`, `TurbineModel`, `BB_Minimiser` and others, plus the `CogenerationTarget` protocol.
- `HPRLoadSummary`, `HPRResidualProfile`, `HPRThermalSlice`, `HPRResidualData`, `HPRResidualSnapshot` (`hpr.py`): frozen records handing HPR targeting results to residual utility studies.
- `validate_solver_option`, `validate_solver_options`, `ALLOWED_SOLVER_OPTION_NAMES` (`solver_options.py`): allow-listed HEN solver options.
- `build_coolprop_abstract_state`, `validate_coolprop_fluid_name` (`fluids.py`): parse single and mixture CoolProp fluid specs; `critical_point` is a cached helper, and `coolprop_fluid_spelling` returns a spec upper-cased, or as given when CoolProp rejects the upper-cased form (`HprConfig.normalised_refrigerants` uses it).
- `Progress`, `reporting`, `scope`, `emit` (`progress.py`): progress reports from long analyses through a context-variable reporter.
- `non_empty_str`, `finite_float` (`validation.py`): reusable Pydantic validator factories; `require_finite` (`validation.py`) is the plain finite-number check they and utility placement share.
- `StrictFrozenModel` (`frozen_model.py`): the one base for immutable records and results: unknown keys, reassignment and non-finite floats fail. Contracts and analysis models build on it too.
- Public helper modules behind `Value`, `Stream`, `ProblemTable` and the exchanger records, imported by other packages too (each was a private sub-package module until 2026-12-06):
  - `HeatExchangerPeriodState` (`heat_exchanger_period_state.py`): Pydantic record of one exchanger's duty, activity, split fractions, approach temperatures and source/sink temperatures for one ordered period; `source_mid_temperature` and `sink_mid_temperature` properties.
  - `HeatExchangerAreaSlice` (`heat_exchanger_area.py`): frozen Pydantic record of one duty-aligned local area slice (period, segment identities, duty, temperatures, HTCs, LMTD, area).
  - `segment_duty_by_period`, `segment_area_by_period` (`heat_exchanger_area.py`): sum slice duty or area per period id.
  - `segment_design_area` (`heat_exchanger_area.py`): maximum period-total slice area, or `None` without slices.
  - `validate_segment_design_area` (`heat_exchanger_area.py`): return the slice-derived design area when slices exist (raising if a supplied area disagrees), otherwise the supplied area.
  - `optional_identity`, `optional_non_negative_finite`, `optional_finite` (`heat_exchanger_rules.py`): strip a non-empty identity, or check a finite non-negative float or a finite float of either sign, passing `None` through.
  - `check_period_states`, `check_period_alignment` (`heat_exchanger_rules.py`): period ordering, uniqueness and cross-exchanger alignment checks.
  - `check_direction_semantics` (`heat_exchanger_rules.py`): endpoint distinctness, kind-consistent stream roles and recovery stage presence.
  - `check_summary_metrics` (`heat_exchanger_rules.py`): metric names and float values.
  - `EXCHANGER_IDENTITY_MESSAGE`, `EXCHANGER_NUMERIC_MESSAGE`, `NETWORK_IDENTITY_MESSAGE`, `NETWORK_NUMERIC_MESSAGE`, `NETWORK_COST_MESSAGE`, `EXPECTED_STREAM_ROLES` (`heat_exchanger_rules.py`): shared error messages and the kind-to-roles table.
  - `ValueCoercion` (`value_coercion.py`): converts scalars, sequences, mappings, Pint quantities and value-with-unit objects into a Pint quantity and optional weights, handling unit conversion including offset against difference units.
  - `frozen_magnitudes` (`value_coercion.py`): a private read-only 1-D float copy, the form every `Value` stores.
  - `coerce_period_index`, `is_bool_like`, `is_numeric_scalar`, `is_array_like_input`, `is_value_with_unit`, `is_serialized_scalar_data`, `is_serialized_period_data` (`value_coercion.py`): shape predicates and period-index validation.
  - `get_scalar_value`, `get_period_value`, `resolve_value_array` (`value_resolution.py`): resolve one magnitude, or a 1-D array, from scalars, `Value`, serialised mappings and unit-bearing objects.
  - `insert_temperature_intervals` (`problem_table_intervals.py`): insert missing temperatures into a table and return the number of rows added.
  - `canonical_temperature_values` (`problem_table_intervals.py`): descending, rounded, de-duplicated temperature grid using the domain tolerance.
  - `temperature_grids_match` (`problem_table_intervals.py`): whether two grids agree element-wise within tolerance.
  - `TemperatureIntervalEngine` (`problem_table_intervals.py`): applies top, middle and bottom row insertion to one parent table, interpolating heat columns.
  - `ProblemTableColumnKey`, `ProblemTableColumnUpdates`, `ProblemTableUpdateKwargs` (`problem_table_types.py`): typing for `ProblemTable.update` arguments (`T_col`, `updates`).
  - `StreamSegment` (`stream_segment.py`): a `Stream` subclass owned by a parent stream; role, activity, fluid and period context are inherited from the parent, and value edits are forwarded to the parent's `update_segment`.
  - `coerce_to_value`, `value_array`, `build_value`, `copy_value`, `period_vector_size`, `validate_num_periods` (`stream_value_state.py`): value coercion, scalar-to-period broadcasting and period-count checks.
  - `resolve_period_weights`, `normalise_period_ids`, `normalise_weights`, `is_period_value_data` (`stream_value_state.py`): period model helpers.
  - `get_piecewise_linearisation_for_streams`, `get_piecewise_data_points`, `normalise_temperature_heat_profile`, `align_temperature_heat_profiles`, `build_segmented_stream_from_profile` (`stream_linearisation.py`): piecewise-linear approximation of temperature-enthalpy curves and profile conditioning.
- Subdirectories:
  - [_heat_exchanger_network](./_heat_exchanger_network/README.md): a label key type alias, currently unused.
  - [_problem_table](./_problem_table/README.md): constants and equality for `ProblemTable`.
  - [_stream](./_stream/README.md): stream thermodynamics, segment profiles and segment transactions.
  - [_stream_collection](./_stream_collection/README.md): subset, numeric view, serialisation and sort helpers.
  - [_value](./_value/README.md): unit-text handling.

## Invariants
- Domain code does not import from the analysis, application, contracts, adapters or presentation packages. [enums.py:CogenerationTarget]
- Every quantity carries a unit; `Stream` stores its values in fixed units (degC, kPa, kJ/kg, kW, `delta_degC`, `$/MW/h`) and converts on assignment. [stream.py:Stream]
- `deepcopy` of a `Stream` or `StreamCollection` copies the stored state and re-derives nothing. Copied values share their read-only magnitudes; a copied collection drops its numeric views and sorts again on first use. [stream.py:Stream.__deepcopy__] [stream_collection.py:StreamCollection.__deepcopy__]
- Values owned by a stream are read-only; changes go through the stream setters, and for a segmented stream the aggregate temperatures, heat flow and HTC are derived, so edit segments instead. [stream.py:Stream._read_only_value]
- Retired short attribute names on `Stream` (for example `t_supply`, `htc`) raise `AttributeError` on assignment. [stream.py:Stream.__setattr__]
- Configuration group dataclasses must match `CONFIG_FIELD_SPECS` field for field, checked at import. [configuration.py:_check_group_types]
- Configuration option keys are validated against `CONFIG_FIELD_SPECS`; unknown keys are rejected, and `HPR_TYPE`, `ORC_MODEL` and `POWER_TURB_MODEL` are accepted only by the internal validator. `HPR_TYPE` takes a `HeatPumpAndRefrigerationCycle` value or a family added with `register_hpr_type`, which the heat pump cycle registry calls for a cycle's own model family. [configuration_fields.py:validate_configuration_options] [configuration_fields.py:validate_internal_configuration_options] [configuration_fields.py:register_hpr_type]
- `HPR_COMPRESSOR_MODEL` and `HPR_MVR_COMPRESSOR_MODEL` take a model name; only the internal validator accepts a function, wrapped in `CustomCompressorModel`, and the user validator rejects one with a pointer to the per-call argument. [configuration_fields.py:_validate_configuration_options] [configuration_fields.py:_compressor_model]
- Period ids are unique and non-empty, and the weight list is empty (equal weights), has one value, or has one per period. [configuration_fields.py:_validate_period_options]
- `tol` is 1e-6 and the temperature rounding in the problem table derives from it. [configuration.py:tol] [problem_table_intervals.py:_TEMPERATURE_DECIMAL_PLACES]
- Adding a target to a zone removes stored targets that depend on it, directly or transitively, unless `invalidate_dependents` is false. [zone.py:Zone.add_target]
- Target models derive `integration_type` and `target_method` from their class or target type and forbid extra fields. [targets.py:BaseTargetModel]
- A collection and its streams share one period context; adding a stream with an incompatible period count raises. [stream_collection.py:StreamCollection._validate_stream_period_context]
- Exchanger and network records are validated Pydantic models; metadata fields `solver_metadata`, `source_metadata` and `solver_axis_metadata` are excluded from serialisation. [heat_exchanger.py:HeatExchanger] [heat_exchanger_network.py:HeatExchangerNetwork]
- A network's computed field `site` (in its dump and its serialisation schema) holds its site entries: `source_metadata`'s `site_utility_balance` (as its JSON form), `utility_level_targets` and `site_processes`, where present, else `None`; reading a dump with `site` puts them back into `source_metadata`, the balance as a mapping (the domain does not import the contract type). The input contract `HeatExchangerNetworkSchema` takes `site` as well [heat_exchanger_network.py:HeatExchangerNetwork.site, HeatExchangerNetwork._restore_site_entries].
- A target's JSON form is `problem.results`: `model_dump(mode="json")` and `model_dump_json()` on a target raise `TypeError` naming it, since a target holds problem tables, stream collections, the configuration and solver details [targets.py:BaseTargetModel.model_dump, BaseTargetModel.model_dump_json].
- HEN solver option names must be on the allow-list, with number, boolean or single-word values of at most 32 characters. [solver_options.py:validate_solver_option]
- `AnalysisProvenance` is frozen and stores canonical sorted-key settings JSON without NaN. [analysis.py:AnalysisProvenance]
- HPR residual profiles require aligned grids of at least two points with strictly decreasing temperatures and `net`, `heating` and `cooling` values no lower than -1e-7. [hpr.py:HPRResidualProfile]
- Progress reporting is a no-op outside `reporting`, and an exception from the callback propagates out of the analysis; reports of one stage closer together than `min_interval` (0.25 s) are dropped except the first and the finishing one. [progress.py:emit] [progress.py:reporting]
- A period state has a non-empty stripped `period_id`, non-negative `period_idx`, finite non-negative `duty`, split fractions in [0, 1], finite temperatures and finite non-negative approach temperatures. [heat_exchanger_period_state.py:HeatExchangerPeriodState]
- `period_states` must be ordered by contiguous `period_idx` starting at zero, with unique `period_id` values. [heat_exchanger_rules.py:check_period_states]
- Every exchanger in a network must share the first exchanger's ordered period ids. [heat_exchanger_rules.py:check_period_alignment]
- Recovery exchangers link Process to Process, hot utility exchangers link Utility to Process, cold utility exchangers link Process to Utility; source and sink streams must differ; recovery exchangers need a stage. [heat_exchanger_rules.py:check_direction_semantics]
- Area slices are immutable, with finite positive duty, HTCs, LMTD and area, finite temperatures and non-empty identities. [heat_exchanger_area.py:HeatExchangerAreaSlice]
- The design area is the maximum over periods of the summed slice areas, and a supplied area must match it within relative 1e-4 or absolute 1e-3. [heat_exchanger_area.py:segment_design_area] [heat_exchanger_area.py:validate_segment_design_area]
- Summary metric names are non-empty strings and float metric values are finite. [heat_exchanger_rules.py:check_summary_metrics]
- Period indexes must be integers, not booleans, and non-negative; strings are converted with `int`. [value_coercion.py:coerce_period_index]
- Booleans are rejected as numeric values. [value_coercion.py:ValueCoercion._quantity_from_scalar] [value_resolution.py:get_period_value]
- A single-element period vector resolves without a `period_idx`; a longer vector defaults to period zero unless `default_allowed` is false, and an out-of-range index raises for vectors with more than one element. [value_resolution.py:_resolve_period_values]
- A dimensionless quantity is converted normally when the requested unit is dimensionless-compatible (fraction to %); only when conversion raises does it adopt the requested unit with its magnitude unchanged. An offset temperature asked for in a delta unit converts as a difference; a temperature difference asked for in an offset unit (`delta_degC` to `degC`) raises, as `Value.to` does. A period-valued `to_dict` writes a missing (NaN) period value as `null`, as a scalar one is. [value_coercion.py:ValueCoercion._coerce_quantity_to_unit] [value.py:Value.to_dict]
- A `Value` never writes its magnitudes in place: stored arrays are read-only, so copies share a quantity (`Value(value)`, `deepcopy`, `to` the same unit), and assignment replaces the quantity. Unpickling keeps them read-only at any pickle protocol. [value_coercion.py:frozen_magnitudes]
- Empty value sequences are rejected. [value_coercion.py:ValueCoercion._coerce_magnitude_array]
- Temperature differences are compared after rounding to six more decimal places than the domain tolerance `tol`, and a gap counts only when it exceeds `tol`. [problem_table_intervals.py:_temperature_gap_exceeds_tolerance]
- The canonical grid is finite values only, rounded to the tolerance decimals, in descending order. [problem_table_intervals.py:canonical_temperature_values]
- Table rows run from the hottest to the coldest temperature; the interval width in row `i` is `T[i-1] - T[i]` and the hottest row has width zero. [problem_table_intervals.py:TemperatureIntervalEngine._refresh_interval_widths]
- Rows inserted above the hottest or below the coldest row copy the interpolated columns of the neighbouring row and zero all other columns (NaN stays NaN). [problem_table_intervals.py:TemperatureIntervalEngine._build_top_or_bottom_block]
- Rows inserted between two rows linearly interpolate the `INTERPOLATION_KEYS` columns by temperature; a NaN in the lower row leaves the column NaN; non-interpolated columns copy the lower row. [problem_table_intervals.py:TemperatureIntervalEngine._interpolate_heat_columns]
- `None` or empty period weights mean equal weights and one weight applies to all periods; otherwise every period needs exactly one weight (partial lists, excess values and unknown ids in a mapping raise). Weights must be finite and non-negative and sum to a positive value. [stream_value_state.py:resolve_period_weights]
- Stream values do not accept `period_ids`; they are read in the problem's period order. [stream_value_state.py:coerce_to_value]
- Multiperiod values must share one period count. [stream_value_state.py:validate_num_periods]
- Linearisation keeps every given point within `linearisation_tolerance` in temperature of the kept chords, at the same heat, whatever the duty (the distance was measured in the heat-temperature plane, so at a few kW it was no temperature tolerance). A refinement that would move the heat coordinates past each other or out of the profile is dropped and the simplified points stand (review finding 16). [stream_linearisation.py:_rdp] [stream_linearisation.py:_refine_pw_points_for_heating_or_cooling]
- Period profiles align on the union of their cumulative duty fractions, and fractions within 1e-9 count as one breakpoint, so rounding cannot create a zero-duty segment; each profile's end points stay exact. [stream_linearisation.py:align_temperature_heat_profiles]
- Piecewise breakpoints use Ramer-Douglas-Peucker, refined by SLSQP for hot or cold integrity when more than ten points remain, with plain RDP as the fallback when the refinement fails. [stream_linearisation.py:get_piecewise_data_points]

## Side Effects
- Importing `value.py` creates a Pint `UnitRegistry`, defines `USD` and `NZD`, installs the unit-text grammar check as a preprocessor and sets it as the application registry. [value.py:ureg]
- `fluids.py` imports `CoolProp` lazily, and `critical_point` and `coolprop_fluid_spelling` cache results with `functools.cache`. [fluids.py:build_coolprop_abstract_state] [fluids.py:critical_point] [fluids.py:coolprop_fluid_spelling]
- `Stream` validates `fluid_name` by constructing a CoolProp state. [stream.py:Stream._normalise_fluid_name]
- `StreamCollection.add` appends `_n` to the stream's name and key on a key collision (unless `prevent_overwrite=False`), applies the collection's period context to the stream and may widen the collection's context to match a multiperiod stream, and `remove`, `get_stream_by_name` and similar methods emit `warnings.warn` for missing names. [stream_collection.py:StreamCollection.add]
- `StreamCollection` caches numeric views and, for value-attribute sort keys, the sort order, keyed on stream revision counters; callable or metadata sort keys are re-sorted each time. [stream_collection.py:StreamCollection.numeric_view]
- `Zone.import_hot_and_cold_streams_from_sub_zones` keeps the streams placed on the zone itself and adds every subzone's streams (after importing the subzone's own subzones), keyed `<subzone name>.<stream name>`; a key already taken gets a numeric suffix (and the stream the same suffix on its name). Hot and cold keys are tracked separately. The key uses the name the stream had when the zone first imported it, so repeating the import gives the same streams, keys and names. [zone.py:Zone.import_hot_and_cold_streams_from_sub_zones]
- `Zone.dt_cont_multiplier` assignment cascades to every subzone not locked with `lock_dt_cont_multiplier`, sets the multiplier on their streams, and clears the targets of each zone it reaches. [zone.py:Zone.dt_cont_multiplier]
- `Configuration.update_values` mutates the flat values and rebuilds the groups; it raises `KeyError` for unknown keys and does not revalidate values, so callers validate first (for example `validate_internal_configuration_options`). [configuration.py:Configuration.update_values]
- `progress.py` holds context variables for the reporter and scope, and checks `os.getpid()` so forked workers do not report. [progress.py:_REPORTER] [progress.py:_Reporter]
- `ProblemTable` methods such as `round`, `update_row` and `update` mutate the table in place; `update` on a different temperature grid inserts rows, so the row count can change. [problem_table.py:ProblemTable]
- Module-level flags `ACTIVATE_TIMING` and `LOG_TIMING` are defined in `configuration.py`. [configuration.py:ACTIVATE_TIMING]
- `resolution.py` imports `Value` from the parent `value` module at load. [value_resolution.py]
- `insert_temperature_intervals` replaces `table.data` on the table passed in. [problem_table_intervals.py:insert_temperature_intervals]
- Imports `scipy.optimize` at module load. [stream_linearisation.py]

## Verification
- Run: `uv run --no-sync pytest tests/domain`
