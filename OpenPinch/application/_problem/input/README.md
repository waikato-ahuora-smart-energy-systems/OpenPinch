# Application Problem Input

## Overview
Turns a user-supplied problem definition (a `TargetInput`, a dict, or a file source) into a validated
`Zone` tree with process streams and utilities attached. `loading.py` normalises sources and swaps
state on a `PinchProblem`, `validation.py` and `semantics.py` produce errors and reports,
`canonicalization.py` normalises the zone tree, and `construction.py`, `segments.py` and `utilities.py`
build the domain objects. `PinchProblem` (`OpenPinch/application/problem.py`), `commands.py`,
`workspace.py`, `targeting.py`, `utility_placement.py`, `residual_utility.py` and `case_derivation.py`
import from here.

## Interface
- `prepare_problem` (`construction.py`): builds the master `Zone` hierarchy, streams and utilities from schemas.
- `_find_extreme_process_temperatures` (`construction.py`): returns `(hu_t_min, cu_t_max)`, the highest shifted cold-stream temperature and the lowest shifted hot-stream temperature, `(20, 20)` with no streams; imported by `utility_placement.py`.
- `canonical_problem_inputs` (`canonicalization.py`): deep-copied input dict with a normalised zone tree and rewritten stream zones.
- `rename_canonical_root` (`canonicalization.py`): renames the root of canonical inputs in place, with the stream zone paths that start at it.
- `_LoadedProblemSource`, `load_problem_source`, `prepare_in_memory_problem_source`, `normalize_problem_mapping` (`loading.py`): normalise a source into inputs plus validation context.
- `apply_loaded_source`, `rebuild_problem_state`, `replace_loaded_source`, `replace_problem_inputs` (`loading.py`): set or replace a problem's state; `replace_loaded_source` restores prior state on failure.
- `find_zone_tree_node` (`loading.py`): look up a zone-tree dict node by absolute or relative name.
- `validate_problem_inputs`, `validate_problem_semantics` (`validation.py`): raise `ValueError` on schema or semantic errors; warn on warnings.
- `build_validation_report`, `build_validation_context` (`validation.py`): non-raising `ValidationReport`, and per-record metadata for readable messages.
- `InputValidationWarning` (`validation.py`): `UserWarning` carrying the `ValidationIssue` list.
- Formatting helpers (`validation.py`): `collapse_union_errors`, `schema_issue_to_view`, `format_schema_validation_error`, `format_single_validation_error`, `path_from_loc`, `validation_record_label`, `lookup_record_context`, `describe_record`.
- `semantic_issues`, `segmented_record_issues` (`semantics.py`): semantic `ValidationIssue` lists for a whole input and for one nested record.
- `_get_hot_and_cold_utilities`, `_set_utilities_for_zone_and_subzones` (`utilities.py`): build default and given utilities as stream collections; copy them to a zone and its subzones.
- `_create_segmented_process_stream`, `_create_segmented_utility_stream` (`segments.py`): build parent streams from nested `segments` or a cumulative-heat `profile`.
- Subdirectories: none.

## Invariants
- At least one stream is required (unless a `residual_basis` is given). [semantics.py:semantic_issues], [canonicalization.py:_validate_streams_passed_in]
- The root zone of the tree cannot be a Utility Zone. [canonicalization.py:_validate_zone_tree_structure]
- A zone's name has its dots written as dashes, with a `UserWarning` naming both, as a stream's zone label does when it is read (`adapters/io/records.py`): the names of a given zone tree and the project name that names the root. A problem named `Plant v1.2` has the root zone `Plant v1-2`, so its own JSON (`to_problem_json`) reads again; `project_name` itself is kept as given. A residual utility problem, prepared on its own path, names its zone the same way (`residual_utility.py:prepare_residual_problem`), and so does a `PROBLEM_TOP_ZONE_NAME` option and each zone named in a stream's zone path or a given zone tree, whatever the input form (a `TargetInput` included); two sibling zones whose names become one are refused (review finding 56). [canonicalization.py:_zone_label] [canonicalization.py:_get_validated_zone_info] [canonicalization.py:_build_zone_config] [canonicalization.py:_refuse_collision]
- `find_zone_tree_node` matches the root's whole name before it splits an address at "/", so a root named for a project with a slash in it takes a multiplier (review finding 56). [loading.py:find_zone_tree_node]
- Zone `dt_cont_multiplier` is finite and non-negative; a child inherits its parent's when unset. [canonicalization.py:_resolve_zone_dt_cont_multiplier]
- Multipliers are applied before streams are built, because each stream takes its zone's multiplier and default utilities are placed from shifted temperatures. [construction.py:prepare_problem]
- Streams are sorted by name before preparation; a stream without `dt_cont` takes `THERMAL_DT_CONT`. [construction.py:prepare_problem], [construction.py:_build_prepared_stream_collection]
- Validated temperatures are in degC; below -273.15 is an error. Temperatures are compared in canonical units. [semantics.py:_validate_above_absolute_zero], [construction.py:_validate_stream_temperatures]
- A non-segmented stream whose non-zero temperature span is below `THERMAL_DT_PHASE_CHANGE` has its target moved out to that span; its duty is unchanged, and an exactly isothermal stream is rejected. [construction.py:_widen_near_isothermal_target]
- Per-period arrays must have one entry per `PROBLEM_PERIOD_IDS` id. [semantics.py:_validate_period_lengths]
- A negative utility `dt_cont`, `heat_flow`, `maximum_heat_flow` or `price` is a warning, except a negative `price` on a `Cold` utility without `segments` or a `profile`. Such a price is a credit for steam raised for export, which a neighbour is taken to buy: the prepared utility keeps it (user, 2026-12-08). [semantics.py:_validate_utility_record_states]
- Supplied `heat_flow` must agree with `heat_capacity_flowrate` x |dT| to a relative 1e-4. [semantics.py:_validate_heat_capacity_flowrate_agreement]
- Segment temperatures chain end to start, keep one direction, and carry positive heat flow and HTC; profile cumulative heat increases strictly. [semantics.py:_validate_segmented_stream_states], [semantics.py:_validate_temperature_heat_profile_states]
- Supplied parent `t_supply`, `t_target` and `heat_flow` must match the nested profile. [segments.py:_validate_supplied_parent_aggregates]
- A default utility (HU, CU, then HU_1, CU_1, ...) is added unless an active, uncapped utility of that type reaches the process temperatures; a capped utility never replaces it. When an active, uncapped given utility of that type cannot reach and a default is added behind it, a `UserWarning` names the given utilities and the default. Default-utility streams are marked by identity. [utilities.py:_complete_utility_data], [utilities.py:_add_default_utilities], [utilities.py:_warn_defaults_behind_given], [utilities.py:_create_utilities_list]
- A stream's `active` flag reaches the prepared stream on every input form, and inactive streams do not place default utilities. [construction.py:_create_process_stream], [segments.py:_create_segmented_process_stream], [construction.py:_find_extreme_process_temperatures]
- Default utilities are placed for the largest zone multiplier. [construction.py:_largest_dt_cont_multiplier]
- A state replacement either completes or leaves all `_PROBLEM_STATE_FIELDS` as before. [loading.py:replace_loaded_source]
- Excel and CSV sources report records as sheet row `index + 3`. [validation.py:_build_record_context]

## Side Effects
- `load_problem_source` reads files or tuples of files through the adapters for non-in-memory sources. [loading.py:load_problem_source]
- `apply_loaded_source` and `replace_loaded_source` assign attributes on the parent `PinchProblem`. [loading.py:apply_loaded_source]
- `rebuild_problem_state` calls `problem._invalidate_analysis()`. [loading.py:rebuild_problem_state]
- `rebuild_problem_state` empties `_process_components`, moves any `process_components` records out of `_problem_data` and `_validated_data`, and rebuilds the components from them, so the live components are the only copy; `replace_problem_inputs` keeps the live components by replaying them on the rebuilt tree, and a failed rebuild or replay restores the prior state. [loading.py:rebuild_problem_state] [loading.py:_detach_process_components] [loading.py:replace_problem_inputs]
- Zone-tree normalisation rewrites `stream.zone` on the stream models it is given and may append process nodes to the tree. [canonicalization.py:_rewrite_stream_zones_from_tree]
- `validate_problem_semantics` emits `InputValidationWarning`. [validation.py:validate_problem_semantics]
- Prepared cold utilities are priced for rejection to ambient (only net heating and cooling are charged): the given cold utilities whose supply is not below `ENV_TEMPERATURE` in a period and is within `_NEAR_AMBIENT` (10 K) of the coldest one's target reject to ambient, and the cheapest of them, on its effective price (its price plus `COSTING_CARBON_PRICE` times its emission factor), whose price is not a credit (the coldest on a tie, or when every one is a credit) keeps its own price, the ambient price (with none above ambient, the warmest given one); when it is capped, or there is none, the default CU keeps its own price and that is the ambient price at the margin (with no default CU, the cheapest uncapped one near ambient, on its effective price, whose price is not a credit, if any); any other cold utility above ambient costs the ambient price, unless its own price is a credit (negative): that is an export, priced at its credit (a cold utility alone at its level exports all it raises; the site balance credits only dumps of raised steam, net of the level's use); one below ambient (refrigeration) costs its own price plus the ambient price times (1 + its price / `COSTING_HPR_ELE_PRICE`). A utility whose price does not change keeps its segment prices; a repriced segmented one takes the new price on every segment. The input schemas keep their prices, so `to_problem_json` is unchanged, and a repriced utility keeps its input price (`input_price`), which a residual case writes so it is not charged twice. Hot utilities keep their own price. The utility whose price is the ambient price is recorded per period (`ambient_sinks`), and every result's provenance names it under `AMBIENT_SINK` (`{period: {"utility", "price"}}`). A `UserWarning` says when no given cold utility is at or above `ENV_TEMPERATURE` and the warmest is assumed (only if another cold utility is priced against it), and when a capped sink leaves the default CU to set the price at the margin [utilities.py:_price_rejection_at_ambient, ambient_sinks] [../targeting/provenance.py:make_provenance]. A cold utility priced at the ambient price is accounted at the ambient sink's emission factor, and refrigeration at its own factor plus the sink's times (1 + its price / `COSTING_HPR_ELE_PRICE`), in each period (`ACCOUNTED_EMISSION_FACTOR`), since its heat leaves through that sink.
- Utility completion mutates deep copies of the given utility schemas (target, `dt_cont`, price, HTC, `active`). [utilities.py:_complete_utility_data]
- A utility stream's `emission_factor` is its row's, converted to kg/kWh, or `COSTING_UTILITY_EMISSION_FACTOR` where the row gives none or an empty cell; default utilities take the default. A segmented or profiled utility and each of its segments carry it. A negative factor is accepted only on an export, a utility whose price is negative in every period (decision 5: the credit flows wherever the price does), and refused with `ValueError` on any other [utilities.py:_emission_factor, _refuse_a_credit_off_an_export] [segments.py:_create_segmented_utility_stream].
- A value union's schema errors (`ScalarOrVU`: the plain number, tagged `float` or `Number`'s `function-before[_not_boolean(), float]`, and the value-with-unit forms) are collapsed to the branch the raw value's shape matches, without the branch tag, both in the validation report and in the `ValueError` a failed load raises, so one bad value is one issue. [validation.py:collapse_union_errors, format_schema_validation_error, _union_branch]
- `_validate_config_data_completed` repairs the `Configuration` in place: `COSTING_ANNUAL_OP_TIME` 0 (or not a number) to 8760, `POWER_TURB_P_IN` above 220 (with turbine work on) to 200, `THERMAL_DT_PHASE_CHANGE` at or below 0 to 0.01, a negative `THERMAL_DT_CONT` to 0; each repair raises a `UserWarning` naming the option, its value and the value taken. The input options keep the value given. [canonicalization.py:_validate_config_data_completed]

## Verification
- Run: `uv run --no-sync pytest tests/application/test_problem_validation.py tests/application/test_input_contract_fixes.py tests/application/test_input_audit_regressions.py`
- There is no `tests/application/_problem` directory; these files are the nearest focused tests. Broader: `uv run --no-sync pytest tests/application`.
