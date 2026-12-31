# Application Problem Targeting

## Overview
Execution support for the `problem.target` accessor. `catalog.py` declares the named methods and
their capabilities, `dispatch.py` orders zone traversal, `execution.py` runs services on a prepared
zone tree and caches `TargetOutput`, `state.py` isolates each call on a copy and commits it on
success, and `provenance.py` fingerprints inputs and stamps targets so later calls can validate a
`base_target`. The accessors in `OpenPinch/application/_problem/accessors`, `problem.py`,
`workspace.py`, `case_derivation.py`, `hpr_selection.py`, `heat_recovery_dt_min.py` and
`hpr_load_kinks.py` use it.

## Interface
- `METHOD_CATALOG`, `AnalysisMethodSpec` (`catalog.py`): read-only map of `target.*` and `design.*` method names to scopes, prerequisites, period behaviour, dependencies and result adapter.
- `require_available`, `catalog_method_names`, `install_catalog_forwarders` (`catalog.py`): reject unavailable methods; list a surface's names; add `**kwargs` forwarders to a class.
- `run_targeting_for_zone_and_subzones` (`dispatch.py`): children first, then direct and indirect services by zone type.
- `answers_of_one_call`, `Answers`, `Batch`, `TARGET_FAILURES` (`batch.py`): what a call for many zones or periods could not answer: `Batch.attempt(service)` lets a zone whose heat pump, refrigerator or ORC target fails go without it, `Batch.settle()` raises where no zone has an answer, and `answers_of_one_call()` warns once when the call ends.
- `execute_targeting`, `execute_cogeneration_targeting`, `execute_exergy_targeting` (`execution.py`): run one target family and return the resulting target; `execute_targeting` returns `None` when a Total Site target has no heat to integrate in the period (the whole site shut down); any other missing target raises `RuntimeError`.
- `run_problem_targeting` (`execution.py`): run a whole tree and cache `problem._results`; `run_exergy_targeting_for_zone_and_subzones` walks a tree in post-order calling the exergy or cogeneration service on every zone, whatever its type, and caches nothing.
- `resolve_target_zone`, `walk_zone_tree`, `resolve_runtime_period_options`, `warn_of_unnamed_period`, `one_period_warning`, `build_execution_master_zone`, `scratch_child_targets` (`execution.py`): zone and period selection helpers.
- `process_component_work_for_zone`, `attach_process_component_work_targets` (`execution.py`): record attached component work on targets (`process_component_work_target`, not `work_target`) and charge its electricity once: only the work a target does not record already goes into its `utility_cost`, `machine_electricity_cost`, `utility_emissions` and, on an area target, `total_cost`; on a heat pump or refrigeration target also into `hpr_operating_cost`, `hpr_total_annualized_cost` and `hpr_emissions`, and into the same three in `hpr_details`: its own, a shared design's `period_outputs`, each at that period's work, and its year (`weighted_output`) at every period's work and weight, idle ones too, so the periods at their weights add up to the year. The objective, `hpr_work` and capital stay the machine's own. A `UserWarning` names the components when a total cost leaves out their compressors' capital.
- `AnalysisExecutionContext`, `PreparedPeriodState` (`state.py`): isolated invocation context and the per-period retained runtime graph.
- `snapshot_problem`, `prepared_period_state`, `commit_problem`, `invalidate_analysis`, `target_transaction` (`state.py`): copy, publish and clear problem state; decorator for accessor methods.
- `canonical_json`, `input_fingerprint`, `make_provenance`, `stamp_targets` (`provenance.py`): fingerprint inputs and stamp `AnalysisProvenance` on targets.
- `resolve_target_selection`, `resolve_hpr_residual_case`, `validate_base_target` (`provenance.py`): check `base_target` references.
- Subdirectories: none.

## Invariants
- `METHOD_CATALOG` is a `MappingProxyType`; Brayton heat pump and refrigeration are unavailable and raise `NotImplementedError`. [catalog.py:METHOD_CATALOG], [catalog.py:require_available]
- A zone or period whose target raises `HPRTargetingError` or `OrcTargetingError` keeps no such target, and the others keep theirs: one `UserWarning` names each with its reason. The error is raised, with its `zone` and `period_id`, only where nothing in the call has an answer. A call whose own zone failed while zones below it have an answer returns `None`. Any other exception goes through. [batch.py:Batch] [execution.py:execute_targeting]
- A target without a machine (`no_machine_reason`) is an answer: the same warning counts those of the call and gives each reason. Where a call names no period and the machine that the periods share has no load in the first, the target is that of the first period with one, and the warning says so; with `include_subzones` it is the first in which the zone asked for has a load, for every zone below it too. [batch.py:Answers] [execution.py:execute_targeting]
- Child zones are targeted before their parent; `base_target_type` is removed from child arguments. [dispatch.py:run_targeting_for_zone_and_subzones]
- A zone type outside the known set raises `ValueError`. [dispatch.py:run_targeting_for_zone_and_subzones]
- A process zone or unit operation with no child zones gets no indirect (Total Site) heat integration target, through the traversal or with `include_subzones=False`: it has nothing to integrate through utilities, and the focused indirect call refuses it. The traversal still passes such a zone to every indirect service it is given (a utility heat pump or refrigeration target is valid on one zone); the Total Site service itself returns it unchanged, while the utility heat pump and refrigeration services build their base Total Site target on it directly (`_indirect_heat_integration`): the zone is its own only part there, so the base holds the utilities of its Direct target and reports as for any zone. [dispatch.py:run_targeting_for_zone_and_subzones] [../../targeting.py:indirect_heat_integration_service]
- A target zone selector must match exactly one zone, tried in turn by full address, by address under the root (`<root>/<selector>`) and by name; the first rule with any match decides, so a process holding a zone of its own name is found by that name. [execution.py:resolve_target_zone]
- Indirect (total site) heat integration targets (`SA`, `II`) need subzones; indirect heat pump and refrigeration targets do not. [execution.py:_require_subzones_for_indirect_target]
- Ancestor targets and graphs are cleared before a non-energy-transfer run. [execution.py:execute_targeting]
- Without `include_subzones`, child targets are computed on scratch copies and restored. [execution.py:scratch_child_targets]
- Every `target_transaction` call runs on `snapshot_problem` and publishes only on success; published results keep only rows and graphs in the invocation's scope. [state.py:target_transaction]
- A frozen HPR residual basis only allows `direct_heat_integration`. [state.py:target_transaction]
- A target on a case with several periods that names none (`period_id`, or `period_idx` in `options`) answers for the first and gives one `UserWarning` with that period and its share of the year, at the caller's line. A machine shared by the periods (`HPR_` or `ORC_MULTIPERIOD_OPTIMIZATION_ENABLED`) does not warn; calls inside the package name the period [state.py:AnalysisExecutionContext.prepare] [execution.py:warn_of_unnamed_period].
- A `base_target` must be a local target of the same owner, input fingerprint, zone and period, with a single period: one this problem returned and still holds, also after a later one of its type, or else the zone's target of its type, or what that was computed from. A change of the case ends all of them. The refrigerant screen validates with `current_only`, which leaves out the earlier ones. A `DIRECT_` option of the call that differs from the base's own is a `ValueError`, since the base is used as it was made. Validation changes nothing; the target transaction of a call that builds on the base (cogeneration models, exergy, energy transfer) puts the problem's own copy of the base back as the zone's target on its isolated problem before it records the targets there, so one base serves several calls, is never stamped again, and a caller's edits to the returned base are not built on. Each transaction keeps that copy of the target it returns (`_retained_base_targets`, by provenance identity; cleared with the analysis), without its parent zone, which would hold a copy of the whole zone tree; the zone's own parent is set when it is put back (review finding 60). [provenance.py:retain_base_target] [provenance.py:restore_base_target] [state.py:target_transaction] [provenance.py:validate_base_target], [provenance.py:resolve_target_selection]
- Fingerprints are SHA-256 of canonical JSON with sorted keys and no NaN; unserialisable types raise `TypeError`. An input value the contract takes as not given (NaN, or a value object whose magnitude is NaN, as a blank table cell arrives) is fingerprinted as `None` (review finding 55). [provenance.py:canonical_json], [provenance.py:input_fingerprint], [provenance.py:_absent_as_none]
- A run keeps the results that stand on a base it finds unchanged (`Zone.add_target`), and the targets of the zones above its own when it repeats their period and base settings; a process or site target of other settings clears them. `UserWarning` names, once per run, the same period's results that went because their base changed. The results published are still those of the run's own zone. [execution.py:execute_targeting] [state.py:_warn_of_dropped_results] [state.py:target_transaction]
- Targets are stamped children and prerequisites first. [provenance.py:stamp_targets]
- Committed components keep their identity: existing handles are updated in place and re-pointed at the problem. [state.py:commit_problem]

## Side Effects
- Targeting mutates the zone tree's `targets` and `graphs` and sets `problem._results`. [execution.py:run_problem_targeting], [execution.py:execute_targeting]
- `build_execution_master_zone` may call `problem.load(...)`. [execution.py:build_execution_master_zone]
- `target_transaction` assigns the problem's master zone, components, results and last run spec, stores `_period_states[period_id]`, and imports `retain_hpr_target` lazily. [state.py:target_transaction]
- `invalidate_analysis` clears every zone's targets and graphs and the problem's cached result fields. [state.py:invalidate_analysis]
- `install_catalog_forwarders` sets attributes on a class. [catalog.py:install_catalog_forwarders]

## Verification
- Run: `uv run --no-sync pytest tests/application/test_analysis_lifecycle.py tests/application/test_analysis_contracts.py`
- There is no `tests/application/_problem` directory; these are the nearest focused tests. Broader: `uv run --no-sync pytest tests/application`.
