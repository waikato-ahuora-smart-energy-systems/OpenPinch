# Application Problem Periods

## Overview
Multi-period summary support for `PinchProblem`. It combines the cached per-period results
published by `target.all_periods.<method>()` (or utility placement) into all-period,
weighted-average, or combined summaries. It also records the last explicit targeting call so it
can be replayed per period on isolated zone copies; replay is not part of the summary path. Aggregation rules come from
`contracts.report_metrics` metric specifications. `OpenPinch/application/problem.py` imports the
module and its `_TargetRunSpec`.

## Interface
- `_TargetRunSpec` (`aggregation.py`): frozen record of surface, options, zone name and `include_subzones`.
- `record_target_run` (`aggregation.py`): store a deep-copied run spec on the problem.
- `target_run_spec_for_summary` (`aggregation.py`): the recorded spec; raises `RuntimeError` when none exists.
- `period_options_for_replay` (`aggregation.py`): spec options with one canonical `period_id` overlaid.
- `target_outputs_for_recorded_periods`, `target_output_for_recorded_period` (`aggregation.py`): replay the recorded surface for every period, or one.
- `period_weights_for_summary` (`aggregation.py`): weights of the given period ids, by identity.
- `summary_results` (`aggregation.py`): resolve `selected` results or cached all-period results into one `TargetOutput`.
- `combine_period_outputs`, `weighted_average_output`, `output_for_period_mode` (`aggregation.py`): concatenate, weight-average, or both.
- `WEIGHTED_AVERAGE_PERIOD_ID`, `SUMMARY_PERIOD_MODES` (`aggregation.py`): the `"weighted_average"` period id and the modes `selected`, `all`, `weighted_average`, `all_with_weighted_average`.
- Subdirectories: none.

## Invariants
- `periods` must be one of `SUMMARY_PERIOD_MODES`; `selected` returns a deep copy of the cached results. [aggregation.py:summary_results]
- Period outputs are ordered by the root zone's `period_ids`, not publication order. [aggregation.py:summary_results]
- Target rows are matched over the periods by scope, zone type, integration type, method and row type, with no duplicates. [aggregation.py:_aligned_target_groups]
- A period in which a zone's heat pump, refrigerator or ORC target failed when it was last run (`TargetOutput._unanswered`) is a gap, not a period without a machine: the zone's year is the weighted average of the periods that have an answer, and `periods_left_out` of its row names the others, with a `UserWarning`. It is the last all-periods call that counts: a period solved alone since then enters with the next one. Without any weight on those there is no weighted row. The period's other rows count. [aggregation.py:_is_unanswered] [aggregation.py:_gap_of]
- A heat pump, refrigeration or ORC row without a machine (`no_machine_reason`) is written as that machine standing idle where another period's row has one: the year buys the machine, and the row keeps the load the period was asked for (`hpr_selected_load`) and the utility capital it needs. A year objective per kW is that of the periods with a machine. An ORC that the periods share is on the row of an idle period with the year's costs, so that row is taken as it is. Where no period has one, the year's row gives each period's reason. [aggregation.py:_with_idle_machines]
- One rule for every filled row. A row that the period has of its own, without a machine, keeps all it holds. A row made from another target's (a heat pump's or an ORC's from the direct row, a Total Site's from its zone's `Process` row) holds only the area, unit, capital, turbine and exergy figures that the target's row of some period holds: the others are that target's own network's and turbine's. The order in which the periods are listed changes neither. [aggregation.py:_templates, _not_held_by]
- A period without a heat pump or refrigeration row gets a zero-load row built from its own base row: no work and no capital, its operating and total cost its base row's `utility_cost` over the hours the heat pump row was solved at (its provenance's `COSTING_ANNUAL_OP_TIME`, which a call may set; the root zone's, `annual_op_time`, for a row without provenance, and none counted by `weighted_average_output` where the hours are not given), and its emissions that row's `utility_emissions`. [aggregation.py:_fill_zero_load_hpr_rows]
- A period without some other row gets one: a missing Total Site (`Utility`) row is the same zone's `Process` row of that period when there is one (no subzone needed a utility, so the site's recovery is its subzones' together) [aggregation.py:_site_aggregate_row]; a missing ORC row is the period's own base row with its `orc_*` fields zero (no surplus for an ORC that period, but the process still heats and recovers) [aggregation.py:_no_orc_row, _idle_orc_row]; otherwise (a zone with no heat that period) a zero row copied from another period's: duties, costs and capital zero, ratios and pinch temperatures empty, labels kept. [aggregation.py:_fill_shutdown_rows]
- The weighted row's `total_cost` is the largest period `annualized_capital_cost` plus the weighted mean of each period's total less its annualised capital (its annual utility cost); a period without `annualized_capital_cost` raises `ValueError`. [aggregation.py:_year_total_cost]
- Each metric is aggregated by its `AggregationPolicy` (weighted mean, maximum, consensus, exclude); a metric with none of these and not listed as derived raises `ValueError`. [aggregation.py:_weighted_average_target]
- The degree of integration is the weighted mean of each period's degree times its `heat_recovery_limit` over the weighted limit (weighted recovery over weighted limit), so a period with no recovery counts. Ratios (degree of integration, ETE, COP, efficiencies) are ratios of weighted totals, falling back to the weighted mean when the totals are zero; `hpr_eta_he` is always a plain weighted mean. [aggregation.py:_ratio_of_totals] [aggregation.py:_weighted_average_target]
- The weighted row leaves pinch temperatures empty; `hpr_success` is true only if every run that reports it succeeded, and is `None` when no run reports it. [aggregation.py:_weighted_average_target]
- Partially missing fields cannot be aggregated. [aggregation.py:_weighted_report_value] The exergy fields and ETE are the exception: asked for in some periods only, the weighted row leaves them empty. [aggregation.py:_weighted_average_target] A period whose row holds no turbine figure at all, while another period's has work, is one without turbine work (a cogeneration call leaves them empty there): its work, value and CO2 change count as zero, and its efficiency is left out. [aggregation.py:_with_idle_turbines]
- Shared-design heat-pump machines take their own peak capital; otherwise the per-machine fields are cleared. [aggregation.py:_apply_peak_machine_capital]
- Per-period heat pump designs (every row's `hpr_shared_design` false) get a year objective, `hpr_weighted_objective`, summed on the rows' `hpr_objective_name` as a shared design's year is: under "total_annualised_cost" the row's own total annualised cost (weighted operation plus peak capital) without the process components' electricity, which the search never saw; under "payback" its peak capital over the year's saving, each period's its capital over its payback at its weight (`None` when the year saves nothing); under "operating_cost" and "least_work" each period's objective times its `hpr_selected_load`, at its weight, over the weighted load. A zero-load period counts at its weight with no saving and no duty. Shared designs keep their own. [aggregation.py:_per_period_year_objective]
- Values are converted to the first period's unit before aggregation. [aggregation.py:_collect_report_values]

## Side Effects
- `record_target_run` assigns `problem._last_target_run_spec` unless `_suspend_target_run_recording` is set. [aggregation.py:record_target_run]
- Replay re-runs targeting through `problem.target.<surface>`, replacing `problem._master_zone` with deep copies per period and restoring master zone, results, spec and recording flag in a `finally` block; replay leaves the per-period states and retained HPR digests it created on the problem. [aggregation.py:target_outputs_for_recorded_periods]
- `_ratio_of_totals` can emit a `UserWarning` for periods that lack the basis field. [aggregation.py:_ratio_of_totals]

## Verification
- Run: `uv run --no-sync pytest tests/application/test_multiperiod_summary.py tests/application/test_multiperiod_summary_properties.py`
