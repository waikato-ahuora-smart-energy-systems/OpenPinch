# Application Problem Output

## Overview
Shapes solved zone trees into serialisable results and report tables for `PinchProblem`.
`result_extraction.py` serialises targets, default utilities and graph data from a `Zone`;
`reporting.py` builds summary frames, typed report metrics, graph catalogues and cross-problem
comparisons from a `TargetOutput`. `OpenPinch/application/problem.py` is the consumer.
`comparison.py` holds `compare_results`, behind `PinchProblem.compare`. `design_view.py` holds `HeatExchangerNetworkDesignView`, the view the design accessor
(`../accessors/design.py`) returns from every synthesis method; `OpenPinch/application/commands.py`
also imports it.

## Interface
- `extract_results` (`result_extraction.py`): dict with `name`, `period_id`, `targets`, `utilities` and `graphs` for a zone tree, optionally for one period.
- `build_problem_summary_frame` (`reporting.py`): compact summary DataFrame, or the detailed workbook frame when `detailed=True`.
- `build_report_metrics` (`reporting.py`): `ReportMetric` list for every summary target row.
- `build_graph_availability` (`reporting.py`): flat `GraphAvailability` records from graph data.
- `build_problem_report` (`reporting.py`): `ProblemReport` from validation, optional results and graph data.
- `build_graph_data` (`reporting.py`): JSON-safe graph dict from results, or `None`.
- `locate_summary_row` (`reporting.py`): select one summary row by scope, zone type, integration type and target method.
- `compare_problem_summaries` (`reporting.py`): base, other and change rows for the headline metrics of two summary frames.
- `format_res` (`reporting.py`): one utility or value as text with two decimals (four significant figures below one) and a unit.
- `HeatExchangerNetworkDesignView` (`design_view.py`, in `__all__`): wraps one `HeatExchangerNetworkSynthesisResult`; `result`, `selected_network`, `top`, `ranking` (the first `n` ranked networks as a table: rank, method (the network's own, so a seed ranked among a method's networks keeps its label), multiplier (a freed heat pump network's call multiplier, `design_dt_cont_multiplier`, over the multiplier times share its fixed solve records), total annual cost and its parts (the exchangers' capital, all the machines' annualised capital, and the utilities'), utility emissions (t/y), units with duty, and the heat pump's machine, condenser duty, COP and free passes), `utility_emissions(rank=1)` (the CO2 a ranked network's utilities emit over the year, in t/y: each utility exchanger's duty at its utility's accounted emission factor, each period at its share of the year, plus each heat pump's work at `COSTING_ELE_EMISSION_FACTOR`, over `COSTING_ANNUAL_OP_TIME`; the design accessor gives the view each utility's per-period factors, and `analysis/heat_exchanger_networks/reporting/emissions.py:NetworkEmissions` computes them, as for the export and the grid view; a site network, one holding `site_utility_balance`, counts instead each level's import at its hot utility's factor and its dump at its cold utility's (`site/levels.py:level_utility` names them), as it is costed, so steam raised and reused or let down counts nothing), `network`, `grid`, `grid_layout`, `view` (with each network's emissions), `views`, `utility`, and the `total_heat_recovery`, `total_hot_utility`, `total_cold_utility`, `gross_hot_utility`, `gross_cold_utility` properties.
- `compare_results` (`comparison.py`): labelled results as one DataFrame, one row per label in order: a heat integration target's (`UtilitySummaryTarget`) hot and cold utility, recovery, utility cost and `utility_emissions`; an area target's as well, with its `units`, `area`, `total_annual_cost` and `capital_cost` (its `annualized_capital_cost`, never the installed $ of its own `capital_cost`); a cogeneration target's as well, with its turbines' `work`, `turbine_efficiency`, `power_value_change` and `power_emissions_change`; a heat pump target's as well, with its `summary()` values that are not lists and its `hpr_emissions`; an ORC target's as well, with its `orc_emissions_change`; a design view's total annual, capital and utility cost, `utility_emissions` (its selected network's, as its costs are), units, installed area, hot and cold utility (`total_hot_utility`, `total_cold_utility`) and `heat_recovery` (`total_heat_recovery`). A cell a result does not work out is empty. Any other result raises `TypeError`. Each standard column holds one unit, carried by every value as a `Value`: costs in $/y (a target's `utility_cost`, $/h, over its `COSTING_ANNUAL_OP_TIME`; review 2026-12-16 finding 25), hot and cold utility and recovery in kW, area in m^2, emissions in t/y; a missing value stays `None`.
- Subdirectories: none.

## Invariants
- Only targets with `reportable` set are serialised, and with a `period_id` only targets of that period. [result_extraction.py:_get_report]
- Subzone targets follow their parent's in a depth-first walk. [result_extraction.py:_get_report]
- `_get_utilities` returns a two-item list `[HU, CU]` found by the names `HU` and `CU`; either is `None` when absent. [result_extraction.py:_get_utilities]
- Optional summary columns (area, cost, exergy) appear only when at least one target has a value. [reporting.py:_optional_metrics]
- In `locate_summary_row` an omitted `integration_type` or `target_method` defaults to Process or Heat Exchange, and an omitted `scope` selects the shallowest matching scope. [reporting.py:locate_summary_row]
- Comparisons convert the other problem's values to the base row's unit; a dimension or type mismatch gives `None` in the change row. [reporting.py:compare_problem_summaries]
- Comparison scopes are matched below each problem's root name. [reporting.py:_matching_scope]
- Text columns of a comparison frame are kept as `object` so missing entries stay `None`. [reporting.py:_text_columns_as_objects]
- `build_problem_report` copies targets, so edits to the report do not change the results. [reporting.py:build_problem_report]
- A design view's ranks are one-based positive integers; booleans are rejected [design_view.py:HeatExchangerNetworkDesignView.network] [design_view.py:HeatExchangerNetworkDesignView.top].
- A design view's `total_heat_recovery`, `gross_hot_utility` and `gross_cold_utility` are the selected network's recovery, heater and cooler duties (kW); over several periods, their mean by each period's share of the year (`period_weights`, which the design accessor passes from the problem; equal shares when not given). `total_hot_utility` and `total_cold_utility` are the gross duties, except on a site network (one whose `source_metadata` holds `site_utility_balance`, as a `UtilitySystemBalance` or, reloaded from JSON, its dict), where they are the balance's per-period import and dump, weighted the same way; `view()` gives the same net and gross totals for one period. A ranking row and a `view()` ranking row come from one builder, `analysis/heat_exchanger_networks/reporting/accounts.py:ranking_entry`, and its cost parts add up to its total. [design_view.py:HeatExchangerNetworkDesignView._total_duty, _weighted, total_hot_utility]

## Side Effects
- `extract_results` reads the zone's graph data through `get_output_graph_data`. [result_extraction.py:extract_results]
- Otherwise none; frames and reports are built from copies of their inputs.

## Verification
- Run: `uv run --no-sync pytest tests/application/test_pinch_problem.py tests/application/test_summary_optional_columns.py tests/application/test_design_view_multiperiod_totals.py`
- There is no `tests/application/_problem` directory; these are the nearest focused tests. Broader: `uv run --no-sync pytest tests/application`.
