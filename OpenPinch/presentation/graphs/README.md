# Graph selection and rendering

## Overview
Turns the serialised graph data of a solved problem into Plotly figures and HTML files. `plotly.py` converts one graph mapping to a figure, `problem.py` holds the accessor behind `problem.plot` (inventory, selection, per-graph methods, HTML export), and `simple.py` has small debugging plots. Graph data comes from `analysis.graphs.service`; Plotly is an optional dependency.

## Interface
- `build_plotly_figure` (`plotly.py`): builds a figure from one graph mapping with a `segments` list of coloured line segments.
- `PlotAccessor` (`problem.py`): constructed with a problem and an optional heat-pump/refrigeration graph selector; the `PinchProblem` plot accessor wraps it. Methods:
  - `catalog`, `data`: graph inventory as a dataframe and as serialised graph sets.
  - `export`, `export_gallery`: write graphs as HTML files, the latter with an `index.html`.
  - One method per graph type, named in `PLOT_METHOD_GRAPH_TYPES` (for example `composite_curve`, `grand_composite_curve`, `net_load_profiles`, `energy_transfer_diagram`), each taking `zone_name`, `period_id`, `index`, `show` and `return_graph_data`; the heat-pump, refrigeration and ORC variants are listed there too, and the heat-pump and refrigeration methods (`grand_composite_curve_with_heat_pump`, `..._with_refrigeration`, the `net_load_profiles_with_*` pair) also take `target` [problem.py:PlotAccessor._plot_hpr].
- `PLOT_METHOD_GRAPH_TYPES`, `PlotlyJs` (`problem.py`): method name to `GraphType` map; the allowed `include_plotlyjs` values (`True`, `"cdn"`, `"directory"`).
- `graph_simple_cc_plot`, `plot_t_h_curve`, `plot_t_h_curve_with_piecewise_and_bounds` (`simple.py`): quick composite curve and T-H plots that call `show()`.
- Subdirectories: none.

## Invariants
- `zone_name` is tried in turn as a graph key, a target's name, a zone, a zone followed by `/<target type>`, and a target type alone. A zone is looked for as a target call looks for it, among all zones of the case: by address, by address under the root, then by a name that only one zone of the case's own has (`find_zones`); a name that several share raises `ValueError` with their addresses. A selector that finds nothing raises `KeyError` listing the zones. For an all-periods key `<key> [<period_id>]`, a selector ending in ` [<period_id>]` is matched by the rest within that period only, and the period id alone selects the period; the selected graphs' zone labels (gallery entries, file names) end in ` [<period_id>]`. [problem.py:PlotAccessor._matching_graph_sets] [problem.py:PlotAccessor._zone_addresses] [problem.py:_graph_key_period]
- `period_id` keeps the graphs of one period: the published run's, else, where that has none of the zone and graph type asked for, the last all-periods run's; a period without graphs raises `ValueError` naming the periods. [problem.py:PlotAccessor._runs_of_period]
- A figure's title is its graph's name, which holds the graph type, zone and target, and ends in ` [<period_id>]` when the case has several periods. The dashboard shows that name above the chart instead. [plotly.py:build_plotly_figure] [problem.py:PlotAccessor._named_by_period]
- A selection, plot or export, that finds no graph raises `ValueError` naming the graph types there are; an export then creates no directory. [problem.py:PlotAccessor._select_graphs]
- `graph_type` must be a `GraphType` (otherwise `TypeError`); no match raises `ValueError`, an out-of-range `index` raises `IndexError`, and a negative `index` counts from the end. [problem.py:PlotAccessor._select_graphs] [problem.py:PlotAccessor._select_graph]
- `show=True` with `return_graph_data=True` raises `ValueError`. [problem.py:PlotAccessor._plot_graph]
- The `plot` argument of the export methods must be a bound method of this problem's accessor. [problem.py:PlotAccessor._graph_type_for_method]
- When an all-periods run came last (the problem's `_last_run_all_periods`), or no target is selected, `data()` returns the all-periods graphs keyed `<key> [<period_id>]`; with none available it raises `RuntimeError`. [problem.py:PlotAccessor.data]
- Heat-pump and refrigeration plots need a selector supplied by the application layer. [problem.py:PlotAccessor._plot_hpr]
- `plotly.py` figure axis labels are fixed to kW and degC whatever the graph data's units (an exergetic graph, whose type starts with "Exergetic", is labelled "Exergy Flow / kW" and "Exergetic Temperature / K", in its hover text too); in `simple.py`, `plot_t_h_curve` and `plot_t_h_curve_with_piecewise_and_bounds` hard-code the same labels and `graph_simple_cc_plot` uses unit-less titles `Enthalpy` and `Temperature`; segment colours come from `LineColour`. [plotly.py:_apply_default_layout] [plotly.py:_SEGMENT_COLOURS]
- A legend entry shows once per series id. [plotly.py:_legend_details]
- Exported file stems are slugified from zone, graph type and position. [problem.py:_slugify]

## Side Effects
- Imports Plotly lazily; a missing install raises `ImportError` with an install message. [plotly.py:_require_plotly] [simple.py:_require_plotly]
- `export` and `export_gallery` create the output directory and write HTML (and a shared `plotly.min.js` for `"directory"`). [problem.py:PlotAccessor.export_gallery]
- `show=True` and the `simple.py` functions open a Plotly viewer. [problem.py:PlotAccessor._build_graph_figure] [simple.py:graph_simple_cc_plot]

## Verification
- Run: `uv run --no-sync pytest tests/presentation/test_plot_exports.py tests/presentation/test_simple_graphs.py tests/application/test_plot_selection.py`
