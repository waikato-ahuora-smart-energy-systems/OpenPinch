# Streamlit dashboard

## Overview
Renders a solved zone as a Streamlit page: a sidebar of target metrics and utilities, graph cards and shifted and real problem tables that can be saved as Excel to a typed server-side path. It consumes graph data from `analysis.graphs.service`, figures from `presentation.graphs.plotly` and tables from `presentation.reporting`. Streamlit and openpyxl are optional dependencies.

## Interface
- `render_streamlit_dashboard` (`rendering.py`): renders the dashboard for a `Zone`; takes optional `graph_data`, `page_title`, `value_rounding`, `key` (a namespace for two dashboards on one page whose zones share an address; `PinchProblem.show_dashboard(key=...)` passes it) and `periods` (period id to its solved zone and graph data: a "Select period" box in the sidebar chooses the one shown, in place of the zone and graph data given; `PinchProblem.show_dashboard` passes it after only an all-periods run).
- `render_table_export` (`exports.py`): renders a path input and button that save a problem-table dataframe as an Excel file.
- `dashboard.css` (data): stylesheet injected into the page.
- The sidebar's "Select target" box lists every reportable target beneath the zone, ordered by the numbers in their names (O2 before O10). [rendering.py:_natural_key]
- Private helpers: `_require_streamlit`, `_require_openpyxl` (`dependencies.py`) guard optional imports; `_DashboardGraphSet` (`state.py`) groups targets' graphs.
- Subdirectories: none.

## Invariants
- Only targets with `reportable` set are listed; a repeated target name gets the scope (or object id) appended so none is hidden. [rendering.py:_collect_targets]
- Metrics and the sidebar utility cards are shown in the zone's configured output units, converted from degC and kW; failure to convert falls back to the canonical unit; absent values show "n/a". Heat flows are whole numbers from 100 up and three significant figures below (0.75 MW, not "1 MW"). On a multiperiod case a utility's heat flow is shown in the target's period. [rendering.py:_display, _significant, _in_period] [rendering.py:render_streamlit_dashboard]
- Widget, chart and table keys come from the zone's address (prefixed by `key` when given), not its object identity, so a widget keeps its state across Streamlit's reruns of a script that builds the zone again. [rendering.py:render_streamlit_dashboard]
- Free text put into HTML is escaped. [rendering.py:render_streamlit_dashboard]
- The stylesheet is read from the package as UTF-8 beside `rendering.py`. [rendering.py:_dashboard_css]
- Exported Excel text cells are stored as plain strings, not formulas. [exports.py:render_table_export]
- A blank save path, or one that does not end in `.xlsx`, shows an error and writes nothing; an existing `.xlsx` at the path is replaced. [exports.py:render_table_export]

## Side Effects
- Calls Streamlit page configuration first (it must be the first Streamlit call in the script), markdown, sidebar and chart functions; imports Streamlit lazily, preferring an already loaded module. [rendering.py:render_streamlit_dashboard] [dependencies.py:_require_streamlit]
- Reads `dashboard.css` through `importlib.resources`. [rendering.py:_dashboard_css]
- The save button creates parent directories and writes the workbook to the user-typed path, defaulting to `results/<target>_shifted.xlsx` or `_real.xlsx`; an `OSError` is shown in the page. [exports.py:render_table_export]
- Imports openpyxl lazily. [dependencies.py:_require_openpyxl]

## Verification
- Run: `uv run --no-sync pytest tests/presentation/test_dashboard.py tests/presentation/test_dashboard_rerun.py` (the second runs Streamlit's headless `AppTest`, skipped where Streamlit is missing)
