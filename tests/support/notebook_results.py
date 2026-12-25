"""What each packaged notebook must produce, and when a result is empty."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import pandas as pd
import plotly.graph_objects as go


def by_period(outputs: Mapping[str, Any], figure: str) -> dict[str, float | None]:
    """Read one figure per period: the first target row that has it."""
    return {
        period_id: next(
            (
                float(getattr(row, figure))
                for row in output.targets
                if getattr(row, figure) is not None
            ),
            None,
        )
        for period_id, output in outputs.items()
    }


def is_empty(value: Any) -> bool:
    """Whether a result holds nothing to read.

    Zero counts as empty, and so does a collection with any empty item: a
    period with no work must not hide behind one that has some.
    """
    if value is None:
        return True
    if isinstance(value, Real):
        return math.isnan(value) or value == 0
    if isinstance(value, pd.DataFrame):
        return value.empty or bool(value.isna().all(axis=None))
    if isinstance(value, go.Figure):
        return not any(
            getattr(trace, "x", None) is not None and len(trace.x) > 0
            for trace in value.data
        )
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return not value or any(is_empty(item) for item in value)
    if isinstance(value, str):
        return not value
    raise TypeError(
        f"A {type(value).__name__} never looks empty; name the figure to read from it."
    )


# Expressions read in the notebook's own names once it has run. Name the
# figures the notebook exists to show, not only that a call returned.
NOTEBOOK_RESULTS: dict[str, tuple[str, ...]] = {
    "01_first_solve_and_core_curves.ipynb": (
        "by_period({'0': target}, 'Qr')",
        "summary",
        "len(metrics)",
        "[composite, shifted, balanced, grand, real_grand]",
    ),
    "02_focused_direct_and_total_site.ipynb": (
        "direct.heat_recovery_target",
        "recovery_dt_min.dt_min.value",
        "indirect.heat_recovery_target",
        "total_site.heat_recovery_target",
        "[total_site_profiles, site_utility_curve]",
    ),
    "03_multisegment_streams.ipynb": (
        "target.heat_recovery_target",
        "segment_table",
        "composite",
    ),
    "04_workspace_cases_and_scenarios.ipynb": (
        "case_comparison",
        "baseline_comparison",
        "len(batch_summaries.results)",
        "[t.heat_recovery_target for t in batch_results.results.values()]",
        "not batch_errors",
    ),
    "05_workspace_persistence.ipynb": (
        "summary",
        "case_input['streams'][0]['name']",
        "saved.stat().st_size",
        "validation.valid",
    ),
    "06_multiperiod_heat_integration.ipynb": (
        "by_period(direct_periods, 'Qr')",
        "by_period(site_periods, 'Qr')",
        "by_period(period_exergy, 'exergy_sources')",
        "{p: r.dt_min.value for p, r in mapped_recovery_dt_mins.items()}",
        "logical_heat_pump_loads",
        "combined",
    ),
    "07_area_cost_and_exergy.ipynb": (
        "area_cost.area",
        "area_cost.total_cost",
        "exergy.exergy_sources",
        "by_period(period_area_cost, 'area')",
        "by_period(period_exergy, 'exergy_sources')",
        "[exergy_curve, exergy_loads]",
    ),
    "08_carnot_heat_pump_and_refrigeration.ipynb": (
        "heat_pump.hpr_work",
        "refrigeration.hpr_work",
        "gateway_heat_pump.hpr_work",
        "load_kink_table",
        "fluid_screen_table",
        "fluid_sets",
        "placement_summary",
        "comparison",
        "[load_hp_plot, gcc_hp_plot, load_rfgn_plot, gcc_rfgn_plot, optimized_gcc]",
    ),
    "09_vapour_compression.ipynb": (
        "coolprop_target.hpr_work",
        "vc_refrigeration.hpr_work",
        "[p['electric_power'] for p in plain_performance_map['points']]",
        "tespy_target['status'] == 'feasible'",
    ),
    "10_multiperiod_heat_pumps.ipynb": (
        "carnot_heat_pump.hpr_work",
        "carnot_refrigeration.hpr_work",
        # Heat from the MVR stages: a target can leave the ones it is given idle.
        "[s.process_heat for s in mvr_heat_pump_stages if s.role == 'mvr']",
        # Off at turndown, where the heat is too small for the shared machine.
        "[r['work (kW)'] for r in period_table if r['period'] != 'turndown']",
    ),
    "11_process_mvr_and_cascade.ipynb": (
        "compressor_work",
        "{p: len(stages) for p, stages in stage_results.items()}",
        "by_period(serial, 'Qr')",
        "serial_parallel_match",
        # Heat from the MVR stages: a target can leave the ones it is given idle.
        "[s.process_heat for s in cascade_stages if s.role == 'mvr']",
        # Each machine costs less than the one before it.
        "design_comparison['objective'].is_monotonic_decreasing",
    ),
    "12_cogeneration.ipynb": (
        "{model: target.work_target for model, target in models.items()}",
        "[target.power_value_change.value for target in models.values()]",
        "model_comparison",
    ),
    "13_multiperiod_cogeneration.ipynb": (
        "[by_period(r, 'work_target') for r in period_cogeneration_methods.values()]",
        "work_table",
        "weighted",
    ),
    "14_energy_transfer.ipynb": (
        "energy_transfer.heat_recovery_target",
        "by_period(period_transfers, 'Qr')",
        "transfer_summary",
        "comparison.loc['Change', 'Heat Recovery']",
        "diagram",
    ),
    "15_hen_synthesis_and_selection.ipynb": (
        "selected.total_annual_cost",
        "design.total_heat_recovery",
        "high_pressure_steam",
        "ranking",
        "grid.fig",
    ),
    "16_advanced_hen_methods.ipynb": (
        "record_table",
        "arrival_table",
        "pinch_design.selected_network.total_annual_cost",
        "with_milp.selected_network.total_annual_cost",
        "thermal.selected_network.total_annual_cost",
        "evolution.selected_network.total_annual_cost",
        "min_utility.total_hot_utility",
        "min_cost.selected_network.total_annual_cost",
    ),
    "17_multiperiod_hen_synthesis.ipynb": (
        "shared_network.total_annual_cost",
        # One period's network costs clearly more over the year here.
        "basis_costs['base period'] > 1.05 * basis_costs['median basis']",
        "margin['cost ($/y)']",
        "shared_grid.fig",
    ),
    "18_results_plots_reports_exports.ipynb": (
        "summary",
        "[path.stat().st_size for path in plot_paths]",
        "gallery.stat().st_size",
        "workbook.stat().st_size",
        "net_loads",
    ),
    "19_utility_placement_optimisation.ipynb": (
        "process_objective.value",
        # Evenly spaced levels, where the search starts, score 0.87 kW/K.
        "site_objective.value < 0.8",
        "process_retarget_comparison",
        "site_retarget_comparison",
        "baseline_unchanged",
        "[process_gcc, site_tsp]",
    ),
    "20_heat_pump_network_design.ipynb": (
        "target.hpr_work",
        "machine_record",
        "selected.total_annual_cost",
        "comparison",
        "rating",
        "air_draw",
    ),
    "21_organic_rankine_cycles.ipynb": (
        "[row['net power (kW)'] for row in orc_table]",
        # The second unit has a second temperature to work at.
        "orc_table[1]['net power (kW)'] > 1.1 * orc_table[0]['net power (kW)']",
        "[row['net power (kW)'] for row in period_table]",
        "[orc_gcc_plot, orc_load_plot]",
    ),
    "22_site_and_retrofit_network_design.ipynb": (
        "site_level_table",
        "level_count",
        "site_comparison",
        "retrofit_frontier",
        "upgraded_frontier",
        "heat_pump_targets",
        "designed_frontier",
    ),
}


def empty_results(name: str, namespace: Mapping[str, Any]) -> list[str]:
    """Return the declared results of a notebook that came back empty."""
    names = {**namespace, "by_period": by_period}
    return [
        result for result in NOTEBOOK_RESULTS[name] if is_empty(eval(result, names))
    ]
