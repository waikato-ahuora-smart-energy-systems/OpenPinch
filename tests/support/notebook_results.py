"""What each packaged notebook must produce, and when a result is empty."""

from __future__ import annotations

import math
import re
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
        # This site gives its surplus to cooling water, at ambient temperature,
        # so it has no exergy source.
        "by_period(period_exergy, 'exergy_sinks')",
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
        # Evenly spaced levels, where the search starts, score 1.109 kW/K.
        "site_objective.value < 1.05",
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
        "orc_table['net power (kW)'].tolist()",
        # The second unit has a second temperature to work at.
        "bool(orc_table['net power (kW)'][1] > 1.1 * orc_table['net power (kW)'][0])",
        "period_table['net power (kW)'].tolist()",
        "[orc_gcc_plot, orc_load_plot]",
    ),
    "22_site_and_retrofit_network_design.ipynb": (
        "site_level_table",
        "level_count",
        "site_comparison",
        # The network read from the ranking is the design on the given levels.
        "[round(design['total_annual_cost'], 2) for design in level_sweep"
        " if design['levels'] == 'given']"
        " == [round(given_network.total_annual_cost, 2)]",
        "retrofit_frontier",
        "upgraded_frontier",
        "heat_pump_targets",
        "designed_frontier",
    ),
    "23_prices_objectives_and_carbon.ipynb": (
        "objective_table",
        # Least work, running cost and yearly cost each choose their own size.
        "len(set(objective_table['heat delivered (kW)'])) == 3",
        "budget_table",
        "power_price_table",
        # A carbon price must change the machine, not only its bill.
        "bool(carbon_table['heat delivered (kW)'].iloc[-1]"
        " > 1.5 * carbon_table['heat delivered (kW)'].iloc[0])",
        "power_value_table['turbine ($/y)'].tolist()",
        "power_value_table['ORC power (kW)'].tolist()",
    ),
    "24_your_own_data.ipynb": (
        # The draft's mistakes come out in two checks, one in each.
        "[len(found) for found in checks.values()] == [1, 1, 0]",
        "loaded_streams",
        # The workbook and the CSV files are one case.
        "csv_target.hot_utility_target == workbook_target.hot_utility_target",
        "steam_main_table",
        "area_cost_table",
    ),
    "25_heat_pumps_on_real_networks.ipynb": (
        "dairy_table",
        # The refrigerator saves more than keeping milk from the wash water costs.
        "bool(dairy_table['yearly cost ($)'].iloc[2]"
        " < dairy_table['yearly cost ($)'].iloc[0])",
        "cooled.selected_network.heat_pumps[0].work",
        "period_duties",
        "year_table",
        "site_design.selected_network.heat_pumps[0].work",
        "site_table",
        # A dear unit of power buys a new match, a cheap one the heat pump.
        "retrofit_table['first step'].tolist() == ['new match', 'heat pump']",
        "as_piped_table",
    ),
}


def empty_results(name: str, namespace: Mapping[str, Any]) -> list[str]:
    """Return the declared results of a notebook that came back empty."""
    names = {**namespace, "by_period": by_period}
    return [
        result for result in NOTEBOOK_RESULTS[name] if is_empty(eval(result, names))
    ]


# Warnings a notebook means to show, by a phrase of each. Its text explains
# them; any other warning is one a reader has no help with.
EXPECTED_WARNINGS: dict[str, tuple[str, ...]] = {
    "08_carnot_heat_pump_and_refrigeration.ipynb": (
        "No cooling water or air is at or above ENV_TEMPERATURE",
        "to the process's limit",
        "of cooling asked for",
    ),
    "12_cogeneration.ipynb": ("is outside its range",),
    "13_multiperiod_cogeneration.ipynb": (
        "is outside its range",
        "predicts an isentropic efficiency of",
    ),
    "19_utility_placement_optimisation.ipynb": (
        "is hot enough for the placed level hot_iso_1",
    ),
    "20_heat_pump_network_design.ipynb": (
        "stopped at its 50 evaluation budget",
        "to the process's limit",
    ),
    "22_site_and_retrofit_network_design.ipynb": (
        "held the utility levels at their targets",
        "retrofit candidate solves failed",
    ),
    "24_your_own_data.ipynb": ("are not recognised and were ignored",),
    "25_heat_pumps_on_real_networks.ipynb": (
        "Pinch design found no network without the HENS_FORBIDDEN_MATCHES",
        "of cooling asked for",
    ),
}


def unexplained_warnings(name: str, messages: list[str]) -> list[str]:
    """Return the warnings a notebook raised that its text does not explain."""
    expected = EXPECTED_WARNINGS.get(name, ())
    return [
        message
        for message in dict.fromkeys(messages)
        if not any(phrase in message for phrase in expected)
    ]


def is_raw_output(value: Any) -> bool:
    """Whether a shown value is an object's dump, not something to read."""
    if isinstance(value, (str, pd.DataFrame, go.Figure)):
        return False
    if hasattr(value, "_ipython_display_"):
        return False
    return len(repr(value)) > 400


# Figures a notebook's text quotes, each with the expression it comes from and
# a relative tolerance: a limited search can end differently on another system.
NOTEBOOK_FIGURES: dict[str, tuple[tuple[str, str, float], ...]] = {
    "01_first_solve_and_core_curves.ipynb": (
        ("5,150 kW", "by_period({'0': target}, 'Qr')['0']", 0.001),
        ("750 kW", "by_period({'0': target}, 'Qh')['0']", 0.001),
        ("1,000 kW", "by_period({'0': target}, 'Qc')['0']", 0.001),
    ),
    "02_focused_direct_and_total_site.ipynb": (
        (
            "59.2 MW",
            "scope_table.loc['each zone alone', 'heat recovery (kW)'] / 1000",
            0.002,
        ),
        (
            "91.5 MW",
            "scope_table.loc['zones sharing utilities', 'heat recovery (kW)'] / 1000",
            0.002,
        ),
        (
            "116.1 MW",
            "scope_table.loc['any stream with any other', 'heat recovery (kW)'] / 1000",
            0.002,
        ),
        ("14.1 MW", "direct.heat_recovery_target / 1000", 0.005),
        ("58.3 K", "recovery_dt_min.dt_min.value", 0.002),
    ),
    "03_multisegment_streams.ipynb": (
        ("15 kW", "target.hot_utility_target", 0.001),
        ("115 kW", "target.heat_recovery_target", 0.001),
        ("130 kW", "averaged.heat_recovery_target", 0.001),
    ),
    "04_workspace_cases_and_scenarios.ipynb": (
        ("100 kW", "case_comparison.loc['Change', 'Heat Recovery']", 0.001),
        ("650 kW", "case_comparison.loc['tight_dt', 'Hot Utility Target']", 0.001),
        ("200 kW", "tighter_comparison.loc['Change', 'Heat Recovery']", 0.001),
    ),
    "05_workspace_persistence.ipynb": (
        ("5,150 kW", "round_trip['restored recovery (kW)']", 0.001),
    ),
    "06_multiperiod_heat_integration.ipynb": (
        ("450 kW", "by_period(direct_periods, 'Qh')['base']", 0.001),
        ("360 kW", "by_period(direct_periods, 'Qh')['turndown']", 0.001),
        ("70 K", "mapped_recovery_dt_mins['turndown'].dt_min.value", 0.005),
    ),
    "07_area_cost_and_exergy.ipynb": (
        ("554 m2", "area_cost.area", 0.005),
        ("$1.07 million", "area_cost.capital_cost / 1e6", 0.005),
        ("796 m2", "approach_table['area (m2)'][0]", 0.005),
        ("$370,000/y", "area_cost.total_cost", 0.005),
        ("$328,000/y", "approach_table['total annual cost ($/y)'][0]", 0.005),
        ("250 kW", "exergy.exergy_sources", 0.005),
    ),
    "08_carnot_heat_pump_and_refrigeration.ipynb": (
        (
            "187.5 kW",
            "750 - screen_table.loc['basic pinch, heat pump', 'heating (kW)']",
            0.01,
        ),
        ("23.3 kW", "heat_pump.hpr_work", 0.02),
        ("$269,750/y", "screen_table.loc['basic pinch', 'bill ($/y)']", 0.001),
        (
            "$228,700/y",
            "screen_table.loc['basic pinch, heat pump', 'bill ($/y)']",
            0.01,
        ),
        ("86 kW", "refrigeration.hpr_work", 0.02),
        (
            "$1,014,000/y",
            "screen_table.loc['chocolate factory, refrigerator', 'bill ($/y)']",
            0.01,
        ),
    ),
    "09_vapour_compression.ipynb": (
        ("$269,750/y", "cost_table['no machine ($/y)'][0]", 0.001),
        ("$246,500/y", "cost_table['with machine ($/y)'][0]", 0.02),
        ("18.9 kW", "coolprop_target.hpr_work", 0.03),
        ("$1,029,000/y", "cost_table['with machine ($/y)'][1]", 0.03),
    ),
    "10_multiperiod_heat_pumps.ipynb": (
        ("229 kW", "work_table.loc['water heat pump with MVR (kW)', 'base']", 0.05),
        ("214 kW", "work_table.loc['water heat pump with MVR (kW)', 'peak']", 0.05),
        ("468 kW", "period_table[1]['heat still from steam (kW)']", 0.05),
        ("1,026 kW", "period_table[2]['heat still from steam (kW)']", 0.05),
        ("139 kW", "work_table.loc['Carnot refrigerator (kW)', 'turndown']", 0.05),
        ("279 kW", "work_table.loc['Carnot refrigerator (kW)', 'peak']", 0.05),
    ),
    "11_process_mvr_and_cascade.ipynb": (
        ("20 kW", "without_mvr.hot_utility_target - target.hot_utility_target", 0.001),
        ("52.2 kW", "compressor_work", 0.01),
        ("241 kW", "single.hpr_work", 0.03),
        ("229 kW", "cascade.hpr_work", 0.03),
        ("202 kW", "three_levels.hpr_work", 0.03),
    ),
    "12_cogeneration.ipynb": (
        ("180 MW", "base.hot_utility_target / 1000", 0.005),
        ("14.0 MW", "default.work_target / 1000", 0.005),
        ("$8.1 million/y", "default.power_value_change.value / 1e6", 0.01),
        ("13.2 MW", "models['Sun-Smith'].work_target / 1000", 0.005),
        ("16.0 MW", "models['Varbanov large'].work_target / 1000", 0.005),
    ),
    "13_multiperiod_cogeneration.ipynb": (
        ("13,984 kW", "work_table.loc['default', 'base']", 0.005),
        ("7,929 kW", "work_table.loc['default', 'turndown']", 0.005),
    ),
    "14_energy_transfer.ipynb": (
        ("55.4 MW", "zone_table['needs (kW)'][1] / 1000", 0.002),
        ("39.4 MW", "zone_table['rejects (kW)'][2] / 1000", 0.002),
        ("5,072 kW", "-comparison.loc['Change', 'Heat Recovery']", 0.001),
        ("116.1 MW", "comparison.loc['Base case', 'Heat Recovery'] / 1000", 0.001),
    ),
    "15_hen_synthesis_and_selection.ipynb": (
        ("$154,436/y", "ranking['total_annual_cost'][0]", 0.005),
        ("$154,854/y", "ranking['total_annual_cost'][1]", 0.005),
        ("$70,459/y", "ranking['utility_cost'][1]", 0.02),
    ),
    "16_advanced_hen_methods.ipynb": (
        ("$156,756/y", "pinch_design.selected_network.total_annual_cost", 0.005),
        ("$154,436/y", "evolution.selected_network.total_annual_cost", 0.005),
        ("$159,039/y", "min_cost.selected_network.total_annual_cost", 0.005),
        ("$191,644/y", "min_utility.selected_network.total_annual_cost", 0.01),
    ),
    "17_multiperiod_hen_synthesis.ipynb": (
        ("518 kW", "period_table['hot utility (kW)'][0]", 0.02),
        ("774 kW", "period_table['hot utility (kW)'][1]", 0.02),
        ("$191,487/y", "basis_costs['base period']", 0.02),
        ("$168,967/y", "basis_costs['median basis']", 0.01),
        ("$170,616/y", "margin['cost ($/y)']", 0.01),
    ),
    "18_results_plots_reports_exports.ipynb": (
        ("750 kW", "cached_results.targets[0].Qh", 0.001),
        ("1,000 kW", "cached_results.targets[0].Qc", 0.001),
        ("$32.50/h", "utility_bill['per hour ($/h)']", 0.001),
        ("$260,000/y", "utility_bill['per year ($/y)']", 0.001),
    ),
    "19_utility_placement_optimisation.ipynb": (
        (
            "605 kW",
            "level_table.set_index(['placed for', 'utility']).loc[('site', 'hot_iso_3'), 'retargeted_duty_kW']",
            0.05,
        ),
        ("0.993 kW/K", "site_objective.value", 0.05),
    ),
    "20_heat_pump_network_design.ipynb": (
        ("$711,944/y", "selected.total_annual_cost", 0.02),
        (
            "$952,798/y",
            "ranking.loc[ranking['heat_pump'].isna(), 'total_annual_cost'].min()",
            0.01,
        ),
        ("$747,775/y", "fixed.selected_network.total_annual_cost", 0.02),
        ("$335,565/y", "air_network.total_annual_cost", 0.02),
        ("475 kW", "air_draw['end (kW)']", 0.03),
    ),
    "21_organic_rankine_cycles.ipynb": (
        ("2,845 kW", "carnot.orc_net_power", 0.01),
        ("3,294 kW", "carnot_two.orc_net_power", 0.01),
        ("4,817 kW", "simulated.orc_net_power", 0.02),
        ("$2.08 million/y", "-period_table['annual cost change ($/y)'][3] / 1e6", 0.01),
    ),
    "22_site_and_retrofit_network_design.ipynb": (
        ("172.7 kW", "placed.total_cold_utility", 0.01),
        ("$51,184/y", "given_network.total_annual_cost", 0.03),
        ("12,805 kW", "retrofit_frontier['hot_utility_kW'][1]", 0.01),
        ("$1.28 million/y", "retrofit_frontier['net_annual_benefit'][1] / 1e6", 0.02),
        ("$1.98 million/y", "retrofit_frontier['net_annual_benefit'][3] / 1e6", 0.02),
        ("$2.16 million/y", "upgraded_frontier['net_annual_benefit'][3] / 1e6", 0.03),
        ("$2.84 million/y", "heat_pump_gaps['network_gap'] / 1e6", 0.02),
    ),
    "23_prices_objectives_and_carbon.ipynb": (
        (
            "$269,750/y",
            "no_heat_pump_bill",
            0.001,
        ),
        (
            "$281,600/y",
            "objective_table.loc['least_work', 'bill + capital ($/y)']",
            0.02,
        ),
        (
            "$200,000/y",
            "objective_table.loc['operating_cost', 'bill ($/y)']",
            0.02,
        ),
        (
            "$552,700",
            "objective_table.loc['operating_cost', 'capital ($)']",
            0.03,
        ),
        (
            "$240,800/y",
            "objective_table.loc['total_annualised_cost', 'bill + capital ($/y)']",
            0.01,
        ),
        (
            "300 kW",
            "objective_table.loc['total_annualised_cost', 'heat delivered (kW)']",
            0.03,
        ),
        (
            "45 kW",
            "objective_table.loc['total_annualised_cost', 'power (kW)']",
            0.03,
        ),
        (
            "150 kW",
            "budget_table.loc['$200,000 budget', 'heat delivered (kW)']",
            0.05,
        ),
        (
            "600 kW",
            "power_price_table.loc[60, 'heat delivered (kW)']",
            0.05,
        ),
        (
            "135 kW",
            "power_price_table.loc[200, 'heat delivered (kW)']",
            0.05,
        ),
        (
            "613 kW",
            "carbon_table.loc[100.0, 'heat delivered (kW)']",
            0.05,
        ),
        (
            "1,369 t/y",
            "carbon_table.loc[100.0, 'CO2 without (t/y)']",
            0.01,
        ),
        (
            "859 t/y",
            "carbon_table.loc[50.0, 'CO2 with (t/y)']",
            0.03,
        ),
        (
            "397 t/y",
            "carbon_table.loc[100.0, 'CO2 with (t/y)']",
            0.1,
        ),
        (
            "$30/MWh",
            "break_even['turbine ($/MWh)']",
            0.02,
        ),
        (
            "$24/MWh",
            "break_even['ORC ($/MWh)']",
            0.03,
        ),
    ),
    "24_your_own_data.ipynb": (
        ("1,100 kW", "steam_main_table.loc['buys only', 'LP steam (kW)']", 0.005),
        ("400 kW", "steam_main_table.loc['buys and takes', 'LP steam (kW)']", 0.005),
        ("$37.0/h", "steam_main_table.loc['buys only', 'bill ($/h)']", 0.005),
        ("$13.2/h", "steam_main_table.loc['buys and takes', 'bill ($/h)']", 0.005),
        (
            "300 kW",
            "steam_main_table.loc['buys at most 100 kW', 'HP steam (kW)']",
            0.005,
        ),
        ("$17.7/h", "steam_main_table.loc['buys at most 100 kW', 'bill ($/h)']", 0.005),
        ("51 m2", "area_cost_table.loc['alloy', 'area (m2)']", 0.02),
        ("$163,000", "area_cost_table.loc['default', 'capital ($)']", 0.005),
        ("$435,000", "area_cost_table.loc['alloy', 'capital ($)']", 0.005),
    ),
    "25_heat_pumps_on_real_networks.ipynb": (
        ("$473,000/y", "dairy_table['yearly cost ($)'].iloc[0]", 0.01),
        ("$739,000/y", "dairy_table['yearly cost ($)'].iloc[1]", 0.01),
        ("$318,000/y", "dairy_table['yearly cost ($)'].iloc[2]", 0.02),
        ("576 kW", "cooled.selected_network.heat_pumps[0].evaporator_duty", 0.03),
        ("420 kW", "period_duties['low rate (kW)'].max()", 0.03),
        ("$288,000/y", "year_table['yearly cost ($)'].iloc[1]", 0.02),
        ("$653,000/y", "year_table['yearly cost ($)'].iloc[0]", 0.01),
        ("68 kW", "site_table['compressor power (kW)'].iloc[1]", 0.03),
        ("$200,000/y", "site_table['yearly cost ($)'].iloc[0]", 0.02),
        ("$136,000/y", "site_table['yearly cost ($)'].iloc[1]", 0.02),
        ("$1.28 million/y", "retrofit_table.iloc[0, 3]", 0.03),
        ("$1.53 million/y", "retrofit_table.iloc[1, 3]", 0.03),
        ("2.8 years", "retrofit_table['payback (y)'].iloc[1]", 0.05),
    ),
}


def wrong_figures(
    figures: tuple[tuple[str, str, float], ...],
    text: str,
    namespace: Mapping[str, Any],
) -> list[str]:
    """Return the quoted figures the text lacks or the run does not give."""
    names = {**namespace, "by_period": by_period}
    wrong = []
    for quote, expression, tolerance in figures:
        quoted = float(re.sub(r"[^0-9.\-]", "", quote.split()[0]))
        found = float(eval(expression, names))
        if quote not in text:
            wrong.append(f"{quote}: not in the text")
        elif not math.isclose(quoted, found, rel_tol=tolerance):
            wrong.append(f"{quote}: the run gives {found:g}")
    return wrong
