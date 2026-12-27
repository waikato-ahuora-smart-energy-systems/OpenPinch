"""A summary after an all-periods run shows that run.

After ``target.all_periods.<method>()``, ``summary_frame()``, ``metrics()``,
``report()`` and the ``report`` command said no target had been run and
told the user to run what they had just run; ``include_periods=True``
worked (review finding 61, G-DOCS/s21_followups.py).
"""

from __future__ import annotations

import pandas as pd
import pytest

from OpenPinch import PinchProblem


def _vu(value, unit):
    return {"value": value, "unit": unit}


def _case():
    def stream(name, supply, target, cp):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": _vu(supply, "degC"),
            "t_target": _vu(target, "degC"),
            "heat_flow": _vu(abs(supply - target) * cp, "kW"),
            "dt_cont": _vu(5, "delta_degC"),
            "htc": _vu(1, "kW/m^2/delta_degC"),
        }

    return {
        "streams": [
            stream("H1", 250, 40, 1.5),
            stream("H2", 200, 80, 2.5),
            stream("C1", 20, 180, 2.0),
            stream("C2", 140, 230, 3.0),
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": _vu(260, "degC"),
                "t_target": _vu(259, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(30, "$/MWh"),
                "htc": _vu(5, "kW/m^2/delta_degC"),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": _vu(15, "degC"),
                "t_target": _vu(25, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(3, "$/MWh"),
                "htc": _vu(2, "kW/m^2/delta_degC"),
            },
        ],
        "options": {},
    }


def _two_periods() -> PinchProblem:
    case = _case()
    for stream in case["streams"]:
        duty = stream["heat_flow"]["value"]
        stream["heat_flow"] = {"values": [duty, 1.5 * duty], "unit": "kW"}
    case["options"] = {
        "PROBLEM_PERIOD_IDS": ["low", "high"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    return PinchProblem(case)


def test_the_default_summary_after_an_all_periods_run_shows_every_period():
    problem = _two_periods()
    problem.target.all_periods.direct_heat_integration()

    pd.testing.assert_frame_equal(
        problem.summary_frame(), problem.summary_frame(include_periods=True)
    )


def test_an_all_periods_run_after_a_single_one_is_the_run_that_is_shown():
    # One row came back, the single run's 750.00 kW, without a word.
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.direct_heat_integration(period_id="base")
    problem.target.all_periods.direct_heat_integration()

    summary = problem.summary_frame()

    assert list(zip(summary["Period ID"], summary["Hot Utility Target"])) == [
        ("turndown", "184.38 kW"),
        ("base", "750.00 kW"),
        ("peak", "1336.98 kW"),
    ]


def test_a_single_run_after_an_all_periods_one_is_the_run_that_is_shown():
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    problem.target.direct_heat_integration(period_id="peak")

    summary = problem.summary_frame()

    assert list(zip(summary["Period ID"], summary["Hot Utility Target"])) == [
        ("peak", "1336.98 kW")
    ]


@pytest.mark.parametrize("single_run_first", [True, False])
def test_a_design_leaves_the_all_periods_run_in_the_summary(single_run_first):
    # The design is no target run, yet the summary went back to the one row of
    # the period before it, or of the design's own start (review finding J20).
    problem = _two_periods()
    if single_run_first:
        problem.target.direct_heat_integration(period_id="high")
    problem.target.all_periods.direct_heat_integration()

    problem.design.pinch_design()

    assert list(problem.summary_frame()["Period ID"]) == ["low", "high"]
    assert set(problem.plot.catalog()["Period ID"]) == {"low", "high"}


def test_a_design_on_every_period_leaves_the_single_run_in_the_summary():
    # Such a design targets every period for itself, and that run took the
    # place of the one the user had made (review finding K10).
    problem = _two_periods()
    problem.target.direct_heat_integration(period_id="high")

    problem.design.heat_exchanger_network(design_basis="all", width=1, depth=1)

    assert list(problem.summary_frame()["Period ID"]) == ["high"]
    assert set(problem.plot.catalog()["Period ID"]) == {"high"}


def test_a_design_after_a_changed_option_does_not_look_for_the_old_periods():
    # The change discards the all-periods run, so the design's own start is
    # what the plots can draw; they found no graph.
    problem = _two_periods()
    problem.target.all_periods.direct_heat_integration()
    problem.update_options({"COSTING_UTILITY_PRICE": 50})

    problem.design.pinch_design()

    assert set(problem.plot.catalog()["Period ID"]) == {"low"}


def test_a_load_that_fails_leaves_the_all_periods_run_in_the_summary():
    # The state was put back without the record of which run came last, so
    # the older single run was shown (review finding K12).
    broken = PinchProblem("process_mvr.json")
    broken.components.add_process_mvr("Evaporator vapour")
    case = broken.to_problem_json()
    for stream in case["streams"]:
        if stream["name"] == "Evaporator vapour":
            stream["name"] = "Renamed"
    problem = _two_periods()
    problem.target.direct_heat_integration(period_id="high")
    problem.target.all_periods.direct_heat_integration()

    with pytest.raises(ValueError, match="cannot be rebuilt"):
        problem.load(case)

    assert list(problem.summary_frame()["Period ID"]) == ["low", "high"]


def test_the_plots_show_an_all_periods_run_that_came_after_a_single_one():
    # The catalogue held the 6 graphs of the single run, all of the base period.
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.direct_heat_integration(period_id="base")
    problem.target.all_periods.direct_heat_integration()

    catalog = problem.plot.catalog()

    assert catalog["Period ID"].value_counts().to_dict() == {
        "turndown": 6,
        "base": 6,
        "peak": 6,
    }


def test_the_report_lists_the_graphs_that_the_plots_can_draw():
    # After an all-periods run the report listed none.
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()

    listed = [
        (graph.graph_set_id, graph.graph_type)
        for graph in problem.report().graph_catalog
    ]

    assert len(listed) == 18
    assert [kind for _, kind in listed] == list(problem.plot.catalog()["Graph Type"])


def test_the_workbook_holds_an_all_periods_run_that_came_after_a_single_one(tmp_path):
    # The workbook held the single run's one row.
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.direct_heat_integration(period_id="base")
    problem.target.all_periods.direct_heat_integration()

    summary = pd.read_excel(problem.export_excel(tmp_path), sheet_name="Summary")

    assert list(summary["Period ID"].dropna()) == [
        "turndown",
        "base",
        "peak",
        "weighted_average",
    ]


def test_the_dashboard_opens_on_an_all_periods_run_that_came_last(monkeypatch):
    # It opened on the single run, without a choice of the period.
    from OpenPinch.presentation.dashboard import rendering

    shown = {}
    monkeypatch.setattr(
        rendering,
        "render_streamlit_dashboard",
        lambda zone, **kwargs: shown.update(kwargs),
    )
    problem = _two_periods()
    problem.target.direct_heat_integration(period_id="high")
    problem.target.all_periods.direct_heat_integration()

    problem.show_dashboard()

    assert list(shown.get("periods") or ()) == ["low", "high"]


def test_a_comparison_of_all_periods_runs_does_not_take_the_first_period():
    # The fallback is for the reports: a comparison of two problems with
    # all-period results only took the first period's row of each without
    # a word (raised by the review of #614).
    import pytest

    base, other = _two_periods(), _two_periods()
    base.target.all_periods.direct_heat_integration()
    other.target.all_periods.direct_heat_integration()

    with pytest.raises(RuntimeError, match="No target analysis"):
        base.compare_to(other)
