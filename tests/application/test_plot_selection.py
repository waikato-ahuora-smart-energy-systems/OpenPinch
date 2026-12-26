"""Which zone and period a plot draws (review 2026-12-25, V-69)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.presentation.graphs.problem import PlotAccessor


def _value(value: float, unit: str) -> dict:
    return {"value": value, "unit": unit}


def _cold_stream(zone: str, name: str, duty: float) -> dict:
    return {
        "zone": zone,
        "name": name,
        "t_supply": _value(50, "degC"),
        "t_target": _value(100, "degC"),
        "heat_flow": _value(duty, "kW"),
        "dt_cont": _value(5, "degC"),
        "htc": _value(1, "kW/m^2/degC"),
    }


UTILITIES = [
    {
        "name": "Steam",
        "type": "Hot",
        "t_supply": _value(200, "degC"),
        "t_target": _value(199, "degC"),
        "dt_cont": _value(5, "degC"),
        "price": _value(30, "$/MWh"),
        "htc": _value(1, "kW/m^2/degC"),
    }
]


@pytest.fixture(scope="module")
def two_areas() -> PinchProblem:
    """Two areas that each hold a Boiler; every zone needs heating only, so the
    hot end of its grand composite curve is its own duty."""
    problem = PinchProblem(
        {
            "streams": [
                _cold_stream("Site/Area 1/Boiler", "C1", 100),
                _cold_stream("Site/Area 2/Boiler", "C2", 200),
                _cold_stream("Site/Area 2/Dryer", "C3", 400),
            ],
            "utilities": UTILITIES,
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {
                        "name": "Area 1",
                        "type": "Process Zone",
                        "children": [{"name": "Boiler", "type": "Unit Operation"}],
                    },
                    {
                        "name": "Area 2",
                        "type": "Process Zone",
                        "children": [
                            {"name": "Boiler", "type": "Unit Operation"},
                            {"name": "Dryer", "type": "Unit Operation"},
                        ],
                    },
                ],
            },
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()
    return problem


def _hot_end(graph: dict) -> float:
    return max(
        point["x"] for segment in graph["segments"] for point in segment["data_points"]
    )


def test_a_short_address_draws_its_own_zone(two_areas):
    graph = two_areas.plot.grand_composite_curve(
        zone_name="Area 2/Boiler", return_graph_data=True
    )

    assert _hot_end(graph) == pytest.approx(200.0, abs=1e-6)


def test_a_name_that_two_zones_share_is_refused_with_their_addresses(two_areas):
    with pytest.raises(ValueError, match="Site/Area 1/Boiler.*Site/Area 2/Boiler"):
        two_areas.plot.grand_composite_curve(zone_name="Boiler")


def test_a_name_is_looked_up_among_all_zones_of_the_case():
    """A process Boiler beside a unit Boiler: "Boiler" is the process, as in a
    target call, also when only the unit has been solved."""
    problem = PinchProblem(
        {
            "streams": [
                _cold_stream("Site/Area 1/Boiler", "C1", 100),
                _cold_stream("Site/Boiler", "C2", 400),
            ],
            "utilities": UTILITIES,
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {
                        "name": "Area 1",
                        "type": "Process Zone",
                        "children": [{"name": "Boiler", "type": "Unit Operation"}],
                    },
                    {"name": "Boiler", "type": "Process Zone"},
                ],
            },
        },
        project_name="Site",
    )
    problem.target.direct_heat_integration(zone="Site/Area 1/Boiler")

    with pytest.raises(KeyError, match="Unknown zone 'Boiler'"):
        problem.plot.grand_composite_curve(zone_name="Boiler")


def test_a_figure_is_titled_with_its_zone_and_target(two_areas):
    figure = two_areas.plot.grand_composite_curve(zone_name="Area 2/Boiler")

    assert figure.layout.title.text == (
        "Grand Composite Curve: Site/Area 2/Boiler/Direct Integration"
    )


@pytest.fixture(scope="module")
def three_periods() -> PinchProblem:
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    return problem


def test_a_figure_of_a_case_with_periods_names_its_period(three_periods):
    figure = three_periods.plot.grand_composite_curve(zone_name="peak")

    assert figure.layout.title.text == (
        "Grand Composite Curve: Site/Direct Integration [peak]"
    )


def test_every_plot_method_and_export_takes_a_period_id(three_periods):
    plot = three_periods.plot
    methods = [
        name
        for name in dir(plot)
        if not name.startswith("_") and name not in ("catalog", "data")
    ]

    lacking = [
        name
        for name in methods
        if "period_id" not in getattr(plot, name).__kwdefaults__
    ]

    assert lacking == []


@pytest.fixture(scope="module")
def heat_pumps_of_three_periods() -> PinchProblem:
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.carnot_heat_pump(
        load_fraction=0.5,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
        options={"HPR_MAX_CARNOT_LIFT": None},
    )
    return problem


@pytest.mark.parametrize(
    "selection",
    [
        {"zone_name": "peak"},
        {"zone_name": "Site/Direct Heat Pump [peak]"},
        {"period_id": "peak"},
    ],
)
def test_a_heat_pump_plot_opens_after_an_all_periods_run(
    heat_pumps_of_three_periods, selection
):
    plot = heat_pumps_of_three_periods.plot
    try:
        name = plot.grand_composite_curve_with_heat_pump(
            **selection, return_graph_data=True
        )["name"]
    except ValueError as exc:
        name = str(exc)

    assert name == (
        "Grand Composite Curve with Heat Pump: Site/Direct Heat Pump [peak]"
    )


def test_a_heat_pump_plot_shows_the_all_periods_run_that_was_made_last(
    heat_pumps_of_three_periods,
):
    """It drew the machine of the single run before it, while the summary and
    the other plots showed the all-periods run (joined 0.13.1 review, J17)."""
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    search = {
        "condensers": 1,
        "evaporators": 1,
        "maximum_restarts": 0,
        "maximum_evaluations": 1,
        "options": {"HPR_MAX_CARNOT_LIFT": None},
    }
    problem.target.carnot_heat_pump(period_id="peak", load_fraction=1.0, **search)
    problem.target.all_periods.carnot_heat_pump(load_fraction=0.5, **search)

    def largest_loads(case):
        graph = case.plot.grand_composite_curve_with_heat_pump(
            period_id="peak", return_graph_data=True
        )
        return [
            max(point["x"] for point in segment["data_points"])
            for segment in graph["segments"]
        ]

    assert largest_loads(problem) == pytest.approx(
        largest_loads(heat_pumps_of_three_periods), abs=1e-3
    )


def test_a_heat_pump_kept_from_an_all_periods_run_can_be_plotted():
    """A later run of one period keeps the machine in the summary, and its plot
    refused it as "foreign, stale or modified" (joined 0.13.1 review, J18)."""
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.carnot_heat_pump(
        load_fraction=0.5,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
        options={"HPR_MAX_CARNOT_LIFT": None},
    )
    problem.target.direct_heat_integration(period_id="peak")

    try:
        name = problem.plot.grand_composite_curve_with_heat_pump(
            return_graph_data=True
        )["name"]
    except ValueError as exc:
        name = str(exc)

    assert name == (
        "Grand Composite Curve with Heat Pump: Site/Direct Heat Pump [peak]"
    )


def test_a_heat_pump_plot_of_a_run_of_one_period_names_that_period():
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.carnot_heat_pump(
        period_id="base",
        load_fraction=0.5,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
        options={"HPR_MAX_CARNOT_LIFT": None},
    )

    figure = problem.plot.grand_composite_curve_with_heat_pump()

    assert figure.layout.title.text == (
        "Grand Composite Curve with Heat Pump: Site/Direct Heat Pump [base]"
    )


def test_an_open_choice_of_heat_pump_plot_names_the_choices(
    heat_pumps_of_three_periods,
):
    """The message named no choice: "no unique matching HPR target"."""
    with pytest.raises(ValueError, match="unique") as error:
        heat_pumps_of_three_periods.plot.net_load_profiles_with_heat_pump()

    assert "Site/Direct Heat Pump [peak]" in str(error.value)


@pytest.mark.parametrize("asked", ["Area 2/Boiler", "Site/Area 2/Boiler"])
def test_a_heat_pump_plot_finds_its_zone_as_the_other_plots_do(two_areas, asked):
    """A short address found no heat pump, though the target call takes it."""
    selected = []

    def select(problem, **selection):
        selected.append(selection["zone_name"])
        return [{"type": "Grand Composite Curve with Heat Pump", "name": "HP"}]

    PlotAccessor(
        two_areas, select_hpr_graphs=select
    ).grand_composite_curve_with_heat_pump(zone_name=asked, return_graph_data=True)

    assert selected == ["Site/Area 2/Boiler"]


def test_a_heat_pump_plot_refuses_a_name_that_two_zones_share(two_areas):
    accessor = PlotAccessor(
        two_areas,
        select_hpr_graphs=lambda *_args, **_selection: [
            {"type": "Grand Composite Curve with Heat Pump", "name": "HP"}
        ],
    )

    with pytest.raises(ValueError, match="Site/Area 1/Boiler.*Site/Area 2/Boiler"):
        accessor.grand_composite_curve_with_heat_pump(
            zone_name="Boiler", return_graph_data=True
        )


@pytest.mark.parametrize("export", ["export", "export_gallery"])
def test_an_export_that_finds_no_graph_says_which_there_are(
    two_areas, tmp_path, export
):
    """It wrote no plot, or an index with none, without a word."""
    plot = two_areas.plot

    with pytest.raises(ValueError, match="No graphs matched.*Composite Curve"):
        getattr(plot, export)(tmp_path / "out", plot=plot.energy_transfer_diagram)

    assert not (tmp_path / "out").exists()


def test_a_heat_pump_plot_index_out_of_range_says_so(heat_pumps_of_three_periods):
    with pytest.raises(IndexError) as error:
        heat_pumps_of_three_periods.plot.grand_composite_curve_with_heat_pump(
            period_id="peak", index=4
        )

    assert str(error.value) == (
        "Graph index 4 is out of range for the selected graphs."
    )


def test_a_period_is_found_beside_a_later_run_of_another_period():
    """The all-periods results stay on the case beside a later single run."""
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    problem.target.direct_heat_integration(period_id="base")
    try:
        title = problem.plot.composite_curve(period_id="peak").layout.title.text
    except ValueError as exc:
        title = str(exc)

    assert title == "Composite Curve: Site/Direct Integration [peak]"


def test_a_period_is_found_beside_a_later_run_of_another_zone():
    """The single run of the period held one zone, and hid the others that the
    all-periods run had solved for it (joined 0.13.1 review, J21)."""
    problem = PinchProblem("zonal_site_multiperiod.json")
    problem.target.all_periods.all_heat_integration()
    problem.target.direct_heat_integration(zone="Hospital[S]", period_id="summer")
    try:
        title = problem.plot.grand_composite_curve(
            zone_name="Food Plant[S]", period_id="summer"
        ).layout.title.text
    except KeyError as exc:
        title = str(exc)

    assert title == (
        "Grand Composite Curve: Site/Food Plant[S]/Direct Integration [summer]"
    )


def test_a_run_of_one_period_names_that_period_too():
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.target.direct_heat_integration(period_id="peak")

    assert problem.plot.grand_composite_curve().layout.title.text == (
        "Grand Composite Curve: Site/Direct Integration [peak]"
    )
