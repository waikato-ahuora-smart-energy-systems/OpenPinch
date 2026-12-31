"""A period or a zone in which nothing runs counts as zero in every target."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.utility_placement.errors import PlacementContextError
from OpenPinch.application._problem.periods.aggregation import summary_results


def _q(value, unit="degC"):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, duties, zone="A"):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "heat_flow": {"values": list(duties), "unit": "kW"},
        "dt_cont": _q(5),
        "htc": _q(1, "kW/m^2/degC"),
    }


def _case(hot, cold, *others):
    """Two equal periods with steam at 170 degC and cooling water."""
    return {
        "streams": [
            _stream("H", 200, 100, hot),
            _stream("C", 50, 150, cold),
            *others,
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": _q(170),
                "t_target": _q(169),
                "dt_cont": _q(5),
                "htc": _q(5, "kW/m^2/degC"),
                "price": _q(40, "$/MWh"),
            },
            {
                "name": "Water",
                "type": "Cold",
                "t_supply": _q(20),
                "t_target": _q(30),
                "dt_cont": _q(5),
                "htc": _q(2, "kW/m^2/degC"),
                "price": _q(2, "$/MWh"),
            },
        ],
        "options": {
            "PROBLEM_PERIOD_IDS": ["one", "two"],
            "PROBLEM_PERIOD_WEIGHTS": [1.0, 1.0],
        },
    }


def test_a_site_off_in_a_period_has_no_area_units_or_capital_in_it():
    problem = PinchProblem(_case((1000.0, 0.0), (1500.0, 0.0)))

    target = problem.target.heat_exchanger_area_and_cost(period_id="two")

    assert (target.area, target.num_units) == (0.0, 0)
    assert (target.capital_cost, target.total_cost) == (0.0, 0.0)


# A placement of a few evaluations: the tests read what it places, not its cost.
_QUICK_PLACEMENT = {
    "run_count": 1,
    "evaluation_limit": 20,
    "iteration_limit": 2,
    "candidate_limit": 1,
    "seed": 1,
}


def test_utility_placement_takes_no_level_from_a_period_in_which_nothing_runs():
    problem = PinchProblem(_case((0.0, 1000.0), (0.0, 1500.0)))

    with pytest.warns(UserWarning, match="Nothing runs in period 'one'"):
        placed = problem.target.utility_placement(
            isothermal=2, sensible=0, options=_QUICK_PLACEMENT
        )

    assert placed.utility_placement_result.period_ids == ("two",)


def test_a_limited_utility_is_placed_beside_a_period_in_which_nothing_runs():
    # Its limits still named the idle period (Codex on #880).
    problem = PinchProblem(_case((0.0, 1000.0), (0.0, 1500.0)))

    with pytest.warns(UserWarning, match="Nothing runs in period 'one'"):
        placed = problem.target.utility_placement(
            isothermal=2,
            sensible=0,
            maximum_duties={"hot_iso_1": {"values": [50.0, 400.0], "unit": "kW"}},
            options=_QUICK_PLACEMENT,
        )

    (limit,) = placed.utility_placement_result.request.maximum_duties
    assert limit.period_ids == ("two",)
    assert [value.value for value in limit.values] == [400.0]


def test_utility_placement_with_nothing_running_says_there_is_nothing_to_place():
    problem = PinchProblem(_case((0.0, 1000.0), (0.0, 1500.0)))

    with pytest.raises(PlacementContextError, match="no utility to place"):
        problem.target.utility_placement(
            isothermal=2, sensible=0, options=_QUICK_PLACEMENT, period_ids=["one"]
        )


@pytest.mark.parametrize("off", ["one", "two"])
def test_a_machine_on_the_utilities_of_a_site_that_is_off_has_nothing_to_serve(off):
    duties = (0.0, 1000.0) if off == "one" else (1000.0, 0.0)
    problem = PinchProblem(_case(duties, duties))

    target = problem.target.carnot_heat_pump(is_utility_heat_pump=True, period_id=off)

    assert "has no heating to serve (0 kW)" in target.no_machine_reason


def test_a_machine_that_the_periods_share_takes_a_site_that_is_off_as_idle():
    # The site buys no cooling in either period, so no search is run.
    case = _case((1000.0, 0.0), (1500.0, 0.0))
    case["options"]["HPR_MULTIPERIOD_OPTIMIZATION_ENABLED"] = True

    target = PinchProblem(case).target.carnot_refrigeration(
        is_utility_refrigeration=True
    )

    assert "has no cooling to serve" in target.no_machine_reason


@pytest.mark.parametrize("cold", [(1500.0, 900.0), (900.0, 1500.0)])
def test_a_turbine_idle_in_a_period_counts_as_zero_in_the_year(cold, tmp_path):
    # With 900 kW to heat the site needs no steam, so its turbine stands still.
    problem = PinchProblem(_case((1000.0, 1000.0), cold))

    problem.target.all_periods.cogeneration()

    outputs = summary_results(problem, periods="all_with_weighted_average").targets
    work = {t.period_id: t.work_target for t in outputs if t.work_target is not None}
    assert work.pop("weighted_average").value == pytest.approx(5.766, abs=1e-3)
    assert [value.value for value in work.values()] == pytest.approx([11.532], abs=1e-3)
    assert problem.export_excel(tmp_path / "year.xlsx").exists()


def test_a_machine_on_a_process_without_a_stream_has_nothing_to_serve():
    # The empty process ended a call for every zone of the site.
    case = _case((1000.0, 1000.0), (1500.0, 1500.0))
    names = ("A", "Spare")
    children = [{"name": name, "type": "Process Zone"} for name in names]
    case["zone_tree"] = {"name": "Site", "type": "Site", "children": children}

    target = PinchProblem(case).target.carnot_heat_pump(zone="Spare", period_id="one")

    assert target.no_machine_reason == (
        "Site/Spare in period 'one' has no heating to serve (0 kW)."
    )
    assert target.utility_cost == 0.0


@pytest.mark.process_pools
def test_a_shared_orc_answers_for_the_first_period_with_surplus():
    # With the shutdown listed first it reported 0 kW, and said nothing.
    case = _case((0.0, 3000.0), (0.0, 300.0))
    case["options"]["ORC_MULTIPERIOD_OPTIMIZATION_ENABLED"] = True

    with pytest.warns(UserWarning, match="nothing to serve in period 'one'"):
        target = PinchProblem(case).target.carnot_orc(maximum_iterations=20)

    assert target.period_id == "two"
    assert target.orc_net_power > 0.0
