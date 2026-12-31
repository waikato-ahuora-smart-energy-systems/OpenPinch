"""A period or a zone in which nothing runs counts as zero in every target."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc import service
from OpenPinch.analysis.orc.carnot import OrcDesign
from OpenPinch.analysis.orc.costing import OrcCosts
from OpenPinch.analysis.orc.shared import SharedOrcResult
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


def test_a_limited_utility_keeps_its_limit_where_the_case_has_other_periods():
    # Two running periods of three ended in "Has 2 period values, but
    # PROBLEM_PERIOD_IDS declares 3 periods" (review of #880).
    case = _case((0.0, 1000.0, 700.0), (0.0, 1500.0, 900.0))
    case["options"] = {"PROBLEM_PERIOD_IDS": ["one", "two", "three"]}

    placed = PinchProblem(case).target.utility_placement(
        isothermal=2,
        sensible=0,
        maximum_duties={"hot_iso_1": {"values": [50.0, 400.0, 80.0], "unit": "kW"}},
        options=_QUICK_PLACEMENT,
        period_ids=["two", "three"],
    )

    placed.target.direct_heat_integration(period_id="three")
    (level,) = [u for u in placed._master_zone.hot_utilities if u.name == "hot_iso_1"]
    limits = level.maximum_heat_flow.period_values
    assert limits == pytest.approx([math.nan, 400.0, 80.0], nan_ok=True)


@pytest.mark.parametrize("duty", [1e-6, 1000.0])
def test_a_period_that_needs_no_utility_takes_no_part_in_a_placement(duty):
    # On a site it has no Total Site target, and a placement ended in "'NoneType'
    # object has no attribute 'pt'" (review of #880). A runs as it is, in balance.
    case = _case(
        (1000.0, duty),
        (1500.0, duty),
        _stream("H2", 170, 60, (800.0, 0.0), "B"),
        _stream("C2", 30, 190, (600.0, 0.0), "B"),
    )

    with pytest.warns(UserWarning, match="Nothing runs in period 'two'"):
        placed = PinchProblem(case).target.utility_placement(
            isothermal=2, sensible=0, options=_QUICK_PLACEMENT
        )

    assert placed.utility_placement_result.period_ids == ("one",)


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


def _shared_orc(monkeypatch, *order):
    """A shared ORC that makes power in period "hot" only, though "low" has 200 kW
    of surplus heat too; "off" has none."""
    design = OrcDesign((150.0,), (145.0,), 40.0, (1200.0,), (300.0,))
    costs = OrcCosts((1e5,), 1e5, 1e4, 5e5, 0.0, -4.9e5)

    def search(periods, inputs):
        power = {
            period.period_id: design
            if period.period_id == "hot"
            else replace(design, Q_in=(0.0,), W_net=(0.0,))
            for period in periods
        }
        return SharedOrcResult(design, power, costs, x=())

    monkeypatch.setattr(service, "optimise_shared_carnot_orc", search)
    duties = {"off": 0.0, "low": 500.0, "hot": 3000.0}
    case = _case([duties[period] for period in order], [300.0] * len(order))
    case["options"] = {
        "PROBLEM_PERIOD_IDS": list(order),
        "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
    }
    return PinchProblem(case, project_name="Site").target


@pytest.mark.parametrize(
    "order", [("off", "low", "hot"), ("off", "hot", "low"), ("low", "hot", "off")]
)
def test_a_shared_orc_answers_for_the_first_period_in_which_it_runs(monkeypatch, order):
    # It answered for the first with surplus, at 0 kW (review of #880).
    target = _shared_orc(monkeypatch, *order)

    with pytest.warns(UserWarning, match=f"in period '{order[0]}'.*period 'hot'"):
        orc = target.carnot_orc()

    assert (orc.period_id, orc.orc_net_power) == ("hot", 300.0)


def test_a_shared_orc_says_why_it_stands_idle(monkeypatch):
    # It gave 0 kW without a word (review of #880). The machine is the year's, so
    # an idle period carries its costs as the others do, and the year keeps them.
    target = _shared_orc(monkeypatch, "off", "low", "hot")

    with pytest.warns(UserWarning, match="2 of 3 targets have no machine"):
        target.all_periods.carnot_orc()

    rows = summary_results(target._problem, periods="all_with_weighted_average")
    orc = {row.period_id: row for row in rows.targets if row.orc_model}
    idle = "the ORC that the periods share stands idle."
    assert {period: row.no_machine_reason for period, row in orc.items()} == {
        "off": f"Site in period 'off' has no surplus heat below its pinch (0 kW): {idle}",
        "low": f"Site in period 'low', with 200 kW of surplus heat: {idle}",
        "hot": None,
        "weighted_average": None,
    }
    for row in orc.values():
        assert row.orc_power_value.to("$/y").value == pytest.approx(5e5)
        assert row.orc_annualized_capital_cost.to("$/y").value == pytest.approx(1e4)


@pytest.mark.parametrize("periods", [("winter", "summer"), ("summer", "winter")])
def test_a_year_that_never_has_a_machine_holds_the_boiler_of_its_one_load(periods):
    # The period that stands still gave no capital at all, not 0 $/y, and the
    # year and the workbook of every zone raised "Cannot aggregate partially
    # missing field" (third check of #880).
    load = {"winter": 500.0, "summer": 0.0}
    stream = {
        "zone": "Site",
        "name": "Only",
        "t_supply": 65.0,
        "t_target": 85.0,
        "heat_flow": {"values": [load[name] for name in periods], "unit": "kW"},
    }
    options = {
        "PROBLEM_PERIOD_IDS": list(periods),
        "COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED": True,
        "COSTING_HPR_HOT_UTILITY_CAPITAL_COST": 750.0,
        "COSTING_DISCOUNT_RATE": 0.07,
        "COSTING_SERVICE_LIFE": 20,
    }
    problem = PinchProblem({"streams": [stream], "utilities": [], "options": options})

    problem.target.all_periods.carnot_heat_pump(load_fraction=0.0)

    (row,) = (
        target
        for target in summary_results(problem, periods="weighted_average").targets
        if target.target_method == "Heat Pump"
    )
    growth = 1.07**20
    capital = 500.0 * 750.0 * 0.07 * growth / (growth - 1.0)
    assert row.hpr_utility_annualized_capital_cost.value == pytest.approx(capital)
    assert row.hpr_refrigeration_annualized_capital_cost.value == 0.0
    assert row.hpr_total_annualized_cost.value == pytest.approx(
        row.hpr_operating_cost.value + capital
    )
