"""A design's heat pump is targeted on the prices its networks are ranked on.

The heat pump target prices heat and cooling as ratios of the electricity
price (``COSTING_HPR_PRICE_RATIO_*``), heat at the electricity price by
default; the design ranks its networks at the utilities' own prices. On
the levels case steam costs 40 $/MWh against electricity at 100, so a
heat pump pays only above a COP of 2.5, yet it was sized as if every
machine paid. The design case now prices heat and cooling at the
utilities the direct integration target draws, weighted by their duties.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application._problem.accessors import target as target_accessor
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    levels_problem,
)

pytestmark = pytest.mark.carnot_lift_unlimited


def _options_asked(monkeypatch, problem, **case):
    asked = {}
    original = target_accessor.TargetAccessor.heat_pump_and_refrigeration

    def recording(self, *args, **kwargs):
        asked.update(kwargs.get("options") or {})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        target_accessor.TargetAccessor, "heat_pump_and_refrigeration", recording
    )
    heat_pump_design_case(
        problem,
        1.0,
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        **case,
    )
    return asked


def test_the_heat_pump_is_targeted_at_the_cases_own_prices(monkeypatch):
    asked = _options_asked(monkeypatch, levels_problem())

    # The target bills HPS and CW itself: no price ratio stands in for them.
    assert not [key for key in asked if "PRICE_RATIO" in key]


def _raising_and_using_site():
    """A raises 1,000 kW of LP, which can heat B by 200 kW: the site buys the
    other 800 kW as MP. Pooled, A heats B itself and nothing is bought."""
    from OpenPinch import PinchProblem

    def stream(zone, name, supply, target, duty):
        return {
            "zone": zone,
            "name": f"{zone}{name}",
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 2.0,
            "htc": 1.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "dt_cont": 2.0,
            "price": price,
            "htc": 1.0,
        }

    return PinchProblem(
        {
            "streams": [
                stream("A", "1", 165, 150, 1000),
                stream("B", "1", 130, 160, 1000),
                *(stream(zone, "warm", 120, 60, 300) for zone in "AB"),
                *(stream(zone, "cool", 40, 100, 300) for zone in "AB"),
            ],
            "utilities": [
                utility("MP", "Both", 175, 174.9, 40),
                utility("LP", "Both", 140, 139.9, 10),
                utility("CW", "Cold", 20, 25, 5),
            ],
            "options": {},
        },
        project_name="Site",
    )


def test_a_sites_utility_heat_pump_is_targeted_at_the_steam_the_site_buys(
    monkeypatch,
):
    from OpenPinch.contracts.hpr import HPRTargetingError

    # A target that finds no machine, which the design case then refuses.
    asked = {}
    monkeypatch.setattr(
        target_accessor.TargetAccessor,
        "heat_pump_and_refrigeration",
        lambda self, *args, options=None, **kwargs: (
            asked.update(options or {})
            or SimpleNamespace(
                no_machine_reason="Nothing pays.",
                hpr_load=SimpleNamespace(selected=0.0),
            )
        ),
    )

    with pytest.raises(HPRTargetingError):
        heat_pump_design_case(_raising_and_using_site(), 1.0, placement="utility")

    # The target bills the MP the site buys itself; the design's one ratio a
    # side stood in for it.
    assert not [key for key in asked if "PRICE_RATIO" in key]


def test_a_sites_utility_heat_pump_is_the_one_its_target_offers():
    # The machine lifts A's LP to the 800 kW of MP that B buys.
    levels = {
        "condensers": 1,
        "evaporators": 1,
        "minimum_approach_temperature": 5.0,
    }
    # One start of the default search finds it; the restarts find it again.
    search = {"restarts": 0}
    site = _raising_and_using_site()
    offered = site.target.heat_pump_and_refrigeration(
        "carnot", placement="utility", levels=levels, search=search
    )

    case = heat_pump_design_case(
        site,
        1.0,
        placement="utility",
        load={"fraction": 1.0},
        levels=levels,
        search=search,
    )

    assert case.target.hpr_load.cycle_heating == pytest.approx(800.0, rel=1e-3)
    assert case.target.hpr_cop == pytest.approx(offered.hpr_cop, rel=1e-3)


def test_a_designs_heat_pump_is_the_one_its_target_offers():
    # Cooling water at 5 $/MWh takes what H1 leaves, and only the chilled
    # utility at 60 cools H2. One average price for both paid the machine for
    # cooling H1 as if it saved chilled water: 800 kW at 60.93 $/h, where the
    # target finds one at 50.99.
    from OpenPinch import PinchProblem

    def row(name, supply, target, **fields):
        return {"name": name, "t_supply": supply, "t_target": target, **fields}

    def stream(name, supply, target, duty):
        return row(name, supply, target, zone="P", heat_flow=duty, dt_cont=5.0)

    def utility(name, kind, supply, target, price):
        return row(name, supply, target, type=kind, dt_cont=2.5, price=price)

    problem = PinchProblem(
        {
            "streams": [
                stream("H1", 80, 60, 1000.0),
                stream("H2", 15, 5, 600.0),
                stream("C1", 100, 105, 800.0),
            ],
            "utilities": [
                utility("HU", "Hot", 150, 149.9, 20.0),
                utility("CW", "Cold", 20, 25, 5.0),
                utility("CHW", "Cold", -5, -4, 60.0),
            ],
            "options": {},
        },
        project_name="Works",
    )
    machine = {
        "levels": {"condensers": 1, "evaporators": 1},
        "search": {"restarts": 0},
    }
    offered = problem.target.heat_pump_and_refrigeration("carnot", **machine)

    case = heat_pump_design_case(problem, 1.0, **machine)

    assert case.target.utility_cost == pytest.approx(offered.utility_cost, rel=1e-6)
    assert case.target.hpr_cop == pytest.approx(offered.hpr_cop, rel=1e-6)


def test_the_heat_pump_buys_electricity_at_the_designs_own_price(monkeypatch):
    # A design called with options prices its networks with that call's
    # costing group, which the case is given; the problem's stored one has
    # electricity at 100 $/MWh, the design's at 200.
    from copy import deepcopy

    problem = levels_problem()
    config = deepcopy(problem._require_prepared_root_zone().config)
    config.update_values(COSTING_HPR_ELE_PRICE=200.0)

    asked = _options_asked(monkeypatch, problem, costing=config.costing)

    assert asked["COSTING_HPR_ELE_PRICE"] == 200.0


def test_each_period_of_a_design_case_is_priced_at_its_own_drawn_heat(monkeypatch):
    # Steam at 10 $/MWh in one period and 100 in the other, weighted
    # equally, and the same 750 kW drawn in each. One year-blended ratio
    # priced heat at 55 in both; each period's machine now sees its own.
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps._multiperiod import preparation
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {
        "PROBLEM_PERIOD_IDS": ["a", "b"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    for utility in source["utilities"]:
        if utility["name"] == "HU":
            utility["price"] = {"values": [10.0, 100.0], "unit": "$/MWh"}
    problem = PinchProblem(source=source, project_name="periods")
    ratios = []
    original = preparation.construct_HPRTargetInputs

    class _Prepared(Exception):
        """Both periods are prepared: the search need not run."""

    def recording(**kwargs):
        inputs = original(**kwargs)
        ratios.append(inputs.heat_to_power_ratio)
        if len(ratios) == 2:
            raise _Prepared
        return inputs

    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", recording)

    with pytest.raises(_Prepared):
        heat_pump_design_case(
            problem,
            1.0,
            load={"fraction": 1.0},
            levels={"condensers": 1, "evaporators": 1},
            search={"restarts": 0, "evaluations": 1},
        )

    # Electricity at its default 100 $/MWh.
    assert ratios == pytest.approx([0.1, 1.0])


def test_each_period_of_a_design_case_is_priced_at_the_designs_costing(monkeypatch):
    # The design's own costing group has electricity at 200 $/MWh, the
    # problem's stored one at 100: the periods' heat at 10 and 100 $/MWh is
    # a ratio of the design's electricity, as the networks are ranked.
    from copy import deepcopy

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps._multiperiod import preparation
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {
        "PROBLEM_PERIOD_IDS": ["a", "b"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    for utility in source["utilities"]:
        if utility["name"] == "HU":
            utility["price"] = {"values": [10.0, 100.0], "unit": "$/MWh"}
    problem = PinchProblem(source=source, project_name="periods")
    config = deepcopy(problem._require_prepared_root_zone().config)
    config.update_values(COSTING_HPR_ELE_PRICE=200.0)
    ratios = []
    original = preparation.construct_HPRTargetInputs

    class _Prepared(Exception):
        """Both periods are prepared: the search need not run."""

    def recording(**kwargs):
        inputs = original(**kwargs)
        ratios.append(inputs.heat_to_power_ratio)
        if len(ratios) == 2:
            raise _Prepared
        return inputs

    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", recording)

    with pytest.raises(_Prepared):
        heat_pump_design_case(
            problem,
            1.0,
            load={"fraction": 1.0},
            levels={"condensers": 1, "evaporators": 1},
            search={"restarts": 0, "evaluations": 1},
            costing=config.costing,
        )

    assert ratios == pytest.approx([0.05, 0.5])


def _multiperiod_ratios(monkeypatch, problem, costing):
    """The heat ratio each period of ``problem``'s design case is prepared
    with, the search left unrun."""
    from OpenPinch.analysis.heat_pumps._multiperiod import preparation

    ratios = []
    original = preparation.construct_HPRTargetInputs

    class _Prepared(Exception):
        """Every period is prepared: the search need not run."""

    def recording(**kwargs):
        inputs = original(**kwargs)
        ratios.append(inputs.heat_to_power_ratio)
        if len(ratios) == len(problem.period_ids):
            raise _Prepared
        return inputs

    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", recording)
    with pytest.raises(_Prepared):
        heat_pump_design_case(
            problem,
            1.0,
            load={"fraction": 1.0},
            levels={"condensers": 1, "evaporators": 1},
            search={"restarts": 0, "evaluations": 1},
            costing=costing,
        )
    return ratios


def test_each_period_of_a_design_case_carries_the_designs_electricity_carbon(
    monkeypatch,
):
    # Carbon at 100 $/t; the design's costing has electricity at 0.4
    # kg/kWh, the problem's at none: HU at 10 and 100 $/MWh and 0.2 kg/kWh
    # costs 30 and 120, electricity at 100 and 0.4 kg/kWh costs 140. (The
    # carbon price is fixed when a problem loads: a call cannot change it.)
    from copy import deepcopy

    from OpenPinch import PinchProblem
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {
        "PROBLEM_PERIOD_IDS": ["a", "b"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
        "COSTING_CARBON_PRICE": 100.0,
    }
    for utility in source["utilities"]:
        if utility["name"] == "HU":
            utility["price"] = {"values": [10.0, 100.0], "unit": "$/MWh"}
            utility["emission_factor"] = 0.2
    problem = PinchProblem(source=source, project_name="periods")
    config = deepcopy(problem._require_prepared_root_zone().config)
    config.update_values(COSTING_ELE_EMISSION_FACTOR=0.4)

    ratios = _multiperiod_ratios(monkeypatch, problem, config.costing)

    assert ratios == pytest.approx([30 / 140, 120 / 140])


def test_a_designs_electricity_price_wins_over_the_problems_stored_one(monkeypatch):
    # The problem stores electricity at 100 $/MWh as an option; a design
    # call at 200 prices the periods' heat at 10 and 100 against 200.
    from copy import deepcopy

    from OpenPinch import PinchProblem
    from tests.application.heat_pump_stream_cases import basic_source

    source = basic_source()
    source["options"] = {
        "PROBLEM_PERIOD_IDS": ["a", "b"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
        "COSTING_HPR_ELE_PRICE": 100.0,
    }
    for utility in source["utilities"]:
        if utility["name"] == "HU":
            utility["price"] = {"values": [10.0, 100.0], "unit": "$/MWh"}
    problem = PinchProblem(source=source, project_name="periods")
    config = deepcopy(problem._require_prepared_root_zone().config)
    config.update_values(COSTING_HPR_ELE_PRICE=200.0)

    ratios = _multiperiod_ratios(monkeypatch, problem, config.costing)

    assert ratios == pytest.approx([0.05, 0.5])


def test_a_utility_credit_does_not_stop_a_design(monkeypatch):
    # A cold utility with a negative price (a credit, such as exported
    # steam) gave a negative ratio, which the configuration refuses: the
    # design raised. The target bills the credit itself.
    problem = levels_problem()
    source = problem.to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["price"] = {"value": -5.0, "unit": "$/MWh"}
    credited = type(problem)(source=source, project_name=problem.project_name)

    asked = _options_asked(monkeypatch, credited)

    assert not [key for key in asked if "PRICE_RATIO" in key]


def test_a_price_ratio_the_user_sets_is_kept(monkeypatch):
    asked = _options_asked(
        monkeypatch,
        levels_problem(),
        options={"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 0.7},
    )

    assert asked["COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE"] == 0.7
