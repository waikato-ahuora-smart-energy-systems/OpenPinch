"""The carbon price in zone utility targets (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; each zone target reports its utilities' emissions beside
its utility cost.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch import PinchProblem

_BASIC = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def _basic(**options):
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2
    data.setdefault("options", {}).update(options)
    return PinchProblem(data)


def test_the_ambient_rejector_is_the_cheapest_with_its_carbon():
    # CW at 10 $/MWh and 0.5 kg/kWh against air at 15 and none: at 100 $/t
    # CW costs 60, so air rejects to ambient and sets the cooling price.
    from OpenPinch.application._problem.input.utilities import ambient_sinks

    with open(_BASIC) as handle:
        data = json.load(handle)
    cooling = data["utilities"][1]
    cooling["emission_factor"] = 0.5
    data["utilities"].append(
        {**cooling, "name": "Air", "price": 15.0, "emission_factor": 0.0}
    )
    data["options"] = {"ENV_TEMPERATURE": 5.0, "COSTING_CARBON_PRICE": 100.0}

    zone = PinchProblem(data)._require_prepared_root_zone()

    assert ambient_sinks(zone.cold_utilities)[0]["utility"] == "Air"


def test_heat_beyond_a_capped_rejector_leaves_through_the_cheapest_with_carbon():
    # CW is capped; pond water at 12 $/MWh and 0.5 kg/kWh costs 62 at
    # 100 $/t, so heat beyond CW leaves through air at 15.
    from OpenPinch.application._problem.input.utilities import ambient_sinks

    with open(_BASIC) as handle:
        data = json.load(handle)
    cooling = data["utilities"][1]
    data["utilities"] += [
        {**cooling, "name": "Pond", "price": 12.0, "emission_factor": 0.5},
        {**cooling, "name": "Air", "price": 15.0, "emission_factor": 0.0},
    ]
    cooling["maximum_heat_flow"] = 1.0
    data["options"] = {"ENV_TEMPERATURE": 5.0, "COSTING_CARBON_PRICE": 100.0}

    zone = PinchProblem(data)._require_prepared_root_zone()

    assert ambient_sinks(zone.cold_utilities)[0]["utility"] == "Air"


def test_heat_priced_at_ambient_is_accounted_at_the_sinks_emission_factor():
    # Hot water raised at 50 to 60 C costs the ambient price: its heat
    # leaves through CW, so it emits as CW does, 0.5 kg/kWh.
    from OpenPinch.analysis.targeting.utilities import accounted_emission_factor

    with open(_BASIC) as handle:
        data = json.load(handle)
    cooling = data["utilities"][1]
    cooling["emission_factor"] = 0.5
    data["utilities"].append(
        {
            **cooling,
            "name": "HW",
            "t_supply": 50.0,
            "t_target": 60.0,
            "price": 5.0,
            "emission_factor": 0.0,
        }
    )
    data["options"] = {"ENV_TEMPERATURE": 5.0}

    zone = PinchProblem(data)._require_prepared_root_zone()

    (raised,) = [u for u in zone.cold_utilities if u.name == "HW"]
    assert accounted_emission_factor(raised, 0) == pytest.approx(0.5)


def test_refrigeration_is_accounted_with_the_heat_it_rejects_at_ambient():
    # Refrigeration at 20 $/MWh against electricity at 100 takes 0.2 kWh
    # of work per kWh; that heat and work leave through CW at 0.5 kg/kWh:
    # 0.5 x 1.2 = 0.6 kg/kWh, its own work emitting nothing more here.
    from OpenPinch.analysis.targeting.utilities import accounted_emission_factor

    with open(_BASIC) as handle:
        data = json.load(handle)
    cooling = data["utilities"][1]
    cooling["emission_factor"] = 0.5
    data["utilities"].append(
        {
            **cooling,
            "name": "R",
            "t_supply": -10.0,
            "t_target": -9.9,
            "price": 20.0,
            "emission_factor": 0.0,
        }
    )
    data["options"] = {"ENV_TEMPERATURE": 5.0}

    zone = PinchProblem(data)._require_prepared_root_zone()

    (refrigeration,) = [u for u in zone.cold_utilities if u.name == "R"]
    assert accounted_emission_factor(refrigeration, 0) == pytest.approx(0.6)


def test_heat_priced_at_ambient_carries_the_rejectors_carbon():
    # Hot water raised at 50 to 60 C, emitting nothing itself, costs the
    # ambient price: its heat leaves through CW, at 0.5 kg/kWh. At 100 $/t
    # every kW of cooling then carries 50 $/MWh of carbon.
    with open(_BASIC) as handle:
        data = json.load(handle)
    cooling = data["utilities"][1]
    cooling["emission_factor"] = 0.5
    data["utilities"].append(
        {
            **cooling,
            "name": "HW",
            "t_supply": 50.0,
            "t_target": 60.0,
            "price": 5.0,
            "emission_factor": 0.0,
        }
    )
    data["options"] = {"ENV_TEMPERATURE": 5.0, "COSTING_CARBON_PRICE": 100.0}

    target = PinchProblem(data).target.direct_heat_integration()

    (raised,) = [u for u in target.cold_utilities if u.name == "HW"]
    cooled = sum(float(u.heat_flow.to("kW").value) for u in target.cold_utilities)
    at_price = sum(
        float(u.utility_cost[0])
        for u in [*target.hot_utilities, *target.cold_utilities]
    )
    assert float(raised.heat_flow.to("kW").value) > 0.0
    assert target.utility_cost - at_price == pytest.approx(50.0 * cooled / 1000.0)


def test_a_direct_targets_utility_cost_prices_its_carbon():
    # HU draws 750 kW at 0.2 kg/kWh: at 100 $/t its carbon is 20 $/MWh,
    # 15 $/h more.
    base = _basic().target.direct_heat_integration().utility_cost

    priced = (
        _basic(COSTING_CARBON_PRICE=100.0).target.direct_heat_integration().utility_cost
    )

    assert priced - base == pytest.approx(15.0, rel=1e-6)


def test_a_direct_target_reports_its_utilities_emissions():
    # 750 kW of HU at 0.2 kg/kWh over 8300 h: 1245 t/y.
    target = _basic().target.direct_heat_integration()

    emissions = getattr(target, "utility_emissions", None)
    reported = None if emissions is None else emissions.to("t/y").value
    assert reported == pytest.approx(1245.0, rel=1e-6)


def test_a_direct_targets_results_row_reports_its_emissions():
    problem = _basic()
    problem.target.direct_heat_integration()

    reported = [
        getattr(row, "utility_emissions", None) for row in problem.results.targets
    ]
    assert [None if r is None else r.to("t/y").value for r in reported] == [
        pytest.approx(1245.0, rel=1e-6)
    ]


def test_an_area_targets_total_cost_prices_its_carbon():
    # 15 $/h of carbon over the operating year.
    def total(problem):
        return float(problem.target.heat_exchanger_area_and_cost().total_cost)

    base = total(_basic())
    priced = total(_basic(COSTING_CARBON_PRICE=100.0))

    assert priced - base == pytest.approx(15.0 * 8300.0, rel=1e-6)


def test_a_total_site_targets_utility_cost_prices_its_carbon():
    # Every zonal site utility costs 30 $/MWh; at 0.1 kg/kWh and 100 $/t
    # each MWh drawn costs 10 $ more, a third of its price.
    def cost(**options):
        with open("OpenPinch/tutorials/sample_cases/zonal_site.json") as handle:
            data = json.load(handle)
        for utility in data["utilities"]:
            utility["emission_factor"] = 0.1
        data.setdefault("options", {}).update(options)
        return PinchProblem(data).target.total_site_heat_integration().utility_cost

    base = cost()

    assert base > 0.0
    assert cost(COSTING_CARBON_PRICE=100.0) == pytest.approx(base * 4.0 / 3.0)


def test_a_total_site_target_reports_its_utilities_emissions():
    # Every utility at 30 $/MWh and 0.1 kg/kWh: the duty drawn is the
    # cost over 30 $/MWh, emitting 0.1 kg/kWh for 8300 h.
    with open("OpenPinch/tutorials/sample_cases/zonal_site.json") as handle:
        data = json.load(handle)
    for utility in data["utilities"]:
        utility["emission_factor"] = 0.1

    target = PinchProblem(data).target.total_site_heat_integration()

    drawn = target.utility_cost * 1000.0 / 30.0
    emissions = getattr(target, "utility_emissions", None)
    reported = None if emissions is None else emissions.to("t/y").value
    assert reported == pytest.approx(drawn * 0.1 * 8300.0 / 1000.0)


def test_a_periods_target_reports_that_periods_emissions():
    # 1,000 kW and then 3,000 kW of heat at 0.2 kg/kWh over 8,300 h: 1,660
    # and 4,980 t/y. Read from the first period's duty, both are 1,660.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 120.0,
                    "heat_flow": {"values": [1000.0, 3000.0], "unit": "kW"},
                }
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "t_supply": 200.0,
                    "t_target": 199.0,
                    "price": 40.0,
                    "emission_factor": 0.2,
                }
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["low", "high"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
                "COSTING_ANNUAL_OP_TIME": 8300.0,
            },
        },
        project_name="Site",
    )

    emitted = {
        period: problem.target.direct_heat_integration(
            period_id=period
        ).utility_emissions.to("t/y")
        for period in ("low", "high")
    }

    assert emitted["low"].value == pytest.approx(1660.0, rel=1e-6)
    assert emitted["high"].value == pytest.approx(4980.0, rel=1e-6)


def test_a_subzone_aggregate_sums_its_childrens_emissions():
    # Every utility at 0.1 kg/kWh: the children's emissions are the duty
    # the aggregate holds at 0.1 kg/kWh over 8300 h.
    from OpenPinch.domain.enums import TargetType

    with open("OpenPinch/tutorials/sample_cases/zonal_site.json") as handle:
        data = json.load(handle)
    for utility in data["utilities"]:
        utility["emission_factor"] = 0.1
    problem = PinchProblem(data)
    problem.target.total_site_heat_integration()
    zone = problem._require_prepared_root_zone()

    aggregate = zone.targets[TargetType.SA.value]
    drawn = sum(
        float(u.heat_flow.to("kW").value)
        for u in [*aggregate.hot_utilities, *aggregate.cold_utilities]
    )
    emissions = aggregate.utility_emissions
    reported = None if emissions is None else emissions.to("t/y").value
    assert drawn > 0.0
    assert reported == pytest.approx(drawn * 0.1 * 8300.0 / 1000.0)


def test_a_heat_pump_targets_residual_utility_cost_prices_its_carbon():
    # The cooling utility alone emits, so the heat pump's own prices, and so
    # its design, do not change; its residual cooling costs 10 $/MWh more.
    def target(**options):
        with open(_BASIC) as handle:
            data = json.load(handle)
        data["utilities"][1]["emission_factor"] = 0.1
        data.setdefault("options", {}).update(options)
        return PinchProblem(data).target.carnot_heat_pump(
            # No lift limit, so a one-evaluation search finds a heat pump.
            options={"HPR_MAX_CARNOT_LIFT": None},
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=1,
        )

    base = target()
    priced = target(COSTING_CARBON_PRICE=100.0)
    cooling = sum(float(u.heat_flow.to("kW").value) for u in base.cold_utilities)

    assert cooling > 0.0
    assert priced.utility_cost - base.utility_cost == pytest.approx(
        10.0 * cooling / 1000.0
    )


def test_a_heat_pump_target_reports_its_residual_utilities_emissions():
    # CU at 0.1 kg/kWh: its residual cooling over 8300 h.
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][1]["emission_factor"] = 0.1
    target = PinchProblem(data).target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    cooling = sum(float(u.heat_flow.to("kW").value) for u in target.cold_utilities)
    emissions = getattr(target, "utility_emissions", None)
    reported = None if emissions is None else emissions.to("t/y").value
    assert cooling > 0.0
    assert reported == pytest.approx(cooling * 0.1 * 8300.0 / 1000.0)


def test_a_residual_utility_targets_cost_prices_its_carbon():
    # Every utility at 0.1 kg/kWh by default: at 100 $/t each MWh the
    # residual case draws costs 10 $ more.
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["options"] = {
        "COSTING_UTILITY_EMISSION_FACTOR": 0.1,
        "COSTING_CARBON_PRICE": 100.0,
    }
    problem = PinchProblem(data)
    hp = problem.target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )
    residual = problem.residual_utility(base_target=hp)

    target = residual.target.direct_heat_integration()
    utilities = [*target.hot_utilities, *target.cold_utilities]
    drawn = sum(float(u.heat_flow.to("kW").value) for u in utilities)
    at_price = sum(float(u.utility_cost[0]) for u in utilities)

    assert drawn > 0.0
    assert target.utility_cost - at_price == pytest.approx(10.0 * drawn / 1000.0)


def test_a_residual_utility_target_reports_its_emissions():
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["options"] = {"COSTING_UTILITY_EMISSION_FACTOR": 0.1}
    problem = PinchProblem(data)
    hp = problem.target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    target = problem.residual_utility(base_target=hp).target.direct_heat_integration()

    drawn = sum(
        float(u.heat_flow.to("kW").value)
        for u in [*target.hot_utilities, *target.cold_utilities]
    )
    emissions = getattr(target, "utility_emissions", None)
    reported = None if emissions is None else emissions.to("t/y").value
    assert drawn > 0.0
    assert reported == pytest.approx(drawn * 0.1 * 8300.0 / 1000.0)


@pytest.mark.parametrize(
    "key", ["COSTING_CARBON_PRICE", "COSTING_UTILITY_EMISSION_FACTOR"]
)
def test_a_per_call_carbon_option_is_refused(key):
    # Raised by the Codex review of #770: the ambient rejector is ranked,
    # and given factors filled in, when the problem is loaded, so a per-call
    # override left a stale rejector and factors.
    with pytest.raises(ValueError, match="update_options"):
        _basic().target.direct_heat_integration(options={key: 0.5})
