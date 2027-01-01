"""An option gives the same answer in a call as stored in the case."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks import service as network_services
from OpenPinch.analysis.heat_pumps import service as heat_pump_service
from OpenPinch.analysis.heat_pumps.common.bill import case_bill
from OpenPinch.application._problem.accessors import design
from OpenPinch.application._problem.accessors.target import TargetAccessor
from OpenPinch.application._problem.arguments import LOAD_TIME_OPTION_KEYS
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain.configuration_fields import CONFIG_FIELD_SPECS
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)


def _money(value) -> float:
    return float(getattr(value, "value", value))


def _limited_cooling(**options) -> PinchProblem:
    """1,100 kW to cool from 200 to 40 degC with 300 kW of cooling water and a
    chiller: the rest goes to the default cooler, or to the chiller."""
    streams = [
        ("H", 200.0, 40.0, 1900.0),
        ("C", 50.0, 150.0, 800.0),
    ]
    utilities = [
        {"name": "CW", "t_supply": 20.0, "t_target": 25.0, "price": 2.0},
        {"name": "Chill", "t_supply": 2.0, "t_target": 6.0, "price": 15.0},
    ]
    utilities[0]["maximum_heat_flow"] = 300.0
    common = {"dt_cont": 5.0, "htc": 1.0}
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": name,
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": duty,
                    **common,
                }
                for name, supply, target, duty in streams
            ],
            "utilities": [{"type": "Cold", **common, **u} for u in utilities],
            "options": options,
        }
    )


def test_a_target_made_for_another_ambient_is_not_used_again():
    """Nothing in the case cools at 0 degC outside but its own two utilities,
    and the turbine stands on the heat target of its own call."""
    alone = _limited_cooling().target.cogeneration()
    problem = _limited_cooling()
    problem.target.cogeneration(options={"ENV_TEMPERATURE": 0.0})

    later = problem.target.cogeneration()

    assert _money(later.utility_cost) == pytest.approx(
        _money(alone.utility_cost), abs=1e-6
    )


def test_a_call_keeps_its_prices_when_a_copy_of_the_zone_is_edited():
    """``master_zone`` is a copy, and its utilities' prices were the case's own."""
    options = {"COSTING_UTILITY_PRICE": 9.0}
    problem = _limited_cooling()
    before = problem.target.direct_heat_integration(options=options)

    problem.master_zone.utility_inputs.utilities[0].price = 999.0

    after = problem.target.direct_heat_integration(options=options)
    assert _money(after.utility_cost) == pytest.approx(_money(before.utility_cost))


def _steam_and_cooling(**options) -> PinchProblem:
    """Two steam mains, and cooling water for 100 of the 354 kW to cool: the
    rest goes to the default cooler or to the chiller."""
    streams = [
        ("H", 200.0, 40.0, 1900.0),
        ("C1", 50.0, 150.0, 800.0),
        ("C2", 80.0, 160.0, 2500.0),
        ("C3", 150.0, 230.0, 600.0),
    ]
    utilities = [
        ("HPS", "Hot", 250.0, 249.0, 40.0, 0.2, None),
        ("LPS", "Hot", 170.0, 169.0, 30.0, 0.2, None),
        ("CW", "Cold", 20.0, 25.0, 2.0, None, 100.0),
        ("Chill", "Cold", 2.0, 6.0, 15.0, None, None),
    ]
    stream_fields = ("name", "t_supply", "t_target", "heat_flow")
    utility_fields = ("name", "type", "t_supply", "t_target", "price")
    limits = ("emission_factor", "maximum_heat_flow")
    common = {"dt_cont": 5.0, "htc": 1.0}
    return PinchProblem(
        {
            "streams": [
                {"zone": "P", **common, **dict(zip(stream_fields, s, strict=True))}
                for s in streams
            ],
            "utilities": [
                {**common, **dict(zip(utility_fields + limits, u, strict=True))}
                for u in utilities
            ],
            "options": {"COSTING_CARBON_PRICE": 50.0, **options},
        }
    )


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("COSTING_CARBON_PRICE", 300.0),
        ("COSTING_UTILITY_EMISSION_FACTOR", 0.3),
        ("COSTING_UTILITY_PRICE", 120.0),
    ],
)
def test_an_option_that_prices_utilities_holds_in_a_call(option, value):
    """Each is read when the case's utilities are prepared: the default cooler
    at its price and factor, and steam at its carbon."""
    stored = _steam_and_cooling(**{option: value}).target.direct_heat_integration()
    problem = _steam_and_cooling()
    before = _money(problem.target.direct_heat_integration().utility_cost)

    target = problem.target.direct_heat_integration(options={option: value})

    assert _money(stored.utility_cost) != pytest.approx(before, abs=1.0)
    assert _money(target.utility_cost) == pytest.approx(
        _money(stored.utility_cost), abs=1e-6
    )


_CHILLED = {
    "streams": [("A", "H", 90.0, 8.0, 1500.0), ("A", "C", 40.0, 80.0, 300.0)],
    "utilities": [
        ("Steam", "Hot", 220.0, 219.0, 30.0),
        ("Water", "Cold", 22.0, 27.0, 2.0, None, 0.05),
        ("Tower", "Cold", 24.0, 29.0, 3.0),
        ("Chill", "Cold", 2.0, 6.0, 15.0),
    ],
}
_TWO_ZONES = {
    "streams": [
        ("A", "H", 200.0, 50.0, 3000.0),
        ("A", "C", 40.0, 140.0, 1000.0),
        ("B", "H", 120.0, 50.0, 800.0),
        ("B", "C", 60.0, 170.0, 1400.0),
    ],
    "utilities": [
        ("Steam", "Hot", 220.0, 219.0, 30.0),
        ("LP", "Both", 130.0, 129.0, 20.0, 300.0),
        ("Water", "Cold", 22.0, 27.0, 2.0, 400.0),
    ],
    "zone_tree": {
        "name": "Plant",
        "type": "Site",
        "children": [
            {"name": "A", "type": "Process Zone"},
            {"name": "B", "type": "Process Zone", "dt_cont_multiplier": 3.0},
        ],
    },
}


@pytest.mark.parametrize(
    ("case", "target", "options", "cost"),
    [
        (_CHILLED, "direct", {"COSTING_CARBON_PRICE": 200.0}, 17.354),
        (_TWO_ZONES, "total_site", {"COSTING_UTILITY_PRICE": 20.0}, 65.346),
    ],
    ids=["another cooler sets the price", "a zone with a wider approach"],
)
def test_utilities_made_again_for_a_call_are_those_of_the_case(
    case, target, options, cost
):
    """At that carbon price the tower is the cheapest cooler, whose price the rest
    of the cooling has, and a zone's multiplier widens its utilities' approach."""

    def records(kind: str, fields: str) -> list[dict]:
        common = {"dt_cont": 5.0, "htc": 1.0}
        return [common | dict(zip(fields.split(), row)) for row in case[kind]]

    def cost_of(stored: dict, called: dict) -> float:
        problem = PinchProblem(
            {
                "streams": records("streams", "zone name t_supply t_target heat_flow"),
                "utilities": records(
                    "utilities",
                    "name type t_supply t_target price maximum_heat_flow"
                    " emission_factor",
                ),
                "zone_tree": case.get("zone_tree"),
                "options": stored,
            }
        )
        run = getattr(problem.target, f"{target}_heat_integration")
        return _money(run(options=called).utility_cost)

    assert cost_of(options, {}) == pytest.approx(cost, abs=1e-3)
    assert cost_of({}, options) == pytest.approx(cost, abs=1e-3)


def test_the_targets_beside_a_design_are_those_of_the_case(monkeypatch):
    """A design over every period makes them once and leaves them on the problem:
    made at the options of its call, they were shown beside every later design."""

    def no_network(*_args, **_kwargs):
        raise StopIteration

    monkeypatch.setattr(design.DesignAccessor, "_run", no_network)
    problem = _limited_cooling(PROBLEM_PERIOD_IDS=["day", "night"])
    with pytest.raises(StopIteration):
        problem.design.heat_exchanger_network(
            design_basis="all", options={"COSTING_UTILITY_PRICE": 9.0}
        )

    shown = problem.period_results

    problem.target.all_periods.all_heat_integration()
    assert shown.keys() == problem.period_results.keys() != set()
    for period, results in problem.period_results.items():
        assert [_money(target.utility_cost) for target in shown[period].targets] == (
            pytest.approx([_money(target.utility_cost) for target in results.targets])
        )


def _cooled_by_the_default(*_args, **_kwargs):
    """A design's search, which here finds 100 kW on the default cooler."""
    network = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=[], coolers=[("H", "Cold Utility.CU")]
    )
    cooler = network.exchangers[0]
    state = cooler.period_states[0].model_copy(update={"duty": 100.0, "active": True})
    cooler = cooler.model_copy(update={"period_states": (state,)})
    network = network.model_copy(update={"exchangers": (cooler,)})
    return SimpleNamespace(network=network, ranked_networks=())


def test_a_design_emits_at_the_factor_of_its_call(monkeypatch):
    """Its networks are priced at the call's options, so what the design says
    of them is too: 100 kW over 8,300 h at 0.3 kg/kWh is 249 t/y."""
    monkeypatch.setattr(
        network_services,
        "heat_exchanger_network_pinch_design_method_service",
        _cooled_by_the_default,
    )
    problem = _limited_cooling()

    view = problem.design.pinch_design(options={"COSTING_UTILITY_EMISSION_FACTOR": 0.3})

    assert view.utility_emissions().value == pytest.approx(249.0)


@pytest.mark.parametrize(
    "option", [{"ENV_TEMPERATURE": 0.0}, {"DIRECT_UTILITY_ORDER": "temperature"}]
)
def test_a_designs_heat_pump_is_billed_at_the_ambient_of_its_call(monkeypatch, option):
    """It saves cooling at what the cooling costs in the call. No network is
    made here, and no machine sought."""
    prices = []

    def billed(*args, **kwargs):
        prices.append(case_bill(*args, **kwargs).cold.rates[:, 0].tolist())
        raise HPRTargetingError("billed", diagnostics=None)

    def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(heat_pump_service, "case_bill", billed)
    monkeypatch.setattr(design.DesignAccessor, "heat_exchanger_network", nothing)
    monkeypatch.setattr(heat_pump_design, "heat_pump_design_view", nothing)

    for problem, call in (
        (_steam_and_cooling(), option),
        (_steam_and_cooling(**option), {}),
    ):
        with pytest.warns(UserWarning, match="No heat pump network .*: billed"):
            heat_pump_design.design_with_heat_pump(
                problem,
                {"load": {"fraction": 0.5}},
                cost_per_kw=1.0,
                multipliers=[1.0],
                arguments={"options": call},
            )

    called, stored = prices
    assert called == pytest.approx(stored)


@pytest.mark.parametrize(
    ("option", "value"),
    [("COSTING_UTILITY_PRICE", 50.0), ("COSTING_UTILITY_EMISSION_FACTOR", 0.3)],
)
def test_a_designs_machine_rejects_heat_at_the_prices_of_its_call(option, value):
    """Beyond the 300 kW that the cooling water has room for, its heat leaves
    through the default cooler, at the price and the factor of the call."""
    machine = NetworkHeatPump(
        machine="HP",
        cycle="Cascade Carnot cycles",
        condenser_duty=500.0,
        evaporator_duty=400.0,
        work=100.0,
        cop=5.0,
        electricity_cost=0.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        rejected_heat=500.0,
        rejected_by_period=(500.0,),
    )
    network = HeatExchangerNetwork.from_structure(recovery=[], heaters=[], coolers=[])
    stored = _limited_cooling(**{option: value})
    costing = stored.master_zone.config.costing

    called, held = (
        heat_pump_design.rejecting_on(network, [machine], costing, problem)[0]
        for problem in (_limited_cooling(), stored)
    )

    assert called.rejected_heat_cost == pytest.approx(held.rejected_heat_cost)
    assert called.rejected_heat_emission_factor == pytest.approx(
        held.rejected_heat_emission_factor
    )


def test_a_machine_is_recorded_at_the_air_price_of_its_call(monkeypatch):
    """The record that a design starts from, before it has a network."""
    option = {"COSTING_UTILITY_PRICE": 50.0}
    stored = _limited_cooling(**option)
    rates = []

    def recorded(*_args, ambient, **_kwargs):
        rates.append(ambient)
        raise HPRTargetingError("recorded", diagnostics=None)

    monkeypatch.setattr(
        TargetAccessor,
        "heat_pump_and_refrigeration",
        lambda *_args, **_kwargs: SimpleNamespace(no_machine_reason=None),
    )
    monkeypatch.setattr(heat_pump_design, "heat_pump_record", recorded)

    for problem, call in ((_limited_cooling(), option), (stored, {})):
        with pytest.raises(HPRTargetingError, match="recorded"):
            heat_pump_design.heat_pump_design_case(
                problem,
                1.0,
                load={"fraction": 0.5},
                options=call,
                costing=stored.master_zone.config.costing,
            )

    called, held = rates
    assert called == held


def test_a_target_names_the_cooler_and_price_of_its_call():
    """Cooling is worth what heat to the default cooler costs, at 50 $/MWh."""
    option = {"COSTING_UTILITY_PRICE": 50.0}

    called = _limited_cooling().target.direct_heat_integration(options=option)
    stored = _limited_cooling(**option).target.direct_heat_integration()

    sinks = [
        target.provenance.effective_settings["AMBIENT_SINK"]
        for target in (called, stored)
    ]
    assert sinks[0] == sinks[1]


def test_a_fit_holds_the_utility_levels_of_its_call():
    """With nothing but the case's own two utilities to cool with at 0 degC
    outside, there is no default cooler to hold at a duty."""
    option = {"ENV_TEMPERATURE": 0.0}
    network = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=[], coolers=[]
    ).model_copy(update={"source_metadata": {"utility_level_targets": {"CW": []}}})
    held = {"HENS_EVOLUTION_LEVEL_HOLDS": "fixed"}

    called = _limited_cooling().design._period_level_targets(network, held | option)
    stored = _limited_cooling(**option).design._period_level_targets(network, held)

    assert called == stored


# What an option is set to where a tenth less than its default, or the other of
# two choices, would not change it or is no value of it.
_ANOTHER = {
    "COSTING_CARBON_PRICE": 300.0,
    "COSTING_HPR_ELE_PRICE": 40.0,
    "COSTING_UTILITY_EMISSION_FACTOR": 0.3,
    "DIRECT_UTILITY_ORDER": "temperature",
    "ENV_TEMPERATURE": 0.0,
}


def _another(name: str):
    default = CONFIG_FIELD_SPECS[name].default
    if name in _ANOTHER:
        return _ANOTHER[name]
    return (not default) if isinstance(default, bool) else default * 0.9


@pytest.mark.parametrize(
    "option",
    sorted(
        name
        for name, spec in CONFIG_FIELD_SPECS.items()
        if spec.group in {"costing", "direct", "environment", "process_mvr"}
        and name not in LOAD_TIME_OPTION_KEYS
        and isinstance(spec.default, int | float | str)
    ),
)
def test_each_option_costs_the_same_in_a_call_as_in_the_case(option):
    value = _another(option)
    stored = _steam_and_cooling(**{option: value}).target.cogeneration()

    target = _steam_and_cooling().target.cogeneration(options={option: value})

    assert _money(target.utility_cost) == pytest.approx(
        _money(stored.utility_cost), abs=1e-6
    )


@pytest.mark.parametrize("option", ["PROCESS_MVR_ETA_COMP", "PROCESS_MVR_ETA_MOTOR"])
def test_an_efficiency_of_a_process_mvr_is_refused_in_a_call(option):
    """The machine is solved when it is added, so a call left it out without a
    word; ``update_options`` solves it again."""
    with pytest.raises(ValueError, match=rf"{option}.*update_options"):
        _steam_and_cooling().target.direct_heat_integration(options={option: 0.6})


def test_a_call_prices_cooling_at_its_own_electricity_price():
    """Brine costs its work and the heat and work it rejects to ambient, and the
    work is its price over the price of electricity."""
    problem = PinchProblem("dairy_chilling_multiperiod.json")

    target = problem.target.direct_heat_integration(
        period_id="turndown", options={"COSTING_HPR_ELE_PRICE": 40.0}
    )

    assert _money(target.utility_cost) == pytest.approx(116.125, abs=1e-6)


@pytest.mark.parametrize(
    ("method", "figure"),
    [
        ("cogeneration", "power_value_change"),
        ("carnot_orc", "orc_total_annualized_cost_change"),
        ("total_site_heat_integration", "utility_cost"),
    ],
)
def test_power_is_worth_the_electricity_price_of_a_call(method, figure):
    """What an ORC and a turbine make, and with a turbine the steam that its
    power is taken from (the user, 1 January 2027: one price)."""
    one = {"COSTING_HPR_ELE_PRICE": 40.0}
    each = one | {"COSTING_ORC_ELE_PRICE": 40.0, "POWER_ELE_PRICE": 40.0}

    def figure_of(options, **case):
        problem = _steam_and_cooling(POWER_TURBINE_WORK_ENABLED=True, **case)
        return _money(getattr(getattr(problem.target, method)(**options), figure))

    named = figure_of({}, **each)

    assert figure_of({"options": one}) == pytest.approx(named, rel=1e-9)
    assert figure_of({}) != pytest.approx(named, rel=1e-3)
