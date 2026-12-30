"""A case with a turbine pays for steam what its power leaves of it (row S2.5)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks import service as network_services
from OpenPinch.analysis.heat_exchanger_networks import site as site_networks
from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
    heat_pump_targets,
    search,
)
from OpenPinch.analysis.heat_exchanger_networks.site import levels as site_levels
from OpenPinch.analysis.heat_pumps import service as heat_pump_service
from OpenPinch.analysis.heat_pumps.common.bill import case_bill
from OpenPinch.analysis.power.steam_price import SteamMain, steam_level_price
from OpenPinch.application._problem.accessors import design
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.application.workflows.residual_utility import create_hpr_residual_case
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain.enums import TargetType
from tests.support.search import give_heat_pump_design


def _stream(name, supply, target, heat, zone="P"):
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, side, supply, target, price, **more):
    return {
        "name": name,
        "type": side,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": 0.0,
        "dt_cont": 5.0,
        "htc": 1.0,
        "price": price,
        **more,
    }


_HP = _utility("HP", "Hot", 250.0, 249.9, 40.0)
_LP = _utility("LP", "Hot", 180.0, 179.9, 40.0)
_WATER = _utility("CW", "Cold", 20.0, 25.0, 5.0)


def _case(streams, utilities, **options):
    options = {"POWER_TURBINE_WORK_ENABLED": True, **options}
    return PinchProblem(
        {"streams": streams, "utilities": utilities, "options": options}
    )


def _prices(problem):
    return {
        u.name: pytest.approx(float(u.price.value), abs=1e-9)
        for u in problem.master_zone.hot_utilities
    }


@pytest.mark.parametrize("enabled", [True, False])
def test_only_steam_is_priced_at_its_power_and_only_with_a_turbine(enabled):
    # A hot water loop and hot oil keep the prices that they are given.
    water = _utility("Loop", "Hot", 95.0, 75.0, 20.0)
    oil = _utility("Oil", "Hot", 390.0, 370.0, 70.0)

    problem = _case(
        [_stream("C", 20.0, 350.0, 1000.0)],
        [_HP, _LP, water, oil, _WATER],
        POWER_TURBINE_WORK_ENABLED=enabled,
    )

    mains = [SteamMain(249.9, 40.0, 0.0), SteamMain(179.9, 40.0, 0.0)]
    config = problem.master_zone.config
    high, low = (steam_level_price(main.temperature, mains, config) for main in mains)
    assert _prices(problem) == {"HP": high[0], "LP": low[0], "Loop": 20.0, "Oil": 70.0}
    assert (low[0] < high[0] < 40.0) is enabled


def _limited(utility, *limits):
    return utility | {"maximum_heat_flow": {"values": list(limits), "unit": "kW"}}


def test_a_main_with_a_limit_prices_no_other_level():
    # HP at 20 $/MWh may give 100 kW by day, and is not there by night. Power
    # at 15 pays for no turbine. LP cost 20 $/MWh too, as if 100 kW of HP could
    # feed all of it, and each period 20.00 $/h.
    problem = _case(
        [_stream("C", 20.0, 150.0, 1000.0)],
        [_limited(_HP | {"price": 20.0}, 100.0, 0.0), _LP, _WATER],
        POWER_ELE_PRICE=15.0,
        PROBLEM_PERIOD_IDS=["day", "night"],
    )

    bills = [
        float(problem.target.direct_heat_integration(period_id=period).utility_cost)
        for period in ("day", "night")
    ]

    assert bills == pytest.approx([0.1 * 20.0 + 0.9 * 40.0, 40.0])


def test_oil_hotter_than_steam_can_condense_is_no_steam_main():
    # The oil gives its heat within 1 K at 389.5 degC, above water's critical
    # point, so no valve lets it down to the steam mains at 40 $/MWh. They cost
    # what the oil does, 25. Power at 30 pays for no turbine.
    oil = _utility("Oil", "Hot", 390.0, 389.5, 25.0)

    problem = _case(
        [_stream("C", 20.0, 300.0, 10000.0)],
        [oil, _HP, _LP, _WATER],
        POWER_ELE_PRICE=30.0,
    )

    assert _prices(problem) == {"Oil": 25.0, "HP": 40.0, "LP": 40.0}


@pytest.mark.parametrize("heat", [1e3, 1e4, 1e5])
def test_steam_has_one_price_whatever_the_case_draws_of_it(heat):
    # The default model, Medina-Flores, makes 0.021, 0.144 and 0.192 kWh of
    # power per kWh of heat at 1, 10 and 100 MW, as it has a no-load loss. The
    # price takes one more kWh, 0.198: 1.198 x 40 - 19.8 at 180 degC.
    steam = _utility("Steam", "Hot", 180.5, 180.0, 40.0)

    problem = _case([_stream("C", 20.0, 150.0, heat)], [steam, _WATER])
    target = problem.target.direct_heat_integration()

    drawn = next(u for u in target.hot_utilities if u.name == "Steam")
    assert float(drawn.heat_flow.value) == pytest.approx(heat)
    assert float(drawn.price.value) == pytest.approx(28.129, abs=1e-3)


def test_each_period_pays_and_emits_what_its_steam_does():
    # A kWh of heat at 180 degC leaves 0.19785 kWh of power, and 0.8 of it with
    # a mechanical efficiency of 0.8: w = 0.15828. Steam at 40 and 60 $/MWh and
    # 0.2 kg/kWh then costs 1 + w of itself less w of power at 100 and 0.4.
    # 1,000 kW emit 200 - 200 w kg/h, at 50 $/t, over 1,000 h/y.
    steam = _utility("Steam", "Hot", 180.5, 180.0, None, emission_factor=0.2)
    steam["price"] = {"values": [40.0, 60.0], "unit": "$/MWh"}
    problem = _case(
        [_stream("C", 20.0, 150.0, 1000.0)],
        [steam, _WATER],
        POWER_ETA_MECH=0.8,
        COSTING_CARBON_PRICE=50.0,
        COSTING_ELE_EMISSION_FACTOR=0.4,
        COSTING_ANNUAL_OP_TIME=1000.0,
        PROBLEM_PERIOD_IDS=["day", "night"],
    )

    day, night = _bill(problem, period_id="day"), _bill(problem, period_id="night")

    power = 0.15828
    emitted = 200.0 - 200.0 * power
    assert day == pytest.approx(
        (40.0 - 60.0 * power + 0.05 * emitted, emitted), abs=2e-3
    )
    assert night == pytest.approx(
        (60.0 - 40.0 * power + 0.05 * emitted, emitted), abs=2e-3
    )


def _bill(problem, **call):
    target = problem.target.direct_heat_integration(**call)
    return float(target.utility_cost), float(target.utility_emissions.value)


@pytest.mark.parametrize(
    "option",
    [
        {"POWER_ELE_PRICE": 0.0},
        {"POWER_TURB_P_IN": 60.0},
        {"POWER_TURB_T_IN": 500.0},
        {"POWER_MIN_EFF": 0.95},
        {"POWER_ETA_MECH": 0.8},
        {"COSTING_ELE_EMISSION_FACTOR": 0.6},
    ],
)
def test_an_option_of_one_call_prices_the_steam_of_that_call_only(option):
    # Superheated high pressure steam, whose segments have prices of their own.
    parts = [
        {"t_supply": 300.0, "t_target": 250.0, "heat_flow": 5.0, "price": 44.0},
        {"t_supply": 250.0, "t_target": 249.9, "heat_flow": 95.0, "price": 40.0},
    ]
    high = {"name": "HP", "type": "Hot", "dt_cont": 5.0, "htc": 1.0}
    mains = [
        main | {"emission_factor": 0.2} for main in (high | {"segments": parts}, _LP)
    ]
    case = [_stream("C", 20.0, 240.0, 40000.0)], [*mains, _WATER]
    problem = _case(*case, COSTING_CARBON_PRICE=50.0)
    before = _bill(problem)

    called = _bill(problem, options=option)

    set_in_the_case = _bill(_case(*case, COSTING_CARBON_PRICE=50.0, **option))
    assert called == pytest.approx(set_in_the_case)
    assert called != pytest.approx(before)
    # A second call of a case differs from its first in the last digit.
    assert _bill(problem) == pytest.approx(before, rel=1e-12)


_ANOTHER_TURBINE = [{"POWER_ELE_PRICE": 0.0}, {"POWER_TURB_P_IN": 60.0}]


@pytest.mark.parametrize("option", _ANOTHER_TURBINE)
def test_a_later_call_does_not_stand_on_steam_priced_for_another_turbine(option):
    # Exergy stands on the heat target it finds, unless its settings differ.
    case = [_stream("C", 20.0, 240.0, 40000.0)], [_HP, _LP, _WATER]
    problem = _case(*case)
    problem.target.all_heat_integration(options=option)

    exergy = problem.target.exergy()

    expected = _case(*case).target.exergy()
    assert float(exergy.utility_cost) == pytest.approx(float(expected.utility_cost))


@pytest.mark.parametrize("option", _ANOTHER_TURBINE)
def test_a_process_priced_for_another_turbine_ends_its_sites_target(option):
    # A site's target stands on its processes', while their settings are its own.
    streams = [
        _stream("C", 20.0, 170.0, 1000.0, zone="A"),
        _stream("H", 230.0, 200.0, 500.0, zone="B"),
    ]
    problem = _case(streams, [_HP, _LP, _WATER])
    problem.target.total_site_heat_integration()

    problem.target.direct_heat_integration(zone="A")
    assert TargetType.II.value in problem.master_zone.targets
    problem.target.direct_heat_integration(zone="A", options=option)

    assert TargetType.II.value not in problem.master_zone.targets


def _solves_its_targets(problem, *_args, **_kwargs):
    # A design's search, as far as the case is concerned: a target in it
    # leaves the case a new tree of zones.
    problem.target.direct_heat_integration()
    network = SimpleNamespace(exchangers=())
    return SimpleNamespace(frontier=(), network=network, model_copy=dict)


def test_a_design_leaves_the_case_its_own_price_of_steam(monkeypatch):
    monkeypatch.setattr(
        network_services,
        "heat_exchanger_network_pinch_design_method_service",
        _solves_its_targets,
    )
    problem = _case([_stream("C", 20.0, 240.0, 40000.0)], [_HP, _LP, _WATER])
    own = _prices(problem)

    problem.design.pinch_design(options={"POWER_ELE_PRICE": 0.0})

    assert _prices(problem) == own


@pytest.mark.parametrize(
    "module, service, method",
    [
        (heat_pump_targets, "retrofit_heat_pumps", "retrofit_heat_pumps"),
        (search, "run_retrofit_search", "retrofit"),
    ],
)
def test_a_retrofit_leaves_the_case_its_own_price_of_steam(
    monkeypatch, module, service, method
):
    monkeypatch.setattr(module, service, _solves_its_targets)
    problem = _case([_stream("C", 20.0, 240.0, 40000.0)], [_HP, _LP, _WATER])
    own = _prices(problem)

    existing = {"exchangers": []}
    getattr(problem.design, method)(existing, options={"POWER_ELE_PRICE": 0.0})

    assert _prices(problem) == own


@pytest.mark.parametrize(
    "option", [*_ANOTHER_TURBINE, {"COSTING_ANNUAL_OP_TIME": 4000.0}]
)
def test_a_sites_joined_networks_are_priced_at_the_calls_own_options(
    monkeypatch, option
):
    # The prices that the site balance of the processes' networks is given.
    network = SimpleNamespace(
        exchangers=(), summary_metrics={"dt_cont_multiplier": 1.0}
    )
    monkeypatch.setattr(
        site_networks, "joined_process_networks", lambda *_args, **_kwargs: [network]
    )
    given = []

    def system(arrays, **_kwargs):
        given.append(list(arrays.arrays["hu_cost_period"][0]))

    def unbalanced(*_args):
        raise ValueError("no balance is asked for here")

    monkeypatch.setattr(site_levels, "site_utility_system", system)
    monkeypatch.setattr(site_levels, "priced_by_site_balance", unbalanced)
    streams = [_stream("C", 20.0, 240.0, 4000.0), _stream("H", 120.0, 50.0, 1000.0)]
    case = streams, [_HP, _LP, _WATER]

    for problem, call in ((_case(*case), option), (_case(*case, **option), {})):
        problem.design._joined_outcomes({}, {}, [], call, skip_unbalanced=True)

    called, set_in_the_case = given
    assert called == pytest.approx(set_in_the_case)


@pytest.mark.parametrize("option", _ANOTHER_TURBINE)
def test_a_designs_heat_pump_saves_steam_at_the_price_of_the_call(monkeypatch, option):
    # The heat pump is billed the steam it saves at that steam's price. No
    # network is made here, and no machine sought.
    prices = []

    def billed(*args, **kwargs):
        prices.append(case_bill(*args, **kwargs).hot_rates[:, 0].tolist())
        raise HPRTargetingError("billed", diagnostics=None)

    def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(heat_pump_service, "case_bill", billed)
    monkeypatch.setattr(design.DesignAccessor, "heat_exchanger_network", nothing)
    monkeypatch.setattr(heat_pump_design, "heat_pump_design_view", nothing)
    streams = [_stream("C", 20.0, 240.0, 4000.0), _stream("H", 120.0, 50.0, 1000.0)]
    case = streams, [_HP, _LP, _WATER]

    for problem, call in ((_case(*case), option), (_case(*case, **option), {})):
        with pytest.warns(UserWarning, match="No heat pump network .*: billed"):
            heat_pump_design.design_with_heat_pump(
                problem,
                {"load": {"fraction": 0.5}},
                cost_per_kw=1.0,
                multipliers=[1.0],
                arguments={"options": call},
            )

    called, set_in_the_case = prices
    assert called == pytest.approx(set_in_the_case)


def test_the_efficiency_of_a_model_that_a_call_names_does_not_price_steam():
    # The default model prices low pressure steam at 28.12 $/MWh, dearer than
    # the loop. At an efficiency of 0.95 the steam would cost 25.01.
    loop = _utility("Loop", "Hot", 95.0, 75.0, 27.0)
    problem = _case([_stream("C", 20.0, 60.0, 1000.0)], [_LP, loop, _WATER])

    target = problem.target.isentropic_cogeneration(efficiency=0.95)

    drawn = {u.name: float(u.heat_flow.value) for u in target.hot_utilities}
    assert drawn["Loop"] == pytest.approx(1000.0)


def test_hot_oil_keeps_the_price_of_each_of_its_segments():
    parts = [
        {"t_supply": 390.0, "t_target": 350.0, "heat_flow": 5.0, "price": 90.0},
        {"t_supply": 350.0, "t_target": 300.0, "heat_flow": 95.0, "price": 60.0},
    ]
    oil = {"name": "Oil", "type": "Hot", "dt_cont": 5.0, "htc": 1.0, "segments": parts}

    problem = _case([_stream("C", 20.0, 330.0, 1000.0)], [oil, _HP, _WATER])

    held = next(u for u in problem.master_zone.hot_utilities if u.name == "Oil")
    assert [float(part.price.value) for part in held.segments] == [90.0, 60.0]


def _cogeneration(enabled):
    mains = [main | {"emission_factor": 0.2} for main in (_HP, _LP)]
    problem = _case(
        [_stream("C", 20.0, 240.0, 40000.0)],
        [*mains, _WATER],
        POWER_TURBINE_WORK_ENABLED=enabled,
        COSTING_CARBON_PRICE=50.0,
        COSTING_ELE_EMISSION_FACTOR=0.4,
    )
    target = problem.target.cogeneration()
    return (
        float(target.utility_cost),
        float(target.utility_emissions.value),
        float(target.power_value_change.value),
        float(target.power_emissions_change.value),
    )


def test_a_cogeneration_target_counts_the_power_of_its_turbine_once():
    # It earns the power itself, so its steam is billed at the inlet's price.
    assert _cogeneration(enabled=True) == pytest.approx(_cogeneration(enabled=False))


def _before_and_after_cogeneration(call):
    """The $/h and t/y of the target that ``call`` makes on a fresh case, and
    after cogeneration of its process P."""

    def figures(cogeneration):
        mains = [main | {"emission_factor": 0.2} for main in (_HP, _LP)]
        problem = _case(
            [
                _stream("C", 20.0, 240.0, 3000.0),
                _stream("H", 120.0, 50.0, 4000.0),
                _stream("Hot", 230.0, 190.0, 1200.0, zone="Q"),
                _stream("C2", 20.0, 100.0, 300.0, zone="Q"),
            ],
            [*mains, _WATER],
            COSTING_HPR_ELE_PRICE=5.0,
        )
        if cogeneration:
            problem.target.cogeneration(zone="P")
        target = call(problem)
        return float(target.utility_cost), float(target.utility_emissions.value)

    return figures(False), figures(True)


def test_an_aggregate_after_cogeneration_pays_the_steam_its_own_price():
    # Cogeneration bills the steam at the turbine's inlet, as it earns the power
    # itself, and took the place of the target that the aggregate adds up.
    def aggregate(problem):
        problem.target.total_site_heat_integration()
        return problem.master_zone.targets[TargetType.SA.value]

    before, after = _before_and_after_cogeneration(aggregate)

    assert after == pytest.approx(before)


def test_a_heat_pump_after_cogeneration_saves_steam_at_its_own_price(monkeypatch):
    give_heat_pump_design(monkeypatch, (0.1, 0.45, 1.0))

    before, after = _before_and_after_cogeneration(
        lambda problem: problem.target.carnot_heat_pump(
            zone="P", load_fraction=0.3, condensers=1, evaporators=1
        )
    )

    assert after == pytest.approx(before)


def test_an_orc_after_cogeneration_leaves_the_steam_its_own_price():
    before, after = _before_and_after_cogeneration(
        lambda problem: problem.target.carnot_orc(zone="P")
    )

    assert after == pytest.approx(before)


def test_a_residual_case_does_not_take_the_power_off_a_second_time(monkeypatch):
    # Preparing the residual case prices its steam again, from what was given.
    give_heat_pump_design(monkeypatch, (0.45, 0.45, 1.0))
    superheat = {"t_supply": 300.0, "t_target": 250.0, "heat_flow": 5.0}
    condensing = {"t_supply": 250.0, "t_target": 249.9, "heat_flow": 95.0}
    main = {
        key: value
        for key, value in _HP.items()
        if key not in ("t_supply", "t_target", "heat_flow")
    }
    problem = _case(
        [_stream("C", 20.0, 240.0, 3000.0), _stream("H", 120.0, 50.0, 1000.0)],
        [main | {"segments": [superheat, condensing]}, _LP, _WATER],
        COSTING_HPR_ELE_PRICE=5.0,
    )
    machine = problem.target.carnot_heat_pump(
        load_fraction=0.3, condensers=1, evaporators=1
    )

    residual = create_hpr_residual_case(problem, base_target=machine)

    prices, given = (
        [
            float(part.price.value)
            for u in sorted(case.master_zone.hot_utilities, key=lambda u: u.name)
            for part in u.segments or (u,)
        ]
        for case in (residual, problem)
    )
    assert prices == pytest.approx(given)
