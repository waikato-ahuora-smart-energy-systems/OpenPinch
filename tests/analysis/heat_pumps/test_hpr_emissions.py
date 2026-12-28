"""Heat pump emissions, reported in t CO2/y (decided 2026-12-14)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.domain.value import Value


def test_the_hot_utilitys_emission_factor_is_weighted_by_its_duty():
    # 30 kW at 0.2 kg/kWh and 10 kW at 0: 0.15 kg/kWh drawn.
    from OpenPinch.analysis.heat_pumps.common.prices import drawn_emission_factor

    utilities = [
        SimpleNamespace(
            price=Value(100.0, "$/MWh"),
            heat_flow=Value(30.0, "kW"),
            emission_factor=0.2,
        ),
        SimpleNamespace(
            price=Value(80.0, "$/MWh"),
            heat_flow=Value(10.0, "kW"),
            emission_factor=0.0,
        ),
    ]

    assert drawn_emission_factor(utilities) == pytest.approx(0.15)


def test_a_periods_emission_factor_counts_for_its_share_of_the_year():
    # The same 100 kW at 0.10 kg/kWh for 90 % of the year and at 0.30 for
    # 10 %: 0.12 kg/kWh drawn, where equal periods give 0.20.
    from OpenPinch.analysis.heat_pumps.common.prices import drawn_emission_factor

    steam = SimpleNamespace(
        price=Value(30.0, "$/MWh"),
        heat_flow=Value([100.0, 100.0], "kW"),
        emission_factor=(0.10, 0.30),
    )

    assert drawn_emission_factor([steam], weights=(0.9, 0.1)) == pytest.approx(0.12)


def test_with_no_duty_drawn_the_factor_is_the_drawn_prices_fallbacks():
    # 5 $/MWh in both periods at 0.2 and then 0 kg/kWh, carbon at 100 $/t:
    # the drawn price falls back to the second period's 5 $/MWh (the first
    # costs 25), so the factor is that period's 0, not the first period's.
    from OpenPinch.analysis.heat_pumps.common.prices import (
        drawn_emission_factor,
        drawn_price,
    )

    utilities = [
        SimpleNamespace(
            price=Value([5.0, 5.0], "$/MWh"),
            heat_flow=Value([0.0, 0.0], "kW"),
            emission_factor=(0.2, 0.0),
        )
    ]

    assert drawn_price(utilities, carbon_price=100.0) == pytest.approx(5.0)
    assert drawn_emission_factor(utilities, carbon_price=100.0) == pytest.approx(0.0)


def test_a_periods_heat_factor_falls_back_as_its_heat_price_does():
    # No duty drawn. Gas at 10 $/MWh and 0.5 kg/kWh costs 60 at 100 $/t,
    # electric heat at 20 and 0 costs 20: the heat price falls back to the
    # electric heat, so the factor is its 0, not the gas's 0.5.
    from OpenPinch.analysis.heat_pumps.common.prices import (
        period_heat_emission_factor,
        period_heat_price,
    )

    target = SimpleNamespace(
        hot_utilities=[
            SimpleNamespace(
                price=Value(10.0, "$/MWh"),
                heat_flow=Value(0.0, "kW"),
                emission_factor=0.5,
            ),
            SimpleNamespace(
                price=Value(20.0, "$/MWh"),
                heat_flow=Value(0.0, "kW"),
                emission_factor=0.0,
            ),
        ]
    )

    assert period_heat_price(target, 0, 1, carbon_price=100.0) == pytest.approx(20.0)
    assert period_heat_emission_factor(
        target, 0, 1, carbon_price=100.0
    ) == pytest.approx(0.0)


def test_a_vapour_result_reports_its_emissions_in_tonnes_a_year():
    # 40 kW of electricity at 0.4, 100 kW of hot utility at 0.2 and 100 kW
    # rejected to air, charged as cooling water, at 0.01 kg/kWh, for 8300 h:
    # (16 + 20 + 1) kg/h x 8300 h = 307.1 t/y.
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common import shared as hp_shared
    from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState
    from OpenPinch.domain.stream_collection import StreamCollection

    from .helpers import _base_args

    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        ele_emission_factor=0.4,
        heat_emission_factor=0.2,
        cooling_water_emission_factor=0.01,
        refrigeration_emission_factor=0.3,
    )

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(Q_amb_hot=0.0, Q_amb_cold=0.0),
        work=40.0,
        work_arr=np.array([40.0]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
    )

    assert result.hpr_emissions.to("t/y").value == pytest.approx(307.1)


def test_a_carnot_result_reports_its_emissions_in_tonnes_a_year():
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common import shared as hp_shared
    from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    from .helpers import _base_args

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        ele_emission_factor=0.4,
        heat_emission_factor=0.2,
        cooling_water_emission_factor=0.01,
        refrigeration_emission_factor=0.3,
    )

    result = hp_shared.evaluate_carnot_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            T_cond=np.array([100.0]),
            T_evap=np.array([60.0]),
        ),
        w_net=10.0,
        w_hpr=np.array([10.0]),
        Q_cond_total=np.array([40.0]),
        Q_evap_total=np.array([30.0]),
    )

    kg_per_hour = (
        10.0 * 0.4
        + result.Q_ext_heat * 0.2
        + (result.Q_cooling_water + result.Q_amb_cold) * 0.01
        + result.Q_refrigeration * 0.3
    )
    assert result.hpr_emissions.to("t/y").value == pytest.approx(
        kg_per_hour * args.annual_op_time / 1000.0
    )


def test_a_shared_design_weights_its_emissions_over_the_year():
    # 100 and 300 t/y at weights 1 and 3, with idle periods weighing 4 more
    # that emit nothing from the machine: (100 + 900) / 8.
    from OpenPinch.analysis.heat_pumps import optimisation_adapter as adapter

    from .test_optimisation_adapter import _result

    weighted, _ = adapter.aggregate_hpr_period_results(
        {
            "p0": _result(1.0).with_updates(hpr_emissions=Value(100.0, "t/y")),
            "p1": _result(1.0).with_updates(hpr_emissions=Value(300.0, "t/y")),
        },
        [1.0, 3.0],
        idle_weight=4.0,
    )

    assert weighted.hpr_emissions.to("t/y").value == pytest.approx(125.0)


def test_a_target_takes_its_hot_utilitys_emission_factor_from_the_case(monkeypatch):
    import json

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    class Stop(Exception):
        pass

    seen = []

    def handler(args, **_kwargs):
        seen.append(args.heat_emission_factor)
        raise Stop

    monkeypatch.setattr(service, "_placement_handler", lambda _cycle: handler)
    with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2

    with pytest.raises(Stop):
        PinchProblem(data).target.carnot_heat_pump()

    assert seen == [pytest.approx(0.2)]


def test_a_shared_design_takes_its_hot_utility_emission_factor_from_the_case(
    monkeypatch,
):
    import json

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    class Stop(Exception):
        pass

    seen = []

    def capture(*, period_cases, **_kwargs):
        seen.extend(case.solver_case.args.heat_emission_factor for case in period_cases)
        raise Stop

    monkeypatch.setattr(service, "get_multiperiod_hpr_targets", capture)
    case = "OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    with open(case) as handle:
        data = json.load(handle)
    for utility in data["utilities"]:
        utility["emission_factor"] = 0.2

    with pytest.raises(Stop):
        PinchProblem(data).target.carnot_heat_pump(
            period_id="base", options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}
        )

    assert seen and all(factor == pytest.approx(0.2) for factor in seen)


def test_a_target_output_reports_its_emissions():
    from OpenPinch.analysis.heat_pumps import optimisation_adapter as adapter
    from OpenPinch.domain.stream_collection import StreamCollection

    from .test_optimisation_adapter import _result

    output = adapter.translate_hpr_output(
        _result(1.0).with_updates(
            amb_streams=StreamCollection(), hpr_emissions=Value(12.0, "t/y")
        )
    )

    assert output.hpr_emissions.to("t/y").value == pytest.approx(12.0)


def test_a_heat_pump_target_reports_its_emissions(monkeypatch):
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    placement = service._placement_handler

    def handler(args, **kwargs):
        result = placement(args.hpr_type)(args, **kwargs)
        return result.with_updates(hpr_emissions=Value(12.0, "t/y"))

    monkeypatch.setattr(service, "_placement_handler", lambda _cycle: handler)

    target = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json"
    ).target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    assert target.hpr_emissions == Value(12.0, "t/y")


def test_a_heat_pump_targets_results_report_its_emissions(monkeypatch):
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    placement = service._placement_handler

    def handler(args, **kwargs):
        result = placement(args.hpr_type)(args, **kwargs)
        return result.with_updates(hpr_emissions=Value(12.0, "t/y"))

    monkeypatch.setattr(service, "_placement_handler", lambda _cycle: handler)
    problem = PinchProblem("OpenPinch/tutorials/sample_cases/basic_pinch.json")
    problem.target.carnot_heat_pump(
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    reported = [
        getattr(row, "hpr_emissions", None)
        for row in problem.results.targets
        if getattr(row, "hpr_cycle", None)
    ]
    assert reported == [Value(12.0, "t/y")]


def test_target_inputs_carry_every_utilitys_emission_factor():
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
    from OpenPinch.domain.configuration import Configuration

    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(
            options={
                "COSTING_ELE_EMISSION_FACTOR": 0.4,
                "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": 0.01,
                "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": 0.3,
            }
        ),
        heat_emission_factor=0.2,
    )

    assert (
        args.heat_emission_factor,
        args.ele_emission_factor,
        args.cooling_water_emission_factor,
        args.refrigeration_emission_factor,
    ) == (0.2, 0.4, 0.01, 0.3)
