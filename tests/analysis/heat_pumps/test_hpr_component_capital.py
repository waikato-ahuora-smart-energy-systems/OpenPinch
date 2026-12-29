"""Component capital: compressors, motors and plate exchangers (Ommen 2015).

Purchased equipment cost follows PEC = PEC_ref (X / X_ref)^a (Ommen et al.,
Int. J. Refrig. 2015, Table 4, 2013 EUR). Installed capital is 4.16 x PEC
(Bejan et al. 1996), scaled to the IEA HPT Annex 68 cost level.
"""

from __future__ import annotations

import CoolProp.CoolProp as CP
import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression as hp_cascade
from OpenPinch.analysis.heat_pumps.common.capital import (
    ANNEX_68_COST_AT_1_MW,
    REFERENCE_MACHINE,
    compressor_pec,
    exchanger_pec,
    installed_capital,
    matched_area,
    motor_pec,
)
from OpenPinch.analysis.heat_pumps.common.machine_capital import (
    machine_components,
    process_side_areas,
)
from OpenPinch.analysis.heat_pumps.cycles.cascade_vapour_compression_cycle import (
    CascadeVapourCompressionCycle,
)
from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_cycle import (
    VapourCompressionCycle,
)
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection

from .helpers import _base_args


@pytest.mark.parametrize(
    ("fluid", "volume_flow", "pec"),
    [
        ("Ammonia", 178.4, 11914.0),
        ("Propane", 279.8, 19850.0),
        ("IsoButane", 279.8, 19850.0),
        ("R134a", 178.4, 10631.0),
        ("CO2", 25.6, 12109.0),
        # Other fluids are priced as the R134a family.
        ("R1234ze(E)", 178.4, 10631.0),
    ],
)
def test_a_compressor_is_priced_on_its_suction_volume_flow(fluid, volume_flow, pec):
    assert compressor_pec(fluid, volume_flow) == pytest.approx(pec)


def test_a_fluids_compressor_family_is_read_once(monkeypatch):
    # Every vapour compression evaluation prices its compressors; building a
    # CoolProp state each time only to read the fluid's names took 6 s of a
    # default search.
    from OpenPinch.analysis.heat_pumps.common import capital

    built = []
    real = capital.build_coolprop_abstract_state

    def counting(fluid):
        built.append(fluid)
        return real(fluid)

    monkeypatch.setattr(capital, "build_coolprop_abstract_state", counting)

    prices = [compressor_pec("HEOS::IsoButane", 0.5) for _ in range(3)]

    assert len(set(prices)) == 1
    assert len(built) <= 1


def test_a_suction_volume_beyond_one_compressor_takes_several_in_parallel():
    # 280 m3/h is the largest screw compressor priced; 560 m3/h takes two.
    assert compressor_pec("Propane", 560.0) == pytest.approx(
        2 * 19850.0 * (280.0 / 279.8) ** 0.73
    )


def test_motors_are_priced_on_shaft_power_except_for_hydrocarbon_compressors():
    assert motor_pec("Ammonia", 250.0) == pytest.approx(10710.0)
    assert motor_pec("Propane", 250.0) == 0.0


def test_water_compressors_are_priced_as_the_zuhlsdorf_turbo_compressors():
    # Zuhlsdorf et al. (2018): two R718 turbo compressors of 1231 and 468 m3/h
    # cost 50,000 EUR with their motors, gears and inverters.
    assert compressor_pec("Water", 1231.0) + compressor_pec(
        "Water", 468.0
    ) == pytest.approx(50_000.0)
    assert motor_pec("Water", 250.0) == 0.0


def test_a_water_turbo_compressor_takes_a_large_volume_flow_in_one_unit():
    assert compressor_pec("Water", 200_000.0) == pytest.approx(
        compressor_pec("Water", 100_000.0) * 2.0**0.73
    )


def test_a_plate_exchanger_is_priced_on_its_area():
    assert exchanger_pec(42.0) == pytest.approx(15526.0)
    assert exchanger_pec(84.0) == pytest.approx(15526.0 * 2.0**0.8)


def test_the_reference_machine_costs_the_annex_68_level():
    # Ommen's worked example: 1 MW ammonia heat pump, 20 K lift.
    assert installed_capital(REFERENCE_MACHINE) == pytest.approx(ANNEX_68_COST_AT_1_MW)


def _ammonia_stage():
    cycle = VapourCompressionCycle()
    cycle.solve(
        T_evap=5.0,
        T_cond=55.0,
        dtcont=0.0,
        eta_motor=0.95,
        refrigerant="Ammonia",
        dT_ihx_gas_side=10.0,
        Q_heat=1000.0,
    )
    assert cycle.solved
    return cycle


def test_a_stage_reports_its_suction_volume_flow_and_shaft_power():
    cycle = _ammonia_stage()

    P_low = CP.PropsSI("P", "T", 278.15, "Q", 1, "Ammonia")
    h_suction = CP.PropsSI("H", "P", P_low, "T", 288.15, "Ammonia")
    rho_suction = CP.PropsSI("D", "P", P_low, "T", 288.15, "Ammonia")
    h_out = cycle.Hs[2]
    h_discharge = cycle.Hs[1]
    mass_flow = 1000.0e3 / (h_discharge - h_out)  # kg/s
    assert cycle.suction_volume_flow == pytest.approx(
        mass_flow / rho_suction * 3600.0, rel=1e-6
    )
    assert cycle.shaft_power == pytest.approx(cycle.work * 0.95)
    assert cycle.ihx_duty == pytest.approx(
        mass_flow * (h_suction - CP.PropsSI("H", "P", P_low, "Q", 1, "Ammonia")) / 1e3,
        rel=1e-6,
    )


def test_a_stage_reports_its_ihx_log_mean_temperature_difference():
    cycle = _ammonia_stage()

    # Liquid 55 C -> T_out against gas 5 -> 15 C, counter-current.
    T_liquid_out = cycle.Ts[3 - 1] - 273.15  # condenser outlet = IHX liquid inlet
    hot_end = T_liquid_out - 15.0
    cold_end = cycle.ihx_liquid_outlet_temperature - 5.0
    assert cycle.ihx_lmtd == pytest.approx(
        (hot_end - cold_end) / np.log(hot_end / cold_end), rel=1e-6
    )


def _uniform(u):
    return lambda t_h1, t_h2, t_c1, t_c2: np.full(np.shape(t_h1), u)


def test_a_condenser_area_matches_its_curve_against_the_sink_interval_by_interval():
    # 100 kW condensing at 80 C into a sink heated 50 -> 70 C: ends 10 K and
    # 30 K, log-mean 20 / ln 3.
    area = matched_area(
        T_hot=np.array([80.0, 80.0]),
        H_hot=np.array([100.0, 0.0]),
        T_cold=np.array([70.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
        extra_dt=0.0,
        heat_transfer_coefficient=_uniform(2000.0),
    )

    assert area == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)))


def test_the_process_streams_approach_widens_every_interval():
    area = matched_area(
        T_hot=np.array([80.0, 80.0]),
        H_hot=np.array([100.0, 0.0]),
        T_cold=np.array([70.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
        extra_dt=2.0,
        heat_transfer_coefficient=_uniform(2000.0),
    )

    assert area == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(32.0 / 12.0)))


def test_curves_that_carry_no_heat_need_no_area():
    # A machine rejected 1.0000004e-6 kW to air, a hair over the heat that
    # counts as none, and its target failed on an empty list of intervals.
    area = matched_area(
        T_hot=np.array([155.9, 155.9]),
        H_hot=np.array([1.0e-6, 0.0]),
        T_cold=np.array([15.0, 15.0]),
        H_cold=np.array([1.0e-6, 0.0]),
        extra_dt=0.0,
        heat_transfer_coefficient=_uniform(2000.0),
    )

    assert area == 0.0


def test_touching_curves_need_an_infinite_area():
    area = matched_area(
        T_hot=np.array([80.0, 80.0]),
        H_hot=np.array([100.0, 0.0]),
        T_cold=np.array([80.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
        extra_dt=0.0,
        heat_transfer_coefficient=_uniform(2000.0),
    )

    assert area == float("inf")


def _condenser_stream(T_in, T_out, duty):
    streams = StreamCollection()
    streams.add(
        Stream(
            name="Condenser",
            supply_temperature=T_in,
            target_temperature=T_out,
            heat_flow=duty,
            delta_t_contribution=0.0,
            heat_transfer_coefficient=1.0,
            is_process_stream=False,
        )
    )
    return streams


def test_the_condenser_area_is_matched_against_the_top_of_the_sink():
    args = _base_args(
        T_cold=np.array([70.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
        dtcont_hp=0.0,
        process_dt_cont=0.0,
        u_two_phase=2000.0,
        u_liquid=1000.0,
        u_gas=400.0,
    )

    condenser, evaporator, *_ = process_side_areas(
        _condenser_stream(80.0, 79.99, 100.0), args, condensing_temperatures=[80.0]
    )

    assert condenser == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)), rel=1e-3)
    assert evaporator == 0.0


def test_a_cascade_machine_has_both_compressors_and_its_cascade_exchanger():
    cascade = CascadeVapourCompressionCycle()
    cascade.solve(
        T_evap=np.array([5.0]),
        T_cond=np.array([80.0, 45.0]),
        dtcont=0.0,
        # Was Ammonia on both stages: one fluid is one circuit with no
        # cascade exchanger since same-fluid links closed (user 2026-12-18).
        refrigerant=["Ammonia", "R134a"],
        dT_ihx_gas_side=0.0,
        dt_cascade_hx=5.0,
        Q_heat=np.array([100.0, 0.0]),
    )
    args = _base_args(
        dt_cascade_hx=5.0, u_two_phase=2000.0, u_liquid=1000.0, u_gas=400.0
    )

    (machine,) = machine_components(
        [cascade._subcycles], process_areas=(10.0, 20.0, 0.0, 0.0), args=args
    )

    assert [c.fluid for c in machine.compressors] == ["Ammonia", "R134a"]
    assert [c.volume_flow for c in machine.compressors] == pytest.approx(
        [stage.suction_volume_flow for stage in cascade._subcycles]
    )
    cascade_heat = cascade._subcycles[1].Q_cas_heat
    assert cascade_heat > 0.0
    # Idle exchangers (no IHX here) keep their places at 0.
    assert sorted(area for area in machine.exchanger_areas if area > 0.0) == (
        pytest.approx(sorted([10.0, 20.0, cascade_heat * 1e3 / (2000.0 * 5.0)]))
    )


def test_a_cascade_of_one_fluid_is_one_circuit_with_no_cascade_exchanger():
    # Stages of one fluid are one circuit (user 2026-12-18): the 0 K link is
    # no exchanger, where sizing it would need an infinite area.
    cascade = CascadeVapourCompressionCycle()
    cascade.solve(
        T_evap=np.array([5.0]),
        T_cond=np.array([80.0, 45.0]),
        dtcont=0.0,
        refrigerant=["Ammonia", "Ammonia"],
        dT_ihx_gas_side=0.0,
        dt_cascade_hx=5.0,
        Q_heat=np.array([100.0, 0.0]),
    )
    args = _base_args(
        dt_cascade_hx=5.0, u_two_phase=2000.0, u_liquid=1000.0, u_gas=400.0
    )

    (machine,) = machine_components(
        [cascade._subcycles], process_areas=(10.0, 20.0, 0.0, 0.0), args=args
    )

    assert cascade._subcycles[1].Q_cas_heat > 0.0
    assert sorted(area for area in machine.exchanger_areas if area > 0.0) == (
        pytest.approx([10.0, 20.0])
    )


def test_machines_share_the_evaporator_area_by_the_heat_they_draw():
    # Both machines give 100 kW, so each has 10 of the 20 m2 of condenser.
    # They draw 80 and 20 kW, so of 30 m2 of evaporator they have 24 and 6.
    from types import SimpleNamespace

    def stage(drawn):
        return SimpleNamespace(
            process_heat=100.0,
            Q_cool=drawn,
            suction_volume_flow=100.0,
            refrigerant="Ammonia",
            shaft_power=100.0 - drawn,
            Ps=(1.0e6, 2.0e6),
        )

    machines = machine_components(
        [[stage(80.0)], [stage(20.0)]],
        process_areas=(20.0, 30.0, 0.0, 0.0),
        args=_base_args(
            dt_cascade_hx=5.0, u_two_phase=2000.0, u_liquid=1000.0, u_gas=400.0
        ),
    )

    areas = [
        sorted(area for area in machine.exchanger_areas if area > 0.0)
        for machine in machines
    ]
    assert areas == [pytest.approx([10.0, 24.0]), pytest.approx([6.0, 10.0])]


def test_a_heat_pumps_capital_is_its_components_installed_capital():
    args = _target_inputs({})
    args.refrigerant_ls = ["Ammonia"]
    state = hp_cascade._parse_cascade_hp_state_variables(
        np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4), args
    )
    cycle = hp_cascade._build_and_solve_cascade_cycle(state, args, True)
    assert cycle.solved
    streams = cycle.build_stream_collection(include_cond=True, include_evap=True)

    result = hp_cascade._compute_cascade_hp_system_obj(
        np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4), args
    )

    areas = process_side_areas(
        streams, args, condensing_temperatures=np.asarray(state.T_cond)
    )
    (machine,) = machine_components([cycle._subcycles], process_areas=areas, args=args)
    assert result.hpr_machine_capital_costs == pytest.approx(
        (installed_capital(machine),)
    )


def test_a_heat_pump_result_records_its_machines_components():
    # A shared multiperiod design sizes each component for its own peak.
    args = _target_inputs({})
    args.refrigerant_ls = ["Ammonia"]
    x = np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4)

    result = hp_cascade._compute_cascade_hp_system_obj(x, args)

    (machine,) = result.hpr_machine_components
    assert result.hpr_machine_capital_costs == pytest.approx(
        (installed_capital(machine),)
    )


def test_a_compressor_records_its_pressure_ratio():
    # An installed machine turns each stage down no further than a share of
    # its design pressure ratio (HPR_TURNDOWN_PRESSURE_RATIO).
    args = _target_inputs({})
    args.refrigerant_ls = ["Ammonia"]
    x = np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4)
    state = hp_cascade._parse_cascade_hp_state_variables(x, args)
    (stage,) = hp_cascade._build_and_solve_cascade_cycle(state, args, True)._subcycles

    result = hp_cascade._compute_cascade_hp_system_obj(x, args)

    (compressor,) = result.hpr_machine_components[0].compressors
    assert compressor.pressure_ratio == pytest.approx(max(stage.Ps) / min(stage.Ps))


def test_a_heat_pump_reports_its_capital_without_process_exchangers():
    # A retrofit that places the machine's process and air exchangers in the
    # network itself pays the machine for the rest: its compressors and
    # motors and its internal exchangers (the cascade exchanger, any IHX).
    args = _target_inputs({"HPR_N_COND": 2})
    args.refrigerant_ls = ["Ammonia"]
    # A two-stage cascade, the upper stage taking heat through its cascade
    # exchanger.
    x = np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.2)
    state = hp_cascade._parse_cascade_hp_state_variables(x, args)
    cycle = hp_cascade._build_and_solve_cascade_cycle(state, args, True)

    result = hp_cascade._compute_cascade_hp_system_obj(x, args)

    (internal,) = machine_components(
        [cycle._subcycles], process_areas=(0.0, 0.0, 0.0, 0.0), args=args
    )
    assert internal.exchanger_areas
    assert result.hpr_machine_internal_capital_costs == pytest.approx(
        (installed_capital(internal),)
    )
    assert installed_capital(internal) < result.hpr_machine_capital_costs[0]


def test_the_evaluator_sizes_the_air_exchangers_for_the_cascades_air_duties(
    monkeypatch,
):
    from OpenPinch.analysis.heat_pumps.common import shared

    cascades, calls = [], []
    cascade_air_duties = shared._cascade_air_duties
    process_side_areas_ = shared.process_side_areas

    def record_cascade(*a, **k):
        cascades.append(cascade_air_duties(*a, **k))
        return cascades[-1]

    def record_areas(*a, **k):
        calls.append((k["air_duties"], k["wrong_side_duties"]))
        return process_side_areas_(*a, **k)

    monkeypatch.setattr(shared, "_cascade_air_duties", record_cascade)
    monkeypatch.setattr(shared, "process_side_areas", record_areas)
    args = _target_inputs({})
    args.refrigerant_ls = ["Ammonia"]

    hp_cascade._compute_cascade_hp_system_obj(
        np.full(len(hp_cascade._get_cascade_hp_opt_setup(None, args)[1]), 0.4), args
    )

    condenser_cascade, evaporator_cascade = cascades[-2:]
    assert calls[-1] == (
        (condenser_cascade.Q_air_sink, evaporator_cascade.Q_air_source),
        (condenser_cascade.Q_ext_bottom, evaporator_cascade.Q_ext_top),
    )


def _target_inputs(options):
    from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
    from OpenPinch.domain.configuration import Configuration

    return hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={"HPR_N_COND": 1, "HPR_N_EVAP": 1, **options}),
    )


def test_the_heat_transfer_coefficients_and_process_approach_come_from_settings():
    args = _target_inputs(
        {
            "HPR_U_TWO_PHASE": 2500.0,
            "HPR_U_LIQUID": 900.0,
            "HPR_U_GAS": 350.0,
            "THERMAL_DT_CONT": 6.0,
        }
    )

    assert (args.u_two_phase, args.u_liquid, args.u_gas) == (2500.0, 900.0, 350.0)
    assert args.process_dt_cont == 6.0
    defaults = _target_inputs({})
    assert (defaults.u_two_phase, defaults.u_liquid, defaults.u_gas) == (
        2000.0,
        1000.0,
        400.0,
    )


def test_a_condenser_below_the_top_of_the_sink_heats_the_sink_just_below_it():
    # The sink takes 100 kW from 50 to 90 C. A condenser at 70 C cannot heat
    # its top; it heats the closest 25 kW it can, 60 -> 70 C.
    args = _base_args(
        T_cold=np.array([90.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
        dtcont_hp=0.0,
        process_dt_cont=5.0,
        u_two_phase=2000.0,
        u_liquid=1000.0,
        u_gas=400.0,
    )

    condenser, *_ = process_side_areas(
        _condenser_stream(70.0, 69.99, 25.0), args, condensing_temperatures=[70.0]
    )

    # Ends: 70 - 70 + 5 = 5 K and 70 - 60 + 5 = 15 K.
    assert condenser == pytest.approx(25e3 / (2000.0 * 10.0 / np.log(3.0)), rel=1e-3)


def _evaporator_stream(T_in, T_out, duty):
    streams = StreamCollection()
    streams.add(
        Stream(
            name="Evaporator",
            supply_temperature=T_in,
            target_temperature=T_out,
            heat_flow=duty,
            delta_t_contribution=0.0,
            heat_transfer_coefficient=1.0,
            is_process_stream=False,
        )
    )
    return streams


def _air_args(**overrides):
    # Air takes heat at or above 30 C and supplies it at or below 10 C (shifted).
    return _base_args(
        **{
            "dtcont_hp": 0.0,
            "process_dt_cont": 0.0,
            "T_env": 20.0,
            "dt_env_cont": 10.0,
            "u_two_phase": 2000.0,
            "u_liquid": 1000.0,
            "u_gas": 400.0,
            "u_air": 50.0,
            **overrides,
        }
    )


@pytest.mark.parametrize("round_off", [0.0, 1e-9, -1e-9])
@pytest.mark.parametrize("side", ["condenser", "evaporator"])
def test_a_duty_that_uses_up_a_segment_stops_at_the_temperature_gap(side, round_off):
    # The background carries 100 kW from 40 to 60 C and 100 kW from 100 to
    # 120 C, none between. A machine of 100 kW takes the cooler part alone,
    # up to 60 C. Its window ends at the gap, where the curve has two
    # temperatures; read as 100 C, a condenser at 80 C crossed the sink (an
    # infinite area) and an evaporator at 30 C was sized too small.
    T, H = np.array([120.0, 100.0, 60.0, 40.0]), np.array([200.0, 100.0, 100.0, 0.0])
    duty = 100.0 + round_off
    if side == "condenser":
        streams = _condenser_stream(80.0, 79.99, duty)
        args = _air_args(T_cold=T, H_cold=H)
        near, far = 80.0 - 60.0, 80.0 - 40.0
    else:
        streams = _evaporator_stream(29.99, 30.0, duty)
        args = _air_args(T_hot=T, H_hot=H)
        near, far = 40.0 - 30.0, 60.0 - 30.0

    condenser, evaporator, *_ = process_side_areas(
        streams, args, condensing_temperatures=[80.0]
    )

    lmtd = (far - near) / np.log(far / near)
    area = condenser if side == "condenser" else evaporator
    assert area == pytest.approx(100e3 / (2000.0 * lmtd), rel=2e-3)


@pytest.mark.parametrize("side", ["condenser", "evaporator"])
def test_a_curve_is_placed_in_a_few_crossing_tests(side, monkeypatch):
    # 100 kW at 80 C against a background of 10 kW/K from 20 to 120 C: the
    # condenser meets the sink at 70 to 80 C and the evaporator the source at
    # 80 to 90 C, 5 K added. Placing each took 42 crossing tests, most of a
    # search evaluation's capital costing.
    from OpenPinch.analysis.heat_pumps.common import machine_capital

    driving_forces = machine_capital.get_temperature_driving_forces
    calls = []

    def counted(*a, **k):
        calls.append(1)
        return driving_forces(*a, **k)

    monkeypatch.setattr(machine_capital, "get_temperature_driving_forces", counted)
    T, H = np.array([120.0, 60.0, 20.0]), np.array([1000.0, 400.0, 0.0])
    if side == "condenser":
        streams = _condenser_stream(80.0, 79.99, 100.0)
        args = _air_args(T_cold=T, H_cold=H, process_dt_cont=5.0)
    else:
        streams = _evaporator_stream(79.99, 80.0, 100.0)
        args = _air_args(T_hot=T, H_hot=H, process_dt_cont=5.0)

    condenser, evaporator, *_ = process_side_areas(
        streams, args, condensing_temperatures=[80.0]
    )

    lmtd = 10.0 / np.log(15.0 / 5.0)
    area = condenser if side == "condenser" else evaporator
    assert area == pytest.approx(100e3 / (2000.0 * lmtd), rel=2e-3)
    assert len(calls) <= 25


@pytest.mark.parametrize("side", ["condenser", "evaporator"])
def test_the_estimated_touch_only_saves_crossing_tests(side, monkeypatch):
    # The search ranks near-equal designs, so an area that differs in its
    # last digits sends it elsewhere: the chocolate factory's best machine
    # came out 1.7 % dearer. The estimate must not move the placement, so
    # one that is no use gives the same area to the last bit.
    from OpenPinch.analysis.heat_pumps.common import machine_capital

    if side == "condenser":
        T, H = np.array([138.2, 60.0, 20.0]), np.array([2481.7, 812.9, 0.0])
        streams = _condenser_stream(80.0, 79.99, 100.0)
        args = _air_args(T_cold=T, H_cold=H, process_dt_cont=5.0)
    else:
        T, H = np.array([105.3, 69.8, 20.0]), np.array([2449.5, 893.8, 0.0])
        streams = _evaporator_stream(79.99, 80.0, 100.0)
        args = _air_args(T_hot=T, H_hot=H, process_dt_cont=5.0)

    def areas():
        return process_side_areas(streams, args, condensing_temperatures=[80.0])

    estimated = areas()
    monkeypatch.setattr(machine_capital, "_touching_offset", lambda *_: 0.0)

    assert estimated == areas()


def test_a_window_end_never_moves_outside_the_window():
    # The condensing curve ends in a round-off tail, 2e-6 kW from 79.99 down
    # to 50 C, of which 1.7e-7 kW is on the wrong side. The rest leaves at
    # 52.5 C, above the sink's 51 C; the tail's own end, within round-off of
    # it in heat, is colder than the sink.
    streams = _condenser_stream(80.0, 79.99, 100.0)
    streams.add(
        Stream(
            name="Tail",
            supply_temperature=79.99,
            target_temperature=50.0,
            heat_flow=2e-6,
            delta_t_contribution=0.0,
            heat_transfer_coefficient=1.0,
            is_process_stream=False,
        )
    )
    args = _air_args(T_cold=np.array([60.0, 51.0]), H_cold=np.array([100.001, 0.0]))

    condenser, *_ = process_side_areas(
        streams,
        args,
        condensing_temperatures=[80.0],
        wrong_side_duties=(1.7e-7, 0.0),
    )

    lmtd = (29.0 - 20.0) / np.log(29.0 / 20.0)
    assert condenser == pytest.approx(100e3 / (2000.0 * lmtd), rel=2e-3)


def test_condenser_heat_rejected_to_air_is_sized_against_the_air():
    # The sink takes 100 kW from 50 to 70 C; the other 50 kW goes to air.
    args = _air_args(T_cold=np.array([70.0, 50.0]), H_cold=np.array([100.0, 0.0]))

    condenser, evaporator, air_cooler, air_heater = process_side_areas(
        _condenser_stream(80.0, 79.99, 150.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(50.0, 0.0),
    )

    assert condenser == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)), rel=1e-3)
    # 80 C against air at 30 C, with the air approach (10 K) added back. The
    # air side's coefficient is in series with the condensing side's.
    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_cooler == pytest.approx(50e3 / (u * 60.0), rel=1e-3)
    assert (evaporator, air_heater) == (0.0, 0.0)


def test_an_air_cooler_is_sized_against_the_configured_air_temperature():
    # With HPR_DT_CONT at 1 K the sizing put air at ENV_TEMPERATURE less twice
    # it: a cold room's air cooler read 623.2 m2 where 682.8 m2 is needed
    # against the configured 15 C (review finding 37, answer 11). 80 C
    # against air at 20 C is a 60 K difference, whatever the contributions.
    args = _air_args(
        dtcont_hp=1.0, T_cold=np.array([70.0, 50.0]), H_cold=np.array([100.0, 0.0])
    )

    *_, air_cooler, _air_heater = process_side_areas(
        _condenser_stream(80.0, 79.99, 150.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(50.0, 0.0),
    )

    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_cooler == pytest.approx(50e3 / (u * 60.0), rel=1e-3)


def test_evaporator_heat_drawn_from_air_is_sized_against_the_air():
    # The source gives 100 kW from 30 to 10 C; the other 50 kW comes from air.
    args = _air_args(T_hot=np.array([30.0, 10.0]), H_hot=np.array([100.0, 0.0]))

    condenser, evaporator, air_cooler, air_heater = process_side_areas(
        _evaporator_stream(-0.01, 0.0, 150.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(0.0, 50.0),
    )

    assert evaporator == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)), rel=1e-3)
    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_heater == pytest.approx(50e3 / (u * 20.0), rel=1e-3)
    assert (condenser, air_cooler) == (0.0, 0.0)


@pytest.mark.parametrize("duty", [3e-6, 7e-6, 1e-5, 3e-5, 1e-4])
def test_a_sliver_of_duty_on_a_large_sink_is_sized(duty):
    # The window of a sink of 123 MW spans the duty only to the round-off of
    # its heat flows, which is more than the balance test allows a duty of
    # 1e-5 kW: a pulp mill MVR search stopped on "composite curves to be
    # balanced".
    args = _air_args(T_cold=np.array([70.0, 50.0]), H_cold=np.array([123_456.789, 0.0]))

    condenser, *_ = process_side_areas(
        _condenser_stream(80.0, 79.99, duty), args, condensing_temperatures=[80.0]
    )

    assert condenser == pytest.approx(duty * 1e3 / (2000.0 * 10.0), rel=1e-2)


def test_the_condenser_warmer_than_the_air_rejects_heat_to_it():
    # A condenser at 10 C warms a sink from 0 to 5 C, and one at 40 C rejects
    # its heat to air at 20 C; the air was given the 10 C condenser's.
    args = _air_args(T_cold=np.array([5.0, 0.0]), H_cold=np.array([100.0, 0.0]))
    streams = _condenser_stream(10.0, 9.99, 100.0)
    streams += _condenser_stream(40.0, 39.99, 50.0)

    condenser, _, air_cooler, _ = process_side_areas(
        streams,
        args,
        condensing_temperatures=[40.0, 10.0],
        air_duties=(50.0, 0.0),
    )

    assert condenser == pytest.approx(100e3 / (2000.0 * 5.0 / np.log(2.0)), rel=1e-3)
    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_cooler == pytest.approx(50e3 / (u * 20.0), rel=1e-3)


def test_an_air_cooler_takes_the_heat_where_the_cascade_lets_air_take_it():
    # 640 kW from 54 to 20 C: 400 kW warm water from 10 to 15 C and 240 kW go
    # to air at 25 C. The cascade gives the air heat from 10 K above it, at
    # 35 C, up to 47.75 C. Read from 25 C up, the curves touched and the
    # cooler, and so the machine's capital, was infinite (C-05).
    args = _air_args(
        T_env=25.0, T_cold=np.array([15.0, 10.0]), H_cold=np.array([400.0, 0.0])
    )

    *_, air_cooler, _air_heater = process_side_areas(
        _condenser_stream(54.0, 20.0, 640.0),
        args,
        condensing_temperatures=[54.0],
        air_duties=(240.0, 0.0),
    )

    u = 1.0 / (1.0 / 1000.0 + 1.0 / 50.0)
    lmtd = (22.75 - 10.0) / np.log(22.75 / 10.0)
    assert air_cooler == pytest.approx(240e3 / (u * lmtd), rel=1e-3)


def test_an_air_heater_gives_the_heat_where_the_cascade_lets_air_give_it():
    # The mirror of the air cooler: 640 kW from -4 to 30 C, 400 kW of it from
    # waste heat at 40 to 35 C and 240 kW from air at 25 C, which the cascade
    # lets give heat from 10 K below it, at 15 C, down to 2.25 C (C-05).
    args = _air_args(
        T_env=25.0, T_hot=np.array([40.0, 35.0]), H_hot=np.array([400.0, 0.0])
    )

    *_, air_heater = process_side_areas(
        _evaporator_stream(-4.0, 30.0, 640.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(0.0, 240.0),
    )

    u = 1.0 / (1.0 / 400.0 + 1.0 / 50.0)
    lmtd = (22.75 - 10.0) / np.log(22.75 / 10.0)
    assert air_heater == pytest.approx(240e3 / (u * lmtd), rel=1e-3)


def test_air_heats_the_evaporator_that_is_colder_than_it():
    # Waste heat at 45 to 35 C feeds an evaporator at 25 C, and air at 20 C
    # one at 0 C. The air was given the warmest evaporating heat, which it
    # cannot reach, so the exchanger and the design's capital were infinite
    # (R9's syn00-vc32 beside its best design).
    args = _air_args(T_hot=np.array([45.0, 35.0]), H_hot=np.array([100.0, 0.0]))
    streams = _evaporator_stream(24.99, 25.0, 100.0)
    streams += _evaporator_stream(-0.01, 0.0, 50.0)

    _, evaporator, _, air_heater = process_side_areas(
        streams,
        args,
        condensing_temperatures=[80.0],
        air_duties=(0.0, 50.0),
    )

    assert evaporator == pytest.approx(100e3 / (2000.0 * 10.0 / np.log(2.0)), rel=1e-3)
    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_heater == pytest.approx(50e3 / (u * 20.0), rel=1e-3)


def test_an_air_heater_is_sized_against_the_configured_air_temperature():
    # As the air cooler: 0 C against air at 20 C is a 20 K difference
    # whatever HPR_DT_CONT is (review finding 37).
    args = _air_args(
        dtcont_hp=1.0, T_hot=np.array([30.0, 10.0]), H_hot=np.array([100.0, 0.0])
    )

    *_, air_heater = process_side_areas(
        _evaporator_stream(-0.01, 0.0, 150.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(0.0, 50.0),
    )

    u = 1.0 / (1.0 / 2000.0 + 1.0 / 50.0)
    assert air_heater == pytest.approx(50e3 / (u * 20.0), rel=1e-3)


def test_heat_on_the_wrong_side_of_the_process_has_no_process_exchanger():
    # 20 kW of condensing heat lands below the sink, on the wrong side, and is
    # penalised; only the other 100 kW heats the sink.
    args = _air_args(T_cold=np.array([70.0, 50.0]), H_cold=np.array([100.0, 0.0]))

    condenser, *_ = process_side_areas(
        _condenser_stream(80.0, 79.99, 120.0),
        args,
        condensing_temperatures=[80.0],
        wrong_side_duties=(20.0, 0.0),
    )

    assert condenser == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)), rel=1e-3)


def test_a_round_off_sliver_of_process_duty_needs_no_exchanger():
    # The cascade places all but a round-off sliver of the condensing heat in
    # air; the sliver, too small to place on the sink, is not an exchanger.
    args = _air_args(T_cold=np.array([90.0, 85.0]), H_cold=np.array([100.0, 0.0]))

    condenser, _, air_cooler, _ = process_side_areas(
        _condenser_stream(80.0, 79.99, 1000.0),
        args,
        condensing_temperatures=[80.0],
        air_duties=(999.99, 0.0),
    )

    assert condenser == 0.0
    assert air_cooler > 0.0


def test_the_air_heat_transfer_coefficient_comes_from_settings():
    assert _target_inputs({"HPR_U_AIR": 40.0}).u_air == 40.0
    assert _target_inputs({}).u_air == 50.0


@pytest.mark.parametrize(
    "key",
    [
        "COSTING_HPR_EQUIPMENT_COST",
        "COSTING_HPR_INSTALLATION_FACTOR",
        "COSTING_HPR_COST_EXP",
        "COSTING_HPR_COST_FIXED_SHARE",
        "COSTING_HPR_COST_STAGE_SHARE",
        "COSTING_HPR_COST_TEMP_FACTOR",
        "COSTING_HPR_COST_TEMP_BASE",
    ],
)
def test_the_duty_based_capital_settings_are_gone(key):
    from OpenPinch.domain.configuration_fields import CONFIG_FIELD_SPECS

    assert key not in CONFIG_FIELD_SPECS


def _stage_condensers(*profiles):
    from OpenPinch.domain.stream_linearisation import (
        build_segmented_stream_from_profile,
    )

    streams = StreamCollection()
    for i, profile in enumerate(profiles):
        streams.add(
            build_segmented_stream_from_profile(
                name=f"Condenser {i}",
                profile=np.asarray(profile, dtype=float),
                is_hot_stream=True,
                is_process_stream=False,
                delta_t_contribution=0.0,
            )
        )
    return streams


def test_condenser_sections_take_the_phase_of_their_own_stage():
    from OpenPinch.analysis.heat_pumps.common.machine_capital import (
        _condenser_coefficient,
    )

    # Stage A condenses at 90 C and subcools to 70 C; stage B desuperheats
    # from 65 C and condenses at 60 C. A's liquid is above B's condensing
    # temperature but is still liquid.
    streams = _stage_condensers(
        [[0.0, 90.0], [100.0, 90.0], [140.0, 70.0]],
        [[0.0, 65.0], [10.0, 60.0], [110.0, 60.0]],
    )
    args = _base_args(u_two_phase=2000.0, u_liquid=1000.0, u_gas=400.0)
    u = _condenser_coefficient(streams, args, condensing_temperatures=[90.0, 60.0])

    t = np.array
    assert u(t([80.0]), t([75.0]), t([0.0]), t([0.0])) == pytest.approx([1000.0])
    assert u(t([64.0]), t([62.0]), t([0.0]), t([0.0])) == pytest.approx([400.0])
    assert u(t([90.0]), t([90.0]), t([0.0]), t([0.0])) == pytest.approx([2000.0])


def test_overlapping_stage_sections_add_as_conductances():
    from OpenPinch.analysis.heat_pumps.common.machine_capital import (
        _condenser_coefficient,
    )

    # Between 70 and 80 C, A's liquid gives 2 kW/K and B's gas 1 kW/K.
    streams = _stage_condensers(
        [[0.0, 90.0], [100.0, 90.0], [140.0, 70.0]],
        [[0.0, 80.0], [10.0, 70.0], [110.0, 60.0]],
    )
    args = _base_args(u_two_phase=2000.0, u_liquid=1000.0, u_gas=400.0)
    u = _condenser_coefficient(streams, args, condensing_temperatures=[90.0, 60.0])

    expected = 3.0 / (2.0 / 1000.0 + 1.0 / 400.0)
    # rel=1e-3: the builder gives condensing a 0.01 K span, so A's liquid
    # runs 89.99 -> 70 C, 2.001 kW/K.
    assert u(
        np.array([76.0]), np.array([74.0]), np.array([0.0]), np.array([0.0])
    ) == pytest.approx([expected], rel=1e-3)


def test_parallel_compressor_units_each_have_their_own_motor():
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
        installed_capital,
    )

    # 560 m3/h of ammonia takes two 280 m3/h compressors, each with a motor
    # driving half the shaft power.
    split = installed_capital(
        MachineComponents(compressors=(CompressorDuty("Ammonia", 560.0, 200.0),))
    )
    two = installed_capital(
        MachineComponents(
            compressors=(
                CompressorDuty("Ammonia", 280.0, 100.0),
                CompressorDuty("Ammonia", 280.0, 100.0),
            )
        )
    )
    assert split == pytest.approx(two)


def test_a_machine_stands_off_air_by_both_contributions():
    # The machine's levels are at their real temperatures; the cascade's
    # backgrounds are shifted by HPR_DT_CONT (cold up, hot down). Air at
    # 15 C with a 10 K contribution and HPR_DT_CONT at 1 K: a condenser
    # rejects to it at or above 26 C and an evaporator draws from it at or
    # below 4 C, 11 K away either way. It was 24 and 6 C, 9 K (review
    # finding 37, answer 11).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.air import (
        ambient_sink_temperature,
        ambient_source_temperature,
    )

    args = SimpleNamespace(T_env=15.0, dt_env_cont=10.0, dtcont_hp=1.0)

    assert ambient_sink_temperature(args) == pytest.approx(26.0)
    assert ambient_source_temperature(args) == pytest.approx(4.0)


def test_air_beside_the_process_stands_off_it_by_its_own_contribution():
    # The cold process background is already shifted up by HPR_DT_CONT, so
    # air that warms it stands off by its own contribution alone; the sum is
    # the machine's standoff. Air at 20 C with 5 K: it warms the background
    # (7 to 17 C shifted, 100 kW) up to 15 C, 80 kW, leaving 20 kW of hot
    # utility. Shifting it by HPR_DT_CONT again left 70 kW (raised by the
    # review of #607).
    from OpenPinch.analysis.heat_pumps.common.shared import heating_allowance

    from .helpers import _base_args

    args = _base_args(
        T_env=20.0,
        dt_env_cont=5.0,
        dtcont_hp=5.0,
        Q_hpr_target=0.0,
        T_cold=np.array([17.0, 7.0]),
        H_cold=np.array([100.0, 0.0]),
    )

    assert heating_allowance(args) == pytest.approx(20.0)


def test_a_water_cooled_condenser_is_sized_against_the_water():
    # Of 150 kW condensed at 80 C the process takes 100 kW, from 50 to 70 C, and
    # the case's cooling water 50 kW, from 25 to 30 C at its own temperatures. A
    # plate exchanger passes it at the condensing side's coefficient.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.bill import Water

    args = _air_args(
        is_heat_pumping=False,
        bill=SimpleNamespace(water=Water(25.0, 30.0, 5.0)),
        T_cold=np.array([70.0, 50.0]),
        H_cold=np.array([100.0, 0.0]),
    )

    condenser, _, cooler, _ = process_side_areas(
        _condenser_stream(80.0, 79.99, 150.0),
        args,
        condensing_temperatures=[80.0],
        water_duty=50.0,
    )

    assert condenser == pytest.approx(100e3 / (2000.0 * 20.0 / np.log(3.0)), rel=1e-3)
    lmtd = 5.0 / np.log(55.0 / 50.0)
    assert cooler == pytest.approx(50e3 / (2000.0 * lmtd), rel=1e-3)
