from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.common.plotting as hp_plotting
import OpenPinch.analysis.heat_pumps.common.preprocessing as hp_preprocessing
import OpenPinch.analysis.heat_pumps.common.shared as hp_shared
import OpenPinch.analysis.heat_pumps.common.streams as hp_streams
import OpenPinch.analysis.heat_pumps.service as hp_service
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.common.air import cascade_with_air
from OpenPinch.analysis.heat_pumps.common.bill import case_bill
from OpenPinch.analysis.heat_pumps.common.bundles import (
    HPRBackendResult,
    HPRParsedState,
    HPRThermoArtifacts,
    SimulatedHPRAnnualizedCostAccounting,
)
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.value import Value

from .helpers import _base_args, _sc, _stream


def _process_stream(name, supply, target, duty):
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": duty,
        "dt_cont": 5.0,
    }


def _case_utility(name, kind, supply, target, price, **fields):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
    } | fields


# The machine heats C1, which the cheap steam served; C2 keeps the dear steam.
_TWO_STEAMS = {
    "streams": [
        _process_stream("H1", 60.0, 50.0, 1200.0),
        _process_stream("C1", 70.0, 75.0, 800.0),
        _process_stream("C2", 150.0, 155.0, 800.0),
    ],
    "utilities": [
        _case_utility("HPS", "Hot", 200.0, 199.9, 70.0, emission_factor=0.3),
        _case_utility("LPS", "Hot", 100.0, 99.9, 20.0, emission_factor=0.1),
        _case_utility("CW", "Cold", 25.0, 30.0, 0.0),
    ],
}
_HEATS_C1 = {"condenser": (81.1, 800.0), "evaporator": (48.3, 677.87)}


def _target_of_machine(
    monkeypatch, call, case, *, condenser, evaporator, options=None, **arguments
):
    """The target of one given machine, each side a temperature (degC) and a
    duty (kW), in the place of the search."""

    def place(args, **_):
        (T_cond, Q_cond), (T_evap, Q_evap) = condenser, evaporator
        result = hp_shared.evaluate_carnot_hpr_result(
            args=args,
            state=HPRParsedState(T_cond=np.array([T_cond]), T_evap=np.array([T_evap])),
            w_net=Q_cond - Q_evap,
            w_hpr=Q_cond - Q_evap,
            Q_cond_total=np.array([Q_cond]),
            Q_evap_total=np.array([Q_evap]),
            cop_h=Q_cond / (Q_cond - Q_evap),
        )
        air = hp_streams.get_ambient_air_stream(
            result.Q_amb_hot, result.Q_amb_cold, args
        )
        return result.with_updates(amb_streams=air)

    monkeypatch.setattr(hp_service, "_placement_handler", lambda _cycle: place)
    options = {"HPR_OBJECTIVE": "total_annualised_cost"} | (options or {})
    problem = PinchProblem(case | {"options": options})
    levels = {"condensers": 1, "evaporators": 1}
    return getattr(problem.target, call)(**levels | arguments)


def test_a_machine_counts_the_price_of_each_level_it_relieves(monkeypatch):
    # 800 kW at 70 $/MWh and 122.13 kW of power at 100 $/MWh over 8,300 h.
    target = _target_of_machine(
        monkeypatch, "carnot_heat_pump", _TWO_STEAMS, **_HEATS_C1
    )

    assert float(target.utility_cost) * 8300.0 == pytest.approx(566_168.0, abs=1.0)
    assert float(target.hpr_operating_cost) == pytest.approx(566_168.0, abs=1.0)


def test_a_machine_counts_the_carbon_of_each_level_it_relieves(monkeypatch):
    # 800 kW at the dear steam's 0.3 kg/kWh and 122.13 kW of power at 0.4.
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        _TWO_STEAMS,
        options={"COSTING_ELE_EMISSION_FACTOR": 0.4},
        **_HEATS_C1,
    )

    tonnes = (800.0 * 0.3 + 122.13 * 0.4) * 8.3
    assert float(target.utility_emissions) == pytest.approx(tonnes, rel=1e-6)
    assert float(target.hpr_emissions) == pytest.approx(tonnes, rel=1e-6)


def test_a_search_ranks_a_machine_by_the_price_of_each_level_it_relieves(monkeypatch):
    # The objective counts in electricity, at 100 $/MWh, over the 1,600 kW load.
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        _TWO_STEAMS,
        options={"HPR_OBJECTIVE": "auto"},
        **_HEATS_C1,
    )

    electricity = 122.13 + 800.0 * 70.0 / 100.0
    assert target.hpr_details.obj == pytest.approx(electricity / 1600.0, rel=1e-6)


def test_a_machine_for_half_the_load_leaves_the_rest_to_the_cases_steam(monkeypatch):
    # The machine still covers the 800 kW it is asked for: the rest, 800 kW at
    # 70 $/MWh, is bought beside 122.13 kW of power at 100 $/MWh.
    target = _target_of_machine(
        monkeypatch, "carnot_heat_pump", _TWO_STEAMS, load_fraction=0.5, **_HEATS_C1
    )

    assert float(target.utility_cost) == pytest.approx(68.213, abs=1e-3)
    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(68.213, abs=1e-3)


def test_a_search_still_counts_the_cases_steam_where_electricity_is_free(monkeypatch):
    # The objective counts in $/MWh there: 800 kW at 70 over the 1,600 kW load.
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        _TWO_STEAMS,
        options={"COSTING_HPR_ELE_PRICE": 0.0, "HPR_OBJECTIVE": "auto"},
        **_HEATS_C1,
    )

    assert float(target.utility_cost) == pytest.approx(56.0, abs=1e-6)
    assert target.hpr_details.obj == pytest.approx(35.0, abs=1e-6)


def test_a_sites_machine_keeps_a_mains_approach(monkeypatch):
    # Steam at 100 degC with 5 K, and the machine's 1 K, asks for 106 degC. A
    # condenser at 105 degC relieves none of it, so it counts, and is billed,
    # 800 kW at 70, 800 kW at 20 $/MWh and 200 kW of power at 100.
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        _TWO_STEAMS,
        condenser=(105.0, 800.0),
        evaporator=(20.0, 600.0),
        is_utility_heat_pump=True,
    )

    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(92.0)
    assert float(target.utility_cost) == pytest.approx(92.0)


def test_a_sites_evaporator_draws_its_air_at_its_own_level(monkeypatch):
    # It takes 300 kW from the cooling water and 300 from air, which is colder
    # than that main. Laid at the air's level, the 300 kW missed the evaporator
    # and the bill bought 300 kW of steam at 20 $/MWh for it.
    little_waste_heat = _TWO_STEAMS | {
        "streams": [
            _process_stream("H1", 60.0, 50.0, 300.0),
            *_TWO_STEAMS["streams"][1:],
        ]
    }
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        little_waste_heat,
        condenser=(112.0, 800.0),
        evaporator=(2.0, 600.0),
        is_utility_heat_pump=True,
    )

    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(76.0)
    assert float(target.utility_cost) == pytest.approx(76.0)


def test_a_sites_chiller_takes_no_heat_of_the_default_coolers_main(monkeypatch):
    # The water's limit leaves 300 of H1's 600 kW to the default cooler, whose
    # main stands colder than the brine. Beside a machine the brine took them,
    # and a refrigerator of 20 kW made a bill of 75.5 $/h one of 112.7.
    limited_water = {
        "streams": [
            _process_stream("H1", 50.0, 40.0, 600.0),
            _process_stream("H2", -5.0, -10.0, 200.0),
        ],
        "utilities": [
            _case_utility("CW", "Cold", 20.0, 25.0, 5.0, maximum_heat_flow=300.0),
            _case_utility("Brine", "Cold", -25.0, -20.0, 60.0),
        ],
    }
    target = _target_of_machine(
        monkeypatch,
        "carnot_refrigeration",
        limited_water,
        condenser=(60.0, 26.0),
        evaporator=(-1.0, 20.0),
        is_utility_refrigeration=True,
    )

    # It cools 20 kW of the water's main and rejects 26: 6 more for the default
    # cooler, and 6 kW of power, each at 100 $/MWh.
    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(76.7)
    assert float(target.utility_cost) == pytest.approx(76.7)


def test_a_sites_chiller_goes_on_taking_what_a_limited_main_leaves(monkeypatch):
    # The hot water main may take 300 kW of H1's 2,000, all of which it could.
    # Beside a machine that draws 260 the chiller was held to the heat that is
    # too cold for that main, none, and the main took 1,740 kW.
    limited_main = {
        "streams": [
            _process_stream("H1", 95.0, 75.0, 2000.0),
            _process_stream("C1", 85.0, 95.0, 1000.0) | {"zone": "Q"},
        ],
        "utilities": [
            _case_utility("Steam", "Both", 125.0, 124.9, 30.0),
            _case_utility("HW", "Both", 62.0, 32.0, 1.0, maximum_heat_flow=300.0),
            _case_utility("Chilled", "Both", 12.6, 12.5, 5.0),
        ],
    }
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        limited_main,
        condenser=(136.0, 500.0),
        evaporator=(5.0, 260.0),
        is_utility_heat_pump=True,
    )

    # The chiller costs 5 + 1.05 for its heat and work in the hot water main.
    bill = (240.0 * 100.0 + 500.0 * 30.0 + 300.0 * 1.0 + 1440.0 * 6.05) / 1000.0
    assert float(target.utility_cost) == pytest.approx(bill)
    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(bill)


def test_a_machine_that_frees_limited_water_counts_the_price_it_then_has(monkeypatch):
    # Without a machine the case needs 1,500 kW of cooling, more than the water's
    # 1,400, so the brine rejects its heat at the default cooler's 100 $/MWh and
    # costs 220. The machine takes 700 kW: the water has room for the brine's
    # heat, and the brine costs 60 + 5 x 1.6 = 68.
    limited_water = {
        "streams": [
            _process_stream("Wash", 70.0, 45.0, 1000.0),
            _process_stream("Chill", 10.0, 5.0, 500.0),
            _process_stream("Heat", 75.0, 95.0, 900.0),
        ],
        "utilities": [
            _case_utility("Steam", "Hot", 200.0, 199.9, 40.0),
            _case_utility("CW", "Cold", 20.0, 25.0, 5.0, maximum_heat_flow=1400.0),
            _case_utility("Brine", "Cold", -5.0, 0.0, 60.0),
        ],
    }
    target = _target_of_machine(
        monkeypatch,
        "carnot_heat_pump",
        limited_water,
        condenser=(102.0, 900.0),
        evaporator=(39.0, 700.0),
    )

    bill = (200.0 * 100.0 + 300.0 * 5.0 + 500.0 * 68.0) / 1000.0
    assert float(target.utility_cost) == pytest.approx(bill)
    assert float(target.hpr_operating_cost) / 8300.0 == pytest.approx(bill)


def test_a_penalty_counts_heat_at_the_dearest_level(monkeypatch):
    # What the machine must serve and leaves counts at what the 1,600 kW load
    # costs at 70 $/MWh, not at the mean of the two steams.
    priced = {}
    scale = hp_shared.hpr_penalty_cost_scale

    def watched(args):
        priced["$/y"] = scale(args.model_copy(update={"hot_utility_capital_cost": 0.0}))
        return priced["$/y"]

    monkeypatch.setattr(hp_shared, "hpr_penalty_cost_scale", watched)
    _target_of_machine(monkeypatch, "carnot_heat_pump", _TWO_STEAMS, **_HEATS_C1)

    assert priced["$/y"] == pytest.approx(1600.0 * 70.0 / 1000.0 * 8300.0)


def test_a_refrigerators_water_is_the_cases_own(monkeypatch):
    # Water at 15 to 18 degC, 5 K below what it cools, takes a condenser's heat
    # from 23 degC up. The search went by the built-in water, from 30 degC.
    searched = {}
    evaluate = hp_shared.evaluate_carnot_hpr_result

    def watched(*, args, **state):
        searched["water"] = args.T_cooling_water + args.dt_cooling_water
        return evaluate(args=args, **state)

    monkeypatch.setattr(hp_shared, "evaluate_carnot_hpr_result", watched)
    chilled = {
        "streams": [_process_stream("H1", 12.0, 7.0, 1000.0)],
        "utilities": [
            _case_utility("CW", "Cold", 15.0, 18.0, 5.0),
            _case_utility("Brine", "Cold", -5.0, 0.0, 60.0),
        ],
    }
    _target_of_machine(
        monkeypatch,
        "carnot_refrigeration",
        chilled,
        condenser=(30.0, 1100.0),
        evaporator=(1.0, 1000.0),
    )

    assert searched["water"] == pytest.approx(23.0)


def test_compute_entropic_average_temperature_in_K_constant_temperature():
    result = hp_shared.compute_entropic_mean_temperature(
        np.array([60.0, 60.0, 60.0]),
        np.array([100.0, 150.0, 200.0]),
    )
    np.testing.assert_allclose(result, 60.0 + 273.15)


def test_compute_entropic_average_temperature_in_K_zero_net_duty_uses_arithmetic_mean():
    result = hp_shared.compute_entropic_mean_temperature(
        np.array([40.0, 60.0, 80.0]),
        np.zeros(3),
    )
    np.testing.assert_allclose(result, 60.0 + 273.15)


def test_carnot_helpers_return_scalars_and_arrays_for_feasible_and_infeasible_lifts():
    assert hp_shared.calc_carnot_heat_pump_cop(350.0, 300.0, 0.5) == pytest.approx(4.0)
    cop = hp_shared.calc_carnot_heat_pump_cop(
        np.array([350.0, 300.0]), np.array([300.0, 300.0]), 0.5
    )
    np.testing.assert_allclose(cop, np.array([4.0, np.inf]))

    assert hp_shared.calc_carnot_heat_engine_eta(350.0, 300.0, 0.5) == pytest.approx(
        (1.0 - 300.0 / 350.0) * 0.5
    )
    eta = hp_shared.calc_carnot_heat_engine_eta(
        np.array([350.0, 300.0]), np.array([300.0, 300.0]), 0.5
    )
    np.testing.assert_allclose(eta, np.array([(1.0 - 300.0 / 350.0) * 0.5, 0.0]))


def test_prepare_latent_hp_profile_merges_hot_segments_and_sums_duty():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [150.0, 149.7, 130.0], [10.0, 5.0, 20.0], dT_phase_change=1.0, is_hot=True
    )
    np.testing.assert_allclose(T_out, np.array([150.0, 130.0]))
    np.testing.assert_allclose(Q_out, np.array([15.0, 20.0]))


def test_prepare_latent_hp_profile_merges_hot_segments_and_sums_duty_consecutively():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [150.0, 149.7, 149.01, 130.0],
        [10.0, 2.0, 3.0, 20.0],
        dT_phase_change=1.0,
        is_hot=True,
    )
    np.testing.assert_allclose(T_out, np.array([150.0, 130.0]))
    np.testing.assert_allclose(Q_out, np.array([15.0, 20.0]))


def test_prepare_latent_hp_profile_merges_cold_segments_with_lower_temperature():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [60.0, 45.0, 30.4, 30.0],
        [12.5, 10.0, 7.5, 5.0],
        dT_phase_change=1.0,
        is_hot=False,
    )
    np.testing.assert_allclose(T_out, np.array([60.0, 45.0, 30.0]))
    np.testing.assert_allclose(Q_out, np.array([12.5, 10.0, 12.5]))


def test_prepare_latent_hp_profile_merges_cold_segments_with_complex_temperature():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [31.5, 30.8, 30.4, 30.0],
        [12.5, 10.0, 7.5, 5.0],
        dT_phase_change=1.0,
        is_hot=False,
    )
    np.testing.assert_allclose(T_out, np.array([31.5, 30.0]))
    np.testing.assert_allclose(Q_out, np.array([12.5, 22.5]))


def test_prepare_latent_hp_profile_keeps_unique_sequences_unchanged():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [180.0, 160.0, 140.0], [8.0, 6.0, 4.0], dT_phase_change=0.5, is_hot=True
    )
    np.testing.assert_allclose(T_out, np.array([180.0, 160.0, 140.0]))
    np.testing.assert_allclose(Q_out, np.array([8.0, 6.0, 4.0]))


def test_prepare_latent_hp_profile_handles_empty_input():
    T_out, Q_out = hp_streams._get_carnot_hpr_cycle_cascade_profile(
        [], [], dT_phase_change=1.0, is_hot=True
    )
    assert len(T_out) == 0
    assert len(Q_out) == 0


def test_validate_vapour_hp_refrigerant_ls_defaults_to_water_and_matches_length():
    refrigerants = hp_shared.validate_vapour_hp_refrigerant_ls(
        3, SimpleNamespace(refrigerant_ls=[])
    )
    assert refrigerants == ["water", "water", "water"]


def test_validate_vapour_hp_refrigerant_ls_preserves_length_when_provided():
    refrigerants = hp_shared.validate_vapour_hp_refrigerant_ls(
        2,
        SimpleNamespace(refrigerant_ls=["Water", "Ammonia"], do_refrigerant_sort=True),
    )
    assert len(refrigerants) == 2
    assert refrigerants[0] == "Water"


def test_validate_vapour_hp_refrigerant_ls_extends_to_match_n_cond():
    refrigerants = hp_shared.validate_vapour_hp_refrigerant_ls(
        4,
        SimpleNamespace(refrigerant_ls=["Ammonia", "Water"], do_refrigerant_sort=True),
    )
    assert refrigerants[:2] == ["Water", "Ammonia"]
    assert refrigerants[2:] == ["Ammonia", "Ammonia"]


def _stage_fluid_args(refrigerants, *, sort=True):
    # The default stage limits: 15 pressure ratio, 60 bar discharge (140 for
    # CO2), 0.5 bar suction.
    return SimpleNamespace(
        refrigerant_ls=refrigerants,
        do_refrigerant_sort=sort,
        max_pressure_ratio=15.0,
        max_discharge_pressure=60e5,
        max_discharge_pressure_co2=140e5,
        min_suction_pressure=0.5e5,
        min_stage_lift=10.0,
    )


def test_a_stage_whose_fluid_cannot_work_there_takes_a_listed_fluid_that_can():
    # basic_pinch's best cascade uses one stage of four, water from 137.5 to
    # 157.1 C; by position that stage is ammonia, which cannot condense above
    # its 132 C critical point, so the default search found no design.
    fluids = hp_shared.stage_refrigerants(
        [150.0, 137.5],
        [170.0, 157.1],
        _stage_fluid_args(["WATER", "AMMONIA"]),
    )

    assert fluids == ["WATER", "WATER"]


def test_a_stage_takes_the_working_fluid_of_lowest_critical_temperature():
    # Water's suction at 40 C is 0.07 bar, under the 0.5 bar floor; ammonia
    # and propane both work from 40 to 70 C. The one with the lower critical
    # temperature is the one that suits the lower stages of a cascade, as the
    # positional order (hottest critical point first) intends.
    fluids = hp_shared.stage_refrigerants(
        [40.0],
        [70.0],
        _stage_fluid_args(["Water", "Ammonia", "n-Propane"]),
    )

    assert fluids == ["n-Propane"]


def test_stage_fluids_given_in_order_are_kept_where_they_cannot_work():
    # With HPR_REFRIGERANT_SORT_ENABLED off the list is one fluid per stage,
    # the user's own choice (and each screened fluid set's), so it stands.
    fluids = hp_shared.stage_refrigerants(
        [150.0, 137.5],
        [170.0, 157.1],
        _stage_fluid_args(["WATER", "AMMONIA"], sort=False),
    )

    assert fluids == ["WATER", "AMMONIA"]


def test_a_fluid_below_its_triple_point_cannot_work_a_stage():
    # CoolProp has no saturation state for water at -10 C.
    fluids = hp_shared.stage_refrigerants(
        [-10.0], [20.0], _stage_fluid_args(["Water", "Ammonia"])
    )

    assert fluids == ["Ammonia"]


def test_a_fluid_cannot_work_a_stage_below_its_minimum_temperature():
    # Without a suction floor water's pressures, extrapolated below its
    # triple point, pass every limit at -10 C; the cycle rejects water there
    # (review of #748).
    args = _stage_fluid_args(["Water", "Ammonia"])
    args.min_suction_pressure = None

    fluids = hp_shared.stage_refrigerants([-10.0], [20.0], args)

    assert fluids == ["Ammonia"]


def test_carbon_dioxide_works_a_stage_within_its_own_discharge_limit():
    # CO2 condenses at 69 bar at 28 C: over the 60 bar limit, within the
    # 140 bar one the cycle holds CO2 to.
    fluids = hp_shared.stage_refrigerants(
        [0.0], [28.0], _stage_fluid_args(["Water", "CO2"])
    )

    assert fluids == ["CO2"]


def test_a_stage_chooses_from_every_listed_fluid_not_only_the_positional_ones():
    # A one-stage search keeps one positional fluid (water) of the two
    # listed; ammonia can still step in where water cannot work (review of
    # #748).
    args = _stage_fluid_args(["Water"])
    args.refrigerant_candidates = ["Water", "Ammonia"]

    fluids = hp_shared.stage_refrigerants([40.0], [70.0], args)

    assert fluids == ["Ammonia"]


def test_an_evaporator_is_floored_where_any_listed_fluid_can_still_evaporate():
    # Floored at the positional water's minimum, a -10 C refrigeration
    # evaporator rose to 0.01 C though ammonia, also listed, works there
    # (review of #748).
    args = _stage_fluid_args(["Water"])
    args.refrigerant_candidates = ["Water", "Ammonia"]

    T_evap = hp_shared.floor_stage_evaporating_temperatures(
        np.array([-10.0]), args, any_listed=True
    )

    np.testing.assert_allclose(T_evap, [-10.0])


def test_an_evaporator_of_fixed_fluids_is_floored_at_its_own_fluid():
    # Parallel and VC+MVR stages run their positional fluids, so a sorted
    # list does not lower their floors (review of #748).
    args = _stage_fluid_args(["Water"])
    args.refrigerant_candidates = ["Water", "Ammonia"]

    T_evap = hp_shared.floor_stage_evaporating_temperatures(np.array([-10.0]), args)

    np.testing.assert_allclose(T_evap, [0.010001], atol=1e-6)


def test_a_stage_of_a_weighted_mixture_is_judged_as_the_mixture():
    # CoolProp's PropsSI refuses mole fractions that do not sum to one, as a
    # fluid spec may give them; the stage choice raised on every evaluation
    # (review of #754).
    fluids = hp_shared.stage_refrigerants(
        [0.0], [30.0], _stage_fluid_args(["HEOS::R32[2]&R125[3]", "Ammonia"])
    )

    assert fluids == ["HEOS::R32[2]&R125[3]"]


def test_a_fluid_coolprop_cannot_evaluate_cannot_work_a_stage(monkeypatch):
    # A mixture's saturation flash can fail; the stage choice must not raise
    # on every evaluation for it (review of #754).
    real = hp_shared._stage_saturation_pressure

    def fails_for_water(fluid, T, quality):
        if fluid == "Water":
            raise ValueError("flash failed")
        return real(fluid, T, quality)

    monkeypatch.setattr(hp_shared, "_stage_saturation_pressure", fails_for_water)

    fluids = hp_shared.stage_refrigerants(
        [82.0], [95.0], _stage_fluid_args(["Water", "Ammonia"])
    )

    assert fluids == ["Ammonia"]


def test_the_warm_start_reads_no_saturation_pressure_above_the_critical_point():
    # The warm-start fit takes a missing pressure-ratio ceiling as unbounded;
    # the stage choice's own pressure helper, which raises, replaced it
    # under the same name (review of #756).
    assert np.isnan(hp_shared._saturation_pressure("Ammonia", 200.0, 0.0))


def test_each_thread_judges_stage_fluids_on_its_own_coolprop_state():
    # A state is updated then read; periods targeted on concurrent threads
    # shared one per fluid (review of #756).
    import threading

    here = hp_shared._saturation_state("Water")
    there = []
    worker = threading.Thread(
        target=lambda: there.append(hp_shared._saturation_state("Water"))
    )
    worker.start()
    worker.join()

    assert hp_shared._saturation_state("Water") is here
    assert there[0] is not here


def test_misc_heat_pump_helpers_and_stream_builders():
    with pytest.raises(ValueError, match="Infeasible temperature interval"):
        hp_preprocessing._create_stream_collection_of_background_profile(
            T_vals=np.array([100.0, 100.0]),
            H_vals=np.array([0.0, 10.0]),
        )

    hot = hp_preprocessing._create_stream_collection_of_background_profile(
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_vals=np.array([0.0, -30.0, 20.0]),
    )
    cold = hp_preprocessing._create_stream_collection_of_background_profile(
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_vals=np.array([0.0, 30.0, -20.0]),
    )
    assert isinstance(hot, StreamCollection)
    assert isinstance(cold, StreamCollection)

    q_vals = hp_streams.get_Q_vals_at_T_hpr_from_bckgrd_profile(
        T_hpr=np.array([100.0, 60.0]),
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_vals=np.array([100.0, 50.0, 0.0]),
        is_cond=False,
    )
    assert q_vals.shape == (2,)

    t_avg = hp_shared.compute_entropic_mean_temperature(
        np.array([300.0, 310.0]), np.array([10.0, 5.0]), input_T_units="K"
    )
    assert t_avg > 0.0

    refs = hp_shared.validate_vapour_hp_refrigerant_ls(
        1, _base_args(refrigerant_ls=["R134A", "R600"], do_refrigerant_sort=False)
    )
    assert refs == ["R134A"]

    streams = hp_streams._build_latent_streams(
        T_ls=np.array([110.0, 109.2, 80.0]),
        dT_phase_change=1.0,
        Q_ls=np.array([20.0, 10.0, 30.0]),
        is_hot=True,
        prefix="HP",
    )
    assert len(streams) >= 2

    amb0 = hp_streams.get_ambient_air_stream(0.0, 0.0, _base_args())
    amb_pos = hp_streams.get_ambient_air_stream(10.0, 0.0, _base_args())
    amb_neg = hp_streams.get_ambient_air_stream(0.0, 10.0, _base_args())
    assert len(amb0) == 0
    assert len(amb_pos) == 1
    assert len(amb_neg) == 1


def test_simulated_hpr_annualized_costs_price_utilities_and_installed_capital():
    args = _base_args(
        ele_price=100.0,
        annual_op_time=1000.0,
        heat_to_power_ratio=0.5,
        cooling_water_to_power_ratio=0.025,
        refrigeration_to_power_ratio=0.5,
        discount_rate=0.1,
        serv_life=10.0,
    )

    costs = hp_shared.calc_simulated_hpr_annualized_costs(
        work=10.0,
        Q_ext_heat=8.0,
        Q_cooling_water=4.0,
        Q_refrigeration=2.0,
        machine_capital=[600_000.0, 400_000.0],
        penalty_weight=2.0,
        args=args,
    )

    assert isinstance(costs, SimulatedHPRAnnualizedCostAccounting)
    assert isinstance(costs.hpr_operating_cost, Value)
    assert costs.hpr_operating_cost.unit == "$/y"
    # 10 kW power + 8 kW heat at 0.5 + 4 kW cooling water at 0.025
    # + 2 kW refrigeration at 0.5, at $100/MWh for 1000 h.
    assert costs.hpr_operating_cost.value == pytest.approx(1510.0)
    # The machines' installed capital adds up.
    assert costs.hpr_capital_cost.unit == "$"
    assert costs.hpr_capital_cost.value == pytest.approx(1_000_000.0)
    assert costs.hpr_machine_capital_costs == (600_000.0, 400_000.0)
    assert costs.hpr_total_annualized_cost.unit == "$/y"
    assert costs.feasibility_penalty.unit == "$/y"
    # The weight prices at the no-heat-pump cost of Q_hpr_target: 200 kW of
    # hot utility at 0.5 x $100/MWh for 1000 h (no utility capital here).
    assert hp_shared.hpr_penalty_cost_scale(args) == pytest.approx(10000.0)
    assert costs.feasibility_penalty.value == pytest.approx(2.0 * 10000.0)


def test_heat_costs_its_price_where_electricity_is_free():
    # A ratio counts in $/MWh there. It counted nothing (V-02).
    args = _base_args(ele_price=0.0, annual_op_time=8000.0, heat_to_power_ratio=50.0)

    costs = hp_shared.calc_simulated_hpr_annualized_costs(
        work=300.0,
        Q_ext_heat=1000.0,
        Q_cooling_water=0.0,
        Q_refrigeration=0.0,
        machine_capital=(),
        penalty_weight=0.0,
        args=args,
    )

    assert costs.hpr_operating_cost.value == pytest.approx(400_000.0)


@pytest.mark.parametrize(
    ("ratio", "duty"),
    [
        ("heat_to_power_ratio", "Q_ext_heat"),
        ("cooling_water_to_power_ratio", "Q_cooling_water"),
        ("refrigeration_to_power_ratio", "Q_refrigeration"),
    ],
)
def test_a_utility_that_earns_a_credit_lowers_the_operating_cost(ratio, duty):
    # Steam sold for 26 $/MWh: 100 kW of it earns 2,600 $ in 1,000 h, which a
    # machine that takes the heat gives up. It counted as nothing (R-PAY-2).
    ratios = dict.fromkeys(
        (
            "heat_to_power_ratio",
            "cooling_water_to_power_ratio",
            "refrigeration_to_power_ratio",
        ),
        0.0,
    )
    duties = {"Q_ext_heat": 0.0, "Q_cooling_water": 0.0, "Q_refrigeration": 0.0}

    costs = hp_shared.calc_simulated_hpr_annualized_costs(
        work=0.0,
        **(duties | {duty: 100.0}),
        machine_capital=[],
        penalty_weight=0.0,
        args=_base_args(
            ele_price=100.0, annual_op_time=1000.0, **(ratios | {ratio: -0.26})
        ),
    )

    assert costs.hpr_operating_cost.value == pytest.approx(-2600.0)


def test_annualized_costs_credit_utility_capital_and_can_drop_capital_recovery():
    kwargs = dict(
        ele_price=100.0,
        annual_op_time=1000.0,
        heat_to_power_ratio=1.0,
        refrigeration_to_power_ratio=0.5,
        discount_rate=0.1,
        serv_life=10.0,
        hot_utility_capital_cost=100.0,
        refrigeration_capital_cost=500.0,
    )
    crf = 0.1 * 1.1**10 / (1.1**10 - 1.0)

    def costs(**flags):
        return hp_shared.calc_simulated_hpr_annualized_costs(
            work=10.0,
            Q_ext_heat=8.0,
            Q_cooling_water=0.0,
            Q_refrigeration=2.0,
            machine_capital=[1_000_000.0],
            penalty_weight=0.0,
            args=_base_args(**kwargs, **flags),
        )

    both = costs()
    # 8 kW of hot utility at $100/kW and 2 kW of refrigeration at $500/kW.
    assert both.hpr_utility_annualized_capital_cost.value == pytest.approx(1800.0 * crf)
    assert both.hpr_total_annualized_cost.value == pytest.approx(
        both.hpr_operating_cost.value
        + both.hpr_annualized_capital_cost.value
        + both.hpr_utility_annualized_capital_cost.value
    )

    no_hp = costs(hpr_capital_recovery=False)
    assert no_hp.hpr_capital_cost.value == pytest.approx(both.hpr_capital_cost.value)
    assert no_hp.hpr_annualized_capital_cost.value == 0.0
    assert no_hp.hpr_total_annualized_cost.value == pytest.approx(
        both.hpr_total_annualized_cost.value - both.hpr_annualized_capital_cost.value
    )

    no_utility = costs(utility_capital_recovery=False)
    assert no_utility.hpr_utility_annualized_capital_cost.value == 0.0


def test_default_refrigeration_ratio_uses_carnot_cop_to_cooling_water():
    costing = SimpleNamespace(
        hpr_price_ratio_cooling_water_to_ele=0.025,
        hpr_cooling_water_temperature=25.0,
        hpr_cooling_water_dt_min=5.0,
        hpr_refrigeration_eta_ii=0.4,
        hpr_refrigeration_dt=5.0,
    )

    cold = hp_preprocessing.default_refrigeration_to_power_ratio(
        T_min=-10.0, costing=costing
    )
    warm = hp_preprocessing.default_refrigeration_to_power_ratio(
        T_min=50.0, costing=costing
    )

    # Evaporating at -15 C, rejecting at 30 C.
    cop = 0.4 * 258.15 / 45.0
    assert cold == pytest.approx(1.0 / cop)
    # No refrigeration needed above the cooling-water level.
    assert warm == pytest.approx(0.025)


def test_cycle_penalty_ignores_missing_and_negative_terms():
    args = _base_args(eta_penalty=0.001, rho_penalty=10.0)

    assert hp_shared._cycle_penalty(args=args) == 0.0
    assert (
        hp_shared._cycle_penalty(
            args=args,
            cycle_penalty_terms=[-1.0, 0.0],
        )
        == 0.0
    )


def test_cycle_penalty_scores_only_cycle_terms():
    args = _base_args(eta_penalty=0.0, rho_penalty=2.0)

    penalty = hp_shared._cycle_penalty(
        args=args,
        cycle_penalty_terms=[3.0, -10.0, 4.0],
    )

    # rho * sum(r + r^2), r = g / Q_hpr_target, over the positive terms only.
    relative = (3.0 / 200.0, 4.0 / 200.0)
    assert penalty == pytest.approx(2.0 * sum(r + r**2 for r in relative))


def test_vapour_refrigeration_penalises_unserved_cooling():
    # 100 kW must be removed between 15 C and 5 C, below where air can take
    # it, and no refrigerator serves it.
    def evaluate(is_heat_pumping):
        args = _base_args(
            T_hot=np.array([15.0, 5.0]),
            H_hot=np.array([0.0, -100.0]),
            T_cold=np.array([95.0, 45.0]),
            H_cold=np.array([0.0, 0.0]),
            z_amb_hot=np.zeros(2),
            z_amb_cold=np.zeros(2),
            Q_heat_max=0.0,
            Q_cool_max=100.0,
            is_heat_pumping=is_heat_pumping,
        )
        return hp_shared.evaluate_vapour_hpr_result(
            args=args,
            state=HPRParsedState(Q_amb_hot=0.0, Q_amb_cold=0.0),
            work=0.0,
            work_arr=np.array([]),
            Q_heat=np.array([]),
            Q_cool=np.array([]),
            cop_h=1.0,
            hpr_streams=StreamCollection(),
        )

    refrigeration = evaluate(False)
    heat_pump = evaluate(True)

    assert refrigeration.Q_ext_cold == pytest.approx(100.0)
    assert refrigeration.feasibility_penalty > 0.0
    assert heat_pump.feasibility_penalty == pytest.approx(0.0)


def test_a_vapour_result_reports_the_fluids_its_stages_ran_on():
    # A stage may run on another listed fluid than its position gives; the
    # design point solves the design again from these, so they must be the
    # fluids the stages ran on.
    args = _base_args(refrigerant_ls=["WATER", "AMMONIA"])

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(refrigerants=("WATER", "WATER")),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
    )

    assert result.refrigerants == ("WATER", "WATER")


def test_vapour_evaluator_keeps_background_profiles_out_of_one_point_match():
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
    )

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        ),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
    )

    # Cold streams above ambient still need external heat, while air takes the
    # hot streams' heat above ambient for free.
    assert result.Q_ext_heat == pytest.approx(100.0)
    assert result.Q_ext_cold == pytest.approx(0.0)
    assert result.Q_amb_cold == pytest.approx(100.0)


def test_vapour_evaluator_scores_its_operating_cost_when_chosen():
    # 100 kW of heating is left to hot utility and air takes 100 kW of hot
    # process heat; the machine draws 40 kW. HPR_OBJECTIVE "operating_cost"
    # prices these in power over the targeted 200 kW, with no capital:
    # (40 + 100 x 1.0 + 100 x 0.5) / 200.
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        cooling_water_to_power_ratio=0.5,
        objective="operating_cost",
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

    assert result.obj == pytest.approx(0.95)


def test_vapour_evaluator_scores_its_work_alone_under_least_work():
    # HPR_OBJECTIVE "least_work" ranks a design on its work over the targeted
    # duty: 40 / 200, where the operating cost adds the 100 kW left to
    # cooling water at 0.5 (0.45).
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        cooling_water_to_power_ratio=0.5,
        objective="least_work",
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

    assert result.obj == pytest.approx(0.2)


def test_least_work_penalises_heating_left_to_hot_utility_without_enforcing():
    # Least work at a free load drifts to no machine, so "least_work" fixes
    # the load itself (decided 2026-12-14): the 100 kW left to hot utility is
    # penalised though HPR_ENFORCE_HEATING_DUTY is off.
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        cooling_water_to_power_ratio=0.5,
        objective="least_work",
        enforce_heating_duty=False,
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

    assert result.feasibility_penalty > 0.0


def test_a_vapour_design_over_its_capital_budget_is_penalised(monkeypatch):
    # HPR_CAPITAL_BUDGET caps installed capital whatever the objective: a
    # 1000 $ machine against a 500 $ budget is 100 % over it.
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _machine: 1000.0)
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        capital_budget=500.0,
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

    assert result.feasibility_penalty > 0.0


def test_a_vapour_candidate_of_infinite_capital_is_rejected_under_a_budget(
    monkeypatch,
):
    # As for a Carnot candidate (review finding 16): infinite capital is
    # over any HPR_CAPITAL_BUDGET and no finite penalty.
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _m: float("inf"))
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        capital_budget=500.0,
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

    assert not result.success


def test_a_vapour_candidate_of_infinite_capital_is_rejected_without_a_budget(
    monkeypatch,
):
    # An objective that leaves capital out ranked such a design best, and its
    # report then raised a ValidationError about the infinite cost (C-05).
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _m: float("inf"))
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        objective="operating_cost",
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

    assert not result.success
    assert "infinite installed capital" in result.failure_reason


def test_the_no_heat_pump_baseline_prices_the_process_utilities_alone():
    # Payback's saving is measured against the operating cost with no heat
    # pump: here 100 kW of hot utility and 100 kW to cooling water.
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -100.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        cooling_water_to_power_ratio=0.5,
    )
    expected = hp_shared.calc_simulated_hpr_annualized_costs(
        work=0.0,
        Q_ext_heat=100.0,
        Q_cooling_water=100.0,
        Q_refrigeration=0.0,
        machine_capital=[],
        penalty_weight=0.0,
        args=args,
    ).hpr_operating_cost

    baseline = hp_shared.no_heat_pump_operating_cost(args)

    assert baseline.to("$/y").value == pytest.approx(expected.to("$/y").value)


def test_a_vapour_design_under_payback_scores_capital_over_its_saving(
    monkeypatch,
):
    # Simple payback in years: the heat pump's installed capital over its
    # annual saving on the operating cost with no heat pump.
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _machine: 1000.0)
    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e6, "$/y")
    )
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        objective="payback",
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

    saving = 1e6 - float(result.hpr_operating_cost.to("$/y").value)
    assert result.obj == pytest.approx(1000.0 / saving)


def test_a_vapour_payback_takes_its_penalty_off_the_saving(monkeypatch):
    # As a Carnot design's and a shared machine's year (C-13).
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _machine: 1000.0)
    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e7, "$/y")
    )

    def design(objective):
        return hp_shared.evaluate_vapour_hpr_result(
            args=_base_args(
                T_hot=np.array([100.0, 50.0]),
                H_hot=np.array([0.0, 0.0]),
                T_cold=np.array([95.0, 45.0]),
                H_cold=np.array([0.0, 0.0]),
                z_amb_hot=np.zeros(2),
                z_amb_cold=np.zeros(2),
                Q_heat_max=100.0,
                Q_cool_max=100.0,
                objective=objective,
            ),
            state=HPRParsedState(Q_amb_hot=0.0, Q_amb_cold=0.0),
            work=40.0,
            work_arr=np.array([40.0]),
            Q_heat=np.array([]),
            Q_cool=np.array([]),
            cop_h=1.0,
            hpr_streams=StreamCollection(),
            penalty_terms=[5.0],
        )

    penalty = design("total_annualised_cost").feasibility_penalty
    result = design("payback")

    saving = 1e7 - float(result.hpr_operating_cost.to("$/y").value)
    assert penalty > 0.0
    assert result.obj == pytest.approx(1000.0 / (saving - penalty))


def test_a_payback_design_with_no_saving_is_no_target(monkeypatch):
    # Decided 2026-12-14: a design that saves nothing on the operating cost
    # with no heat pump never pays back, so it is no heat pump target.
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON
    from OpenPinch.analysis.heat_pumps.common.capital import MachineComponents

    monkeypatch.setattr(
        hp_shared, "machine_components", lambda *_a, **_k: (MachineComponents(),)
    )
    monkeypatch.setattr(hp_shared, "installed_capital", lambda _machine: 1000.0)
    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(0.0, "$/y")
    )
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=100.0,
        Q_cool_max=100.0,
        objective="payback",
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

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def test_vapour_evaluator_penalises_hpr_self_match_without_one_point_cascade():
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=0.0,
        Q_cool_max=0.0,
    )
    hpr_streams = _sc(
        _stream("cond", 120.0, 100.0, 100.0, is_process_stream=False),
        _stream("evap", 40.0, 60.0, 100.0, is_process_stream=False),
    )

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        ),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([100.0]),
        Q_cool=np.array([100.0]),
        cop_h=1.0,
        hpr_streams=hpr_streams,
    )

    assert result.Q_ext == pytest.approx(0.0)
    assert result.feasibility_penalty > 0.0


def test_vapour_evaluator_uses_air_only_where_the_cascade_can():
    # Hot process heat: 100 kW released 100-50 C (above the 20 C air level)
    # and 40 kW released 15-5 C (below it). Air takes only the first.
    args = _base_args(
        T_hot=np.array([100.0, 50.0, 15.0, 5.0]),
        H_hot=np.array([0.0, -100.0, -100.0, -140.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([0.0, 0.0]),
        z_amb_hot=np.zeros(4),
        z_amb_cold=np.zeros(2),
        Q_heat_max=0.0,
        Q_cool_max=140.0,
    )

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
    )

    assert result.Q_amb_cold == pytest.approx(100.0)
    assert result.Q_ext_cold == pytest.approx(40.0)
    assert result.Q_amb_hot == pytest.approx(0.0)
    assert result.feasibility_penalty == pytest.approx(0.0)


def test_carnot_debug_plot_uses_unmodified_background_profiles(monkeypatch):
    args = _base_args()

    def fake_plot(T_hot, H_hot, T_cold, H_cold, *_args, **_kwargs):
        assert len(T_hot) == len(H_hot)
        assert len(T_cold) == len(H_cold)
        np.testing.assert_allclose(T_hot, args.T_hot)
        np.testing.assert_allclose(T_cold, args.T_cold)
        return "figure"

    monkeypatch.setattr(hp_plotting, "plot_multi_hp_profiles_from_results", fake_plot)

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
        debug=True,
    )

    assert result.artifacts.debug_figure == "figure"


def test_a_carnot_target_prices_its_motor_and_exchangers_when_asked():
    # Decided 2026-12-14: under "total_annualised_cost" a Carnot machine has
    # capital: its work through the motor law (no compressor, since a Carnot
    # cycle has no fluid to size one on) and its exchangers on area.
    from OpenPinch.analysis.heat_pumps.common.capital import CompressorDuty
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="total_annualised_cost",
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

    (machine,) = result.hpr_machine_components
    assert machine.compressors == (
        CompressorDuty(fluid="R134a", volume_flow=0.0, shaft_power=10.0),
    )
    assert result.obj == pytest.approx(
        float(result.hpr_total_annualized_cost.to("$/y").value)
        + result.feasibility_penalty
    )


def test_a_priced_carnot_target_reports_its_motor_as_its_internal_capital():
    # A network records a priced machine at its capital without its process
    # and air exchangers, which the network prices (decision 3 of
    # 2026-12-15): for a Carnot machine, its motor alone.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
        installed_capital,
    )
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="total_annualised_cost",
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

    motor = MachineComponents(
        compressors=(CompressorDuty(fluid="R134a", volume_flow=0.0, shaft_power=10.0),)
    )
    assert result.hpr_machine_internal_capital_costs == pytest.approx(
        (installed_capital(motor),)
    )


def test_a_capital_priced_carnot_refrigerator_is_penalised_for_unserved_cold():
    # A refrigerator must serve its targeted coldest cooling under every
    # objective: here 157 of 160 kW is left to default refrigeration.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="total_annualised_cost",
        is_heat_pumping=False,
        T_hot=np.array([10.0, 0.0, -10.0]),
        H_hot=np.array([0.0, -80.0, -160.0]),
        Q_hpr_target=160.0,
        refrigeration_to_power_ratio=0.5,
    )

    result = hp_shared.evaluate_carnot_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            T_cond=np.array([40.0]),
            T_evap=np.array([-15.0]),
        ),
        w_net=1.0,
        w_hpr=np.array([1.0]),
        Q_cond_total=np.array([4.0]),
        Q_evap_total=np.array([3.0]),
    )

    assert result.Q_refrigeration == pytest.approx(157.0)
    assert result.feasibility_penalty > 0.0


def test_a_least_work_carnot_target_scores_its_work_with_its_load_fixed():
    # 160 of the 200 kW heating is left to hot utility (no allowance): under
    # "least_work" that is unserved duty, penalised in power, and the
    # objective is the work and that penalty over the targeted duty.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="least_work",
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

    assert result.feasibility_penalty > 0.0
    assert result.obj == pytest.approx((10.0 + result.feasibility_penalty) / 200.0)


def test_a_carnot_target_meets_its_enforced_heating_duty():
    # Carnot targets ignored HPR_ENFORCE_HEATING_DUTY; the 160 kW of the 200
    # kW target left to hot utility is now penalised, as for vapour
    # compression.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        enforce_heating_duty=True,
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

    assert result.feasibility_penalty > 0.0


def test_a_carnot_target_over_its_capital_budget_is_penalised():
    # The budget caps capital whatever the objective, so a Carnot target
    # with one prices its machine even under its own operating cost.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        capital_budget=1.0,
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

    assert result.hpr_capital_cost.to("$").value > 1.0
    assert result.feasibility_penalty > 0.0


def test_a_carnot_candidate_of_infinite_capital_is_rejected_under_a_budget(
    monkeypatch,
):
    # Review finding 16: one basic_pinch candidate's condenser area is
    # infinite, so its capital is; under any HPR_CAPITAL_BUDGET that became
    # an infinite penalty and crashed the Carnot target ("HPR penalty terms
    # must be finite"). It is a candidate over the budget, rejected.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(hp_shared, "installed_capital", lambda _m: float("inf"))
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        capital_budget=1.0,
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

    assert not result.success


def test_a_carnot_candidate_of_infinite_capital_is_rejected_without_a_budget(
    monkeypatch,
):
    # As for a vapour compression candidate (C-05): a machine priced under
    # total annualised cost that cannot be built is refused with its reason.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(hp_shared, "installed_capital", lambda _m: float("inf"))
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="total_annualised_cost",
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

    assert not result.success


def test_a_carnot_target_under_payback_prices_its_capital(monkeypatch):
    # Payback needs the heat pump's capital, so a Carnot target prices its
    # machine under it, as under "total_annualised_cost". The saving is above
    # the penalty of the load this machine leaves.
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e7, "$/y")
    )
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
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

    assert result.hpr_capital_cost is not None


def test_a_carnot_target_under_payback_scores_capital_over_its_saving(monkeypatch):
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e7, "$/y")
    )
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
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

    capital = float(result.hpr_capital_cost.to("$").value)
    saving = 1e7 - float(result.hpr_operating_cost.to("$/y").value)
    assert result.obj == pytest.approx(capital / saving + result.feasibility_penalty)


def test_a_carnot_payback_takes_its_penalty_off_the_saving(monkeypatch):
    # As the year of a shared machine does. It was added as years at the
    # service life, so a design short of its load could still rank first and
    # was reported without it (C-13).
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e7, "$/y")
    )

    def design(objective):
        return hp_shared.evaluate_carnot_hpr_result(
            args=_base_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
                objective=objective,
                enforce_heating_duty=True,
            ),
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

    penalty = design("total_annualised_cost").feasibility_penalty
    result = design("payback")

    capital = float(result.hpr_capital_cost.to("$").value)
    saving = 1e7 - float(result.hpr_operating_cost.to("$/y").value)
    assert penalty > 0.0
    assert result.obj == pytest.approx(capital / (saving - penalty))


@pytest.mark.parametrize(
    ("evaluations", "mode", "steered"),
    [
        (1500, hp_shared.HPREvaluationMode.SEARCH, True),
        (1500, hp_shared.HPREvaluationMode.FINAL, False),
        (1_000_000, hp_shared.HPREvaluationMode.SEARCH, False),
    ],
)
def test_few_evaluations_steer_a_payback_search_by_penalty_years(
    monkeypatch, evaluations, mode, steered
):
    # Taken off the saving, a penalty makes a cliff that a short search did not
    # get over: a Carnot refrigerator of 1.64 years was refused at 1,500
    # evaluations (second check of #880). What is reported stays the payback.
    from OpenPinch.contracts.hpr import HPRSearchBudget
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(1e7, "$/y")
    )

    def design(objective, life=20.0):
        return hp_shared.evaluate_carnot_hpr_result(
            args=_base_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
                objective=objective,
                enforce_heating_duty=True,
                serv_life=life,
                search_budget=HPRSearchBudget(maximum_evaluations=evaluations),
            ),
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
            artifact_mode=mode,
        )

    result = design("payback")
    capital = float(result.hpr_capital_cost.to("$").value)
    saving = 1e7 - float(result.hpr_operating_cost.to("$/y").value)
    penalty = design("total_annualised_cost").feasibility_penalty

    assert penalty > 0.0
    if steered:
        years = result.obj - capital / saving
        assert years == pytest.approx(result.feasibility_penalty)
        assert design("payback", 40.0).feasibility_penalty == pytest.approx(2 * years)
    else:
        assert result.obj == pytest.approx(capital / (saving - penalty))


def test_a_payback_design_whose_penalty_is_above_its_saving_ranks_by_its_load():
    # It never pays back, and the final check says how much it serves. Failed
    # while searching, it gave the search nothing to climb: basic_pinch lost
    # its vapour compression heat pump of 19.9 years.
    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        reject_penalised_design,
    )
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
    )

    def serving(duty):
        return hp_shared.evaluate_carnot_hpr_result(
            args=args,
            state=HPRParsedState(
                Q_amb_hot=0.0,
                Q_amb_cold=0.0,
                T_cond=np.array([100.0]),
                T_evap=np.array([60.0]),
            ),
            w_net=0.25 * duty,
            w_hpr=np.array([0.25 * duty]),
            Q_cond_total=np.array([duty]),
            Q_evap_total=np.array([0.75 * duty]),
        )

    small, large = serving(40.0), serving(80.0)

    assert large.obj < small.obj < float("inf")
    assert "It serves 40 of the 200 kW" in str(
        reject_penalised_design(small, args).failure_reason
    )


def test_a_carnot_payback_design_with_no_saving_is_no_target(monkeypatch):
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    monkeypatch.setattr(
        hp_shared, "no_heat_pump_operating_cost", lambda _args: Value(0.0, "$/y")
    )
    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        objective="payback",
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

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def test_a_carnot_search_evaluation_builds_no_streams(monkeypatch):
    # The search scores tens of thousands of candidates; building a domain
    # stream for each level was half of each evaluation's time.
    args = _base_args()
    built = []
    real = hp_streams.Stream

    def counting(*stream_args, **kwargs):
        built.append(kwargs.get("name"))
        return real(*stream_args, **kwargs)

    monkeypatch.setattr(hp_streams, "Stream", counting)

    hp_shared.evaluate_carnot_hpr_result(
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
        artifact_mode=hp_shared.HPREvaluationMode.SEARCH,
    )

    assert built == []


def test_vapour_debug_plot_uses_the_background_profiles(monkeypatch):
    args = _base_args()
    seen = {}

    def fake_plot(T_hot, H_hot, T_cold, H_cold, *_args, **_kwargs):
        seen["T_hot"] = T_hot
        assert len(T_hot) == len(H_hot)
        assert len(T_cold) == len(H_cold)
        return "figure"

    monkeypatch.setattr(hp_plotting, "plot_multi_hp_profiles_from_results", fake_plot)

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=50.0,
        ),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
        debug=True,
    )

    assert result.artifacts.debug_figure == "figure"
    np.testing.assert_allclose(seen["T_hot"], args.T_hot)


def test_vapour_evaluator_handles_empty_evaporator_side():
    args = _base_args(
        T_hot=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        bckgrd_hot_streams=StreamCollection(),
        bckgrd_cold_streams=_sc(
            _stream("sink", 45.0, 95.0, 100.0, is_process_stream=False)
        ),
        Q_heat_max=100.0,
        Q_cool_max=0.0,
    )

    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        ),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=StreamCollection(),
    )

    assert result.Q_ext_heat == pytest.approx(100.0)
    assert result.Q_ext_cold == pytest.approx(0.0)
    assert result.feasibility_penalty == pytest.approx(0.0)


def test_get_heat_pump_cascade_helper(monkeypatch):
    hot = _sc(_stream("H", 120.0, 110.0, 5.0, is_process_stream=False))
    cold = _sc(_stream("C", 70.0, 80.0, 5.0, is_process_stream=False))

    monkeypatch.setattr(
        hp_plotting,
        "create_problem_table_with_t_int",
        lambda streams, is_shifted, period_idx: ProblemTable(
            {
                ProblemTableLabel.T: [120.0, 80.0],
                ProblemTableLabel.H_HOT_UT: [0.0, 0.0],
                ProblemTableLabel.H_COLD_UT: [0.0, 0.0],
            }
        ),
    )
    monkeypatch.setattr(
        hp_plotting,
        "get_utility_heat_cascade",
        lambda *args, **kwargs: {
            "T_col": np.array([120.0, 80.0]),
            "updates": {
                ProblemTableLabel.H_HOT_UT: np.array([5.0, 0.0]),
                ProblemTableLabel.H_COLD_UT: np.array([3.0, 0.0]),
            },
        },
    )

    out = hp_plotting._get_hpr_cascade(hot, cold)
    assert len(out) == 3


def test_hpr_backend_result_derives_hot_and_cold_stream_views_from_combined_streams():
    hot_stream = _stream("cond", 120.0, 100.0, 10.0, is_process_stream=False)
    cold_stream = _stream("evap", 20.0, 40.0, 8.0, is_process_stream=False)
    hpr_streams = _sc(hot_stream, cold_stream)

    res = HPRBackendResult(
        obj=1.0,
        utility_tot=2.0,
        w_net=1.0,
        Q_ext_heat=0.5,
        Q_ext_cold=0.25,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        artifacts=HPRThermoArtifacts(hpr_streams=hpr_streams),
    )

    assert res.hpr_streams is hpr_streams
    assert len(res.hpr_hot_streams) == 1
    assert len(res.hpr_cold_streams) == 1


def test_coolprop_condensing_search_range_spans_the_whole_sink():
    # Above ammonia's ~132.3 degC critical point a CoolProp stage runs
    # transcritical, so the search covers the sink up to 200 degC.
    args = SimpleNamespace(T_cold=np.array([200.0, 60.0]), refrigerant_ls=["ammonia"])

    assert hp_shared.condensing_temperature_search_range(args) == (200.0, 60.0)


def test_condensing_caps_reuse_the_cached_mixture_critical_point():
    """A mixture critical point takes about 0.1 s, and the caps run per candidate."""
    spec = "R134a[0.5]&R245fa[0.5]"
    args = SimpleNamespace(
        T_cold=np.array([200.0, 60.0]),
        refrigerant_ls=[spec],
        simulation_backend="tespy",
    )
    hp_shared.critical_point.cache_clear()

    hp_shared.condensing_temperature_search_range(args)
    hp_shared.cap_stage_condensing_temperatures(np.array([150.0]), args)

    info = hp_shared.critical_point.cache_info()
    assert (info.misses, info.hits) == (1, 1)


def test_flooring_evaporators_looks_up_each_fluids_minimum_temperature_once(
    monkeypatch,
):
    """The floor runs for every candidate; the look-up took about 1 ms of each."""
    args = SimpleNamespace(refrigerant_ls=["water", "ammonia"])
    first = hp_shared.floor_stage_evaporating_temperatures(
        np.array([-10.0, -100.0]), args
    )

    def looked_up_again(*_args):
        raise AssertionError("The minimum temperature was looked up again.")

    monkeypatch.setattr(hp_shared._coolprop, "PropsSI", looked_up_again)

    again = hp_shared.floor_stage_evaporating_temperatures(
        np.array([-10.0, -100.0]), args
    )
    np.testing.assert_array_equal(again, first)


def test_only_tespy_condensing_search_range_stays_below_the_critical_point():
    # TESPy models subcritical cycles only (ammonia's Tcrit is ~132.3 degC).
    tespy = SimpleNamespace(
        T_cold=np.array([200.0, 60.0]),
        refrigerant_ls=["ammonia"],
        simulation_backend="tespy",
    )

    hot, cold = hp_shared.condensing_temperature_search_range(tespy)

    assert cold == 60.0
    t_crit = hp_shared._coolprop.PropsSI("Tcrit", "ammonia") - 273.15
    assert hot == pytest.approx(t_crit - hp_shared.SUBCRITICAL_CONDENSING_MARGIN_K)


def test_condensing_search_range_is_unchanged_when_no_cap_applies():
    within = SimpleNamespace(T_cold=np.array([120.0, 60.0]), refrigerant_ls=["water"])
    assert hp_shared.condensing_temperature_search_range(within) == (120.0, 60.0)
    unknown = SimpleNamespace(T_cold=np.array([200.0, 60.0]), refrigerant_ls=["?"])
    assert hp_shared.condensing_temperature_search_range(unknown) == (200.0, 60.0)
    # A cap below the whole sink range would leave nothing to search.
    cold_sink = SimpleNamespace(
        T_cold=np.array([300.0, 250.0]), refrigerant_ls=["ammonia"]
    )
    assert hp_shared.condensing_temperature_search_range(cold_sink) == (300.0, 250.0)


def test_carnot_evaporator_cascade_gets_the_utility_bands(monkeypatch):
    args = _base_args()
    backgrounds = []
    real_duties = hp_shared._cascade_air_duties

    def recording_duties(*call_args, **kwargs):
        backgrounds.append(kwargs.get("T_background"))
        return real_duties(*call_args, **kwargs)

    monkeypatch.setattr(hp_shared, "_cascade_air_duties", recording_duties)

    hp_shared.evaluate_carnot_hpr_result(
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

    condenser, evaporator = backgrounds
    np.testing.assert_allclose(condenser, args.T_cold)
    np.testing.assert_allclose(evaporator, args.T_hot)


def _condenser_beyond_the_sink(is_heat_pumping):
    # 100 kW of condenser heat at 120-100 C against a sink that takes 40 kW:
    # air, a free sink at about 20 C, would take the other 60 kW.
    args = _base_args(
        T_hot=np.array([15.0, 5.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([40.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_heat_max=40.0,
        Q_cool_max=0.0,
        is_heat_pumping=is_heat_pumping,
    )
    hpr_streams = _sc(_stream("cond", 120.0, 100.0, 100.0, is_process_stream=False))
    return hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([100.0]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=hpr_streams,
    )


def test_heat_pump_condenser_heat_rejected_to_air_is_penalised():
    heat_pump = _condenser_beyond_the_sink(is_heat_pumping=True)

    assert heat_pump.Q_amb_cold == pytest.approx(60.0)
    assert heat_pump.feasibility_penalty == pytest.approx(
        hp_shared._cycle_penalty(args=_base_args(), cycle_penalty_terms=[60.0])
        * hp_shared.hpr_penalty_cost_scale(_base_args())
    )


def test_refrigerator_condenser_heat_rejected_to_air_is_free():
    refrigerator = _condenser_beyond_the_sink(is_heat_pumping=False)

    assert refrigerator.Q_amb_cold == pytest.approx(60.0)
    assert refrigerator.feasibility_penalty == pytest.approx(0.0)


def _heat_pump_short_of_its_target(enforce):
    # The sink needs 100 kW at 95-45 C and the target is 60 kW of it; the heat
    # pump delivers 40 kW at 120-100 C, leaving 60 kW of hot utility where
    # the untargeted rest needs 40 kW on its own.
    args = _base_args(
        T_hot=np.array([15.0, 5.0]),
        H_hot=np.array([0.0, 0.0]),
        T_cold=np.array([95.0, 45.0]),
        H_cold=np.array([100.0, 0.0]),
        z_amb_hot=np.zeros(2),
        z_amb_cold=np.zeros(2),
        Q_hpr_target=60.0,
        Q_heat_max=100.0,
        Q_cool_max=0.0,
        enforce_heating_duty=enforce,
    )
    hpr_streams = _sc(_stream("cond", 120.0, 100.0, 40.0, is_process_stream=False))
    result = hp_shared.evaluate_vapour_hpr_result(
        args=args,
        state=HPRParsedState(),
        work=0.0,
        work_arr=np.array([]),
        Q_heat=np.array([40.0]),
        Q_cool=np.array([]),
        cop_h=1.0,
        hpr_streams=hpr_streams,
    )
    return result, args


@pytest.mark.parametrize(
    ("water", "ends", "left"),
    [
        # Water that runs along the load takes it all, however much of it air
        # at 25 degC could have had.
        pytest.param((10.0, 30.0), [45.0, 21.0], 0.0, id="along sloping water"),
        # Only air, at 25 degC, reaches below water at 30: half stays too cold.
        pytest.param((30.0, 35.0), [35.0, 15.0], 500.0, id="down to outside air"),
    ],
)
def test_a_refrigerator_must_take_what_water_and_air_cannot(water, ends, left):
    problem = PinchProblem(
        {
            "streams": [_process_stream("H", 60.0, 50.0, 1000.0)],
            "utilities": [_case_utility("CW", "Cold", *water, 5.0)],
        },
        project_name="Works",
    )
    target = problem.target.direct_heat_integration()
    bill = case_bill(target, target.config, 0, is_direct=True)
    cooling = cascade_with_air(ends, [0.0, 1000.0], T_air_source=None, T_air_sink=None)

    assert bill.too_cold(cooling) == pytest.approx(left, abs=0.6)


def test_the_coldest_of_water_and_air_takes_heat_first(monkeypatch):
    # Water from 20 to 30 degC is colder than air at 27, so it takes all 1,000
    # kW and no programme has to put right what air took first.
    solved = []
    monkeypatch.setattr(
        "OpenPinch.analysis.settlement.least_cost", lambda *_: solved.append(1)
    )
    problem = PinchProblem(
        {
            "streams": [_process_stream("H", 60.0, 50.0, 1000.0)],
            "utilities": [_case_utility("CW", "Cold", 20.0, 30.0, 5.0)],
            "options": {"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 17.0},
        },
        project_name="Works",
    )
    target = problem.target.direct_heat_integration()
    bill = case_bill(target, target.config, 0, is_direct=True)
    cooling = cascade_with_air(
        [36.0, 24.0], [0.0, 1000.0], T_air_source=None, T_air_sink=None
    )

    assert bill.too_cold(cooling) == pytest.approx(0.0, abs=1e-6)
    assert not solved


def test_an_enforced_heating_duty_penalises_the_heat_the_heat_pump_leaves():
    result, args = _heat_pump_short_of_its_target(enforce=True)

    assert result.Q_ext_heat == pytest.approx(60.0)
    assert hp_shared.heating_allowance(args) == pytest.approx(40.0)
    assert result.feasibility_penalty == pytest.approx(
        hp_shared._cycle_penalty(args=args, cycle_penalty_terms=[20.0])
        * hp_shared.hpr_penalty_cost_scale(args)
    )


def test_a_designs_emissions_count_the_heating_it_does_not_target():
    # 20 kW of work at 0.5 kg/kWh, and at 0.2 the 50 kW of heating a design
    # leaves and the 100 kW it was never asked for: 10 + 30 = 40 kg/h,
    # 320 t/y over 8,000 h. Without the untargeted heating it is 160.
    args = SimpleNamespace(
        ele_emission_factor=0.5,
        heat_emission_factor=0.2,
        untargeted_heating=100.0,
        annual_op_time=8000.0,
    )

    emissions = hp_shared.annual_emissions(
        work=20.0, Q_ext_heat=50.0, Q_cooling_water=0.0, Q_refrigeration=0.0, args=args
    )

    assert emissions.to("t/y").value == pytest.approx(320.0)


def test_a_heating_duty_is_not_enforced_by_default():
    result, _ = _heat_pump_short_of_its_target(enforce=False)

    assert result.feasibility_penalty == pytest.approx(0.0)


@pytest.mark.parametrize(("multiplier", "level"), [(1.0, 30.0), (2.0, 35.0)])
def test_a_refrigerators_water_keeps_its_approach_times_its_multiplier(
    multiplier, level
):
    # The water returns at 25 degC. At twice its 5 K the condenser may give it
    # heat from 35 degC, as the target lays it, and not from 30.
    problem = PinchProblem(
        {
            "streams": [_process_stream("H", 12.0, 7.0, 1000.0)],
            "utilities": [_case_utility("CW", "Cold", 20.0, 25.0, 5.0)],
        },
        project_name="Works",
    )
    problem.set_dt_cont_multiplier(multiplier)
    target = problem.target.direct_heat_integration()

    bill = case_bill(target, target.config, 0, is_direct=True)

    assert bill.water.level == pytest.approx(level)
