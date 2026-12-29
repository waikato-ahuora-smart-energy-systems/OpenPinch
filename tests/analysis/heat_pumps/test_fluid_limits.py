"""Which pressure limit rules a refrigerant out of a load (C-07).

The load of the review: 500 kW boiling at 100 C (sink at 101 C) beside
800 kW condensing at 70 C (source at 69 C). Pressures are CoolProp's.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.fluid_limits import fluid_limit_breaches
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

from .helpers import _base_args


def _load(*fluids, **overrides):
    return _base_args(
        **{
            "hpr_type": HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
            "is_heat_pumping": True,
            "n_cond": 1,
            "n_evap": 1,
            "T_cold": np.array([101.1, 101.0]),
            "H_cold": np.array([500.0, 0.0]),
            "T_hot": np.array([69.0, 68.9]),
            "H_hot": np.array([0.0, -800.0]),
            "T_env": 15.0,
            "refrigerant_ls": list(fluids),
            "max_discharge_pressure": 60e5,
            "max_discharge_pressure_co2": 140e5,
            "min_suction_pressure": 0.5e5,
            "max_pressure_ratio": 15.0,
            **overrides,
        }
    )


def test_a_fluid_that_evaporates_below_the_suction_limit_is_named():
    # Water at 69 C stands at 0.30 bar; at a limit of 0.2 bar it saves
    # 60,000 $/y of the 262,280 $/y bill.
    breaches = fluid_limit_breaches(_load("WATER"))

    assert breaches == (
        "WATER would evaporate at 0.299 bar at 69 degC, below "
        "HPR_SCREEN_MIN_SUCTION_PRESSURE (0.5 bar)"
    )


@pytest.mark.parametrize(
    "load",
    [
        # Within every limit: 147,999 $/y with butane.
        _load("n-Butane"),
        # Water above ammonia can do between them what neither does alone.
        _load("WATER", "AMMONIA", n_cond=2),
        # Water vapour can carry the heat above ammonia's limit.
        _load("AMMONIA", hpr_type=HeatPumpAndRefrigerationCycle.VapourCompMVR.value),
        # A Carnot cycle has no fluid, and TESPy holds no pressure limits.
        _load("AMMONIA", hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value),
        _load("AMMONIA", simulation_backend="tespy"),
    ],
    ids=["butane", "two stages", "MVR", "Carnot", "TESPy"],
)
def test_a_load_that_some_design_may_serve_names_no_fluid(load):
    assert fluid_limit_breaches(load) == ""


@pytest.mark.parametrize(
    ("load", "named"),
    [
        # The coldest cooling must be served, so water at -10 C is ruled out
        # whatever warmer cooling it could do.
        (
            _load(
                "WATER",
                is_heat_pumping=False,
                T_hot=np.array([90.0, 10.0, -10.0]),
                H_hot=np.array([0.0, -400.0, -500.0]),
            ),
            "WATER cannot evaporate at -10 degC: its lowest temperature is 0.01 degC",
        ),
        # Above its critical point the high side stands over the limit; at a
        # limit above its critical pressure a fluid may run transcritical.
        (
            _load(
                "n-Propane",
                max_discharge_pressure=30e5,
            ),
            "n-Propane would run above its critical point (96.7 degC, 42.5 bar) "
            "at 101 degC, above HPR_MAX_DISCHARGE_PRESSURE (30 bar)",
        ),
        (
            _load("CO2", max_discharge_pressure_co2=70e5),
            "CO2 would run above its critical point (31 degC, 73.8 bar) at 101 "
            "degC, above HPR_MAX_DISCHARGE_PRESSURE_CO2 (70 bar)",
        ),
    ],
    ids=["below its lowest temperature", "critical point", "CO2 has its own limit"],
)
def test_a_fluid_out_of_its_range_is_named_with_what_ends_it(load, named):
    assert fluid_limit_breaches(load) == named


def test_a_refrigerator_that_condenses_to_air_is_not_held_to_the_process_sink():
    # Ammonia condenses at 10 bar to air at 25 C. The check reads the process
    # sink at 101 C alone, and so names ammonia at 63.8 bar.
    refrigerator = _load(
        "AMMONIA",
        is_heat_pumping=False,
        T_hot=np.array([5.0, -5.0]),
        H_hot=np.array([0.0, -500.0]),
    )

    assert fluid_limit_breaches(refrigerator) == ""


def test_a_heat_pump_that_takes_heat_from_air_is_not_held_to_a_colder_process():
    # Butane stands at 0.45 bar at the process's -20 C and at 1.2 bar at the
    # 5 C air gives heat at. The check reads the process alone, and so names
    # butane below the 0.5 bar limit.
    heat_pump = _load("n-Butane", T_hot=np.array([-20.0, -20.1]))

    assert fluid_limit_breaches(heat_pump) == ""


def test_a_lift_over_the_pressure_ratio_of_one_stage_is_named():
    # Isobutane from 10 C (2.21 bar) to 101 C (20.2 bar) keeps both pressure
    # limits and still needs a ratio of 9.17 in its one stage.
    heat_pump = _load("IsoButane", T_hot=np.array([10.0, 9.9]), max_pressure_ratio=8.0)

    assert fluid_limit_breaches(heat_pump) == (
        "IsoButane would need a pressure ratio of 9.17 from 10 to 101 degC, "
        "above HPR_MAX_PRESSURE_RATIO (8)"
    )


@pytest.mark.parametrize(
    "load",
    [
        _load(
            "AMMONIA",
            is_heat_pumping=False,
            H_cold=np.zeros(2),
            ambient_air_enabled=False,
            T_cooling_water=None,
        ),
        _load("WATER", H_hot=np.zeros(2), ambient_air_enabled=False),
    ],
    ids=["refrigerator with no sink", "heat pump with no source"],
)
def test_a_load_with_nowhere_to_give_or_take_heat_blames_no_fluid(load):
    # The profile's levels carry no duty, so none of them is the machine's.
    assert fluid_limit_breaches(load) == ""


def test_a_refrigerator_that_condenses_to_water_is_not_held_to_the_process_sink():
    # With air off the case's cooling water, back at 25 C, takes the heat.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.bill import Water

    refrigerator = _load(
        "AMMONIA",
        is_heat_pumping=False,
        T_hot=np.array([5.0, -5.0]),
        H_hot=np.array([0.0, -500.0]),
        ambient_air_enabled=False,
        T_cooling_water=None,
        bill=SimpleNamespace(water=Water(20.0, 25.0, 5.0)),
    )

    assert fluid_limit_breaches(refrigerator) == ""
