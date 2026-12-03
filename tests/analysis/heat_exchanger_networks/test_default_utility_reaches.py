"""A default utility reaches every stream at each multiplier of a sweep.

A default HU or CU is placed one contribution beyond the process when the
problem is prepared, at the multiplier then. A design sweep scales every
contribution by its multiplier but kept the default where it was, so at 1.5
``process_mvr``'s default HU (105 degC) could no longer heat its product to
100 degC and the design failed (old P13, answer 4).
"""

from __future__ import annotations

import numpy as np

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    nominal_approach_temperature,
    problem_to_solver_arrays,
)


def test_the_default_utilities_reach_the_process_at_a_larger_multiplier():
    problem = PinchProblem("process_mvr.json", project_name="Site")
    problem.components.add_process_mvr(
        "Evaporator vapour",
        liquid_injection=False,
        compressor_efficiency=0.72,
        motor_efficiency=0.96,
    )
    config = problem._require_prepared_root_zone().config

    arrays = problem_to_solver_arrays(
        problem, nominal_approach_temperature(config, 1.5)
    ).arrays

    hottest_need = np.max(arrays["T_c_out_period"] + arrays["T_c_cont_period"])
    coldest_need = np.min(arrays["T_h_out_period"] - arrays["T_h_cont_period"])
    hu = arrays["T_hu_in_period"] - arrays["T_hu_cont_period"]
    cu = arrays["T_cu_in_period"] + arrays["T_cu_cont_period"]
    assert np.all(hu >= hottest_need - 1e-9)
    assert np.all(cu <= coldest_need + 1e-9)


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, heat_flow):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(5.0, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _plant(zone_multiplier: float) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 150.0, 40.0, 200.0),
                _stream("C1", 30.0, 140.0, 300.0),
            ],
            "utilities": [],
            "zone_tree": {
                "name": "Plant",
                "type": "Process Zone",
                "dt_cont_multiplier": zone_multiplier,
            },
        },
        project_name="Plant",
    )


def _assert_defaults_reach(problem: PinchProblem, multiplier: float) -> None:
    config = problem._require_prepared_root_zone().config
    arrays = problem_to_solver_arrays(
        problem, nominal_approach_temperature(config, multiplier)
    ).arrays

    hottest_need = np.max(arrays["T_c_out_period"] + arrays["T_c_cont_period"])
    coldest_need = np.min(arrays["T_h_out_period"] - arrays["T_h_cont_period"])
    hu = arrays["T_hu_in_period"] - arrays["T_hu_cont_period"]
    cu = arrays["T_cu_in_period"] + arrays["T_cu_cont_period"]
    assert np.all(hu >= hottest_need - 1e-9)
    assert np.all(cu <= coldest_need + 1e-9)


def test_a_zone_multiplier_is_not_applied_twice():
    # A utility's effective contribution already holds the zone's
    # multiplier, so at a task multiplier of 1 the defaults stay where they
    # were placed; scaling by the zone's multiplier again moved the default
    # HU down by twice its base contribution (raised by the review of #609).
    _assert_defaults_reach(_plant(2.0), 1.0)


def test_a_default_utility_follows_the_process_streams_contributions():
    # The default HU was placed beyond the shifted process: 140 C + 5 K,
    # plus its own 5 K, at 150 C. At 1.5 the stream needs 147.5 C and moving
    # the HU by its own contribution's growth alone left it at 145 C
    # shifted (raised by the review of #609).
    _assert_defaults_reach(_plant(1.0), 1.5)
