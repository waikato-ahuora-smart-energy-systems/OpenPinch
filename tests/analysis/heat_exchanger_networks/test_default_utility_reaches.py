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
