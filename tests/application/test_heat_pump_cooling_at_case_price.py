"""A heat pump target prices its cooling at the case's cooling water.

Review 2026-12-16 finding 22 (row R5.1): the heat pump's operating cost
priced the heat it rejects at configuration constants, while the same
target's ``utility_cost`` priced it at the case's cooling water. Both
routes now price it at the utility that rejects heat to ambient, so they
agree whatever design the search returns.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem

_CASES = Path(__file__).parents[2] / "OpenPinch" / "tutorials" / "sample_cases"


def _crude(options=None):
    source = json.loads((_CASES / "crude_preheat_train.json").read_text())
    for utility in source["utilities"]:
        utility["emission_factor"] = 0.2 if utility["type"] != "Cold" else 0.01
    source["options"] = {
        "COSTING_CARBON_PRICE": 50.0,
        "COSTING_ELE_EMISSION_FACTOR": 0.1,
        **(options or {}),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PinchProblem(source)


def _heat_pump(problem):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return problem.target.vapour_compression_heat_pump(
            refrigerants=["water"],
            load_fraction=0.5,
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_iterations=1,
            maximum_evaluations=1,
        )


def test_heat_pump_operating_cost_is_its_utility_cost_over_the_year():
    problem = _crude()
    target = _heat_pump(problem)
    hours = problem.master_zone.config.costing.annual_op_time

    # One design, two routes: the heat pump's own costing and the target's
    # utility cost (residual utilities plus the work, $/h) over the year.
    # The residual duties come from a retargeted cascade, the cycle's from
    # its energy balance: they agree to about 2e-9 of the cost.
    assert float(target.hpr_operating_cost.to("$/y").value) == pytest.approx(
        float(target.utility_cost) * hours, rel=1e-8
    )


def test_each_period_of_a_shared_design_is_priced_at_the_case_cooling_water():
    from OpenPinch.analysis.heat_pumps._multiperiod.preparation import (
        build_multiperiod_hpr_cases,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem("dairy_chilling_multiperiod.json")
        zone = problem._require_prepared_root_zone().subzones["Dairy"]
        cases = build_multiperiod_hpr_cases(
            zone=zone, is_heat_pumping=False, is_direct=True
        )

    # Its cooling water at 5 $/MWh, over electricity's 100 $/MWh.
    assert [case.solver_case.args.cooling_water_to_power_ratio for case in cases] == (
        pytest.approx([0.05] * len(cases))
    )
