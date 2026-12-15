"""An energy transfer target keeps its base target's emissions, as it keeps
its utility cost (adoption plan row 14, gap 18)."""

from __future__ import annotations

from OpenPinch import PinchProblem


def test_an_energy_transfer_target_keeps_its_base_targets_emissions():
    source = PinchProblem("basic_pinch.json").to_problem_json()
    for utility in source["utilities"]:
        utility["emission_factor"] = 0.2
    problem = PinchProblem(source=source, project_name="emissions")
    base = problem.target.indirect_heat_integration()

    transfer = problem.target.energy_transfer()

    assert transfer.base_target_name == base.name
    assert base.utility_emissions.value > 0.0
    assert transfer.utility_emissions == base.utility_emissions
