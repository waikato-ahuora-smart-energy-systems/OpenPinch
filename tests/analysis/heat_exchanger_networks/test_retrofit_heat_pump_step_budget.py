"""A retrofit's heat pump costs its condensers and evaporators too.

A target counts them in the machine's capital, so ``HPR_CAPITAL_BUDGET``
holds the machine with the new exchangers on its streams (user 2026-12-27:
"The heat pump should already include the costs of heat transfer").
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_streams import (
    HeatPumpStep,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    as_piped_heat_pump,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    RetrofitSettings,
    run_retrofit_search,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    levels_problem,
    with_machine_streams,
)


def _solvers_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.solver,
    pytest.mark.skipif(not _solvers_available(), reason="needs ipopt"),
]


def _searched(**step_fields):
    """The search of the levels case from a machine of 50,000 $ of
    compressors, its step holding ``step_fields``."""
    problem = levels_problem()
    existing = problem.design._network_from_structure(EXISTING)
    settings = RetrofitSettings(max_modifications=1, approach=None)
    base = run_retrofit_search(
        problem, existing, replace(settings, max_modifications=0)
    ).frontier[0]
    machine = as_piped_heat_pump(
        problem, base.network, args={"maximum_evaluations": 200}
    )
    condensers = tuple(s for _key, s in machine.hpr_hot_streams.items())
    evaporators = tuple(s for _key, s in machine.hpr_cold_streams.items())
    step = HeatPumpStep(
        record=NetworkHeatPump(
            machine="HP",
            cycle="carnot",
            condenser_duty=sum(float(s.heat_flow.value) for s in condensers),
            evaporator_duty=sum(float(s.heat_flow.value) for s in evaporators),
            work=float(machine.w_net),
            cop=float(machine.cop_h),
            electricity_cost=0.0,
            capital_cost=50_000.0,
            annual_capital_cost=5_000.0,
        ),
        condensers=condensers,
        evaporators=evaporators,
        base=base,
        **step_fields,
    )
    return run_retrofit_search(
        with_machine_streams(problem, machine), existing, settings, heat_pump=step
    )


def test_a_retrofits_machine_records_the_new_exchangers_on_its_streams():
    design = _searched().frontier[0]

    (machine,) = design.network.heat_pumps
    added = sum(
        m.fixed_cost + m.area_cost
        for m in design.modifications
        if m.kind == "new_match"
    )
    assert added > 0.0
    assert machine.exchanger_capital_cost == pytest.approx(added)


def test_a_retrofits_machine_over_the_budget_with_its_exchangers_is_refused():
    # 50,000 $ of compressors and 135,805 of exchangers.
    with pytest.raises(ValueError, match=r"185,805 \$.*180,000 \$") as refused:
        _searched(capital_budget=180_000.0)

    assert refused.value.installed_capital_cost == pytest.approx(185_805.0, abs=1.0)
