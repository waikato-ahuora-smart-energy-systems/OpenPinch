"""A heat pump step reads the forbidden pairs by its machine's stream names.

The solver's arrays name a machine's streams with their zone
(``P.HP_C1``), the step without it (``HP_C1``).
"""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.context import ensure_target_results
from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_streams import (
    HeatPumpStep,
)
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    levels_problem,
    with_machine_streams,
)


def _collection(name: str, supply: float, target: float) -> StreamCollection:
    streams = StreamCollection()
    streams.add(
        Stream(
            name=name,
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=100.0,
        )
    )
    return streams


def test_the_evaluator_names_forbidden_pairs_as_the_heat_pump_step_does():
    machine = SimpleNamespace(
        amb_streams=StreamCollection(),
        hpr_hot_streams=_collection("HP_H1", 100.0, 99.99),
        hpr_cold_streams=_collection("HP_C1", 39.99, 40.0),
    )
    problem = levels_problem()
    existing = problem.design._network_from_structure(EXISTING)
    case = with_machine_streams(problem, machine)
    case.update_options({"HENS_FORBIDDEN_MATCHES": [["H1", "HP_C1"]]})
    ensure_target_results(case, {}, None)
    step = HeatPumpStep(
        record=SimpleNamespace(machine="HP"),
        condensers=tuple(s for _key, s in machine.hpr_hot_streams.items()),
        evaporators=tuple(s for _key, s in machine.hpr_cold_streams.items()),
        base=SimpleNamespace(utility_cost=0.0),
    )

    evaluator = search._Evaluator(case, existing, search.RetrofitSettings(), step)

    assert evaluator.forbidden == {
        ("H1", "HP_C1"),
        # The machine's own roles: its output does not go back to its input,
        # nor to cooling water, and steam does not feed its evaporator.
        ("HP_H1", "HP_C1"),
        ("HP_H1", "CW"),
        ("HPS", "HP_C1"),
    }
