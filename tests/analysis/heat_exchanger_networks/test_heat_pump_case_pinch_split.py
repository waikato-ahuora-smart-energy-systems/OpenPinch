"""Pinch design splits a case with heat pump streams at the process pinch.

A condenser sized to its pocket makes its level an exact pinch, and it is
hotter than the process pinch, so it is the one targeting reports as the
hot pinch. Split there, the side below the condenser holds the stretch
between the two pinches, which a heat pump target leaves short of heat by
its rounding (8e-5 kW here), and a side below a pinch takes no heater: it
has no solution. The process pinch, the pinch of the case without the
heat pump's streams, puts that stretch on the side with the heater.

A refrigerator rejecting to outside air sends heat past the process pinch,
so neither side balances there; such a case is split at its own pinch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import OpenPinch
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition import (
    _calculate_openpinch_targets,
)

BASIC_PINCH = (
    Path(OpenPinch.__file__).parent / "tutorials/sample_cases/basic_pinch.json"
)
MULTIPLIER = 0.75
# ``target.carnot_heat_pump(load_fraction=0.5, condensers=1, evaporators=1)``
# on the basic pinch case with every contribution scaled by 0.75:
# (name, role, supply degC, target degC, kW). The target leaves 325.0 kW of
# hot utility.
HEAT_PUMP = [
    ("HP_H1", "condenser", 200.58332400254318, 200.5733240025432, 324.9998592575617),
    ("HP_C1", "evaporator", 130.6690551729923, 130.6790551729923, 241.4188934426253),
]

pytestmark = pytest.mark.synthesis


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _half_load_case() -> dict:
    source = json.loads(BASIC_PINCH.read_text(encoding="utf-8"))
    for name, role, supply, target, duty in HEAT_PUMP:
        source["streams"].append(
            {
                "zone": "Plant",
                "name": name,
                "t_supply": {"value": supply, "unit": "degC"},
                "t_target": {"value": target, "unit": "degC"},
                "heat_flow": {"value": duty, "unit": "kW"},
                # The design at 0.75 scales it to HPR_DT_CONT, 1 K.
                "dt_cont": {"value": 1.0 / MULTIPLIER, "unit": "delta_degC"},
                "heat_pump": {"machine": "HP", "role": role},
            }
        )
    return source


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_milp_designs_a_heat_pump_case_whose_condenser_is_the_hot_pinch():
    design = PinchProblem(
        source=_half_load_case(), project_name="half"
    ).design.heat_exchanger_network(
        width=0,
        depth=0,
        dt_cont_multipliers=[MULTIPLIER],
        max_parallel=1,
        options={"HENS_PDM_MILP": True, "HENS_HEURISTIC_PDM_NETWORKS": 0},
    )

    best = design.top(1)[0].network
    assert best.summary_metrics["hot_utility_load"] == pytest.approx(325.0, abs=0.5)


def _stream(name, supply, target, duty, *, dt_cont=2.0, role=None) -> dict:
    record = {
        "zone": "Dairy",
        "name": name,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "heat_flow": {"value": duty, "unit": "kW"},
        "dt_cont": {"value": dt_cont, "unit": "delta_degC"},
    }
    if role is not None:
        record["heat_pump"] = {
            "machine": "HP",
            "role": role,
            "duty": "refrigeration",
        }
    return record


def _utility(name, kind, supply, target, price) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "price": {"value": price, "unit": "$/MWh"},
        "dt_cont": {"value": 2.0, "unit": "delta_degC"},
    }


def _refrigerator_case() -> dict:
    """The dairy with the one stage Carnot refrigerator its targeting finds.

    The condenser gives 1003 kW at 63 degC, which is more than the wash water
    takes, so 674 kW of it falls past the process pinch (28 degC) to the air.
    """
    return {
        "streams": [
            _stream("Milk", 30.0, 4.0, 900.0),
            _stream("Wash water", 15.0, 60.0, 700.0),
            _stream("Whey", 60.0, 30.0, 200.0),
            _stream("HP_H1", 63.0, 62.99, 1003.147, dt_cont=1.0, role="condenser"),
            _stream("HP_C1", 1.0, 1.01, 690.769, dt_cont=1.0, role="evaporator"),
            _stream("AIR_C1", 14.99, 15.0, 674.258, dt_cont=10.0, role="ambient_sink"),
        ],
        "utilities": [
            _utility("Steam", "Hot", 150.0, 149.0, 50.0),
            _utility("Cooling water", "Cold", 18.0, 23.0, 5.0),
            _utility("Brine", "Cold", -5.0, -3.0, 60.0),
        ],
    }


def test_heat_that_falls_past_the_process_pinch_moves_the_split_to_the_case_pinch():
    problem = PinchProblem(source=_refrigerator_case(), project_name="Dairy")
    problem._require_prepared_root_zone()

    (target,) = _calculate_openpinch_targets(problem, dTmin=10.0)

    assert target.shifted_pinch_temperature == pytest.approx(62.0 + 273.15, abs=1e-3)


def test_only_the_periods_whose_heat_falls_past_the_process_pinch_move_their_split():
    source = _refrigerator_case()
    source["options"] = {"PROBLEM_PERIOD_IDS": ["summer", "winter"]}
    # In the second period the wash water takes the condenser's whole duty.
    turndown = {"HP_H1": 300.0, "HP_C1": 206.6, "AIR_C1": 0.0}
    for stream in source["streams"]:
        duty = stream["heat_flow"]["value"]
        stream["heat_flow"] = {
            "values": [duty, turndown.get(stream["name"], duty)],
            "unit": "kW",
        }
    problem = PinchProblem(source=source, project_name="Dairy")
    problem._require_prepared_root_zone()

    targets = _calculate_openpinch_targets(problem, dTmin=10.0)

    assert [target.shifted_pinch_temperature for target in targets] == pytest.approx(
        [62.0 + 273.15, 28.0 + 273.15], abs=1e-3
    )


@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_milp_designs_a_refrigerator_that_rejects_to_air_past_the_process_pinch():
    design = PinchProblem(
        source=_refrigerator_case(), project_name="Dairy"
    ).design.heat_exchanger_network(
        width=0,
        depth=0,
        dt_cont_multipliers=[1.0],
        max_parallel=1,
        options={"HENS_PDM_MILP": True, "HENS_HEURISTIC_PDM_NETWORKS": 0},
    )

    # The condenser heats all the wash water, so no steam is left.
    best = design.top(1)[0].network
    assert best.summary_metrics["hot_utility_load"] == pytest.approx(0.0, abs=0.5)
