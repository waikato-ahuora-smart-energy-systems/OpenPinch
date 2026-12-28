"""A segmented heat pump stream may be off in a period.

A vapour compression machine's streams are segmented. The machine stands
still in a period where running costs more than it saves, or whose process
is off (J6, K7): its streams then carry no heat there, as any other stream
that is off.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows.case_derivation import _period_thermal_record
from OpenPinch.domain.enums import HeatExchangerKind
from tests.application.test_heat_pump_period_streams_segments_written import condenser


def test_a_segmented_stream_off_in_a_period_is_valid_input():
    record = _period_thermal_record([condenser(1.0), None])

    problem = PinchProblem(
        {
            "streams": [
                {"zone": "P", "name": "Condenser", "dt_cont": 2.5, **record},
                {
                    "zone": "P",
                    "name": "Heating",
                    "t_supply": 80,
                    "t_target": 90,
                    "heat_flow": 1000,
                },
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["dear", "cheap"]},
        },
        project_name="P",
    )

    root = problem._require_prepared_root_zone()
    stream = next(s for _key, s in root.hot_streams.items() if s.name == "Condenser")
    # No heat at all, where a token 0.1 kW stood while a segment needed a duty:
    # beside a process that is off, the token left the case no network (K7).
    assert stream.heat_flow.period_values == pytest.approx([188.0, 0.0])


@pytest.mark.solver
@pytest.mark.parametrize("cheap_heating", [188.0, 0.0])
def test_a_case_with_a_machine_off_in_a_period_is_designed(cheap_heating):
    # Off for its price, or with the process it heats: no cooler may take a
    # condenser's heat, so a token duty had nowhere to go there (K7).
    record = _period_thermal_record([condenser(1.0), None])
    record["heat_pump"] = {"machine": "HP", "role": "condenser"}
    problem = PinchProblem(
        {
            "streams": [
                {"zone": "P", "name": "Condenser", "dt_cont": 2.5, "htc": 1, **record},
                {
                    "zone": "P",
                    "name": "Heating",
                    "t_supply": 130,
                    "t_target": 131,
                    "heat_flow": {"values": [188.0, cheap_heating], "unit": "kW"},
                    "dt_cont": 5,
                    "htc": 1,
                },
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": supply,
                    "t_target": target,
                    "dt_cont": 5,
                    "price": price,
                    "htc": 1,
                    "heat_flow": None,
                }
                for name, kind, supply, target, price in (
                    ("Steam", "Hot", 250, 249, 40),
                    ("Water", "Cold", 15, 25, 3),
                )
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["dear", "cheap"]},
        },
        project_name="P",
    )

    design = problem.design.heat_exchanger_network(width=0, depth=0)

    recovered = [
        sum(
            match.period_states[n].duty
            for match in design.selected_network.exchangers
            if match.kind is HeatExchangerKind.RECOVERY
        )
        for n in range(2)
    ]
    assert recovered == pytest.approx([188.0, 0.0], abs=0.05)
