"""A heat pump in a zone whose dt_cont multiplier is 0.

A zone tree may give a multiplier of 0, which keeps no contribution at
all. The heat pump's target takes its approach times the multiplier
(C-08, review of 0.13.0), so it stands off nothing there either and its
streams are written as at any other multiplier. Only a process at 0
beside others is refused with a ``ValueError`` naming it: the target kept
an approach there that the zone cannot.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.application.heat_pump_stream_cases import (
    full_load_target,
    two_zone_problem,
)


def test_a_process_with_no_multiplier_refuses_a_heat_pump_its_target_stood_off():
    # The site's target was at the site's 1, its processes being at 0 and 1.
    problem = two_zone_problem()
    problem.set_dt_cont_multiplier(0.0, zone_name="A")
    target = full_load_target(problem)

    with pytest.raises(ValueError, match="multiplier of 0"):
        problem.with_heat_pump_streams(target, zone="A")


def test_a_retrofit_heat_pump_in_a_zone_with_no_multiplier_is_written_as_given():
    # Its as-piped target stood off nothing there, and the zone keeps nothing.
    from OpenPinch.application.workflows.heat_pump_retrofit import heat_pump_case
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
        levels_problem,
    )

    def stream(name: str, supply: float, target: float) -> Stream:
        return Stream(
            name=name,
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=10.0,
            heat_transfer_coefficient=1.0,
        )

    problem = levels_problem()
    problem.set_dt_cont_multiplier(0.0)
    solved = SimpleNamespace(
        hpr_hot_streams={"a": stream("HP_H1", 110.0, 109.99)},
        hpr_cold_streams={"b": stream("HP_C1", 33.99, 34.0)},
        amb_streams=StreamCollection(),
    )

    case = heat_pump_case(problem, solved, machine="HP")

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    assert written == {"HP_H1": 1.0, "HP_C1": 1.0}
