"""The retrofit case's heat pump takes the zone's multiplier once.

The as-piped target stands the heat pump ``HPR_DT_CONT`` times the zone's
dt_cont multiplier off the coolers and heaters, as every stream's
contribution (C-08, review of 0.13.0). The case's streams inherit the
multiplier, so they are written with ``HPR_DT_CONT`` itself, and the air
with ``HPR_DT_ENV_CONT``, whatever the multiplier.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application.workflows.heat_pump_retrofit import heat_pump_case
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    levels_problem,
)


def _stream(name: str, supply: float, target: float, duty: float) -> Stream:
    return Stream(
        name=name,
        supply_temperature=supply,
        target_temperature=target,
        heat_flow=duty,
        heat_transfer_coefficient=1.0,
    )


def test_the_heat_pump_streams_carry_hpr_dt_cont_as_given():
    problem = levels_problem()
    problem.set_dt_cont_multiplier(2.0)
    solved = SimpleNamespace(
        hpr_hot_streams={"a": _stream("HP_H1", 110.0, 109.99, 120.0)},
        hpr_cold_streams={"b": _stream("HP_C1", 33.99, 34.0, 80.0)},
        amb_streams=StreamCollection(),
    )

    case = heat_pump_case(problem, solved, machine="HP")

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    approach = float(problem._require_prepared_root_zone().config.hpr.dt_cont)
    assert written == {
        "HP_H1": pytest.approx(approach),
        "HP_C1": pytest.approx(approach),
    }


def test_the_air_carries_hpr_dt_env_cont_as_given():
    # The target's air carries its contribution scaled, twice 10 K; the zone
    # scales what is written.
    problem = levels_problem()
    problem.set_dt_cont_multiplier(2.0)
    ambient = StreamCollection()
    air = _stream("AIR_H1", 15.0, 14.99, 50.0)
    air.delta_t_contribution = 20.0
    ambient.add(air)
    solved = SimpleNamespace(
        hpr_hot_streams={"a": _stream("HP_H1", 110.0, 109.99, 120.0)},
        hpr_cold_streams={"b": _stream("HP_C1", 9.99, 10.0, 80.0)},
        amb_streams=ambient,
    )

    case = heat_pump_case(problem, solved, machine="HP")

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
    }
    assert written["AIR_H1"] == pytest.approx(10.0)


def test_the_streams_take_the_multiplier_of_the_zone_they_join():
    # The site's multiplier is 2 but its process zone, which the streams
    # join, sets 1: so did their target, and they are written as given.
    problem = levels_problem()
    problem.set_dt_cont_multiplier(2.0)
    problem.set_dt_cont_multiplier(1.0, zone_name="P")
    ambient = StreamCollection()
    air = _stream("AIR_H1", 15.0, 14.99, 50.0)
    air.delta_t_contribution = 10.0
    ambient.add(air)
    solved = SimpleNamespace(
        hpr_hot_streams={"a": _stream("HP_H1", 110.0, 109.99, 120.0)},
        hpr_cold_streams={"b": _stream("HP_C1", 9.99, 10.0, 80.0)},
        amb_streams=ambient,
    )

    case = heat_pump_case(problem, solved, machine="HP")

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
    }
    approach = float(problem._require_prepared_root_zone().config.hpr.dt_cont)
    assert written["AIR_H1"] == pytest.approx(10.0)
    assert written["HP_H1"] == pytest.approx(approach)
