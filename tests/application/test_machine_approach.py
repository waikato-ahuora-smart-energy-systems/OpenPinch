"""A machine stands off by one approach, at the zone's multiplier.

``HPR_DT_CONT``, ``HPR_DT_ENV_CONT`` and ``ORC_DT_CONT`` are temperature
contributions as a stream's ``dt_cont`` is, so the zone's dt_cont
multiplier scales them as it scales the streams'. A target took them as
given and a network design scaled them, so the two stood one machine at
two temperatures.

A wash from 70 to 80 degC and waste heat from 50 to 40 degC, each with a
``dt_cont`` of 2.5 K, and a machine of ``HPR_DT_CONT`` 5 K.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.heat_pumps._multiperiod import preparation
from OpenPinch.analysis.heat_pumps.common.preprocessing import (
    construct_HPRTargetInputs,
)
from OpenPinch.analysis.orc import service as orc_service
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.application.workflows.case_derivation import (
    _case_with_heat_pump_streams,
    _case_with_utility_heat_pump_zones,
    with_periods,
)
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from OpenPinch.domain.configuration import Configuration
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import levels_problem
from tests.analysis.heat_pumps.two_level_site import recovering_two_level_site
from tests.application.heat_pump_stream_cases import (
    full_load_target,
    two_zone_problem,
)
from tests.application.test_heat_pump_stream_case_air_source import _short_of_heat
from tests.application.test_utility_heat_pump_level_bands import _stream


def _problem(multiplier: float) -> PinchProblem:
    def stream(name, supply, target, duty):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 2.5,
            "htc": 1.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "dt_cont": 2.5,
            "htc": 1.0,
            "price": price,
        }

    problem = PinchProblem(
        source={
            "streams": [
                stream("waste", 50.0, 40.0, 2000.0),
                stream("wash", 70.0, 80.0, 1000.0),
            ],
            "utilities": [
                utility("Steam", "Hot", 130.0, 129.9, 60.0),
                utility("CW", "Cold", 10.0, 15.0, 1.0),
            ],
            "options": {"HPR_DT_CONT": 5.0},
        },
        project_name="P",
    )
    problem.set_dt_cont_multiplier(multiplier)
    return problem


class _Built(Exception):
    """The inputs of a machine are built: no test here needs its search."""


@pytest.fixture
def inputs_of(monkeypatch):
    """The inputs that a call builds its machine from."""

    def stop(*arguments, **settings):
        raise _Built(construct_HPRTargetInputs(*arguments, **settings))

    monkeypatch.setattr(service, "construct_HPRTargetInputs", stop)

    def inputs(call, *arguments, **settings):
        with pytest.raises(_Built) as built:
            call(*arguments, **settings)
        return built.value.args[0]

    return inputs


def _condenser_needed(inputs) -> float:
    """The lowest temperature (degC) at which one condenser serves the wash."""
    whole = inputs.H_cold >= inputs.H_cold[0] - 1e-6
    return float(np.min(inputs.T_cold[whole]))


@pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.0])
def test_a_target_condenses_both_contributions_above_the_wash(inputs_of, multiplier):
    built = inputs_of(_problem(multiplier).target.carnot_heat_pump)

    # 95.0 degC at 2, where the target stood at 90.0 and the design at 95.0.
    assert _condenser_needed(built) == pytest.approx(80.0 + multiplier * (2.5 + 5.0))


@pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.0])
def test_a_design_condenses_where_the_target_does(inputs_of, multiplier):
    # The multiplier once: the design's target is solved on a copy of the
    # problem at the design's multiplier.
    built = inputs_of(heat_pump_design_case, _problem(1.0), multiplier)

    assert _condenser_needed(built) == pytest.approx(80.0 + multiplier * (2.5 + 5.0))


def test_a_machine_stands_off_the_air_at_the_multiplier_too(inputs_of):
    built = inputs_of(_problem(2.0).target.carnot_heat_pump)

    # HPR_DT_ENV_CONT, 10 K.
    assert built.dt_env_cont == pytest.approx(20.0)


def test_a_machines_exchangers_are_sized_at_the_streams_own_shift(inputs_of):
    # The process temperatures reach the machine shifted by twice their
    # contribution, which its exchangers get back when they are sized.
    problem = _problem(2.0)
    own = problem._require_prepared_root_zone().config.thermal.dt_cont

    built = inputs_of(problem.target.carnot_heat_pump)

    assert built.process_dt_cont == pytest.approx(2.0 * float(own))


def test_a_machine_shared_by_periods_stands_off_at_the_multiplier(monkeypatch):
    problem = with_periods(_problem(2.0), {"day": 1.0, "night": 0.5})
    made = []
    build = preparation.construct_HPRTargetInputs

    def recorded(*arguments, **settings):
        made.append(build(*arguments, **settings))
        if len(made) == 2:
            raise _Built
        return made[-1]

    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", recorded)

    with pytest.raises(_Built):
        problem.target.carnot_heat_pump(
            options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}
        )

    assert [inputs.dtcont_hp for inputs in made] == pytest.approx([10.0, 10.0])


def test_a_machine_takes_the_multiplier_of_the_process_it_serves(inputs_of):
    # The site keeps 1 and its one process zone, whose streams the machine
    # meets, has 2: a target on either is the same machine.
    problem = levels_problem()
    problem.set_dt_cont_multiplier(2.0, zone_name="P")

    built = inputs_of(problem.target.carnot_heat_pump, zone="Site")

    assert built.dtcont_hp == pytest.approx(2.0)


def test_a_machine_on_the_utility_system_takes_the_sites_multiplier(inputs_of):
    # It meets the site's utilities, which the site's own multiplier shifts.
    problem = recovering_two_level_site()
    root = problem._require_prepared_root_zone()
    for process in root.subzones:
        problem.set_dt_cont_multiplier(2.0, zone_name=process)

    built = inputs_of(
        problem.target.heat_pump_and_refrigeration, "carnot", placement="utility"
    )

    assert built.dtcont_hp == pytest.approx(1.0)


@pytest.mark.parametrize("periods", [{}, {"day": 1.0, "night": 0.5}])
def test_the_table_lays_a_machine_where_its_search_did(monkeypatch, periods):
    problem = _problem(2.0)
    options = {}
    if periods:
        problem = with_periods(problem, periods)
        options = {"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}

    def stop(**settings):
        raise _Built(settings["dt_cont"])

    monkeypatch.setattr(service, "_calc_hpr_cascade", stop)

    with pytest.raises(_Built) as laid:
        problem.target.carnot_heat_pump(
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=1,
            options=options,
        )

    assert laid.value.args[0] == pytest.approx(10.0)


def test_an_orc_stands_off_at_the_multiplier_too(monkeypatch):
    # 5 K given to it, at 2 as every stream's contribution.
    def stop(_source, inputs):
        raise _Built(inputs)

    monkeypatch.setattr(orc_service, "optimise_carnot_orc", stop)

    with pytest.raises(_Built) as built:
        _problem(2.0).target.carnot_orc(minimum_approach_temperature=5.0)

    assert built.value.args[0].dt_cont == pytest.approx(10.0)


def test_an_orc_and_a_heat_pump_stand_off_alike_unless_told():
    config = Configuration()

    assert config.orc.dt_cont == config.hpr.dt_cont == 1.0


def test_a_machine_on_the_utility_system_is_written_at_its_own_approach():
    # The site's multiplier scales the streams of the machine's zones, as it
    # scaled the approach the machine's target kept: 2 x (1 + 0) K, so the
    # condenser is under 182 degC and the evaporator above 138 degC.
    problem = recovering_two_level_site()
    problem.set_dt_cont_multiplier(2.0)
    root = problem._require_prepared_root_zone()
    machine = SimpleNamespace(
        provenance=SimpleNamespace(zone_address=root.address),
        hpr_hot_streams={"HP_H1": _stream("HP_H1", 181.99, 181.98, 100.0)},
        hpr_cold_streams={"HP_C1": _stream("HP_C1", 138.01, 138.02, 80.0)},
    )

    case = _case_with_utility_heat_pump_zones(problem, machine, dt_cont=1.0)

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    assert written == {"HP_H1": 1.0, "HP_C1": 1.0}


def test_a_process_that_differs_from_its_site_keeps_the_targets_approach():
    # The site's target stood off at the site's 1, its processes being at 2
    # and 1; process A, which takes the streams, doubles what is written.
    problem = two_zone_problem()
    problem.set_dt_cont_multiplier(2.0, zone_name="A")
    target = full_load_target(problem)

    case = problem.with_heat_pump_streams(target, zone="A")

    written = {
        record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if (record["heat_pump"] or {}).get("role") in ("condenser", "evaporator")
    }
    assert written == {float(problem.master_zone.config.hpr.dt_cont) / 2.0}


def test_a_machine_is_written_as_given_at_a_multiplier_of_zero_too():
    # Its target stood off nothing there, and the zone keeps nothing.
    problem = _short_of_heat()
    problem.set_dt_cont_multiplier(0.0)

    case = problem.with_heat_pump_streams(full_load_target(problem))

    written = {
        record["heat_pump"]["role"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    # HPR_DT_CONT and the air's HPR_DT_ENV_CONT.
    assert written == {"condenser": 1.0, "evaporator": 1.0, "ambient_source": 10.0}


def test_the_air_keeps_the_targets_approach_in_a_process_that_differs():
    # As the machine's own streams: 10 K at the site's 1, in a process at 2.
    problem = two_zone_problem()
    problem.set_dt_cont_multiplier(2.0, zone_name="A")
    machine = SimpleNamespace(
        provenance=SimpleNamespace(zone_address="Site"),
        hpr_details=SimpleNamespace(
            amb_streams={"AIR_H1": _stream("AIR_H1", 15.0, 14.99, 50.0)}
        ),
        hpr_hot_streams={},
        hpr_cold_streams={"HP_C1": _stream("HP_C1", 3.0, 3.01, 50.0)},
        hpr_shared_design=False,
    )

    case = _case_with_heat_pump_streams(
        problem, machine, dt_cont=1.0, dt_env_cont=10.0, zone="A"
    )

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    assert written == {"HP_C1": 0.5, "AIR_H1": 5.0}


def test_a_design_looks_beside_the_process_at_the_machines_own_approach(monkeypatch):
    # The site keeps 1 and its one process has 2: the machine's levels lie
    # twice HPR_DT_CONT off the process temperatures they are put on.
    def stop(case, process, *, approach):
        raise _Built(approach)

    monkeypatch.setattr(heat_pump_design, "_on_process_temperatures", stop)
    problem = _short_of_heat()
    problem.set_dt_cont_multiplier(2.0, zone_name="Plant")

    with pytest.raises(_Built) as built:
        heat_pump_design_case(
            problem,
            1.0,
            load={"fraction": 1.0},
            levels={"condensers": 1, "evaporators": 1},
            search={"restarts": 0, "evaluations": 1},
        )

    assert built.value.args[0] == pytest.approx(2.0)
