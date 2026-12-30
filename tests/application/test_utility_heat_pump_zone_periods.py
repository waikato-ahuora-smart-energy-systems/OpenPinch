"""A utility heat pump's zones over several periods.

A shared-design utility target (``HPR_MULTIPERIOD_OPTIMIZATION_ENABLED``)
holds its condenser and evaporator streams in every period. The zones the
site design takes write each stream with its temperatures and duty in each
period, as a process heat pump's streams are written, so a site with
several periods can be designed with its heat pump.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows.case_derivation import (
    _case_with_utility_heat_pump_zones,
)
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.analysis.heat_pumps.two_level_site import two_level_site_source

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = [
    pytest.mark.heat_at_electricity_price,
    # Carnot designs that lift further than HPR_MAX_CARNOT_LIFT (140 K).
    pytest.mark.carnot_lift_unlimited,
]


PERIODS = {"PROBLEM_PERIOD_IDS": ["base", "peak"], "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5]}


def _shared_target(problem, **kwargs):
    return problem.target.heat_pump_and_refrigeration(
        "carnot",
        **kwargs,
        placement="utility",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 50},
        options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
    )


def test_the_zones_name_each_streams_level_from_its_period():
    # W12 row 12.1: over several periods the design point is one per
    # period, and each stream's level is read from the period it is taken
    # from, as the process writer does.
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        heat_pump_stream_levels,
    )
    from OpenPinch.analysis.heat_pumps.design_point import period_points

    problem = PinchProblem(
        source=two_level_site_source(PERIODS), project_name="periods"
    )
    target = _shared_target(problem)

    case = _case_with_utility_heat_pump_zones(
        problem, target, dt_cont=1.0, point=period_points(target)
    )

    levels = heat_pump_stream_levels(case, ("utility",))
    assert sorted(levels.values()) == [0, 0]


def test_a_shared_design_is_checked_against_the_site_in_its_targets_period(recwarn):
    # The check read the first period, so a target for another was refused:
    # 348.2 kW of cooling at base, where the target at peak leaves 417.8 kW.
    source = two_level_site_source(PERIODS)
    for stream in source["streams"]:
        duty = stream["heat_flow"]
        duty = duty["value"] if isinstance(duty, dict) else duty
        stream["heat_flow"] = {"values": [duty, 1.2 * duty], "unit": "kW"}
    problem = PinchProblem(source=source, project_name="periods")

    case = problem.with_heat_pump_streams(_shared_target(problem, period_id="peak"))

    assert case.period_ids == {"base": 0, "peak": 1}
    assert not [w for w in recwarn if "This target is for period" in str(w.message)]


def test_with_heat_pump_streams_names_a_shared_designs_levels():
    # The public writer gives the zones each period's design point too.
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        heat_pump_stream_levels,
    )

    problem = PinchProblem(
        source=two_level_site_source(PERIODS), project_name="periods"
    )

    case = problem.with_heat_pump_streams(_shared_target(problem))

    levels = heat_pump_stream_levels(case, ("utility",))
    assert sorted(levels.values()) == [0, 0]


def test_the_zones_write_each_heat_pump_stream_in_every_period():
    problem = PinchProblem(
        source=two_level_site_source(PERIODS), project_name="periods"
    )

    case = _case_with_utility_heat_pump_zones(
        problem, _shared_target(problem), dt_cont=1.0
    )

    records = {
        record["name"]: record
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    assert len(records["HP_H1"]["heat_flow"].get("values", ())) == 2
    assert len(records["HP_C1"]["t_supply"].get("values", ())) == 2


@pytest.mark.parametrize("periods", [("base", "peak"), ("peak", "base")])
def test_a_machine_that_only_one_period_runs_joins_the_site_in_either_order(periods):
    """B wants no steam at base, so the target holds a design point for peak
    alone. Listed (base, peak), the point was looked for by its place among all
    the periods and the whole site design stopped with an IndexError (recheck
    of S5, 2026-12-31)."""
    source = two_level_site_source(PERIODS | {"PROBLEM_PERIOD_IDS": list(periods)})
    wanted = {"base": 0.0, "peak": 800.0}
    source["streams"][1]["heat_flow"] = {
        "values": [wanted[period] for period in periods],
        "unit": "kW",
    }
    problem = PinchProblem(source=source, project_name="periods")

    run = heat_pump_design_case(
        problem,
        1.0,
        placement="utility",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
    )

    condenser, _evaporator = [
        stream
        for stream in run.case.to_problem_json()["streams"]
        if stream["heat_pump"] is not None
    ]
    given = dict(zip(periods, condenser["heat_flow"]["values"]))
    assert given == {"base": 0.0, "peak": pytest.approx(800.0, rel=1e-3)}
    assert condenser["heat_pump"]["level"] == 0


def test_with_heat_pump_streams_takes_a_shared_design_on_a_site_of_periods():
    problem = PinchProblem(
        source=two_level_site_source(PERIODS), project_name="periods"
    )

    case = problem.with_heat_pump_streams(_shared_target(problem))

    zones = {child["name"] for child in case.to_problem_json()["zone_tree"]["children"]}
    assert {"HP condenser", "HP evaporator"} <= zones


def test_a_level_with_a_temperature_per_period_takes_its_own_band_in_each():
    # MPS given per period: each period's stream is moved within that
    # period's band, the level's temperatures read for the period.
    source = two_level_site_source(PERIODS)
    mps = next(u for u in source["utilities"] if u["name"] == "MPS")
    mps["t_supply"] = {"values": [180.0, 180.0], "unit": "degC"}
    mps["t_target"] = {"values": [179.9, 179.9], "unit": "degC"}
    problem = PinchProblem(source=source, project_name="periods")

    case = _case_with_utility_heat_pump_zones(
        problem, _shared_target(problem), dt_cont=1.0
    )

    records = {
        record["name"]: record
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }
    assert len(records["HP_H1"]["t_supply"].get("values", ())) == 2
