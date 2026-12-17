"""A ``base_target`` serves more than one post-processing call.

After ``cogeneration(base_target=base)`` a second cogeneration model, or
``exergy(base_target=base)``, raised "base_target must reference a current
local target": the first call left its own result as the zone's target of
that type. The cogeneration guide compares five models from one base
(review finding 60, G-DOCS/s04_cogen_base_target.py).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _level(name, kind, temperature):
    # A cold utility warms from its supply, so its 0.5 K span runs up to
    # ``temperature``.
    low, high = temperature - 0.5, temperature
    supply, target = (high, low) if kind == "Hot" else (low, high)
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "dt_cont": {"value": 1, "unit": "degC"},
        "price": {"value": 10, "unit": "$/MWh"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
        "heat_flow": None,
    }


def _stream(name, t_supply, t_target, heat_flow):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": {"value": t_supply, "unit": "degC"},
        "t_target": {"value": t_target, "unit": "degC"},
        "heat_flow": {"value": heat_flow, "unit": "kW"},
        "dt_cont": {"value": 5, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def _base():
    # The turbine stage tests' small case: one cold stream on LP steam.
    problem = PinchProblem(
        {
            "streams": [_stream("Cold", 40, 70, 6000), _stream("Hot", 35, 30, 100)],
            "utilities": [_level("LP", "Hot", 90.0), _level("CU", "Cold", 10.1)],
        }
    )
    problem.target.all_heat_integration()
    return problem, problem.target.total_site_heat_integration()


def test_one_base_serves_two_cogeneration_calls():
    problem, base = _base()

    first = problem.target.cogeneration(base_target=base).work_target
    second = problem.target.cogeneration(base_target=base).work_target

    assert float(second) == pytest.approx(float(first))


def test_exergy_takes_the_base_a_cogeneration_call_used():
    problem, base = _base()
    problem.target.cogeneration(base_target=base)

    after = problem.target.exergy(base_target=base).ETE

    fresh, fresh_base = _base()
    alone = fresh.target.exergy(base_target=fresh_base).ETE
    assert float(after) == pytest.approx(float(alone))


def test_validating_a_base_target_changes_nothing():
    # Refrigerant screening validates a base outside a transaction: the
    # zone's target must stay the enriched one its results describe
    # (raised by the review of #614).
    from OpenPinch.application._problem.targeting.provenance import (
        resolve_target_selection,
        validate_base_target,
    )

    problem, base = _base()
    problem.target.cogeneration(base_target=base)
    zone, _period = resolve_target_selection(problem, base)
    enriched = zone.targets[base.type]

    validate_base_target(problem, base, zone=None, period_id=None)

    assert zone.targets[base.type] is enriched


def test_one_base_serves_every_cogeneration_model_and_keeps_its_provenance():
    # The guide's comparison of five models from one base; the base the
    # caller holds is never stamped again.
    problem, base = _base()
    provenance = base.provenance

    for model in (
        "cogeneration",
        "sun_smith_cogeneration",
        "varbanov_small_turbine_cogeneration",
        "varbanov_large_turbine_cogeneration",
    ):
        getattr(problem.target, model)(base_target=base)
    problem.target.isentropic_cogeneration(efficiency=0.75, base_target=base)

    assert base.provenance == provenance


def test_a_base_edited_by_the_caller_is_not_what_a_call_builds_on():
    # A returned target is detached and mutable; putting the caller's
    # object back would build on its edits, not on what was solved (raised
    # by the review of #614).
    problem, base = _base()
    first = problem.target.cogeneration(base_target=base).work_target
    for utility in base.hot_utilities:
        utility.heat_flow = 0.0

    second = problem.target.cogeneration(base_target=base).work_target

    assert float(second) == pytest.approx(float(first))
