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


def _two_processes():
    """A site of two processes that each heat and cool."""
    problem = PinchProblem(
        {
            "streams": [
                {**_stream(f"{kind} {zone}", *temperatures), "zone": zone}
                for zone in ("P1", "P2")
                for kind, temperatures in (
                    ("Cold", (40, 70, 6000)),
                    ("Hot", (35, 30, 100)),
                )
            ],
            "utilities": [_level("LP", "Hot", 90.0), _level("CU", "Cold", 10.1)],
        }
    )
    return problem, [zone.address for zone in problem.master_zone.subzones.values()]


def test_a_process_keeps_its_own_site_after_a_call_on_a_named_base():
    # Review of 0.13.0 (C-26): the stored base held a copy of the whole site,
    # so the second process's target had a copy as its parent, and the zones
    # held doubled with each process.
    problem, processes = _two_processes()

    for address in processes:
        base = problem.target.direct_heat_integration(zone=address)
        problem.target.exergy(zone=address, base_target=base)

    site = problem.master_zone
    for process in site.subzones.values():
        for target in process.targets.values():
            assert target.parent_zone is site


def test_cogeneration_keeps_the_hours_its_named_base_was_made_with():
    # Review of 0.13.0 (C-26): a base made over 4,000 h was solved again over
    # the case's 8,300 h in silence, and the work valued over those.
    problem, year = _base()
    whole = problem.target.cogeneration(base_target=year)
    base = problem.target.total_site_heat_integration(
        options={"COSTING_ANNUAL_OP_TIME": 4000.0}
    )

    target = problem.target.cogeneration(base_target=base)

    assert target.work_target == pytest.approx(whole.work_target)
    assert target.power_value_change.value == pytest.approx(
        whole.power_value_change.value * 4000 / 8300
    )


def test_exergy_takes_a_base_made_with_options_of_its_own_call():
    # Review of 0.13.0 (C-26): refused as if no target had been run.
    problem, year = _base()
    whole = problem.target.exergy(base_target=year)
    base = problem.target.total_site_heat_integration(
        options={"COSTING_ANNUAL_OP_TIME": 4000.0}
    )

    target = problem.target.exergy(base_target=base)

    assert target.ETE == pytest.approx(whole.ETE)
    assert target.config.costing.annual_op_time == 4000


def test_an_earlier_base_serves_after_a_later_one_of_its_type():
    # Review of 0.13.0 (C-26): the case had not changed, but the earlier base
    # was refused as not current.
    problem, earlier = _base()
    first = problem.target.cogeneration(base_target=earlier)
    problem.target.total_site_heat_integration(
        options={"COSTING_ANNUAL_OP_TIME": 4000.0}
    )

    again = problem.target.cogeneration(base_target=earlier)

    assert again.power_value_change.value == pytest.approx(
        first.power_value_change.value
    )


def test_a_cost_option_of_the_call_values_the_turbine_on_a_named_base():
    # An option of the follow-up call is for its own step: the base's duties
    # stand, and the turbine runs over the call's hours.
    problem, base = _base()
    whole = problem.target.cogeneration(base_target=base)

    target = problem.target.cogeneration(
        base_target=base, options={"COSTING_ANNUAL_OP_TIME": 2000.0}
    )

    assert target.power_value_change.value == pytest.approx(
        whole.power_value_change.value * 2000 / 8300
    )


@pytest.mark.parametrize("follow_up", ["cogeneration", "exergy", "energy_transfer"])
def test_an_option_that_a_named_base_was_not_made_with_is_refused(follow_up):
    # A DIRECT_ option shapes the base itself, which is used as it was made.
    problem, base = _base()
    call = getattr(problem.target, follow_up)

    with pytest.raises(ValueError, match="DIRECT_UTILITY_ORDER.*make the base"):
        call(base_target=base, options={"DIRECT_UTILITY_ORDER": "temperature"})

    call(base_target=base, options={"DIRECT_UTILITY_ORDER": "price"})


@pytest.mark.parametrize(
    "method", ["direct_heat_integration", "total_site_heat_integration"]
)
def test_energy_transfer_stands_on_the_base_it_is_given(method):
    # Review of 0.13.0 (C-26): it solved a base of its own with the case's
    # settings.
    def base_of(problem, **options):
        return getattr(problem.target, method)(options=options)

    assisted = {"DIRECT_ASSISTED_HT_ENABLED": True}
    alone = PinchProblem("zonal_site.json")
    only = alone.target.energy_transfer(base_target=base_of(alone, **assisted))
    problem = PinchProblem("zonal_site.json")
    base = base_of(problem, **assisted)
    base_of(problem)

    named = problem.target.energy_transfer(base_target=base)

    assert named.config.direct.assisted_ht_enabled
    assert named.energy_transfer_diagram == only.energy_transfer_diagram
