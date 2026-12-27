"""A shared multiperiod design does not depend on the reporting period
(review finding 8). Its starts and bounds came from the period asked to be
reported, so the guide's example gave a different machine for each
``period_id``."""

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps._multiperiod import execution
from OpenPinch.resources import read_sample_case

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = pytest.mark.heat_at_electricity_price


class _Captured(Exception):
    pass


def test_a_shared_design_starts_from_the_same_period_whatever_the_reporting_period(
    monkeypatch,
):
    seen = []

    def capture(period_cases, *, selected_case, preflight=True):
        seen.append(selected_case.period_id)
        raise _Captured

    # The setup's inputs, without running the search.
    monkeypatch.setattr(execution, "get_multiperiod_hpr_optimisation_setup", capture)
    for period_id in ("base", "turndown", "peak"):
        problem = PinchProblem(
            json.loads(read_sample_case("crude_preheat_train_multiperiod.json"))
        )
        with pytest.raises(_Captured):
            problem.target.carnot_heat_pump(
                period_id=period_id,
                load_fraction=0.25,
                options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
            )

    assert len(set(seen)) == 1


def test_each_period_designs_from_its_own_starts_first(monkeypatch):
    # Each period's own design search took the joined starts, largest heat
    # pump duty first, so on a tight budget a smaller period could spend it
    # on other periods' starts before reaching its own (raised by the review
    # of #592). A vapour compression cascade's search takes no starts, so this
    # is a Carnot target.
    import numpy as np

    from OpenPinch.analysis.heat_pumps._multiperiod import setup as period_setup
    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        normalise_initial_points,
    )

    own, periods = {}, {}
    setup = execution.get_multiperiod_hpr_optimisation_setup

    def record_setup(period_cases, *, selected_case, **kwargs):
        result = setup(period_cases, selected_case=selected_case, **kwargs)
        own[selected_case.period_id] = normalise_initial_points(result[0])[0]
        periods.update({id(case.args): case.period_id for case in period_cases})
        return result

    firsts = {}
    search = period_setup.run_hpr_candidate_search

    def record_search(**kwargs):
        period = periods[id(kwargs["args"])]
        firsts[period] = normalise_initial_points(kwargs["initial_points"])[0]
        return search(**kwargs)

    monkeypatch.setattr(
        execution, "get_multiperiod_hpr_optimisation_setup", record_setup
    )
    monkeypatch.setattr(period_setup, "run_hpr_candidate_search", record_search)
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    problem.target.carnot_heat_pump(
        period_id="base",
        options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=100,
    )

    assert firsts.keys() == own.keys()
    for period, first in firsts.items():
        assert np.allclose(first, own[period]), period


def test_a_shared_design_preflights_each_period_once(monkeypatch):
    # Every period's setup preflighted every period's fluids and a
    # representative state, so N periods cost N squared CoolProp checks
    # (raised by the review of #592): 9 each on this 3-period case.
    from OpenPinch.analysis.heat_pumps._multiperiod import setup

    calls = {"names": 0, "states": 0}
    names = setup.preflight_coolprop_fluid_names
    states = setup.preflight_coolprop_hpr_targeting

    def count_names(*args, **kwargs):
        calls["names"] += 1
        return names(*args, **kwargs)

    def count_states(*args, **kwargs):
        calls["states"] += 1
        return states(*args, **kwargs)

    monkeypatch.setattr(setup, "preflight_coolprop_fluid_names", count_names)
    monkeypatch.setattr(setup, "preflight_coolprop_hpr_targeting", count_states)
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    problem.target.vapour_compression_heat_pump(
        period_id="base",
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            # Resizing the machine runs no setup again.
            "HPR_SIZE_SEARCH_EVALUATIONS": 0,
        },
        refrigerants=["water"],
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_evaluations=20,
    )

    assert calls == {"names": 3, "states": 3}
