"""A heat pump or refrigeration target given no level counts also tries fewer.

A level a machine does not use costs nothing, so the best of three condensers
and two evaporators, the default, costs no more than the best of one and one.
The search missed that: on basic_pinch with electricity at 150 $/MWh the
default call found no machine, where one condenser and one evaporator pay
(package review of 2026-12-26, finding V-13).
"""

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.heat_pumps.optimisation_adapter import raise_hpr_targeting_error
from OpenPinch.contracts.hpr import (
    HPRFailureCategory,
    HPRFailureSummary,
    HPRSearchBudget,
    HPRTargetingError,
)
from OpenPinch.resources import read_sample_case


@pytest.fixture
def tried(monkeypatch):
    """The level counts each search of a target ran with, in order."""
    counts = []
    placement_handler = service._placement_handler

    def watched(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            counts.append((args.n_cond, args.n_evap))
            return place(args)

        return search

    monkeypatch.setattr(service, "_placement_handler", watched)
    return counts


def _problem(**options):
    case = json.loads(read_sample_case("basic_pinch.json"))
    case["options"] = options
    return PinchProblem(case, project_name="basic")


def test_a_call_without_level_counts_also_tries_fewer(tried):
    # The accessor (``problem.target``) alone knows that this call names no
    # counts, so it must tell the service: the service can already try fewer,
    # and searches (3, 2) alone while the accessor passes nothing.
    _problem().target.carnot_heat_pump(maximum_restarts=0, maximum_evaluations=8)

    # From the fewest levels up, so each starts from the machine before it.
    assert tried == [(1, 1), (2, 1), (3, 1), (3, 2)]


def test_counts_in_the_case_s_options_are_used_as_given(tried):
    _problem(HPR_N_COND=2, HPR_N_EVAP=1).target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    # It searched (1, 1) too, and (2, 1) twice.
    assert tried == [(2, 1)]


def test_counts_in_the_call_s_options_are_used_as_given(tried):
    _problem().target.carnot_heat_pump(
        options={"HPR_N_COND": 2, "HPR_N_EVAP": 1},
        maximum_restarts=0,
        maximum_evaluations=8,
    )

    # It searched (1, 1) too, and (2, 1) twice.
    assert tried == [(2, 1)]


def test_a_given_evaporator_count_stays(tried):
    _problem().target.carnot_heat_pump(
        evaporators=2, maximum_restarts=0, maximum_evaluations=8
    )

    # It searched one evaporator: (3, 1), (2, 1) and (1, 1).
    assert tried == [(1, 2), (2, 2), (3, 2)]


def test_a_given_condenser_count_stays(tried):
    _problem().target.carnot_heat_pump(
        condensers=3, maximum_restarts=0, maximum_evaluations=8
    )

    # It searched fewer condensers too: (2, 1) and (1, 1).
    assert tried == [(3, 1), (3, 2)]


def test_a_parallel_cycle_that_finds_a_machine_tries_no_fewer(tried):
    _problem().target.carnot_heat_pump(
        is_cascade_cycle=False, maximum_restarts=0, maximum_evaluations=8
    )

    # Its cycles have no levels in series to keep apart, and its default was
    # nowhere dearer than fewer: it searched (3, 1), (2, 1) and (1, 1) too.
    assert tried == [(3, 2)]


def test_a_recorded_run_holds_only_what_the_call_gave(tried):
    problem = _problem()

    problem.target.carnot_heat_pump(maximum_restarts=0, maximum_evaluations=8)

    # The accessor works out which counts are open anew in a replay.
    assert "_free_level_counts" not in problem._last_target_run_spec.options


def test_a_parallel_cycle_that_finds_none_takes_the_cheapest_of_fewer(monkeypatch):
    costs = {2: 0.35, 1: 0.33}
    placement_handler = service._placement_handler

    def finds_none_with_three(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            if args.n_cond == 3:
                raise_hpr_targeting_error(
                    args=args,
                    message="found no heat pump design",
                    failures=(),
                    evaluated_count=1,
                    warm_start_evaluated=False,
                )
            return place(args).with_updates(obj=costs[args.n_cond])

        return search

    monkeypatch.setattr(service, "_placement_handler", finds_none_with_three)

    target = _problem().target.carnot_heat_pump(
        is_cascade_cycle=False, maximum_restarts=0, maximum_evaluations=8
    )

    # It returns 0.35, the first of the fewer that finds a machine.
    assert target.hpr_details.obj == 0.33


def test_a_parallel_cycle_searches_each_number_of_pairs_once(monkeypatch):
    tried = []

    def finds_none(args):
        tried.append((args.n_cond, args.n_evap))
        raise_hpr_targeting_error(
            args=args,
            message="found no heat pump design",
            failures=(),
            evaluated_count=1,
            warm_start_evaluated=False,
        )

    monkeypatch.setattr(service, "_placement_handler", lambda _hpr_type: finds_none)

    with pytest.raises(HPRTargetingError):
        _problem().target.carnot_heat_pump(is_cascade_cycle=False)

    # Each condenser has its own evaporator, so (3, 2) and (3, 1) are both
    # three pairs: it searched them twice.
    assert tried == [(3, 2), (2, 1), (1, 1)]


def test_the_cheapest_machine_is_kept(monkeypatch):
    costs = {(3, 2): 0.34, (3, 1): 0.33, (2, 1): 0.35, (1, 1): 0.36}
    placement_handler = service._placement_handler

    def priced(hpr_type):
        place = placement_handler(hpr_type)
        return lambda args: place(args).with_updates(
            obj=costs[args.n_cond, args.n_evap]
        )

    monkeypatch.setattr(service, "_placement_handler", priced)

    target = _problem().target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    # The first searched, 0.34 with two evaporators, was returned.
    assert target.hpr_details.obj == 0.33


def test_a_machine_shared_by_periods_that_finds_none_tries_fewer(monkeypatch):
    # Chilled water in two periods: ammonia found no shared machine at three
    # condensers and two evaporators, and one at each count below.
    shared = service.get_multiperiod_hpr_targets

    def finds_none_with_two_evaporators(*, period_cases, **kwargs):
        args = period_cases[0].solver_case.args
        if args.n_evap == 2:
            raise_hpr_targeting_error(
                args=args,
                message="found no shared heat pump design",
                failures=(),
                evaluated_count=1,
                warm_start_evaluated=False,
            )
        return shared(period_cases=period_cases, **kwargs)

    monkeypatch.setattr(
        service, "get_multiperiod_hpr_targets", finds_none_with_two_evaporators
    )
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="crude")

    target = problem.target.carnot_heat_pump(
        options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
        maximum_restarts=0,
        maximum_evaluations=8,
    )

    assert target.hpr_success


def test_a_machine_outside_its_limits_does_not_win_on_its_cost(monkeypatch):
    # A Carnot target reports its cost less the penalty its search paid for
    # missing the duty or a limit, 1,000 kW here with one evaporator.
    placement_handler = service._placement_handler

    def penalised(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            within = args.n_evap == 2
            return place(args).with_updates(
                obj=0.5 if within else 0.4,
                feasibility_penalty=0.0 if within else 1000.0,
            )

        return search

    monkeypatch.setattr(service, "_placement_handler", penalised)

    target = _problem().target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    assert target.hpr_details.obj == 0.5


def test_each_larger_cascade_starts_from_the_cheapest_smaller_machine(monkeypatch):
    # With three condensers basic_pinch's refrigerator stopped at 25.77 $/h,
    # dearer than the 25.69 of two, and at (3, 2) at 28.87: started from the
    # smaller machine each reaches 25.11.
    costs = {(1, 1): 0.33, (2, 1): 0.35, (3, 1): 0.32, (3, 2): 0.34}
    starts = {}
    placement_handler = service._placement_handler

    def priced(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            count = (args.n_cond, args.n_evap)
            fewer = args.fewer_levels
            starts[count] = None if fewer is None else float(fewer.obj)
            return place(args).with_updates(obj=costs[count])

        return search

    monkeypatch.setattr(service, "_placement_handler", priced)

    _problem().target.carnot_heat_pump(maximum_restarts=0, maximum_evaluations=8)

    assert starts == {(1, 1): None, (2, 1): 0.33, (3, 1): 0.33, (3, 2): 0.32}


def test_any_search_stopped_by_its_budget_is_reported(monkeypatch):
    placement_handler = service._placement_handler

    def stops_with_three_condensers(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            return place(args).with_updates(
                obj=0.1 * args.n_cond, search_budget_exhausted=args.n_cond == 3
            )

        return search

    monkeypatch.setattr(service, "_placement_handler", stops_with_three_condensers)

    target = _problem().target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    # More evaluations at three condensers may find a cheaper machine than
    # the one kept, of one condenser.
    assert target.hpr_details.search_budget_exhausted


def test_a_search_stopped_by_its_budget_without_a_machine_is_reported(monkeypatch):
    # The error of a search that finds none tells that it stopped at its
    # budget. The target, of a machine at other counts, reports False.
    placement_handler = service._placement_handler

    def stops_without_one_with_two_evaporators(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            if args.n_evap == 2:
                raise HPRTargetingError(
                    "found no heat pump design",
                    diagnostics=HPRFailureSummary(
                        simulation_backend="coolprop",
                        cycle=args.hpr_type,
                        evaluated_count=8,
                        category_counts={HPRFailureCategory.BUDGET_EXHAUSTION: 1},
                        budget=HPRSearchBudget(),
                        warm_start_evaluated=False,
                        warm_start_viable=False,
                    ),
                )
            return place(args).with_updates(search_budget_exhausted=False)

        return search

    monkeypatch.setattr(
        service, "_placement_handler", stops_without_one_with_two_evaporators
    )

    target = _problem().target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    # More evaluations at two evaporators may find a cheaper machine.
    assert target.hpr_details.search_budget_exhausted


def test_counts_that_find_no_machine_are_passed_over(monkeypatch):
    placement_handler = service._placement_handler

    def finds_none_with_two_evaporators(hpr_type):
        place = placement_handler(hpr_type)

        def search(args):
            if args.n_evap == 2:
                raise_hpr_targeting_error(
                    args=args,
                    message="found no heat pump design",
                    failures=(),
                    evaluated_count=1,
                    warm_start_evaluated=False,
                )
            return place(args)

        return search

    monkeypatch.setattr(service, "_placement_handler", finds_none_with_two_evaporators)

    # basic_pinch at 150 $/MWh raised here, though three of the four pay.
    target = _problem().target.carnot_heat_pump(
        maximum_restarts=0, maximum_evaluations=8
    )

    assert target.hpr_success


def test_no_machine_at_any_counts_raises_as_the_case_s_own_counts_did(monkeypatch):
    def finds_none(args):
        raise_hpr_targeting_error(
            args=args,
            message=f"no machine at {args.n_cond} by {args.n_evap}",
            failures=(),
            evaluated_count=1,
            warm_start_evaluated=False,
        )

    monkeypatch.setattr(service, "_placement_handler", lambda _hpr_type: finds_none)

    # It raised "min() iterable argument is empty".
    with pytest.raises(HPRTargetingError, match="no machine at 3 by 2"):
        _problem().target.carnot_heat_pump()
