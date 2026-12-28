"""A shared Carnot machine is sized from its medoid period and its peak.

Its sizes were searched from every component's peak, one size at a time by a
quarter, which left the start in 6 of 168 searches. Decided 2026-12-25: the
medoid period's machine is a start beside the peak, and from each start the
periods' operations are searched in turn, the machine being the largest size
any period uses, so growth pays its capital and unused size is dropped.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps._multiperiod.carnot import (
    CarnotMachine,
    medoid_machine,
)


def _machine(duty: float) -> CarnotMachine:
    return CarnotMachine(
        condenser_duties=(duty,), evaporator_duties=(0.75 * duty,), work=0.25 * duty
    )


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        # Alike in weight, the middle machine is nearest to the others.
        ((1.0, 1.0, 1.0), 60.0),
        # A period with more than half the weight is always the medoid.
        ((0.2, 0.2, 0.6), 100.0),
    ],
)
def test_the_medoid_machine_is_the_periods_machine_nearest_to_the_others(
    weights, expected
):
    machines = [_machine(duty) for duty in (40.0, 60.0, 100.0)]

    assert medoid_machine(machines, weights) == _machine(expected)


def test_the_periods_are_searched_in_turn_until_none_lowers_the_year():
    from OpenPinch.analysis.heat_pumps._multiperiod.size_search import descend_periods

    # Two periods share a machine that costs its largest use, and each runs
    # best at 2: neither pays to go past the other. The second pass leaves out
    # the second period, whose rival has not moved since it was searched.
    searched = []

    def year(uses):
        return max(uses) + sum((use - 2.0) ** 2 for use in uses)

    def options(index, _uses):
        searched.append(index)
        return [0.5 * step for step in range(9)]

    uses, cost = descend_periods([4.0, 1.0], year, options, budget=24)

    assert uses == [1.5, 1.5]
    assert cost == pytest.approx(2.0)
    assert searched == [0, 1, 0]


def test_a_pass_that_barely_lowers_the_year_is_the_last():
    # A period's search returns a slightly different operation each time; each
    # pass gained under 1e-4 of the year on the dairy and was still repeated.
    from OpenPinch.analysis.heat_pumps._multiperiod.size_search import descend_periods

    searched = []

    def options(index, uses):
        searched.append(index)
        return [uses[index] * (1.0 - 1e-6)]

    descend_periods([1.0, 1.0], sum, options, budget=24)

    assert searched == [0, 1]


def _shared_year(evaluations=40, *, scales, weights, **options):
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import (
        design_and_operate_carnot,
    )
    from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
        _compute_cascade_carnot_cycle_obj,
    )

    from .test_design_and_operate import _inputs

    return design_and_operate_carnot(
        f_obj=_compute_cascade_carnot_cycle_obj,
        x0_ls=None,
        bnds=[(0.0, 1.0)] * 3,
        args=_inputs(evaluations, scales=scales, weights=weights, **options),
    )


def test_a_machine_sized_from_its_medoid_period_pays_where_the_peaks_does_not(
    monkeypatch,
):
    # A peak six times the base, 2 % of the year: the machine every period's
    # own design fits never pays for itself. One near the base's size does,
    # the peak running within it. The descent is off: from either machine it
    # can find a year that pays, which hides the machine it began with.
    from OpenPinch.analysis.heat_pumps._multiperiod import carnot

    monkeypatch.setattr(carnot, "_cheaper_operations", lambda *_args, **_kwargs: None)
    year = {
        "scales": {"base": 1.0, "peak": 6.0},
        "weights": {"base": 0.98, "peak": 0.02},
        "HPR_OBJECTIVE": "total_annualised_cost",
    }

    peak_alone = _shared_year(**year, HPR_SIZE_SEARCH_EVALUATIONS=0)
    result = _shared_year(**year)

    assert not peak_alone.success
    assert result.success
    assert float(result.design_vector[0]) < 100.0


def test_a_descent_keeps_the_machine_within_its_capital_budget(monkeypatch):
    # One period runs cheaper with more work and the other with more area.
    # Either machine is within the budget and the one that fits both is over
    # it, so only one period may grow it.
    import numpy as np

    from OpenPinch.analysis.heat_pumps._multiperiod import carnot
    from OpenPinch.analysis.heat_pumps.common.capital import installed_capital
    from OpenPinch.optimisation.models import OptimisationCandidate

    from .test_carnot_design_and_operate import _priced
    from .test_design_and_operate import _inputs

    def operation(point, args, **_kwargs):
        work, area = (float(value) for value in point)
        saved = work if args.Q_hpr_target == base.Q_hpr_target else area
        return _priced([100.0], [75.0], work, (area,)).with_updates(
            obj=1000.0 - saved, design_vector=np.asarray(point, dtype=float)
        )

    def capital(*points):
        machine = carnot.installed_carnot_machine([operation(p, base) for p in points])
        return installed_capital(machine.components)

    def search_the_starts(*, objective, initial_points, args, **_kwargs):
        return tuple(
            OptimisationCandidate(objective(point, args).obj, tuple(point))
            for point in initial_points
        )

    base, peak = (case.args for case in _inputs(evaluations=1).period_cases)
    small, more_work, more_area = (25.0, 10.0), (100.0, 10.0), (25.0, 40.0)
    budget = max(capital(more_work), capital(more_area))
    assert capital(more_work, more_area) > budget
    base.capital_budget = peak.capital_budget = budget
    monkeypatch.setattr(carnot, "run_hpr_candidate_search", search_the_starts)

    found = carnot._cheaper_operations(
        [operation(small, base), operation(small, peak)],
        idle=[operation(small, args).with_updates(obj=2000.0) for args in (base, peak)],
        own_points=[np.asarray(more_work), np.asarray(more_area)],
        objective=operation,
        bounds=[(0.0, 200.0)] * 2,
        period_args=[base, peak],
        value=lambda results, _machine: sum(result.obj for result in results),
        scale=1000.0,
        budget=24,
    )

    points = [tuple(result.design_vector) for result in found]
    assert points[0] == more_work
    assert capital(*points) <= budget


def test_a_period_keeps_no_search_point_in_its_output():
    # The descent needs each operation's point; what is reported is the
    # installed machine's sizes, on the selected period's result alone.
    result = _shared_year(
        scales={"base": 1.0, "peak": 1.6}, weights={"base": 0.5, "peak": 0.5}
    )

    assert [output.design_vector for output in result.period_outputs.values()] == [
        None,
        None,
    ]


def test_a_descent_scores_the_year_it_reports_with_the_utilities_capital(monkeypatch):
    # Where the default utilities pay for their capacity, the year reported
    # carries its annualised capital; the descent left it out, so it could
    # refuse a cheaper year or keep a dearer one (Codex review of #848).
    from OpenPinch.analysis.heat_pumps._multiperiod import carnot

    scored = []
    search = carnot._cheaper_operations

    def spy(operated, *, idle, value, **kwargs):
        found = search(operated, idle=idle, value=value, **kwargs)
        used = [result for result, off in zip(found, idle) if result is not off]
        scored.append(value(found, carnot.installed_carnot_machine(used)))
        return found

    monkeypatch.setattr(carnot, "_cheaper_operations", spy)
    result = _shared_year(
        scales={"base": 1.0, "peak": 3.0},
        weights={"base": 0.95, "peak": 0.05},
        HPR_OBJECTIVE="total_annualised_cost",
        COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED=True,
    )

    assert float(result.obj) == pytest.approx(min(scored), rel=1e-9)


def test_a_descent_with_no_capital_to_spend_finds_no_heat_pump():
    # HPR_CAPITAL_BUDGET may be 0; the descent took a machine's capital as a
    # multiple of it and divided by zero (Codex review of #848).
    result = _shared_year(
        scales={"base": 1.0, "peak": 1.6},
        weights={"base": 0.5, "peak": 0.5},
        HPR_OBJECTIVE="payback",
        HPR_CAPITAL_BUDGET=0.0,
    )

    assert not result.success
