"""``optimise_duties`` on a multiperiod case refuses one period.

It accepted ``period_id`` and ignored it: ``None``, ``"peak"`` and ``"low"``
returned the identical all-period network (review finding 45). It now
raises before any solve, as the synthesis calls do, and says how to work
on one period.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def test_a_period_on_a_multiperiod_case_is_refused():
    problem = PinchProblem("crude_preheat_train_multiperiod.json")

    with pytest.raises(ValueError, match="optimise_duties designs over every period"):
        problem.design.optimise_duties({"recovery": []}, period_id="peak")
    # It says how to work on one period, by a call on the problem.
    with pytest.raises(ValueError, match=r"problem\.single_period_case\('peak'\)"):
        problem.design.optimise_duties({"recovery": []}, options={"period_id": "peak"})
    assert list(problem.single_period_case("peak").period_ids) == ["peak"]
