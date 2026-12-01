"""A shared multiperiod design does not depend on the reporting period
(review finding 8). Its starts and bounds came from the period asked to be
reported, so the guide's example gave a different machine for each
``period_id``."""

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps._multiperiod import execution
from OpenPinch.resources import read_sample_case


class _Captured(Exception):
    pass


def test_a_shared_design_starts_from_the_same_period_whatever_the_reporting_period(
    monkeypatch,
):
    seen = []

    def capture(period_cases, *, selected_case):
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
