"""A retrofit over several periods tries its heat pump step.

The step was left out with a warning while the as-piped target read the
existing network's first period alone. The target is now one machine
designed for every period's coolers and heaters, and the step, its case
and its matches are built per period, so the step is tried.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    RetrofitSettings,
)
from OpenPinch.application.workflows import heat_pump_retrofit


def test_a_problem_with_several_periods_tries_its_heat_pump_step(monkeypatch):
    base = SimpleNamespace(frontier=(SimpleNamespace(network=object()),))
    monkeypatch.setattr(
        heat_pump_retrofit, "run_retrofit_search", lambda *args, **kwargs: base
    )
    built = []
    monkeypatch.setattr(
        heat_pump_retrofit,
        "heat_pump_step",
        lambda *args, **kwargs: built.append(args) or (None, None),
    )
    problem = SimpleNamespace(period_ids={"base": 0, "peak": 1})

    with pytest.warns(UserWarning) as said:
        result = heat_pump_retrofit.retrofit_with_heat_pump(
            problem, object(), RetrofitSettings(heat_pump_cycle="carnot")
        )

    # The step is tried, over both periods. This one finds no load, which is
    # said (row S7.3), and nothing is said against the periods.
    assert len(built) == 1
    assert [str(one.message).partition(": ")[2] for one in said] == [
        "the existing network has no heating to serve (0 kW)."
    ]
    assert result is base
