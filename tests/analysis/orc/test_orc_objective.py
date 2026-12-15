"""An ORC's design is ranked on ``ORC_OBJECTIVE`` within ``ORC_CAPITAL_BUDGET``
(adoption plan row 17, gap 21, Q6).

Two stubbed designs disagree: the large one saves the most each year (its
total annualised cost change and operating saving are the larger), the
small one pays back sooner. No search runs: the candidates are picked
from as the search's own are (``search._best``).
"""

from __future__ import annotations

import numpy as np

from OpenPinch.analysis.orc import search
from OpenPinch.analysis.orc.costing import OrcCosts
from OpenPinch.analysis.orc.inputs import OrcTargetInputs


def _costs(capital, power_value):
    annualized = capital * 0.0944
    return OrcCosts(
        machine_capital_costs=(capital,),
        capital_cost=capital,
        annualized_capital_cost=annualized,
        power_value=power_value,
        cooling_cost_change=0.0,
        total_annualized_cost_change=annualized - power_value,
    )


# Large: 1 M$ for 200 k$/y (-105.6 k$/y, 5 y). Small: 200 k$ for 60 k$/y
# (-41.1 k$/y, 3.3 y).
_DESIGNS = {
    "large": _costs(1.0e6, 2.0e5),
    "small": _costs(2.0e5, 6.0e4),
}


def _evaluate(x, _source, _inputs):
    name = "large" if x[0] < 0.5 else "small"
    return name, _DESIGNS[name]


def _picked(**inputs) -> str:
    candidates = [np.array([0.0]), np.array([1.0])]
    best = search._best(
        candidates, _evaluate, None, OrcTargetInputs(**inputs), extra=()
    )
    return best.design


def test_payback_picks_the_design_that_pays_back_sooner():
    assert (_picked(), _picked(objective="payback")) == ("large", "small")


def test_operating_cost_picks_the_most_power_whatever_its_capital(monkeypatch):
    # A 3 M$ design making 300 k$/y saves only 16.8 k$/y after capital, but
    # its operation saves the most.
    monkeypatch.setitem(_DESIGNS, "small", _costs(3.0e6, 3.0e5))

    assert (_picked(), _picked(objective="operating_cost")) == ("large", "small")


def test_the_search_minimises_the_payback_under_payback():
    # The large design pays back in 1 M$ / 200 k$/y = 5 y; payback is O(1)
    # already, so it is not scaled as a $/y objective is.
    value = search._objective(
        np.array([0.0]), _evaluate, None, OrcTargetInputs(objective="payback"), 1e3, ()
    )

    assert value == 5.0


def test_the_search_sees_an_over_budget_design_as_worse_than_no_orc():
    # The large design's 1 M$ is twice a 500 k$ budget: no ORC is 0, and
    # the search is pushed back by the relative excess, 1, a finite value.
    value = search._objective(
        np.array([0.0]), _evaluate, None, OrcTargetInputs(capital_budget=5.0e5), 1e3, ()
    )

    assert value == 1.0


def test_the_search_sees_a_design_saving_nothing_as_a_long_payback():
    # A design that saves nothing never pays back; the search sees it at
    # 1000 years, worse than any design that pays, rather than at 0.
    def idle(_x, _source, _inputs):
        return "idle", _costs(1.0e5, 0.0)

    value = search._objective(
        np.array([0.0]), idle, None, OrcTargetInputs(objective="payback"), 1e3, ()
    )

    assert value == 1000.0


def test_the_search_sees_no_design_as_a_long_payback():
    # A point with no design (a cycle that cannot be solved) is no ORC: at
    # 0 years it would beat every design that pays (Codex review of #794).
    value = search._objective(
        np.array([0.0]),
        lambda *_a: None,
        None,
        OrcTargetInputs(objective="payback"),
        1e3,
        (),
    )

    assert value == 1000.0


def test_payback_never_picks_a_design_that_saves_under_a_dollar_a_year(
    monkeypatch,
):
    # A unit too small to cost anything (zero capital) saving 0.000425 $/y
    # pays back in 0 years, but is not beneficial: payback must not pick it
    # over a design that pays (Codex review of #794).
    tiny = OrcCosts(
        machine_capital_costs=(0.0,),
        capital_cost=0.0,
        annualized_capital_cost=0.0,
        power_value=4.25e-4,
        cooling_cost_change=0.0,
        total_annualized_cost_change=-4.25e-4,
    )
    monkeypatch.setitem(_DESIGNS, "large", tiny)
    monkeypatch.setitem(_DESIGNS, "small", _costs(2.0e5, 6.0e4))

    assert _picked(objective="payback") == "small"


def test_a_design_over_the_capital_budget_is_refused():
    # The large design's 1 M$ is over a 500 k$ budget, so the cheaper
    # total annualised cost change cannot pick it.
    assert _picked(capital_budget=5.0e5) == "small"


def test_no_design_within_the_capital_budget_is_no_orc():
    import pytest

    inputs = OrcTargetInputs(capital_budget=1.0e5)
    best = search.OrcSearchResult(design="small", costs=_DESIGNS["small"], x=(1.0,))

    with pytest.raises(search.OrcTargetingError, match="ORC_CAPITAL_BUDGET"):
        search.require_beneficial(best, inputs)
