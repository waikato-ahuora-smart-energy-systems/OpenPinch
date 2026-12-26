"""A result that is still valid stays in the summary, whatever the order of
the calls (review G-PRES-7)."""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem


def _crude() -> PinchProblem:
    return PinchProblem("crude_preheat_train.json")


def _orc(problem, **settings):
    return problem.target.carnot_orc(
        maximum_restarts=1, maximum_iterations=1, **settings
    )


def _rows(problem) -> list[str]:
    return sorted(row.target_method for row in problem.results.targets)


def test_an_orc_stays_when_the_area_target_finds_the_same_base():
    # The area target computes the direct target again and dropped the ORC
    # that stands on it, though the base came out the same; in the other
    # order both rows were there.
    orc_first, area_first = _crude(), _crude()
    _orc(orc_first)
    orc_first.target.heat_exchanger_area_and_cost()
    area_first.target.heat_exchanger_area_and_cost()
    _orc(area_first)

    assert len(_rows(area_first)) == 2
    assert _rows(orc_first) == _rows(area_first)
    assert len(orc_first.summary_frame()) == 2


def test_an_orc_stays_on_a_base_that_holds_a_process_components_electricity():
    # The compressor's electricity is charged after the target is on its zone,
    # so the new base read cheaper than the stored one and the ORC went, with
    # no warning (join review J1).
    problem = PinchProblem("process_mvr.json")
    problem.components.add_process_mvr("Evaporator vapour")
    _orc(problem)

    problem.target.direct_heat_integration()

    assert _rows(problem) == ["Heat Exchange", "Organic Rankine Cycle"]


@pytest.mark.parametrize("key", ["COSTING_DISCOUNT_RATE", "POWER_ELE_PRICE"])
def test_a_base_with_other_prices_drops_the_orc_and_says_so_once(key):
    # The duties are the same, the prices are not: the ORC's saving was
    # worked out with the old ones.
    problem = _crude()
    orc = _orc(problem)
    other = 1.5 * problem.config[key]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.target.direct_heat_integration(options={key: other})

    assert _rows(problem) == ["Heat Exchange"]
    messages = [str(w.message) for w in caught if "summary" in str(w.message)]
    assert len(messages) == 1
    assert orc.name in messages[0]
