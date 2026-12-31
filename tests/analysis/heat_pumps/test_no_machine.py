"""Why a heat pump or refrigeration target has no machine."""

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.common.no_machine import nothing_pays
from OpenPinch.contracts.hpr import (
    HPRFailureCategory,
    HPRFailureSummary,
    HPRSearchBudget,
    HPRTargetingError,
)


def test_a_refrigerator_whose_search_found_none_is_a_failure():
    # One that does not pay is a target all the same, with a warning, so none
    # found means that none can take the cooling.
    error = HPRTargetingError(
        "found no refrigeration design.",
        diagnostics=HPRFailureSummary(
            simulation_backend="coolprop",
            cycle="Cascade Carnot cycles",
            evaluated_count=1,
            category_counts={HPRFailureCategory.NO_BENEFICIAL_HEAT_PUMP: 1},
            budget=HPRSearchBudget(),
            warm_start_evaluated=False,
            warm_start_viable=False,
        ),
    )

    assert nothing_pays("Site", 5.0, error, is_heat_pumping=True) == (
        "Site, with 5 kW of heating to serve: found no refrigeration design."
    )
    with pytest.raises(HPRTargetingError, match="found no refrigeration design"):
        nothing_pays("Site", 5.0, error, is_heat_pumping=False)


@pytest.mark.parametrize(
    "method, supply, plant, price",
    [
        ("carnot_heat_pump", 65.0, "hot_utility", 750.0),
        ("carnot_refrigeration", -10.0, "refrigeration", 1500.0),
    ],
)
def test_the_plant_a_case_needs_without_a_machine_is_in_its_cost(
    method, supply, plant, price
):
    # A design's yearly cost holds the capital of the boiler and the chiller it
    # leaves, so the case without a machine looked cheaper than it is (review of
    # #880).
    stream = {
        "zone": "Site",
        "name": "Only",
        "t_supply": supply,
        "t_target": supply + (20.0 if plant == "hot_utility" else -10.0),
        "heat_flow": 500.0,
    }
    options = {
        "HPR_OBJECTIVE": "total_annualised_cost",
        "COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED": True,
        f"COSTING_HPR_{plant.upper()}_CAPITAL_COST": price,
        "COSTING_DISCOUNT_RATE": 0.07,
        "COSTING_SERVICE_LIFE": 20,
    }
    problem = PinchProblem({"streams": [stream], "utilities": [], "options": options})

    target = getattr(problem.target, method)(load_fraction=0.0)

    growth = 1.07**20
    capital = 500.0 * price * 0.07 * growth / (growth - 1.0)
    total, bill, own, both = (
        float(getattr(target, f"hpr_{name}_cost").to("$/y").value)
        for name in (
            "total_annualized",
            "operating",
            f"{plant}_annualized_capital",
            "utility_annualized_capital",
        )
    )
    assert (own, both) == pytest.approx((capital, capital))
    assert total == pytest.approx(bill + capital)
