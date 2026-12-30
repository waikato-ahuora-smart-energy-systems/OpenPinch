"""Why a heat pump or refrigeration target has no machine."""

import pytest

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
