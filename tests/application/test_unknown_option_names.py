"""An option name the package does not know is refused, wherever it is given.

Without the last F, ``COSTING_HX_AREA_COEF`` was dropped by a retrofit, and
by the other design calls once the problem had targets: they ran at the
default area cost without a word (review finding C-84).
"""

from __future__ import annotations

import pytest

from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    levels_problem,
)
from tests.application import test_site_heat_exchanger_network as site

MISSPELT = {"COSTING_HX_AREA_COEF": 5000.0}


def test_a_retrofit_refuses_a_misspelt_option_and_names_the_nearest():
    with pytest.raises(ValueError, match="COSTING_HX_AREA_COEFF") as refused:
        levels_problem().design.retrofit(
            EXISTING, max_modifications=0, options=MISSPELT
        )

    assert "'COSTING_HX_AREA_COEF' is not an option" in str(refused.value)


@pytest.mark.parametrize(
    "method", ["pinch_design", "thermal_derivative", "network_evolution"]
)
def test_an_unknown_argument_of_a_design_step_names_the_step(method):
    # The message named the private ``DesignAccessor._arguments()``.
    with pytest.raises(TypeError, match=rf"^design\.{method}\(\) .* 'banana'"):
        getattr(levels_problem().design, method)(banana=1)


def test_a_call_with_the_removed_boiler_efficiency_says_what_holds_instead():
    # Row S6.1: the message asked "Did you mean POWER_ELE_PRICE?".
    with pytest.raises(ValueError, match="no longer an option.*steam's own price"):
        levels_problem().target.cogeneration(options={"POWER_BOILER_EFFICIENCY": 0.9})


# Every method that takes ``options=``, with what else it needs.
CALLS = {
    "target.direct_heat_integration": ((), {}),
    "target.carnot_heat_pump": ((), {}),
    "design.heat_exchanger_network": ((), {}),
    "design.total_site_heat_exchanger_network": ((), {}),
    "design.pinch_design": ((), {}),
    "design.thermal_derivative": ((EXISTING,), {}),
    "design.network_evolution": ((EXISTING,), {}),
    "design.optimise_duties": ((EXISTING,), {}),
    "design.retrofit": ((EXISTING,), {"max_modifications": 0}),
    "design.retrofit_heat_pumps": ((EXISTING,), {}),
}


@pytest.mark.parametrize("targeted", [False, True], ids=["fresh", "after a target"])
@pytest.mark.parametrize("name", CALLS)
def test_every_call_names_the_nearest_setting_of_the_run_too(name, targeted):
    problem = site._site() if "total_site" in name else levels_problem()
    if targeted:
        problem.target.direct_heat_integration()
    accessor, method = name.split(".")
    arguments, settings = CALLS[name]

    with pytest.raises(ValueError) as refused:
        getattr(getattr(problem, accessor), method)(
            *arguments, **settings, options={"maximum_evaluation": 5}
        )

    assert str(refused.value) == (
        "'maximum_evaluation' is not an option of this package. Did you mean "
        "maximum_evaluations?"
    )
