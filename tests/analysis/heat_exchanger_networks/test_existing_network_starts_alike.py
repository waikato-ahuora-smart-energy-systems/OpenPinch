"""The rating, the retrofit and the heat pump target start from one plant.

An existing network is held the same way by all three: at its installed
areas with a 0.1 K guard when it was written by hand, else at the rule it
records.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks import test_retrofit as live
from tests.analysis.heat_exchanger_networks import test_retrofit_periods as case

# Named here for the string condition, which is read when the test runs.
_live_solver_available = live._live_solver_available

# One exchanger of 900 m2 between two streams of 20 kW/K at 0.5 kW/m2/K,
# and a heater and a cooler with area to spare.
PLANT = {
    "recovery": [{"hot": "H1", "cold": "C1", "stage": 1, "area": 900.0, "id": "E1"}],
    "heaters": [{"stream": "C1", "area": 200.0, "id": "HX"}],
    "coolers": [{"stream": "H1", "area": 200.0, "id": "CX"}],
}


def _problem(periods: int) -> PinchProblem:
    # A second period runs both streams at half their flow.
    def duty(full):
        return full if periods == 1 else [full, 0.5 * full]

    options = (
        {}
        if periods == 1
        else {
            "PROBLEM_PERIOD_IDS": ["full", "half"],
            "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
        }
    )
    return PinchProblem(
        {
            "streams": [
                case._stream("H1", 100.0, 30.0, duty(1400.0)),
                case._stream("C1", 28.0, 98.0, duty(1400.0)),
            ],
            "utilities": [
                case._utility("HPS", "Hot", 150.0, 149.9, 40.0),
                case._utility("CW", "Cold", 10.0, 15.0, 5.0),
            ],
            "options": options,
        }
    )


@pytest.mark.skipif(
    "not _live_solver_available()",
    reason="needs the ipopt binary and the pyomo package",
)
@pytest.mark.solver
@pytest.mark.parametrize("periods", [1, 2])
@pytest.mark.parametrize("plant", ["written", "retrofitted", "designed"])
def test_an_existing_network_starts_alike_in_every_tool(monkeypatch, plant, periods):
    # The target solves themselves are not at issue.
    monkeypatch.setattr(
        heat_pump_targets, "compute_profile_heat_pump_target", lambda **_settings: None
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **_settings: SimpleNamespace(period_outputs={}),
    )
    network = PLANT
    if plant != "written":
        network = (
            _problem(periods)
            .design.retrofit(PLANT, max_modifications=0)
            .frontier[0]
            .network
        )
    if plant == "designed":
        # Designed at half of each stream's contribution, its states unsolved.
        network = network.model_copy(
            update={
                "summary_metrics": {"dt_cont_multiplier": 0.5},
                "exchangers": tuple(
                    exchanger.model_copy(
                        update={
                            "period_states": tuple(
                                state.model_copy(
                                    update={
                                        "source_inlet_temperature": None,
                                        "sink_inlet_temperature": None,
                                    }
                                )
                                for state in exchanger.period_states
                            )
                        }
                    )
                    for exchanger in network.exchangers
                ),
            }
        )

    rated = _problem(periods).design.optimise_duties(network, objective="rating")
    retrofit = _problem(periods).design.retrofit(network, max_modifications=0)
    targets = _problem(periods).design.retrofit_heat_pumps(network)

    steam = rated.selected_network.summary_metrics["hot_utility_load"]
    if plant != "designed" and periods == 1:
        # By hand: 1440 / (20 + 0.5 x 918 m2) = 3.006 K at both ends.
        assert steam == pytest.approx(1400.0 - 20.0 * (72.0 - 3.006), abs=0.1)
    assert (
        retrofit.frontier[0].hot_utility,
        targets.as_piped.hot_utility_before,
    ) == pytest.approx((steam, steam), abs=0.05)
