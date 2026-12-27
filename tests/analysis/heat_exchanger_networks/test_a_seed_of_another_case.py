"""A seed is ranked when it was designed for this case, and not otherwise.

The seed here is a whole network of the four-stream case, worked out by
hand: every stream reaches its target, at the temperatures and with the
areas its exchangers record. The search is a fake one that ends dearer, so
the step returns the seed exactly when it ranks it.
"""

from __future__ import annotations

import warnings

import pytest

import OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method as evm
import OpenPinch.analysis.heat_exchanger_networks.targeting.thermal_derivative_method as tdm
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from tests.analysis.heat_exchanger_networks.test_full_sequence import _small_problem
from tests.analysis.heat_exchanger_networks.test_thermal_derivative_keeps_its_seed import (
    _evolved_at,
)

# Duty (kW), hot in and out, cold in and out (K) and area (m2) at film
# coefficients of 1 kW/m2/K (steam 5) of each exchanger.
_EXCHANGERS = {
    ("HT Flash", "CIP Water"): (1950.0, 590.0, 492.5, 350.0, 500.0, 34.14),
    ("HPS", "Milk Concentrate"): (3600.0, 680.0, 680.0, 410.0, 650.0, 39.55),
    ("Raw Milk", "CW"): (2800.0, 650.0, 370.0, 300.0, 320.0, 33.40),
    ("HT Flash", "CW"): (2450.0, 492.5, 370.0, 300.0, 320.0, 43.12),
}


def _seed(period_id: str = "0") -> HeatExchangerNetwork:
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.HT Flash", "Process A.CIP Water", 1)],
        heaters=["Process A.Milk Concentrate"],
        coolers=["Process A.Raw Milk", "Process A.HT Flash"],
        hot_utility="Hot Utility.HPS",
        cold_utility="Cold Utility.CW",
    )
    exchangers = []
    for exchanger in structure.exchangers:
        duty, *temperatures, area = _EXCHANGERS[
            exchanger.source_stream.split(".")[1], exchanger.sink_stream.split(".")[1]
        ]
        state = HeatExchangerPeriodState(
            period_id=period_id,
            period_idx=0,
            duty=duty,
            source_inlet_temperature=temperatures[0],
            source_outlet_temperature=temperatures[1],
            sink_inlet_temperature=temperatures[2],
            sink_outlet_temperature=temperatures[3],
        )
        exchangers.append(
            exchanger.model_copy(update={"period_states": (state,), "area": area})
        )
    return structure.model_copy(
        update={
            "exchangers": tuple(exchangers),
            "task_id": "the-seed",
            "total_annual_cost": 1.0,
        }
    )


def _step(monkeypatch, problem, seed, step="network_evolution"):
    """The step's view with the seed's reason not to be ranked, if any."""
    for module in (evm, tdm):
        monkeypatch.setattr(module, "LocalSynthesisExecutor", _evolved_at(1e9))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        view = getattr(problem.design, step)((seed,))
    reasons = [str(w.message) for w in caught if "seed network" in str(w.message)]
    return view, "; ".join(reasons)


@pytest.mark.parametrize("step", ["network_evolution", "thermal_derivative"])
def test_a_one_period_seed_is_ranked_under_the_cases_own_period_id(monkeypatch, step):
    # K9: refused over the id alone, for duties that do not close.
    view, reason = _step(monkeypatch, _small_problem(), _seed("winter"), step)

    assert reason == ""
    assert view.selected_network.total_annual_cost < 1e9
    assert view.selected_network.period_ids == ("0",)


def test_a_seed_of_other_periods_is_left_out_for_its_periods(monkeypatch):
    # K9: the warning blamed the seed's duties, which are right.
    problem = _small_problem().with_periods({"a": 1.0, "b": 1.0})

    view, reason = _step(monkeypatch, problem, _seed())

    assert "designed for period '0', and this problem has 'a', 'b'" in reason
    assert view.selected_network.total_annual_cost == 1e9
