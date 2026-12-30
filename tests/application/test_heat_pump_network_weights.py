"""A heat pump network is priced at the weights of the problem it is given.

Its machine draws other work in each period, so a year of other weights buys
other electricity. The solve is stubbed: only the machine is looked at.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application._problem.accessors.design import DesignAccessor
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)
from tests.application.heat_pump_stream_cases import basic_source


def _problem(weights: list[float]) -> PinchProblem:
    source = basic_source()
    source["options"] = (source.get("options") or {}) | {
        "PROBLEM_PERIOD_IDS": ["a", "b"],
        "PROBLEM_PERIOD_WEIGHTS": weights,
        "COSTING_HPR_ELE_PRICE": 100.0,
        "COSTING_ANNUAL_OP_TIME": 8300.0,
    }
    return PinchProblem(source=source, project_name="basic")


def _network() -> HeatExchangerNetwork:
    """A machine that draws 100 kW in a and 200 kW in b, recorded at half a
    year each."""
    return HeatExchangerNetwork(
        heat_pumps=(
            NetworkHeatPump(
                machine="HP",
                cycle="carnot",
                condenser_duty=600.0,
                evaporator_duty=400.0,
                work=150.0,
                cop=3.0,
                electricity_cost=124_500.0,
                capital_cost=0.0,
                annual_capital_cost=0.0,
                period_ids=("a", "b"),
                work_by_period=(100.0, 200.0),
                duty_by_period=(300.0, 600.0),
            ),
        )
    )


@pytest.mark.parametrize(
    ("weights", "electricity"), [([0.9, 0.1], 91_300.0), ([0.1, 0.9], 157_700.0)]
)
def test_a_rating_prices_the_machine_at_the_problems_weights(
    monkeypatch, weights, electricity
):
    """0.9 x 100 + 0.1 x 200 = 110 kW at 100 $/MWh over 8,300 h is 91,300 $/y;
    the other way round 190 kW is 157,700. Both paid for 150 kW (review
    2026-12-25, D-02)."""
    from OpenPinch.application.workflows import heat_pump_design

    kept = []
    monkeypatch.setattr(
        DesignAccessor,
        "_optimise_duties",
        lambda *_args, **_kwargs: SimpleNamespace(result=SimpleNamespace()),
    )
    monkeypatch.setattr(
        heat_pump_design,
        "with_heat_pumps",
        lambda view, machines, costing=None, **_kw: kept.extend(machines) or view,
    )

    _problem(weights).design.optimise_duties(_network(), objective="cost")

    (machine,) = kept
    assert machine.electricity_cost == pytest.approx(electricity, rel=1e-12)


def test_a_call_prices_the_exchangers_on_the_machine_at_its_own_costing(monkeypatch):
    # What they cost installed is their yearly cost over the recovery factor
    # the call solved the network at.
    from OpenPinch.application.workflows import heat_pump_design

    asked = []
    monkeypatch.setattr(
        DesignAccessor,
        "_optimise_duties",
        lambda *_args, **_kwargs: SimpleNamespace(result=SimpleNamespace()),
    )
    monkeypatch.setattr(
        heat_pump_design,
        "with_heat_pumps",
        lambda view, machines, costing=None, **_kw: asked.append(costing) or view,
    )

    _problem([0.5, 0.5]).design.optimise_duties(
        _network(), objective="cost", options={"COSTING_SERVICE_LIFE": 7}
    )

    (costing,) = asked
    assert costing.service_life == 7


def test_a_call_prices_the_machines_heat_to_air_at_the_problems_rejector(monkeypatch):
    """0.9 x 200 + 0.1 x 400 = 220 kW to air at the case's cooling of 10
    $/MWh over 8,300 h is 18,260 $/y, whatever the record paid; in a rating
    and in the plant a retrofit starts from."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.application.workflows import heat_pump_design

    class _Searched(RuntimeError):
        pass

    network = _network()
    (machine,) = network.heat_pumps
    rejecting = machine.model_copy(
        update={
            "rejected_heat": 300.0,
            "rejected_by_period": (200.0, 400.0),
            "rejected_heat_price": 1.0,
            "rejected_heat_cost": 1.0,
        }
    )
    network = network.model_copy(update={"heat_pumps": (rejecting,)})
    kept = []

    def searched(_problem, existing, _settings):
        kept.extend(existing.heat_pumps)
        raise _Searched

    monkeypatch.setattr(search, "run_retrofit_search", searched)
    monkeypatch.setattr(
        DesignAccessor,
        "_optimise_duties",
        lambda *_args, **_kwargs: SimpleNamespace(result=SimpleNamespace()),
    )
    monkeypatch.setattr(
        heat_pump_design,
        "with_heat_pumps",
        lambda view, machines, costing=None, **_kw: kept.extend(machines) or view,
    )

    problem = _problem([0.9, 0.1])
    problem.design.optimise_duties(network, objective="cost")
    with pytest.raises(_Searched):
        problem.design.retrofit(network, max_modifications=0)

    assert [one.rejected_heat_cost for one in kept] == pytest.approx([18_260.0] * 2)


def test_a_retrofit_prices_the_existing_machine_at_the_problems_weights(monkeypatch):
    """The plant a retrofit's savings count from pays for 110 kW at 0.9 and
    0.1 of a year, not for the 150 kW it was designed at."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    class _Searched(RuntimeError):
        pass

    existing = []

    def searched(_problem, network, _settings):
        existing.append(network)
        raise _Searched

    monkeypatch.setattr(search, "run_retrofit_search", searched)

    with pytest.raises(_Searched):
        _problem([0.9, 0.1]).design.retrofit(_network(), max_modifications=0)

    (machine,) = existing[0].heat_pumps
    assert machine.electricity_cost == pytest.approx(91_300.0, rel=1e-12)
