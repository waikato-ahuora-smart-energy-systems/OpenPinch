"""A two-period retrofit takes in a vapour compression heat pump.

H1 70 to 35 degC (1500 kW) on a cooler and C1 75 to 95 degC on steam at
90 $/MWh, 1200 kW in the base and 1500 kW in the peak, electricity at
50 $/MWh, water and ammonia. The as-piped target is a fixed machine, not
a search: which machine a budget-limited search finds can differ between
macOS and CI's Linux, and once differed between two runs on macOS (at a
5 K minimum stage lift and 600 evaluations one served 1125 kW of the
peak, the next 127 kW). Its condenser delivers 900 kW in the base and
1125 kW in the peak, the machine the search at the default 2000
evaluations finds on macOS on every run since the shared machine's
periods start at each other's duties (899.7 and 1125.0 kW at a COP of
4.33, netting about 595,000 $/y, 61 s, 2026-12-24); the retrofit's own
solve runs as it is (a few seconds).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows import heat_pump_retrofit
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.stream_segment import StreamSegment
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    solvers_available,
)
from tests.analysis.heat_exchanger_networks.low_temperature_retrofit_case import (
    _stream,
    _utility,
)


def _two_periods() -> PinchProblem:
    heated = _stream("C1", 75.0, 95.0, 1200.0)
    heated["heat_flow"] = {"values": [1200.0, 1500.0], "unit": "kW"}
    return PinchProblem(
        source={
            "streams": [_stream("H1", 70.0, 35.0, 1500.0), heated],
            "utilities": [
                # Steam dear enough that the machine pays: at 60 $/MWh it did
                # only while heat rejected to air was free (charged at the
                # cooling water price since 2026-11-27, review finding 20).
                _utility("HU", "Hot", 180.0, 179.0, 90.0),
                _utility("CU", "Cold", 20.0, 25.0, 5.0),
            ],
            "options": {
                "COSTING_HPR_ELE_PRICE": 50.0,
                "COSTING_ANNUAL_OP_TIME": 8000.0,
                "HPR_REFRIGERANTS": ["water", "ammonia"],
                "PROBLEM_PERIOD_IDS": ["base", "peak"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
            },
        },
        project_name="vapour compression periods",
    )


def _existing() -> HeatExchangerNetwork:
    structure = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=["C1"], coolers=["H1"], hot_utility="HU", cold_utility="CU"
    )
    return structure.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"area": 300.0}) for e in structure.exchangers
            )
        }
    )


def _period(condenser: float, evaporator: float, work: float, internal: float):
    """One period's output of the machine: a condenser over C1 that
    desuperheats from 147 degC, condenses at 97 degC and subcools to
    83 degC, an evaporator at 43 degC under H1, its work (kW) and the
    internal capital the period needs ($)."""
    profile = ((147.0, 97.0, 0.21), (97.0, 96.99, 0.71), (96.99, 83.0, 0.08))
    segments = [
        StreamSegment(
            name=f"S{n + 1}",
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=share * condenser,
        )
        for n, (supply, target, share) in enumerate(profile)
    ]
    return {
        "hpr_hot_streams": StreamCollection(
            [Stream(name="Condenser", segments=segments)]
        ),
        "hpr_cold_streams": StreamCollection(
            [
                Stream(
                    name="Evaporator",
                    supply_temperature=43.0,
                    target_temperature=43.01,
                    heat_flow=evaporator,
                )
            ]
        ),
        "w_net": work,
        "Q_amb_hot": 0.0,
        "hpr_machine_internal_capital_costs": (internal,),
    }


def _machine(problem, network, **arguments):
    """The as-piped vapour compression target, the same on every platform."""
    assert arguments.get("cycle") == "vapour_compression"
    base = _period(900.0, 700.0, 200.0, 335_000.0)
    peak = _period(1125.0, 850.0, 275.0, 514_000.0)
    return SimpleNamespace(
        hpr_hot_streams=base["hpr_hot_streams"],
        hpr_cold_streams=base["hpr_cold_streams"],
        amb_streams=StreamCollection(),
        w_net=200.0,
        cop_h=4.5,
        hpr_machine_internal_capital_costs=(335_000.0,),
        period_outputs={"base": base, "peak": peak},
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not solvers_available(), reason="needs ipopt")
def test_a_two_period_retrofit_takes_in_a_vapour_compression_heat_pump(monkeypatch):
    monkeypatch.setattr(heat_pump_retrofit, "as_piped_heat_pump", _machine)

    result = _two_periods().design.retrofit(
        _existing(),
        heat_pump_cycle="vapour_compression",
        max_modifications=1,
        new_unit_cost=0.0,
        heat_pump_sizes=[0.75],
    )

    best = result.frontier[-1]
    assert [h.cycle for h in best.network.heat_pumps] == ["vapour_compression"]
    assert best.net_annual_benefit > 0.0
    condensers = [
        e for e in best.network.exchangers if e.exchanger_id.startswith("new:HP:Cond")
    ]
    # Summed over the condenser's exchangers: how the network splits it is
    # the design's to choose.
    base, peak = (sum(e.period_states[n].duty for e in condensers) for n in range(2))
    assert base == pytest.approx(900.0, rel=1e-3)
    assert peak == pytest.approx(1125.0, rel=1e-3)
