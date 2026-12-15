"""A site network's emissions are its net imports and dumps, as its cost.

A site network is costed by its site utility balance: what it buys into
each level and rejects from it, net of steam it raises and reuses or lets
down (``site/levels.py:priced_by_site_balance``). ``utility_emissions``
counted every heater and cooler at its own factor, so steam raised on one
main and let down to another was charged twice (adoption plan row 11,
gap 17, decision 2).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application._problem.output.design_view import (
    HeatExchangerNetworkDesignView,
)
from OpenPinch.contracts.synthesis.site import (
    UtilityLevelBalance,
    UtilitySystemBalance,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

_FACTORS = {
    "Hot Utility.HPS": (0.25,),
    "Cold Utility.HPS": (0.1,),
    "Hot Utility.LPS": (0.2,),
    "Cold Utility.LPS": (0.1,),
}


def _row(level, **flows) -> UtilityLevelBalance:
    values = {
        "use": 0.0,
        "generation": 0.0,
        "imported": 0.0,
        "letdown_in": 0.0,
        "letdown_out": 0.0,
        "dump": 0.0,
    } | flows
    return UtilityLevelBalance(level=level, period_idx=0, cost=0.0, **values)


def _site_network(balance: UtilitySystemBalance) -> HeatExchangerNetwork:
    # The heater draws 150 kW of LPS; the cooler raises 100 kW of HPS.
    structure = HeatExchangerNetwork.from_structure(
        recovery=[],
        heaters=[("C1", "Hot Utility.LPS")],
        coolers=[("H1", "Cold Utility.HPS")],
    )
    duties = {"hot-utility:Hot Utility.LPS->C1": 150.0}
    duties["cold-utility:H1->Cold Utility.HPS"] = 100.0

    def loaded(exchanger):
        state = exchanger.period_states[0]
        duty = duties[exchanger.exchanger_id]
        return exchanger.model_copy(
            update={
                "period_states": (
                    state.model_copy(update={"duty": duty, "active": True}),
                )
            }
        )

    return structure.model_copy(
        update={
            "exchangers": tuple(loaded(e) for e in structure.exchangers),
            "source_metadata": structure.source_metadata
            | {"site_utility_balance": balance},
        }
    )


def test_a_site_networks_emissions_count_only_its_net_import():
    # HPS steam raised (100 kW) is let down to LPS, which imports the 50 kW
    # its heater still needs: 50 kW at 0.2 kg/kWh over 1000 h is 10 t/y.
    balance = UtilitySystemBalance(
        balances=(
            _row("HPS", generation=100.0, letdown_out=100.0),
            _row("LPS", use=150.0, letdown_in=100.0, imported=50.0),
        ),
        period_costs=(0.0,),
        operating_cost=0.0,
        hot_utility=(50.0,),
        cold_utility=(0.0,),
    )
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=_site_network(balance), ranked_networks=()),
        emission_factors=_FACTORS,
        annual_op_time=1000.0,
    )

    assert view.utility_emissions().value == pytest.approx(10.0)


def test_a_site_networks_dump_emits_at_its_cold_utilitys_factor():
    # LPS raises 100 kW and uses 30: the 70 kW surplus is dumped to the
    # LPS cold utility, at 0.1 kg/kWh over 1000 h: 7 t/y.
    balance = UtilitySystemBalance(
        balances=(_row("LPS", use=30.0, generation=100.0, dump=70.0),),
        period_costs=(0.0,),
        operating_cost=0.0,
        hot_utility=(0.0,),
        cold_utility=(70.0,),
    )
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=_site_network(balance), ranked_networks=()),
        emission_factors=_FACTORS,
        annual_op_time=1000.0,
    )

    assert view.utility_emissions().value == pytest.approx(7.0)


def test_a_level_of_a_clashing_name_emits_at_its_own_utilitys_factor():
    # A hot and a cold LPS that are not one main are the levels "LPS (hot)"
    # and "LPS (cold)" (``site/levels.py``): each is its own utility's.
    balance = UtilitySystemBalance(
        balances=(
            _row("LPS (hot)", use=50.0, imported=50.0),
            _row("LPS (cold)", generation=20.0, dump=20.0),
        ),
        period_costs=(0.0,),
        operating_cost=0.0,
        hot_utility=(50.0,),
        cold_utility=(20.0,),
    )
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=_site_network(balance), ranked_networks=()),
        emission_factors=_FACTORS,
        annual_op_time=1000.0,
    )

    assert view.utility_emissions().value == pytest.approx(50 * 0.2 + 20 * 0.1)


def test_a_utility_named_with_a_side_suffix_keeps_its_own_factor():
    # An unpaired hot utility named "Steam (hot)" is its own level of that
    # name: its import emits at its own factor, not at "Steam"'s missing one
    # (Codex review of #790).
    balance = UtilitySystemBalance(
        balances=(_row("Steam (hot)", use=50.0, imported=50.0),),
        period_costs=(0.0,),
        operating_cost=0.0,
        hot_utility=(50.0,),
        cold_utility=(0.0,),
    )
    view = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=_site_network(balance), ranked_networks=()),
        emission_factors={"Hot Utility.Steam (hot)": (0.3,)},
        annual_op_time=1000.0,
    )

    assert view.utility_emissions().value == pytest.approx(50 * 0.3)
