"""The site balance of fixed loads needs no synthesis solver.

A site design that falls back to its joined process networks prices them
with this balance, a small linear programme, solved with SciPy so that it
needs no synthesis solver.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.site.levels import (
    SiteUtilitySystem,
    priced_by_site_balance,
)
from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
    balance_of_loads,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisSolverError,
)
from OpenPinch.contracts.synthesis.site import SiteUtilityLevel, SiteUtilityLevels
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState


def _levels() -> SiteUtilityLevels:
    """A boiler (VHPS), one steam main (LPS) and cooling water (CW)."""
    return SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="VHPS",
                kind="hot",
                t_high=(250.1,),
                t_low=(250.0,),
                import_price=(40.0,),
            ),
            SiteUtilityLevel(
                name="LPS",
                kind="both",
                t_high=(150.1,),
                t_low=(150.0,),
                import_price=(30.0,),
                dump_price=(30.0,),
            ),
            SiteUtilityLevel(
                name="CW",
                kind="cold",
                t_high=(25.0,),
                t_low=(20.0,),
                dump_price=(5.0,),
            ),
        )
    )


def test_the_balance_of_fixed_loads_is_solved_without_a_synthesis_solver(monkeypatch):
    def no_solver(*arguments, **options):
        raise MissingSynthesisSolverError("highs is not installed")

    monkeypatch.setattr(backend, "solve_pyomo_model", no_solver)

    balance = balance_of_loads(_levels(), {"LPS": (10.0,)}, {"LPS": (25.0,)})

    # The 15 kW surplus goes down to cooling water at 5 $, not out at 30 $.
    assert balance.level("LPS").letdown_out == pytest.approx(15.0, abs=1e-7)
    assert balance.level("CW").dump == pytest.approx(15.0, abs=1e-7)
    assert balance.operating_cost == pytest.approx(75.0, abs=1e-5)


def test_a_level_gives_out_no_more_than_its_limit():
    """River water at 1 $/MWh takes 100 kW, tower water at 5 the other 300:
    0.1 + 1.5 $/h (finding V-71 of the 2026-12-25 review)."""

    def water(name, high, low, price, limit=None):
        return SiteUtilityLevel(
            name=name,
            kind="cold",
            t_high=(high,),
            t_low=(low,),
            dump_price=(price,),
            dump_capacity=limit,
        )

    levels = SiteUtilityLevels(
        levels=(
            water("Tower", 30.0, 25.0, 5.0),
            water("River", 20.0, 15.0, 1.0, limit=(100.0,)),
        )
    )

    balance = balance_of_loads(levels, {}, {"River": (100.0,), "Tower": (300.0,)})

    assert balance.level("River").dump == pytest.approx(100.0, abs=1e-6)
    assert balance.level("Tower").dump == pytest.approx(300.0, abs=1e-6)
    assert balance.operating_cost == pytest.approx(1600.0, abs=1e-5)


def test_loads_no_level_can_take_name_the_limits_in_their_way():
    levels = SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="River",
                kind="cold",
                t_high=(20.0,),
                t_low=(15.0,),
                dump_price=(1.0,),
                dump_capacity=(100.0,),
            ),
        )
    )

    with pytest.raises(ValueError, match=r"River gives out at most 100\.00 kW"):
        balance_of_loads(levels, {}, {"River": (400.0,)})


def _river(limit: float) -> SiteUtilityLevels:
    river = SiteUtilityLevel(
        name="River",
        kind="cold",
        t_high=(20.0,),
        t_low=(15.0,),
        dump_price=(1.0,),
        dump_capacity=(limit,),
    )
    return SiteUtilityLevels(levels=(river,))


def _solved_model_priced(duty: float, limit: float):
    """The balance of a site model solved with ``duty`` kW on the river."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities import (
        SiteUtilities,
        priced_site_balance,
    )
    from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
        SiteBalancePeriod,
    )

    solved = SimpleNamespace(
        site_utilities=SiteUtilities(
            levels=_river(limit), hot_levels=(), cold_levels=(0,)
        ),
        _site_balance_blocks={
            0: SiteBalancePeriod(
                period_idx=0,
                use=(0.0,),
                generation=(duty,),
                imports={},
                dumps={0: min(duty, limit)},
                flows={},
                hot_cost=0.0,
                cold_cost=min(duty, limit),
            )
        },
    )
    return priced_site_balance(solved)


def _joined_network_priced(duty: float, limit: float) -> HeatExchangerNetwork:
    """A joined network whose cooler puts ``duty`` kW on the river, priced."""
    network = HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="cooler",
                kind=HeatExchangerKind.COLD_UTILITY,
                source_stream="A.H1",
                sink_stream="Cold Utility.River",
                source_stream_role=StreamID.Process,
                sink_stream_role=StreamID.Utility,
                period_states=(
                    HeatExchangerPeriodState(period_id="0", period_idx=0, duty=duty),
                ),
            ),
        ),
        run_id="site-seed",
        method="site_pinch_design",
        capital_cost=1000.0,
    )
    return priced_by_site_balance(
        network,
        SiteUtilitySystem(
            levels=_river(limit),
            hot_utilities=(),
            cold_utilities=(("Cold Utility.River", "River"),),
        ),
    )


def test_a_dump_a_solver_tolerance_over_its_limit_is_priced():
    balance = _solved_model_priced(10.000001, 10.0)

    assert balance.level("River").dump == pytest.approx(10.0, rel=1e-5)


def test_a_joined_network_a_solver_tolerance_over_a_limit_is_priced():
    """The coolers put 100.00001 kW on a river that takes 100, and no level is
    colder. A design model allows that much (review finding limits-1)."""
    priced = _joined_network_priced(100.00001, 100.0)

    assert priced.utility_cost == pytest.approx(100.0, rel=1e-5)


@pytest.mark.parametrize("priced", [_solved_model_priced, _joined_network_priced])
def test_the_error_of_a_load_over_a_limit_quotes_the_limit_as_given(priced):
    """It read 600.01 kW, the limit with the solver tolerance on it (review
    finding limits-rating-warn-5)."""
    with pytest.raises(ValueError, match=r"River gives out at most 600\.00 kW"):
        priced(850.0, 600.0)


def test_oil_that_ends_colder_than_the_steam_is_not_let_down_to_it():
    """Hot oil at 10 $/MWh cools from 250 to 150 degC, steam at 40 $/MWh
    condenses at 200. The oil starts hotter but ends colder, so it cannot
    raise the steam's 100 kW: 4,000 $ per 1,000 h, not 1,000."""
    levels = SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="Hot oil",
                kind="hot",
                t_high=(250.0,),
                t_low=(150.0,),
                import_price=(10.0,),
            ),
            SiteUtilityLevel(
                name="MPS",
                kind="hot",
                t_high=(200.0,),
                t_low=(199.0,),
                import_price=(40.0,),
            ),
        )
    )

    balance = balance_of_loads(levels, {"MPS": (100.0,)}, {})

    assert balance.level("MPS").letdown_in == pytest.approx(0.0, abs=1e-7)
    assert balance.level("MPS").imported == pytest.approx(100.0, abs=1e-7)
    assert balance.operating_cost == pytest.approx(4_000.0, abs=1e-5)


def _credited_main() -> SiteUtilityLevels:
    """A main whose steam is bought at 40 $/MWh and sold at 200."""
    return SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="LPS",
                kind="both",
                t_high=(150.1,),
                t_low=(150.0,),
                import_price=(40.0,),
                dump_price=(-200.0,),
            ),
        )
    )


def test_a_main_earns_its_credit_on_its_net_export_only():
    # 10 kW used and 10 kW raised on one main export nothing: the credit is
    # earned net per level (user, 2026-12-08). Bounded by the steam raised
    # alone, the balance bought 10 kW to sell its own 10 kW for 160 $/MWh
    # (Codex review of #708).
    balance = balance_of_loads(_credited_main(), {"LPS": (10.0,)}, {"LPS": (10.0,)})

    assert balance.level("LPS").dump == pytest.approx(0.0, abs=1e-7)
    assert balance.level("LPS").imported == pytest.approx(0.0, abs=1e-7)
    assert balance.operating_cost == pytest.approx(0.0, abs=1e-5)


def test_a_site_model_reports_the_cheapest_net_balance_of_its_loads():
    # The site model's own balance bounds a credited dump by the steam
    # raised (its loads are variables there); the network reports the
    # cheapest balance of its solved loads, which nets each level.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities import (
        SiteUtilities,
        priced_site_balance,
    )
    from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
        SiteBalancePeriod,
    )

    solved = SimpleNamespace(
        site_utilities=SiteUtilities(
            levels=_credited_main(), hot_levels=(0,), cold_levels=(0,)
        ),
        _site_balance_blocks={
            0: SiteBalancePeriod(
                period_idx=0,
                use=(10.0,),
                generation=(10.0,),
                imports={0: 10.0},
                dumps={0: 10.0},
                flows={},
                hot_cost=400.0,
                cold_cost=-2000.0,
            )
        },
    )

    balance = priced_site_balance(solved)

    assert balance.level("LPS").dump == pytest.approx(0.0, abs=1e-7)
    assert balance.operating_cost == pytest.approx(0.0, abs=1e-5)


def test_a_load_a_solver_tolerance_over_a_capped_import_is_still_priced():
    # balance_misses accepts a level that closes to within 1e-5 of its
    # flows; pricing the solved loads must too, or a valid network is
    # dropped (Codex review of #708).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities import (
        SiteUtilities,
        priced_site_balance,
    )
    from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
        SiteBalancePeriod,
    )

    levels = SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="HPS",
                kind="hot",
                t_high=(250.1,),
                t_low=(250.0,),
                import_price=(40.0,),
                import_capacity=(10.0,),
            ),
        )
    )
    solved = SimpleNamespace(
        site_utilities=SiteUtilities(levels=levels, hot_levels=(0,), cold_levels=()),
        _site_balance_blocks={
            0: SiteBalancePeriod(
                period_idx=0,
                use=(10.000001,),
                generation=(0.0,),
                imports={0: 10.0},
                dumps={},
                flows={},
                hot_cost=400.0,
                cold_cost=0.0,
            )
        },
    )

    balance = priced_site_balance(solved)

    assert balance.level("HPS").imported == pytest.approx(10.0, rel=1e-5)


def test_a_period_without_an_import_cap_keeps_none():
    # A utility capped in one period and not another has None for the
    # uncapped one (site/levels.py:utility_capacities); widening treated
    # it as a number and raised TypeError (Codex review of #708).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities import (
        SiteUtilities,
        priced_site_balance,
    )
    from OpenPinch.analysis.heat_exchanger_networks.site.utility_system import (
        SiteBalancePeriod,
    )

    levels = SiteUtilityLevels(
        levels=(
            SiteUtilityLevel(
                name="HPS",
                kind="hot",
                t_high=(250.1, 250.1),
                t_low=(250.0, 250.0),
                import_price=(40.0, 40.0),
                import_capacity=(10.0, None),
            ),
        ),
        period_weights=(1.0, 1.0),
    )
    solved = SimpleNamespace(
        site_utilities=SiteUtilities(levels=levels, hot_levels=(0,), cold_levels=()),
        _site_balance_blocks={
            n: SiteBalancePeriod(
                period_idx=n,
                use=(duty,),
                generation=(0.0,),
                imports={0: duty},
                dumps={},
                flows={},
                hot_cost=40.0 * duty,
                cold_cost=0.0,
            )
            for n, duty in enumerate((10.0, 50.0))
        },
    )

    balance = priced_site_balance(solved)

    assert balance.operating_cost == pytest.approx(40.0 * 30.0, rel=1e-9)


def test_a_site_network_reports_its_balance_as_its_utility_cost():
    # The repriced balance reached only the site metrics; the network's
    # utility and total cost kept the model's, which a ranking table shows
    # (Codex review of #708).
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.site_utilities import (
        with_site_cost,
    )
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    model_priced = HeatExchangerNetwork(
        utility_cost=-1_600.0, capital_cost=100.0, total_annual_cost=-1_500.0
    )
    balance = balance_of_loads(_credited_main(), {"LPS": (10.0,)}, {"LPS": (10.0,)})

    network = with_site_cost(model_priced, balance)

    assert network.utility_cost == pytest.approx(0.0, abs=1e-5)
    assert network.total_annual_cost == pytest.approx(100.0, abs=1e-5)
    assert network.summary_metrics["site_total_annual_cost"] == pytest.approx(
        100.0, abs=1e-5
    )
