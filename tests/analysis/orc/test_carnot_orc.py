"""Carnot ORC targeting on the grand composite curve below the pinch."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.orc.carnot import (
    carnot_orc_design,
    carnot_orc_work,
    orc_temperature_window,
)
from OpenPinch.analysis.orc.costing import orc_costs, orc_machine_capital_costs
from OpenPinch.analysis.orc.inputs import OrcTargetInputs
from OpenPinch.analysis.orc.profile import OrcHeatSource, orc_heat_source_from_gcc
from OpenPinch.analysis.orc.search import (
    OrcTargetingError,
    evaluate_carnot_orc,
    optimise_carnot_orc,
)

# A GCC with 1000 kW of hot utility above a 150 degC pinch and 4000 kW of
# surplus below it, falling linearly to 20 degC.
T_GCC = np.array([250.0, 200.0, 150.0, 100.0, 20.0])
H_GCC = np.array([1000.0, 500.0, 0.0, 2000.0, 4000.0])


def _source() -> OrcHeatSource:
    source = orc_heat_source_from_gcc(T_GCC, H_GCC)
    assert source is not None
    return source


def _inputs(**overrides) -> OrcTargetInputs:
    values = {"max_multistart": 2, "maximum_iterations": 50, **overrides}
    return OrcTargetInputs(**values)


def test_heat_source_starts_at_the_pinch():
    source = _source()

    assert source.T_pinch == 150.0
    assert source.surplus == 4000.0
    assert source.heat_at(125.0) == pytest.approx(1000.0)


def test_capacity_respects_pockets_below_each_temperature():
    # A pocket: the cascade falls back to 500 kW at 60 degC.
    source = OrcHeatSource(
        T=np.array([150.0, 100.0, 60.0, 20.0]),
        H=np.array([0.0, 2000.0, 500.0, 3000.0]),
    )

    assert source.capacity(120.0) == pytest.approx(500.0)
    assert source.capacity(50.0) == pytest.approx(500.0 + (2500.0 / 40.0) * 10.0)
    assert source.capacity(150.0) == 0.0


def test_no_surplus_gives_no_heat_source():
    assert orc_heat_source_from_gcc(np.array([200.0, 100.0]), np.zeros(2)) is None


def test_carnot_work_is_a_fraction_of_the_carnot_limit():
    W = carnot_orc_work(np.array([127.0]), 27.0, np.array([1000.0]), 0.5)

    assert W[0] == pytest.approx(0.5 * (1.0 - 300.15 / 400.15) * 1000.0)


def test_window_runs_from_the_pinch_to_condenser_plus_lift():
    inputs = _inputs(T_cond=30.0, min_lift=10.0, dt_cont=5.0)

    T_hi, T_lo = orc_temperature_window(_source(), inputs)

    assert T_hi == 150.0
    assert T_lo == pytest.approx(45.0 + inputs.dt_phase_change)


def test_surplus_colder_than_the_condenser_has_no_window():
    inputs = _inputs(T_cond=140.0)

    assert orc_temperature_window(_source(), inputs) is None
    with pytest.raises(OrcTargetingError, match="too cold"):
        optimise_carnot_orc(_source(), inputs)


@pytest.mark.parametrize("n_stages", [1, 2, 3])
def test_designs_never_take_more_than_the_cascade_allows(n_stages):
    source = _source()
    inputs = _inputs(n_stages=n_stages)
    rng = np.random.default_rng(20260715)

    for _ in range(200):
        design = carnot_orc_design(rng.random(2 * n_stages), source, inputs)
        cumulative = np.cumsum(design.Q_in)
        for T_s, taken in zip(design.T_evap_shifted, cumulative, strict=True):
            assert taken <= source.capacity(T_s - inputs.dt_phase_change) + 1e-9
        assert list(design.T_evap_shifted) == sorted(
            design.T_evap_shifted, reverse=True
        )
        assert all(w >= 0.0 for w in design.W_net)
        assert design.Q_out_total == pytest.approx(
            design.Q_in_total - design.W_net_total
        )


def test_a_stage_beside_a_condensing_stream_takes_only_the_heat_above_it():
    # Review of 0.13.0 (V-08): 1,000 kW condenses at 95 degC with 5 kW of
    # surplus above it. The stage's 0.01 K step from 95.0035 lies 65 % over
    # the vapour's level, where 5 kW is all there is, so 5 / 0.35 = 14.3 kW;
    # its cold end alone let it take 505 kW, and hot utility paid for them.
    source = OrcHeatSource(
        T=np.array([155.0, 95.0, 94.99, 80.0, 35.0]),
        H=np.array([0.0, 5.0, 1005.0, 1005.0, 505.0]),
    )
    inputs = _inputs()
    T_hi, T_lo = orc_temperature_window(source, inputs)
    x = np.array([(T_hi - 95.0035) / (T_hi - T_lo), 1.0])

    design = carnot_orc_design(x, source, inputs)

    assert design.Q_in_total == pytest.approx(5.0 / 0.35, rel=1e-3)


def test_a_unit_evaporates_below_its_heat_by_the_approach():
    # A unit at 120 degC on the shifted scale, with 5 K of approach and a
    # 0.01 K phase change, evaporates at 114.99 degC. Above a 30 degC
    # condenser half the Carnot limit is 0.5 x (1 - 303.15 / 388.14) =
    # 0.10948 of its heat; at 119.99 degC it would be 0.11445.
    source, inputs = _source(), _inputs(dt_cont=5.0)
    T_hi, T_lo = orc_temperature_window(source, inputs)

    design = carnot_orc_design(
        np.array([(T_hi - 120.0) / (T_hi - T_lo), 1.0]), source, inputs
    )

    assert design.T_evap == pytest.approx((114.99,))
    assert design.W_net_total / design.Q_in_total == pytest.approx(0.10948, abs=1e-5)


def test_load_fraction_caps_the_heat_taken():
    source = _source()
    inputs = _inputs(load_fraction=0.25, n_stages=2)

    design = carnot_orc_design(np.array([0.9, 0.9, 1.0, 1.0]), source, inputs)

    assert design.Q_in_total <= 0.25 * source.surplus + 1e-9


@pytest.mark.parametrize("shared", [False, True])
def test_load_fraction_is_a_share_of_the_whole_surplus(shared):
    # Review of 0.13.0 (C-18): of 4,600 kW of surplus 2,600 are hot enough.
    # Half the surplus is 2,300 kW, as in the simulated ORC; the Carnot ORC
    # took half of what is hot enough, 1,300 kW.
    from OpenPinch.analysis.orc.shared import SharedOrcPeriod, shared_carnot_orc

    source = OrcHeatSource(
        T=np.array([215.0, 55.0, 35.0, 28.0]),
        H=np.array([0.0, 2600.0, 2600.0, 4600.0]),
    )
    inputs = _inputs(load_fraction=0.5)
    x = np.array([1.0, 1.0])

    if shared:
        periods = (SharedOrcPeriod("year", 1.0, source),)
        design = shared_carnot_orc(x, periods, inputs)[0]
    else:
        design = carnot_orc_design(x, source, inputs)

    assert design.Q_in_total == pytest.approx(2300.0)


def test_capital_follows_the_power_law_and_skips_empty_units():
    inputs = _inputs()

    costs = orc_machine_capital_costs(np.array([1000.0, 0.0]), inputs)

    assert costs[0] == pytest.approx(1.3 * 2.3e6)
    assert costs[1] == 0.0


def test_cost_change_credits_power_and_charges_net_cooling():
    inputs = _inputs()

    costs = orc_costs(W_net=np.array([100.0]), Q_in=1000.0, Q_out=900.0, inputs=inputs)

    assert costs.power_value == pytest.approx(100.0 * 100.0 * 8300.0 / 1000.0)
    assert costs.cooling_cost_change == pytest.approx(-100.0 * 2.5 * 8300.0 / 1000.0)
    assert costs.total_annualized_cost_change == pytest.approx(
        costs.annualized_capital_cost - costs.power_value + costs.cooling_cost_change
    )


def test_search_finds_a_paying_design_no_worse_than_its_starts():
    source = _source()
    inputs = _inputs(n_stages=2)

    result = optimise_carnot_orc(source, inputs)

    assert result.costs.total_annualized_cost_change < 0.0
    assert result.design.W_net_total > 0.0
    for start in ((0.5, 0.5, 1.0, 1.0), (0.25, 0.5, 1.0, 1.0)):
        _, start_costs = evaluate_carnot_orc(np.array(start), source, inputs)
        assert (
            result.costs.total_annualized_cost_change
            <= start_costs.total_annualized_cost_change + 1e-6
        )


def test_more_units_never_cost_more():
    # A second unit can always take no heat, so it never has to cost more.
    source = _source()

    one = optimise_carnot_orc(source, _inputs(n_stages=1))
    two = optimise_carnot_orc(source, _inputs(n_stages=2))

    slack = 0.01 * abs(one.costs.total_annualized_cost_change)
    assert (
        two.costs.total_annualized_cost_change
        <= one.costs.total_annualized_cost_change + slack
    )


def test_unaffordable_capital_means_no_beneficial_orc():
    inputs = _inputs(equipment_cost=1e12)

    with pytest.raises(OrcTargetingError, match="No beneficial ORC"):
        optimise_carnot_orc(_source(), inputs)


def test_residual_gcc_loses_each_units_heat_below_its_evaporator():
    from OpenPinch.analysis.orc.carnot import OrcDesign
    from OpenPinch.analysis.orc.service import orc_residual_gcc

    design = OrcDesign(
        T_evap_shifted=(120.0, 80.0),
        T_evap=(115.0, 75.0),
        T_cond=30.0,
        Q_in=(500.0, 300.0),
        W_net=(50.0, 20.0),
    )

    T, H = orc_residual_gcc(T_GCC, H_GCC, design, dt_phase_change=0.01)

    def at(t):
        return float(np.interp(t, T[::-1], H[::-1]))

    assert at(250.0) == pytest.approx(1000.0)
    # 130 degC is above the hotter unit, so the cascade there is unchanged.
    assert at(130.0) == pytest.approx(800.0)
    assert at(110.0) == pytest.approx(1600.0 - 500.0)
    assert at(100.0) == pytest.approx(2000.0 - 500.0)
    assert at(20.0) == pytest.approx(4000.0 - 800.0)
    assert np.all(np.diff(T) <= 0.0)


def test_sloped_sink_capacity_is_set_by_its_tightest_temperature():
    source = _source()
    # A sink taking half its heat from 140 to 100 degC and half from 100 to
    # 60 degC. The cascade has 400 kW at 140, 2000 at 100 and 3000 at 60.
    T_profile = np.array([140.0, 100.0, 60.0])
    share = np.array([0.0, 0.5, 1.0])

    duty = source.max_sink_duty(T_profile, share)

    # At 100 degC half the duty must fit in 2000 kW; at 60 all of it in 3000.
    assert duty == pytest.approx(min(2000.0 / 0.5, 3000.0))


def test_sloped_sink_capacity_accounts_for_units_already_placed():
    source = _source()
    step = (np.array([120.0, 119.99]), np.array([0.0, 1.0]), 500.0)

    duty = source.max_sink_duty(
        np.array([100.0, 99.99]), np.array([0.0, 1.0]), taken=(step,)
    )

    assert duty == pytest.approx(source.heat_at(99.99) - 500.0, rel=1e-6)


def test_a_sink_above_the_pinch_gets_nothing():
    source = _source()

    assert source.max_sink_duty(np.array([160.0, 100.0]), np.array([0.0, 1.0])) == 0.0


def test_a_shared_design_runs_one_machine_in_every_period():
    # Review finding 74 (G-UTIL-16): a multiperiod ORC was a separate
    # machine per period, each costed as if it ran all year. A shared design
    # (the user's choice, 2026-12-07) places each unit at one evaporating
    # temperature for every period, sizes it to its peak duty, and costs the
    # year as the periods' weighted operation of that one machine.
    from OpenPinch.analysis.orc.shared import SharedOrcPeriod, shared_carnot_orc

    full = orc_heat_source_from_gcc(T_GCC, H_GCC)
    half = orc_heat_source_from_gcc(T_GCC, H_GCC / 2.0)
    periods = (
        SharedOrcPeriod(period_id="peak", share=0.25, source=full),
        SharedOrcPeriod(period_id="turndown", share=0.75, source=half),
    )
    inputs = _inputs(n_stages=2)

    installed, operation, costs = shared_carnot_orc(
        np.array([0.5, 0.5, 1.0, 1.0]), periods, inputs
    )

    peak, turndown = operation["peak"], operation["turndown"]
    assert peak.T_evap == turndown.T_evap == installed.T_evap
    assert installed.Q_in == pytest.approx(
        tuple(max(a, b) for a, b in zip(peak.Q_in, turndown.Q_in, strict=True))
    )
    assert turndown.Q_in_total == pytest.approx(0.5 * peak.Q_in_total)
    capital = orc_machine_capital_costs(np.asarray(installed.W_net), inputs)
    assert costs.capital_cost == pytest.approx(capital.sum())
    power = 0.25 * peak.W_net_total + 0.75 * turndown.W_net_total
    assert costs.power_value == pytest.approx(power * inputs.power_value)


def test_a_shared_design_prices_each_periods_cooling_at_its_own_rate():
    # Codex review of #821: with cooling at the case's price (review finding
    # 22), periods can price cooling differently; the year priced every
    # period at the requested period's rate.
    from OpenPinch.analysis.orc.shared import SharedOrcPeriod, shared_carnot_orc

    full = orc_heat_source_from_gcc(T_GCC, H_GCC)
    half = orc_heat_source_from_gcc(T_GCC, H_GCC / 2.0)
    periods = (
        SharedOrcPeriod("peak", 0.25, full, cooling_value=40.0),
        SharedOrcPeriod("turndown", 0.75, half, cooling_value=10.0),
    )
    inputs = _inputs(n_stages=2, cooling_price=99.0)

    _installed, operation, costs = shared_carnot_orc(
        np.array([0.5, 0.5, 1.0, 1.0]), periods, inputs
    )

    def net(design):
        return design.Q_out_total - design.Q_in_total

    expected = 0.25 * net(operation["peak"]) * 40.0
    expected += 0.75 * net(operation["turndown"]) * 10.0
    assert costs.cooling_cost_change == pytest.approx(expected, rel=1e-12)


def test_a_shared_design_values_the_cooling_it_relieves_at_its_own_rate():
    # J4 (review of the joined 0.13.1): a main that takes the process heat at
    # 10 $/kW/y, while the ORC's heat goes to a cooler at 40 $/kW/y.
    from OpenPinch.analysis.orc.shared import SharedOrcPeriod, shared_carnot_orc

    source = orc_heat_source_from_gcc(T_GCC, H_GCC)
    periods = (
        SharedOrcPeriod("a", 1.0, source, cooling_value=40.0, relieved_value=10.0),
    )

    _installed, operation, costs = shared_carnot_orc(
        np.array([0.5, 0.5, 1.0, 1.0]), periods, _inputs(n_stages=2)
    )

    expected = operation["a"].Q_out_total * 40.0 - operation["a"].Q_in_total * 10.0
    assert costs.cooling_cost_change == pytest.approx(expected, rel=1e-12)


def test_the_shared_search_finds_a_paying_machine_for_the_year():
    from OpenPinch.analysis.orc.search import initial_points
    from OpenPinch.analysis.orc.shared import (
        SharedOrcPeriod,
        optimise_shared_carnot_orc,
        shared_carnot_orc,
    )

    periods = (
        SharedOrcPeriod("peak", 0.25, orc_heat_source_from_gcc(T_GCC, H_GCC)),
        SharedOrcPeriod("turndown", 0.75, orc_heat_source_from_gcc(T_GCC, H_GCC / 2.0)),
    )
    inputs = _inputs(n_stages=2)

    result = optimise_shared_carnot_orc(periods, inputs)

    starts = [
        shared_carnot_orc(np.array(x), periods, inputs)[2] for x in initial_points(2)
    ]
    assert result.costs.total_annualized_cost_change < 0.0
    assert result.costs.total_annualized_cost_change <= min(
        cost.total_annualized_cost_change for cost in starts
    )
    assert set(result.operation) == {"peak", "turndown"}
    assert result.operation["turndown"].T_evap == result.design.T_evap


def test_a_shared_unit_above_a_periods_pinch_takes_nothing_there():
    # Codex review of #689: a unit at 105 C (shifted) above a period's 100 C
    # pinch, with its evaporator's cold end at 95 C, was offered 50 kW there,
    # although its profile takes heat at the pinch, where none is free.
    from OpenPinch.analysis.orc.shared import SharedOrcPeriod, shared_carnot_orc

    periods = (
        SharedOrcPeriod("warm", 0.5, orc_heat_source_from_gcc(T_GCC, H_GCC)),
        SharedOrcPeriod(
            "cold",
            0.5,
            OrcHeatSource(
                T=np.array([100.0, 90.0, 50.0]), H=np.array([0.0, 100.0, 500.0])
            ),
        ),
    )
    inputs = _inputs(n_stages=1, dt_phase_change=10.0, T_cond=20.0)

    for t in np.linspace(0.0, 1.0, 41):
        decoded = shared_carnot_orc(np.array([t, 1.0]), periods, inputs)
        if decoded is None:
            continue
        _installed, operation, _costs = decoded
        cold = operation["cold"]
        if cold.T_evap_shifted[0] > 100.0:
            assert cold.Q_in_total == 0.0
