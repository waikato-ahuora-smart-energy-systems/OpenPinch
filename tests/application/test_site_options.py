"""Site design options: the letdown price and options a given-levels design
ignores.

``HENS_SITE_LETDOWN_PRICE`` ($/MWh, default 0) prices heat the site utility
balance lets down from one level to a colder one. A ``levels="given"``
design uses the case's utilities in one design, so it ignores
``level_counts``, ``placement`` and ``HENS_SITE_TIME_LIMIT``, and warns when
any is set.
"""

from __future__ import annotations

import pytest

from OpenPinch.domain.configuration_fields import USER_CONFIG_FIELD_SPECS
from tests.application.test_site_heat_exchanger_network import (
    _site,
    _solvers_available,
)
from tests.support.search import GREEDY_EVOLUTION


def _level_held(view):
    """The ranked network that holds Heating on LPS, its site cost and the
    heat it lets down (kW)."""
    for outcome in view.result.ranked_networks:
        network = outcome.network
        balance = network.source_metadata["site_utility_balance"]
        if balance.level("LPS").use > 1.0:
            letdown = sum(row.letdown_out for row in balance.balances)
            return network.summary_metrics["site_total_annual_cost"], letdown
    raise AssertionError("no level-held network")


def _design(options):
    return _site().design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION | options
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_letdown_price_raises_the_site_cost_of_a_network_that_lets_down():
    """The level-held network holds Heating's 40 kW on LPS and Cooling's
    40 kW on LPG: the site buys HPS (40 $/MWh) and lets it down to LPS (60).
    Only net cooling is charged, so LPG dumped costs the cooling water price,
    as letting it down to cooling water does. At 10 $/MWh the HPS letdown
    still pays and LPG is dumped instead, so the 40 kW let down costs
    40 * 10 * 8300 / 1000 $/y more. A price of 0 is the default."""
    default = _design({})
    free = _design({"HENS_SITE_LETDOWN_PRICE": 0.0})
    priced = _design({"HENS_SITE_LETDOWN_PRICE": 10.0})

    cost, letdown = _level_held(default)
    assert letdown >= 40.0 - 1e-4
    assert _level_held(free)[0] == pytest.approx(cost, rel=1e-9)
    assert free.selected_network.summary_metrics[
        "site_total_annual_cost"
    ] == pytest.approx(
        default.selected_network.summary_metrics["site_total_annual_cost"], rel=1e-9
    )
    assert _level_held(priced)[0] == pytest.approx(
        cost + 40.0 * 10.0 * 8300.0 / 1000.0, rel=1e-6
    )


def test_the_letdown_price_is_a_configuration_key():
    spec = USER_CONFIG_FIELD_SPECS["HENS_SITE_LETDOWN_PRICE"]

    assert spec.default == 0.0
    assert spec.config_path == ("hens", "site_letdown_price")
    with pytest.raises(ValueError, match="HENS_SITE_LETDOWN_PRICE"):
        _site().design.total_site_heat_exchanger_network(
            options={"HENS_SITE_LETDOWN_PRICE": -1.0}
        )


@pytest.fixture
def given_design(monkeypatch):
    """Stub the given-levels design; record that it ran."""
    from OpenPinch.application._problem.accessors import design

    calls = []
    monkeypatch.setattr(
        design.DesignAccessor,
        "_site_design",
        lambda self, **kwargs: calls.append(kwargs) or "designed",
    )
    return calls


@pytest.mark.parametrize(
    ("arguments", "ignored"),
    [
        ({"level_counts": [2, 3]}, "level_counts"),
        ({"placement": {"evaluation_limit": 10}}, "placement"),
    ],
)
def test_a_given_levels_design_warns_of_options_it_ignores(
    given_design, arguments, ignored
):
    with pytest.warns(UserWarning, match=ignored):
        result = _site().design.total_site_heat_exchanger_network(
            levels="given", **arguments
        )

    assert result == "designed"
    assert len(given_design) == 1


def test_a_given_levels_design_runs_its_evolutions_to_the_time_limit(
    monkeypatch, recwarn
):
    # HENS_SITE_TIME_LIMIT was ignored, with a warning, by a given-levels
    # design, which had no limit at all (review finding 49).
    import time

    from OpenPinch.analysis.heat_exchanger_networks.execution import executor
    from OpenPinch.application._problem.accessors import design

    seen = []
    monkeypatch.setattr(
        design.DesignAccessor,
        "_site_design",
        lambda self, **kwargs: seen.append(executor._EVOLUTION_DEADLINE.get()),
    )
    start = time.time()

    _site().design.total_site_heat_exchanger_network(
        levels="given", options={"HENS_SITE_TIME_LIMIT": 60.0}
    )

    (deadline,) = seen
    assert start + 60.0 <= deadline <= time.time() + 60.0
    assert not [w for w in recwarn if "HENS_SITE_TIME_LIMIT" in str(w.message)]


def test_a_site_heat_pump_design_runs_within_one_deadline(monkeypatch):
    # With a heat pump the call designed each variant through a fresh call,
    # each starting its own clock (raised by the review of #599).
    import time

    from OpenPinch.analysis.heat_exchanger_networks.execution import executor
    from OpenPinch.application.workflows import heat_pump_design

    seen = []
    monkeypatch.setattr(
        heat_pump_design,
        "design_with_heat_pump",
        lambda *args, **kwargs: seen.append(executor._EVOLUTION_DEADLINE.get()),
    )
    start = time.time()

    _site().design.total_site_heat_exchanger_network(
        heat_pump="carnot", options={"HENS_SITE_TIME_LIMIT": 60.0}
    )

    (deadline,) = seen
    assert start + 60.0 <= deadline <= time.time() + 60.0


def test_a_site_design_within_an_earlier_deadline_keeps_it(monkeypatch):
    # A heat pump design's variants are site designs called within the
    # outer one: each kept its own full limit (raised by the review of #599).
    import time

    from OpenPinch.analysis.heat_exchanger_networks.execution import executor
    from OpenPinch.application._problem.accessors import design

    seen = []
    monkeypatch.setattr(
        design.DesignAccessor,
        "_site_design",
        lambda self, **kwargs: seen.append(executor._EVOLUTION_DEADLINE.get()),
    )
    earlier = time.time() + 5.0

    with executor.evolution_deadline(earlier):
        _site().design.total_site_heat_exchanger_network(
            levels="given", options={"HENS_SITE_TIME_LIMIT": 60.0}
        )

    assert seen == [earlier]


def test_no_heat_pump_variant_starts_past_the_deadline(monkeypatch):
    # The shared deadline stopped evolution steps, but every remaining heat
    # pump variant still started its process designs (raised by the review
    # of #599). The plain design is always made.
    import time

    from OpenPinch.analysis.heat_exchanger_networks.execution import executor
    from OpenPinch.application._problem.accessors import design
    from OpenPinch.application.workflows import heat_pump_design

    plain, started = [], []
    monkeypatch.setattr(
        design.DesignAccessor,
        "total_site_heat_exchanger_network",
        lambda self, **kwargs: plain.append(kwargs) or "plain",
    )
    monkeypatch.setattr(
        heat_pump_design,
        "heat_pump_design_case",
        lambda *args, **kwargs: started.append(kwargs),
    )
    monkeypatch.setattr(
        heat_pump_design,
        "heat_pump_design_view",
        lambda problem, plain, runs, **kwargs: (plain, runs),
    )

    with executor.evolution_deadline(time.time() - 1.0):
        with pytest.warns(UserWarning, match="HENS_SITE_TIME_LIMIT"):
            result = heat_pump_design.design_with_heat_pump(
                _site(),
                "carnot",
                cost_per_kw=100.0,
                multipliers=[1.0, 1.5],
                arguments={},
                placement="utility",
            )

    assert result == ("plain", [])
    assert len(plain) == 1
    assert started == []


def test_a_given_levels_design_without_site_options_does_not_warn(
    given_design, recwarn
):
    _site().design.total_site_heat_exchanger_network(levels="given")

    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_the_site_level_holds_are_a_configuration_key():
    spec = USER_CONFIG_FIELD_SPECS["HENS_SITE_LEVEL_HOLDS"]

    # Relaxed by default (review finding 50, answer 3, decided 2026-12-01).
    assert spec.default == "relaxed"
    assert spec.config_path == ("hens", "site_level_holds")
    with pytest.raises(ValueError, match="HENS_SITE_LEVEL_HOLDS"):
        _site().design.total_site_heat_exchanger_network(
            options={"HENS_SITE_LEVEL_HOLDS": "loose"}
        )
