"""A site network: each process designed at its levels, evolved as one.

``design.total_site_heat_exchanger_network`` designs each process zone with
the pinch design method, holding its utility levels at their targets, joins
the networks into one site network per dt_cont multiplier, and evolves those
seeds as one problem: every process keeps its levels and recovers heat only
within itself. There is no thermal derivative step.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind
from tests.support.search import GREEDY_EVOLUTION

D_TMIN = 10.0


def _solvers_available() -> bool:
    try:
        backend.require_solver_backend("highs")
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    if isinstance(heat_flow, list):
        flow = {"values": heat_flow, "unit": "kW"}
    else:
        flow = _quantity(heat_flow, "kW")
    return {
        "zone": f"Site/{zone}",
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": flow,
        "dt_cont": _quantity(D_TMIN / 2, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "dt_cont": _quantity(2.5, "delta_degC"),
        "price": _quantity(price, "$/MWh"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
        "heat_flow": None,
    }


def _site(processes=("Heating", "Cooling"), *, periods=False) -> PinchProblem:
    """Heating needs 40 kW from LPS between two matches; Cooling raises 40 kW
    of LP steam between two. By price HPS and cooling water would take
    both. With ``periods``, a second period carries more on C1 and H3."""
    c1 = [140.0, 168.0] if periods else 140.0
    h3 = [140.0, 168.0] if periods else 140.0
    streams = {
        "Heating": [
            _stream("Heating", "H1", 220.0, 150.0, 70.0),
            _stream("Heating", "H2", 100.0, 70.0, 30.0),
            _stream("Heating", "C1", 60.0, 200.0, c1),
        ],
        "Cooling": [
            _stream("Cooling", "H3", 200.0, 60.0, h3),
            _stream("Cooling", "C2", 50.0, 120.0, 70.0),
            _stream("Cooling", "C3", 160.0, 190.0, 30.0),
        ],
    }
    return PinchProblem(
        source={
            "streams": [stream for zone in processes for stream in streams[zone]],
            "utilities": [
                _utility("LPS", "Hot", 140.0, 139.9, 60.0),
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPG", "Cold", 120.0, 120.1, 20.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"} for zone in processes
                ],
            },
            # The unit site's levels are targeted by temperature: Heating's
            # target holds LPS (dearer than HPS), the level-held family these
            # tests are built on. Since R4.6 targeting orders by price unless
            # DIRECT_UTILITY_ORDER says "temperature".
            "options": {"DIRECT_UTILITY_ORDER": "temperature"}
            | (
                {
                    "PROBLEM_PERIOD_IDS": ["base", "peak"],
                    "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
                }
                if periods
                else {}
            ),
        }
    )


def _process(stream: str) -> str:
    return stream.rsplit(".", 1)[0]


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_site_network_holds_each_processs_levels_and_matches_within_it():
    """Heating's targets put 40 kW on LPS and Cooling's 40 kW on LPG; by
    price HPS (40 $/MWh, against LPS at 60) takes Heating's heat. Both
    families evolve; the level-held one is among the results, every network
    matches only within a process, and the cheapest is selected."""
    problem = _site()

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )
    networks = [outcome.network for outcome in view.result.ranked_networks]

    assert view.result.method == "network_evolution_method"
    for network in networks:
        for exchanger in network.exchangers:
            if exchanger.kind is HeatExchangerKind.RECOVERY:
                assert _process(exchanger.source_stream) == _process(
                    exchanger.sink_stream
                )
    held = [
        network
        for network in networks
        if _holds(
            network,
            {
                ("Heating", "Hot Utility.LPS"): [40.0],
                ("Cooling", "Cold Utility.LPG"): [40.0],
            },
        )
    ]
    assert held
    selected = view.selected_network
    assert (
        selected.summary_metrics["site_total_annual_cost"]
        <= min(network.summary_metrics["site_total_annual_cost"] for network in held)
        + 1e-6
    )
    assert verify_network_feasibility(selected) == ()


def _holds(network, expected, *, abs_tol=1e-3) -> bool:
    """Whether each (process, utility) carries the expected duty per period."""
    duties = {
        (process.rsplit("/", 1)[-1], utility): levels
        for (process, utility), levels in _level_duties(network).items()
    }
    return all(
        duties.get(key) is not None
        and duties[key] == pytest.approx(levels, abs=abs_tol)
        for key, levels in expected.items()
    )


def _level_duties(network) -> dict[tuple[str, str], list[float]]:
    """Each process's heater and cooler duty per period, by utility."""
    duties: dict[tuple[str, str], list[float]] = {}
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
            key = (_process(exchanger.sink_stream), exchanger.source_stream)
        elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
            key = (_process(exchanger.source_stream), exchanger.sink_stream)
        else:
            continue
        by_period = duties.setdefault(key, [0.0] * len(exchanger.period_states))
        for state in exchanger.period_states:
            if state.active:
                by_period[state.period_idx] += float(state.duty)
    return duties


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_site_design_honours_a_forbidden_match_of_one_of_its_processes():
    # Alpha heats C1 (300 kW) with H1 (240 kW) and H3 (90 kW). Without H3-C1
    # it buys 60 kW of HPS at 40 $/MWh and cools H3's 90 kW; Beta cools 60 kW
    # with cooling water at 5 $/MWh.
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Alpha", "H1", 200.0, 80.0, 240.0),
                _stream("Alpha", "C1", 60.0, 180.0, 300.0),
                _stream("Alpha", "H3", 160.0, 70.0, 90.0),
                _stream("Beta", "H2", 180.0, 60.0, 240.0),
                _stream("Beta", "C2", 40.0, 160.0, 180.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.0, 40.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"} for zone in ("Alpha", "Beta")
                ],
            },
            "options": {"HENS_FORBIDDEN_MATCHES": [["H3", "C1"]]},
        }
    )

    network = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1
    ).selected_network

    assert ("Alpha.H3", "Alpha.C1") not in {
        (exchanger.source_stream, exchanger.sink_stream)
        for exchanger in network.exchangers
    }
    assert network.utility_cost == pytest.approx(
        8.3 * (60.0 * 40.0 + 150.0 * 5.0), rel=1e-3
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_site_is_designed_when_one_of_its_processes_is_shut_in_one_period():
    # Alpha needs 60 kW of HPS in both periods; Beta has 60 kW for cooling
    # water by day and is shut at night.
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Alpha", "H1", 200.0, 80.0, [240.0, 240.0]),
                _stream("Alpha", "C1", 60.0, 180.0, [300.0, 300.0]),
                _stream("Beta", "H2", 180.0, 60.0, [240.0, 0.0]),
                _stream("Beta", "C2", 40.0, 160.0, [180.0, 0.0]),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.0, 40.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"} for zone in ("Alpha", "Beta")
                ],
            },
            "options": {
                "PROBLEM_PERIOD_IDS": ["day", "night"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
            },
        }
    )

    network = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1
    ).selected_network

    duties = {}
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.RECOVERY:
            continue
        for period in ("day", "night"):
            duties.setdefault((exchanger.kind, period), 0.0)
            duties[exchanger.kind, period] += exchanger.state(period).duty
    assert duties == pytest.approx(
        {
            (HeatExchangerKind.HOT_UTILITY, "day"): 60.0,
            (HeatExchangerKind.HOT_UTILITY, "night"): 60.0,
            (HeatExchangerKind.COLD_UTILITY, "day"): 60.0,
            (HeatExchangerKind.COLD_UTILITY, "night"): 0.0,
        },
        rel=1e-3,
        abs=1e-3,
    )
    assert network.utility_cost == pytest.approx(
        8.3 * (60.0 * 40.0 + 0.5 * 60.0 * 5.0), rel=1e-3
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_multiperiod_site_network_holds_each_processs_levels_in_every_period():
    """In the peak period C1 and H3 carry 20% more: Heating then needs 57 kW
    of LPS (C1 below LPS's reach, less H2) and 11 kW of HPS, and Cooling
    raises 54.5 kW of LP steam with 13.5 kW to cooling water. Each process
    is designed over both periods, so the level-held family holds its
    levels in each."""
    problem = _site(periods=True)

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )
    networks = [outcome.network for outcome in view.result.ranked_networks]

    expected = {
        ("Heating", "Hot Utility.LPS"): [40.0, 57.0],
        ("Heating", "Hot Utility.HPS"): [0.0, 11.0],
        ("Cooling", "Cold Utility.LPG"): [40.0, 54.5],
        ("Cooling", "Cold Utility.CW"): [0.0, 13.5],
    }
    held = [network for network in networks if _holds(network, expected)]
    assert held
    for network in networks:
        for exchanger in network.exchangers:
            if exchanger.kind is HeatExchangerKind.RECOVERY:
                assert _process(exchanger.source_stream) == _process(
                    exchanger.sink_stream
                )
    assert verify_network_feasibility(held[0]) == ()


def test_a_site_network_needs_more_than_one_process():
    with pytest.raises(ValueError, match="more than one process zone"):
        _site(("Heating",)).design.total_site_heat_exchanger_network()


def test_a_unit_operation_directly_under_the_site_is_designed_as_a_process():
    # The Total Site target takes every zone under the site through its
    # Direct Integration, a Unit Operation too; site design dropped the
    # zones that were not Process Zones, so their streams were left out
    # (finding 29 of the 2026-12-16 review).
    source = _site().to_problem_json()
    source["zone_tree"]["children"].append({"name": "Dryer", "type": "Unit Operation"})
    source["streams"].append(_stream("Dryer", "H4", 150.0, 40.0, 65.0))
    site = PinchProblem(source=source)

    assert site.design._process_zones() == ["Heating", "Cooling", "Dryer"]


def test_a_site_within_the_site_is_refused():
    # The Total Site target takes a child site through its own Total Site
    # result, which no process design holds: refused, not designed as one
    # process.
    source = _site().to_problem_json()
    source["zone_tree"]["children"].append(
        {
            "name": "Annex",
            "type": "Site",
            "children": [{"name": "Kiln", "type": "Process Zone"}],
        }
    )
    source["streams"].append(_stream("Annex/Kiln", "H4", 150.0, 40.0, 65.0))
    site = PinchProblem(source=source)

    # Through the site design itself, which checks before any design runs
    # (the pooled designs keep working: Codex review of #817).
    with pytest.raises(ValueError, match="Annex"):
        site.design.total_site_heat_exchanger_network()


def test_a_pooled_design_of_a_case_with_a_site_within_it_still_runs(monkeypatch):
    # heat_exchanger_network pools every stream, so a site within the site
    # is no obstacle; it only counts processes to warn (Codex review of #817).
    from OpenPinch.application._problem.accessors import design

    monkeypatch.setattr(
        design.DesignAccessor, "_synthesise", lambda self, **kwargs: "designed"
    )
    source = _site().to_problem_json()
    source["zone_tree"]["children"].append(
        {
            "name": "Annex",
            "type": "Site",
            "children": [{"name": "Kiln", "type": "Process Zone"}],
        }
    )
    source["streams"].append(_stream("Annex/Kiln", "H4", 150.0, 40.0, 65.0))
    site = PinchProblem(source=source)

    try:
        designed = site.design.heat_exchanger_network()
    except ValueError as error:
        designed = f"refused: {error}"
    assert designed == "designed"


def test_a_zone_without_streams_is_no_process_of_a_site():
    source = _site(("Heating",)).to_problem_json()
    source["zone_tree"]["children"].append({"name": "Annex", "type": "Process Zone"})

    # Heating is then the only process, and Annex is not designed.
    with pytest.raises(ValueError, match="needs more than one process zone"):
        PinchProblem(source=source).design.total_site_heat_exchanger_network(
            width=0, depth=0
        )


def test_a_pooled_design_of_a_site_warns_that_processes_may_match(monkeypatch):
    """``heat_exchanger_network()`` on a site pools every process's streams;
    it says so and names the site method. A single process does not warn."""
    from OpenPinch.application._problem.accessors import design

    monkeypatch.setattr(
        design.DesignAccessor, "_synthesise", lambda self, **kwargs: "designed"
    )

    with pytest.warns(
        UserWarning, match="at the target of the pooled streams.*total_site_heat_ex"
    ):
        assert _site().design.heat_exchanger_network() == "designed"


def test_a_single_process_design_does_not_warn(monkeypatch, recwarn):
    from OpenPinch.application._problem.accessors import design

    monkeypatch.setattr(
        design.DesignAccessor, "_synthesise", lambda self, **kwargs: "designed"
    )

    _site(("Heating",)).design.heat_exchanger_network()
    site = _site()
    site.design.heat_exchanger_network(zone=next(iter(site.master_zone.subzones)))

    assert not [w for w in recwarn if "total_site" in str(w.message)]


def _steam_main_site() -> PinchProblem:
    """``_site`` with LP steam as a main: Cooling raises it and Heating
    uses it, so the site buys only what Cooling does not raise."""
    streams = [
        _stream("Heating", "H1", 220.0, 150.0, 70.0),
        _stream("Heating", "H2", 100.0, 70.0, 30.0),
        _stream("Heating", "C1", 60.0, 200.0, 140.0),
        _stream("Cooling", "H3", 200.0, 60.0, 140.0),
        _stream("Cooling", "C2", 50.0, 120.0, 70.0),
        _stream("Cooling", "C3", 160.0, 190.0, 30.0),
    ]
    return PinchProblem(
        source={
            "streams": streams,
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPS", "Both", 140.0, 139.9, 30.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"}
                    for zone in ("Heating", "Cooling")
                ],
            },
        }
    )


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_site_network_is_costed_with_site_utility_accounting():
    """Steam Cooling raises on the LPS main meets Heating's use, so the site
    buys less LPS than Heating uses; the network's own model carries that
    balance, so its utility cost is the site's net cost."""
    problem = _steam_main_site()

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )
    network = view.selected_network

    metrics = network.summary_metrics
    balance = network.source_metadata["site_utility_balance"]
    lps = balance.level("LPS")
    duties = _level_duties(network)
    heating = next(p for p, _ in duties if "Heating" in p)
    cooling = next(p for p, _ in duties if "Cooling" in p)
    assert lps.use == pytest.approx(duties[(heating, "Hot Utility.LPS")][0], rel=1e-6)
    assert lps.generation == pytest.approx(
        duties[(cooling, "Cold Utility.LPS")][0], rel=1e-6
    )
    assert lps.generation > 0.0
    assert lps.imported == pytest.approx(max(0.0, lps.use - lps.generation), abs=1e-5)
    for row in balance.balances:
        assert row.use + row.letdown_out + row.dump == pytest.approx(
            row.generation + row.letdown_in + row.imported, abs=1e-5
        )
    assert network.utility_cost == pytest.approx(balance.operating_cost, rel=1e-6)
    assert metrics["site_total_annual_cost"] == pytest.approx(
        network.capital_cost + balance.operating_cost, rel=1e-9
    )
    for outcome in view.result.ranked_networks[1:]:
        other = outcome.network.summary_metrics.get("site_total_annual_cost")
        assert other is None or other >= metrics["site_total_annual_cost"] - 1e-6


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_site_networks_own_cost_credits_steam_raised_on_a_main():
    """Evolution prices each utility at its level's site price: LPS that
    Cooling raises saves what LPS costs to buy, so the network's own total
    annual cost is its site total annual cost, not one that charges the
    raised steam as a cooler."""
    network = (
        _steam_main_site()
        .design.total_site_heat_exchanger_network(
            width=0, depth=1, options=GREEDY_EVOLUTION
        )
        .selected_network
    )

    assert network.total_annual_cost == pytest.approx(
        network.summary_metrics["site_total_annual_cost"], rel=1e-6
    )


def test_each_process_is_designed_by_price_and_by_its_level_targets(monkeypatch):
    """The site design runs each process's pinch design twice, with levels
    chosen by price and with levels held at their targets, and seeds
    evolution from both."""
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors import design

    placements: list[tuple[str, str]] = []
    captured = {}

    def fake_design(self, *, zone, options):
        placements.append((zone, options["HENS_UTILITY_PLACEMENT"]))
        return SimpleNamespace(top=lambda n: ())

    def fake_seeds(pools, *, level_held=None):
        captured["pools"], captured["held"] = pools, level_held
        return ("seed",)

    monkeypatch.setattr(design.DesignAccessor, "heat_exchanger_network", fake_design)
    monkeypatch.setattr(
        design.DesignAccessor,
        "network_evolution",
        lambda self, seeds, **kwargs: seeds,
    )
    # The fake pools hold no networks to join and price.
    monkeypatch.setattr(
        design.DesignAccessor,
        "_with_joined_networks",
        lambda self, view, *args: view,
    )
    monkeypatch.setattr(
        "OpenPinch.analysis.heat_exchanger_networks.site.site_seeds", fake_seeds
    )

    assert _site().design.total_site_heat_exchanger_network() == ("seed",)
    assert sorted(placements) == [
        ("Cooling", "price"),
        ("Cooling", "temperature"),
        ("Heating", "price"),
        ("Heating", "temperature"),
    ]
    assert set(captured["pools"]) == set(captured["held"]) == {"Heating", "Cooling"}


def test_a_site_design_uses_the_steam_a_process_raises_whatever_steam_costs():
    # Package review of 0.13.0 (C-91): one process raises 1,000 kW of LP and
    # the other needs 1,000 kW that LP can serve, so the site need buy
    # nothing. With HP cheaper than LP the site design cooled the LP away and
    # bought HP, 222,828 $/y, because both runs of each process went by
    # price: the one that holds its targets too, since targets do.
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Gives", "H1", 200.0, 150.0, 1000.0),
                _stream("Takes", "C1", 60.0, 100.0, 1000.0),
            ],
            "utilities": [
                _utility("HP", "Both", 230.0, 229.9, 20.0),
                _utility("LP", "Both", 135.0, 134.9, 30.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"}
                    for zone in ("Gives", "Takes")
                ],
            },
        }
    )

    network = problem.design.total_site_heat_exchanger_network(
        width=0, depth=0
    ).selected_network

    assert network.utility_cost == pytest.approx(0.0, abs=1e-6)
    assert _holds(network, {("Takes", "Hot Utility.LP"): [1000.0]})


def _fake_process_designs(monkeypatch, failing):
    """Each process design returns its (process, placement) as its networks;
    the pairs in ``failing`` raise. Returns the pools site seeding receives."""
    from OpenPinch.analysis.heat_exchanger_networks import site
    from OpenPinch.application._problem.accessors import design

    def heat_exchanger_network(self, *, zone=None, options=None, **kwargs):
        placement = options["HENS_UTILITY_PLACEMENT"]
        if (zone, placement) in failing:
            raise RuntimeError(f"{zone} by {placement} failed")
        return SimpleNamespace(
            top=lambda n: [SimpleNamespace(network=(zone, placement))]
        )

    seeded = {}

    def site_seeds(pools, *, level_held=None):
        seeded.update(pools=pools, level_held=level_held)
        return ("seed",)

    monkeypatch.setattr(
        design.DesignAccessor, "heat_exchanger_network", heat_exchanger_network
    )
    monkeypatch.setattr(site, "site_seeds", site_seeds)
    monkeypatch.setattr(
        design.DesignAccessor,
        "network_evolution",
        lambda self, seeds, **kwargs: seeds,
    )
    # The fake pools hold no networks to join and price.
    monkeypatch.setattr(
        design.DesignAccessor,
        "_with_joined_networks",
        lambda self, view, *args: view,
    )
    return seeded


@pytest.mark.parametrize("given", ["stored", "in the call"])
def test_a_forbidden_match_name_two_processes_share_is_refused(monkeypatch, given):
    """Read process by process it would hold in both, which no one asked for."""
    _fake_process_designs(monkeypatch, failing=())
    source = _site().to_problem_json()
    for stream in source["streams"]:
        if stream["name"] == "H3":
            stream["name"] = "H1"
    options = {"HENS_FORBIDDEN_MATCHES": [["H1", "C1"]]}
    if given == "stored":
        source["options"] = {**source["options"], **options}

    with pytest.raises(ValueError, match=r"^HENS_FORBIDDEN_MATCHES: 'H1' names more"):
        PinchProblem(source=source).design.total_site_heat_exchanger_network(
            options=None if given == "stored" else options
        )


def test_a_process_whose_design_by_price_fails_seeds_from_its_level_held_networks(
    monkeypatch,
):
    seeded = _fake_process_designs(monkeypatch, failing={("Heating", "price")})

    assert _site().design.total_site_heat_exchanger_network() == ("seed",)
    assert seeded["pools"] == {
        "Heating": (("Heating", "temperature"),),
        "Cooling": (("Cooling", "price"),),
    }
    assert seeded["level_held"]["Heating"] == (("Heating", "temperature"),)


def test_a_process_whose_level_held_design_fails_seeds_from_its_price_networks(
    monkeypatch,
):
    seeded = _fake_process_designs(monkeypatch, failing={("Cooling", "temperature")})

    _site().design.total_site_heat_exchanger_network()

    assert seeded["level_held"]["Cooling"] == (("Cooling", "price"),)


def test_a_process_whose_designs_both_fail_fails_the_site_design(monkeypatch):
    _fake_process_designs(
        monkeypatch, failing={("Heating", "price"), ("Heating", "temperature")}
    )

    with pytest.raises(RuntimeError, match="Heating by temperature failed"):
        _site().design.total_site_heat_exchanger_network()


def test_a_site_design_failure_names_the_process(monkeypatch):
    # Review finding 52: chocolate_factory's site design raised the Tamper
    # process's error, which names no process.
    from OpenPinch.application._problem.accessors import design

    def heat_exchanger_network(self, *, zone=None, options=None, **kwargs):
        if zone == "Heating":
            raise ValueError("Segmented exchanger slice has a non-positive gap.")
        return SimpleNamespace(top=lambda n: [SimpleNamespace(network=zone)])

    monkeypatch.setattr(
        design.DesignAccessor, "heat_exchanger_network", heat_exchanger_network
    )

    with pytest.raises(
        ValueError,
        match=r"process Heating failed by price and by temperature: "
        r"Segmented exchanger slice has a non-positive gap\.",
    ):
        _site().design.total_site_heat_exchanger_network()


def test_duty_optimisation_refuses_a_site_network():
    """The fixed-structure model neither holds each process's levels nor
    keeps the site utility balance, so a site network is refused rather
    than re-priced unit by unit."""
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    site = HeatExchangerNetwork(
        exchangers=(),
        run_id="site",
        source_metadata={"site_processes": {"Site/Heating": {}}},
    )

    with pytest.raises(ValueError, match="site network"):
        _site().design.optimise_duties(site)


@pytest.mark.parametrize(
    "marker",
    [
        {"source_metadata": {"site_utility_balance": {}}},
        {"summary_metrics": {"site_total_annual_cost": 1.0}},
        {"source_metadata": {"site_processes": {"Site/Heating": {}}}},
    ],
    ids=["site balance", "site cost", "site seed"],
)
@pytest.mark.parametrize("tool", ["optimise_duties", "retrofit", "retrofit_heat_pumps"])
def test_fixed_structure_tools_refuse_a_site_network(marker, tool):
    """The network ``total_site_heat_exchanger_network`` returns carries the
    site utility balance and site cost, not the seed's ``site_processes``;
    any of them marks a site network, which the fixed-structure tools
    refuse rather than re-price unit by unit."""
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    site = HeatExchangerNetwork(exchangers=(), run_id="site", **marker)

    with pytest.raises(ValueError, match="site network.*zone="):
        getattr(_site().design, tool)(site)


@pytest.mark.solver
def test_retrofit_of_a_site_network_mapping_matches_within_each_process():
    """A site's network given as the retrofit mapping carries no site
    metadata, so it passes the site guard; the search then proposes new
    matches only within one process and warns that the site utility balance
    is not modelled (by price the HPS-heated C1 would take H3's heat)."""
    from OpenPinch.domain.enums import HeatExchangerKind

    problem = _site()
    network = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    ).selected_network
    existing = {"recovery": [], "heaters": [], "coolers": []}
    for e in network.exchangers:
        unit = {"area": e.area, "id": e.exchanger_id}
        if e.kind is HeatExchangerKind.RECOVERY:
            unit |= {"hot": e.source_stream, "cold": e.sink_stream, "stage": e.stage}
            existing["recovery"].append(unit)
        elif e.kind is HeatExchangerKind.HOT_UTILITY:
            unit |= {"stream": e.sink_stream, "utility": e.source_stream.split(".")[1]}
            existing["heaters"].append(unit)
        else:
            unit |= {"stream": e.source_stream, "utility": e.sink_stream.split(".")[1]}
            existing["coolers"].append(unit)
    existing["stage_count"] = network.stage_count

    with pytest.warns(UserWarning, match="site utility balance"):
        result = problem.design.retrofit(
            existing, max_modifications=1, beam_width=1, new_match_candidates=4
        )

    matches = [m for d in result.frontier for m in d.modifications if m.hot_stream]
    assert all(
        m.hot_stream.split(".")[0] == m.cold_stream.split(".")[0] for m in matches
    )


def test_a_stored_overdesign_margin_does_not_reach_the_process_designs(monkeypatch):
    """Rating a process network at a margin drops its level targets, so the
    site's process designs run without the stored margin."""
    from OpenPinch.application._problem.accessors import design

    seen = []

    def process_design(self, *, zone=None, options=None, **kwargs):
        seen.append(dict(options or {}))
        raise ValueError("stop after the first process design")

    monkeypatch.setattr(design.DesignAccessor, "heat_exchanger_network", process_design)
    source = _site().to_problem_json()
    source["options"] = dict(source.get("options") or {}) | {
        "HENS_OVERDESIGN_PERCENTAGE": 10.0
    }
    problem = PinchProblem(source=source)

    with pytest.raises(ValueError, match="stop after"):
        problem.design.total_site_heat_exchanger_network()

    assert seen
    assert all(options["HENS_OVERDESIGN_PERCENTAGE"] is None for options in seen)


def _main_site() -> PinchProblem:
    """Cooling raises 52.6 kW of LP from H3's hot end, limited by the LP
    main's temperature (a utility pinch), not a process pinch; Heating uses
    40 kW of LP."""
    return PinchProblem(
        source={
            "streams": [
                _stream("Heating", "H2", 100.0, 70.0, 30.0),
                _stream("Heating", "C1", 60.0, 130.0, 70.0),
                _stream("Cooling", "H3", 200.0, 60.0, 140.0),
                _stream("Cooling", "C2", 50.0, 120.0, 70.0),
            ],
            "utilities": [
                _utility("LP", "Hot", 140.0, 139.9, 60.0),
                _utility("LP", "Cold", 139.9, 140.0, 1.0),
                _utility("HPS", "Hot", 250.0, 249.9, 80.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"}
                    for zone in ("Heating", "Cooling")
                ],
            },
        }
    )


@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_the_level_held_seed_raises_steam_from_a_hot_streams_hottest_part():
    """The level-held seed raises LP from H3 before its recovery match. Its
    canonical stages put that match in stage 1, and staged coolers sit only
    between stages, so the seed's task needs an empty stage at each end;
    without one its first model was infeasible, and the site imported all
    its LP. Held at its levels ("fixed"): relaxed, the default since review
    finding 50, the site raises 45 kW of LP and imports none."""
    view = _main_site().design.total_site_heat_exchanger_network(
        width=0,
        depth=1,
        options={
            "HENS_EVM_N_AD_BRANCHES": 1,
            "HENS_MAX_PARALLEL": 1,
            "HENS_SITE_LEVEL_HOLDS": "fixed",
        },
    )

    balance = {
        row.level: row
        for row in view.selected_network.source_metadata[
            "site_utility_balance"
        ].balances
    }
    assert balance["LP"].generation == pytest.approx(52.6, abs=0.1)
    assert balance["LP"].imported == pytest.approx(0.0, abs=0.1)


@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_credit_for_raised_steam_does_not_unbound_the_site():
    """A negative dump price credits steam the processes raise; it used to
    credit any dump, so buying HPS, letting it down and dumping it for the
    credit made the site balance unbounded and the design failed. A level
    with a credit now dumps no more than the processes raise on it."""
    source = _site().to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "LPG":
            utility["price"] = {"value": -50.0, "unit": "$/MWh"}
    problem = PinchProblem(source=source)

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION | {"HENS_MAX_PARALLEL": 1}
    )

    for row in view.selected_network.source_metadata["site_utility_balance"].balances:
        if row.level == "LPG":
            assert row.dump <= row.generation + 1e-6


@pytest.mark.solver
@pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt")
def test_a_credit_on_raised_steam_is_paid_on_its_export():
    """Steam raised for export earns its price, a neighbour being taken to
    buy it (user, 2026-12-08; row 10.3): at -200 $/MWh the LP steam Cooling
    raises and the site exports is paid for, and only that steam (the site
    never dumps more than it raises on the level). Under the rule of
    2026-11-27 it cost the cooling water price and this test held the
    site's operating cost positive. At these prices the site buys high
    pressure steam at 40 $/MWh to free process heat for export at 200, so
    its operating cost is the export credit less that import."""
    source = _site().to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "LPG":
            utility["price"] = {"value": -200.0, "unit": "$/MWh"}
    problem = PinchProblem(source=source)

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION | {"HENS_MAX_PARALLEL": 1}
    )

    network = view.selected_network
    rows = {
        row.level: row
        for row in network.source_metadata["site_utility_balance"].balances
    }
    hours = problem.master_zone.config.costing.annual_op_time / 1000.0
    exported = rows["LPG"].dump
    assert exported > 0.0
    assert exported <= rows["LPG"].generation + 1e-6
    # Solver tolerance on the balance (1e-5 of a level's flow) times the
    # 200 $/MWh credit over the year: 0.1 $/y.
    assert network.summary_metrics["site_operating_cost"] == pytest.approx(
        (40.0 * rows["HPS"].imported - 200.0 * exported) * hours, abs=1.0
    )
