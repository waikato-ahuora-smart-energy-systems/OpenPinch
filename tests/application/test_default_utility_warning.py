"""One warning for each default utility the returned network takes.

A design method runs others for itself (a basis period, each process of a
site, the fit, the rating), and each of those warned of its own network: a
site gave 60, 60 and 1,680 kW, a median design 1,170, 1,250 and 1,200.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.application._problem.accessors._design_common import (
    warned_of_default_utilities,
)


def _solvers_available() -> bool:
    try:
        backend.require_solver_backend("highs")
        require_solver_binary("ipopt", purpose="network evolution")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _kelvin(value):
    return {"value": value, "unit": "K"}


def _stream(name, supply, target, cp, zone="A"):
    return {
        "zone": f"Site/{zone}",
        "name": name,
        "t_supply": _kelvin(supply),
        "t_target": _kelvin(target),
        "heat_capacity_flowrate": cp,
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _kelvin(supply),
        "t_target": _kelvin(target),
        "price": {"value": price, "unit": "$/MWh"},
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


def _steam_too_cold(milk=15.0, extra=(), options=None, hot_in_a=True) -> PinchProblem:
    # Steam at 640 K heats to 630 at 10 K, so Milk takes its last 20 K, 20
    # times its flowrate, from the default HU.
    zones = sorted({"A", *(s["zone"].rsplit("/", 1)[-1] for s in extra)})
    hot = [
        _stream("Raw Milk", 650.0, 370.0, 10.0),
        _stream("HT Flash", 590.0, 370.0, 20.0),
    ]
    return PinchProblem(
        {
            "streams": [
                *(hot if hot_in_a else ()),
                _stream("Milk", 410.0, 650.0, milk),
                _stream("CIP Water", 350.0, 500.0, 13.0),
                *extra,
            ],
            "utilities": [
                _utility("HPS", "Hot", 640.0, 640.0, 80.0),
                _utility("CW", "Cold", 300.0, 320.0, 15.0),
            ],
            "options": dict(options or {}),
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": z, "type": "Process Zone"} for z in zones],
            },
        },
        project_name="Site",
    )


def _heat_from_the_default(network) -> float:
    states = [
        [state.duty for state in e.period_states]
        for e in network.exchangers
        if e.source_stream.endswith(".HU")
    ]
    return max(sum(period) for period in zip(*states))


def _design_and_its_warnings(design):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        network = design().selected_network
    return network, [w for w in caught if "from the default" in str(w.message)]


def test_the_warning_gives_the_price_of_the_period_that_takes_the_most():
    heater = SimpleNamespace(
        source_stream="Hot Utility.HU",
        sink_stream="A.Milk",
        period_states=[SimpleNamespace(duty=300.0), SimpleNamespace(duty=400.0)],
    )
    view = SimpleNamespace(
        selected_network=SimpleNamespace(exchangers=[heater]),
        _default_utilities=(
            {
                "zone": "A",
                "side": "hot",
                "key": "Hot Utility.HU",
                "name": "HU",
                "prices": (100.0, 130.0),
                "given": ("HPS",),
            },
        ),
    )

    with pytest.warns(UserWarning, match=r"takes 400 kW .* at 130 \$/MWh beside"):
        warned_of_default_utilities(view)


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
@pytest.mark.parametrize(
    "step", ["pinch_design", "thermal_derivative", "network_evolution", "duties"]
)
def test_each_step_warns_once_of_the_network_it_returns(step):
    problem = _steam_too_cold()
    seed = problem.design.pinch_design(dt_cont_multipliers=[1.0]).selected_network
    design = problem.design

    network, warned = _design_and_its_warnings(
        {
            "pinch_design": lambda: design.pinch_design(dt_cont_multipliers=[1.0]),
            "thermal_derivative": lambda: design.thermal_derivative(
                [seed], solver="ipopt-pyomo"
            ),
            "network_evolution": lambda: design.network_evolution([seed]),
            "duties": lambda: design.optimise_duties(seed),
        }[step]
    )

    duty = _heat_from_the_default(network)
    assert [w.filename for w in warned] == [__file__]
    assert f"takes {duty:.6g} kW from the default hot utility HU" in str(
        warned[0].message
    )


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
def test_a_total_site_warns_once_of_its_own_network():
    # Each process is designed twice, by price and by temperature, and the
    # site evolved from both.
    problem = _steam_too_cold(
        extra=[
            _stream("Wort", 520.0, 380.0, 12.0, zone="B"),
            _stream("Mash", 400.0, 500.0, 14.0, zone="B"),
        ]
    )

    network, warned = _design_and_its_warnings(
        lambda: problem.design.total_site_heat_exchanger_network(width=0, depth=0)
    )

    duty = _heat_from_the_default(network)
    assert [w.filename for w in warned] == [__file__]
    assert f"takes {duty:.6g} kW from the default hot utility HU" in str(
        warned[0].message
    )


@pytest.mark.synthesis
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
@pytest.mark.parametrize(
    "method", ["heat_exchanger_network", "total_site_heat_exchanger_network"]
)
def test_a_design_with_a_heat_pump_warns_once_of_the_design_it_selects(
    method, monkeypatch
):
    # The design with a machine makes several designs and selects one.
    from OpenPinch.application.workflows import heat_pump_design

    def designs(problem, _spec, **_kwargs):
        steps = [
            problem.design.pinch_design(dt_cont_multipliers=[m]) for m in (1.0, 1.0)
        ]
        return steps[0]

    monkeypatch.setattr(heat_pump_design, "design_with_heat_pump", designs)
    problem = _steam_too_cold(
        extra=[_stream("Wort", 520.0, 380.0, 12.0, zone="B")], hot_in_a=False
    )

    _network, warned = _design_and_its_warnings(
        lambda: getattr(problem.design, method)(heat_pump="carnot")
    )

    assert [w.filename for w in warned] == [__file__]


@pytest.mark.synthesis
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
def test_a_sweep_of_placed_levels_warns_once_of_the_design_it_selects(monkeypatch):
    # The sweep designs the site with its own levels and with each count.
    from OpenPinch.application.workflows import site_level_moves, site_levels

    def swept(_problem, _counts, *, design, **_kwargs):
        return (design(problem),)

    monkeypatch.setattr(site_levels, "given_levels_run", lambda run, **_kwargs: run())
    monkeypatch.setattr(site_levels, "run_level_counts", swept)
    monkeypatch.setattr(
        site_level_moves, "refine_selected", lambda runs, **_kwargs: (runs, ())
    )
    monkeypatch.setattr(site_levels, "select_level_count", lambda runs: _Given())
    monkeypatch.setattr(
        site_levels, "level_sweep_view", lambda _problem, runs, **_kwargs: runs[0]
    )
    problem = _steam_too_cold(
        extra=[_stream("Wort", 520.0, 380.0, 12.0, zone="B")], hot_in_a=False
    )

    _network, warned = _design_and_its_warnings(
        lambda: problem.design.total_site_heat_exchanger_network(
            width=0, depth=0, levels="placed"
        )
    )

    assert [w.filename for w in warned] == [__file__]


class _Given:
    """A selected count that leaves the problem's design as it was."""

    given = False


@pytest.mark.synthesis
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
def test_a_site_of_joined_process_networks_warns_of_its_default_too():
    # A only heats and B only cools, so no process recovers heat and their
    # networks are joined without an evolution.
    problem = _steam_too_cold(
        extra=[_stream("Wort", 520.0, 380.0, 12.0, zone="B")], hot_in_a=False
    )

    network, warned = _design_and_its_warnings(
        lambda: problem.design.total_site_heat_exchanger_network(width=0, depth=0)
    )

    duty = _heat_from_the_default(network)
    assert [w.filename for w in warned] == [__file__]
    assert f"takes {duty:.6g} kW from the default hot utility HU" in str(
        warned[0].message
    )


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt")
def test_a_design_on_the_median_periods_warns_once_of_the_fitted_network():
    problem = _steam_too_cold(
        milk={"values": [15.0, 20.0], "unit": "kW/delta_degC"},
        options={"PROBLEM_PERIOD_IDS": ["a", "b"]},
    )

    network, warned = _design_and_its_warnings(
        lambda: problem.design.heat_exchanger_network(width=0, depth=0)
    )

    duty = _heat_from_the_default(network)
    assert [w.filename for w in warned] == [__file__]
    assert f"takes {duty:.6g} kW from the default hot utility HU" in str(
        warned[0].message
    )
