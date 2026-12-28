"""A design fitted to several periods gives a default utility only what the
given ones cannot serve, also where they serve a stream short of its end."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.application._problem.accessors.design import DesignAccessor
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.analysis.heat_exchanger_networks.test_period_fit_beside_defaults import (
    HU,
    STEAM,
    _problem,
)


def _ipopt_available() -> bool:
    try:
        require_solver_binary("ipopt", purpose="a fit to every period")
    except MissingSynthesisSolverError:
        return False
    return True


BASIS = HeatExchangerNetwork.from_structure(
    recovery=[("P.H1", "P.C1", 1)], stage_count=1
)


def _heaters(network) -> dict[str, float]:
    """The largest duty of C1's heaters, by utility."""
    return {
        e.source_stream: max(state.duty for state in e.period_states)
        for e in network.exchangers
        if e.kind.value == "hot_utility" and e.sink_stream == "P.C1"
    }


def test_a_fit_that_fails_is_tried_with_the_steam_before_the_streams_end(monkeypatch):
    # Without the steam C1 has no heat but H1's in the period H1 runs low.
    def fit(self, network, **_arguments):
        if STEAM not in _heaters(network):
            raise RuntimeError("infeasible")
        return SimpleNamespace(selected_network=network)

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)

    fitted = _problem().design._fit_to_all_periods(BASIS).selected_network

    assert set(_heaters(fitted)) == {STEAM, HU}


def _running(network, duties):
    """``network`` with the default heating C1 by ``duties``, kW per period."""
    states = tuple(
        network.exchangers[0]
        .state()
        .model_copy(update={"period_id": name, "period_idx": n, "duty": duty})
        for n, (name, duty) in enumerate(zip("abc", duties, strict=True))
    )
    return network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"period_states": states})
                if e.source_stream == HU and e.sink_stream == "P.C1"
                else e
                for e in network.exchangers
            )
        }
    )


@pytest.mark.parametrize(
    ("most", "steam_beside"),
    # Steam serves C1 to 155 degC, so 250 kW of C1 is beyond it.
    [(940.0, True), (240.0, False)],
)
def test_a_fit_is_tried_again_where_it_takes_too_much_of_the_default(
    monkeypatch, most, steam_beside
):
    def fit(self, network, **_arguments):
        return SimpleNamespace(selected_network=_running(network, [0.0, 0.0, most]))

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)
    basis = BASIS.model_copy(update={"method": "pinch_design_method"})

    fitted = _problem().design._fit_to_all_periods(basis).selected_network

    assert (STEAM in _heaters(fitted)) is steam_beside


def test_a_network_that_cannot_have_the_steam_keeps_its_fit(monkeypatch):
    def fit(self, network, **_arguments):
        if STEAM in _heaters(network):
            raise RuntimeError("infeasible with the steam")
        return SimpleNamespace(selected_network=_running(network, [0.0, 0.0, 940.0]))

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)

    fitted = _problem().design._fit_to_all_periods(BASIS).selected_network

    assert _heaters(fitted) == {HU: 940.0}


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs Ipopt")
def test_a_solved_fit_gives_the_default_only_what_lies_beyond_the_steam():
    # At 5 K a stream the steam serves both to 155 degC: 250 kW of C1 and 90 kW
    # of C2 are beyond it. The default took all 940 kW C1 and C2 need in c.
    basis = BASIS.model_copy(update={"method": "pinch_design_method"})

    fitted = _problem().design._fit_to_all_periods(basis).selected_network

    default = [e for e in fitted.exchangers if e.source_stream == HU]
    for n in range(3):
        assert sum(e.period_states[n].duty for e in default) <= 340.5
    assert _heaters(fitted)[STEAM] > 0.0
