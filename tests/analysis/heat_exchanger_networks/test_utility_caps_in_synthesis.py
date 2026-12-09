"""Network synthesis holds each utility to its ``maximum_heat_flow``.

Process synthesis ignored a cap: with every given hot utility capped at
50 kW, a sink process's design took 440 kW of MPS, and the site design
then raised "the site utility balance of these loads has no solution",
because the site balance enforces the cap (review finding 53,
G-SITE/t17_capped_utilities.py, t18_caps_debug.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    nominal_approach_temperature,
    problem_to_solver_arrays,
)
from tests.support.search import GREEDY_EVOLUTION


def _value(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "heat_flow": _value(heat_flow, "kW"),
        "dt_cont": _value(5.0, "degC"),
        "htc": _value(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price, cap=None):
    record = {
        "name": name,
        "type": kind,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "dt_cont": _value(0.0, "degC"),
        "price": _value(price, "$/MWh"),
        "htc": _value(1.0, "kW/m^2/degC"),
    }
    if cap is not None:
        record["maximum_heat_flow"] = _value(cap, "kW")
    return record


def _site(cap=50.0):
    """The review's two-process site, every given hot utility capped."""
    return PinchProblem(
        {
            "streams": [
                _stream("A", "H1", 220, 140, 800),
                _stream("A", "C1", 60, 120, 240),
                _stream("B", "C2", 50, 120, 560),
                _stream("B", "H2", 100, 60, 120),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0, cap),
                _utility("MPS", "Both", 150, 149.9, 30.0, cap),
                _utility("LPS", "Both", 110, 109.9, 25.0, cap),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )


def test_the_solver_arrays_carry_each_utilitys_cap():
    problem = _site()
    config = problem._require_prepared_root_zone().config
    prepared = problem_to_solver_arrays(
        problem, nominal_approach_temperature(config, 1.0)
    )
    names = list(prepared.utility_identities["hot_utilities"])
    caps = dict(zip(names, prepared.arrays["Q_hu_max_period"][0]))

    assert caps["Hot Utility.MPS"] == pytest.approx(50.0)
    assert all(np.isinf(cap) for name, cap in caps.items() if name.endswith(".HU"))


def _hot_utility_duties(network) -> dict[str, float]:
    duties: dict[str, float] = {}
    for exchanger in network.exchangers:
        if exchanger.kind.value != "hot_utility":
            continue
        name = exchanger.source_stream.split("@")[0]
        duties[name] = duties.get(name, 0.0) + sum(
            float(state.duty) for state in exchanger.period_states if state.active
        )
    return duties


@pytest.mark.solver
@pytest.mark.parametrize("placement", ["price", "temperature"])
def test_a_process_design_holds_a_capped_utility_to_its_cap(placement):
    # Process B needs 440 kW of heat; MPS is the cheapest level that reaches
    # its streams, but capped at 50 kW. Its design took all 440 kW of MPS.
    design = _site().design.heat_exchanger_network(
        zone="B",
        width=0,
        depth=0,
        options={"HENS_UTILITY_PLACEMENT": placement},
    )

    duties = _hot_utility_duties(design.selected_network)
    assert duties.get("Hot Utility.MPS", 0.0) <= 50.0 * (1 + 1e-6)
    assert duties.get("Hot Utility.LPS", 0.0) <= 50.0 * (1 + 1e-6)
    assert sum(duties.values()) == pytest.approx(440.0, rel=1e-6)


@pytest.mark.solver
def test_a_site_design_with_every_hot_utility_capped_has_a_network():
    # The site balance enforces the caps; with the process designs ignoring
    # them it had no solution and the design raised. On a site a cap is the
    # level's import capacity: steam raised by one process may run through
    # the level to another (raised by the review of #623).
    view = _site().design.total_site_heat_exchanger_network(
        width=1, depth=1, options=GREEDY_EVOLUTION
    )

    balances = view.selected_network.site["site_utility_balance"]["balances"]
    imported = {row["level"]: row["imported"] for row in balances}
    for level in ("HPS", "MPS", "LPS"):
        assert imported[level] <= 50.0 * (1 + 1e-6)
