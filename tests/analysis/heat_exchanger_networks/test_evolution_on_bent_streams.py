"""Network evolution on streams that condense or boil.

Its models have no integers: a segmented stream follows one segment's line at
a time, and a kink inside a match is held by a cut added once a solution
crosses there.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import warm_start
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)

# H1 180/120/119/60 degC: 600, 1,000 and 590 kW.
HEATS = np.array([0.0, 600.0, 1600.0, 2190.0])


class _Value:
    """A Pyomo-shaped variable."""

    def __init__(self, value: float, ub: float = 2190.0) -> None:
        self.value = value
        self.fixed = False
        self.lb = 0.0
        self.ub = ub

    def is_variable_type(self) -> bool:
        return True

    def set_value(self, value, skip_validation: bool = False) -> None:
        self.value = value


def _mapping(coordinate: _Value, active_segment: int) -> dict:
    return {
        "heat_coordinate": coordinate,
        "profile": SimpleNamespace(
            segment_index_at_heat=lambda heat: int(
                np.searchsorted(HEATS[1:-1], heat, side="left")
            )
        ),
        "selectors": [_Value(float(index == active_segment)) for index in range(3)],
        "active_segment": active_segment,
    }


def test_a_second_first_solve_starts_from_the_heat_positions_of_its_seed():
    # The seed gives 600 kW in H1's first stage and 1,087.5 kW in its second;
    # a new model spreads the stream's 2,190 kW evenly: 1,095 and 2,190 kW.
    supply, first, second = _Value(0.0, 0.0), _Value(1095.0), _Value(2190.0)
    branches = [_Value(1095.0), _Value(2190.0)]
    mappings = [
        _mapping(position, segment)
        for position, segment in ((first, 1), (second, 2), *zip(branches, (1, 2)))
    ]
    owner = SimpleNamespace(
        N_periods=1,
        S=2,
        I=1,
        J=1,
        z_allowed=[[[1, 1]]],
        Q_r_by_period=[[[[_Value(600.0), _Value(1087.5)]]]],
        X_by_period=[[[[_Value(1.0), _Value(1.0)]]]],
        Y_by_period=[[[[_Value(1.0), _Value(1.0)]]]],
        Q_coordinate_h_by_period=[[[supply, first, second]]],
        Q_coordinate_h_out_x_by_period=[[[branches]]],
        Q_coordinate_c_by_period=[[[None, None, None]]],
        Q_coordinate_c_out_y_by_period=[[[[None, None]]]],
        _piecewise_active_mappings=mappings,
    )

    warm_start.start_heat_positions(owner)

    assert [first.value, second.value] == pytest.approx([600.0, 1687.5])
    assert [branch.value for branch in branches] == pytest.approx([600.0, 1687.5])
    assert [mapping["active_segment"] for mapping in mappings] == [0, 2, 0, 2]
    assert [
        [selector.value for selector in mapping["selectors"]] for mapping in mappings
    ] == [[1, 0, 0], [0, 0, 1]] * 2


def _available(solver: str) -> bool:
    try:
        backend.require_solver_backend(solver)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _available('ipopt-pyomo')", reason="needs ipopt")
@pytest.mark.parametrize("kink", [400.0, 500.0, 700.0])
def test_a_match_with_a_cut_at_a_kink_may_go_idle(monkeypatch, kink) -> None:
    # The match takes its 1,000 kW stream from 500 kW on. With the kink at or
    # before that, it had to keep 50 kW (Codex review of #875): the rounded
    # share of its heat before the kink is a hair below 0, its bound.
    from OpenPinch.analysis.heat_exchanger_networks.models._base import (
        interior_approach,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import PyomoModel

    backend.require_solver_backend("ipopt-pyomo")
    model = PyomoModel()
    leaves = model.Var(value=800.0, lb=500.0, ub=1000.0)
    curve = SimpleNamespace(total_duty=1000.0, heat_at_temperature=lambda _t: kink)
    straight = SimpleNamespace(_cold_parent_segmented=lambda *_args: False)
    for name, stub in {
        "_modelled_curve": lambda *_args: curve,
        "_branch_heats": lambda *_args: (500.0, leaves),
        "_branch_ends": lambda *_args: (180.0, 120.0, 40.0, 100.0),
        "_piecewise": straight,
    }.items():
        monkeypatch.setattr(interior_approach, name, stub)
    interior_approach._partner_beside(
        SimpleNamespace(m=model), 0, 0, 0, 0, "hot", 120.0
    )
    model.Minimize(leaves)

    run = backend.solve_pyomo_model(model, solver_name="ipopt-pyomo")

    assert run.failure_reason is None
    assert leaves.value == pytest.approx(500.0, abs=1e-3)


def _latent_case(boils: bool) -> PinchProblem:
    """A hot stream that gives 1,000 kW between 120 and 119 degC beside a cold
    stream of one line; or the same case in a mirror at 120 degC, whose cold
    stream boils."""

    def at(temperature: float) -> float:
        return 240.0 - temperature if boils else temperature

    def piece(supply: float, target: float, duty: float) -> dict:
        ends = {"t_supply": at(supply), "t_target": at(target)}
        return {**ends, "heat_flow": duty, "htc": 1.0}

    def utility(name: str, side: str, ends, price: float, htc: float) -> dict:
        kind = side if not boils else {"Hot": "Cold", "Cold": "Hot"}[side]
        temperatures = dict(zip(("t_supply", "t_target"), map(at, ends)))
        own = {"name": name, "type": kind, "price": price, "htc": htc}
        return {**own, **temperatures, "dt_cont": 5.0}

    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "P",
                    "name": "Latent",
                    "dt_cont": 5.0,
                    "segments": [
                        piece(180.0, 120.0, 600.0),
                        piece(120.0, 119.0, 1000.0),
                        piece(119.0, 60.0, 590.0),
                    ],
                },
                {
                    "zone": "P",
                    "name": "Line",
                    "dt_cont": 5.0,
                    **piece(40.0, 160.0, 1800.0),
                },
            ],
            "utilities": [
                utility("Dear", "Hot", (260.0, 259.9), 40.0, 5.0),
                utility("Cheap", "Cold", (20.0, 25.0), 5.0, 1.0),
            ],
            "options": {"HENS_DT_CONT_MULTIPLIERS": [0.75], "HENS_MAX_PARALLEL": 1},
        }
    )


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs highspy and ipopt",
)
@pytest.mark.parametrize("boils", [False, True], ids=["condensing", "boiling"])
def test_a_latent_stream_gives_heat_down_to_the_least_approach(boils) -> None:
    """One exchanger may run from end to end of both streams' overlap. By hand
    the partner is 1.875 K (a quarter of 0.75 x 10 K) short of the kink when
    1,771.9 kW have passed, and the network costs 58,594 $/y; the pinch design
    recovers 1,687.5 kW in two exchangers for 89,590 $/y."""
    problem = _latent_case(boils)
    seeds = [
        outcome.network
        for outcome in problem.design.pinch_design().result.ranked_networks
    ]

    network = problem.design.network_evolution(seeds).selected_network

    recovered = sum(
        exchanger.state().duty
        for exchanger in network.exchangers
        if exchanger.exchanger_id.startswith("recovery:")
    )
    assert recovered == pytest.approx(1771.9, abs=1.0)
    assert network.total_annual_cost == pytest.approx(58_594.0, rel=1e-3)
