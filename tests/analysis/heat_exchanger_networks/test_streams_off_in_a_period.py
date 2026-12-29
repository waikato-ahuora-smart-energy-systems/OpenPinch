"""A stream that carries no heat in a period, beside or as one in segments."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
    free_streams,
    heat_pump_block,
)
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
    FreeStream,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
    profile_from_solver_arrays,
)

PERIODS = ("base", "low", "high")


def _available(solver: str) -> bool:
    try:
        backend.require_solver_backend(solver)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _stream(name: str, *points, duties, cut: bool = False) -> dict:
    """A stream from the first of ``points`` to the last, of one line, or cut
    in two of the same line at the middle one."""
    supply, middle, target = points
    record = {"zone": "P", "name": name, "dt_cont": 5.0, "htc": 1.0}

    def piece(start, end, share):
        heats = [duty * share for duty in duties]
        ends = {"t_supply": start, "t_target": end}
        return {**ends, "heat_flow": {"values": heats, "unit": "kW"}}

    if not cut:
        return {**record, **piece(supply, target, 1.0)}
    share = (supply - middle) / (supply - target)
    return {
        **record,
        "segments": [
            piece(supply, middle, share),
            piece(middle, target, 1.0 - share),
        ],
    }


def _problem(*streams, limited_steam: float | None = None) -> PinchProblem:
    """The streams with steam and water, and ``limited_steam`` kW at most of
    a second steam, cheaper and cooler."""

    def utility(name, kind, supply, target, price):
        ends = {"t_supply": supply, "t_target": target, "price": price}
        return {"name": name, "type": kind, "dt_cont": 5.0, "htc": 1.0, **ends}

    cooler = utility("Low", "Hot", 180.0, 179.0, 20.0)
    cooler["maximum_heat_flow"] = limited_steam
    return PinchProblem(
        source={
            "streams": list(streams),
            "utilities": [
                utility("Steam", "Hot", 260.0, 259.0, 40.0),
                utility("Water", "Cold", 15.0, 25.0, 5.0),
                *([] if limited_steam is None else [cooler]),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": list(PERIODS),
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 1.0, 1.0],
                "HENS_DT_CONT_MULTIPLIERS": [1.0],
                "HENS_MAX_PARALLEL": 1,
            },
        }
    )


def _heat(network, stream: str) -> list[float]:
    """The heat a network moves to or from ``stream`` in each period."""
    return [
        sum(
            unit.state(period).duty
            for unit in network.exchangers
            if f"P.{stream}" in unit.exchanger_id
        )
        for period in PERIODS
    ]


@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
def test_a_stream_off_in_a_period_is_designed_beside_one_in_segments() -> None:
    problem = _problem(
        _stream("Hot", 200.0, 120.0, 60.0, duties=[1400.0, 1400.0, 1500.0], cut=True),
        _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 0.0, 1000.0]),
    )

    network = problem.design.pinch_design().selected_network

    assert _heat(network, "Cold") == pytest.approx([900.0, 0.0, 1000.0], abs=1e-3)
    assert _heat(network, "Hot") == pytest.approx([1400.0, 1400.0, 1500.0], abs=1e-3)


@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
def test_a_stream_in_segments_off_in_a_period_costs_what_its_one_line_does() -> None:
    def network(cut: bool):
        problem = _problem(
            _stream("Hot", 200.0, 120.0, 60.0, duties=[1400.0, 0.0, 1500.0], cut=cut),
            _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 900.0, 1000.0]),
        )
        return problem.design.pinch_design().selected_network

    segmented = network(cut=True)

    assert _heat(segmented, "Hot") == pytest.approx([1400.0, 0.0, 1500.0], abs=1e-3)
    assert _heat(segmented, "Cold") == pytest.approx([900.0, 900.0, 1000.0], abs=1e-3)
    assert segmented.total_annual_cost == pytest.approx(
        network(cut=False).total_annual_cost, rel=1e-4
    )


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs highspy and ipopt",
)
def test_an_evolved_network_leaves_a_stream_in_segments_off() -> None:
    problem = _problem(
        _stream("Hot", 200.0, 120.0, 60.0, duties=[1400.0, 0.0, 1500.0], cut=True),
        _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 900.0, 1000.0]),
        _stream("Cool", 30.0, 60.0, 80.0, duties=[500.0, 500.0, 500.0]),
    )
    seed = problem.design.pinch_design().selected_network

    network = problem.design.network_evolution(seed).selected_network

    assert "evolution" in network.method
    assert _heat(network, "Hot") == pytest.approx([1400.0, 0.0, 1500.0], abs=1e-2)
    assert _heat(network, "Cold") == pytest.approx([900.0, 900.0, 1000.0], abs=1e-2)


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs highspy and ipopt",
)
def test_two_heaters_rest_at_the_end_of_a_stream_in_segments_that_is_off() -> None:
    problem = _problem(
        _stream("Hot", 120.0, 100.0, 60.0, duties=[600.0, 600.0, 600.0]),
        _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 0.0, 1000.0], cut=True),
        limited_steam=200.0,
    )
    seed = problem.design.pinch_design().selected_network

    network = problem.design.network_evolution(seed).selected_network

    heaters = [u for u in network.exchangers if u.exchanger_id.startswith("hot-util")]
    assert "evolution" in network.method
    assert len(heaters) == 2
    assert _heat(network, "Cold") == pytest.approx([900.0, 0.0, 1000.0], abs=1e-2)


@pytest.mark.synthesis
@pytest.mark.skipif("not _available('highs')", reason="needs highspy")
def test_a_stream_enters_at_its_first_segment_with_heat() -> None:
    # A vapour that arrives saturated has no superheat to give: from 200 degC
    # in two periods, and from 120 degC in the other, as if written so there.
    def network(low_supply: float, low_superheat: float, low_condensate: float):
        def segment(supply, target, duties):
            ends = {"t_supply": supply, "t_target": target}
            return {**ends, "heat_flow": {"values": duties, "unit": "kW"}}

        corner = 120.0 if low_supply == 200.0 else 90.0
        middle = {"values": [120.0, corner, 120.0], "unit": "degC"}
        supply = {"values": [200.0, low_supply, 200.0], "unit": "degC"}
        hot = {
            **{"zone": "P", "name": "Hot", "dt_cont": 5.0, "htc": 1.0},
            "segments": [
                segment(supply, middle, [800.0, low_superheat, 800.0]),
                segment(middle, 60.0, [600.0, low_condensate, 600.0]),
            ],
        }
        cold = _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 900.0, 1000.0])
        return _problem(hot, cold).design.pinch_design().selected_network

    rested = network(200.0, 0.0, 600.0)
    written = network(120.0, 300.0, 300.0)

    assert _heat(rested, "Hot") == pytest.approx([1400.0, 600.0, 1400.0], abs=1e-3)
    assert rested.total_annual_cost == pytest.approx(written.total_annual_cost)
    # The recovery unit is as large as its 525 kW of the other period needs.
    areas = [[unit.area for unit in n.exchangers] for n in (rested, written)]
    assert areas[0] == pytest.approx(areas[1])


@pytest.mark.solver
@pytest.mark.synthesis
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs highspy and ipopt",
)
def test_a_period_with_a_segment_at_rest_counts_in_an_exchangers_area() -> None:
    # Without its superheat the vapour enters at 120 degC in one period. The
    # 600 kW between 120 to 60 and 40 to 80 degC need 41.59 m2 at 0.5 kW/m2/K,
    # by hand. The area was the largest of the other two periods, 21.40 m2,
    # so no margin could be put on the design (review finding rating-1).
    def segment(supply, target, duties):
        ends = {"t_supply": supply, "t_target": target}
        return {**ends, "heat_flow": {"values": duties, "unit": "kW"}}

    hot = {
        **{"zone": "P", "name": "Hot", "dt_cont": 5.0, "htc": 1.0},
        "segments": [
            segment(200.0, 120.0, [800.0, 0.0, 800.0]),
            segment(120.0, 60.0, [600.0, 600.0, 600.0]),
        ],
    }
    cold = _stream("Cold", 40.0, 70.0, 100.0, duties=[900.0, 900.0, 900.0])

    for margin in ({}, {"overdesign_percentage": 0}):
        network = (
            _problem(hot, cold).design.heat_exchanger_network(**margin).selected_network
        )

        (recovery,) = (
            unit for unit in network.exchangers if unit.exchanger_id.startswith("reco")
        )
        assert recovery.area == pytest.approx(41.59, abs=0.05)
        assert network.total_annual_cost == pytest.approx(62_850.6, rel=1e-3)


@pytest.mark.parametrize(
    ("resting", "line"),
    [
        (0, [(120.0, 119.0), (119.0, 60.0)]),
        # The first reaches over the gap: its heat is no hotter than it is.
        (1, [(200.0, 119.0), (119.0, 60.0)]),
        (2, [(200.0, 120.0), (120.0, 119.0)]),
    ],
)
def test_a_segment_without_heat_is_not_on_its_streams_line(resting, line) -> None:
    corners = [200.0, 120.0, 119.0, 60.0]
    segments = [
        {
            "t_supply": corners[k],
            "t_target": corners[k + 1],
            "heat_flow": {
                "values": [500.0, 0.0 if k == resting else 500.0, 500.0],
                "unit": "kW",
            },
        }
        for k in range(3)
    ]
    problem = _problem(
        {"zone": "P", "name": "Hot", "dt_cont": 5.0, "htc": 1.0, "segments": segments},
        _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 900.0, 1000.0]),
    )

    arrays = problem_to_solver_arrays(problem, 10.0)

    ends = [arrays.arrays[f"T_h_{end}_period"][1, 0] - 273.15 for end in ("in", "out")]
    assert ends == pytest.approx([line[0][0], line[-1][1]])
    profile = profile_from_solver_arrays(
        arrays, side="hot", parent_index=0, period_index=1
    )
    assert profile.temperatures_in - 273.15 == pytest.approx([a for a, _ in line])
    assert profile.temperatures_out - 273.15 == pytest.approx([b for _, b in line])
    assert profile.duties == pytest.approx([500.0, 500.0])


def test_a_free_tail_rests_in_a_period_its_stream_is_off_in() -> None:
    # A level of a free cascade may be off in a period the machine runs in:
    # its stream has no tail to move there, and gives no heat.
    hot = _stream("Hot", 200.0, 120.0, 60.0, duties=[1400.0, 0.0, 1500.0], cut=True)
    problem = _problem(
        {**hot, "heat_pump": {"machine": "HP", "role": "condenser"}},
        _stream("Cold", 40.0, 100.0, 160.0, duties=[900.0, 900.0, 1000.0]),
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    model = StageWiseModel(
        name="tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"P.Hot": FreeStream(tail=(0.01, 20.0))},
    )
    index = arrays.axis_maps["hot_process_streams"]["P.Hot"]

    assert free_streams.duty(model, "hot", 1, index) == 0.0
    assert free_streams.solved_point(model)["P.Hot"][1] == (0.0, 1.0, 0.0)


@pytest.mark.solver
@pytest.mark.skipif("not _available('ipopt-pyomo')", reason="needs ipopt")
@pytest.mark.parametrize("side", ["hot", "cold"])
def test_a_match_on_a_free_tail_has_no_area_where_its_stream_is_off(side) -> None:
    # The solve succeeded, then the area step cut a profile without heat out
    # of the resting stream and stopped (Codex review of #875).
    backend.require_solver_backend("ipopt-pyomo")
    duties = [1400.0, 0.0, 1500.0]
    if side == "hot":
        moving = _stream("Moving", 200.0, 120.0, 60.0, duties=duties, cut=True)
        partner = _stream("Partner", 40.0, 90.0, 110.0, duties=[4000.0] * 3)
    else:
        moving = _stream("Moving", 20.0, 40.0, 60.0, duties=duties, cut=True)
        partner = _stream("Partner", 200.0, 120.0, 90.0, duties=[4000.0] * 3)
    role = "condenser" if side == "hot" else "evaporator"
    problem = _problem(
        {**moving, "heat_pump": {"machine": "HP", "role": role}}, partner
    )
    model = StageWiseModel(
        name="tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"P.Moving": FreeStream(tail=(0.01, 5.0))},
    )

    model.optimise(False)

    assert model.mSuccess == 1
    areas = [model.area_r_by_period[n][0][0][0] for n in range(3)]
    assert areas[1] == 0.0
    assert min(areas[0], areas[2]) > 10.0


@pytest.mark.parametrize("side", ["hot", "cold"])
def test_a_machines_work_does_not_follow_the_outlet_of_a_level_at_rest(side) -> None:
    # Nothing holds the outlet of a level that carries no heat, and each
    # level's subcooling and superheat counts on the whole machine's work.
    duties = [1400.0, 0.0, 1500.0]
    down, up = (200.0, 120.0, 60.0), (20.0, 40.0, 60.0)
    points, others = (down, up) if side == "hot" else (up, down)
    moving = _stream("Moving", *points, duties=duties, cut=True)
    partner = _stream("Partner", *others, duties=[900.0] * 3)
    role = "condenser" if side == "hot" else "evaporator"
    problem = _problem(
        {**moving, "heat_pump": {"machine": "HP", "role": role}}, partner
    )
    model = StageWiseModel(
        name="tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"P.Moving": FreeStream(tail=(0.01, 5.0))},
    )
    index = model.solver_arrays.axis_maps[f"{side}_process_streams"]["P.Moving"]
    local = SimpleNamespace(subcooling=(3.0,), superheat=(3.0,))
    read = heat_pump_block._subcooling if side == "hot" else heat_pump_block._superheat

    assert read(model, 1, (index,), local) == (3.0,)
