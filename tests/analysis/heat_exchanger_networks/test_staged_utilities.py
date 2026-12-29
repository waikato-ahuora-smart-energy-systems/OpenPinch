"""Heaters and coolers between the stages of a stage-wise network.

A utility exchanger at a stream end can only serve the stream's hottest (or
coldest) span. A level that targeting assigns to a span between two
recovery matches needs a heater (or cooler) between the stages. With
``staged_utilities`` the stage-wise model offers one at every interior stage
boundary, in series between the stage it leaves and the stage it feeds.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.extraction.service import (
    extract_heat_exchanger_network,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base.values import _value
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
    evolution as stagewise_evolution,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind

D_TMIN = 10.0


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = pytest.mark.skipif(
    "not _highs_available()", reason="needs highspy and pyomo"
)


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, heat_flow):
    return {
        "zone": "Site/Plant",
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": (
            {"values": heat_flow, "unit": "kW"}
            if isinstance(heat_flow, list)
            else _quantity(heat_flow, "kW")
        ),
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


def _heating_problem(periods: int = 1) -> PinchProblem:
    """C1 (60 to 200 C) is heated by H2 low, H1 high, and 40 kW between.

    H1 (220 to 150 C) can heat C1 from 130 to 200 C and H2 (100 to 70 C)
    from 60 to 90 C. Between them C1 needs 40 kW from 90 to 130 C, which LPS
    (140 C) can give; at C1's hot end only HPS (250 C) can.
    """

    def flows(heat_flow):
        return heat_flow if periods == 1 else [heat_flow] * periods

    options = (
        {}
        if periods == 1
        else {"PROBLEM_PERIOD_IDS": [f"p{n}" for n in range(periods)]}
    )
    return PinchProblem(
        source={
            "options": options,
            "streams": [
                _stream("H1", 220.0, 150.0, flows(70.0)),
                _stream("H2", 100.0, 70.0, flows(30.0)),
                _stream("C1", 60.0, 200.0, flows(140.0)),
            ],
            "utilities": [
                _utility("LPS", "Hot", 140.0, 139.9, 20.0),
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Plant", "type": "Process Zone"}],
            },
        }
    )


def _solved(problem: PinchProblem, *, staged_utilities: bool) -> StageWiseModel:
    model = StageWiseModel(
        name="staged-utilities",
        framework="ESM",
        solver="highs",
        solver_arrays=problem_to_solver_arrays(problem, D_TMIN),
        stages=2,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="utility costs",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        **({"staged_utilities": True} if staged_utilities else {}),
    )
    model.optimise(False)
    assert model.mSuccess == 1
    return model


def _hot_utility_duties(model) -> dict[str, float]:
    """Each hot utility's duty (kW), stream-end and staged heaters together."""
    names = ("LPS", "HPS")
    duties = dict.fromkeys(names, 0.0)
    for row in model.Q_h_by_period[0]:
        for u, duty in enumerate(row):
            duties[names[u]] += _value(duty)
    for row in getattr(model, "Q_hs_by_period", [()])[0]:
        for u, by_stage in enumerate(row):
            duties[names[u]] += sum(_value(duty) for duty in by_stage)
    return duties


def test_without_staged_utilities_the_heat_comes_from_the_stream_end():
    duties = _hot_utility_duties(_solved(_heating_problem(), staged_utilities=False))

    assert duties["LPS"] == pytest.approx(0.0, abs=1e-6)
    assert duties["HPS"] == pytest.approx(40.0, rel=1e-6)


def test_a_staged_heater_serves_the_span_between_two_recovery_stages():
    model = _solved(_heating_problem(), staged_utilities=True)

    duties = _hot_utility_duties(model)
    assert duties["LPS"] == pytest.approx(40.0, rel=1e-6)
    assert duties["HPS"] == pytest.approx(0.0, abs=1e-6)
    (c1,) = range(model.J)
    assert _value(model.Q_hs_by_period[0][c1][0][1]) == pytest.approx(40.0, rel=1e-6)
    assert _value(model.T_c_mid_by_period[0][c1][1]) == pytest.approx(
        model.T_c_in_period[0][c1] + 30.0, abs=1e-6
    )
    assert _value(model.T_c_by_period[0][c1][1]) == pytest.approx(
        model.T_c_in_period[0][c1] + 70.0, abs=1e-6
    )


def _cooling_problem() -> PinchProblem:
    """H1 (200 to 60 C) heats C2 high, C1 low, and gives 40 kW between.

    H1 can heat C2 (160 to 190 C) from 200 to 170 C and C1 (50 to 120 C)
    from 130 to 60 C. Between them H1 gives 40 kW from 170 to 130 C, which
    the low-grade loop LPG (tempered water at 55 C) can take; at H1's cold end
    only cooling water can. Ambient is 30 C, so LPG (1 $/MWh) rejects to
    ambient, and the 20 C water is refrigeration, which costs its own price
    plus rejection.
    """
    return PinchProblem(
        source={
            "streams": [
                _stream("H1", 200.0, 60.0, 140.0),
                _stream("C1", 50.0, 120.0, 70.0),
                _stream("C2", 160.0, 190.0, 30.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250.0, 249.9, 40.0),
                _utility("LPG", "Cold", 55.0, 60.0, 1.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Plant", "type": "Process Zone"}],
            },
            "options": {"ENV_TEMPERATURE": 30.0},
        }
    )


def _cold_utility_duties(model) -> dict[str, float]:
    """Each cold utility's duty (kW), stream-end and staged coolers together."""
    names = ("LPG", "CW")
    duties = dict.fromkeys(names, 0.0)
    for row in model.Q_c_by_period[0]:
        for u, duty in enumerate(row):
            duties[names[u]] += _value(duty)
    for row in getattr(model, "Q_cs_by_period", [()])[0]:
        for u, by_stage in enumerate(row):
            duties[names[u]] += sum(_value(duty) for duty in by_stage)
    return duties


def test_without_staged_utilities_the_cooling_is_at_the_stream_end():
    duties = _cold_utility_duties(_solved(_cooling_problem(), staged_utilities=False))

    assert duties["LPG"] == pytest.approx(0.0, abs=1e-6)
    assert duties["CW"] == pytest.approx(40.0, rel=1e-6)


def test_a_staged_cooler_serves_the_span_between_two_recovery_stages():
    model = _solved(_cooling_problem(), staged_utilities=True)

    duties = _cold_utility_duties(model)
    assert duties["LPG"] == pytest.approx(40.0, rel=1e-6)
    assert duties["CW"] == pytest.approx(0.0, abs=1e-6)
    (h1,) = range(model.I)
    assert _value(model.Q_cs_by_period[0][h1][0][1]) == pytest.approx(40.0, rel=1e-6)
    assert _value(model.T_h_mid_by_period[0][h1][1]) == pytest.approx(
        model.T_h_in_period[0][h1] - 30.0, abs=1e-6
    )
    assert _value(model.T_h_by_period[0][h1][1]) == pytest.approx(
        model.T_h_in_period[0][h1] - 70.0, abs=1e-6
    )


def _level_out_of_reach_in_the_second_period(side: str) -> PinchProblem:
    """H1 leaves at 20 C, for water. Air at 35 C can take it from 60 to 45 C
    before that, 150 of its 400 kW, in the first period; in the second it
    enters at 45 C, 10 K from the air's supply, and gives its 250 kW to water.
    The heating case is its mirror image at 40 C, with C1 and a warm loop.
    """

    def at(value):
        return value if side == "cold" else 80.0 - value

    kind, other = ("Cold", "Hot") if side == "cold" else ("Hot", "Cold")
    bent = _stream("S1", at(60.0), at(20.0), [400.0, 250.0])
    bent["t_supply"] = {"values": [at(60.0), at(45.0)], "unit": "degC"}
    level = _utility("LEVEL", kind, at(35.0), at(40.0), 1.0)
    level["dt_cont"] = _quantity(5.0, "delta_degC")
    return PinchProblem(
        source={
            "options": {"PROBLEM_PERIOD_IDS": ["reached", "missed"]},
            "streams": [bent, _stream("S2", at(100.0), at(120.0), [100.0, 100.0])],
            "utilities": [
                level,
                _utility("FAR", kind, at(5.0), at(10.0), 10.0),
                _utility("OTHER", other, at(170.0), at(169.9), 40.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Plant", "type": "Process Zone"}],
            },
        }
    )


@pytest.mark.parametrize("side", ["cold", "hot"])
def test_a_staged_unit_rests_in_a_period_that_it_cannot_serve(side):
    # It was offered only where it fits in every period (review finding
    # limits-2), so the other level took all 400 kW of the first.
    model = _solved(
        _level_out_of_reach_in_the_second_period(side), staged_utilities=True
    )
    cold = side == "cold"
    duties = model.Q_cs_by_period if cold else model.Q_hs_by_period
    mids = model.T_h_mid_by_period if cold else model.T_c_mid_by_period
    ends = model.T_h_by_period if cold else model.T_c_by_period

    level = [sum(_value(row[1]) for row in duties[n][0]) for n in range(2)]
    assert level == pytest.approx([150.0, 0.0], abs=1e-6)
    drop = [abs(_value(mids[n][0][1]) - _value(ends[n][0][1])) for n in range(2)]
    assert drop == pytest.approx([15.0, 0.0], abs=1e-6)


def _couenne_available() -> bool:
    try:
        require_solver_binary("couenne", purpose="staged utility regression")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


# The solver lane: the unit lane has no Couenne (review finding 71).
@pytest.mark.solver
@pytest.mark.skipif("not _couenne_available()", reason="needs couenne")
@pytest.mark.parametrize("periods", [1, 2])
@pytest.mark.parametrize("goal", ["total cost", "variable total cost"])
def test_total_cost_prices_a_staged_heaters_area(goal, periods):
    model = StageWiseModel(
        name="staged-utilities-total-cost",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(_heating_problem(periods), D_TMIN),
        stages=2,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal=goal,
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        staged_utilities=True,
    )
    model.optimise(False)
    assert model.mSuccess == 1

    duties = _hot_utility_duties(model)
    assert duties["LPS"] == pytest.approx(40.0, rel=1e-4)
    assert duties["HPS"] == pytest.approx(0.0, abs=1e-4)
    (c1,) = range(model.J)
    assert model.area_hs[c1][0][1] > 0.0
    ok, reasons = model.verify()
    assert ok, reasons


def _network(model, problem):
    return extract_heat_exchanger_network(
        model, problem_to_solver_arrays(problem, D_TMIN), run_id="staged"
    )


def test_a_staged_heater_is_extracted_between_its_stages():
    problem = _heating_problem()
    network = _network(_solved(problem, staged_utilities=True), problem)

    heaters = [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY
    ]
    (heater,) = heaters
    # C1 has just left (1-based) stage 2, its colder stage.
    assert heater.exchanger_id.endswith(":S2")
    assert heater.stage == 2
    assert heater.source_stream.endswith("LPS")
    state = heater.state()
    assert state.duty == pytest.approx(40.0, rel=1e-6)
    assert state.sink_inlet_temperature == pytest.approx(90.0 + 273.15, abs=1e-6)
    assert state.sink_outlet_temperature == pytest.approx(130.0 + 273.15, abs=1e-6)
    (low_match,) = [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.RECOVERY
        and exchanger.source_stream.endswith("H2")
    ]
    assert low_match.state().sink_outlet_temperature == pytest.approx(
        90.0 + 273.15, abs=1e-6
    )
    assert verify_network_feasibility(network) == ()


def test_a_staged_cooler_is_extracted_between_its_stages():
    problem = _cooling_problem()
    network = _network(_solved(problem, staged_utilities=True), problem)

    (cooler,) = [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.COLD_UTILITY
    ]
    # H1 has just left stage 1, its hotter stage.
    assert cooler.exchanger_id.endswith(":S1")
    assert cooler.stage == 1
    assert cooler.sink_stream.endswith("LPG")
    state = cooler.state()
    assert state.duty == pytest.approx(40.0, rel=1e-6)
    assert state.source_inlet_temperature == pytest.approx(170.0 + 273.15, abs=1e-6)
    assert state.source_outlet_temperature == pytest.approx(130.0 + 273.15, abs=1e-6)
    (high_match,) = [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.RECOVERY
        and exchanger.sink_stream.endswith("C2")
    ]
    assert high_match.state().source_outlet_temperature == pytest.approx(
        170.0 + 273.15, abs=1e-6
    )
    assert verify_network_feasibility(network) == ()


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _relaxed_child(problem: PinchProblem) -> StageWiseModel:
    """A relaxed child, as evolution builds one; it solves with Ipopt.

    Ipopt stops at an interior point, so its duties are compared at
    ``rel=1e-4`` rather than the MILP solves' ``1e-6``.
    """
    return StageWiseModel(
        name="staged-utilities-child",
        framework="TDM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, D_TMIN),
        stages=2,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="utility costs",
        non_isothermal_model=False,
        integers=False,
        tol=1e-6,
        staged_utilities=True,
    )


@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
@pytest.mark.parametrize("periods", [1, 2])
def test_a_warm_start_carries_the_parents_staged_units(periods):
    problem = _heating_problem(periods)
    parent = StageWiseModel(
        name="staged-utilities-parent",
        framework="ESM",
        solver="highs",
        solver_arrays=problem_to_solver_arrays(problem, D_TMIN),
        stages=2,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="utility costs",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        staged_utilities=True,
    )
    parent.optimise(False)
    child = _relaxed_child(problem)

    child.set_initial_values_for_variables(parent)

    (c1,) = range(child.J)
    lps, hps = 0, 1
    assert _value(child.z_hs[c1][lps][1]) == pytest.approx(1.0)
    assert _value(child.z_hs[c1][hps][1]) == pytest.approx(0.0)
    for n in range(periods):
        assert _value(child.Q_hs_by_period[n][c1][lps][1]) == pytest.approx(
            40.0, rel=1e-6
        )
        assert _value(child.T_c_mid_by_period[n][c1][1]) == pytest.approx(
            _value(parent.T_c_mid_by_period[n][c1][1]), abs=1e-9
        )
    child.optimise(False)
    assert child.mSuccess == 1
    assert _hot_utility_duties(child)["LPS"] == pytest.approx(40.0, rel=1e-4)


@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_warm_start_from_an_unstaged_parent_switches_staged_units_off():
    problem = _heating_problem()
    parent = _solved(problem, staged_utilities=False)
    child = _relaxed_child(problem)

    child.set_initial_values_for_variables(parent)

    for row in child.z_hs:
        for by_k in row:
            for k in range(1, child.S):
                assert _value(by_k[k]) == pytest.approx(0.0)
    child.optimise(False)
    assert child.mSuccess == 1
    assert _hot_utility_duties(child)["HPS"] == pytest.approx(40.0, rel=1e-4)


@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_an_evolution_child_keeps_its_parents_staged_heater():
    parent = _solved(_heating_problem(), staged_utilities=True)
    (position,) = [
        (i, j, k)
        for i in range(parent.I)
        for j in range(parent.J)
        for k in range(parent.S)
        if _value(parent.Q_r_by_period[0][i][j][k]) > 1e-6 and k == 0
    ]

    child = stagewise_evolution._build_and_solve_evolution(
        parent,
        "plus",
        print_output=False,
        unit=0,
        prev_case=parent,
        position=position,
        z_allowed=parent.z_allowed,
    )

    assert child.mSuccess == 1
    assert child.staged_utilities
    assert _hot_utility_duties(child)["LPS"] == pytest.approx(40.0, rel=1e-4)


def test_searches_share_solved_children_only_with_the_same_staged_units():
    problem = _heating_problem()
    staged = _solved(problem, staged_utilities=True)
    also_staged = _solved(problem, staged_utilities=True)
    unstaged = _solved(problem, staged_utilities=False)
    store: dict = {}

    shared = stagewise_evolution._shared_solved_topologies(staged, store)

    assert stagewise_evolution._shared_solved_topologies(also_staged, store) is shared
    assert stagewise_evolution._shared_solved_topologies(unstaged, store) is not shared


def test_a_forbidden_cooler_is_not_offered_as_a_staged_unit():
    # HENS_FORBIDDEN_MATCHES held stream-end coolers off a pair, but a staged
    # cooler of the same pair was still offered (PR #668 review): with LPG
    # forbidden on H1, its 40 kW goes to cooling water at the stream end.
    problem = _cooling_problem()
    problem.update_options({"HENS_FORBIDDEN_MATCHES": [["H1", "LPG"]]})

    duties = _cold_utility_duties(_solved(problem, staged_utilities=True))

    assert duties["LPG"] == pytest.approx(0.0, abs=1e-6)
    assert duties["CW"] == pytest.approx(40.0, rel=1e-6)


# A stream no utility can finish: one utility a side, each stream with 5 K.
_OUT_OF_REACH = {
    # Steam at 205 degC heats C2 (90 to 200) to 197.5; H1 (220) finishes it.
    "heating": (
        [
            _stream("H1", 220.0, 60.0, 1600.0),
            _stream("H2", 150.0, 40.0, 1650.0),
            _stream("C1", 20.0, 180.0, 3200.0),
            _stream("C2", 90.0, 200.0, 1980.0),
        ],
        [
            _utility("Steam", "Hot", 205.0, 204.0, 40.0),
            _utility("CW", "Cold", 15.0, 25.0, 5.0),
        ],
        HeatExchangerKind.HOT_UTILITY,
        1930.0,
    ),
    # Water from 35 degC cools H1 (220 to 40) to 42.5; C1 (20) finishes it.
    "cooling": (
        [
            _stream("H1", 220.0, 40.0, 3600.0),
            _stream("H2", 150.0, 60.0, 1620.0),
            _stream("C1", 20.0, 180.0, 1600.0),
            _stream("C2", 90.0, 200.0, 1650.0),
        ],
        [
            _utility("Steam", "Hot", 260.0, 259.0, 40.0),
            _utility("CW", "Cold", 35.0, 45.0, 5.0),
        ],
        HeatExchangerKind.COLD_UTILITY,
        1970.0,
    ),
}


@pytest.mark.synthesis
@pytest.mark.parametrize("side", list(_OUT_OF_REACH))
def test_a_stream_its_utility_cannot_finish_takes_it_before_its_last_match(side):
    # The target is met with the utility given. A design had units on that
    # utility at the stream's end alone, where it cannot reach, and so none.
    streams, utilities, kind, duty = _OUT_OF_REACH[side]
    problem = PinchProblem(
        source={"streams": streams, "utilities": utilities}, project_name="Site"
    )

    network = problem.design.heat_exchanger_network(width=0, depth=0).selected_network

    assert sum(
        float(e.state().duty) for e in network.exchangers if e.kind is kind
    ) == pytest.approx(duty)


@pytest.mark.synthesis
def test_only_the_side_with_such_a_stream_takes_units_between_its_stages():
    from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
        LocalSynthesisExecutor,
    )
    from OpenPinch.contracts.synthesis.task import HeatExchangerNetworkSynthesisTask

    streams, utilities, _kind, _duty = _OUT_OF_REACH["heating"]
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run", method="pinch_design_method", dt_cont_multiplier=1.0
    )
    problem = LocalSynthesisExecutor()._build_problem(
        task,
        problem=PinchProblem(
            source={"streams": streams, "utilities": utilities}, project_name="Site"
        ),
        parent_outcomes={},
    )

    problem.get_solution(print_output=False)

    assert problem.above.staged_utilities
    assert not problem.below.staged_utilities
