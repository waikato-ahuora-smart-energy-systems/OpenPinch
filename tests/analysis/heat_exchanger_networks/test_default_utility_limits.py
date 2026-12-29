"""What each stream may take from a default utility beside given ones.

A step on a network at hand keeps its matches, so the total the target leaves
the default may leave it no network. There each stream is held to the heat no
given utility reaches on it, or to what the network already takes (review of
#874: an evolution moved all of a dearer steam's duty to the default).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
    DutyOptimisationRequest,
    fixed_network_structure,
)
from OpenPinch.analysis.heat_exchanger_networks.models._base import (
    default_utilities,
)
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    equations,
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
    sides_with_a_stream_out_of_reach,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.domain.enums import HeatExchangerKind
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _evolution_available() -> bool:
    try:
        require_solver_binary("ipopt", purpose="network evolution")
    except MissingSynthesisSolverError:
        return False
    return _highs_available()


def _stream(name, supply, target, cp):
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_capacity_flowrate": cp,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "dt_cont": 5.0,
        "price": price,
        "htc": 1.0,
    }


def _arrays(steam=250.0, approach=10.0, taken=None, glide=1.0):
    # Steam at 250 degC heats C1 to 240 at 10 K, which leaves 40 kW of it to
    # the default HU, and C2 to its end.
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 150.0, 60.0, 10.0),
                _stream("C1", 100.0, 250.0, 4.0),
                _stream("C2", 80.0, 200.0, 5.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", steam, steam - glide, 120.0),
                _utility("CW", "Cold", 20.0, 30.0, 10.0),
            ],
        },
        project_name="P",
    )
    return problem_to_solver_arrays(
        problem, approach, target_approach=approach, taken=taken
    )


def _model(arrays, approach=10.0, **options) -> StageWiseModel:
    return StageWiseModel(
        name="default-utilities",
        framework="ESM",
        solver="highs",
        solver_arrays=arrays,
        stages=2,
        dTmin=approach,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="utility costs",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        **options,
    )


def test_a_stream_a_given_utility_finishes_takes_no_more_than_the_network_does():
    # C1's end is out of the steam's reach and a step on a network has no
    # units between its stages: the default alone serves C1, without a limit.
    # Steam finishes C2, whose network takes 30 kW of the default.
    arrays = _arrays(taken={"Hot Utility.HU": {"P.C2": [30.0]}})

    limits = list(default_utilities.stream_limits(_model(arrays), "hot"))

    assert limits == [([1], 0, pytest.approx(30.0))]


def test_a_step_on_a_network_is_held_stream_by_stream_not_to_the_targets_rest():
    # The network takes 90 kW of the default, more than the 40 the target
    # leaves it: held to the target's rest, the step could not keep its seed.
    arrays = _arrays(taken={"Hot Utility.HU": {"P.C2": [90.0]}})
    model = _model(arrays, staged_utilities=True)

    assert not default_utilities.held_to_the_rest(model, "hot")


def test_a_default_the_target_does_not_need_keeps_what_the_network_takes():
    # At 2 K steam at 255 degC serves C1 and C2 to their ends, so the target
    # leaves the default nothing. The network at hand gives C2 90 kW of it.
    arrays = _arrays(255.0, 2.0, taken={"Hot Utility.HU": {"P.C2": [90.0]}})

    limits = list(default_utilities.stream_limits(_model(arrays, 2.0), "hot"))

    assert limits == [([0], 0, 0.0), ([1], 0, pytest.approx(90.0))]


def test_streams_share_the_targets_rest_where_an_outlet_is_in_the_way():
    # Hot oil that leaves at 140 degC would take the place of H1's heat: the
    # target leaves the default 740 kW, of which 40 are beyond the oil's
    # supply. No stream's own reach shows the rest, so they share it.
    model = _model(_arrays(taken={}, glide=110.0))

    limits = list(default_utilities.limits_beside_given(model, "hot", [0, 1]))

    assert limits == [([0, 1], 0, pytest.approx(740.0))]


def test_a_stream_the_model_moves_has_no_limit_on_the_default():
    # The arrays' limit is for the duty the stream had. The model may turn
    # C1's up by half, and the heat beyond the steam's reach with it.
    box = FreeStream(scale=(1.0, 1.5))
    arrays = _arrays(255.0, 2.0, taken={"Hot Utility.HU": {"P.C1": [20.0]}})
    model = _model(arrays, 2.0, free_streams={"P.C1": box})

    limits = list(default_utilities.stream_limits(model, "hot"))

    assert limits == [([1], 0, 0.0)]


def test_a_model_offers_no_default_to_a_stream_that_may_take_nothing_from_it():
    # Steam serves all of C2. A unit held to nothing would still be offered
    # to the solver, with its cost and an area of zero over zero.
    model = _model(_arrays(taken={}))
    hu = model.solver_arrays.axis_maps["hot_utilities"]["Hot Utility.HU"]

    assert [row[hu] for row in model.z_hu_feasible] == [1, 0]


def test_a_model_offers_no_staged_default_where_the_stream_may_take_nothing():
    model = _model(_arrays(taken={}), staged_utilities=True)
    hu = model.solver_arrays.axis_maps["hot_utilities"]["Hot Utility.HU"]

    assert [any(row[hu]) for row in model.z_hs_allowed] == [True, False]


def test_a_given_utility_taken_out_as_idle_still_holds_the_default(monkeypatch):
    # A solve that leaves the steam on C1 idle is made again without it. The
    # default then stood alone on C1 and took over what recovery had served.
    arrays = _arrays(taken={})
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C2", 1)],
        heaters=[
            ("P.C1", "Hot Utility.HU"),
            ("P.C1", "Hot Utility.HPS"),
            ("P.C2", "Hot Utility.HPS"),
        ],
        coolers=["P.H1"],
        cold_utility="Cold Utility.CW",
        stage_count=1,
    )
    [idle] = [
        position
        for position, e in enumerate(network.exchangers)
        if (e.source_stream, e.sink_stream) == ("Hot Utility.HPS", "P.C1")
    ]
    structure = fixed_network_structure(
        DutyOptimisationRequest(network=network, objective="cost"),
        arrays.axis_maps,
        excluded=frozenset({idle}),
    )
    held = []
    owner = SimpleNamespace(
        **arrays.arrays,
        spec=structure.spec,
        N_periods=1,
        tol=1e-6,
        q_u=[[0.0] * len(structure.spec.utilities)],
        _at_least=lambda most, _duties: held.append(most),
    )
    monkeypatch.setattr(equations, "utility_off", lambda *_args: False)

    equations._default_utility_limits(owner)

    assert held == [pytest.approx(40.0, abs=0.1)]


def _cooler_duties(network) -> dict[str, list[float]]:
    duties: dict[str, list[float]] = {}
    for e in network.exchangers:
        if e.kind is HeatExchangerKind.COLD_UTILITY:
            name = e.sink_stream.rsplit(".", 1)[-1]
            own = [float(state.duty) for state in e.period_states]
            before = duties.get(name, [0.0] * len(own))
            duties[name] = [a + b for a, b in zip(before, own)]
    return duties


@pytest.mark.parametrize(
    ("cap", "offered"),
    [(None, False), (50_000.0, False), ([50_000.0, 100.0], True), (100.0, True)],
)
def test_a_cap_above_all_the_heat_a_utility_could_serve_brings_in_no_default(
    cap, offered
):
    # Steam at 180 $/MWh serves all of C1; a cap of 50 MW gave its 1,200 kW
    # to the cheaper default (review of #874).
    steam = _utility("HPS", "Hot", 300.0, 299.0, 180.0)
    if cap is not None:
        value = {"values": cap} if isinstance(cap, list) else {"value": cap}
        steam["maximum_heat_flow"] = value | {"unit": "kW"}
    hot = {"values": [2.0, 3.0], "unit": "kW/delta_degC"}
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 60.0, 40.0, hot),
                _stream("C1", 80.0, 200.0, 10.0),
            ],
            "utilities": [steam, _utility("CW", "Cold", 20.0, 30.0, 10.0)],
            "options": {"PROBLEM_PERIOD_IDS": ["a", "b"]},
        },
        project_name="P",
    )

    arrays = problem_to_solver_arrays(problem, 10.0)

    assert ("Hot Utility.HU" in arrays.axis_maps["hot_utilities"]) is offered


def test_a_cap_that_cannot_bind_limits_a_default_as_no_cap_does():
    # Steam at 250 degC leaves 40 kW of C1 to the default HU either way.
    def limits(**cap):
        steam = _utility("HPS", "Hot", 250.0, 249.0, 120.0) | cap
        problem = PinchProblem(
            {
                "streams": [
                    _stream("H1", 150.0, 60.0, 10.0),
                    _stream("C1", 100.0, 250.0, 4.0),
                    _stream("C2", 80.0, 200.0, 5.0),
                ],
                "utilities": [steam, _utility("CW", "Cold", 20.0, 30.0, 10.0)],
            },
            project_name="P",
        )
        arrays = problem_to_solver_arrays(problem, 10.0)
        default = arrays.axis_maps["hot_utilities"]["Hot Utility.HU"]
        return arrays.arrays["Q_hu_backup_period"][:, default]

    assert limits() == pytest.approx([40.0])
    loose = {"value": 50_000.0, "unit": "kW"}
    assert limits(maximum_heat_flow=loose) == pytest.approx([40.0])


def test_a_stream_out_of_reach_in_the_second_period_alone_is_seen():
    # Steam at 205 degC finishes C1 at 190 and, at 10 K, not at 200; H1 can,
    # so the target leaves the default nothing.
    target = {"values": [190.0, 200.0], "unit": "degC"}
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 230.0, 60.0, 5.0),
                _stream("C1", 50.0, target, 10.0),
            ],
            "utilities": [
                _utility("ST", "Hot", 205.0, 204.9, 40.0),
                _utility("CW", "Cold", 20.0, 30.0, 12.0),
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["a", "b"]},
        },
        project_name="P",
    )

    arrays = problem_to_solver_arrays(problem, 10.0)

    assert sides_with_a_stream_out_of_reach(arrays) == {"above"}


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
def test_a_total_site_takes_no_more_of_a_default_than_its_streams_need():
    # Water at 35 degC cools Ha to 45 at 10 K, which leaves 60 kW of it. The
    # site took all its 1,680 kW of cooling from a default priced as the water.
    streams = [
        _stream("Ha", 180.0, 40.0, 12.0) | {"zone": "Site/A"},
        _stream("Ca", 70.0, 160.0, 9.0) | {"zone": "Site/A"},
        _stream("Hb", 140.0, 65.0, 18.0) | {"zone": "Site/B"},
        _stream("Cb", 55.0, 115.0, 9.0) | {"zone": "Site/B"},
    ]
    problem = PinchProblem(
        {
            "streams": streams,
            "utilities": [
                _utility("ST", "Hot", 220.0, 219.0, 40.0),
                _utility("CW", "Cold", 35.0, 45.0, 12.0),
            ],
            "options": {"COSTING_UTILITY_PRICE": 12.0},
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": z, "type": "Process Zone"} for z in "AB"],
            },
        },
        project_name="Site",
    )

    duties = _cooler_duties(
        problem.design.total_site_heat_exchanger_network(
            width=0, depth=1
        ).selected_network
    )

    assert duties["CW"][0] >= 1000.0
    assert duties.get("CU", [0.0])[0] <= 60.0 * (1.0 + 1e-3)


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
def test_a_network_fitted_to_every_period_takes_no_more_of_a_default():
    # Water at 35 degC cools H1 to 45 at 10 K: 40 and 55 kW are left. The
    # median design fitted to both periods took 720 and 1,170 kW of CU.
    flow = {"values": [8.0, 11.0], "unit": "kW/delta_degC"}
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 190.0, 40.0, flow),
                _stream("H2", 140.0, 65.0, 15.0),
                _stream("C1", 60.0, 170.0, 10.0),
            ],
            "utilities": [
                _utility("ST", "Hot", 220.0, 219.0, 40.0),
                _utility("CW", "Cold", 35.0, 45.0, 12.0),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["a", "b"],
                "COSTING_UTILITY_PRICE": 12.0,
            },
        },
        project_name="P",
    )

    duties = _cooler_duties(problem.design.heat_exchanger_network().selected_network)

    low, high = duties.get("CU", [0.0, 0.0])
    assert low <= 40.0 * (1.0 + 1e-3)
    assert high <= 55.0 * (1.0 + 1e-3)


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_step_on_a_network_moves_no_heat_to_a_cheaper_default():
    # HU costs 100 $/MWh and steam 120: without a limit HU heats C2 too.
    model = _model(_arrays(taken={"Hot Utility.HU": {"P.C2": [30.0]}}))

    model.optimise(False)

    assert model.mSuccess == 1
    hu = model.solver_arrays.axis_maps["hot_utilities"]["Hot Utility.HU"]
    assert model._active_binary_value(model.Q_h_by_period[0][1][hu]) <= 30.0 + 1e-4
