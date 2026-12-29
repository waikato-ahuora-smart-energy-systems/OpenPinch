"""A network design uses no chiller for the heat beyond a cooler's limit.

H1 gives 600 kW to C1 and the rest to air. H2 leaves at 31 degC, which water
at 20 can cool to, but water is limited to 300 kW. The other 600 kW go to the
default CU, as in the target: by hand 300 x 5 + 400 x 9 + 600 x 100 =
65.1 $/h, 540,330 $/y. The brine took them for 168,573 $/y (review finding
both-2; the user, 2026-12-28).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    LocalSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.period_fit import (
    with_stream_end_utilities,
)
from OpenPinch.analysis.heat_exchanger_networks.site.levels import (
    site_utility_system,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import arrays as arrays_module
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting._stage import (
    with_default_utilities,
)
from OpenPinch.contracts.synthesis.task import HeatExchangerNetworkSynthesisTask
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.support.scipy_nlp import scipy_fixed_structure_model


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


def _stream(name, supply, target, heat_flow, zone="P") -> dict:
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat_flow,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price, **limit) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
        **limit,
    }


def _problem(
    limit=300.0, end=31.0, water=(20.0, 25.0), sink=(110.0, 600.0), **options
) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 160.0, 60.0, 1000.0),
                _stream("H2", 45.0, end, 900.0),
                _stream("C1", 50.0, *sink),
            ],
            "utilities": [
                _utility("ST", "Hot", 250.0, 249.0, 40.0),
                _utility("CW", "Cold", *water, 5.0, maximum_heat_flow=limit),
                _utility("AIR", "Cold", 35.0, 40.0, 9.0),
                _utility("BR", "Cold", 0.0, 5.0, 15.0),
            ],
            "options": options,
        },
        project_name="P",
    )


def _held(problem, approach=10.0, **at_hand):
    prepared = problem_to_solver_arrays(problem, approach, **at_hand)
    streams = prepared.axis_maps["hot_process_streams"]
    # Without the array no chiller is held.
    heat = prepared.arrays.get(
        "chiller_heat_period", np.full((2, len(streams)), np.inf)
    )
    return {name.split(".")[-1]: list(heat[:, s]) for name, s in streams.items()}


def test_each_stream_may_give_a_chiller_the_heat_no_other_cooler_reaches():
    # Water cools H2 to 30 degC at 10 K. Below that the 20 K to 10 degC, of 35
    # in all, are out of its reach.
    assert _held(_problem()) == {"H1": [0.0], "H2": [0.0]}
    assert _held(_problem(end=10.0))["H2"] == [pytest.approx(900.0 * 20.0 / 35.0)]


def test_a_chiller_serves_a_stream_that_may_not_meet_the_water():
    # Air stops above H2, and the match with the water is forbidden.
    problem = _problem(HENS_FORBIDDEN_MATCHES=[["H2", "CW"]])

    assert _held(problem)["H2"] == [pytest.approx(900.0)]


def test_water_is_cold_enough_wherever_it_starts_cold_enough():
    # H2 cannot warm the water to its outlet, 38 degC, but H1 can.
    assert _held(_problem(water=(15.0, 38.0)))["H2"] == [0.0]


def test_the_streams_share_the_targets_chiller_where_an_outlet_is_in_the_way():
    # C1 takes all of H1, and H2 alone cannot warm the water to 38 degC: with
    # no limit on it, the target gives all 900 kW to the brine.
    problem = _problem(water=(15.0, 38.0), sink=(170.0, 1200.0))

    arrays = problem_to_solver_arrays(problem, 10.0).arrays

    assert list(arrays.get("chiller_rest_period", ())) == [pytest.approx(900.0)]


def _network(brine=600.0):
    """The plant that cools H2 with the water and the brine."""
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1)],
        coolers=[
            ("P.H1", "Cold Utility.AIR"),
            ("P.H2", "Cold Utility.CW"),
            ("P.H2", "Cold Utility.BR"),
        ],
        stage_count=1,
    )
    duties = (600.0, 400.0, 900.0 - brine, brine)
    return SimpleNamespace(
        exchangers=[
            SimpleNamespace(
                source_stream=e.source_stream,
                sink_stream=e.sink_stream,
                period_states=[SimpleNamespace(duty=duty)],
            )
            for e, duty in zip(network.exchangers, duties, strict=True)
        ]
    )


def test_the_duty_a_network_takes_from_its_chillers_is_read_from_it():
    duties = arrays_module.chiller_duties_of(_problem(), _network())

    assert duties == {"Cold Utility.BR": {"P.H2": (600.0,)}}


def test_a_stream_may_keep_what_the_network_at_hand_gives_a_chiller():
    held = _held(_problem(), chilled={"Cold Utility.BR": {"P.H2": (250.0,)}})

    assert held == {"H1": [0.0], "H2": [250.0]}


def _model(arrays, **options) -> StageWiseModel:
    return StageWiseModel(
        name="chiller",
        framework="ESM",
        solver="highs",
        solver_arrays=arrays,
        stages=2,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="utility costs",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        **options,
    )


def _offered(flags, model, utility="Cold Utility.BR") -> list[bool]:
    position = model.solver_arrays.axis_maps["cold_utilities"][utility]
    return [bool(np.any(row[position])) for row in flags]


def test_a_model_offers_no_chiller_to_a_stream_that_may_give_it_nothing():
    # H2 ends at 31 degC, which water reaches; at 10 degC only brine does.
    model = _model(problem_to_solver_arrays(_problem(), 10.0))
    cold = _model(problem_to_solver_arrays(_problem(end=10.0), 10.0))

    assert _offered(model.z_cu_feasible, model) == [False, False]
    assert _offered(cold.z_cu_feasible, cold) == [False, True]


def test_a_model_offers_no_chiller_between_the_stages_either():
    model = _model(problem_to_solver_arrays(_problem(), 10.0), staged_utilities=True)

    assert _offered(model.z_cs_allowed, model) == [False, False]


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_step_on_a_network_moves_no_heat_to_the_chiller():
    # The network gives the brine 250 kW of H2 and water takes 300, so CU has
    # 350, though the brine costs a sixth of it.
    chilled = {"Cold Utility.BR": {"P.H2": (250.0,)}}
    model = _model(problem_to_solver_arrays(_problem(), 10.0, chilled=chilled))

    model.optimise(False)

    assert model.mSuccess == 1
    axis = model.solver_arrays.axis_maps["cold_utilities"]
    h2 = [model._active_binary_value(q) for q in model.Q_c_by_period[0][1]]
    assert h2[axis["Cold Utility.BR"]] <= 250.0 + 1e-3
    assert h2[axis["Cold Utility.CU"]] == pytest.approx(350.0, abs=1e-2)


def _plant(*coolers_of_h2) -> dict:
    coolers = [("H1", "AIR"), *(("H2", utility) for utility in coolers_of_h2)]
    return {
        "recovery": [{"hot": "H1", "cold": "C1", "stage": 1, "area": 30.0, "id": "E1"}],
        "heaters": [],
        "coolers": [
            {"stream": stream, "utility": utility, "area": 40.0, "id": f"C{k}"}
            for k, (stream, utility) in enumerate(coolers)
        ],
    }


@pytest.fixture
def _scipy(monkeypatch):
    original = module.FixedStructureDutyExecutor
    factory = scipy_fixed_structure_model()
    monkeypatch.setattr(
        module,
        "FixedStructureDutyExecutor",
        lambda request: original(request, model_factory=factory),
    )


def _cooling_of_h2(network) -> dict[str, float]:
    return {
        e.sink_stream.split(".")[-1]: e.period_states[0].duty
        for e in network.exchangers
        if e.kind.value == "cold_utility" and e.source_stream.endswith("H2")
    }


@pytest.mark.usefixtures("_scipy")
def test_duties_optimised_on_a_plant_move_no_heat_to_its_chiller():
    plant = _plant("CW", "CU", "BR")

    network = _problem().design.optimise_duties(plant, objective="cost")

    duties = _cooling_of_h2(network.selected_network)
    assert duties.get("BR", 0.0) == pytest.approx(0.0, abs=1.0)
    assert duties["CU"] == pytest.approx(600.0, abs=1.0)


@pytest.mark.usefixtures("_scipy")
def test_a_plant_keeps_the_chiller_duty_it_records():
    # The brine cooler is too small for all of H2, so the plant runs CU too.
    # It may go on with as much brine as it has, and no more.
    drawing = _plant("BR", "CU")
    drawing["coolers"][1]["area"] = 30.0
    plant = _problem().design.optimise_duties(drawing, objective="rating")
    recorded = _cooling_of_h2(plant.selected_network)["BR"]

    network = _problem().design.optimise_duties(
        plant.selected_network, objective="cost"
    )

    assert 100.0 < recorded < 800.0
    duties = _cooling_of_h2(network.selected_network)
    assert duties.get("BR", 0.0) == pytest.approx(recorded, rel=1e-3)


def test_a_fit_sets_the_default_beside_a_chiller_that_is_held():
    # A chiller that may take nothing is no way out for H2.
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1)],
        coolers=[("P.H2", "Cold Utility.CW"), ("P.H2", "Cold Utility.BR")],
        stage_count=1,
    )

    padded = with_stream_end_utilities(_problem(), network)

    coolers = {(e.source_stream, e.sink_stream) for e in padded.exchangers}
    assert ("P.H2", "Cold Utility.CU") in coolers


def _step(**settings) -> HeatExchangerNetworkSynthesisTask:
    return HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=2,
        seed_network_index=0,
        settings=settings,
    )


def test_a_seeded_step_is_told_what_its_seed_takes_from_a_chiller():
    [told] = with_default_utilities([_step()], [_network()], _problem())

    assert told.settings.get("chillers") == {"Cold Utility.BR": {"P.H2": (600.0,)}}


def test_a_seeded_step_may_keep_what_its_seed_takes_from_a_chiller():
    step = _step(chillers={"Cold Utility.BR": {"P.H2": (600.0,)}})

    built = LocalSynthesisExecutor()._build_problem(
        step, problem=_problem(), parent_outcomes={}
    )

    heat = built.solver_arrays.arrays["chiller_heat_period"]
    assert heat.tolist() == [pytest.approx([0.0, 600.0])]


def test_a_site_holds_its_chiller_in_the_periods_the_water_has_a_limit():
    limit = {"values": [5000.0, 300.0], "unit": "kW"}
    problem = _problem(limit, PROBLEM_PERIOD_IDS=["a", "b"])

    levels = site_utility_system(problem_to_solver_arrays(problem, 10.0)).levels

    assert {level.name: level.held_periods for level in levels.levels} == {
        "ST": (),
        "CW": (),
        "AIR": (),
        "BR": (1,),
        "CU": (),
    }


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
def test_a_design_sends_the_heat_beyond_the_waters_limit_to_the_default():
    problem = _problem()

    network = problem.design.heat_exchanger_network(
        dt_cont_multipliers=[1.0]
    ).selected_network

    assert network.utility_cost == pytest.approx(540_330.0, rel=1e-3)
    assert "BR" not in _cooling_of_h2(network)


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
@pytest.mark.parametrize(("order", "last"), [("price", "CU"), ("temperature", "BR")])
def test_a_design_cools_beyond_the_waters_limit_as_the_target_does(order, last):
    # By temperature the next colder utility, the brine, takes H2's 600 kW.
    problem = _problem(DIRECT_UTILITY_ORDER=order)
    problem.target.direct_heat_integration()
    target = {
        u.name: float(u.heat_flow.value)
        for u in problem.master_zone.cold_utilities
        if float(u.heat_flow.value) > 0.0
    }

    network = problem.design.heat_exchanger_network(
        dt_cont_multipliers=[1.0]
    ).selected_network

    assert target == pytest.approx({"AIR": 400.0, "CW": 300.0, last: 600.0})
    assert _cooling_of_h2(network) == pytest.approx(
        {name: duty for name, duty in target.items() if name != "AIR"}, abs=1e-2
    )
