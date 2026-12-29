"""Sliding-temperature utilities sliced at the streams they must reach.

A heater runs its utility over the utility's whole range, so hot water
(90 to 70 C) cannot heat a stream entering above 85 C with a 5 K approach.
Slicing the utility at each stream's supply plus approach, with the slices
in series, lets a stream use the slices it can reach.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver import (
    pinch_design_decomposition as decomposition_module,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
    sliced_decomposition,
    with_utility_slices,
)
from tests.analysis.heat_exchanger_networks.test_pdm_level_targets import _process

D_TMIN = 10.0
HW = "Hot Utility.HW"


def _highs_available() -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
    )

    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


needs_highs = pytest.mark.skipif("not _highs_available()", reason="needs highspy")


@pytest.fixture(scope="module")
def hospital():
    return _process("Hospital[S]")


@pytest.fixture(scope="module")
def arrays(hospital):
    return problem_to_solver_arrays(hospital, D_TMIN)


def _hot_axis(arrays) -> list[str]:
    return list(arrays.utility_identities["hot_utilities"])


def test_hot_water_splits_where_cooking_and_sterilisation_need_it(arrays):
    sliced = with_utility_slices(arrays)

    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    hot_water = [name for name, (parent, _f) in slices.items() if parent == HW]
    index = [sliced.axis_maps["hot_utilities"][name] for name in hot_water]
    inlets = sliced.arrays["T_hu_in_period"][0][index] - 273.15
    outlets = sliced.arrays["T_hu_out_period"][0][index] - 273.15
    # Sterilisation enters at 82 C and Cooking at 80 C, each 5 K short: the
    # streams' own contribution, with nothing added for hot water's zero.
    np.testing.assert_allclose(inlets, [90.0, 87.0, 85.0], atol=1e-9)
    np.testing.assert_allclose(outlets, [87.0, 85.0, 70.0], atol=1e-9)
    fractions = [slices[name][1] for name in hot_water]
    np.testing.assert_allclose(fractions, [0.15, 0.1, 0.75], atol=1e-9)


def test_steam_and_every_other_utility_property_is_kept(arrays):
    sliced = with_utility_slices(arrays)

    steam = [name for name in _hot_axis(arrays) if name != HW]
    for name in steam:
        old = arrays.axis_maps["hot_utilities"][name]
        new = sliced.axis_maps["hot_utilities"][name]
        for key in ("T_hu_in_period", "T_hu_out_period", "hu_cost_period"):
            assert sliced.arrays[key][0][new] == arrays.arrays[key][0][old]
    parent = arrays.axis_maps["hot_utilities"][HW]
    for name in _hot_axis(sliced):
        if name.startswith(HW + "@"):
            new = sliced.axis_maps["hot_utilities"][name]
            for key in ("T_hu_cont_period", "htc_hu_period", "hu_cost_period"):
                assert sliced.arrays[key][0][new] == arrays.arrays[key][0][parent]


def test_a_problem_with_no_cut_is_returned_as_it_is():
    from tests.analysis.heat_exchanger_networks.test_pdm_staged_levels import (
        HEATING,
        _problem,
    )

    arrays = problem_to_solver_arrays(_problem(HEATING), D_TMIN)

    assert with_utility_slices(arrays) is arrays


def test_each_slice_takes_its_share_of_the_levels_target(hospital, arrays):
    sliced = with_utility_slices(arrays)
    decomposition = decomposition_module.build_pinch_design_decomposition(
        hospital, D_TMIN, pinch_location="above"
    )

    result = sliced_decomposition(decomposition, sliced)

    assert result.hot_utility_identities == tuple(_hot_axis(sliced))
    before = dict(
        zip(
            decomposition.hot_utility_identities,
            decomposition.period_targets[0].hot_utility_level_targets,
        )
    )
    after = dict(
        zip(
            result.hot_utility_identities,
            result.period_targets[0].hot_utility_level_targets,
        )
    )
    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    for name, duty in after.items():
        parent, fraction = slices.get(name, (name, 1.0))
        assert duty == pytest.approx(before[parent] * fraction, rel=1e-12)
    assert sum(after.values()) == pytest.approx(sum(before.values()), rel=1e-12)


def _pdm(problem, **kwargs):
    from OpenPinch.analysis.heat_exchanger_networks.models.problem import (
        InternalHeatExchangerNetworkProblem,
    )

    return InternalHeatExchangerNetworkProblem(
        solver_arrays=problem_to_solver_arrays(problem, D_TMIN),
        name="sliced-pdm",
        framework="PDM",
        solver="highs",
        dTmin=D_TMIN,
        minimisation_goal="total utility",
        pinch_decompositions={
            location: decomposition_module.build_pinch_design_decomposition(
                problem, D_TMIN, pinch_location=location
            )
            for location in ("above", "below")
        },
        staged_utilities=True,
        hold_utility_levels=True,
        **kwargs,
    )


def _utility_duties(network) -> dict[str, float]:
    from OpenPinch.domain.enums import HeatExchangerKind

    duties: dict[str, float] = {}
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.RECOVERY:
            continue
        utility = (
            exchanger.source_stream
            if exchanger.kind is HeatExchangerKind.HOT_UTILITY
            else exchanger.sink_stream
        )
        duties[utility] = duties.get(utility, 0.0) + exchanger.state().duty
    return duties


@needs_highs
@pytest.mark.parametrize("heuristic_network_limit", [0, 3], ids=["milp", "heuristic"])
def test_hospital_holds_hot_water_at_its_target_through_slices(
    hospital, heuristic_network_limit, caplog
):
    from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
        verify_network_feasibility,
    )

    decomposition = decomposition_module.build_pinch_design_decomposition(
        hospital, D_TMIN, pinch_location="above"
    )
    pdm = _pdm(hospital, heuristic_network_limit=heuristic_network_limit)

    with caplog.at_level("WARNING"):
        case = pdm.get_solution(print_output=False)

    assert case is not None, getattr(pdm, "solution_failure_reason", None)
    assert "utility levels" not in caplog.text
    network = pdm.extract_network(run_id="sliced-pdm")
    duties = _utility_duties(network)
    targets = dict(
        zip(
            decomposition.hot_utility_identities,
            decomposition.period_targets[0].hot_utility_level_targets,
        )
    )
    # Slices are reported under their parent utility.
    assert duties.get(HW, 0.0) == pytest.approx(targets[HW], rel=1e-6)
    assert all("@" not in name for name in duties)
    assert len({e.exchanger_id for e in network.exchangers}) == len(network.exchangers)
    assert verify_network_feasibility(network) == ()


def _slice_duties(model, sliced) -> dict[str, float]:
    """Each hot utility slice's duty in period 0, stream-end and staged."""
    from OpenPinch.analysis.heat_exchanger_networks.models._base.values import _value

    names = list(sliced.utility_identities["hot_utilities"])
    duties = dict.fromkeys(names, 0.0)
    for row in model.Q_h_by_period[0]:
        for u, duty in enumerate(row):
            duties[names[u]] += _value(duty)
    for row in getattr(model, "Q_hs_by_period", [[]])[0]:
        for u, by_k in enumerate(row):
            duties[names[u]] += sum(_value(duty) for duty in by_k)
    return duties


@needs_highs
def test_slices_run_in_series_when_the_levels_are_not_held(hospital, arrays):
    """Priced freely, a slice still takes only its share of its utility."""
    from dataclasses import replace

    from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
        PinchDecompModel,
    )

    sliced = with_utility_slices(arrays)
    # Hot water the cheapest, so the side uses its slices.
    costs = sliced.arrays["hu_cost_period"].copy()
    for name, index in sliced.axis_maps["hot_utilities"].items():
        if name.startswith(HW + "@"):
            costs[:, index] = 1.0
    sliced = replace(sliced, arrays=sliced.arrays | {"hu_cost_period": costs})
    model = PinchDecompModel(
        name="above-sliced",
        framework="PDM",
        solver="highs",
        solver_arrays=sliced,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0,
        minimisation_goal="hot utility",
        non_isothermal_model=False,
        integers=True,
        tol=1e-3,
        pinch_loc="above",
        pinch_decomposition=sliced_decomposition(
            decomposition_module.build_pinch_design_decomposition(
                hospital, D_TMIN, pinch_location="above"
            ),
            sliced,
        ),
        stage_selection="automated",
    )
    model.optimise(False)
    assert model.mSuccess == 1

    duties = _slice_duties(model, sliced)
    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    total = sum(duties[name] for name in slices)
    assert total > 1.0
    for name, (_parent, share) in slices.items():
        assert duties[name] == pytest.approx(total * share, abs=1e-6)


def _couenne_available() -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
    )

    try:
        backend.require_solver_backend("couenne")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _couenne_available()", reason="needs couenne")
def test_a_stage_wise_task_takes_on_its_parents_slices(hospital):
    from OpenPinch.analysis.heat_exchanger_networks.models.problem import (
        InternalHeatExchangerNetworkProblem,
    )

    pdm = _pdm(hospital)
    assert pdm.get_solution(print_output=False) is not None
    tdm = InternalHeatExchangerNetworkProblem(
        solver_arrays=problem_to_solver_arrays(hospital, D_TMIN),
        name="sliced-tdm",
        framework="TDM",
        solver="couenne",
        dTmin=D_TMIN,
        minimisation_goal="total cost",
        parent=pdm,
    )

    tdm.load_model()

    assert tdm.solver_arrays.utility_identities == pdm.solver_arrays.utility_identities
    assert tdm.case.NHU == pdm.case.NHU


@needs_highs
def test_slicing_can_be_turned_off(hospital):
    """Off, each heater runs its utility over the utility's whole range."""
    from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
        utility_slices,
    )

    pdm = _pdm(hospital, utility_slicing=False)

    pdm.load_model()

    assert not utility_slices(pdm.solver_arrays)
    assert HW in pdm.solver_arrays.utility_identities["hot_utilities"]


@pytest.mark.parametrize("option", [True, False])
def test_the_workflow_reads_slicing_from_the_configuration(option):
    from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
        LocalSynthesisExecutor,
    )
    from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
        workflow_settings_from_problem,
    )
    from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
        build_pinch_design_method_tasks,
    )
    from tests.analysis.heat_exchanger_networks.test_minimum_unit_pdm import (
        _pinch_problem,
    )

    pinch = _pinch_problem({"HENS_UTILITY_SLICES": option})
    task = build_pinch_design_method_tasks(workflow_settings_from_problem(pinch))[0]

    built = LocalSynthesisExecutor(print_output=False)._build_problem(
        task, problem=pinch, parent_outcomes={}
    )

    assert built.utility_slicing is option


def _renamed(arrays, old: str, new: str):
    """``arrays`` with hot utility ``old`` named ``new``."""
    from dataclasses import replace

    identities = {
        axis: [new if name == old else name for name in names]
        for axis, names in arrays.utility_identities.items()
    }
    axis_maps = {
        axis: {(new if name == old else name): index for name, index in names.items()}
        for axis, names in arrays.axis_maps.items()
    }
    return replace(arrays, utility_identities=identities, axis_maps=axis_maps)


def test_named_slices_cut_a_utility_where_its_labels_say(arrays):
    from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
        with_named_slices,
    )

    sliced = with_named_slices(arrays, {"hot": {f"{HW}@90-87.1"}})

    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    assert slices[f"{HW}@90-87.1"][0] == HW
    assert slices[f"{HW}@87.1-70"][0] == HW


def test_a_utility_that_one_unit_runs_on_whole_is_kept_beside_its_slices(arrays):
    """A condenser's coolers in a row are one, on the whole of their water, while
    another cooler of the network stays on a slice of it."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
        slice_labels,
        with_named_slices,
    )
    from OpenPinch.domain.enums import HeatExchangerKind

    heaters = [
        SimpleNamespace(
            kind=HeatExchangerKind.HOT_UTILITY,
            source_stream=HW,
            sink_stream=stream,
            exchanger_id=f"hot-utility:{named}->{stream}",
        )
        for named, stream in ((HW, "Laundry"), (f"{HW}@90-87.1", "Cooking"))
    ]

    kept = with_named_slices(arrays, slice_labels(heaters))

    water = kept.axis_maps["hot_utilities"]
    ends = {
        name: (
            kept.arrays["T_hu_in_period"][0][index] - 273.15,
            kept.arrays["T_hu_out_period"][0][index] - 273.15,
        )
        for name, index in water.items()
        if name.startswith(HW)
    }
    assert ends == {
        HW: pytest.approx((90.0, 70.0)),
        f"{HW}@90-87.1": pytest.approx((90.0, 87.1)),
        f"{HW}@87.1-70": pytest.approx((87.1, 70.0)),
    }


def test_a_utility_named_with_an_at_sign_is_not_taken_for_a_slice(arrays):
    """Utility names may hold ``@``: a slice's parent is the longest
    utility name its label starts with, and a label that is itself a
    utility's name is no slice."""
    from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
        with_named_slices,
    )

    plant = _renamed(arrays, HW, f"{HW}@plant")

    assert with_named_slices(plant, {"hot": {f"{HW}@plant"}}) is plant
    sliced = with_named_slices(plant, {"hot": {f"{HW}@plant@90-87.1"}})
    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    assert slices[f"{HW}@plant@90-87.1"][0] == f"{HW}@plant"


def test_a_held_level_counts_its_slices():
    """The fit's padding names a sliced unit by its slice; the level hold
    counts it under its parent."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
        _level_holds,
    )
    from OpenPinch.domain.enums import HeatExchangerKind

    heater = SimpleNamespace(
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream=f"{HW}@90-87.1",
        sink_stream="Site.C1",
    )
    request = SimpleNamespace(level_targets={HW: (40.0,)})

    holds = _level_holds(request, [heater], [("utility", 0)], [0])

    assert holds == (((0,), (40.0,)),)


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def test_a_cut_between_two_zero_contributions_keeps_the_pair_floor():
    """Hot water (90 to 70 C) and a cold stream entering at 80 C, both with
    no contribution: the water can serve the stream down to 80.1 C, the
    0.1 K floor of a pair, so that is where it is cut."""
    from OpenPinch.application.problem import PinchProblem

    def stream(name, t_supply, t_target, heat_flow):
        return {
            "zone": "Site/Plant",
            "name": name,
            "t_supply": _quantity(t_supply, "degC"),
            "t_target": _quantity(t_target, "degC"),
            "heat_flow": _quantity(heat_flow, "kW"),
            "dt_cont": _quantity(0.0, "delta_degC"),
            "htc": _quantity(1.0, "kW/m^2/degC"),
        }

    def utility(name, kind, t_supply, t_target):
        return {
            "name": name,
            "type": kind,
            "t_supply": _quantity(t_supply, "degC"),
            "t_target": _quantity(t_target, "degC"),
            "dt_cont": _quantity(0.0, "delta_degC"),
            "price": _quantity(10.0, "$/MWh"),
            "htc": _quantity(1.0, "kW/m^2/degC"),
        }

    problem = PinchProblem(
        {
            "streams": [
                stream("Hot", 60.0, 30.0, 100.0),
                stream("Cold", 80.0, 85.0, 100.0),
            ],
            "utilities": [
                utility("HW", "Hot", 90.0, 70.0),
                utility("CW", "Cold", 10.0, 15.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Plant", "type": "Process Zone"}],
            },
        }
    )

    sliced = with_utility_slices(problem_to_solver_arrays(problem, D_TMIN))

    slices = sliced.preparation["utility_slices"]["hot_utilities"]
    index = [sliced.axis_maps["hot_utilities"][name] for name in slices]
    inlets = sliced.arrays["T_hu_in_period"][0][index] - 273.15
    np.testing.assert_allclose(sorted(inlets, reverse=True), [90.0, 80.1], atol=1e-9)


def test_a_segmented_utility_beside_a_sliced_one_keeps_its_profile():
    """Hot water (130 to 80 C) is cut at a cold stream entering at 100 C. The
    oil beside it, 285 to 250 to 190 C, is not; it lost its first segment's
    end to the whole oil's, and no design could be made."""
    from OpenPinch.analysis.heat_exchanger_networks.solver.piecewise import (
        profile_from_solver_arrays,
    )
    from OpenPinch.application.problem import PinchProblem

    def stream(name, supply, target, duty):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 5.0,
        }

    oil = [(285.0, 250.0), (250.0, 190.0)]
    problem = PinchProblem(
        {
            "streams": [
                stream("C", 100.0, 190.0, 1080.0),
                stream("H", 210.0, 140.0, 350.0),
            ],
            "utilities": [
                {
                    "name": "OIL",
                    "type": "Hot",
                    "price": 28.0,
                    "segments": [
                        {"t_supply": supply, "t_target": target, "heat_flow": 500.0}
                        for supply, target in oil
                    ],
                },
                {
                    "name": "HW",
                    "type": "Hot",
                    "t_supply": 130.0,
                    "t_target": 80.0,
                    "price": 5.0,
                },
                {"name": "CW", "type": "Cold", "t_supply": 15.0, "t_target": 25.0},
            ],
        },
        project_name="P",
    )
    given = problem_to_solver_arrays(problem, D_TMIN)

    sliced = with_utility_slices(given)

    assert sliced is not given
    before, after = (
        profile_from_solver_arrays(
            arrays,
            side="hot_utility",
            parent_index=arrays.axis_maps["hot_utilities"]["Hot Utility.OIL"],
            period_index=0,
        )
        for arrays in (given, sliced)
    )
    assert after.identities == before.identities
    assert set(before.identities) <= set(sliced.axis_maps["hot_utility_segments"])
    np.testing.assert_allclose(after.temperatures_out, before.temperatures_out)
    np.testing.assert_allclose(after.duties, before.duties)
