"""Designing a multiperiod HEN from one basis period, then fitting all periods.

A basis period is a derived single-period case: synthesis runs on it
unchanged, and the fit gives the network one area per exchanger over every
operating period, adding a heater or cooler at a stream end where a period
needs one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.application.workflows.case_derivation import single_period_case
from tests.analysis.heat_exchanger_networks.test_hen_period_handling import (
    _two_period_problem,
)


def _available(solver: str) -> bool:
    try:
        backend.require_solver_backend(solver)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _stream_values(problem, key: str) -> dict[str, float]:
    return {
        record["name"]: record[key].get("value", None)
        for record in problem.to_problem_json()["streams"]
    }


def test_a_single_period_case_holds_that_periods_data_alone():
    problem = _two_period_problem()

    peak = single_period_case(problem, "peak")

    assert list(peak.period_ids) == ["peak"]
    assert _stream_values(peak, "heat_flow")["Raw Milk"] == pytest.approx(3500.0)
    assert _stream_values(peak, "heat_capacity_flowrate")["Raw Milk"] == (
        pytest.approx(12.5)
    )


def test_a_single_period_case_has_that_periods_targets():
    problem = _two_period_problem()
    by_period = problem.target.all_periods.direct_heat_integration()

    for period_id in ("base", "peak"):
        derived = single_period_case(problem, period_id)
        derived.target.direct_heat_integration()
        expected = by_period[period_id].targets[0]
        actual = derived.results.targets[0]
        assert actual.Qh.value == pytest.approx(expected.Qh.value, rel=1e-9)
        assert actual.Qc.value == pytest.approx(expected.Qc.value, rel=1e-9)


def test_a_single_period_case_rejects_an_unknown_period():
    with pytest.raises(ValueError, match="unknown period 'night'"):
        single_period_case(_two_period_problem(), "night")


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_basis_period_design_fitted_to_all_periods_closes_every_balance():
    problem = _two_period_problem()
    basis = single_period_case(problem, "base")
    network = basis.design.heat_exchanger_network(width=0, depth=0).selected_network

    fitted = problem.design._fit_to_all_periods(network).selected_network

    heat_flows = {
        f"{record['zone'].rsplit('/', 1)[-1]}.{record['name']}": record["heat_flow"][
            "values"
        ]
        for record in problem.to_problem_json()["streams"]
    }
    for period, period_id in enumerate(("base", "peak")):
        duty = dict.fromkeys(heat_flows, 0.0)
        for exchanger in fitted.exchangers:
            state = next(s for s in exchanger.period_states if s.period_id == period_id)
            for stream in (exchanger.source_stream, exchanger.sink_stream):
                if stream in duty:
                    duty[stream] += state.duty
        for stream, values in heat_flows.items():
            assert duty[stream] == pytest.approx(values[period], rel=1e-4), (
                period_id,
                stream,
            )
    # One area per exchanger, for both periods.
    assert all(exchanger.area is not None for exchanger in fitted.exchangers)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"design_basis": "all", "period_id": "base"}, "period_id"),
        ({"design_basis": "period"}, "needs a period_id"),
        ({"design_basis": "busiest"}, "design_basis"),
    ],
)
def test_a_contradictory_or_unknown_design_basis_is_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        _two_period_problem().design.heat_exchanger_network(**arguments)


def test_the_all_periods_basis_targets_every_period_first(monkeypatch):
    # The fake executor has no multiperiod networks, so stop at the dispatch.
    from OpenPinch.analysis.heat_exchanger_networks import service

    class Dispatched(Exception):
        pass

    def stop(problem, settings, **kwargs):
        raise Dispatched

    monkeypatch.setattr(service, "execute_open_hens_method", stop)
    problem = _two_period_problem()

    with pytest.raises(Dispatched):
        problem.design.heat_exchanger_network(design_basis="all")

    assert set(problem.period_results) == {"base", "peak"}


def test_the_multiperiod_method_is_gone():
    assert not hasattr(
        _two_period_problem().design, "multiperiod_heat_exchanger_network"
    )


def test_a_saved_multiperiod_design_reads_as_the_all_periods_basis():
    from OpenPinch.domain.analysis import AnalysisProvenance

    provenance = AnalysisProvenance(
        owner_id="owner",
        method_id="design.multiperiod_heat_exchanger_network",
        zone_address="Site",
        period_ids=("base", "peak"),
        input_fingerprint="0" * 64,
        effective_settings_json='{"HENS_SEARCH_DEPTH": 1}',
    )

    assert provenance.method_id == "design.heat_exchanger_network"
    assert provenance.effective_settings["HENS_DESIGN_BASIS"] == "all"
    assert provenance.effective_settings["HENS_SEARCH_DEPTH"] == 1


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_period_id_designs_on_that_period_and_fits_every_period():
    problem = _two_period_problem()

    view = problem.design.heat_exchanger_network(width=0, depth=0, period_id="peak")

    provenance = view.result.provenance
    assert provenance.method_id == "design.heat_exchanger_network"
    assert provenance.period_ids == ("base", "peak")
    assert provenance.effective_settings["HENS_DESIGN_BASIS"] == "period"
    assert provenance.effective_settings["basis_period_id"] == "peak"
    assert problem.results.design.provenance == provenance
    periods = {
        state.period_id
        for exchanger in view.selected_network.exchangers
        for state in exchanger.period_states
    }
    assert periods == {"base", "peak"}


def _periods_problem(raw_milk_scales, weights, cip_heat_flows=None):
    """Yee and Grossmann's four streams over several periods.

    Raw Milk's heat flow and CP scale per period; CIP Water's heat flow can be
    set per period (0 for a period it does not run).
    """
    import json

    from OpenPinch.application.problem import PinchProblem
    from tests.analysis.heat_exchanger_networks.test_hen_period_handling import (
        FOUR_STREAM_JSON,
    )

    payload = json.loads(FOUR_STREAM_JSON.read_text(encoding="utf-8"))
    ids = [f"p{n}" for n in range(len(weights))]
    for record in payload["streams"]:
        for key, value in list(record.items()):
            if isinstance(value, dict) and isinstance(value.get("value"), int | float):
                base = value["value"]
                values = [base] * len(ids)
                if record["name"] == "Raw Milk" and key in (
                    "heat_flow",
                    "heat_capacity_flowrate",
                ):
                    values = [base * scale for scale in raw_milk_scales]
                if (
                    record["name"] == "CIP Water"
                    and key == "heat_flow"
                    and cip_heat_flows
                ):
                    values = list(cip_heat_flows)
                record[key] = {"unit": value["unit"], "values": values}
        if record["name"] == "CIP Water" and cip_heat_flows:
            record["heat_capacity_flowrate"] = None
    payload["options"] = {
        key: value
        for key, value in payload["options"].items()
        if not key.startswith("HENS_SOLVER")
        and key not in ("HENS_DT_CONT_MULTIPLIERS", "HENS_OUTPUT_FOLDER")
    } | {
        "PROBLEM_PERIOD_IDS": ids,
        "PROBLEM_PERIOD_WEIGHTS": list(weights),
        "HENS_OUTPUT_FORMATS": [],
        "HENS_MAX_PARALLEL": 1,
    }
    return PinchProblem(source=payload, project_name="periods")


def _stream(basis, name):
    return next(stream for stream in basis.streams if stream.name == name)


def test_a_median_basis_takes_each_streams_weighted_median():
    # Raw Milk at 1.0, 1.2 and 1.5 times, weighted 0.2, 0.5 and 0.3: the
    # weighted median is the middle period's 1.2.
    problem = _periods_problem([1.0, 1.2, 1.5], [0.2, 0.5, 0.3])

    basis = problem.design.design_basis()

    assert basis.design_basis == "median"
    (cluster,) = basis.clusters
    assert cluster.period_ids == ("p0", "p1", "p2")
    assert cluster.weight_share == pytest.approx(1.0)
    assert _stream(basis, "Raw Milk").quantities["heat_flow"] == pytest.approx(3360.0)
    assert _stream(basis, "HT Flash").quantities["t_supply"] == pytest.approx(590.0)


def test_a_case_file_with_null_options_has_a_basis():
    """As ``process_mvr.json`` says: it ended in a TypeError."""
    from OpenPinch.application.problem import PinchProblem

    source = PinchProblem("process_mvr.json").to_problem_json()
    source["options"] = None

    basis = PinchProblem(source).design.design_basis()

    assert basis.design_basis == "median"


def test_a_one_member_cluster_is_its_period():
    problem = _periods_problem([1.0, 1.2, 1.5], [0.2, 0.5, 0.3])

    basis = problem.design.design_basis(basis_clusters=3)

    # The heaviest cluster is the heaviest period, p1, on its own.
    chosen = basis.clusters[basis.basis_cluster]
    assert chosen.period_ids == ("p1",) and chosen.medoid == "p1"
    assert _stream(basis, "Raw Milk").quantities["heat_flow"] == pytest.approx(3360.0)
    assert _stream(basis, "Raw Milk").quantities["t_target"] == pytest.approx(370.0)


def test_a_zero_weight_period_joins_no_cluster():
    problem = _periods_problem([1.0, 1.2, 9.0], [0.5, 0.5, 0.0])

    basis = problem.design.design_basis(basis_clusters=2)

    assert {p for cluster in basis.clusters for p in cluster.period_ids} == {
        "p0",
        "p1",
    }


def test_a_stream_off_in_most_of_the_cluster_is_left_out():
    # CIP Water runs only in p0, 30 % of the weight: under the 50 % default.
    problem = _periods_problem(
        [1.0, 1.0, 1.0], [0.3, 0.4, 0.3], cip_heat_flows=[1200.0, 0.0, 0.0]
    )

    basis = problem.design.design_basis()

    cip = _stream(basis, "CIP Water")
    assert not cip.included
    assert cip.active_share == pytest.approx(0.3)


def test_a_multiperiod_design_defaults_to_the_median_basis():
    problem = _two_period_problem()

    assert problem.design._design_basis(None, None) == "median"
    assert problem.design._design_basis(None, "base") == "period"


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_median_basis_design_serves_every_period():
    problem = _periods_problem([1.0, 1.2, 1.5], [0.2, 0.5, 0.3])

    view = problem.design.heat_exchanger_network(width=0, depth=0)

    provenance = view.result.provenance
    assert provenance.effective_settings["HENS_DESIGN_BASIS"] == "median"
    assert provenance.effective_settings["basis_period_ids"] == ["p0", "p1", "p2"]
    assert provenance.period_ids == ("p0", "p1", "p2")
    periods = {
        state.period_id
        for exchanger in view.selected_network.exchangers
        for state in exchanger.period_states
    }
    assert periods == {"p0", "p1", "p2"}


def test_a_cluster_of_one_period_warns():
    problem = _periods_problem([1.0, 1.2, 1.5], [0.2, 0.5, 0.3])

    with pytest.warns(RuntimeWarning, match="clusters with one period"):
        problem.design.design_basis(basis_clusters=3)


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_every_cluster_as_a_candidate_is_never_costlier_than_the_heaviest():
    def cost(candidates):
        problem = _periods_problem([1.0, 1.1, 1.6, 1.7], [0.3, 0.3, 0.2, 0.2])
        problem.update_options(
            {"HENS_BASIS_CLUSTERS": 2, "HENS_BASIS_CANDIDATES": candidates}
        )
        view = problem.design.heat_exchanger_network(width=0, depth=0)
        return view.selected_network.total_annual_cost

    assert cost("all") <= cost("dominant") * (1 + 1e-9)


def test_a_period_basis_in_the_call_options_needs_a_period_id():
    with pytest.raises(ValueError, match="needs a period_id"):
        _two_period_problem().design.heat_exchanger_network(
            options={"HENS_DESIGN_BASIS": "period"}
        )


def test_an_all_periods_basis_in_the_call_options_is_followed(monkeypatch):
    from OpenPinch.analysis.heat_exchanger_networks import service

    class Dispatched(Exception):
        pass

    def stop(problem, settings, **kwargs):
        raise Dispatched

    monkeypatch.setattr(service, "execute_open_hens_method", stop)
    problem = _two_period_problem()

    with pytest.raises(Dispatched):
        problem.design.heat_exchanger_network(options={"HENS_DESIGN_BASIS": "all"})

    assert set(problem.period_results) == {"base", "peak"}


def test_median_basis_settings_in_the_call_options_are_followed(monkeypatch):
    from OpenPinch.application._problem.accessors.design import DesignAccessor

    recorded = {}

    class Designed(Exception):
        pass

    def record(self, case, basis_settings, **arguments):
        recorded.update(basis_settings)
        raise Designed

    monkeypatch.setattr(DesignAccessor, "_design_on_derived_basis", record)
    problem = _periods_problem([1.0, 1.2, 1.5], [0.2, 0.5, 0.3])

    with pytest.warns(RuntimeWarning), pytest.raises(Designed):
        problem.design.heat_exchanger_network(options={"HENS_BASIS_CLUSTERS": 2})

    assert recorded["HENS_BASIS_CLUSTERS"] == 2


def test_the_all_period_fit_runs_with_the_calls_settings(monkeypatch):
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    seen = {}

    def capture(self, network, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(selected_network=network)

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", capture)
    raw, cip = "Process A.Raw Milk", "Process A.CIP Water"
    # A designed network (it records its method); one written by hand holds
    # only the 0.1 K guard.
    network = HeatExchangerNetwork.from_structure(
        recovery=[(raw, cip, 1)], stage_count=1
    ).model_copy(update={"method": "pinch_design_method"})

    _two_period_problem().design._fit_to_all_periods(
        network,
        options={"COSTING_HX_UNIT_COST": 9000.0},
        solver="ipopt-pyomo",
        solve_tolerance=1e-4,
    )

    assert seen == {
        "objective": "cost",
        "options": {"COSTING_HX_UNIT_COST": 9000.0},
        "solver": "ipopt-pyomo",
        "solve_tolerance": 1e-4,
        "problem_approach": True,
        "dt_cont_multiplier": 1.0,
    }


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_basis_designs_provenance_keeps_its_synthesis_settings():
    view = _two_period_problem().design.heat_exchanger_network(
        width=0, depth=0, period_id="peak"
    )

    settings = view.result.provenance.effective_settings
    assert settings["HENS_SEARCH_WIDTH"] == 0
    assert settings["HENS_SEARCH_DEPTH"] == 0
    assert settings["HENS_DESIGN_BASIS"] == "period"


def _minimum_recovery_approach(network) -> float:
    from OpenPinch.domain.enums import HeatExchangerKind

    return min(
        min(
            state.source_inlet_temperature - state.sink_outlet_temperature,
            state.source_outlet_temperature - state.sink_inlet_temperature,
        )
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.RECOVERY
        for state in exchanger.period_states
        if state.active and state.duty > 1e-6
    )


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_the_fit_to_every_period_keeps_the_designs_minimum_approach():
    """The default multiperiod design (median basis, then the fit) keeps
    every recovery match at the case's minimum approach (twice
    THERMAL_DT_CONT, 10 K) in every period; it used to fit at 1 K and
    report 8.1 K."""
    network = (
        _two_period_problem()
        .design.heat_exchanger_network(width=0, depth=0)
        .selected_network
    )

    assert _minimum_recovery_approach(network) >= 10.0 - 1e-3


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_fitted_networks_json_keeps_its_design_approach():
    """The fit records the multiplier and share the network was designed
    with; its JSON (what run_command returns and a client sends back) keeps
    them, so a later fit or rating of the JSON holds the same approach
    (OpenPinch PR 509 review)."""
    problem = _two_period_problem()
    options = {"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.5}
    network = problem.design.heat_exchanger_network(
        width=0, depth=1, options=options
    ).selected_network
    design = problem.design
    hens = design._effective_hens(None)

    from_json = design._network_argument(network.model_dump(mode="json"))

    assert design._design_approach(from_json, hens) == design._design_approach(
        network, hens
    )


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_fitted_networks_json_rates_at_its_dt_cont_multiplier():
    """A pinch design at multiplier 1.5 holds 15 K on the crude preheat
    train. Its JSON keeps the multiplier, so a rating of the JSON holds 15 K
    too; it used to rate at the contributions unscaled, 10 K, and so at less
    utility than the design uses."""
    from OpenPinch import PinchProblem

    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    network = problem.design.heat_exchanger_network(
        width=0, depth=0, dt_cont_multipliers=[1.5], max_parallel=1
    ).selected_network

    rated = problem.design.optimise_duties(
        network.model_dump(mode="json"), objective="rating"
    ).selected_network

    assert _minimum_recovery_approach(rated) >= 15.0 - 1e-3
    assert rated.total_annual_cost == pytest.approx(network.total_annual_cost, rel=1e-6)


def test_a_fit_that_cannot_keep_its_design_approach_raises(monkeypatch):
    # W12 row 12.0b (user, 2026-12-17): no fallback to the 0.1 K guard. A
    # network that cannot keep the approach it was designed to in every
    # period is left out of the design; with the free heat pump the machine
    # moves until it fits (row 12.0).
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    calls = []

    def fit(self, network, *, problem_approach=False, **kwargs):
        calls.append(problem_approach)
        if problem_approach:
            raise RuntimeError("infeasible in period peak")
        return "fitted at the guard"

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    ).model_copy(update={"method": "pinch_design_method"})

    with pytest.raises(RuntimeError, match="infeasible in period peak"):
        _two_period_problem().design._fit_to_all_periods(network)

    assert calls == [True]


def test_a_case_collecting_failed_fits_records_the_network_instead_of_the_guard(
    monkeypatch,
):
    # W12 row 12.0: a heat pump design case collects the networks whose fit
    # cannot keep their design approach (``_period_fit_failures``), so the
    # free heat pump can move the machine until they fit; none is fitted at
    # the 0.1 K guard.
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    calls = []

    def fit(self, network, *, problem_approach=False, **kwargs):
        calls.append(problem_approach)
        raise RuntimeError("infeasible in period peak")

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    ).model_copy(update={"method": "pinch_design_method"})
    problem = _two_period_problem()
    problem._period_fit_failures = []

    with pytest.raises(RuntimeError, match="infeasible in period peak"):
        problem.design._fit_to_all_periods(network)

    assert calls == [True]
    (failure,) = problem._period_fit_failures
    assert failure.network is network
    assert failure.approach == {"problem_approach": True, "dt_cont_multiplier": 1.0}
    # The network the fit started from: padded with stream-end utilities,
    # keeping the method its design approach is read from.
    assert failure.start.method == "pinch_design_method"
    assert len(failure.start.exchangers) > len(network.exchangers)


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_the_fit_to_every_period_holds_the_utility_levels():
    """A network that holds its utility levels in every period (designed
    over all periods with temperature placement) keeps them through the fit
    to every period: the levels are recorded and met, so LPS is not traded
    for HPS by price."""
    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        holds_utility_levels,
    )
    from tests.application.test_site_heat_exchanger_network import _site

    problem = _site(periods=True)
    options = {"HENS_UTILITY_PLACEMENT": "temperature"}
    designed = problem.design.heat_exchanger_network(
        width=0, depth=0, design_basis="all", options=options
    ).selected_network

    fitted = problem.design._fit_to_all_periods(
        designed, options=options
    ).selected_network

    held = designed.source_metadata["utility_level_targets"]
    kept = fitted.source_metadata["utility_level_targets"]
    assert kept.keys() == held.keys()
    for name, duties in held.items():
        assert kept[name] == pytest.approx(duties)
    assert holds_utility_levels(fitted)


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_fit_that_cannot_hold_the_levels_says_so():
    """A design on the median period cannot meet every period's level
    targets exactly; the fit warns that it releases the levels instead of
    releasing them silently."""
    from tests.application.test_site_heat_exchanger_network import _site

    with pytest.warns(UserWarning, match="cannot hold the design's utility levels"):
        _site(periods=True).design.heat_exchanger_network(
            width=0,
            depth=0,
            options={"HENS_UTILITY_PLACEMENT": "temperature"},
        )


def test_the_fit_targets_the_levels_as_the_design_call_did(monkeypatch):
    """A design on the median period holds its levels there; the fit targets
    them again in every period. With temperature placement given in the call
    LPS (dearer than HPS) holds 40 kW in the base period. The fit read the
    case's stored options instead, and by price LPS holds nothing."""
    from OpenPinch.analysis.heat_exchanger_networks import period_fit
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
    from tests.application.test_site_heat_exchanger_network import _site

    held = {}

    def fit(self, network, *, level_targets=None, **kwargs):
        held.update(level_targets)
        return "fitted"

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)
    monkeypatch.setattr(
        period_fit, "with_stream_end_utilities", lambda problem, network, **_: network
    )
    problem = _site(("Heating",), periods=True)
    problem.update_options({"DIRECT_UTILITY_ORDER": "price"})
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("Heating.H1", "Heating.C1", 1)],
        heaters=["Heating.C1"],
        hot_utility="Hot Utility.LPS",
        stage_count=1,
    )
    # On the median period the heater meets the level's target.
    state = HeatExchangerPeriodState(period_id="median", period_idx=0, duty=40.0)
    network = HeatExchangerNetwork(
        exchangers=tuple(
            exchanger.model_copy(update={"period_states": (state,)})
            for exchanger in structure.exchangers
        ),
        stage_count=1,
        method="pinch_design_method",
        source_metadata={"utility_level_targets": {"Hot Utility.LPS": [40.0]}},
    )

    problem.design._fit_to_all_periods(
        network, options={"HENS_UTILITY_PLACEMENT": "temperature"}
    )

    assert held["Hot Utility.LPS"][0] == pytest.approx(40.0, rel=1e-6)


def test_a_network_that_misses_its_level_targets_is_not_fitted_at_them():
    """An evolved network carries the targets of the design it started from as
    a record, and evolution need not keep them. Held to them, the fit to every
    period undid what evolution had saved."""
    from tests.analysis.heat_exchanger_networks.test_retrofit_loops import _network

    design = single_period_case(_two_period_problem(), "base").design
    duties = {"H1->CU": 0.0, "H2->CU": 0.0, "HU->C1": 200.0, "HU->C2": 30.0}

    def fitted_at(target):
        network = _network(duties).model_copy(
            update={"source_metadata": {"utility_level_targets": {"HU": [target]}}}
        )
        return design._period_level_targets(network)

    assert fitted_at(230.0) == {"HU": [230.0]}
    assert fitted_at(250.0) is None


def test_with_fixed_level_holds_every_network_is_fitted_at_its_level_targets():
    """``HENS_EVOLUTION_LEVEL_HOLDS: "fixed"`` asks evolution to hold the
    levels, so the fit does too, also for a network that misses one."""
    from tests.analysis.heat_exchanger_networks.test_retrofit_loops import _network

    design = single_period_case(_two_period_problem(), "base").design
    duties = {"H1->CU": 0.0, "H2->CU": 0.0, "HU->C1": 200.0, "HU->C2": 30.0}
    missed = _network(duties).model_copy(
        update={"source_metadata": {"utility_level_targets": {"HU": [250.0]}}}
    )

    targets = design._period_level_targets(
        missed, {"HENS_EVOLUTION_LEVEL_HOLDS": "fixed"}
    )

    assert targets == {"HU": [250.0]}


def test_a_fit_without_the_levels_still_records_the_targets_missed(monkeypatch):
    """The fit of a network that misses its level targets does not hold them,
    and the fitted network still says so rather than having none to miss."""
    from OpenPinch.analysis.heat_exchanger_networks import period_fit
    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        holds_utility_levels,
    )
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from tests.analysis.heat_exchanger_networks.test_retrofit_loops import _network

    duties = {"H1->CU": 0.0, "H2->CU": 0.0, "HU->C1": 200.0, "HU->C2": 30.0}
    monkeypatch.setattr(
        DesignAccessor,
        "_optimise_duties",
        lambda self, network, **_: SimpleNamespace(selected_network=_network(duties)),
    )
    monkeypatch.setattr(
        period_fit, "with_stream_end_utilities", lambda problem, network, **_: network
    )
    missed = _network(duties).model_copy(
        update={"source_metadata": {"utility_level_targets": {"HU": [250.0]}}}
    )
    design = single_period_case(_two_period_problem(), "base").design

    fitted = design._fit_to_all_periods(missed).selected_network

    assert not holds_utility_levels(fitted)


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_the_fit_keeps_what_evolution_saved_on_the_utility_levels():
    """Two hot streams and a cold one in two processes, with a dear and a
    cheap level on each side. The fit put the evolved network back on the
    levels of the pinch design it started from, at about 161,000 $/y."""
    from OpenPinch.application.problem import PinchProblem

    def stream(zone, name, supply, target, duties):
        return {
            "zone": zone,
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": duties, "unit": "kW"},
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 0.0,
            "htc": 2.0,
        }

    problem = PinchProblem(
        {
            "streams": [
                stream("Site/A", "H1", 157.0, 44.0, [1678.0, 1174.6, 2013.6]),
                stream("Site/B", "H2", 177.0, 19.0, [1129.0, 790.3, 1354.8]),
                stream("Site/A", "C1", 42.0, 173.0, [1468.0, 1027.6, 1761.6]),
            ],
            "utilities": [
                utility("HPS", "Hot", 260.0, 259.0, 60.0),
                utility("LPS", "Hot", 150.0, 149.0, 15.0),
                utility("CW", "Cold", 20.0, 25.0, 5.0),
                utility("Glycol", "Cold", 0.0, 2.0, 60.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": "A", "type": "Process Zone"},
                    {"name": "B", "type": "Process Zone"},
                ],
            },
            "options": {
                "COSTING_ANNUAL_OP_TIME": 8000,
                "COSTING_HX_UNIT_COST": 10000,
                "COSTING_HX_AREA_COEFF": 800,
                "COSTING_HX_AREA_EXP": 0.8,
                "COSTING_DISCOUNT_RATE": 0.08,
                "COSTING_SERVICE_LIFE": 15,
                "PROBLEM_PERIOD_IDS": ["base", "low", "high"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.3, 0.2],
            },
        },
        project_name="Site",
    )

    design = problem.design.heat_exchanger_network(
        width=0,
        depth=1,
        max_parallel=1,
        options={
            "HENS_HEURISTIC_PDM_NETWORKS": 2,
            "HENS_EVM_N_AD_BRANCHES": 1,
            "HENS_EVM_N_RM_BRANCHES": 1,
        },
    )

    assert design.selected_network.total_annual_cost <= 112_100.0


@pytest.mark.parametrize(
    ("method", "multiplier", "expected"),
    [
        ("PDM", 0.75, {"problem_approach": True, "dt_cont_multiplier": 0.75}),
        ("PDM", 1.0, {"problem_approach": True, "dt_cont_multiplier": 1.0}),
        # An evolved network was designed to a share (a quarter by default)
        # of each pair's pinch design approach, so it is fitted to the same
        # pair values, not to one uniform floor. See
        # test_an_evolved_networks_design_approach_is_its_pairs_share_of_pinch_design.
        ("ESM", 1.0, {"problem_approach": True, "dt_cont_multiplier": 0.25}),
    ],
)
def test_the_fit_keeps_the_approach_the_network_was_designed_to(
    monkeypatch, method, multiplier, expected
):
    """A pinch design network keeps its contributions at its own dt_cont
    multiplier (7.5 K at 0.75x), not the reference 10 K; an evolved network
    keeps its pairs' share of that (a quarter by default). The padding uses
    the same approach: each pair's contributions at the multiplier given."""
    from OpenPinch.analysis.heat_exchanger_networks import period_fit
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    seen, padded = [], []

    def fit(self, network, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(selected_network=network)

    def pad(problem, network, *, approach, dt_cont_multiplier, levels=frozenset()):
        padded.append((approach, dt_cont_multiplier))
        return network

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", fit)
    monkeypatch.setattr(period_fit, "with_stream_end_utilities", pad)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    ).model_copy(
        update={"method": method, "summary_metrics": {"dt_cont_multiplier": multiplier}}
    )

    _two_period_problem().design._fit_to_all_periods(network)

    for name, value in expected.items():
        assert seen[0][name] == pytest.approx(value)
    assert padded == [
        (
            expected.get("min_approach_temperature"),
            pytest.approx(expected.get("dt_cont_multiplier", 1.0)),
        )
    ]


def test_an_evolved_networks_design_approach_is_its_pairs_share_of_pinch_design():
    """Evolution holds each match to a share (a quarter by default) of the
    pair's pinch design approach, so a fit or rating of the evolved network
    holds the same pair values: the contributions at multiplier x share, not
    one uniform approach."""
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    ).model_copy(
        update={"method": "ESM", "summary_metrics": {"dt_cont_multiplier": 1.5}}
    )
    design = _two_period_problem().design

    approach = design._design_approach(network, design._effective_hens(None))

    assert approach == {
        "problem_approach": True,
        "dt_cont_multiplier": pytest.approx(1.5 * 0.25),
    }


def test_an_evolved_networks_design_approach_uses_the_share_it_records():
    """A network designed under a share of 0.5 says so in its metadata, and
    is fitted and rated at that share whatever the configuration holds now."""
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    ).model_copy(
        update={
            "method": "ESM",
            "summary_metrics": {"dt_cont_multiplier": 1.5},
            "source_metadata": {"min_exchanger_approach_share": 0.5},
        }
    )
    design = _two_period_problem().design

    approach = design._design_approach(network, design._effective_hens(None))

    assert approach == {
        "problem_approach": True,
        "dt_cont_multiplier": pytest.approx(1.5 * 0.5),
    }


def test_networks_that_differ_in_design_approach_or_levels_are_fitted_apart():
    from OpenPinch.application._problem.accessors._design_finalise import _finalise_key
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    base = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", "Process A.CIP Water", 1)], stage_count=1
    )

    def keyed(multiplier, approach, targets=None):
        return _finalise_key(
            base.model_copy(
                update={
                    "summary_metrics": {"dt_cont_multiplier": multiplier},
                    "source_metadata": (
                        {} if targets is None else {"utility_level_targets": targets}
                    ),
                }
            ),
            approach,
        )

    seven = {"problem_approach": True, "dt_cont_multiplier": 0.75}
    floor = {"min_approach_temperature": 0.1}
    assert keyed(0.75, seven) != keyed(
        1.0, {"problem_approach": True, "dt_cont_multiplier": 1.0}
    )
    # An evolved network's floor does not depend on its multiplier.
    assert keyed(0.75, floor) == keyed(1.5, floor)
    assert keyed(1.0, floor) != keyed(1.0, floor, {"Hot Utility.LPS": [10.0]})


def _segmented_periods_problem(condensing_heat_flows, weights):
    """A segmented hot stream whose condensing duty changes by period.

    H1 desuperheats, condenses and subcools; C1 is kinked. H2 and C2 are
    ordinary streams, the same in every period.
    """
    from OpenPinch.application.problem import PinchProblem

    def value(number, unit):
        return {"value": number, "unit": unit}

    ids = [f"p{n}" for n in range(len(weights))]
    payload = {
        "options": {
            "PROBLEM_PERIOD_IDS": ids,
            "PROBLEM_PERIOD_WEIGHTS": list(weights),
            "HENS_OUTPUT_FORMATS": [],
            "HENS_MAX_PARALLEL": 1,
        },
        "streams": [
            {
                "zone": "Plant",
                "name": "H1",
                "dt_cont": value(5.0, "degC"),
                "segments": [
                    {"t_supply": 180.0, "t_target": 140.0, "heat_flow": 400.0},
                    {
                        "t_supply": 140.0,
                        "t_target": 138.0,
                        "heat_flow": {
                            "values": list(condensing_heat_flows),
                            "unit": "kW",
                        },
                        "htc": 4.0,
                    },
                    {"t_supply": 138.0, "t_target": 60.0, "heat_flow": 780.0},
                ],
            },
            {
                "zone": "Plant",
                "name": "H2",
                "t_supply": value(200.0, "degC"),
                "t_target": value(90.0, "degC"),
                "heat_flow": value(550.0, "kW"),
                "dt_cont": value(5.0, "degC"),
            },
            {
                "zone": "Plant",
                "name": "C1",
                "dt_cont": value(5.0, "degC"),
                "segments": [
                    {"t_supply": 30.0, "t_target": 100.0, "heat_flow": 700.0},
                    {"t_supply": 100.0, "t_target": 160.0, "heat_flow": 1200.0},
                ],
            },
            {
                "zone": "Plant",
                "name": "C2",
                "t_supply": value(100.0, "degC"),
                "t_target": value(170.0, "degC"),
                "heat_flow": value(560.0, "kW"),
                "dt_cont": value(5.0, "degC"),
            },
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": value(220.0, "degC"),
                "t_target": value(219.0, "degC"),
                "dt_cont": value(5.0, "degC"),
                "price": value(30.0, "$/MWh"),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": value(20.0, "degC"),
                "t_target": value(30.0, "degC"),
                "dt_cont": value(5.0, "degC"),
                "price": value(2.0, "$/MWh"),
            },
        ],
    }
    return PinchProblem(source=payload, project_name="segmented periods")


def test_a_median_basis_takes_a_segmented_stream_whole_from_its_median_period():
    # H1 condenses 1200, 1500 and 1800 kW, weighted 0.2, 0.5 and 0.3: its
    # weighted median heat flow is p1's, so the case takes p1's segments.
    problem = _segmented_periods_problem([1200.0, 1500.0, 1800.0], [0.2, 0.5, 0.3])

    basis = problem.design.design_basis()

    h1 = _stream(basis, "H1")
    assert h1.included
    assert h1.quantities["heat_flow"] == pytest.approx(400.0 + 1500.0 + 780.0)


def test_a_median_basis_case_keeps_its_periods_segments():
    from OpenPinch.application.problem import PinchProblem

    problem = _segmented_periods_problem([1200.0, 1500.0, 1800.0], [0.2, 0.5, 0.3])

    basis, _clusters = problem.design._median_basis(None)
    case = basis.sources[basis.basis_cluster]

    (h1,) = [record for record in case["streams"] if record["name"] == "H1"]
    assert [
        segment["heat_flow"].get("value")
        if isinstance(segment["heat_flow"], dict)
        else segment["heat_flow"]
        for segment in h1["segments"]
    ] == [400.0, 1500.0, 780.0]
    built = PinchProblem(source=case, project_name="median case")
    assert list(built.period_ids) == ["median"]


@pytest.mark.parametrize("resting", [[0], [1], [0, 1, 2]])
def test_a_single_period_case_leaves_out_the_segments_at_rest(resting):
    # The case of a period in which a segment, or the whole stream, rests was
    # refused as input, and so was a design on that period.
    from OpenPinch.application.problem import PinchProblem

    source = _segmented_periods_problem([1200.0, 1500.0], [0.7, 0.3]).to_problem_json()
    segments = source["streams"][0]["segments"]
    loads = [400.0, 1200.0, 780.0]
    for index in resting:
        segments[index]["heat_flow"] = {"values": [0.0, loads[index]], "unit": "kW"}

    case = single_period_case(PinchProblem(source), "p0")

    left = sum(load for index, load in enumerate(loads) if index not in resting)
    (hot,) = [s for s in case.master_zone.hot_streams if s.name == "H1"]
    assert float(hot.heat_flow.value) == pytest.approx(left)


def test_a_single_period_case_takes_a_profile_that_is_off_as_a_line():
    # A stream given by points and off in a period loads, but the case of that
    # period kept its points without heat and was refused (Codex review of #875).
    from OpenPinch.application.problem import PinchProblem

    source = _segmented_periods_problem([1200.0, 1500.0], [0.7, 0.3]).to_problem_json()
    hot = source["streams"][0]
    hot.update(segments=None, t_supply=None, t_target=None, heat_flow=None)
    hot["profile"] = {
        "points": [
            {
                "temperature": {"value": temperature, "unit": "degC"},
                "cumulative_heat": {"values": [0.0, heat], "unit": "kW"},
            }
            for temperature, heat in [(180.0, 0.0), (140.0, 400.0), (60.0, 2380.0)]
        ]
    }

    cases = [
        single_period_case(PinchProblem(source), period) for period in ("p0", "p1")
    ]

    loads = [
        float(stream.heat_flow.value)
        for case in cases
        for stream in case.master_zone.hot_streams
        if stream.name == "H1"
    ]
    assert loads == pytest.approx([0.0, 2380.0])


@pytest.mark.parametrize(
    ("resting", "corners"),
    [
        (0, [140.0, 138.0, 60.0]),
        # The segment before reaches over the gap, as in the solver's record.
        (1, [180.0, 138.0, 60.0]),
        (2, [180.0, 140.0, 138.0]),
    ],
)
def test_a_median_basis_case_leaves_out_a_segment_at_rest(resting, corners):
    # A segment without heat in the stream's median period went into the case
    # of one period, which refuses it (review finding partial-units-2).
    from OpenPinch.application.problem import PinchProblem

    source = _segmented_periods_problem([1200.0, 1500.0], [0.7, 0.3]).to_problem_json()
    segments = source["streams"][0]["segments"]
    segments[resting]["heat_flow"] = {"values": [0.0, 900.0], "unit": "kW"}

    basis, _clusters = PinchProblem(source).design._median_basis(None)
    case = basis.sources[basis.basis_cluster]

    running = case["streams"][0]["segments"]
    assert [s["t_supply"] for s in running] == corners[:-1]
    assert [s["t_target"] for s in running] == corners[1:]
    assert list(PinchProblem(case).period_ids) == ["median"]


@pytest.mark.solver
@pytest.mark.skipif(
    "not (_available('highs') and _available('ipopt-pyomo'))",
    reason="needs HiGHS and Ipopt",
)
def test_a_median_basis_design_with_a_segmented_stream_serves_every_period():
    problem = _segmented_periods_problem([1200.0, 1500.0, 1800.0], [0.2, 0.5, 0.3])

    view = problem.design.heat_exchanger_network(width=0, depth=0)

    provenance = view.result.provenance
    assert provenance.effective_settings["HENS_DESIGN_BASIS"] == "median"
    assert provenance.period_ids == ("p0", "p1", "p2")
    # H1's whole duty, 400 + condensing + 780 kW, leaves it in every period.
    for period, condensing in zip(("p0", "p1", "p2"), (1200.0, 1500.0, 1800.0)):
        assert sum(
            state.duty
            for exchanger in view.selected_network.exchangers
            if exchanger.source_stream == "Plant.H1"
            for state in exchanger.period_states
            if state.period_id == period
        ) == pytest.approx(400.0 + condensing + 780.0, abs=1e-3)


def test_a_segmented_streams_parent_temperatures_do_not_move_the_clusters():
    from OpenPinch.analysis.heat_exchanger_networks.basis.synthetic_case import (
        median_basis,
    )

    problem = _segmented_periods_problem(
        [1500.0, 1500.0, 1500.0, 1500.0], [0.25, 0.25, 0.25, 0.25]
    )
    source = problem.design._with_prepared_heat_flows(problem.to_problem_json())
    for record in source["streams"]:
        if record["name"] == "H2":
            record["heat_flow"] = {"values": [400.0, 420.0, 680.0, 700.0], "unit": "kW"}
    with_parents = {
        **source,
        "streams": [
            record
            | (
                {
                    "t_supply": {
                        "values": [180.0, 260.0, 180.0, 260.0],
                        "unit": "degC",
                    },
                    "t_target": {"values": [60.0, 20.0, 60.0, 20.0], "unit": "degC"},
                }
                if record["name"] == "H1"
                else {}
            )
            for record in source["streams"]
        ],
    }

    def members(data):
        basis = median_basis(
            data,
            problem.period_ids,
            problem.master_zone.weights,
            clusters=2,
            active_share=0.5,
        )
        return sorted(cluster.members for cluster in basis.clusters)

    assert members(with_parents) == members(source) == [(0, 1), (2, 3)]
