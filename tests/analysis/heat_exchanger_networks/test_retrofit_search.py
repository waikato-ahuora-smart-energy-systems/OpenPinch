"""Retrofit search mechanics on a fake fixed-structure solver (no solver).

The fake keeps the real request building, structure and screen, and stands
in for the NLP only: a design's utility cost falls by $100,000/y per
recovery match, $150,000/y per heat recovery loop and
$20,000/y per enlarged or
enhanced unit, every exchanger carries 100 kW, every installed unit needs
its whole widened area (so it is at its cap), and every new unit gets 25 m2.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)
from OpenPinch.resources import read_sample_case

CASE = "Five-stream-Ciric-and-Floudas-1989.json"
COSTS = {"new_unit_cost": 34_600.0, "area_addition_cost": 8_650.0, "split_cost": 1e4}
# The case's area law ($857/m2, exponent 1) and capital recovery (0.2 /y).
AREA_COST = 857.0
RECOVERY_FACTOR = 0.2
NEW_UNIT_AREA = 25.0
ADDED_AREA = 10.0


def _existing_network() -> HeatExchangerNetwork:
    areas = {"E1": 609.7, "E2": 579.2, "E3": 1008.5, "E4": 117.96}
    areas |= {"E5": 787.5, "E6": 104.6, "E7": 246.75}
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("H3", "C2", 1), ("H1", "C1", 1), ("H2", "C2", 2), ("H3", "C1", 2)],
        heaters=["C2"],
        coolers=["H1", "H2"],
        hot_utility="HU",
        cold_utility="CU",
    )
    names = {
        "recovery:H3->C2:S1": "E1",
        "recovery:H3->C1:S2": "E2",
        "recovery:H1->C1:S1": "E3",
        "recovery:H2->C2:S2": "E4",
        "cold-utility:H1->CU": "E5",
        "cold-utility:H2->CU": "E6",
        "hot-utility:HU->C2": "E7",
    }
    return structure.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(
                    update={
                        "exchanger_id": names[e.exchanger_id],
                        "area": areas[names[e.exchanger_id]],
                    }
                )
                for e in structure.exchangers
            )
        }
    )


class _Backend:
    """Switches a test can flip, and what the fake saw."""

    def __init__(self) -> None:
        self.fail = lambda spec: False
        self.reject = lambda network: ()
        self.cleaned = 0
        self.solved = 0
        self.goals: dict[str, set[str]] = {}
        self.area_values = lambda spec: None
        self.unbuildable = lambda spec: False
        self.rating_allowances = lambda spec: None
        # The ids of the exchangers a serial solve leaves with no duty.
        self.idle: frozenset[str] = frozenset()
        self.ids: list[str] = []
        self.utilities: list = []
        self.loops: list = []


@pytest.fixture
def fake_solver(monkeypatch) -> _Backend:
    from OpenPinch.analysis.heat_exchanger_networks import duty_optimisation
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    backend = _Backend()
    ExchangerResult = fixed_structure.ExchangerResult
    ExchangerPeriodResult = fixed_structure.ExchangerPeriodResult

    class FakeModel:
        def __init__(self, *, spec, name, minimisation_goal, **_settings) -> None:
            if backend.unbuildable(spec):
                raise ValueError("streams H1 have no heater or cooler")
            self.spec = spec
            backend.goals.setdefault(name, set()).add(minimisation_goal)

        def optimise(self, print_output: bool) -> None:
            backend.solved += 1
            spec = self.spec
            enlarged = len(spec.enlargeable_recovery) + len(spec.enlargeable_utilities)
            enhanced = len(spec.enhanced_recovery) + len(spec.enhanced_utilities)
            backend.utilities.append(spec.utilities)
            backend.loops.append(spec.loops)
            self.utility_cost_value = (
                1_000_000.0
                - 100_000.0 * len(spec.recovery)
                - 20_000.0 * (enlarged + enhanced)
                - 150_000.0 * len(spec.loops)
            )
            self.area_values = backend.area_values(spec)
            self.rating_allowances = backend.rating_allowances(spec)
            self.mSuccess = 0 if backend.fail(spec) else 1

        def cleanup(self) -> None:
            backend.cleaned += 1

    def results(structure, model) -> list:
        spec = structure.spec
        out = []
        for position, (kind, index) in zip(
            structure.positions, structure.slots, strict=True
        ):
            idle = bool(backend.idle) and backend.ids[position] in backend.idle
            recovery = kind == "recovery"
            installed = (spec.recovery_areas if recovery else spec.utility_areas).get(
                index
            )
            enlargeable = (
                spec.enlargeable_recovery if recovery else spec.enlargeable_utilities
            )
            if installed is None:
                area = added = NEW_UNIT_AREA
            else:
                added = ADDED_AREA if index in enlargeable else 0.0
                area = installed + added
            period = ExchangerPeriodResult(
                duty=0.0 if idle else 100.0,
                active=not idle,
                approach=(10.0, 10.0),
                source_inlet=400.0,
                source_outlet=300.0,
                sink_inlet=50.0,
                sink_outlet=150.0,
                required_area=area * (1.0 + spec.area_tolerance),
            )
            out.append(
                ExchangerResult(
                    periods=[period],
                    area=area,
                    capital_cost=0.0,
                    added_area=added,
                    limit_share=1.0,
                )
            )
        return out

    def solution(request, structure, model, arrays) -> HeatExchangerNetwork:
        state = HeatExchangerPeriodState(
            period_id="0",
            period_idx=0,
            duty=100.0,
            active=True,
            source_inlet_temperature=400.0,
            source_outlet_temperature=300.0,
            sink_inlet_temperature=50.0,
            sink_outlet_temperature=150.0,
        )
        network = request.network
        return network.model_copy(
            update={
                "exchangers": tuple(
                    e.model_copy(update={"period_states": (state,)})
                    for e in network.exchangers
                ),
                "summary_metrics": {
                    "hot_utility_load": model.utility_cost_value / 100.0,
                    "cold_utility_load": model.utility_cost_value / 200.0,
                },
            }
        )

    def structure_of(request, *args, **kwargs):
        backend.ids = [e.exchanger_id for e in request.network.exchangers]
        return duty_optimisation.fixed_network_structure(request, *args, **kwargs)

    monkeypatch.setattr(search, "fixed_network_structure", structure_of)
    monkeypatch.setattr(fixed_structure, "FixedStructureModel", FakeModel)
    monkeypatch.setattr(duty_optimisation.FixedNetworkStructure, "results", results)
    monkeypatch.setattr(search, "build_solution_network", solution)
    monkeypatch.setattr(
        search,
        "verify_solution",
        lambda structure, model, network: backend.reject(network),
    )
    return backend


def _problem() -> PinchProblem:
    return PinchProblem(json.loads(read_sample_case(CASE)))


def test_every_frontier_design_is_priced_from_its_modifications(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    result = run_retrofit_search(
        _problem(),
        _existing_network(),
        RetrofitSettings(
            max_modifications=2,
            beam_width=2,
            new_match_candidates=2,
            relocation_cost=5_000.0,
            relocation_candidates=2,
            new_utility_units=True,
            **COSTS,
        ),
    )

    base = result.frontier[0]
    assert base.modifications == ()
    assert base.utility_cost == pytest.approx(1_000_000.0 - 4 * 100_000.0)
    assert len(result.frontier) == 3
    for design in result.frontier[1:]:
        capital = sum(m.fixed_cost + m.area_cost for m in design.modifications)
        assert design.capital_cost == pytest.approx(capital)
        assert design.annual_savings == pytest.approx(
            base.utility_cost - design.utility_cost
        )
        assert design.net_annual_benefit == pytest.approx(
            design.annual_savings - RECOVERY_FACTOR * capital
        )
        for m in design.modifications:
            expected_area = {
                "new_match": NEW_UNIT_AREA,
                "area_addition": ADDED_AREA,
                "relocation": 0.0,
            }[m.kind]
            assert m.added_area == pytest.approx(expected_area)
            assert m.area_cost == pytest.approx(
                AREA_COST * (m.added_area + m.utility_area)
            )
    assert fake_solver.cleaned == fake_solver.solved == result.evaluated_designs


def test_the_structure_search_drops_area_additions_that_do_not_pay(fake_solver):
    """The sizing solve does not see an area addition's fixed cost, so it
    grows every unit that earns its area cost. Here each addition saves
    $20,000/y and costs (200,000 + 857 x 10) x 0.2 = $41,714/y: none pays,
    and the design keeps the new match alone."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    result = run_retrofit_search(
        _problem(),
        _existing_network(),
        RetrofitSettings(
            max_modifications=1,
            new_unit_cost=34_600.0,
            area_addition_cost=200_000.0,
            split_cost=1e4,
        ),
    )

    kinds = [m.kind for m in result.frontier[1].modifications]
    assert kinds == ["new_match"]
    assert fake_solver.cleaned == fake_solver.solved == result.evaluated_designs


def test_the_result_counts_the_candidate_solves_that_failed_at_each_step(fake_solver):
    """A candidate whose solve does not converge is dropped. The result
    says how many were at each step, and the search warns when over a
    quarter of its solves went that way: a frontier built on the few that
    solved may miss the better designs."""
    import warnings

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    def run():
        return run_retrofit_search(
            _problem(),
            _existing_network(),
            RetrofitSettings(max_modifications=2, **COSTS),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run().failed_solves == (0, 0)

    # No structure with a fifth recovery match solves, so step 1 ends the
    # search with every candidate lost.
    fake_solver.fail = lambda spec: len(spec.recovery) > 4
    with pytest.warns(UserWarning, match="retrofit candidate solves failed"):
        result = run()

    assert len(result.frontier) == 1
    assert result.failed_solves == (result.evaluated_designs - 1,)
    assert result.failed_solves[0] > 0


def test_an_existing_unit_reports_its_installed_area_and_what_was_added(fake_solver):
    """The design's network gave an existing unit the area its duty needs
    (for a unit on a segmented stream, the sum of its slices), not the area
    it has. On the Hallberg and Scribner crude case 12 of 18 units differed:
    E1 read 3,262 m2 against 4,303 m2 installed, and a unit reading 5 % of
    its area made the design's rating allowance 2.33."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    result = run_retrofit_search(
        _problem(), _existing_network(), RetrofitSettings(max_modifications=1, **COSTS)
    )

    design = result.frontier[1]
    added = {
        m.exchanger_id: m.added_area
        for m in design.modifications
        if m.kind == "area_addition"
    }
    assert added
    reported = {e.exchanger_id: e.area for e in design.network.exchangers}
    for unit in _existing_network().exchangers:
        assert reported[unit.exchanger_id] == pytest.approx(
            unit.area + added.get(unit.exchanger_id, 0.0)
        )


def test_an_existing_network_that_does_not_solve_is_an_error(fake_solver, monkeypatch):
    # Two solves, the second Ipopt's one more try from a warm start, and one
    # with every unit free to grow, which finds no unit that is too small.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    fake_solver.fail = lambda spec: True

    with pytest.raises(ValueError, match="the solver found no solution") as raised:
        run_retrofit_search(_problem(), _existing_network(), RetrofitSettings())
    assert fake_solver.cleaned == fake_solver.solved == 3
    # No exchanger is shown to be too small, so the areas are not blamed.
    assert "check the areas" not in str(raised.value)
    assert "does not show that an exchanger is too small" in str(raised.value)
    # The advice names what the 'area' objective cannot do without (review
    # finding rating-3).
    assert "max_hot_utility" in str(raised.value)


def _existing_network_idling_one_period() -> HeatExchangerNetwork:
    """The existing network with E1 idle in the case's period and running
    in another, as a design on every period leaves a match."""
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    network = _existing_network()
    states = (
        HeatExchangerPeriodState(period_id="0", period_idx=0, duty=0.0, active=False),
        HeatExchangerPeriodState(period_id="other", period_idx=1, duty=100.0),
    )
    return network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"period_states": states})
                if e.exchanger_id == "E1"
                else e
                for e in network.exchangers
            )
        }
    )


def test_an_evaluator_holding_idle_periods_solves_with_them_held(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    seen = []
    fake_solver.fail = lambda spec: seen.append(dict(spec.recovery_idle)) or False
    problem = _problem()
    problem.target.direct_heat_integration()
    network = _existing_network_idling_one_period()
    evaluator = search._Evaluator(problem, network, search.RetrofitSettings(), None)
    evaluator.hold_idle = True

    evaluator.evaluate(search._State(network, frozenset(), ()))

    assert seen == [{0: frozenset({0})}]


def test_an_evaluator_holding_idle_periods_holds_them_in_a_ceiling_too(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    seen = []
    fake_solver.fail = lambda spec: seen.append(dict(spec.recovery_idle)) or False
    problem = _problem()
    problem.target.direct_heat_integration()
    network = _existing_network_idling_one_period()
    evaluator = search._Evaluator(problem, network, search.RetrofitSettings(), None)
    evaluator.hold_idle = True

    evaluator.ceiling(search._State(network, frozenset(), ()))

    assert seen == [{0: frozenset({0})}]


def test_an_existing_network_is_solved_with_its_idle_periods_held(fake_solver):
    # With E1 free to run in the period the network idles it in, the
    # existing network does not solve: its streams cross there.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    fake_solver.fail = lambda spec: not spec.recovery_idle

    result = run_retrofit_search(
        _problem(),
        _existing_network_idling_one_period(),
        RetrofitSettings(max_modifications=0),
    )

    (existing,) = result.frontier
    assert existing.modifications == ()
    assert fake_solver.solved == 2


def test_an_existing_network_ipopt_fails_is_tried_once_more_from_the_default_start(
    fake_solver, monkeypatch
):
    # The first solve starts at the network's own duties, its barrier small,
    # as a rating does: from the default start a returned network was rated
    # 18 % dearer than it runs. Ipopt can fail on rounding alone, so a failed
    # one is tried once more from the default start, the candidates' own.
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    seen = []

    class FailsCold(fixed_structure.FixedStructureModel):
        def __init__(self, *, solver_options, **settings) -> None:
            seen.append(solver_options.get("mu_init"))
            super().__init__(solver_options=solver_options, **settings)

    monkeypatch.setattr(fixed_structure, "FixedStructureModel", FailsCold)
    fake_solver.fail = lambda spec: len(seen) == 1

    result = run_retrofit_search(
        _problem(), _existing_network(), RetrofitSettings(max_modifications=1, **COSTS)
    )

    assert result.frontier[0].modifications == ()
    assert seen[:2] == [1e-4, None]
    assert set(seen[2:]) == {None}


def _heat_pump_state(existing: HeatExchangerNetwork, *pairs: tuple[str, str]):
    """``existing`` with a match for each of ``pairs`` in one new last stage,
    as a heat pump step adds the matches that serve one of its streams."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import moves, search

    network, placed = existing, []
    stage = moves.stage_count(existing) + 1
    for hot, cold in pairs:
        match = moves.NewMatch(hot, cold, stage, not placed)
        exchanger_id = f"new:HP:{hot}->{cold}"
        splits = moves.new_splits(network, match)
        network = moves.apply_new_match(network, match, exchanger_id)
        placed.append(
            search._Move(
                "new_match", exchanger_id, match=match, splits=splits, machine="HP"
            )
        )
    return search._State(network, frozenset(), tuple(placed))


def test_a_heat_pump_match_left_idle_is_dropped_not_its_design(fake_solver):
    # A heat pump gets a match on every stream that could serve it. One left
    # with no duty means the others cover it: the design stands without it
    # (notebook 25 lost its whole heat pump step to one on AVX-512 machines).
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    fake_solver.idle = frozenset({"new:HP:H1->C1"})
    problem = _problem()
    problem.target.direct_heat_integration()
    network = _existing_network()
    evaluator = search._Evaluator(problem, network, search.RetrofitSettings(), None)

    evaluated = evaluator.evaluate(
        _heat_pump_state(network, ("H1", "C1"), ("H2", "C1"))
    )

    assert evaluated is not None
    assert [m.exchanger_id for m in evaluated.design.modifications] == ["new:HP:H2->C1"]
    kept = {e.exchanger_id for e in evaluated.design.network.exchangers}
    assert kept == {e.exchanger_id for e in network.exchangers} | {"new:HP:H2->C1"}
    assert [m.exchanger_id for m in evaluated.state.moves] == ["new:HP:H2->C1"]


def test_a_match_alone_in_its_stage_after_an_idle_one_pays_for_no_split(fake_solver):
    # H1's match made the stage and the others split C1 to join it. Without
    # it H2's makes the stage, and only H3's still splits C1.
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    fake_solver.idle = frozenset({"new:HP:H1->C1"})
    problem = _problem()
    problem.target.direct_heat_integration()
    network = _existing_network()
    evaluator = search._Evaluator(
        problem, network, search.RetrofitSettings(**COSTS), None
    )

    evaluated = evaluator.evaluate(
        _heat_pump_state(network, ("H1", "C1"), ("H2", "C1"), ("H3", "C1"))
    )

    assert [(m.match.new_stage, m.splits) for m in evaluated.state.moves] == [
        (True, ()),
        (False, ("C1",)),
    ]
    unit, split = COSTS["new_unit_cost"], COSTS["split_cost"]
    assert [m.fixed_cost for m in evaluated.design.modifications] == [
        unit,
        unit + split,
    ]


def test_designs_that_fail_to_solve_or_verify_stay_off_the_frontier(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    # A new match in a new stage does not solve; any other new unit fails
    # verification. Area additions remain.
    fake_solver.fail = lambda spec: spec.stage_count > 2
    fake_solver.reject = lambda network: tuple(
        e.exchanger_id for e in network.exchangers if e.exchanger_id.startswith("new:")
    )

    result = run_retrofit_search(
        _problem(),
        _existing_network(),
        RetrofitSettings(
            strategy="stepwise", max_modifications=2, new_match_candidates=4, **COSTS
        ),
    )

    kinds = {m.kind for d in result.frontier for m in d.modifications}
    assert kinds == {"area_addition"}
    assert result.evaluated_designs > len(result.frontier)


def test_a_relocation_never_leaves_a_stream_without_an_exchanger(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    # Without its cooler E6, H2 is served by E4 alone: moving E4 to a match
    # without H2 would leave H2 with no exchanger, which is no network.
    network = _existing_network()
    network = network.model_copy(
        update={
            "exchangers": tuple(e for e in network.exchangers if e.exchanger_id != "E6")
        }
    )

    result = run_retrofit_search(
        _problem(),
        network,
        RetrofitSettings(
            max_modifications=1,
            beam_width=50,
            new_match_candidates=0,
            relocation_cost=5_000.0,
            relocation_candidates=100,
            **COSTS,
        ),
    )

    assert result.evaluated_designs > 1
    for design in result.frontier:
        e4 = next(e for e in design.network.exchangers if e.exchanger_id == "E4")
        assert e4.source_stream.endswith("H2")


def test_design_retrofit_runs_the_search_from_a_mapping(fake_solver):
    existing = {
        "recovery": [
            {"hot": "H3", "cold": "C2", "stage": 1, "area": 609.7, "id": "E1"},
            {"hot": "H3", "cold": "C1", "stage": 2, "area": 579.2, "id": "E2"},
            {"hot": "H1", "cold": "C1", "stage": 1, "area": 1008.5, "id": "E3"},
            {"hot": "H2", "cold": "C2", "stage": 2, "area": 117.96, "id": "E4"},
        ],
        "heaters": [{"stream": "C2", "utility": "HU", "area": 246.75, "id": "E7"}],
        "coolers": [
            {"stream": "H1", "area": 787.5, "id": "E5"},
            {"stream": "H2", "area": 104.6, "id": "E6"},
        ],
    }
    problem = _problem()
    stored = dict(problem.config)

    result = problem.design.retrofit(
        existing,
        max_modifications=1,
        new_match_candidates=1,
        new_utility_units=True,
        relocation_cost=5_000.0,
        relocation_candidates=1,
        max_added_area_fraction=0.5,
    )

    base = result.frontier[0]
    assert {e.exchanger_id: e.area for e in base.network.exchangers} == {
        "E1": 609.7,
        "E2": 579.2,
        "E3": 1008.5,
        "E4": 117.96,
        "E5": 787.5,
        "E6": 104.6,
        "E7": 246.75,
    }
    new_matches = [
        m for d in result.frontier for m in d.modifications if m.kind == "new_match"
    ]
    # A new match ($100,000/y on the fake) beats added area ($20,000/y), and
    # its unit cost defaults to the case's COSTING_HX_UNIT_COST.
    (match,) = new_matches
    assert match.fixed_cost >= 34_600.0
    # The search runs on a snapshot under a temporary configuration.
    assert dict(problem.config) == stored


INSTALLED = {
    "E1": 609.7,
    "E2": 579.2,
    "E3": 1008.5,
    "E4": 117.96,
    "E5": 787.5,
    "E6": 104.6,
    "E7": 246.75,
}


def test_the_structure_strategy_steps_by_structure_and_sizes_area(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    result = run_retrofit_search(
        _problem(),
        _existing_network(),
        RetrofitSettings(
            strategy="structure",
            max_modifications=2,
            new_match_candidates=2,
            **COSTS,
        ),
    )

    assert len(result.frontier) == 3
    for depth, design in enumerate(result.frontier):
        structural = [m for m in design.modifications if m.kind != "area_addition"]
        assert len(structural) == depth
    additions = [
        m
        for design in result.frontier[1:]
        for m in design.modifications
        if m.kind == "area_addition"
    ]
    # Every existing unit may grow on the fake; a unit keeps its added area
    # only when it is at least 1 % of its installed area (E3's 10 m2 on
    # 1,008.5 m2 is not), and each pays the area-addition cost once.
    assert additions
    for m in additions:
        assert m.added_area >= 0.01 * INSTALLED[m.exchanger_id]
        assert m.fixed_cost == pytest.approx(COSTS["area_addition_cost"])
        assert m.area_cost == pytest.approx(AREA_COST * m.added_area)
    assert "E3" not in {m.exchanger_id for m in additions}


def test_design_retrofit_takes_the_search_strategy(fake_solver):
    problem = _problem()

    result = problem.design.retrofit(
        _existing_network(),
        strategy="structure",
        ceiling_candidates=3,
        max_modifications=1,
        new_match_candidates=1,
    )

    (design,) = result.frontier[1:]
    assert [m.kind for m in design.modifications if m.kind != "area_addition"] == [
        "new_match"
    ]
    with pytest.raises(ValueError, match="strategy"):
        problem.design.retrofit(_existing_network(), strategy="greedy")


def test_design_retrofit_steps_by_structure_by_default(fake_solver):
    result = _problem().design.retrofit(
        _existing_network(), max_modifications=2, new_match_candidates=2
    )

    for depth, design in enumerate(result.frontier):
        structural = [m for m in design.modifications if m.kind != "area_addition"]
        assert len(structural) == depth
    assert any(
        m.kind == "area_addition" for d in result.frontier for m in d.modifications
    )


def test_the_ceiling_ranks_relocations_that_give_up_more_than_they_gain(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Every relocation now scores below zero: the move gives up more duty
    # than its new position's potential. The stepwise search drops such
    # moves; the structure search lets the ceiling judge them.
    monkeypatch.setattr(search, "match_potential", lambda *args, **kwargs: 0.0)
    ranked = []
    ceiling = search._Evaluator.ceiling

    def spy(self, state):
        ranked.append(state.moves[-1].kind)
        return ceiling(self, state)

    monkeypatch.setattr(search._Evaluator, "ceiling", spy)

    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            new_match_candidates=1,
            relocation_cost=5_000.0,
            **COSTS,
        ),
    )

    assert ranked.count("relocation") > 0


def test_relocations_and_new_matches_each_get_their_best_solved(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # On the fake a new match always has the lower ceiling (one more
    # recovery match), so one shared quota would solve new matches only.
    solved = []
    sized = search._Evaluator.sized

    def spy(self, state):
        solved.append(state.moves[-1].kind)
        return sized(self, state)

    monkeypatch.setattr(search._Evaluator, "sized", spy)

    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            new_match_candidates=2,
            relocation_cost=5_000.0,
            relocation_candidates=4,
            **COSTS,
        ),
    )

    assert solved.count("new_match") == 2
    assert solved.count("relocation") == 2


def test_the_structure_search_ranks_every_relocation_by_its_ceiling(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # The pre-score barely tracks the ceiling (the Smith case's best move
    # scores 127th of 395), so the structure search caps nothing before
    # the ceiling ranking: relocation_candidates bounds the stepwise search.
    ranked = []
    ceiling = search._Evaluator.ceiling

    def spy(self, state):
        ranked.append(state.moves[-1].kind)
        return ceiling(self, state)

    monkeypatch.setattr(search._Evaluator, "ceiling", spy)

    def relocations_ranked(candidates: int) -> int:
        ranked.clear()
        search.run_retrofit_search(
            _problem(),
            _existing_network(),
            search.RetrofitSettings(
                max_modifications=1,
                new_match_candidates=1,
                relocation_cost=5_000.0,
                relocation_candidates=candidates,
                **COSTS,
            ),
        )
        return ranked.count("relocation")

    assert relocations_ranked(1) == relocations_ranked(1_000) > 1


def test_hens_max_parallel_ranks_ceilings_on_threads_with_the_same_result(
    fake_solver, monkeypatch
):
    import threading

    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.analysis.parallelism import supported_workers

    threads = set()
    ceiling = search._Evaluator.ceiling

    def spy(self, state):
        threads.add(threading.current_thread().name)
        return ceiling(self, state)

    monkeypatch.setattr(search._Evaluator, "ceiling", spy)

    def run(max_parallel: int):
        case = json.loads(read_sample_case(CASE))
        case["options"]["HENS_MAX_PARALLEL"] = max_parallel
        result = search.run_retrofit_search(
            PinchProblem(case),
            _existing_network(),
            search.RetrofitSettings(
                max_modifications=2, relocation_cost=5_000.0, **COSTS
            ),
        )
        return result.evaluated_designs, [
            (d.hot_utility, d.net_annual_benefit) for d in result.frontier
        ]

    serial = run(1)
    assert threads == {threading.main_thread().name}
    threads.clear()
    assert run(4) == serial
    # Pyodide cannot start threads, so the search stays serial there.
    if supported_workers(4) > 1:
        assert threading.main_thread().name not in threads
    else:
        assert threads == {threading.main_thread().name}


def test_the_ceiling_minimises_utility_cost_not_duty(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # The ranking reads the ceiling's utility cost, so the ceiling must
    # minimise it: with several utilities at different prices, minimising
    # duty leaves the split between them arbitrary.
    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(max_modifications=1, **COSTS),
    )

    assert fake_solver.goals["retrofit-ceiling"] == {"utility cost"}


@pytest.mark.parametrize("strategy", ["structure", "stepwise"])
def test_hens_max_parallel_solves_each_step_on_threads_with_the_same_result(
    fake_solver, monkeypatch, strategy
):
    import threading

    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.analysis.parallelism import supported_workers

    threads = set()
    evaluate = search._Evaluator.evaluate

    def spy(self, state):
        if state.moves:
            threads.add(threading.current_thread().name)
        return evaluate(self, state)

    monkeypatch.setattr(search._Evaluator, "evaluate", spy)

    def run(max_parallel: int):
        case = json.loads(read_sample_case(CASE))
        case["options"]["HENS_MAX_PARALLEL"] = max_parallel
        result = search.run_retrofit_search(
            PinchProblem(case),
            _existing_network(),
            search.RetrofitSettings(max_modifications=2, strategy=strategy, **COSTS),
        )
        return result.evaluated_designs, [
            (d.net_annual_benefit, [m.exchanger_id for m in d.modifications])
            for d in result.frontier
        ]

    serial = run(1)
    assert threads == {threading.main_thread().name}
    threads.clear()
    assert run(4) == serial
    if supported_workers(4) > 1:
        assert threading.main_thread().name not in threads


def test_the_stepwise_search_adds_area_only_where_more_area_is_worth_something(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Every installed unit is at its cap on the fake, but the solver's
    # duals say only the first recovery unit's area is worth anything.
    fake_solver.area_values = lambda spec: {
        **{("recovery", r): 0.0 for r in spec.recovery_areas},
        **{("utility", e): 0.0 for e in spec.utility_areas},
        ("recovery", min(spec.recovery_areas)): 50.0,
    }
    tried = []
    evaluate = search._Evaluator.evaluate

    def spy(self, state):
        if state.moves and state.moves[-1].kind == "area_addition":
            tried.append(state.moves[-1].exchanger_id)
        return evaluate(self, state)

    monkeypatch.setattr(search._Evaluator, "evaluate", spy)

    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(max_modifications=1, strategy="stepwise", **COSTS),
    )

    assert len(tried) == 1


def test_the_stepwise_search_can_enhance_an_existing_unit_at_its_cap(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Area additions and new units are priced out, so the best first step
    # is enhancing E3, the only unit with an enhancement factor.
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            strategy="stepwise",
            new_unit_cost=1e9,
            area_addition_cost=1e9,
            split_cost=1e4,
            enhancement_factors={"E3": 1.3},
            enhancement_cost=500.0,
            enhancement_area_cost=10.0,
        ),
    )

    (step,) = result.frontier[1].modifications
    assert step.kind == "enhancement"
    assert step.exchanger_id == "E3"
    assert step.added_area == 0.0
    # The paper's insert cost: $500 plus $10 per m2 of the unit's area.
    assert step.fixed_cost == pytest.approx(500.0 + 10.0 * 1008.5)
    assert step.area_cost == 0.0
    assert result.frontier[1].annual_savings == pytest.approx(20_000.0)


def test_an_enhanced_unit_records_its_factor_in_the_networks_json(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Review finding 4: the factor lived only in source_metadata, which the
    # JSON drops, so a later rating treated the unit as un-enhanced.
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            strategy="stepwise",
            new_unit_cost=1e9,
            area_addition_cost=1e9,
            split_cost=1e4,
            enhancement_factors={"E3": 1.3},
            enhancement_cost=500.0,
        ),
    )

    saved = json.loads(result.frontier[1].network.model_dump_json())
    factors = {
        e["exchanger_id"]: e.get("enhancement_factor") for e in saved["exchangers"]
    }
    assert factors["E3"] == pytest.approx(1.3)


def test_a_retrofits_networks_record_the_area_tolerance_they_were_rated_at(
    fake_solver,
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Review finding 27: a hand-written network is rated with its units 2 %
    # wider; the networks returned recorded a design rule and so defaulted
    # to no widening when rated or retrofitted again.
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(max_modifications=1, area_tolerance=0.02, **COSTS),
    )

    for design in result.frontier:
        assert design.network.summary_metrics.get("area_tolerance") == 0.02


def test_a_unit_enhanced_before_is_rated_enhanced_in_its_retrofit(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # A network an enhanced retrofit returned, retrofitted again: its base
    # is rated, and verified, with E3's inserts in place.
    existing = _existing_network()
    existing = existing.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"enhancement_factor": 1.3})
                if e.exchanger_id == "E3"
                else e
                for e in existing.exchangers
            )
        }
    )
    verified = []

    def record(network):
        areas = {e.exchanger_id: e.area for e in network.exchangers}
        verified.append(areas["E3"])
        return ()

    fake_solver.reject = record
    search.run_retrofit_search(
        _problem(),
        existing,
        search.RetrofitSettings(max_modifications=0, area_tolerance=0.02, **COSTS),
    )

    assert verified[0] == pytest.approx(1008.5 * 1.02 * 1.3)


def test_an_enhanced_unit_is_verified_at_its_enhanced_capacity(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # Verification sizes each unit at the base heat transfer coefficient,
    # so an enhanced unit must be judged as its widened area times the
    # factor, as the model rates it.
    verified = []

    def record(network):
        areas = {e.exchanger_id: e.area for e in network.exchangers}
        verified.append(areas["E3"])
        return ()

    fake_solver.reject = record
    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            strategy="stepwise",
            area_tolerance=0.02,
            enhancement_factors={"E3": 1.3},
            **COSTS,
        ),
    )

    assert verified[0] == pytest.approx(1008.5 * 1.02)
    assert pytest.approx(1008.5 * 1.02 * 1.3) in verified


def test_the_structure_search_enhances_units_it_would_enlarge(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # On the fake an enhanced unit saves $20,000/y; at $500 an insert is
    # worth it, so each sized structure keeps E1 enhanced as well as
    # enlarged (the fake still adds its area).
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            enhancement_factors={"E1": 1.3},
            enhancement_cost=500.0,
            **COSTS,
        ),
    )

    kinds = {(m.kind, m.exchanger_id) for m in result.frontier[1].modifications}
    assert ("enhancement", "E1") in kinds
    assert ("area_addition", "E1") in kinds
    structural = [
        m
        for m in result.frontier[1].modifications
        if m.kind not in {"area_addition", "enhancement"}
    ]
    assert len(structural) == 1


def test_a_unit_given_area_in_one_step_can_be_enhanced_in_the_next(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # New units and inserts are priced so the first step's beam holds area
    # additions only; the second step must still offer each enlarged unit
    # an insert (it may replace part of the added area).
    states = []
    evaluate = search._Evaluator.evaluate

    def spy(self, state):
        states.append(state)
        return evaluate(self, state)

    monkeypatch.setattr(search._Evaluator, "evaluate", spy)
    units = ("E1", "E2", "E3", "E4", "E5", "E6", "E7")
    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=2,
            strategy="stepwise",
            new_unit_cost=1e9,
            area_addition_cost=8_650.0,
            split_cost=1e4,
            enhancement_factors=dict.fromkeys(units, 1.3),
            enhancement_cost=1e6,
        ),
    )

    assert any(state.enlarged & state.enhanced for state in states)


def test_enhancement_factors_for_unknown_exchangers_are_an_error(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    with pytest.raises(ValueError, match="enhancement_factors.*E9"):
        search.run_retrofit_search(
            _problem(),
            _existing_network(),
            search.RetrofitSettings(
                max_modifications=1,
                enhancement_factors={"E1": 1.3, "E9": 1.2},
                **COSTS,
            ),
        )


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (
            {"enhancement_pressure_drops": {"E9": ("C1", 5.0)}},
            "enhancement_pressure_drops.*E9",
        ),
        (
            {"enhancement_pressure_drops": {"E1": ("C9", 5.0)}},
            "enhancement_pressure_drops.*C9",
        ),
        ({"pressure_drop_allowances": {"C9": 30.0}}, "pressure_drop_allowances.*C9"),
    ],
)
def test_pressure_drop_settings_must_name_existing_exchangers_and_streams(
    fake_solver, extra, match
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    with pytest.raises(ValueError, match=match):
        search.run_retrofit_search(
            _problem(),
            _existing_network(),
            search.RetrofitSettings(
                max_modifications=1,
                enhancement_factors={"E1": 1.3},
                **extra,
                **COSTS,
            ),
        )


def test_the_structure_search_keeps_inserts_within_the_pressure_drop_allowance(
    fake_solver,
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # E1 and E2 are both enlarged on the fake and both worth an insert, but
    # C1 can take only one insert's pressure drop.
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            enhancement_factors={"E1": 1.3, "E2": 1.3},
            enhancement_cost=500.0,
            enhancement_pressure_drops={"E1": ("C1", 10.0), "E2": ("C1", 10.0)},
            pressure_drop_allowances={"C1": 15.0},
            **COSTS,
        ),
    )

    enhanced = [
        m.exchanger_id
        for m in result.frontier[1].modifications
        if m.kind == "enhancement"
    ]
    assert len(enhanced) == 1


def test_competing_inserts_are_chosen_by_their_return_per_unit_of_pressure_drop(
    fake_solver,
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # E1 and E2 are both enlarged by the same area on the fake and each
    # insert saves the same; E2's costs a little less and adds a third of
    # E1's pressure drop, and C1 takes only one of them.
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            enhancement_factors={"E1": 1.3, "E2": 1.3},
            enhancement_cost=500.0,
            enhancement_area_cost=10.0,
            enhancement_pressure_drops={"E1": ("C1", 12.0), "E2": ("C1", 4.0)},
            pressure_drop_allowances={"C1": 15.0},
            **COSTS,
        ),
    )

    enhanced = [
        m.exchanger_id
        for m in result.frontier[1].modifications
        if m.kind == "enhancement"
    ]
    assert enhanced == ["E2"]


def test_an_insert_is_rejected_once_a_relocation_takes_its_stream_away():
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.moves import (
        NewMatch,
        apply_relocation,
    )

    # E4 (H2-C2) has its insert on C2; moved to H2-C1 it no longer serves
    # C2, so its insert's pressure drop has no stream to be checked against.
    settings = search.RetrofitSettings(
        enhancement_factors={"E4": 1.3},
        enhancement_pressure_drops={"E4": ("C2", 5.0)},
        pressure_drop_allowances={"C2": 30.0},
    )
    network = _existing_network()
    moved = apply_relocation(network, "E4", NewMatch("H2", "C1", 1, False))

    assert search._within_pressure_drop({"E4"}, settings, network)
    assert not search._within_pressure_drop({"E4"}, settings, moved)


@pytest.mark.parametrize("strategy", ["structure", "stepwise"])
def test_a_structure_the_model_cannot_build_is_dropped(fake_solver, strategy):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # A move can leave streams with no utility exchanger whose loads cannot
    # balance; the model refuses to build it. The search drops the move.
    fake_solver.unbuildable = lambda spec: len(spec.recovery) > 4
    result = search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1, strategy=strategy, relocation_cost=5_000.0, **COSTS
        ),
    )

    assert not any(
        m.kind == "new_match" for d in result.frontier for m in d.modifications
    )


def test_ceiling_relocations_caps_the_relocations_ranked_per_design(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # A large network can offer thousands of relocations (14,617 on the
    # pulp mill); the structure search ranks at most ceiling_relocations
    # of them per design, the best pre-scored first.
    ranked = []
    ceiling = search._Evaluator.ceiling

    def spy(self, state):
        ranked.append(state.moves[-1].kind)
        return ceiling(self, state)

    monkeypatch.setattr(search._Evaluator, "ceiling", spy)
    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(
            max_modifications=1,
            new_match_candidates=1,
            relocation_cost=5_000.0,
            ceiling_relocations=2,
            **COSTS,
        ),
    )

    assert ranked.count("relocation") == 2


def test_verification_uses_the_models_rating_allowance_for_installed_units(
    fake_solver,
):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    # The model reports how much more area verification needs than its cap
    # for each installed unit (its design calibration and Chen's LMTD);
    # verification widens the unit by it, so the two judge alike.
    fake_solver.rating_allowances = lambda spec: {
        **{("recovery", r): 1.1 for r in spec.recovery_areas},
        **{("utility", e): 1.1 for e in spec.utility_areas},
    }
    verified = []

    def record(network):
        verified.append({e.exchanger_id: e.area for e in network.exchangers})
        return ()

    fake_solver.reject = record
    search.run_retrofit_search(
        _problem(),
        _existing_network(),
        search.RetrofitSettings(max_modifications=0, area_tolerance=0.02, **COSTS),
    )

    assert verified[0]["E3"] == pytest.approx(1008.5 * 1.02 * 1.1)
    assert verified[0]["E7"] == pytest.approx(246.75 * 1.02 * 1.1)


@pytest.mark.parametrize("strategy", ["stepwise", "structure"])
@pytest.mark.parametrize("kind", ["new_match", "relocation"])
def test_repiping_cost_prices_every_stream_a_move_repipes(fake_solver, strategy, kind):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.domain.enums import HeatExchangerKind

    # A new match repipes both its streams, and a paired end heater or
    # cooler its stream. A relocation repipes the streams it leaves and
    # joins; a stream it stays on, in the same stage, keeps its piping.
    if kind == "relocation":
        # New matches and added area fail, so the best step is a relocation.
        fake_solver.fail = lambda spec: (
            len(spec.recovery) > 4
            or bool(spec.enlargeable_recovery or spec.enlargeable_utilities)
        )
    existing = _existing_network()
    before = {e.exchanger_id: e for e in existing.exchangers}
    repiping = 2_000.0
    result = run_retrofit_search(
        _problem(),
        existing,
        RetrofitSettings(
            strategy=strategy,
            max_modifications=1,
            relocation_cost=5_000.0,
            new_utility_units=True,
            repiping_cost=repiping,
            **COSTS,
        ),
    )

    design = result.frontier[1]
    moves = [m for m in design.modifications if m.kind == kind]
    assert len(moves) == 1
    for m in design.modifications:
        if m.kind in {"area_addition", "enhancement"}:
            assert m.repiped_streams == ()
    m = moves[0]
    expected = {m.hot_stream, m.cold_stream}
    if kind == "relocation":
        old = before[m.exchanger_id]
        kept = (
            {old.source_stream, old.sink_stream}.intersection(expected)
            if not m.new_stage and m.stage == old.stage
            else set()
        )
        expected = (expected | {old.source_stream, old.sink_stream}) - kept
    fixed = {"new_match": COSTS["new_unit_cost"], "relocation": 5_000.0}[kind]
    fixed += COSTS["split_cost"] * len(m.new_splits)
    if m.utility_exchanger_id is not None:
        utility = next(
            e
            for e in design.network.exchangers
            if e.exchanger_id == m.utility_exchanger_id
        )
        heater = utility.kind is HeatExchangerKind.HOT_UTILITY
        expected.add(utility.sink_stream if heater else utility.source_stream)
        fixed += COSTS["new_unit_cost"]
    assert set(m.repiped_streams) == expected
    assert len(m.repiped_streams) == len(expected)
    assert m.fixed_cost == pytest.approx(fixed + repiping * len(expected))


def test_a_paired_utility_on_a_stream_the_match_repipes_is_charged_once(fake_solver):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    # Only a new match paired with a new end utility on one of its own
    # streams solves (a new cooler on H3, which has none, with an H3 match).
    def shares_a_stream(spec) -> bool:
        match, utility = spec.recovery[-1], spec.utilities[-1]
        stream = match.hot if utility.side == "cold" else match.cold
        return len(spec.utilities) == 4 and utility.stream == stream

    fake_solver.fail = lambda spec: len(spec.recovery) > 4 and not shares_a_stream(spec)
    result = run_retrofit_search(
        _problem(),
        _existing_network(),
        RetrofitSettings(
            max_modifications=1,
            new_match_candidates=50,
            ceiling_candidates=50,
            new_utility_units=True,
            repiping_cost=1_000.0,
            **COSTS,
        ),
    )

    (match,) = [m for m in result.frontier[1].modifications if m.kind == "new_match"]
    assert match.utility_exchanger_id is not None
    assert sorted(match.repiped_streams) == sorted(
        {match.hot_stream, match.cold_stream}
    )
    fixed = 2 * COSTS["new_unit_cost"] + COSTS["split_cost"] * len(match.new_splits)
    assert match.fixed_cost == pytest.approx(fixed + 2 * 1_000.0)


def test_design_retrofit_takes_the_repiping_cost(fake_solver):
    result = _problem().design.retrofit(
        _existing_network(),
        max_modifications=1,
        new_match_candidates=1,
        new_unit_cost=0.0,
        repiping_cost=3_000.0,
    )

    (match,) = [m for m in result.frontier[1].modifications if m.kind == "new_match"]
    assert len(match.repiped_streams) == 2
    assert match.fixed_cost == pytest.approx(6_000.0)


def test_a_carnot_heat_pump_with_a_free_compressor_is_warned_about(fake_solver):
    """``heat_pump_cost`` is 0 by default, which prices a Carnot heat pump
    as its two exchangers alone: on this case a 15 MW machine cost $69,200,
    two exchanger unit costs, and the search installed it."""
    import warnings

    def retrofit(**heat_pump):
        return _problem().design.retrofit(
            _existing_network(), max_modifications=0, **COSTS, **heat_pump
        )

    with pytest.warns(UserWarning, match="heat_pump_cost"):
        retrofit(heat_pump_cycle="carnot")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        retrofit(heat_pump_cycle="carnot", heat_pump_cost=300.0)
        retrofit()


def test_an_unknown_heat_pump_cycle_is_an_error(fake_solver):
    with pytest.raises(ValueError, match="heat_pump_cycle.*brayton"):
        _problem().design.retrofit(_existing_network(), heat_pump_cycle="brayton")
    assert fake_solver.solved == 0


def test_a_bare_stream_name_two_zones_share_is_refused():
    """An existing network naming ``H1`` when ``A.H1`` and ``B.H1`` both
    exist cannot say which stream it means; mapping both to ``H1`` would
    let one stream's ends and CP stand for the other's."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        _existing_names,
    )

    existing = SimpleNamespace(
        exchangers=(SimpleNamespace(source_stream="H1", sink_stream="A.C1"),)
    )
    axes = {
        "hot_process_streams": {"A.H1": 0, "B.H1": 1},
        "cold_process_streams": {"A.C1": 0},
    }

    with pytest.raises(ValueError, match="'H1'.*A.H1.*B.H1"):
        _existing_names(axes, existing)


def test_a_bare_name_beside_its_qualified_name_is_still_refused():
    """``A.H1`` named in full beside a bare ``H1`` leaves ``B.H1`` the only
    key the bare name could map to; the bare name still fits both zones."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        _existing_names,
    )

    existing = SimpleNamespace(
        exchangers=(
            SimpleNamespace(source_stream="A.H1", sink_stream="A.C1"),
            SimpleNamespace(source_stream="H1", sink_stream="A.C1"),
        )
    )
    axes = {
        "hot_process_streams": {"A.H1": 0, "B.H1": 1},
        "cold_process_streams": {"A.C1": 0},
    }

    with pytest.raises(ValueError, match="'H1'.*A.H1.*B.H1"):
        _existing_names(axes, existing)


def test_a_name_one_stream_has_exactly_is_not_a_tail_of_another():
    """``H1`` names the stream keyed ``H1``; ``B.H1`` keeps its own name."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        _existing_names,
    )

    existing = SimpleNamespace(
        exchangers=(SimpleNamespace(source_stream="H1", sink_stream="C1"),)
    )
    axes = {
        "hot_process_streams": {"H1": 0, "B.H1": 1},
        "cold_process_streams": {"C1": 0},
    }

    assert _existing_names(axes, existing) == {
        "H1": "H1",
        "B.H1": "B.H1",
        "C1": "C1",
    }


def test_a_bare_stream_name_one_zone_has_maps_to_it():
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        _existing_names,
    )

    existing = SimpleNamespace(
        exchangers=(SimpleNamespace(source_stream="H1", sink_stream="C1"),)
    )
    axes = {
        "hot_process_streams": {"A.H1": 0, "B.H2": 1},
        "cold_process_streams": {"A.C1": 0},
    }

    assert _existing_names(axes, existing) == {
        "A.H1": "H1",
        "B.H2": "B.H2",
        "A.C1": "C1",
    }


# A two-process site's network, given as the documented mapping (the
# selected total site network of tests/application's ``_site``).
SITE_EXISTING = {
    "recovery": [
        {
            "hot": "Heating.H1",
            "cold": "Heating.C1",
            "stage": 2,
            "area": 2.33,
            "id": "E1",
        },
        {
            "hot": "Heating.H2",
            "cold": "Heating.C1",
            "stage": 4,
            "area": 6.0,
            "id": "E2",
        },
        {
            "hot": "Cooling.H3",
            "cold": "Cooling.C2",
            "stage": 5,
            "area": 2.8,
            "id": "E3",
        },
        {
            "hot": "Cooling.H3",
            "cold": "Cooling.C3",
            "stage": 3,
            "area": 6.0,
            "id": "E4",
        },
    ],
    "heaters": [{"stream": "Heating.C1", "utility": "HPS", "area": 1.18, "id": "E5"}],
    "coolers": [{"stream": "Cooling.H3", "utility": "CW", "area": 1.44, "id": "E6"}],
    "stage_count": 5,
}


def _tried_matches(monkeypatch) -> list[tuple[str, str]]:
    """Record the stream pair of every new match and relocation tried."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    tried: list[tuple[str, str]] = []
    new_match, relocation = search.apply_new_match, search.apply_relocation

    def spy_new_match(network, match, exchanger_id):
        tried.append((match.hot, match.cold))
        return new_match(network, match, exchanger_id)

    def spy_relocation(network, exchanger_id, match):
        tried.append((match.hot, match.cold))
        return relocation(network, exchanger_id, match)

    monkeypatch.setattr(search, "apply_new_match", spy_new_match)
    monkeypatch.setattr(search, "apply_relocation", spy_relocation)
    return tried


@pytest.mark.parametrize("strategy", ["structure", "stepwise"])
def test_a_multi_process_retrofit_matches_streams_only_within_a_process(
    fake_solver, monkeypatch, strategy
):
    from tests.application.test_site_heat_exchanger_network import _site

    tried = _tried_matches(monkeypatch)

    with pytest.warns(UserWarning, match="site utility balance"):
        result = _site().design.retrofit(
            SITE_EXISTING,
            strategy=strategy,
            max_modifications=1,
            new_match_candidates=20,
            relocation_cost=0.0,
            relocation_candidates=20,
        )

    assert tried
    assert all(hot.split(".")[0] == cold.split(".")[0] for hot, cold in tried)
    assert len(result.frontier) == 2


def test_a_single_process_retrofit_screens_every_pair_without_a_site_warning(
    fake_solver, monkeypatch, recwarn
):
    tried = _tried_matches(monkeypatch)

    _problem().design.retrofit(
        _existing_network(), max_modifications=1, new_match_candidates=20
    )

    assert not [w for w in recwarn if "site utility balance" in str(w.message)]
    # H1 is matched with both cold streams, as before.
    assert {("H1", "C1"), ("H1", "C2")} <= set(tried)


def test_a_two_process_retrofit_links_the_processes_through_a_heat_recovery_loop(
    fake_solver,
):
    """Process A has only H1 and process B only C1, so no direct match is
    allowed; a loop between them is proposed, priced as its two new
    exchangers, the loop cost and two repiped streams, and it lowers the
    retrofit objective. Its two utilities are linked as a balanced pair."""
    from tests.analysis.heat_exchanger_networks.test_retrofit_loops import (
        TWO_PROCESS_EXISTING,
        _two_processes,
    )

    problem = _two_processes()
    costing = problem.master_zone.config.costing
    unit_area_cost = costing.hx_area_coeff * NEW_UNIT_AREA**costing.hx_area_exp
    with pytest.warns(UserWarning, match="heat recovery loop"):
        result = problem.design.retrofit(
            TWO_PROCESS_EXISTING,
            max_modifications=1,
            new_unit_cost=34_600.0,
            area_addition_cost=1.0,
            repiping_cost=2_000.0,
            heat_recovery_loop_cost=50_000.0,
        )

    base, design = result.frontier
    # The fake also enlarges both existing units, as area additions.
    (loop,) = [m for m in design.modifications if m.kind != "area_addition"]
    assert loop.kind == "heat_recovery_loop"
    assert (loop.hot_stream, loop.cold_stream) == ("A.H1", "B.C1")
    # Midway between H1's target (120 C) and C1's (90 C).
    assert loop.loop_temperature == pytest.approx(105.0)
    assert loop.loop_duty == pytest.approx(100.0)
    assert loop.exchanger_id == "new:A.H1->Loop A.H1->B.C1:cooler"
    assert loop.utility_exchanger_id == "new:Loop A.H1->B.C1:heater->B.C1"
    assert loop.repiped_streams == ("A.H1", "B.C1")
    assert loop.fixed_cost == pytest.approx(2 * 34_600.0 + 50_000.0 + 2 * 2_000.0)
    assert loop.area_cost == pytest.approx(2 * unit_area_cost)
    assert design.net_annual_benefit > base.net_annual_benefit
    # The loop's own heat is neither hot nor cold utility.
    assert design.hot_utility == pytest.approx(design.utility_cost / 100.0 - 100.0)
    utilities, loops = fake_solver.utilities[-1], fake_solver.loops[-1]
    ((cooler, heater),) = loops
    assert (utilities[cooler].side, utilities[heater].side) == ("cold", "hot")


def test_the_loop_option_turns_heat_recovery_loops_off(fake_solver):
    from tests.analysis.heat_exchanger_networks.test_retrofit_loops import (
        TWO_PROCESS_EXISTING,
        _two_processes,
    )

    with pytest.warns(UserWarning, match="site utility balance") as caught:
        result = _two_processes().design.retrofit(
            TWO_PROCESS_EXISTING,
            max_modifications=1,
            new_unit_cost=0.0,
            options={"HENS_RETROFIT_LOOPS": False},
        )

    assert len(result.frontier) == 1
    assert not fake_solver.loops or not any(fake_solver.loops)
    assert not [w for w in caught if "heat recovery loop" in str(w.message)]


def test_a_single_process_retrofit_proposes_no_heat_recovery_loop(fake_solver):
    result = _problem().design.retrofit(
        _existing_network(), max_modifications=1, new_match_candidates=20
    )

    assert not any(fake_solver.loops)
    assert all(
        m.kind != "heat_recovery_loop"
        for design in result.frontier
        for m in design.modifications
    )


def test_a_heater_may_switch_to_another_hot_utility(fake_solver):
    """With a ``utility_switch_cost`` the search offers each existing heater
    the case's other hot utilities: E7 on HU may move to LP, priced at the
    switch cost, with no area and no repiping of its process stream."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    data = json.loads(read_sample_case(CASE))
    hu = next(u for u in data["utilities"] if u["name"] == "HU")
    data["utilities"].append(
        hu
        | {
            "name": "LP",
            "t_supply": {"unit": "degC", "value": 300.0},
            "t_target": {"unit": "degC", "value": 299.0},
            "price": {"unit": "$/MWh", "value": 20.0},
        }
    )

    result = run_retrofit_search(
        PinchProblem(data),
        _existing_network(),
        RetrofitSettings(
            max_modifications=1,
            # No new matches screened; one change of each kind solved.
            ceiling_candidates=0,
            new_match_candidates=1,
            utility_switch_cost=5_000.0,
            **COSTS,
        ),
    )

    switches = [
        m
        for d in result.frontier
        for m in d.modifications
        if m.kind == "utility_switch"
    ]
    assert [
        (m.exchanger_id, m.hot_stream, m.cold_stream, m.fixed_cost, m.added_area)
        for m in switches
    ] == [
        # A utility the existing network does not name keeps its solver
        # name, as a new end heater's does.
        ("E7", "Hot Utility.LP", "C2", 5_000.0, 0.0)
    ]


def test_a_utility_switch_takes_no_new_end_utility_with_it(fake_solver):
    """A switch is one change: ``new_utility_units`` pairs new end heaters
    and coolers with new matches and relocations only. With no new match
    or relocation screened, it adds no design to a search of switches."""
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )

    data = json.loads(read_sample_case(CASE))
    hu = next(u for u in data["utilities"] if u["name"] == "HU")
    data["utilities"].append(hu | {"name": "LP"})

    def evaluated(new_utility_units: bool) -> int:
        return run_retrofit_search(
            PinchProblem(data),
            _existing_network(),
            RetrofitSettings(
                max_modifications=1,
                ceiling_candidates=0,
                new_match_candidates=8,
                utility_switch_cost=5_000.0,
                new_utility_units=new_utility_units,
                **COSTS,
            ),
        ).evaluated_designs

    assert evaluated(True) == evaluated(False)


def test_a_candidates_solves_log_their_failures_quietly(fake_solver, monkeypatch):
    # Review finding 76 (G-HENR-11): a normal retrofit logged
    # "[Failed] [model: retrofit-ceiling]" at ERROR for every candidate it
    # simply dropped. A trial's failure is expected, as for the heuristic's
    # proposals: it is logged at DEBUG.
    import logging

    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    levels = []
    model_class = fixed_structure.FixedStructureModel
    solve = model_class.optimise

    def optimise(self, print_output):
        levels.append(getattr(self, "failure_log_level", logging.ERROR))
        return solve(self, print_output)

    monkeypatch.setattr(model_class, "optimise", optimise)
    problem = _problem()
    problem.target.direct_heat_integration()
    network = _existing_network()
    evaluator = search._Evaluator(problem, network, search.RetrofitSettings(), None)

    evaluator.ceiling(search._State(network, frozenset(), ()))

    assert levels == [logging.DEBUG]


def test_a_design_pays_for_the_room_it_leaves_an_existing_refrigerator(fake_solver):
    """The machine's 500 kW to air have 200 of the water's 400 kW beside the
    design's two coolers of 100 kW, at 8.568 $/MWh, and the rest leaves at
    100: its cost was one constant for every design (review of #878, air-1)."""
    source = json.loads(read_sample_case(CASE))
    source["utilities"][-1]["maximum_heat_flow"] = {"value": 400.0, "unit": "kW"}
    machine = NetworkHeatPump(
        machine="R1",
        cycle="carnot",
        condenser_duty=500.0,
        evaporator_duty=400.0,
        work=100.0,
        cop=4.0,
        electricity_cost=0.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        refrigeration=True,
        rejected_heat=500.0,
        rejected_by_period=(500.0,),
    )
    existing = _existing_network().model_copy(
        update={"heat_pumps": (machine,), "utility_cost": 600_000.0}
    )

    result = PinchProblem(source).design.retrofit(existing, max_modifications=0)

    (design,) = result.frontier
    kept = design.network.heat_pumps[0]
    assert kept.rejected_heat_cost == pytest.approx(
        (200.0 * 8.568 + 300.0 * 100.0) * 8.4
    )
    assert design.utility_cost == pytest.approx(600_000.0 + kept.operating_cost)
    assert design.network.utility_cost == pytest.approx(design.utility_cost)
