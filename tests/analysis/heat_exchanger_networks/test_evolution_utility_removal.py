"""Network evolution also tries taking a heater or cooler out of a topology.

A stage-wise model prices every allowed heater and cooler as a unit, so a
continuous solve never drops one. Evolution offers, per branch, the topology
without the branch's smallest active stream-end heater or cooler.
"""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
    evolution as stagewise_evolution,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)


def _branch(
    *,
    cooler_duties=((160.0,), (1970.0,)),
    heater_duties=((480.0,),),
    coolers_allowed=None,
):
    """Two hot streams and one cold, one stage, one utility each side.

    The model is its own owner: one recovery match is active, every heater
    and cooler is feasible, and the solved duties are the ones given.
    """

    model = StageWiseModel.__new__(StageWiseModel)
    model.name = "root"
    model.TAC = 100.0
    model.mSuccess = 1
    model.tol = 1e-6
    model.I, model.J, model.S = 2, 1, 1
    model.NHU, model.NCU = 1, 1
    model.N_periods = 1
    model.m = SimpleNamespace(_path=tempfile.mkdtemp(prefix="openpinch-test-"))
    model.z = [[[1]], [[0]]]
    model.z_hu_feasible = [[1]]
    model.z_cu_feasible = [[1], [1]]
    model.z_hu_allowed = [[1]]
    model.z_cu_allowed = coolers_allowed or [[1], [1]]
    model.Q_h_by_period = [[list(row) for row in heater_duties]]
    model.Q_c_by_period = [[list(row) for row in cooler_duties]]
    model.get_lowest_benefit_HX_candidates = lambda limit: []
    model.get_max_benefit_HX_candidates = lambda limit: []
    return model


def test_evolution_offers_the_branch_without_its_smallest_utility_unit():
    model = _branch()
    frontier = [stagewise_evolution._EvolutionBranchState(model=model, best_tac=100.0)]

    specs = stagewise_evolution._evolution_candidate_specs(
        model, frontier, unit=0, n_ad_branches=1, n_rm_branches=1
    )

    (spec,) = specs
    assert spec.kind == "utility"
    # The 160 kW cooler on the first hot stream goes; the other stays.
    assert spec.utility_allowed == (None, [[0], [1]])
    assert spec.z_allowed == model.z


def test_evolution_offers_the_next_smallest_unit_once_the_smallest_was_tried():
    # The 160 kW cooler has to stay: its removal was tried and found nothing.
    model = _branch()
    tried = stagewise_evolution._topology_signature(model, model.z, (None, [[0], [1]]))

    spec = stagewise_evolution._utility_removal_spec(
        model, unit=1, branch_index=0, prev_case=model, seen_signatures={tried}
    )

    # The 480 kW heater comes next; the coolers both stay.
    assert spec is not None and spec.utility_allowed == ([[0]], None)


def test_a_recovery_move_keeps_the_branchs_removed_cooler_out():
    # The branch already took the first hot stream's cooler out.
    model = _branch(cooler_duties=((0.0,), (1970.0,)), coolers_allowed=[[0], [1]])

    spec = stagewise_evolution._evolution_candidate_spec(
        model,
        kind="plus",
        unit=1,
        branch_index=0,
        rank=1,
        prev_case=model,
        position=(1, 0, 0),
        z_value=1,
        seen_signatures=set(),
    )

    assert spec.utility_allowed == (None, [[0], [1]])
    # The removed cooler is part of the topology, so the same matches with
    # the cooler in are a different candidate.
    assert spec.signature != stagewise_evolution._topology_signature_from_z(
        model, spec.z_allowed
    )


def test_a_utility_move_builds_its_model_without_the_removed_unit(monkeypatch):
    model = _branch()
    model.framework, model.solver, model.solver_arrays = "TDM", "ipopt", None
    model.stages, model.dTmin, model.min_dqda = 1, 1.0, 0.0
    model.minimisation_goal, model.non_isothermal_model = "cost", False
    model.solver_options = {}
    built = {}

    class _Child:
        def __init__(self, **kwargs):
            built.update(kwargs)

        def set_initial_values_for_variables(self, parent):
            built["warm_start"] = parent

        def optimise(self, print_output):
            built["solved"] = True

    monkeypatch.setattr(stagewise_evolution, "_stagewise_model_class", lambda: _Child)
    (spec,) = stagewise_evolution._evolution_candidate_specs(
        model,
        [stagewise_evolution._EvolutionBranchState(model=model, best_tac=100.0)],
        unit=0,
        n_ad_branches=1,
        n_rm_branches=1,
    )

    stagewise_evolution._solve_evolution_candidate(model, spec, False)

    assert built["z_restriction"] == [model.z, None, [[0], [1]]]
    assert built["warm_start"] is model and built["solved"]


def test_an_evolution_trial_logs_its_failure_at_debug(monkeypatch):
    # A trial topology is expected to fail at times; each failure printed
    # "[Failed] [model: ...]" at ERROR, flooding a design's console.
    import logging

    model = _branch()
    model.framework, model.solver, model.solver_arrays = "TDM", "ipopt", None
    model.stages, model.dTmin, model.min_dqda = 1, 1.0, 0.0
    model.minimisation_goal, model.non_isothermal_model = "cost", False
    model.solver_options = {}
    children = []

    class _Child:
        def __init__(self, **kwargs):
            children.append(self)

        def set_initial_values_for_variables(self, parent):
            pass

        def optimise(self, print_output):
            self.level_at_solve = getattr(self, "failure_log_level", logging.ERROR)

    monkeypatch.setattr(stagewise_evolution, "_stagewise_model_class", lambda: _Child)
    (spec,) = stagewise_evolution._evolution_candidate_specs(
        model,
        [stagewise_evolution._EvolutionBranchState(model=model, best_tac=100.0)],
        unit=0,
        n_ad_branches=1,
        n_rm_branches=1,
    )

    stagewise_evolution._solve_evolution_candidate(model, spec, False)

    assert children[0].level_at_solve == logging.DEBUG
