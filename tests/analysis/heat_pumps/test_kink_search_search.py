"""The kink search as a heat pump target calls it."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
from OpenPinch.analysis.heat_pumps.kink_search.search import KinkSearch
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _cascade_stages,
    _parse_cascade_hp_state_variables,
)
from OpenPinch.contracts.hpr import HPRSearchBudget

from .helpers import _base_args
from .kink_search_helpers import stand_in_streams


def _candidates(args, cost):
    """The ranked candidates of a stand-in machine that costs ``cost(state)``."""

    def objective(x, args, **_kwargs):
        state = _parse_cascade_hp_state_variables(x, args)
        return HPRBackendResult(
            obj=cost(state),
            utility_tot=0.0,
            w_net=0.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            success=True,
        )

    search = KinkSearch(
        layout_of=_cascade_layout,
        parse=_parse_cascade_hp_state_variables,
        streams_of=lambda x, args: stand_in_streams(x, args, source_share=0.5),
        stages_of=_cascade_stages,
    )
    return search(objective=objective, args=args)


def _one_unit_args(**overrides):
    return _base_args(n_cond=1, n_evap=1, refrigerant_ls=["R134A"], **overrides)


def test_the_best_candidate_is_the_cheapest_design_of_the_machine():
    args = _one_unit_args()

    best = _candidates(
        args,
        lambda state: (
            500.0
            - state.Q_heat_base
            + (state.T_cond[0] - 85.0) ** 2
            + (state.T_evap[0] - 52.0) ** 2
        ),
    )[0]

    state = _parse_cascade_hp_state_variables(best.point, args)
    assert state.T_cond[0] == pytest.approx(85.5, abs=1.5)
    assert state.T_evap[0] == pytest.approx(52.0, abs=0.1)
    assert state.Q_heat_base > 0.0


def test_a_dry_fluid_is_searched_with_its_suction_gas_heated():
    args = _base_args(n_cond=1, n_evap=1, refrigerant_ls=["R601"])

    best = _candidates(args, lambda state: 500.0 - state.Q_heat_base)[0]

    [rise] = _parse_cascade_hp_state_variables(best.point, args).dT_ihx_gas_side
    assert rise > 1.0


def test_designs_may_cost_nothing():
    # With free electricity and no capital recovery they do.
    best = _candidates(
        _base_args(n_cond=2, n_evap=1, refrigerant_ls=["R134A", "R134A"]),
        lambda state: 0.0 if state.Q_heat_base > 0.0 else 500.0,
    )[0]

    assert best.objective == 0.0


def test_the_machine_off_ranks_first_where_no_design_beats_it():
    args = _one_unit_args()

    best = _candidates(args, lambda state: 500.0 + state.Q_heat_base)[0]

    assert _parse_cascade_hp_state_variables(best.point, args).Q_heat_base == 0.0
    assert best.objective == 500.0


def test_a_small_budget_is_not_all_spent_on_the_machine_off():
    # No levels run with the machine off, and there are more of them to try
    # than evaluations.
    args = _one_unit_args(search_budget=HPRSearchBudget(maximum_evaluations=5))

    best = _candidates(
        args,
        lambda state: (
            float("inf") if state.Q_heat_base == 0.0 else 500.0 - state.Q_heat_base
        ),
    )[0]

    assert best.objective < 500.0


def test_the_machine_off_is_the_only_candidate_where_nothing_can_run():
    args = _one_unit_args()

    candidates = _candidates(
        args, lambda state: 500.0 if state.Q_heat_base == 0.0 else float("inf")
    )

    assert [candidate.objective for candidate in candidates] == [500.0]
