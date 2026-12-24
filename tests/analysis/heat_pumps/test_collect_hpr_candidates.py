"""Any search can run on the HPR search's cache, budget and diagnostics."""

from __future__ import annotations

import pytest

import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult

from .helpers import _base_args


def _penalised_above_a_half(point, _args, **_kwargs) -> HPRBackendResult:
    x = float(point[0])
    return HPRBackendResult(
        obj=1.0 - x,
        utility_tot=1.0,
        w_net=1.0,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        feasibility_penalty=max(x - 0.5, 0.0),
        success=True,
    )


def test_a_search_is_ranked_on_the_objective_with_the_penalty_weighed_more():
    def search(cost):
        for x in (0.25, 0.5, 0.75):
            cost((x,))

    candidates = adapter.collect_hpr_candidates(
        search,
        objective=_penalised_above_a_half,
        args=_base_args(),
        penalty_weight=100.0,
    )

    assert [candidate.point for candidate in candidates] == [(0.5,), (0.25,), (0.75,)]
    assert candidates[-1].objective == pytest.approx(0.25 + 100.0 * 0.25)
    assert candidates.diagnostics.evaluated_count == 3
