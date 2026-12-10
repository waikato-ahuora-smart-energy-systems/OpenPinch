"""A Carnot candidate scores the same in the search as in the final result.

The search evaluates tens of thousands of candidates; the final result is
evaluated once. Each candidate the search scored is evaluated again both
ways on the sample cases, and every figure the search ranks by must agree.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

import OpenPinch
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.targeting import cascade_carnot, parallel_carnot
from OpenPinch.contracts.hpr import HPREvaluationMode, HPRTargetingError

SAMPLES = Path(OpenPinch.__file__).parent / "tutorials" / "sample_cases"

# Search figures, compared at 1e-9 relative and 1e-6 kW (or $/y) absolute.
FIELDS = (
    "obj",
    "feasibility_penalty",
    "utility_tot",
    "Q_ext_heat",
    "Q_ext_cold",
    "Q_cooling_water",
    "Q_refrigeration",
    "Q_amb_hot",
    "Q_amb_cold",
    "Q_amb_cold_condenser",
    "Q_air_to_air",
)

CASES = [
    ("basic_pinch.json", "carnot_heat_pump", {}),
    ("basic_pinch.json", "carnot_refrigeration", {}),
    ("chocolate_factory.json", "carnot_heat_pump", {"is_cascade_cycle": False}),
    ("crude_preheat_train.json", "carnot_heat_pump", {"condensers": 3}),
]


def _scored_candidates(monkeypatch, case: str, method: str, options: dict) -> list:
    calls = []
    for module in (cascade_carnot, parallel_carnot):
        real = module.evaluate_carnot_hpr_result

        def recording(*, _real=real, **kwargs):
            calls.append((_real, copy.deepcopy(kwargs)))
            return _real(**kwargs)

        monkeypatch.setattr(module, "evaluate_carnot_hpr_result", recording)
    problem = PinchProblem(str(SAMPLES / case), project_name="search")
    try:
        getattr(problem.target, method)(
            maximum_restarts=0, maximum_evaluations=40, **options
        )
    except HPRTargetingError:
        # A short search may find no design worth having; its candidates
        # were scored all the same.
        pass
    return calls


def test_a_level_with_no_phase_change_span_scores_alike():
    # THERMAL_DT_PHASE_CHANGE may be 0: a stream then widens itself to
    # 0.01 K, so the search must not cascade a level of no span.
    from OpenPinch.analysis.heat_pumps.common import shared
    from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState

    from .helpers import _base_args

    kwargs = dict(
        args=_base_args(dt_phase_change=0.0),
        state=HPRParsedState(
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            T_cond=np.array([100.0]),
            T_evap=np.array([60.0]),
        ),
        w_net=10.0,
        w_hpr=np.array([10.0]),
        Q_cond_total=np.array([40.0]),
        Q_evap_total=np.array([30.0]),
    )

    search = shared.evaluate_carnot_hpr_result(
        **kwargs, artifact_mode=HPREvaluationMode.SEARCH
    )
    final = shared.evaluate_carnot_hpr_result(
        **kwargs, artifact_mode=HPREvaluationMode.FINAL
    )

    for field in FIELDS:
        np.testing.assert_allclose(
            float(getattr(search, field)),
            float(getattr(final, field)),
            rtol=1e-9,
            atol=1e-6,
            err_msg=field,
        )


@pytest.mark.parametrize(("case", "method", "options"), CASES)
def test_search_and_final_evaluations_agree(monkeypatch, case, method, options):
    calls = _scored_candidates(monkeypatch, case, method, options)
    assert len(calls) > 10

    for evaluate, kwargs in calls:
        kwargs = {**kwargs, "debug": False}
        search = evaluate(**{**kwargs, "artifact_mode": HPREvaluationMode.SEARCH})
        final = evaluate(**{**kwargs, "artifact_mode": HPREvaluationMode.FINAL})
        for field in FIELDS:
            np.testing.assert_allclose(
                float(getattr(search, field)),
                float(getattr(final, field)),
                rtol=1e-9,
                atol=1e-6,
                err_msg=f"{case} {method}: {field}",
            )
