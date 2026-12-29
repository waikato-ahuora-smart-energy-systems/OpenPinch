"""The heat pump searches read the same air duties from any cascade grid.

Every cascade a short Carnot or vapour compression search makes on the
sample cases is recorded, and its air and utility duties must equal those
read from the full problem table, interval insertion included: points added
on straight segments of the cascade change nothing ``cascade_with_air``
reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import OpenPinch
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.common import shared
from OpenPinch.analysis.heat_pumps.common.air import cascade_with_air
from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.targeting import cascade
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain.enums import ProblemTableLabel
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.problem_table_intervals import canonical_temperature_values
from OpenPinch.domain.stream_collection import StreamCollection

SAMPLES = Path(OpenPinch.__file__).parent / "tutorials" / "sample_cases"
# A vapour compression search scores its candidates on ``LinearSegments``.
COLLECTIONS = (StreamCollection, LinearSegments)
DUTIES = ("Q_ext_top", "Q_ext_bottom", "Q_air_source", "Q_air_sink", "Q_cooling_water")

CASES = [
    ("basic_pinch.json", "carnot_heat_pump", {}),
    ("chocolate_factory.json", "carnot_heat_pump", {"is_cascade_cycle": False}),
    ("crude_preheat_train.json", "carnot_refrigeration", {}),
    ("basic_pinch.json", "vapour_compression_heat_pump", {}),
]


def _view(streams, args):
    if isinstance(streams, COLLECTIONS):
        return streams.segment_numeric_view(args.period_idx)
    return streams


def _full_problem_table(hot, cold) -> ProblemTable:
    """The problem table with its interval insertion, from numeric views."""
    pt = ProblemTable(
        {
            ProblemTableLabel.T: canonical_temperature_values(
                np.concatenate(
                    (hot.t_min_star, hot.t_max_star, cold.t_min_star, cold.t_max_star)
                )
            )
        }
    )
    cascade.problem_table_algorithm(pt=pt, hot_streams=hot, cold_streams=cold)
    if cascade.get_heat_recovery_target_from_pt(pt) > 1e-6:
        cascade._insert_temperature_interval_into_pt_at_constant_h(pt)
    return pt


def _recorded_cascades(monkeypatch, case, method, options) -> list:
    calls = []
    real = shared._cascade_air_duties

    def recording(hot, cold, args, T_air_source, T_air_sink, *rest, **kwargs):
        result = real(hot, cold, args, T_air_source, T_air_sink, *rest, **kwargs)
        if len(hot) if isinstance(hot, COLLECTIONS) else hot.cp.size:
            calls.append(
                (
                    _view(hot, args),
                    _view(cold, args),
                    T_air_source,
                    T_air_sink,
                    rest[0] if rest else kwargs.get("T_cooling_water"),
                    kwargs.get("water_first", False),
                    result,
                )
            )
        return result

    monkeypatch.setattr(shared, "_cascade_air_duties", recording)
    problem = PinchProblem(str(SAMPLES / case), project_name="air")
    try:
        getattr(problem.target, method)(maximum_evaluations=30, **options)
    except HPRTargetingError:
        # A short search may find no design worth having; its cascades were
        # read all the same.
        pass
    return calls


@pytest.mark.parametrize(("case", "method", "options"), CASES)
def test_search_cascades_read_as_the_full_problem_table(
    monkeypatch, case, method, options
):
    calls = _recorded_cascades(monkeypatch, case, method, options)
    assert len(calls) > 10

    for hot, cold, T_source, T_sink, T_water, water_first, result in calls:
        pt = _full_problem_table(hot, cold)
        expected = cascade_with_air(
            np.asarray(pt[ProblemTableLabel.T], float),
            np.asarray(pt[ProblemTableLabel.H_NET], float),
            T_air_source=T_source,
            T_air_sink=T_sink,
            T_cooling_water=T_water,
            water_first=water_first,
        )
        for duty in DUTIES:
            assert float(getattr(result, duty)) == pytest.approx(
                float(getattr(expected, duty)), rel=1e-9, abs=1e-9
            ), f"{case} {method}: {duty}"
