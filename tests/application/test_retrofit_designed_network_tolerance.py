"""A designed network given to ``retrofit`` is rated at its design point.

Review finding 76 (G-HENR-9; decided 2026-12-07): the 2 % area tolerance
meant for hand-written areas, rounded from elsewhere, applied to a
network a design returned too, whose areas are exact: the four-stream
design's 481.15 kW of recovery rated at 475.11 kW in its retrofit's base
case. A network that records its design rule is now rated with no
tolerance unless one is given; a hand-written one keeps 2 %.
"""

from __future__ import annotations

from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    designed_existing,
    levels_problem,
)
from tests.support.retrofit import empty_retrofit_result


def _tolerances(monkeypatch, existing_of):
    from OpenPinch.analysis.heat_exchanger_networks.retrofit import search

    seen = []

    def run(problem, existing, settings, **arguments):
        seen.append(settings.area_tolerance)
        return empty_retrofit_result()

    monkeypatch.setattr(search, "run_retrofit_search", run)
    problem = levels_problem()
    problem.design.retrofit(existing_of(problem), max_modifications=0)
    return seen


def test_a_network_recording_its_area_tolerance_is_retrofitted_at_it(monkeypatch):
    # Review finding 27: a retrofit's networks record the widening their
    # existing units were rated with; a second retrofit keeps it.
    def recorded(problem):
        network = designed_existing(problem)
        metrics = dict(network.summary_metrics) | {"area_tolerance": 0.02}
        return network.model_copy(update={"summary_metrics": metrics})

    assert _tolerances(monkeypatch, recorded) == [0.02]


def test_a_designed_network_is_retrofitted_at_its_own_areas(monkeypatch):
    assert _tolerances(monkeypatch, designed_existing) == [0.0]
    assert _tolerances(monkeypatch, lambda _problem: EXISTING) == [0.02]
