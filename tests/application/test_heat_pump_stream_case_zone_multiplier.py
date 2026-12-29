"""A heat pump's streams take a zone's dt_cont multiplier once.

The target stands the heat pump ``HPR_DT_CONT`` times the zone's
multiplier off the process, as every stream's contribution (C-08, review
of 0.13.0). The case's streams inherit that multiplier, so they are
written with ``HPR_DT_CONT`` itself, which the zone scales as it does the
process streams': at a multiplier of 2 and 1 K, 1 K, which it scales to
the 2 K the target kept. Before, the target kept 1 K at any multiplier
and the case wrote 0.5 K to undo the scaling.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import OpenPinch
from OpenPinch import PinchProblem
from tests.application.heat_pump_stream_cases import full_load_target

BASIC_PINCH = (
    Path(OpenPinch.__file__).parent / "tutorials/sample_cases/basic_pinch.json"
)


def test_the_heat_pump_streams_carry_hpr_dt_cont_as_given():
    problem = PinchProblem(
        source=json.loads(BASIC_PINCH.read_text(encoding="utf-8")),
        project_name="basic",
    )
    problem.set_dt_cont_multiplier(2.0)
    target = full_load_target(problem)
    approach = float(target.provenance.effective_settings["HPR_DT_CONT"])

    case = problem.with_heat_pump_streams(target)

    written = {
        record["name"]: record["dt_cont"]["value"]
        for record in case.to_problem_json()["streams"]
        if (record["heat_pump"] or {}).get("role") in ("condenser", "evaporator")
    }
    assert written == {
        "HP_H1": pytest.approx(approach),
        "HP_C1": pytest.approx(approach),
    }
