"""A heat pump's record names the load fraction it was asked for.

A target says what share of the available load it achieved, and the record
takes its size from that, with the share asked kept beside it
(``asked_load_fraction``): a search can stop short of the share asked, and
the sizes in one ranking are told apart by the one asked. A shared design
over several periods reports the reporting period's load.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import OpenPinch
from OpenPinch import PinchProblem
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.application.heat_pump_stream_cases import basic_source

MULTIPERIOD = (
    Path(OpenPinch.__file__).parent
    / "tutorials/sample_cases/crude_preheat_train_multiperiod.json"
)


pytestmark = pytest.mark.carnot_lift_unlimited


def test_a_shared_designs_record_holds_the_fraction_its_period_achieved():
    problem = PinchProblem(
        source=json.loads(MULTIPERIOD.read_text(encoding="utf-8")),
        project_name="periods",
    )

    run = heat_pump_design_case(
        problem,
        1.0,
        load={"fraction": 0.5},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        # A shared Carnot design is designed and operated (row 10.5): with a
        # one-evaluation search it pays only with heat at the electricity
        # price, and every period runs only without a turndown.
        options={"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0, "HPR_TURNDOWN_DUTY": 0.0},
    )

    assert run.record.load_fraction == 0.5


def test_a_records_asked_fraction_is_kept_beside_the_one_achieved():
    problem = PinchProblem(source=basic_source(), project_name="basic")

    run = heat_pump_design_case(
        problem,
        1.0,
        load={"fraction": 0.4},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
    )

    assert run.record.asked_load_fraction == 0.4
    # 0.4 of the 750 kW of hot utility.
    assert run.record.asked_load == pytest.approx(300.0)
