"""An air-source heat pump is designed at any dt_cont multiplier.

The target stands the evaporator the air's contribution
(``HPR_DT_ENV_CONT``) times the multiplier under the air, as it stands
the machine off every stream (C-08, review of 0.13.0); the design scales
every stream's contribution by the multiplier too. So the case writes the
air at ``HPR_DT_ENV_CONT`` itself, whatever the multiplier. Before, the
target kept 10 K under the air at any multiplier.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.application.test_heat_pump_stream_case_air_source import _short_of_heat


@pytest.mark.parametrize("multiplier", [0.0, 0.75, 1.5])
def test_the_air_is_written_at_its_own_contribution_at_any_multiplier(multiplier):
    run = heat_pump_design_case(
        _short_of_heat(),
        multiplier,
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        # The search's first start, which draws on air (see
        # heat_pump_stream_cases.full_load_target).
        search={"restarts": 0, "evaluations": 1},
    )

    (air,) = [
        record
        for record in run.case.to_problem_json()["streams"]
        if (record.get("heat_pump") or {}).get("role") == "ambient_source"
    ]
    # HPR_DT_ENV_CONT, which the design's multiplier scales.
    assert air["dt_cont"]["value"] == pytest.approx(10.0)
