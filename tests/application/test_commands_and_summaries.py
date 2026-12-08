"""Commands, exports and summaries (review finding 78, row 9.6b)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _payload(**options) -> dict:
    return {
        "streams": [
            {
                "zone": "Plant",
                "name": "H1",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 100.0,
            },
            {
                "zone": "Plant",
                "name": "C1",
                "t_supply": 40.0,
                "t_target": 120.0,
                "heat_flow": 80.0,
            },
        ],
        "options": options,
    }


def test_reading_results_from_an_exported_workbook_says_which_layout_it_reads(
    tmp_path,
):
    # It raised TypeError: can only concatenate str (not "int") to str
    # (review finding 78, G-APP-17).
    from OpenPinch.adapters.io.workbook import get_results_from_excel

    problem = PinchProblem(_payload())
    problem.target.all_heat_integration()
    workbook = problem.export_excel(tmp_path / "results.xlsx")

    with pytest.raises(ValueError, match="legacy workbook's Summary layout"):
        get_results_from_excel(workbook, None, "Site")
