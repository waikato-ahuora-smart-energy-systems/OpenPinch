"""An Excel edition workbook gives the figures of its own Summary sheet."""

import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem
from OpenPinch.adapters.io.workbook import get_problem_from_excel

WORKBOOKS = Path(__file__).parents[2] / "examples" / "OpenPinchWkbs"


def test_the_pulp_mill_workbook_agrees_with_its_own_summary_sheet():
    # Its Subsystem column was ignored: one zone, 155,528.9 and 58,413.7 kW.
    pytest.importorskip("pyxlsb")
    problem = PinchProblem(str(WORKBOOKS / "pulp_mill.xlsb"))
    problem.target.all_heat_integration()

    # Each read of ``master_zone`` copies the zone tree.
    zone = problem.master_zone
    (site,) = (
        target
        for target in problem.results.targets
        if target.scope == zone.name and target.integration_type == "Utility"
    )
    assert len(zone.subzones) == 16
    # Total Site Targets of the workbook's Summary sheet.
    assert float(site.Qh) == pytest.approx(180_094.6, abs=0.1)
    assert float(site.Qc) == pytest.approx(82_979.4, abs=0.1)


def test_an_xlsb_load_does_not_show_the_readers_own_deprecation_warning():
    # It came up once for each sheet; a user can do nothing about it.
    pytest.importorskip("pyxlsb")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        get_problem_from_excel(str(WORKBOOKS / "pulp_mill.xlsb"))
    assert [w for w in caught if "pyxlsb" in str(w.message)] == []
