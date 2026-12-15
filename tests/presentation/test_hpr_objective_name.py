"""A heat pump row names the objective that ranked its design.

A weighted row of per-period designs sums its year on that objective
(adoption plan row 16, gap 15), so each period's row carries it.
"""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.presentation.reporting.thermal import _hpr_summary_values


def test_a_heat_pump_row_names_its_objective_and_unit():
    target = SimpleNamespace(
        hpr_load=None,
        config=None,
        hpr_details={"obj": 3.0, "objective": "payback", "objective_unit": "y"},
    )

    values = _hpr_summary_values(target)

    assert (values.get("hpr_objective_name"), values.get("hpr_objective_unit")) == (
        "payback",
        "y",
    )
