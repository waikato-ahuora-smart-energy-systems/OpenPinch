"""A heat pump target's summary names the objective that ranked it and its
unit (adoption plan row 15, gap 19)."""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.domain.targets import heat_pump_summary


def test_the_summary_names_its_objective_and_unit():
    # A payback-ranked target: its objective is 4.2 years.
    target = SimpleNamespace(
        hpr_cycle="single-stage",
        hpr_load=SimpleNamespace(selected=100.0, achieved=100.0),
        hpr_details=SimpleNamespace(
            simulation_backend="coolprop",
            target_simulation_record=None,
            design_vector=None,
            period_ids=None,
            period_weights=None,
            obj=4.2,
            objective="payback",
            objective_unit="y",
            effective_topology=None,
            alternatives=(),
        ),
    )

    summary = heat_pump_summary(target, "payback target")

    assert (
        summary["objective"],
        summary.get("objective_name"),
        summary.get("objective_unit"),
    ) == (4.2, "payback", "y")
