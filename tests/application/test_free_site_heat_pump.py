"""The free heat pump on a site: a utility machine freed in site evolution.

W12 rows 12.11 and 12.12. A site design's utility heat pump heats and cools
the site's levels; the user chose on 2026-12-17 that its levels' duties
are free with their temperatures held at the levels, under placed levels
and held level duties too, and that each point the loop reaches is
checked by the site task at that point, priced by the site balance.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.analysis.heat_pumps.two_level_site import recovering_two_level_site

ONE_EVALUATION = {"restarts": 0, "evaluations": 1}

pytestmark = pytest.mark.carnot_lift_unlimited


def _site_run():
    return heat_pump_design_case(
        recovering_two_level_site(),
        1.0,
        placement="utility",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search=ONE_EVALUATION,
        cost_per_kw=200.0,
    )


def test_a_site_design_frees_its_utility_machine(monkeypatch):
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _site_run(), object()
    freed = (object(), object())
    monkeypatch.setattr(
        "OpenPinch.application.workflows.heat_pump_free.free_site_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (*freed, None),
    )

    assert heat_pump_design._freed(run, view, arguments={}, site=True) == freed
