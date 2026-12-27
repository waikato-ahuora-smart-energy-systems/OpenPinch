"""A target of a case with several periods says which period it answers for."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.context import ensure_target_results


@pytest.fixture
def crude() -> PinchProblem:
    """Turndown, base and peak: 184.4, 750.0 and 1,337.0 kW of heating over
    20, 60 and 20 % of the year."""
    return PinchProblem("crude_preheat_train_multiperiod.json")


def test_a_plain_call_warns_once_and_names_its_period(crude):
    with pytest.warns(UserWarning) as warned:
        target = crude.target.direct_heat_integration()

    assert float(target.hot_utility_target) == pytest.approx(184.375, abs=1e-3)
    (warning,) = warned
    assert "period 'turndown', 1 of 3 and 20 % of the year" in str(warning.message)


def test_a_call_that_solves_several_targets_warns_once():
    site = PinchProblem("zonal_site_multiperiod.json")

    with pytest.warns(UserWarning, match="This target is for period") as warned:
        site.target.cogeneration_models()

    told = [w for w in warned if "This target is for period" in str(w.message)]
    # Python shows a warning once for a line, so it has to be the caller's.
    assert [w.filename for w in told] == [__file__]


def test_the_load_kinks_of_a_plain_call_name_their_period(crude):
    with pytest.warns(UserWarning, match="period 'turndown', 1 of 3"):
        crude.target.hpr_load_kinks()


def test_the_target_that_a_network_design_starts_from_does_not_warn(crude, recwarn):
    # The design is for every period.
    targets = ensure_target_results(crude, {}, None)

    assert targets.period_id == "turndown"
    assert not [w for w in recwarn if "This target is for period" in str(w.message)]


def test_a_machine_shared_by_the_periods_does_not_warn(crude, recwarn):
    # It is sized on every period, so it answers for the year.
    crude.target.carnot_heat_pump(
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_iterations=1,
        maximum_evaluations=50,
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "HPR_SIZE_SEARCH_EVALUATIONS": 0,
        },
    )

    assert not [w for w in recwarn if "period 'turndown'" in str(w.message)]
