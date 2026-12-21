"""Objective defaults for heat pump and refrigeration targets."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
from OpenPinch.analysis.heat_pumps.common.shared import heating_allowance
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.configuration_fields import CONFIG_FIELD_SPECS


def test_displaced_utility_capital_is_not_credited_by_default():
    # A retrofit keeps its boiler and refrigeration plant, so a heat pump that
    # displaces their duty does not save their capital.
    assert (
        CONFIG_FIELD_SPECS["COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED"].default
        is False
    )


def _target_inputs(options):
    return hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options=options),
    )


def test_a_heat_pump_meets_its_heating_duty_only_when_asked():
    assert _target_inputs({}).enforce_heating_duty is False
    assert (
        _target_inputs({"HPR_ENFORCE_HEATING_DUTY": True}).enforce_heating_duty is True
    )


def test_the_heat_pump_objective_is_chosen_by_family_unless_asked():
    # Decided 2026-12-14: one objective key; "auto" keeps each cycle family's
    # own objective (total annualised cost for vapour compression, operating
    # cost for Carnot and Brayton).
    assert _target_inputs({}).objective == "auto"
    assert (
        _target_inputs({"HPR_OBJECTIVE": "operating_cost"}).objective
        == "operating_cost"
    )


def test_least_work_is_an_objective_reported_per_kw_of_the_target():
    args = _target_inputs({"HPR_OBJECTIVE": "least_work"})

    assert hp_pre.objective_label(args) == ("least_work", "kW/kW")


def test_the_heat_pump_capital_budget_is_unlimited_unless_set():
    # Decided 2026-12-14: a separate key caps installed capital, in $,
    # whatever objective ranks the designs.
    assert _target_inputs({}).capital_budget is None
    assert _target_inputs({"HPR_CAPITAL_BUDGET": 5e5}).capital_budget == 5e5


def test_payback_is_an_objective_reported_in_years():
    args = _target_inputs({"HPR_OBJECTIVE": "payback"})

    assert hp_pre.objective_label(args) == ("payback", "y")


def test_payback_fixes_the_heating_load():
    # Decided 2026-12-14: payback is ranked at the full target load, or ever
    # smaller machines would pay back sooner.
    from OpenPinch.analysis.heat_pumps.common.bundles import fixes_heating_load

    assert fixes_heating_load(_target_inputs({"HPR_OBJECTIVE": "payback"}))


def test_the_carnot_objective_flag_is_no_longer_an_option():
    # HPR_OBJECTIVE replaced it before it was released (decided 2026-12-14).
    with pytest.raises(ValueError, match="HPR_CARNOT_OBJECTIVE_ENABLED"):
        Configuration(options={"HPR_CARNOT_OBJECTIVE_ENABLED": True})


def test_the_heating_allowance_is_computed_once_on_the_target_inputs():
    args = _target_inputs({"HPR_ENFORCE_HEATING_DUTY": True})

    allowance = heating_allowance(args)

    assert args.heating_allowance == allowance


def test_a_fixed_load_counts_the_heating_its_condensers_fall_short_of():
    # Review 2026-12-16 G-HPT-9: least_work accepted a 1x1 Carnot heat pump on
    # basic_pinch serving 749.925 of 750 kW. Its condenser sat 8.7e-7 K below
    # the 226 degC top of the demand over a 0.01 K span; the cascade's 1e-6 K
    # grid read that span as 0.010001 K, credited the condenser 1e-4 more
    # duty and left 9.4e-6 kW unserved. A condenser serves no more than its
    # duty, so 0.075 kW is unserved however the grid reads it.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.shared import _unserved_fixed_heating

    args = SimpleNamespace(
        objective="least_work",
        is_heat_pumping=True,
        Q_hpr_target=749.999995,
        heating_allowance=0.0,
    )

    (unserved,) = _unserved_fixed_heating(
        9.385567921071925e-06, args, np.array([749.92499311531])
    )

    assert unserved == pytest.approx(749.999995 - 749.92499311531, abs=1e-9)


def test_a_target_names_the_objective_that_ranked_it_and_its_unit(monkeypatch):
    # Decided 2026-12-14: the reported objective's unit differs by objective,
    # so the output says which one ranked the design. A Carnot target under
    # "auto" is ranked on its operating cost, per kW of the target.
    from OpenPinch.analysis.heat_pumps import service
    from OpenPinch.domain.stream_collection import StreamCollection

    from .test_optimisation_adapter import _result

    monkeypatch.setattr(
        service,
        "_placement_handler",
        lambda _cycle: (
            lambda _args, **_kwargs: _result(0.5).with_updates(
                amb_streams=StreamCollection()
            )
        ),
    )

    output = service._get_hpr_targets(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={}),
        is_heat_pumping=True,
    )

    assert (output.objective, output.objective_unit) == ("operating_cost", "kW/kW")


def test_a_carnot_target_takes_total_annualised_cost_now_it_has_capital(
    monkeypatch,
):
    from OpenPinch.analysis.heat_pumps import service
    from OpenPinch.domain.stream_collection import StreamCollection

    from .test_optimisation_adapter import _result

    monkeypatch.setattr(
        service,
        "_placement_handler",
        lambda _cycle: (
            lambda _args, **_kwargs: _result(0.5).with_updates(
                amb_streams=StreamCollection()
            )
        ),
    )

    output = service._get_hpr_targets(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={"HPR_OBJECTIVE": "total_annualised_cost"}),
        is_heat_pumping=True,
    )

    assert (output.objective, output.objective_unit) == (
        "total_annualised_cost",
        "$/y",
    )


def test_vapour_compression_under_auto_is_ranked_on_total_annualised_cost():
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _target_inputs({})
    args.hpr_type = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value

    assert hp_pre.objective_label(args) == ("total_annualised_cost", "$/y")
