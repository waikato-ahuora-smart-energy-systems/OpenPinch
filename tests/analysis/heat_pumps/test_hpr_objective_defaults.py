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


def test_a_carnot_target_refuses_total_annualised_cost_until_it_has_capital(
    monkeypatch,
):
    # A Carnot cycle has no components to price yet (row 3 of the 2026-12-14
    # plan gives it capital), so it refuses before any search starts.
    import OpenPinch.analysis.heat_pumps.targeting.cascade_carnot as cascade_carnot
    from OpenPinch import PinchProblem

    monkeypatch.setattr(
        cascade_carnot,
        "optimise_cascade_carnot_heat_pump_placement",
        lambda *_args, **_kwargs: pytest.fail("the Carnot search must not start"),
    )
    problem = PinchProblem("OpenPinch/tutorials/sample_cases/basic_pinch.json")

    with pytest.raises(NotImplementedError, match="HPR_OBJECTIVE"):
        problem.target.carnot_heat_pump(
            options={"HPR_OBJECTIVE": "total_annualised_cost"}
        )


def test_a_parallel_carnot_target_refuses_total_annualised_cost_too(monkeypatch):
    import OpenPinch.analysis.heat_pumps.targeting.parallel_carnot as parallel_carnot
    from OpenPinch import PinchProblem

    monkeypatch.setattr(
        parallel_carnot,
        "optimise_parallel_carnot_heat_pump_placement",
        lambda *_args, **_kwargs: pytest.fail("the Carnot search must not start"),
    )
    problem = PinchProblem("OpenPinch/tutorials/sample_cases/basic_pinch.json")

    with pytest.raises(NotImplementedError, match="HPR_OBJECTIVE"):
        problem.target.heat_pump_and_refrigeration(
            "carnot",
            topology="parallel",
            options={"HPR_OBJECTIVE": "total_annualised_cost"},
        )


def test_the_carnot_objective_flag_is_no_longer_an_option():
    # HPR_OBJECTIVE replaced it before it was released (decided 2026-12-14).
    with pytest.raises(ValueError, match="HPR_CARNOT_OBJECTIVE_ENABLED"):
        Configuration(options={"HPR_CARNOT_OBJECTIVE_ENABLED": True})


def test_the_heating_allowance_is_computed_once_on_the_target_inputs():
    args = _target_inputs({"HPR_ENFORCE_HEATING_DUTY": True})

    allowance = heating_allowance(args)

    assert args.heating_allowance == allowance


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


def test_vapour_compression_under_auto_is_ranked_on_total_annualised_cost():
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    args = _target_inputs({})
    args.hpr_type = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value

    assert hp_pre.objective_label(args) == ("total_annualised_cost", "$/y")
