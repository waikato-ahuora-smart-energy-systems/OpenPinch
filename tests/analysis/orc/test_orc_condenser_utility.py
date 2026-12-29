"""An ORC's condenser reject is cooling a utility must take (finding 25).

The ORC target dropped the cold utility by the whole evaporator duty and
put the condenser's duty in no utility: on basic_pinch the cold utility fell
from 1,000 to 0 kW while the ORC rejected 917 kW at 30 degC. By the rule
that net heat to ambient is charged, only the net power leaves the cooling.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc.carnot import OrcDesign
from OpenPinch.analysis.orc.service import _residual_utility_summary
from OpenPinch.domain.enums import TargetType
from tests.application.test_carnot_orc_target import _problem


def _waste_heat_problem(
    water: tuple[float, float], *, options: dict | None = None
) -> PinchProblem:
    """1,000 kW of waste heat below the pinch, cooled with ``water``."""
    dt_cont = {"dt_cont": 5.0}
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "Waste heat",
                    "t_supply": 150.0,
                    "t_target": 60.0,
                    "heat_flow": 1000.0,
                    **dt_cont,
                },
                {
                    "zone": "P",
                    "name": "Sink",
                    "t_supply": 160.0,
                    "t_target": 200.0,
                    "heat_flow": 200.0,
                    **dt_cont,
                },
            ],
            "utilities": [
                {
                    "name": "Steam",
                    "type": "Hot",
                    "t_supply": 250.0,
                    "t_target": 249.9,
                    "price": 40.0,
                    **dt_cont,
                },
                {
                    "name": "Water",
                    "type": "Cold",
                    "t_supply": water[0],
                    "t_target": water[1],
                    "price": 5.0,
                    **dt_cont,
                },
            ],
            "options": options or {},
        },
        project_name="P",
    )


# One unit at 80 degC on the waste heat, condensing at 30 degC.
_UNIT = OrcDesign(
    T_evap_shifted=(85.0,),
    T_evap=(80.0,),
    T_cond=30.0,
    Q_in=(658.333,),
    W_net=(47.203,),
)


def _with_the_unit(problem: PinchProblem, design: OrcDesign = _UNIT) -> dict:
    """The utilities ``problem`` needs with ``design`` in place."""
    problem.target.direct_heat_integration()
    base = problem.master_zone.targets[TargetType.DI.value]
    return _residual_utility_summary(
        pt=deepcopy(base.pt),
        base_target=base,
        design=design,
        dt_phase_change=0.01,
        dt_cont=5.0,
        period_idx=0,
        costing=problem.master_zone.config.costing,
    )


def test_the_reject_is_cooled_when_the_water_returns_above_the_condenser() -> None:
    # Review of 0.13.0 (V-06): water at 20 to 30 degC with a 5 K contribution
    # cannot take heat at 25 degC (30 less the ORC's 5 K) by the temperature
    # cascade, so the 611 kW reject was in no utility: 341.7 kW and 9.71 $/h.
    # Only the net power leaves the cooling: 1,000 - 47.203 kW at 5 $/MWh,
    # and 200 kW of steam at 40 $/MWh.
    summary = _with_the_unit(_waste_heat_problem((20.0, 30.0)))

    assert summary["cold_utility_target"] == pytest.approx(952.797, abs=0.01)
    assert summary["utility_cost"] == pytest.approx(12.764, abs=0.001)


def test_water_that_returns_above_the_condenser_is_warned_of() -> None:
    # Review of 0.13.0 (V-06): the warning compared the condenser with the
    # water's supply (20 degC), so it kept quiet although water returning at
    # 30 degC needs a condenser at 40 with both 5 K approaches.
    with pytest.warns(UserWarning, match="ORC_T_COND.*Water.*40 degC"):
        _waste_heat_problem((20.0, 30.0)).target.carnot_orc(
            minimum_approach_temperature=5.0,
            maximum_restarts=1,
            maximum_iterations=20,
        )


def test_an_orc_that_takes_heat_that_is_not_there_is_named() -> None:
    # Review of 0.13.0 (V-08): a cascade that fell below zero was lifted
    # without a word, which adds the same duty to both utilities. 1,200 kW
    # is taken from a surplus of 1,000.
    design = OrcDesign(
        T_evap_shifted=(55.0,),
        T_evap=(50.0,),
        T_cond=30.0,
        Q_in=(1200.0,),
        W_net=(50.0,),
    )

    with pytest.warns(UserWarning, match="200 kW more heat"):
        _with_the_unit(_waste_heat_problem((15.0, 20.0)), design)


def test_the_condenser_reject_stays_on_the_cold_utility() -> None:
    problem: PinchProblem = _problem()
    problem.target.direct_heat_integration()
    base = problem.master_zone.targets[TargetType.DI.value]
    design = OrcDesign(
        T_evap_shifted=(100.0,),
        T_evap=(95.0,),
        T_cond=30.0,
        Q_in=(1000.0,),
        W_net=(100.0,),
    )

    summary = _residual_utility_summary(
        pt=deepcopy(base.pt),
        base_target=base,
        design=design,
        dt_phase_change=0.01,
        dt_cont=5.0,
        period_idx=0,
        costing=problem.master_zone.config.costing,
    )

    assert summary["hot_utility_target"] == pytest.approx(base.hot_utility_target)
    assert summary["cold_utility_target"] == pytest.approx(
        base.cold_utility_target - design.W_net_total
    )
