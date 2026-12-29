"""A machine beside a process with assisted heat transfer switched on.

The process, by hand (kW, no approach): H1 gives 1,000 at 200 to 190 C, which
C1 takes at 110 to 100 C. That is a pocket: with ``DIRECT_ASSISTED_HT_ENABLED``
its heat may go out to a utility and come back, and nobody is billed for it.
Below it H2 gives 600 at 60 to 50 C, and C2 needs 300 at 80 to 90 C. The bill
is for 300 of heating and 600 of cooling.
"""

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.targeting.context import without_pocket_heat
from OpenPinch.domain.enums import ProblemTableLabel


def _problem(**options) -> PinchProblem:
    streams = [
        {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 0.0,
            "htc": 1.0,
        }
        for name, supply, target, duty in (
            ("H1", 200.0, 190.0, 1000.0),
            ("C1", 100.0, 110.0, 1000.0),
            ("H2", 60.0, 50.0, 600.0),
            ("C2", 80.0, 90.0, 300.0),
        )
    ]
    utilities = [
        {
            "name": name,
            "type": side,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 0.0,
            "htc": 1.0,
        }
        for name, side, supply, target, price in (
            ("HP", "Hot", 250.0, 249.9, 40.0),
            ("CW", "Cold", 20.0, 30.0, 10.0),
        )
    ]
    return PinchProblem(
        {
            "streams": streams,
            "utilities": utilities,
            "options": {"DIRECT_ASSISTED_HT_ENABLED": True, **options},
        }
    )


class _Asked(Exception):
    """Carries what a search was asked for, in place of running it."""


@pytest.mark.parametrize(
    ("method", "load"), [("carnot_heat_pump", 300.0), ("carnot_refrigeration", 600.0)]
)
def test_a_machine_is_offered_no_pocket_heat(monkeypatch, method, load):
    # It was offered 1,300 kW to heat and 1,600 to cool.
    def search(**asked):
        raise _Asked(asked)

    monkeypatch.setattr(service, "_get_hpr_targets", search)

    with pytest.raises(_Asked) as stopped:
        getattr(_problem().target, method)()

    asked = stopped.value.args[0]
    assert asked["Q_hpr_target"] == pytest.approx(load)
    assert np.ptp(asked["H_cold"]) == pytest.approx(300.0)
    assert np.ptp(asked["H_hot"]) == pytest.approx(600.0)


def test_a_machine_shared_by_periods_is_offered_none_either(monkeypatch):
    def search(**asked):
        raise _Asked(asked)

    monkeypatch.setattr(service, "get_multiperiod_hpr_targets", search)
    problem = _problem(
        PROBLEM_PERIOD_IDS=["a", "b"], HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True
    )

    with pytest.raises(_Asked) as stopped:
        problem.target.carnot_heat_pump()

    cases = stopped.value.args[0]["period_cases"]
    assert [case.solver_case.args.Q_hpr_target for case in cases] == pytest.approx(
        [300.0, 300.0]
    )


@pytest.mark.parametrize(("is_refrigeration", "most"), [(False, 300.0), (True, 600.0)])
def test_the_load_kinks_stop_where_the_machine_does(is_refrigeration, most):
    kinks = _problem().target.hpr_load_kinks(is_refrigeration=is_refrigeration)

    assert float(kinks.maximum_duty.value) == pytest.approx(most)


def test_the_option_leaves_a_machine_the_vertical_curve():
    # The guide says that the option does not change what a machine is offered.
    # With the vertical curve on, it gave the one of direct heat transfer.
    def offered(assisted):
        problem = _problem(
            DIRECT_VERTICAL_GCC_ENABLED=True, DIRECT_ASSISTED_HT_ENABLED=assisted
        )
        table = without_pocket_heat(problem.target.direct_heat_integration()).pt
        rows = np.argsort(table[ProblemTableLabel.T])
        return np.interp(
            [205.0, 150.0, 105.0, 85.0, 70.0, 55.0, 30.0],
            table[ProblemTableLabel.T][rows],
            table[ProblemTableLabel.H_NET_A][rows],
        )

    assert offered(True) == pytest.approx(offered(False))
