"""A Carnot refrigerator with no process heat sink rejects its duty and its
work to air (review finding 6). The condenser's availability was capped at
2 x Q_heat_max + Q_cool_max, which left no room for the work: a cold room of
500 kW was served 377.7 kW."""

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.common.encoding import map_T_arr_to_x_arr
from OpenPinch.analysis.heat_pumps.targeting import cascade_carnot
from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
    parse_carnot_state_variables,
)


def _q(value, unit="degC"):
    return {"value": value, "unit": unit}


def _utility(name, kind, supply, target):
    return {
        "name": name,
        "type": kind,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "dt_cont": _q(1.0, "delta_degC"),
        "price": _q(10.0, "$/MWh"),
        "htc": _q(1.0, "kW/m^2/degC"),
        "heat_flow": None,
    }


class _Captured(Exception):
    pass


def test_a_carnot_refrigerator_with_no_process_heat_sink_can_reject_its_work(
    monkeypatch,
):
    captured = {}

    def capture(f_obj, x0_ls, bnds, args, **kwargs):
        captured["args"] = args
        raise _Captured

    # The search's inputs, without running the search.
    monkeypatch.setattr(cascade_carnot, "solve_hpr_placement", capture)
    problem = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "Brine",
                    "t_supply": _q(10.0),
                    "t_target": _q(-20.0),
                    "heat_flow": _q(500.0, "kW"),
                    "dt_cont": _q(2.0, "delta_degC"),
                }
            ],
            "utilities": [
                _utility("HU", "Hot", 260.0, 259.9),
                _utility("CU", "Cold", -40.0, -39.9),
            ],
        },
        project_name="cold_room",
    )
    with pytest.raises(_Captured):
        problem.target.carnot_refrigeration(
            load_fraction=1.0, condensers=1, evaporators=1
        )
    args = captured["args"]

    # Evaporating below the brine, condensing at the air: the whole 500 kW
    # and the work go to the condenser.
    t_cond, t_evap = 26.01, -23.0
    x = np.array(
        [
            map_T_arr_to_x_arr(np.array([t_cond]), args.T_cold[0], args.T_cold[-1])[0],
            map_T_arr_to_x_arr(np.array([t_evap]), args.T_hot[-1], args.T_hot[0])[0],
            1.0,
        ]
    )
    state = parse_carnot_state_variables(x, args)

    cop = 0.5 * (t_evap + 273.15) / (t_cond - t_evap)
    assert float(np.sum(state.Q_heat_available)) >= 500.0 * (1.0 + 1.0 / cop)
