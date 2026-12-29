"""A retrofit's as-piped heat pump stands off at the model's multipliers.

``HPR_DT_CONT`` is a contribution as a stream's ``dt_cont`` is (C-08,
review of 0.13.0). A retrofit's network model scales every contribution
by the zone's dt_cont multiplier and by that of a designed existing
network, so the as-piped target, which the model's heat pump is taken
from, scales the machine's and the air's by both.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
    heat_pump_targets,
    search,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import RetrofitSettings
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_as_piped_period_profiles as periods,
)
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_heat_pump_relieved_prices as relief,
)


class _Asked(Exception):
    """The target reached its search: its configuration is read, not run."""


def test_the_as_piped_target_scales_the_machines_own_contributions(monkeypatch):
    def stop(**arguments):
        raise _Asked(arguments["config"])

    monkeypatch.setattr(heat_pump_targets, "compute_profile_heat_pump_target", stop)
    problem = relief._problem({}, {"HPR_DT_CONT": 1.0, "HPR_DT_ENV_CONT": 10.0})
    network = relief._network(problem)
    problem.set_dt_cont_multiplier(2.0)

    with pytest.raises(_Asked) as asked:
        heat_pump_targets.as_piped_heat_pump(problem, network, dt_cont_multiplier=1.5)

    config = asked.value.args[0]
    # The zone's 2 times the existing network's 1.5.
    assert config.hpr.dt_cont == pytest.approx(3.0)
    assert config.hpr.dt_env_cont == pytest.approx(30.0)


def test_the_ideal_and_as_piped_targets_scale_as_their_profiles(monkeypatch):
    # The ideal's streams carry the zone's multiplier, the as-piped's the
    # existing network's too.
    asked = []

    def solve(problem, profile, prices, args, **settings):
        asked.append(heat_pump_targets._target_config(problem, prices, **settings))
        if len(asked) == 2:
            raise _Asked
        return None

    monkeypatch.setattr(heat_pump_targets, "_profile_target", solve)
    problem = relief._problem({}, {"HPR_DT_CONT": 1.0})
    network = relief._network(problem)
    problem.set_dt_cont_multiplier(2.0)

    with pytest.raises(_Asked):
        heat_pump_targets.retrofit_heat_pumps(
            problem, network, settings=RetrofitSettings(dt_cont_multiplier=1.5)
        )

    assert [config.hpr.dt_cont for config in asked] == pytest.approx([2.0, 3.0])


def test_what_the_machine_relieves_is_read_at_its_scaled_approach():
    # A condenser at 162.5 degC off a heater from 150 to 200 degC, both
    # shifted by twice their contributions, 5 and 1 K: it reaches up to
    # 160.5 degC of 160 to 210, 10 of the heater's 1,000 kW on HPS (40
    # $/MWh). The rest of its 100 kW relieves LPS (20 $/MWh): 22 $/MWh.
    problem = relief._problem({}, {"HPR_DT_CONT": 1.0})
    network = relief._network(problem)

    def relieved(level):
        result = SimpleNamespace(
            Q_cond=np.array([100.0]),
            Q_heat=None,
            Q_amb_hot=0.0,
            T_cond=np.array([level]),
        )
        return heat_pump_targets._relieved_price(
            problem, network, result, "hot", dt_cont_multiplier=2.0
        )

    # Condensing at 130 degC it reaches C1's heater alone, on LPS.
    assert relieved(162.5) == pytest.approx(relieved(130.0) * 22.0 / 20.0)


def test_a_machine_shared_by_periods_scales_its_contributions_too(monkeypatch):
    def stop(**arguments):
        raise _Asked(arguments["config"])

    monkeypatch.setattr(
        heat_pump_targets, "compute_shared_profile_heat_pump_target", stop
    )
    problem = periods.two_period_problem()
    problem.set_dt_cont_multiplier(2.0)
    own = float(problem.master_zone.config.hpr.dt_cont)

    with pytest.raises(_Asked) as asked:
        heat_pump_targets.as_piped_heat_pump(
            problem, periods.two_period_network(), dt_cont_multiplier=1.5
        )

    approaches = [config.hpr.dt_cont for config in asked.value.args[0].values()]
    assert approaches == pytest.approx([3.0 * own, 3.0 * own])


def test_the_model_holds_the_machines_matches_at_the_same_approach():
    # The evaporators' and the air's, as each stream's own contribution.
    problem = relief._problem({}, {"HPR_DT_CONT": 1.0, "HPR_DT_ENV_CONT": 10.0})
    network = relief._network(problem)
    problem.set_dt_cont_multiplier(2.0)

    model = search._Evaluator(
        problem, network, RetrofitSettings(dt_cont_multiplier=1.5)
    )

    held = (model.config.hpr.dt_cont, model.config.hpr.dt_env_cont)
    assert held == pytest.approx((3.0, 30.0))
