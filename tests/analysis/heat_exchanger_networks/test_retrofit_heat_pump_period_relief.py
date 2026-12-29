"""A shared retrofit heat pump is sized on what it relieves in each period.

Adoption row 7b (gap 12): a retrofit heat pump of one period is solved
again at the prices of the utilities it relieves (``_sized_on_relief``);
a shared design over several periods was sized at each period's blend
only. Each period now takes the relieved prices of its own operation.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.domain.configuration import Configuration


def _two_periods(monkeypatch, relieved):
    """A two-period problem whose shared solves are recorded; its heaters
    draw steam at 10 and 20 $/kW/y against electricity at 100, and the
    machine relieves ``relieved(period)`` $/kW/y of heat in each period."""
    asked = []
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **kwargs: (
            asked.append(kwargs["config"])
            or SimpleNamespace(period_outputs={"a": {}, "b": {}})
        ),
    )
    monkeypatch.setattr(
        heat_pump_targets, "as_piped_period_profiles", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_network_prices",
        lambda problem, network, period=0: {
            "hot_utility_price": 10.0 * (period + 1),
            "cold_utility_price": 5.0,
            "cold_emission_factor": 0.0,
            "electricity_price": 100.0,
        },
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_relieved_prices",
        lambda problem, network, result, *, period=0, **_shifts: {
            "relieved_heat_price": relieved(period)
        },
    )
    problem = SimpleNamespace(
        period_ids={"a": 0, "b": 1},
        master_zone=SimpleNamespace(
            config=Configuration(),
            weights=[0.5, 0.5],
            type="Process Zone",
            dt_cont_multiplier=1.0,
        ),
    )
    return problem, asked


def test_a_shared_as_piped_heat_pump_is_solved_again_at_each_periods_relief(
    monkeypatch,
):
    # Solved at the blends (heat ratios 0.1 and 0.2), the machine relieves
    # heat at 30 $/kW/y in the first period and 60 in the second: solved
    # again at ratios 0.3 and 0.6, where it relieves the same and stops.
    problem, asked = _two_periods(monkeypatch, lambda period: 30.0 * (period + 1))

    heat_pump_targets.as_piped_heat_pump(problem, SimpleNamespace(exchangers=[]))

    ratios = [
        {p: c.costing.hpr_price_ratio_heat_to_ele for p, c in config.items()}
        for config in asked
    ]
    assert ratios == [
        pytest.approx({"a": 0.1, "b": 0.2}),
        pytest.approx({"a": 0.3, "b": 0.6}),
    ]


def test_a_shared_vapour_compression_machine_is_solved_again_at_its_relief(
    monkeypatch,
):
    # A vapour compression period output carries Q_heat and Q_cool; its
    # Q_cond and Q_evap are None, so detached outputs leave them out (Codex
    # on #800). The heater on HU costs 10 $/kW/y in the first period and
    # 100 in the second, so the second period is solved again at 1.0.
    import numpy as np

    problem = SimpleNamespace(
        period_ids={"a": 0, "b": 1},
        master_zone=SimpleNamespace(
            config=Configuration(),
            weights=[0.5, 0.5],
            type="Process Zone",
            dt_cont_multiplier=1.0,
        ),
    )
    asked = []
    output = {
        "Q_heat": np.array([100.0]),
        "Q_cool": np.array([80.0]),
        "T_cond": np.array([150.0]),
        "T_evap": np.array([20.0]),
        "Q_amb_hot": 0.0,
    }
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **kwargs: (
            asked.append(kwargs["config"])
            or SimpleNamespace(period_outputs={"a": output, "b": output})
        ),
    )
    monkeypatch.setattr(
        heat_pump_targets, "as_piped_period_profiles", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_network_prices",
        lambda problem, network, period=0: {
            "hot_utility_price": 10.0 * (period + 1),
            "cold_utility_price": 5.0,
            "cold_emission_factor": 0.0,
            "electricity_price": 100.0,
        },
    )
    arrays = SimpleNamespace(
        arrays={"hu_cost_period": [[10.0], [100.0]], "cu_cost_period": [[5.0], [5.0]]},
        axis_maps={"hot_utilities": {"HU": 0}, "cold_utilities": {}},
    )
    monkeypatch.setattr(
        heat_pump_targets, "problem_to_solver_arrays", lambda *a, **k: arrays
    )
    monkeypatch.setattr(heat_pump_targets, "_utility_factors", lambda *a, **k: [0.0])
    heater = SimpleNamespace(
        name="E1",
        shifted_minimum_temperature=SimpleNamespace(value=60.0),
        shifted_maximum_temperature=SimpleNamespace(value=110.0),
        heat_flow=SimpleNamespace(value=100.0),
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_as_piped_segments",
        lambda *a, **k: ({}, {"E1": heater}),
    )
    network = SimpleNamespace(
        exchangers=[
            SimpleNamespace(exchanger_id="E1", source_stream="HU", sink_stream="C1")
        ]
    )

    heat_pump_targets.as_piped_heat_pump(problem, network, cycle="vapour_compression")

    ratios = [
        {p: c.costing.hpr_price_ratio_heat_to_ele for p, c in config.items()}
        for config in asked
    ]
    assert ratios == [
        pytest.approx({"a": 0.1, "b": 0.2}),
        pytest.approx({"a": 0.1, "b": 1.0}),
    ]


def test_what_a_period_relieves_is_its_heaters_then_at_its_prices(monkeypatch):
    # The heater on HU is off in the first period and carries 100 kW in the
    # second, when HU costs 100 $/kW/y (10 in the first) at 0.2 kg/kWh (0.1
    # in the first). A condenser at 150 degC reaches it: in the second
    # period it relieves HU at 100 and 0.2; the first period's heater and
    # prices were read in every period.
    import numpy as np

    arrays = SimpleNamespace(
        arrays={"hu_cost_period": [[10.0], [100.0]]},
        axis_maps={"hot_utilities": {"HU": 0}},
    )
    monkeypatch.setattr(
        heat_pump_targets, "problem_to_solver_arrays", lambda *a, **k: arrays
    )
    monkeypatch.setattr(
        heat_pump_targets,
        "_utility_factors",
        lambda problem, arrays, side, period=0: [0.1 * (period + 1)],
    )

    def segments(problem, network, period, dt_cont_multiplier):
        heater = SimpleNamespace(
            name="E1",
            shifted_minimum_temperature=SimpleNamespace(value=60.0),
            shifted_maximum_temperature=SimpleNamespace(value=110.0),
            heat_flow=SimpleNamespace(value=100.0 * period),
        )
        return {}, {"E1": heater}

    monkeypatch.setattr(heat_pump_targets, "_as_piped_segments", segments)
    problem = SimpleNamespace(
        master_zone=SimpleNamespace(
            config=Configuration(), type="Process Zone", dt_cont_multiplier=1.0
        )
    )
    network = SimpleNamespace(
        exchangers=[
            SimpleNamespace(exchanger_id="E1", source_stream="HU", sink_stream="C1")
        ]
    )
    result = SimpleNamespace(Q_cond=np.array([100.0]), T_cond=np.array([150.0]))

    relieved = [
        heat_pump_targets._relieved_price(
            problem, network, result, "hot", factor=factor, period=1
        )
        for factor in (False, True)
    ]

    assert relieved == pytest.approx([100.0, 0.2])
