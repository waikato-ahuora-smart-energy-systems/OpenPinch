"""target.cogeneration_models: every turbine model on one base target."""

from __future__ import annotations

from OpenPinch import PinchProblem
from OpenPinch.application._problem.accessors import target as target_module


def test_every_turbine_model_runs_on_the_same_base_target(monkeypatch):
    calls = []

    def record(self, surface, model, **kwargs):
        calls.append((surface, kwargs))
        return surface

    monkeypatch.setattr(target_module.TargetAccessor, "_cogeneration", record)
    base = object()

    models = PinchProblem("pulp_mill.json").target.cogeneration_models(
        base_target=base, efficiency=0.75
    )

    assert models == {
        "Medina-Flores": "cogeneration",
        "Sun-Smith": "sun_smith_cogeneration",
        "Varbanov small": "varbanov_small_turbine_cogeneration",
        "Varbanov large": "varbanov_large_turbine_cogeneration",
        "isentropic": "isentropic_cogeneration",
    }
    assert all(kwargs["base_target"] is base for _, kwargs in calls)
    assert dict(calls)["isentropic_cogeneration"]["efficiency"] == 0.75


def test_a_cogeneration_target_compares_by_its_work_and_turbine_efficiency():
    from OpenPinch.domain.targets import IndirectIntegrationTarget

    target = IndirectIntegrationTarget.model_construct(
        hot_utility_target=100.0,
        cold_utility_target=50.0,
        heat_recovery_target=20.0,
        utility_cost=10.0,
        work_target=13_983.8,
        turbine_efficiency_target=0.742,
    )

    row = PinchProblem.compare({"Medina-Flores": target}).loc["Medina-Flores"]

    assert row["work"] == 13_983.8
    assert row["turbine_efficiency"] == 0.742
