"""Whether an ORC is a target follows ``ORC_OBJECTIVE`` (adoption plan row
17): under "operating_cost" capital does not count, so an ORC is a target
when its operation saves, whatever its capital."""

from __future__ import annotations

from OpenPinch.analysis.orc import search
from OpenPinch.analysis.orc.costing import OrcCosts
from OpenPinch.analysis.orc.inputs import OrcTargetInputs


def test_an_orc_that_saves_on_operation_is_a_target_under_operating_cost():
    # 5 M$ for 300 k$/y of power: its 472 k$/y of capital is more than it
    # saves, so its total annualised cost change is +172 k$/y.
    dear = OrcCosts(
        machine_capital_costs=(5.0e6,),
        capital_cost=5.0e6,
        annualized_capital_cost=4.72e5,
        power_value=3.0e5,
        cooling_cost_change=0.0,
        total_annualized_cost_change=1.72e5,
    )
    best = search.OrcSearchResult(design="dear", costs=dear, x=(1.0,))
    inputs = OrcTargetInputs(objective="operating_cost")

    assert search.require_beneficial(best, inputs) is best


def test_a_carnot_orc_over_its_budget_is_no_target(monkeypatch):
    import pytest

    from tests.analysis.orc.test_orc_objective import _DESIGNS

    large = search.OrcSearchResult(design="large", costs=_DESIGNS["large"], x=(0.0,))
    monkeypatch.setattr(search, "orc_temperature_window", lambda _s, _i: (0.0, 1.0))
    monkeypatch.setattr(search, "search_orc", lambda *_a, **_k: large)

    with pytest.raises(search.OrcTargetingError, match="ORC_CAPITAL_BUDGET"):
        search.optimise_carnot_orc(None, OrcTargetInputs(capital_budget=5.0e5))


def test_a_simulated_orc_picks_its_fluid_on_the_objective(monkeypatch):
    # Each "fluid" stands for one stubbed design; under payback the small
    # design, which pays back sooner, wins.
    from OpenPinch.analysis.orc import simulated
    from tests.analysis.orc.test_orc_objective import _DESIGNS

    def searched(*_args, extra, **_kwargs):
        return search.OrcSearchResult(
            design=extra[0], costs=_DESIGNS[extra[0]], x=(0.0,)
        )

    monkeypatch.setattr(simulated, "_is_known_fluid", lambda _f: True)
    monkeypatch.setattr(simulated, "simulated_orc_window", lambda *_a: (0.0, 1.0))
    monkeypatch.setattr(simulated, "_seed_from_carnot", lambda *_a: None)
    monkeypatch.setattr(simulated, "search_orc", searched)
    inputs = OrcTargetInputs(objective="payback", fluids=("large", "small"))

    assert simulated.optimise_simulated_orc(None, inputs).design == "small"


def test_a_simulated_orc_with_every_design_over_budget_is_no_target(monkeypatch):
    import pytest

    from OpenPinch.analysis.orc import simulated
    from tests.analysis.orc.test_orc_objective import _DESIGNS

    def searched(*_args, extra, **_kwargs):
        return search.OrcSearchResult(
            design=extra[0], costs=_DESIGNS[extra[0]], x=(0.0,)
        )

    monkeypatch.setattr(simulated, "_is_known_fluid", lambda _f: True)
    monkeypatch.setattr(simulated, "simulated_orc_window", lambda *_a: (0.0, 1.0))
    monkeypatch.setattr(simulated, "_seed_from_carnot", lambda *_a: None)
    monkeypatch.setattr(simulated, "search_orc", searched)
    inputs = OrcTargetInputs(capital_budget=1.0e5, fluids=("large", "small"))

    with pytest.raises(search.OrcTargetingError, match="ORC_CAPITAL_BUDGET"):
        simulated.optimise_simulated_orc(None, inputs)


def test_a_shared_carnot_orc_over_its_budget_is_no_target(monkeypatch):
    import pytest

    from OpenPinch.analysis.orc import shared
    from tests.analysis.orc.test_orc_objective import _DESIGNS

    large = search.OrcSearchResult(design="large", costs=_DESIGNS["large"], x=(0.0,))
    monkeypatch.setattr(shared, "shared_orc_window", lambda _p, _i: (0.0, 1.0))
    monkeypatch.setattr(shared, "search_orc", lambda *_a, **_k: large)

    with pytest.raises(search.OrcTargetingError, match="ORC_CAPITAL_BUDGET"):
        shared.optimise_shared_carnot_orc((), OrcTargetInputs(capital_budget=5.0e5))


def test_a_shared_simulated_orc_picks_its_fluid_on_the_objective(monkeypatch):
    from OpenPinch.analysis.orc import shared
    from tests.analysis.orc.test_orc_objective import _DESIGNS

    def searched(*_args, extra, **_kwargs):
        return search.OrcSearchResult(
            design=extra[0], costs=_DESIGNS[extra[0]], x=(0.0,)
        )

    picked = []

    def solved(_x, _periods, _inputs, fluid):
        picked.append(fluid)
        return "installed", {}, _DESIGNS[fluid]

    monkeypatch.setattr(shared, "_is_known_fluid", lambda _f: True)
    monkeypatch.setattr(shared, "_shared_simulated_window", lambda *_a: (0.0, 1.0))
    monkeypatch.setattr(shared, "_seed_from_carnot", lambda *_a: None)
    monkeypatch.setattr(shared, "search_orc", searched)
    monkeypatch.setattr(shared, "shared_simulated_orc", solved)
    inputs = OrcTargetInputs(objective="payback", fluids=("large", "small"))

    shared.optimise_shared_simulated_orc((), inputs)

    assert picked == ["small"]


def test_a_shared_simulated_orc_over_its_budget_is_no_target(monkeypatch):
    import pytest

    from OpenPinch.analysis.orc import shared
    from tests.analysis.orc.test_orc_objective import _DESIGNS

    def searched(*_args, extra, **_kwargs):
        return search.OrcSearchResult(
            design=extra[0], costs=_DESIGNS[extra[0]], x=(0.0,)
        )

    monkeypatch.setattr(shared, "_is_known_fluid", lambda _f: True)
    monkeypatch.setattr(shared, "_shared_simulated_window", lambda *_a: (0.0, 1.0))
    monkeypatch.setattr(shared, "_seed_from_carnot", lambda *_a: None)
    monkeypatch.setattr(shared, "search_orc", searched)
    inputs = OrcTargetInputs(capital_budget=1.0e5, fluids=("large", "small"))

    with pytest.raises(search.OrcTargetingError, match="ORC_CAPITAL_BUDGET"):
        shared.optimise_shared_simulated_orc((), inputs)


def test_an_orcs_inputs_take_its_objective_and_capital_budget():
    from OpenPinch.analysis.orc.service import orc_target_inputs
    from OpenPinch.domain.configuration import Configuration

    config = Configuration(
        options={"ORC_OBJECTIVE": "payback", "ORC_CAPITAL_BUDGET": 5.0e5}
    )

    inputs = orc_target_inputs(config)

    assert (inputs.objective, inputs.capital_budget) == ("payback", 5.0e5)
