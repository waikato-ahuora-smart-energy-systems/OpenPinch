"""Each joined process network is its own outcome, with its own task.

The joined networks were all recorded under one process design's outcome,
so they shared a task id and an export, which writes each ranked outcome to
``results/<task_id>.json``, kept only the last (raised by the review of
#596).
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
    FakeSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
    build_pinch_design_method_tasks,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import _small_problem
from tests.application import test_site_heat_exchanger_network as site


def test_each_joined_network_has_its_own_task(monkeypatch):
    from OpenPinch.analysis.heat_exchanger_networks import site as site_package
    from OpenPinch.analysis.heat_exchanger_networks.site import levels

    process = _small_problem()
    task = build_pinch_design_method_tasks(workflow_settings_from_problem(process))[0]
    (template,) = FakeSynthesisExecutor().execute(
        (task,), problem=process, parent_outcomes={}, max_parallel=1
    )
    networks = tuple(
        template.network.model_copy(
            update={"summary_metrics": {"dt_cont_multiplier": 1.0, "site_seed": kind}}
        )
        for kind in ("level_held", "lowest_cost")
    )
    monkeypatch.setattr(
        site_package, "joined_process_networks", lambda priced, level_held: networks
    )
    monkeypatch.setattr(
        levels, "priced_by_site_balance", lambda network, system: network
    )

    outcomes = site._site().design._joined_outcomes(
        {}, {}, [template], {}, run_id="site-run"
    )

    assert len({outcome.task.task_id for outcome in outcomes}) == 2
    # On the enclosing run, as its network is (raised by the review of #596).
    assert {outcome.task.run_id for outcome in outcomes} == {"site-run"}
    assert all(outcome.network.task_id == outcome.task.task_id for outcome in outcomes)

    # One that draws more than a level gives does not stop the others, which
    # hold every limit (review finding limits-1).
    def one_overdraws(network, system):
        if network.summary_metrics["site_seed"] == "level_held":
            raise ValueError("River gives out at most 100.00 kW")
        return network

    monkeypatch.setattr(levels, "priced_by_site_balance", one_overdraws)

    (outcome,) = site._site().design._joined_outcomes({}, {}, [template], {})

    assert outcome.network.summary_metrics["site_seed"] == "lowest_cost"
