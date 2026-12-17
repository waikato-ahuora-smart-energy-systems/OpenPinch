"""Site seeds: each process's pinch design networks combined into one.

A site network holds each process's utility levels and matches streams only
within a process. Its seeds take one network per process at each dt_cont
multiplier, with each process's level duties.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.site import (
    process_level_duties,
    site_seeds,
)
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState


def _state(duty: float) -> HeatExchangerPeriodState:
    return HeatExchangerPeriodState(period_id="0", period_idx=0, duty=duty)


def _recovery(hot: str, cold: str, stage: int, duty: float = 5.0) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"recovery:{hot}->{cold}:S{stage}",
        kind=HeatExchangerKind.RECOVERY,
        source_stream=hot,
        sink_stream=cold,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=stage,
        period_states=(_state(duty),),
    )


def _heater(utility: str, cold: str, duty: float) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"hot-utility:{utility}->{cold}",
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream=utility,
        sink_stream=cold,
        source_stream_role=StreamID.Utility,
        sink_stream_role=StreamID.Process,
        period_states=(_state(duty),),
    )


def _cooler(hot: str, utility: str, duty: float) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"cold-utility:{hot}->{utility}",
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream=hot,
        sink_stream=utility,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Utility,
        period_states=(_state(duty),),
    )


def _network(exchangers, *, multiplier=1.0, stages=None, targets=None):
    return HeatExchangerNetwork(
        exchangers=tuple(exchangers),
        run_id="process",
        method="heuristic_pinch_design_method",
        stage_count=stages,
        summary_metrics={"dt_cont_multiplier": multiplier},
        source_metadata=({} if targets is None else {"utility_level_targets": targets}),
    )


LPS, HPS, CW = "Hot Utility.LPS", "Hot Utility.HPS", "Cold Utility.CW"


def test_a_level_held_network_gives_its_level_targets():
    targets = {LPS: [10.0], HPS: [0.0], CW: [4.0]}
    network = _network(
        [
            _recovery("A.H1", "A.C1", 1),
            _heater(LPS, "A.C1", 10.0005),
            _cooler("A.H1", CW, 4.0),
        ],
        stages=1,
        targets=targets,
    )

    assert process_level_duties(network) == targets


def test_a_network_without_targets_gives_its_own_utility_duties():
    network = _network(
        [
            _heater(LPS, "R.C1", 3.0),
            _heater(LPS, "R.C2", 2.0),
            _heater(HPS, "R.C2", 1.0),
        ]
    )

    assert process_level_duties(network) == {LPS: [5.0], HPS: [1.0]}


def test_a_level_held_network_whose_duties_drift_gives_its_duties():
    """A network that fell back to price-chosen levels does not hold the
    targets it records; its own duties are what a site seed can hold."""
    network = _network(
        [_recovery("A.H1", "A.C1", 1), _heater(HPS, "A.C1", 10.0)],
        stages=1,
        targets={LPS: [10.0], HPS: [0.0]},
    )

    assert process_level_duties(network) == {HPS: [10.0]}


def test_site_seeds_take_one_network_per_process_at_each_multiplier():
    a_fine = _network(
        [_recovery("A.H1", "A.C1", 2), _heater(LPS, "A.C1", 10.0)],
        multiplier=0.75,
        stages=3,
        targets={LPS: [10.0]},
    )
    a_nominal = _network(
        [_recovery("A.H1", "A.C1", 1), _heater(LPS, "A.C1", 12.0)],
        multiplier=1.0,
        stages=1,
        targets={LPS: [12.0]},
    )
    a_nominal_worse = _network(
        [_recovery("A.H2", "A.C1", 1), _heater(HPS, "A.C1", 30.0)],
        multiplier=1.0,
        stages=1,
    )
    b_nominal = _network(
        [_recovery("B.H1", "B.C1", 1), _cooler("B.H1", CW, 4.0)],
        multiplier=1.0,
        stages=2,
        targets={CW: [4.0]},
    )
    residential = _network([_heater(LPS, "R.C1", 3.0)], multiplier=1.0)

    seeds = site_seeds(
        {
            "A": (a_nominal, a_fine, a_nominal_worse),
            "B": (b_nominal,),
            "R": (residential,),
        }
    )

    assert [seed.summary_metrics["dt_cont_multiplier"] for seed in seeds] == [
        0.75,
        1.0,
    ]
    fine, nominal = seeds
    assert {e.exchanger_id for e in fine.exchangers} == {
        "recovery:A.H1->A.C1:S2",
        "recovery:B.H1->B.C1:S1",
    }
    assert fine.stage_count == 3
    assert fine.source_metadata["site_processes"] == {
        "A": {LPS: [10.0]},
        "B": {CW: [4.0]},
        "R": {LPS: [3.0]},
    }
    assert {e.exchanger_id for e in nominal.exchangers} == {
        "recovery:A.H1->A.C1:S1",
        "recovery:B.H1->B.C1:S1",
    }
    assert nominal.stage_count == 2
    assert nominal.source_metadata["site_processes"]["A"] == {LPS: [12.0]}


def test_a_seed_takes_no_process_network_from_a_smaller_multiplier():
    """A network designed at a smaller dt_cont multiplier recovers more heat
    than a larger one's approach allows, so a seed at m takes each process's
    nearest network at m or above, and there is no seed at a multiplier some
    process has nothing at or above."""
    a_low = _network([_recovery("A.H1", "A.C1", 1)], multiplier=0.75, stages=1)
    a_high = _network([_recovery("A.H2", "A.C1", 1)], multiplier=1.25, stages=1)
    b = _network([_recovery("B.H1", "B.C1", 1)], multiplier=1.0, stages=1)

    seeds = site_seeds({"A": (a_low, a_high), "B": (b,)})

    assert [seed.summary_metrics["dt_cont_multiplier"] for seed in seeds] == [
        0.75,
        1.0,
    ]
    assert {e.exchanger_id for e in seeds[1].exchangers} == {
        "recovery:A.H2->A.C1:S1",
        "recovery:B.H1->B.C1:S1",
    }


def test_a_process_with_no_network_is_named():
    b = _network([_recovery("B.H1", "B.C1", 1)], stages=1)

    with pytest.raises(ValueError, match="'A' has no network"):
        site_seeds({"A": (), "B": (b,)})


def test_site_seeds_need_some_heat_recovery():
    with pytest.raises(ValueError, match="no process network recovers heat"):
        site_seeds({"R": (_network([_heater(LPS, "R.C1", 3.0)]),)})


def _costed(network, *, units: int, tac: float):
    return network.model_copy(
        update={
            "total_annual_cost": tac,
            "summary_metrics": network.summary_metrics | {"total_units": units},
        }
    )


def test_site_seeds_come_from_the_cheapest_and_the_level_held_fewest_unit_networks():
    """Each process offers two pinch design runs: one with levels chosen by
    price, one holding its level targets. From each run a seed takes the
    network with the fewest units (then the lowest TAC), so at one
    multiplier there is a lowest-cost seed and a level-held seed."""
    cheap_few = _costed(
        _network([_recovery("A.H1", "A.C1", 1), _heater(HPS, "A.C1", 12.0)], stages=1),
        units=2,
        tac=900.0,
    )
    cheap_many = _costed(
        _network(
            [
                _recovery("A.H1", "A.C1", 1),
                _recovery("A.H2", "A.C1", 2),
                _heater(HPS, "A.C1", 8.0),
            ],
            stages=2,
        ),
        units=3,
        tac=800.0,
    )
    held_few = _costed(
        _network(
            [_recovery("A.H2", "A.C1", 1), _heater(LPS, "A.C1", 12.0)],
            stages=1,
            targets={LPS: [12.0], HPS: [0.0]},
        ),
        units=2,
        tac=1000.0,
    )
    held_missed = _costed(
        _network([_heater(HPS, "A.C1", 12.0)], targets={LPS: [12.0], HPS: [0.0]}),
        units=1,
        tac=700.0,
    )
    b = _costed(
        _network([_recovery("B.H1", "B.C1", 1), _cooler("B.H1", CW, 4.0)], stages=1),
        units=2,
        tac=100.0,
    )

    seeds = site_seeds(
        {"A": (cheap_many, cheap_few), "B": (b,)},
        level_held={"A": (held_missed, held_few)},
    )

    by_kind = {seed.summary_metrics["site_seed"]: seed for seed in seeds}
    assert set(by_kind) == {"lowest_cost", "level_held"}
    assert {e.exchanger_id for e in by_kind["lowest_cost"].exchangers} == {
        "recovery:A.H1->A.C1:S1",
        "recovery:B.H1->B.C1:S1",
    }
    assert {e.exchanger_id for e in by_kind["level_held"].exchangers} == {
        "recovery:A.H2->A.C1:S1",
        "recovery:B.H1->B.C1:S1",
    }
    assert by_kind["level_held"].source_metadata["site_processes"]["A"] == {
        LPS: [12.0],
        HPS: [0.0],
    }
    assert by_kind["lowest_cost"].source_metadata["site_processes"]["A"] == {
        HPS: [12.0]
    }


def test_a_level_held_seed_takes_no_held_network_from_a_smaller_multiplier():
    """The level-held pool is checked on its own: when a process's held
    networks are all below a seed's multiplier, its level-held seed there
    takes the lowest-cost network instead of a held one designed for a
    smaller approach."""
    a_priced = _network([_recovery("A.H1", "A.C1", 1)], multiplier=1.25, stages=1)
    a_held = _network(
        [_recovery("A.H3", "A.C1", 1), _heater(LPS, "A.C1", 12.0)],
        multiplier=0.75,
        stages=1,
        targets={LPS: [12.0]},
    )
    b_low = _network([_recovery("B.H2", "B.C1", 1)], multiplier=0.75, stages=1)
    b = _network([_recovery("B.H1", "B.C1", 1)], multiplier=1.0, stages=1)

    seeds = site_seeds({"A": (a_priced,), "B": (b_low, b)}, level_held={"A": (a_held,)})

    held_multipliers = [
        seed.summary_metrics["dt_cont_multiplier"]
        for seed in seeds
        if "recovery:A.H3->A.C1:S1" in {e.exchanger_id for e in seed.exchangers}
    ]
    assert held_multipliers == [0.75]


def _staged_cooler(hot: str, utility: str, stage: int, duty: float) -> HeatExchanger:
    return _cooler(hot, utility, duty).model_copy(
        update={
            "exchanger_id": f"cold-utility:{hot}->{utility}:S{stage}",
            "stage": stage,
        }
    )


IP, LP = "Cold Utility.IP", "Cold Utility.LP"


def _raising_network() -> HeatExchangerNetwork:
    """H1 raises IP then LP steam between its recovery matches (stages 1
    and 5), and cools on CW at its end."""
    return _network(
        [
            _recovery("A.H1", "A.C1", 1),
            _recovery("A.H1", "A.C2", 5),
            _staged_cooler("A.H1", IP, 3, 20.0),
            _staged_cooler("A.H1", LP, 4, 10.0),
            _cooler("A.H1", CW, 4.0),
        ],
        stages=5,
        targets={IP: [20.0], LP: [10.0], CW: [4.0]},
    )


def test_a_site_seed_keeps_each_processs_staged_heaters_and_coolers():
    """The staged coolers fix where H1's levels sit between its matches, so
    the seed keeps them; the end cooler is the evolution's to place."""
    (seed,) = site_seeds({"A": (_raising_network(),)})

    assert {e.exchanger_id for e in seed.exchangers} == {
        "recovery:A.H1->A.C1:S1",
        "recovery:A.H1->A.C2:S5",
        f"cold-utility:A.H1->{IP}:S3",
        f"cold-utility:A.H1->{LP}:S4",
    }


def test_joined_process_networks_keep_every_exchanger_and_add_up_the_capital():
    """A seed takes the recovery matches and staged units only; the joined
    network is each process's whole network, end heaters and coolers
    included, for a site design to return when its evolution fails."""
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    a = _network(
        [
            _recovery("A.H1", "A.C1", 1),
            _heater(LPS, "A.C1", 10.0),
            _cooler("A.H1", CW, 4.0),
        ],
        stages=1,
    ).model_copy(update={"capital_cost": 100.0})
    b = _network(
        [_recovery("B.H1", "B.C1", 2), _heater(HPS, "B.C1", 3.0)], stages=2
    ).model_copy(update={"capital_cost": 30.0})

    (joined,) = joined_process_networks({"A": (a,), "B": (b,)})

    assert {e.exchanger_id for e in joined.exchangers} == {
        e.exchanger_id for e in (*a.exchangers, *b.exchangers)
    }
    assert joined.capital_cost == 130.0
    assert joined.stage_count == 2
    assert joined.summary_metrics == {
        "dt_cont_multiplier": 1.0,
        "site_seed": "lowest_cost",
    }
    assert joined.source_metadata["site_processes"] == {
        "A": {LPS: [10.0], CW: [4.0]},
        "B": {HPS: [3.0]},
    }


def test_a_joined_network_adds_up_its_processes_units_and_utility_loads():
    # A joined network can be the selected site network, and it reported no
    # units and no utility load: the summary read "units None, HU 0.0".
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    def process(name, units, recovery, hot, cold):
        network = _network(
            [_recovery(f"{name}.H1", f"{name}.C1", 1), _heater(LPS, f"{name}.C1", hot)]
        )
        return network.model_copy(
            update={
                "summary_metrics": {
                    **network.summary_metrics,
                    "total_units": units,
                    "recovery_units": recovery,
                    "hot_utility_load": hot,
                    "cold_utility_load": cold,
                }
            }
        )

    (joined,) = joined_process_networks(
        {"A": (process("A", 3, 1, 10.0, 4.0),), "B": (process("B", 2, 1, 3.0, 0.0),)}
    )

    metrics = joined.summary_metrics
    assert metrics["total_units"] == 5
    assert metrics["recovery_units"] == 2
    assert metrics["hot_utility_load"] == 13.0
    assert metrics["cold_utility_load"] == 4.0


def test_joined_process_networks_keep_networks_that_differ_only_in_cost():
    """Two multipliers can give a process the same matches and utility
    duties with different areas. As seeds they are one starting point; as
    joined networks they are two designs at two costs, and the cheaper must
    not be dropped for coming second."""
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    def process(name, multiplier, capital):
        return _network(
            [
                _recovery(f"{name}.H1", f"{name}.C1", 1),
                _heater(LPS, f"{name}.C1", 10.0),
            ],
            multiplier=multiplier,
            stages=1,
        ).model_copy(update={"capital_cost": capital})

    joined = joined_process_networks(
        {
            "A": (process("A", 0.75, 120.0), process("A", 1.0, 100.0)),
            "B": (process("B", 0.75, 60.0), process("B", 1.0, 50.0)),
        }
    )

    assert [network.capital_cost for network in joined] == [180.0, 150.0]


def test_a_site_task_keeps_a_stage_boundary_for_each_staged_unit():
    """A stream runs at most one staged cooler at a stage boundary, so H1's
    two coolers need two boundaries between its recovery matches. The
    task's canonical stages drop empty stages, but not those."""
    from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
        workflow_settings_from_problem,
    )
    from OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method import (
        build_seeded_network_evolution_method_tasks,
    )
    from tests.application.test_site_heat_exchanger_network import _site

    (seed,) = site_seeds({"A": (_raising_network(),)})

    (task,) = build_seeded_network_evolution_method_tasks(
        workflow_settings_from_problem(_site()), [seed]
    )

    stages = {r.sink_stream: r.stage for r in task.topology_restrictions}
    assert set(stages) == {"A.C1", "A.C2"}
    assert stages["A.C2"] - stages["A.C1"] >= 2
    assert task.stage_count > stages["A.C2"]


def test_a_site_seeds_stages_keep_a_boundary_for_each_staged_unit():
    """The site seed's stages as a public helper, which the free heat
    pump's site solve builds its task with (W12 row 12.11)."""
    from OpenPinch.analysis.heat_exchanger_networks.execution.task_builders import (
        topology_restrictions_from_network,
    )
    from OpenPinch.analysis.heat_exchanger_networks.targeting.topology import (
        site_stages,
    )
    from OpenPinch.domain.enums import HeatExchangerNetworkDesignMethod

    (seed,) = site_seeds({"A": (_raising_network(),)})
    restrictions = topology_restrictions_from_network(
        seed, downstream_method=HeatExchangerNetworkDesignMethod.NetworkEvolution
    )

    kept, stage_count = site_stages(seed, restrictions)

    stages = {r.sink_stream: r.stage for r in kept}
    assert set(stages) == {"A.C1", "A.C2"}
    assert stages["A.C2"] - stages["A.C1"] >= 2
    assert stage_count >= stages["A.C2"]


def test_a_joined_network_carries_its_processes_stream_data():
    # Review finding 76 (E-HEN-17): the joined networks carried no stream
    # data, so verification checked no balance, approach or area on them.
    # Each process's stream data joins, stream by stream, under one axis.
    from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
        verify_network_feasibility,
    )
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    def process(name, heat):
        network = _network(
            [_recovery(f"{name}.H1", f"{name}.C1", 1, duty=5.0)], stages=1
        )
        return network.model_copy(
            update={
                "source_metadata": {
                    "hot_stream_total_duties": [5.0],
                    "cold_stream_total_duties": [heat],
                },
                "solver_axis_metadata": {
                    "axis_maps": {
                        "hot_process_streams": {f"{name}.H1": 0},
                        "cold_process_streams": {f"{name}.C1": 0},
                    }
                },
            }
        )

    (joined,) = joined_process_networks(
        {"A": (process("A", 5.0),), "B": (process("B", 7.0),)}
    )

    failures = verify_network_feasibility(joined, warn_without_stream_data=False)
    assert joined.source_metadata["cold_stream_total_duties"] == [5.0, 7.0]
    assert any("cold stream B.C1 heat added" in failure for failure in failures)
    assert not any("stream A.C1" in failure for failure in failures)


def test_one_network_reached_both_ways_is_joined_once():
    # Review finding 76 (E-HEN-17): on S2_1p the two "cost-distinct" joined
    # networks were one network, its units and cost alike. The process's
    # level-held network records its targets (an idle HPS level among them)
    # and its lowest-cost copy its own duties, so the seeds' level duties
    # differ; the joined networks, all of each process's exchangers, do not.
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    exchangers = [
        _recovery("A.H1", "A.C1", 1),
        _heater(LPS, "A.C1", 10.0),
        _cooler("A.H1", CW, 4.0),
    ]
    cheapest = _network(exchangers, stages=1)
    held = _network(exchangers, stages=1, targets={LPS: [10.0], HPS: [0.0], CW: [4.0]})

    joined = joined_process_networks({"A": (cheapest,)}, level_held={"A": (held,)})

    assert len(joined) == 1


def test_a_joined_network_keeps_isothermal_stage_boundaries_semantics():
    # Codex on #695: a pinch design network's stage-boundary temperatures
    # are not each match's outlets, and its metadata says so; the joined
    # network copied the heat capacities without the flags, so verification
    # checked Cp x dT on mixed-stage matches and could reject a valid one.
    from OpenPinch.analysis.heat_exchanger_networks.site import (
        joined_process_networks,
    )

    def process(name, isothermal):
        network = _network([_recovery(f"{name}.H1", f"{name}.C1", 1)], stages=1)
        flags = (
            {"solver_framework": "PDM", "solver_non_isothermal_model": False}
            if isothermal
            else {"solver_non_isothermal_model": True}
        )
        return network.model_copy(
            update={
                "source_metadata": {
                    "hot_stream_heat_capacity_flowrates": [1.0],
                    **flags,
                },
                "solver_axis_metadata": {
                    "axis_maps": {
                        "hot_process_streams": {f"{name}.H1": 0},
                        "cold_process_streams": {f"{name}.C1": 0},
                    }
                },
            }
        )

    (joined,) = joined_process_networks(
        {"A": (process("A", True),), "B": (process("B", False),)}
    )

    assert joined.source_metadata["solver_framework"] == "PDM"
    assert joined.source_metadata["solver_non_isothermal_model"] is False
