"""The free heat pump's solve keeps the adopted topology, utilities too.

Review row 10.10, the 2026-11-25 plan's row 6.6: each pass solves the
topology network evolution adopted with the machine free. An evolution
child keeps its parent's heaters and coolers; so does this solve, or the
point it reaches leans on a unit the fixed-stream network does not have.
"""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models.free_heat_pump import (
    free_stream_point,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.domain.enums import HeatExchangerKind
from tests.application.heat_pump_stream_cases import basic_source


def _exchanger(kind, source: str, sink: str, stage: int | None):
    return SimpleNamespace(
        kind=kind,
        source_stream=source,
        sink_stream=sink,
        stage=stage,
        match_allowed=True,
        period_states=[SimpleNamespace(duty=100.0, active=True)],
    )


def test_the_free_solve_offers_only_the_networks_heaters_and_coolers(monkeypatch):
    recovery = HeatExchangerKind.RECOVERY
    network = SimpleNamespace(
        stage_count=2,
        exchangers=[
            _exchanger(recovery, "Plant.F2", "Plant.F3", 1),
            _exchanger(recovery, "Plant.F4", "Plant.F1_1", 2),
            _exchanger(
                HeatExchangerKind.HOT_UTILITY, "Hot Utility.HU", "Plant.F3", None
            ),
            _exchanger(
                HeatExchangerKind.COLD_UTILITY, "Plant.F4_1", "Cold Utility.CU", None
            ),
        ],
    )
    offered = {}

    def optimise(self, print_output):
        offered["heaters"] = [list(row) for row in self.z_hu_allowed]
        offered["coolers"] = [list(row) for row in self.z_cu_allowed]
        self.mSuccess = 0

    monkeypatch.setattr(StageWiseModel, "optimise", optimise)

    point = free_stream_point(
        PinchProblem(source=basic_source(), project_name="basic"),
        network,
        dt_cont_multiplier=1.0,
        free_streams={},
        heat_pumps=(),
    )

    assert point is None
    # Cold streams F1, F3, F1_1; hot streams F2, F4, F2_1, F4_1.
    assert offered == {"heaters": [[0], [1], [0]], "coolers": [[0], [0], [0], [1]]}


def test_a_side_of_several_levels_is_freed_as_one_group(monkeypatch):
    # W12 row 12.4: each side's streams form one group of free streams, and
    # the machine's block spans them.
    from OpenPinch.analysis.heat_exchanger_networks.models import free_heat_pump
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalHeatPumpModel

    asked = {}

    def free_stream_point(
        problem,
        network,
        *,
        dt_cont_multiplier,
        free_streams,
        heat_pumps,
        site_processes=None,
    ):
        asked["free_streams"] = dict(free_streams)
        asked["heat_pumps"] = tuple(heat_pumps)
        return {key: [(2.0, 1.1)] for key in free_streams}

    monkeypatch.setattr(free_heat_pump, "free_stream_point", free_stream_point)

    solved = free_heat_pump.free_heat_pump_point(
        None,
        None,
        dt_cont_multiplier=1.0,
        condenser=(("Plant.HP_H1", "Plant.HP_H2"), 5.0, (0.5, 1.5)),
        evaporator=(("Plant.HP_C1", "Plant.HP_C2"), 5.0, (0.2, 2.0)),
        model=LocalHeatPumpModel(
            condensing_temperature=160.0,
            evaporating_temperature=95.0,
            work_per_heat=0.3,
            d_condensing=0.002,
            d_evaporating=-0.002,
        ),
        electricity_price=100.0,
        capital_price=50.0,
    )

    condensing = FreeStream(shift=5.0, scale=(0.5, 1.5), group="condensers")
    evaporating = FreeStream(shift=5.0, scale=(0.2, 2.0), group="evaporators")
    assert asked["free_streams"] == {
        "Plant.HP_H1": condensing,
        "Plant.HP_H2": condensing,
        "Plant.HP_C1": evaporating,
        "Plant.HP_C2": evaporating,
    }
    ((block,),) = [asked["heat_pumps"]]
    assert block.condenser == ("Plant.HP_H1", "Plant.HP_H2")
    assert block.evaporator == ("Plant.HP_C1", "Plant.HP_C2")
    assert set(solved) == set(asked["free_streams"])


def test_the_machines_block_keeps_its_stages_slack(monkeypatch):
    # HPR_MIN_STAGE_LIFT in the free heat pump (user, 2026-12-18): the slack
    # each stage has to the minimum lift goes into the machine's block.
    from OpenPinch.analysis.heat_exchanger_networks.models import free_heat_pump
    from OpenPinch.analysis.heat_pumps.local_model import LocalHeatPumpModel

    asked = {}

    def free_stream_point(problem, network, *, heat_pumps, **kwargs):
        asked["heat_pumps"] = tuple(heat_pumps)
        return {}

    monkeypatch.setattr(free_heat_pump, "free_stream_point", free_stream_point)

    free_heat_pump.free_heat_pump_point(
        None,
        None,
        dt_cont_multiplier=1.0,
        condenser=("Plant.HP_H1", 5.0, (0.5, 1.5)),
        evaporator=("Plant.HP_C1", 5.0, (0.2, 2.0)),
        model=LocalHeatPumpModel(
            condensing_temperature=160.0,
            evaporating_temperature=95.0,
            work_per_heat=0.3,
            d_condensing=0.002,
            d_evaporating=-0.002,
        ),
        electricity_price=100.0,
        capital_price=50.0,
        stage_slack=(45.0,),
    )

    ((block,),) = [asked["heat_pumps"]]
    assert block.stage_slack == (45.0,)


def test_with_each_level_free_a_level_moves_at_most_half_its_gap(monkeypatch):
    # W12 row 12.7: each level is its own free stream, in no group, and its
    # box is the smaller of the range and half the gap to its neighbour on
    # its side, so two levels cannot cross: the condensers 8 K apart move
    # 4 K, the evaporators 35 K apart the whole 5 K.
    from OpenPinch.analysis.heat_exchanger_networks.models import free_heat_pump
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    asked = {}

    def free_stream_point(
        problem,
        network,
        *,
        dt_cont_multiplier,
        free_streams,
        heat_pumps,
        site_processes=None,
    ):
        asked["free_streams"] = dict(free_streams)
        return {key: [(0.0, 1.0)] for key in free_streams}

    monkeypatch.setattr(free_heat_pump, "free_stream_point", free_stream_point)

    free_heat_pump.free_heat_pump_point(
        None,
        None,
        dt_cont_multiplier=1.0,
        condenser=(("Plant.HP_H1", "Plant.HP_H2"), 5.0, (0.5, 1.5)),
        evaporator=(("Plant.HP_C1", "Plant.HP_C2"), 5.0, (0.2, 2.0)),
        model=LocalLevelsModel(
            condensing_temperatures=(160.0, 152.0),
            evaporating_temperatures=(95.0, 60.0),
            work_per_heat=(0.3, 0.25),
            d_condensing=(0.002, 0.001),
            d_evaporating=(-0.0015, -0.0005),
            draw_per_heat=((0.45, 0.5), (0.25, 0.25)),
            draw_d_condensing=((-0.0012, -0.0006), (-0.0008, -0.0004)),
            draw_d_evaporating=((0.001, 0.0003), (0.0005, 0.0002)),
        ),
        electricity_price=100.0,
        capital_price=50.0,
    )

    assert asked["free_streams"] == {
        "Plant.HP_H1": FreeStream(shift=4.0, scale=(0.5, 1.5)),
        "Plant.HP_H2": FreeStream(shift=4.0, scale=(0.5, 1.5)),
        "Plant.HP_C1": FreeStream(shift=5.0, scale=(0.2, 2.0)),
        "Plant.HP_C2": FreeStream(shift=5.0, scale=(0.2, 2.0)),
    }


def test_a_site_free_solve_is_built_as_a_site_seeds_task(monkeypatch):
    # W12 row 12.11: on a site, the free solve's model is a site evolution
    # task's: it holds each process's levels and the site utility system,
    # with utilities between stages and an empty stage at each end.
    from tests.analysis.heat_pumps.two_level_site import recovering_two_level_site

    built = {}

    def optimise(self, print_output):
        built.update(
            groups=getattr(self, "stream_groups", None),
            staged=self.staged_utilities,
            system=getattr(self, "site_utilities", None) is not None,
            stages=self.S,
        )
        self.mSuccess = 0

    monkeypatch.setattr(StageWiseModel, "optimise", optimise)
    site_processes = {"A": {"HU.LPS": [100.0]}}

    point = free_stream_point(
        recovering_two_level_site(),
        SimpleNamespace(
            stage_count=1,
            exchangers=[
                _exchanger(HeatExchangerKind.RECOVERY, "A.A warm", "A.A cool", 1)
            ],
        ),
        dt_cont_multiplier=1.0,
        free_streams={},
        heat_pumps=(),
        site_processes=site_processes,
    )

    assert point is None
    assert built["groups"]
    assert built["staged"] and built["system"]
    assert built["stages"] >= 3


def test_a_site_machine_is_freed_on_its_sites_task(monkeypatch):
    # The machine's own solve passes the site's process levels on.
    from OpenPinch.analysis.heat_exchanger_networks.models import free_heat_pump
    from OpenPinch.analysis.heat_pumps.local_model import LocalHeatPumpModel

    asked = {}

    def free_stream_point(problem, network, **kwargs):
        asked.update(kwargs)
        return {key: [(0.0, 1.0)] for key in kwargs["free_streams"]}

    monkeypatch.setattr(free_heat_pump, "free_stream_point", free_stream_point)
    site_processes = {"A": {"HU.LPS": [100.0]}}

    free_heat_pump.free_heat_pump_point(
        None,
        None,
        dt_cont_multiplier=1.0,
        condenser=("HP condenser.HP_H1", 0.0, (0.5, 1.5)),
        evaporator=("HP evaporator.HP_C1", 0.0, (0.2, 2.0)),
        model=LocalHeatPumpModel(
            condensing_temperature=160.0,
            evaporating_temperature=95.0,
            work_per_heat=0.3,
            d_condensing=0.002,
            d_evaporating=-0.002,
        ),
        electricity_price=100.0,
        capital_price=50.0,
        site_processes=site_processes,
    )

    assert asked["site_processes"] == site_processes
