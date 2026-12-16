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
        problem, network, *, dt_cont_multiplier, free_streams, heat_pumps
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
