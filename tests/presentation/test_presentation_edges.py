"""Presentation edge cases (review finding 79, row 9.7b)."""

from __future__ import annotations

from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from OpenPinch.presentation.network_grid.geometry import build_grid_model


def _recovery(cold: str, stage: int, duty: float) -> HeatExchanger:
    return HeatExchanger(
        exchanger_id=f"R:H1-{cold}:S{stage}",
        kind=HeatExchangerKind.RECOVERY,
        source_stream="H1",
        sink_stream=cold,
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Process,
        stage=stage,
        area=10.0,
        period_states=(
            HeatExchangerPeriodState(
                period_id="0", period_idx=0, duty=duty, active=True
            ),
        ),
    )


def test_a_recovery_exchanger_beyond_the_stage_count_is_drawn():
    # Stage 2 of a network with stage_count=1 was left off the diagram: 900
    # kW of recovery drew 600 (G-PRES-11).
    network = HeatExchangerNetwork(
        stage_count=1,
        exchangers=(_recovery("C1", 1, 600.0), _recovery("C2", 2, 300.0)),
    )

    model = build_grid_model(network)

    assert model.stages == (1, 2)
    assert sum(match.duty for match in model.recovery_matches) == 900.0
