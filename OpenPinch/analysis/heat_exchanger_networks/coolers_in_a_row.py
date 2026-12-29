"""Coolers one after another on one stream and one utility, as one exchanger.

A stage-wise model has room for a cooler after every stage and one at the
stream's end, and takes a sliding utility in slices, a cooler a slice. They
are one exchanger to build.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from itertools import groupby

from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger import HeatExchanger
from ...domain.heat_exchanger_network import HeatExchangerNetwork

__all__ = ["with_coolers_joined"]


def with_coolers_joined(
    network: HeatExchangerNetwork, streams: Collection[str]
) -> HeatExchangerNetwork:
    """``network`` with each row of coolers on one utility, on a hot stream of
    ``streams`` and with no exchanger between them, as one cooler where the
    row's last stood, at the stream's end if nothing follows it there.

    Its area is the row's together: what the slices of one flow add up to, and
    no less than one counter-current exchanger on the whole of it needs. The
    costs are left as they were.
    """
    exchangers = list(network.exchangers)
    for stream in streams:
        down_the_stream = sorted(
            (
                exchanger
                for exchanger in network.exchangers
                if exchanger.source_stream == stream
                and any(state.active for state in exchanger.period_states)
            ),
            key=_place,
        )
        for (kind, _), one_after_another in groupby(
            down_the_stream, key=lambda one: (one.kind, one.sink_stream)
        ):
            row = list(one_after_another)
            if kind is HeatExchangerKind.COLD_UTILITY and len(row) > 1:
                at_the_end = row[-1] is down_the_stream[-1]
                exchangers[exchangers.index(row[-1])] = _joined(row, at_the_end)
                for exchanger in row[:-1]:
                    exchangers.remove(exchanger)
    joined = len(network.exchangers) - len(exchangers)
    metrics = {
        name: value - joined if name in ("cold_utility_units", "total_units") else value
        for name, value in network.summary_metrics.items()
    }
    return network.model_copy(
        update={"exchangers": tuple(exchangers), "summary_metrics": metrics}
    )


def _place(exchanger: HeatExchanger) -> tuple[float, bool, float]:
    """Where a hot stream meets ``exchanger``: a stage's match, then the cooler
    after it, and the stream's end last, the hottest of its coolers first."""
    return (
        math.inf if exchanger.stage is None else exchanger.stage,
        exchanger.kind is HeatExchangerKind.COLD_UTILITY,
        -max(
            state.source_inlet_temperature
            for state in exchanger.period_states
            if state.active
        ),
    )


def _joined(row: list[HeatExchanger], at_the_end: bool) -> HeatExchanger:
    """The coolers of ``row``, in the stream's order, as one on the whole of
    their utility: an exchanger id that names a slice of it holds a later
    solve to that slice."""
    last = row[-1]
    stage = None if at_the_end else last.stage
    states = zip(*(exchanger.period_states for exchanger in row), strict=True)
    return last.model_copy(
        update={
            "exchanger_id": f"cold-utility:{last.source_stream}->{last.sink_stream}"
            + ("" if stage is None else f":S{stage}"),
            "stage": stage,
            "period_states": tuple(map(_one_state, states)),
            "area": math.fsum(exchanger.area for exchanger in row),
            "segment_area_contributions": tuple(
                piece
                for exchanger in row
                for piece in exchanger.segment_area_contributions
            ),
        }
    )


def _one_state(states):
    """One period's ``states`` of a row as one: those that run then, or where
    none does the last one's."""
    running = [state for state in states if state.active]
    if len(running) < 2:
        return running[0] if running else states[-1]
    hot_in = max(state.source_inlet_temperature for state in running)
    hot_out = min(state.source_outlet_temperature for state in running)
    cold_in = min(state.sink_inlet_temperature for state in running)
    cold_out = max(state.sink_outlet_temperature for state in running)
    return running[-1].model_copy(
        update={
            "duty": math.fsum(state.duty for state in running),
            "source_inlet_temperature": hot_in,
            "source_outlet_temperature": hot_out,
            "sink_inlet_temperature": cold_in,
            "sink_outlet_temperature": cold_out,
            "approach_temperatures": (hot_in - cold_out, hot_out - cold_in),
        }
    )
