"""Fitting a network designed on one basis to every operating period.

A network synthesised on one period (or a synthetic one) may leave another
period's stream with load no exchanger can take. Before the fixed-structure
fit over all periods, each stream without a utility at its end gets one, the
cheapest that can serve it there in every period; the fit's zero-duty pruning
removes those no period uses. A fit that fails, or takes more from a default
utility than the given ones leave it, is tried again with given utilities
beside the defaults, before a stream's last match where they stop short of its
end.
"""

from __future__ import annotations

import numpy as np

from ...domain.enums import HeatExchangerKind
from ...domain.heat_exchanger_network import HeatExchangerNetwork
from .solver.arrays import (
    MINIMUM_PAIR_APPROACH,
    default_duties_of,
    named_streams,
    nominal_approach_temperature,
    problem_to_solver_arrays,
)
from .solver.utility_slices import (
    slice_label,
    slice_labels,
    slice_parent,
    with_named_slices,
)


class _StreamEnds:
    """Which utilities serve each process stream of a network, at the approach
    a fit to every period holds."""

    def __init__(self, problem, network, approach, dt_cont_multiplier):
        # A sliced network keeps its slices: each heater or cooler named by its
        # slice runs on that slice's range, not the whole utility's.
        root = problem._require_prepared_root_zone()
        arrays = with_named_slices(
            problem_to_solver_arrays(
                problem,
                nominal_approach_temperature(root.config, dt_cont_multiplier),
                keep=named_streams(network),
            ),
            slice_labels(network.exchangers),
        )
        self.approach = approach
        self.values, self.axes = arrays.arrays, arrays.axis_maps
        self.weights = np.asarray(self.values["period_weights"], dtype=float)
        self._runs = {
            "hot": self._running_by_period("cold"),
            "cold": self._running_by_period("hot"),
        }
        self._held = {
            "hot": (
                self._contributions("cold"),
                self._terminal_contributions("hot_utility"),
            ),
            "cold": (
                self._contributions("hot"),
                self._terminal_contributions("cold_utility"),
            ),
        }

    def _contributions(self, prefix: str) -> np.ndarray:
        """Each period's largest segment contribution of every stream on a
        side, as the fit's profiles hold it."""
        values = self.values
        masked = np.where(
            values[f"{prefix}_segment_mask_period"],
            values[f"{prefix}_segment_dt_cont_period"],
            -np.inf,
        )
        return masked.max(axis=2)

    def _terminal_contributions(self, prefix: str) -> tuple[np.ndarray, np.ndarray]:
        """Each period's inlet and outlet segment contributions of every
        utility on a side, the terminals the fit's approach equations use."""
        segments = self.values[f"{prefix}_segment_dt_cont_period"]
        last = np.maximum(self.values[f"{prefix}_segment_count"] - 1, 0)
        outlet = np.take_along_axis(
            segments,
            np.broadcast_to(last[None, :, None], (*segments.shape[:2], 1)),
            axis=2,
        )[..., 0]
        return segments[..., 0], outlet

    def _running_by_period(self, prefix: str) -> np.ndarray:
        """Whether each stream on a side runs in each period: a heat capacity
        flowrate, or (a segmented stream, which has none) segment duty."""
        values = self.values
        segment_duty = np.where(
            values[f"{prefix}_segment_mask_period"],
            values[f"{prefix}_segment_duty_period"],
            0.0,
        ).sum(axis=2)
        return (values[f"f_{prefix[0]}_period"] > 0.0) | (segment_duty > 0.0)

    def _pair(self, side: str, stream_index: int, utility_index: int):
        """A heater (``side="hot"``) on a cold stream, or a cooler on a hot
        stream, per period: where the stream runs, the inlet and outlet of the
        stream and of the utility, and the approach needed at the utility's
        inlet and outlet. ``None`` for a pair that ``HENS_FORBIDDEN_MATCHES``
        names."""
        values = self.values
        forbidden = values.get("forbidden_hu" if side == "hot" else "forbidden_cu")
        if forbidden is not None and forbidden[utility_index][stream_index]:
            return None
        own, other = ("c", "hu") if side == "hot" else ("h", "cu")
        stream = tuple(
            values[f"T_{own}_{end}_period"][:, stream_index] for end in ("in", "out")
        )
        utility = tuple(
            values[f"T_{other}_{end}_period"][:, utility_index] for end in ("in", "out")
        )
        if self.approach is None:
            stream_cont, terminals = self._held[side]
            # The pair's minimum approach, floored on the pair as the fit's
            # model holds it (``pair_minimum_approach``).
            needed = tuple(
                np.maximum(
                    stream_cont[:, stream_index] + utility_cont[:, utility_index],
                    MINIMUM_PAIR_APPROACH,
                )
                for utility_cont in terminals
            )
        else:
            needed = (np.full(len(self.weights), float(self.approach)),) * 2
        return self._runs[side][:, stream_index], stream, utility, needed

    def reaches(self, side: str, stream_index: int, utility_index: int) -> bool:
        """Whether a utility at the stream's end keeps the pair's approach in
        every period the stream runs. A pair that ``HENS_FORBIDDEN_MATCHES``
        names reaches nowhere."""
        pair = self._pair(side, stream_index, utility_index)
        if pair is None:
            return False
        running, (stream_in, stream_out), (util_in, util_out), needed = pair
        sign = 1.0 if side == "hot" else -1.0
        # Hot side: the utility's outlet against the stream's inlet, its inlet
        # against the stream's target; cold side mirrored. Each gap keeps the
        # contribution of the utility segment at that end.
        inlet_short = sign * (util_in - stream_out) < needed[0]
        outlet_short = sign * (util_out - stream_in) < needed[1]
        return not np.any((outlet_short | inlet_short)[running])

    def reach(self, side: str, stream_index: int, utility_index: int):
        """The temperature up to which (a cooler: down to which) a utility
        serves the stream in each period; ``None`` for a pair it cannot serve
        in every period the stream runs."""
        pair = self._pair(side, stream_index, utility_index)
        if pair is None:
            return None
        running, (stream_in, _out), (util_in, util_out), needed = pair
        sign = 1.0 if side == "hot" else -1.0
        reach = util_in - sign * needed[0]
        serves = (sign * (util_out - stream_in) >= needed[1]) & (
            sign * (reach - stream_in) > 0.0
        )
        return reach if np.all(serves[running]) else None

    def given(self, side: str) -> dict[str, int]:
        """The utilities of ``side`` but a default beside them."""
        rests = self.values[f"Q_{'hu' if side == 'hot' else 'cu'}_backup_period"]
        return {
            name: u
            for name, u in self.axes[f"{side}_utilities"].items()
            if not np.isfinite(rests[:, u]).any()
        }

    def in_series(self, side: str, stream_index: int) -> list:
        """The given utilities worth placing on a stream, each with its reach:
        the cheapest of those that serve it farthest, then each that costs
        less than every one that serves it farther."""
        sign = 1.0 if side == "hot" else -1.0
        own = "c" if side == "hot" else "h"
        running = self._runs[side][:, stream_index]
        end = self.values[f"T_{own}_out_period"][:, stream_index]
        prices = self.values["hu_cost_period" if side == "hot" else "cu_cost_period"]
        ranked = []
        for name, u in self.given(side).items():
            reach = self.reach(side, stream_index, u)
            if reach is not None and running.any():
                served = np.minimum(sign * (reach - end), 0.0)[running].min()
                price = float(self.weights @ prices[:, u])
                ranked.append((-served, price, name, reach))
        chosen, least = [], np.inf
        for _short, price, name, reach in sorted(ranked, key=lambda r: r[:3]):
            if price < least:
                least = price
                chosen.append((name, reach))
        return chosen

    def matches_beyond(self, side, stream, reach, recovery) -> list:
        """The last stage of ``recovery`` matches on ``stream`` that can take
        it past ``reach`` in a period it runs."""
        own, other = ("cold", "hot") if side == "hot" else ("hot", "cold")
        index = self.axes[f"{own}_process_streams"][stream]
        partners = self.axes[f"{other}_process_streams"]
        supplies = self.values[f"T_{other[0]}_in_period"]
        running = self._runs[side][:, index]
        sign = 1.0 if side == "hot" else -1.0
        beyond = [
            match
            for match in recovery
            if match[side == "hot"] == stream
            and np.any(
                sign * (supplies[:, partners[match[side != "hot"]]] - reach)[running]
                > 0.0
            )
        ]
        # A cold stream runs from the last stage to the first.
        last = (min if side == "hot" else max)((m[2] for m in beyond), default=None)
        return [match for match in beyond if match[2] == last]


def exceeds_default_limits(
    problem,
    network: HeatExchangerNetwork,
    *,
    approach: float | None = None,
    dt_cont_multiplier: float = 1.0,
) -> bool:
    """Whether ``network`` takes more from the default utilities in a period
    than the given ones leave it: on each stream the heat none of them reaches
    or, where the target leaves more than that comes to, the target's rest
    over all streams (as ``limits_beside_given`` holds a model)."""

    taken = default_duties_of(problem, network)
    if not taken:
        return False
    ends = _StreamEnds(problem, network, approach, dt_cont_multiplier)
    for side, own, letters, unit in (
        ("hot", "cold", "hu", "heater"),
        ("cold", "hot", "cu", "cooler"),
    ):
        utilities = ends.axes[f"{side}_utilities"]
        defaults = sorted(taken.keys() & utilities.keys() - ends.given(side).keys())
        if not defaults:
            continue
        rest = ends.values[f"Q_{letters}_backup_period"][:, utilities[defaults[0]]]
        most = np.asarray(ends.values[f"default_{unit}_period"], dtype=float)
        duties = np.zeros_like(most)
        for name in defaults:
            for stream, duty in taken[name].items():
                duties[:, ends.axes[f"{own}_process_streams"][stream]] += duty
        shared = rest > most.sum(axis=1)
        limits = np.where(shared, rest, most.T).T
        found = np.where(shared, duties.sum(axis=1), duties.T).T
        if np.any(found > limits + 1e-3 * np.maximum(1.0, limits)):
            return True
    return False


def with_given_utilities_beside_defaults(
    problem,
    network: HeatExchangerNetwork,
    *,
    approach: float | None = None,
    dt_cont_multiplier: float = 1.0,
) -> HeatExchangerNetwork | None:
    """``network`` with a given utility on each stream that has none, wherever
    one can serve it in every period, or ``None`` where that changes nothing.

    A fit holds a default utility to what a given one beside it on the stream
    cannot serve; one alone it does not hold. A given utility that finishes
    the stream goes to its end. One that does not goes before the last
    recovery match that can take the stream past its reach, and that match
    comes on both sides of it, one stage more, so the match can still serve
    the part before. ``approach`` and ``dt_cont_multiplier`` are those of
    ``with_stream_end_utilities``.
    """

    ends = _StreamEnds(problem, network, approach, dt_cont_multiplier)
    recovery = []
    units: dict[str, list] = {"hot": [], "cold": []}
    for e in network.exchangers:
        if e.kind == HeatExchangerKind.RECOVERY:
            recovery.append((e.source_stream, e.sink_stream, int(e.stage)))
        elif e.kind == HeatExchangerKind.HOT_UTILITY:
            utility = slice_label(e) or e.source_stream
            units["hot"].append((e.sink_stream, utility, e.stage))
        else:
            utility = slice_label(e) or e.sink_stream
            units["cold"].append((e.source_stream, utility, e.stage))

    split: dict[int, set] = {}
    added: dict[str, list] = {"hot": [], "cold": []}
    for side, placed in units.items():
        given = ends.given(side)
        served = {stream for stream, utility, _stage in placed if utility in given}
        streams = ends.axes[f"{'cold' if side == 'hot' else 'hot'}_process_streams"]
        for stream, s in streams.items():
            if stream in served:
                continue
            for utility, reach in ends.in_series(side, s):
                matches = []
                if not ends.reaches(side, s, given[utility]):
                    matches = ends.matches_beyond(side, stream, reach, recovery)
                stage = matches[0][2] if matches else None
                if matches:
                    split.setdefault(stage, set()).update(matches)
                added[side].append((stream, utility, stage))
    if not any(added.values()):
        return None

    def moved(stage: int) -> int:
        """A stage's number once each split stage has one more after it."""
        return stage + sum(other < stage for other in split)

    def entries(side: str) -> list:
        # Between a split match's two halves a heater follows the later stage
        # and a cooler the earlier one, as their streams run.
        after = side == "hot"
        old = (
            (s, u) if k is None else (s, u, moved(k) + (not after and k in split))
            for s, u, k in units[side]
        )
        new = (
            (s, u) if k is None else (s, u, moved(k) + after) for s, u, k in added[side]
        )
        return [*old, *new]

    return HeatExchangerNetwork.from_structure(
        recovery=[(hot, cold, moved(k)) for hot, cold, k in recovery]
        + [
            (hot, cold, moved(k) + 1)
            for matches in split.values()
            for hot, cold, k in sorted(matches)
        ],
        heaters=entries("hot"),
        coolers=entries("cold"),
        stage_count=network.stage_count + len(split),
    )


def with_stream_end_utilities(
    problem,
    network: HeatExchangerNetwork,
    *,
    approach: float | None = None,
    dt_cont_multiplier: float = 1.0,
    levels: frozenset[str] = frozenset(),
) -> HeatExchangerNetwork:
    """``network`` with a heater or cooler at each stream end every period can use.

    The approach a stream and a utility must keep is ``approach`` when given
    (a floor for every exchanger), else the pair's own temperature
    contributions scaled by ``dt_cont_multiplier``, the approach a fit at
    that multiplier holds. An end utility of ``network`` that cannot keep it
    at both ends in every period its stream runs is dropped. Each stream then
    without one gets the cheapest that can: a hot utility for a cold stream,
    a cold utility for a hot stream, priced by the period-weighted utility
    price, and a default utility only where no given one can. A stream no
    utility can serve that way gets none. Where the ``maximum_heat_flow`` of
    its utilities may hold them back it gets the next cheapest too, up to one
    that no limit holds back. Every utility named in ``levels``
    (levels held at their targets) is also placed at each stream end it can
    serve, so a level has exchangers to carry its target; the fit removes
    those it leaves unused.
    """

    ends = _StreamEnds(problem, network, approach, dt_cont_multiplier)
    values, axes, weights = ends.values, ends.axes, ends.weights
    reaches = ends.reaches

    def cheapest(stream_index: int, side: str, beside: list[str]):
        names = axes["hot_utilities" if side == "hot" else "cold_utilities"]
        prices = values["hu_cost_period" if side == "hot" else "cu_cost_period"]
        rests = values[f"Q_{'hu' if side == 'hot' else 'cu'}_backup_period"]
        best = None
        for name, u in names.items():
            if name in beside or not reaches(side, stream_index, u):
                continue
            # A default beside given utilities only where none of them does.
            default = bool(np.isfinite(rests[:, u]).any())
            rank = (default, float(np.dot(weights, prices[:, u])))
            if best is None or rank < best[0]:
                best = (rank, name)
        return None if best is None else best[1]

    def limited(side: str) -> np.ndarray:
        """Whether each utility's limit is, in some period, below all the heat
        of the streams it could serve, or a chiller is held beside such a one."""
        streams = values[f"{'cold' if side == 'hot' else 'hot'}_segment_duty_period"]
        limits = values["Q_hu_max_period" if side == "hot" else "Q_cu_max_period"]
        held = (limits < streams.sum(axis=(1, 2))[:, None]).any(axis=0)
        if side == "cold" and "cu_chiller_period" in values:
            held |= values["cu_chiller_period"].any(axis=0)
        return held

    recovery, heaters, coolers = [], [], []
    for exchanger in network.exchangers:
        if exchanger.kind == HeatExchangerKind.RECOVERY:
            recovery.append(
                (exchanger.source_stream, exchanger.sink_stream, exchanger.stage)
            )
            continue
        heater = exchanger.kind == HeatExchangerKind.HOT_UTILITY
        stream, utility = (
            (exchanger.sink_stream, exchanger.source_stream)
            if heater
            else (exchanger.source_stream, exchanger.sink_stream)
        )
        utility = slice_label(exchanger) or utility
        if exchanger.stage is not None:
            (heaters if heater else coolers).append((stream, utility, exchanger.stage))
            continue
        # An end utility the basis period could use may not reach the stream
        # in another period: it is replaced by one that does.
        side = "hot" if heater else "cold"
        streams = axes["cold_process_streams" if heater else "hot_process_streams"]
        utilities = axes["hot_utilities" if heater else "cold_utilities"]
        if not reaches(side, streams[stream], utilities[utility]):
            continue
        (heaters if heater else coolers).append((stream, utility))

    for side, streams, placements in (
        ("hot", axes["cold_process_streams"], heaters),
        ("cold", axes["hot_process_streams"], coolers),
    ):
        names = axes["hot_utilities" if side == "hot" else "cold_utilities"]
        held = limited(side)
        for stream, index in streams.items():
            own = [p[1] for p in placements if p[0] == stream and len(p) == 2]
            # Beside one that its limit may hold back, the next cheapest too.
            while all(held[names[utility]] for utility in own):
                utility = cheapest(index, side, own)
                if utility is None:
                    break
                own.append(utility)
                placements.append((stream, utility))
            for name, u in names.items():
                if (
                    slice_parent(name, levels) in levels
                    and (stream, name) not in placements
                    and reaches(side, index, u)
                ):
                    placements.append((stream, name))

    return HeatExchangerNetwork.from_structure(
        recovery=recovery,
        heaters=heaters,
        coolers=coolers,
        stage_count=network.stage_count,
    )


__all__ = [
    "exceeds_default_limits",
    "with_given_utilities_beside_defaults",
    "with_stream_end_utilities",
]
