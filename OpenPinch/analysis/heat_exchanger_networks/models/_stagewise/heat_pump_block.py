"""A heat pump block: one machine's streams linked in the network model.

The free heat pump in evolution (review row 10.10, the 2026-11-25 plan's row
6.4) links a machine's condenser and evaporator streams: the condenser's
heat is the evaporator's plus the work, the work is the condenser duty times
the machine's local model at the streams' shifts, and the machine's
electricity and compressor capital are in the total-cost goals.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import add

from ....heat_pumps.local_model import LocalLevelsModel
from .._base import approach as _approach
from .._base import piecewise as _piecewise
from . import free_streams as _free


@dataclass(frozen=True)
class HeatPumpBlock:
    """One machine in the network model: its condenser and evaporator
    stream keys, its local model about the streams' given point (or one
    per period, for a machine running at its own point in each, plan row
    6.8), the price of its electricity ($/y per kW of work) and of its
    compressor capital ($/y per kW of condenser capacity, annualised).

    A side with several levels names each level's stream (W12 row 12.3),
    each at its own shift and duty in the levels model; one key is a side
    of one level."""

    condenser: str | tuple[str, ...]
    evaporator: str | tuple[str, ...]
    model: LocalLevelsModel | tuple[LocalLevelsModel, ...]
    electricity_price: float
    capital_price: float
    # The least share of its capacity the machine runs at in a period it
    # runs in (HPR_TURNDOWN_DUTY); 0 adds no constraint.
    turndown: float = 0.0
    # How far each stage of the machine's chain (its condensers, then its
    # evaporators, each hottest first) may close before it lifts less than
    # HPR_MIN_STAGE_LIFT, or than it lifts now if less; () adds no
    # constraint.
    stage_slack: tuple[float, ...] = ()
    # Each period's stages, (upper, lower, slack) by place in that chain,
    # in place of stage_slack when given (W12b); () adds none.
    period_stages: tuple[tuple[tuple[int, int, float], ...], ...] = ()
    # The air stream a refrigerator's condensers reject to, by its key, and
    # what each kW of it costs ($/y) in each period; None adds nothing.
    rejected: str | None = None
    rejection_prices: tuple[float, ...] = ()


def annual_cost(owner):
    """The model's machines' annual cost: each one's electricity, its work
    averaged over the periods by their weights, its compressor capital on the
    largest condenser duty of any period, and the heat it rejects to air,
    averaged as its work. Without machines it is 0, which adds nothing to an
    objective."""
    blocks = getattr(owner, "heat_pumps", ())
    if not blocks:
        return 0.0
    total = 0.0
    for block in blocks:
        mean_work = _approach._weighted_state_average(
            owner, [work(owner, block, n) for n in range(owner.N_periods)]
        )
        total = (
            total
            + block.electricity_price * mean_work
            + block.capital_price * capacity(owner, block)
        )
        if block.rejected is not None:
            maps = owner.solver_arrays.axis_maps["cold_process_streams"]
            air = maps[block.rejected]
            total = total + _approach._weighted_state_average(
                owner,
                [
                    block.rejection_prices[n] * _free.duty(owner, "cold", n, air)
                    for n in range(owner.N_periods)
                ],
            )
    return total


def create_capacity_variables(owner) -> None:
    """A capacity variable for each machine whose condenser duty scales, in
    ``heat_pump_capacity`` by machine: one compressor covers every period,
    so it is at least the condenser duty in each (``set_block_equations``).
    A block whose condenser is not a hot process stream, or whose
    evaporator is not a cold one, raises ``ValueError``."""
    maps = owner.solver_arrays.axis_maps if getattr(owner, "heat_pumps", ()) else {}
    for block in getattr(owner, "heat_pumps", ()):
        for keys, side in ((block.condenser, "hot"), (block.evaporator, "cold")):
            for key in _keys(keys):
                if key not in maps[f"{side}_process_streams"]:
                    raise ValueError(f"{key} is not a {side} process stream.")
    owner.heat_pump_capacity = {}
    for block in getattr(owner, "heat_pumps", ()):
        condensers = _side(owner, block, "hot")
        # A condenser whose scale is fixed may still add heat by its free
        # tail (R12; Codex review of #827): it gets a capacity too.
        if condensers[0] not in owner.free_scale_h[0] and not any(
            _free.tail(owner, "hot", i) is not None for i in condensers
        ):
            continue
        given = [_given(owner, n, condensers) for n in range(owner.N_periods)]
        # The scale's upper bound caps the whole condenser, a free tail's
        # heat past its given outlet included (R12): it holds the full load
        # and the capital budget.
        owner.heat_pump_capacity[block] = owner.m.Var(
            value=max(given),
            lb=0.0,
            ub=max(given) * owner.free_hot[condensers[0]].scale[1],
        )


def capacity(owner, block: HeatPumpBlock):
    """A machine's compressor capacity (kW of condenser): its variable when
    its condenser duty scales, else its largest condenser duty."""
    variables = getattr(owner, "heat_pump_capacity", {})
    if block in variables:
        return variables[block]
    condensers = _side(owner, block, "hot")
    return max(_given(owner, n, condensers) for n in range(owner.N_periods))


def _keys(keys: str | tuple[str, ...]) -> tuple[str, ...]:
    return (keys,) if isinstance(keys, str) else tuple(keys)


def _side(owner, block: HeatPumpBlock, side: str) -> tuple[int, ...]:
    """The positions of a block's condenser (``hot``) or evaporator
    (``cold``) streams."""
    positions = owner.solver_arrays.axis_maps[f"{side}_process_streams"]
    keys = block.condenser if side == "hot" else block.evaporator
    return tuple(positions[key] for key in _keys(keys))


def _given(owner, n: int, condensers: tuple[int, ...]) -> float:
    """A side's given condenser duty in period ``n``."""
    return sum(owner.Qtot_sh_period[n][i] for i in condensers)


def _side_duty(owner, side: str, n: int, indices: tuple[int, ...]):
    """A side's duty in period ``n``: its streams' summed, and a side of
    one stream's own expression, so its model is today's."""
    return reduce(add, (_free.duty(owner, side, n, index) for index in indices))


def _level_temperatures(owner, side: str, n: int, indices, temperatures):
    """Each level's temperature in period ``n``: its model temperature
    moved by its own stream's shift (0 when it does not shift)."""
    return tuple(
        temperature
        + (
            _free.shift(owner, side, n, index)
            if _free.shifts(owner, side, index)
            else 0.0
        )
        for index, temperature in zip(indices, temperatures, strict=True)
    )


def set_block_equations(owner) -> None:
    """Each machine's energy balance per period: its condenser's heat is
    its evaporator's plus its work, and its capacity covers its condenser
    duty. With both streams fixed the balance holds in the given data and
    is not added."""
    for block in getattr(owner, "heat_pumps", ()):
        condensers = _side(owner, block, "hot")
        evaporators = _side(owner, block, "cold")
        if block in owner.heat_pump_capacity:
            owner.m.Equations(
                [
                    owner.heat_pump_capacity[block]
                    >= _side_duty(owner, "hot", n, condensers)
                    for n in range(owner.N_periods)
                ]
            )
            if block.turndown > 0.0:
                # Each period it runs in (a given condenser duty above 0)
                # draws at least the turndown share of the one capacity.
                owner.m.Equations(
                    [
                        _side_duty(owner, "hot", n, condensers)
                        >= block.turndown * owner.heat_pump_capacity[block]
                        for n in range(owner.N_periods)
                        if _given(owner, n, condensers) > 0.0
                    ]
                )
        if not any(i in owner.free_hot for i in condensers) and not any(
            j in owner.free_cold for j in evaporators
        ):
            continue
        _hold_stage_lifts(owner, block, condensers, evaporators)
        # Each level free (W12 row 12.7): the cycle sets each evaporator's
        # draw, and the draws close the balance with the work, so no
        # balance is added beside them.
        owner.m.Equations(
            [
                _free.duty(owner, "cold", n, j) == drawn
                for n in range(owner.N_periods)
                for j, drawn in zip(evaporators, draws(owner, block, n), strict=True)
            ]
        )


def _hold_stage_lifts(owner, block: HeatPumpBlock, condensers, evaporators) -> None:
    """Each stage of a machine's chain closes by no more than its slack in
    any period: the level above it moves down, or the level below it up,
    by at most that much more than the other (HPR_MIN_STAGE_LIFT in the
    free heat pump, user 2026-12-18). A stage whose levels cannot move
    apart adds nothing."""
    chain = [("hot", i) for i in condensers] + [("cold", j) for j in evaporators]

    def moved(level, n):
        side, index = level
        return (
            _free.shift(owner, side, n, index) if _free.shifts(owner, *level) else 0.0
        )

    # Each period's stages by place in the chain: its own when the block
    # names them (W12b), else every neighbouring pair with stage_slack.
    by_period = (
        block.period_stages
        or [[(k, k + 1, slack) for k, slack in enumerate(block.stage_slack)]]
        * owner.N_periods
    )
    stages = [
        (chain[upper], chain[lower], slack, n)
        for n, period in enumerate(by_period)
        for upper, lower, slack in period
        # A stage past the chain's end has no levels to hold.
        if lower < len(chain)
        and (_free.shifts(owner, *chain[upper]) or _free.shifts(owner, *chain[lower]))
    ]
    if stages:
        owner.m.Equations(
            [
                moved(upper, n) - moved(lower, n) >= -slack
                for upper, lower, slack, n in stages
            ]
        )


def _subcooling(owner, n: int, indices, local: LocalLevelsModel):
    """Each condenser level's subcooling in period ``n``: a free tail's
    its model's at the point plus how far its outlet sits below its given
    one, in the stream's given frame (R12), and the point's where the
    level rests and nothing holds its outlet. None when no level has a free
    tail, so the model is today's."""
    if not local.subcooling or all(
        _free.tail(owner, "hot", index) is None for index in indices
    ):
        return None
    return tuple(
        at_point
        + (
            owner.T_h_out_period[n][index]
            - _free.unshifted(
                owner, "hot", n, index, owner.T_h_by_period[n][index][owner.S]
            )
            if _free.tail(owner, "hot", index) is not None
            and not _piecewise._off(owner, "hot", n, index)
            else 0.0
        )
        for index, at_point in zip(indices, local.subcooling, strict=True)
    )


def _superheat(owner, n: int, indices, local: LocalLevelsModel):
    """Each evaporator level's superheat in period ``n``: a free tail's
    its model's at the point plus how far its outlet sits above its given
    one, in the stream's given frame (R12 step 4), and the point's where
    the level rests and nothing holds its outlet. None when no level has
    a free tail, so the model is today's."""
    if not local.superheat or all(
        _free.tail(owner, "cold", index) is None for index in indices
    ):
        return None
    return tuple(
        at_point
        + (
            _free.unshifted(owner, "cold", n, index, owner.T_c_by_period[n][index][0])
            - owner.T_c_out_period[n][index]
            if _free.tail(owner, "cold", index) is not None
            and not _piecewise._off(owner, "cold", n, index)
            else 0.0
        )
        for index, at_point in zip(indices, local.superheat, strict=True)
    )


def draws(owner, block: HeatPumpBlock, n: int) -> tuple:
    """Each evaporator level's draw (kW) in period ``n`` from a machine's
    levels model, at every level's shift and each condenser level's duty."""
    condensers = _side(owner, block, "hot")
    evaporators = _side(owner, block, "cold")
    local = block.model[n] if isinstance(block.model, tuple) else block.model
    return local.draws(
        _level_temperatures(owner, "hot", n, condensers, local.condensing_temperatures),
        _level_temperatures(
            owner, "cold", n, evaporators, local.evaporating_temperatures
        ),
        tuple(_free.duty(owner, "hot", n, i) for i in condensers),
        subcooling=_subcooling(owner, n, condensers, local),
        superheat=_superheat(owner, n, evaporators, local),
    )


def work(owner, block: HeatPumpBlock, n: int):
    """A machine's work (kW) in period ``n``: its levels model's at every
    level's shift and each condenser level's duty (the model's point is
    the streams' given one; with a model per period, that period's)."""
    condensers = _side(owner, block, "hot")
    evaporators = _side(owner, block, "cold")
    local = block.model[n] if isinstance(block.model, tuple) else block.model
    return local.work(
        _level_temperatures(owner, "hot", n, condensers, local.condensing_temperatures),
        _level_temperatures(
            owner, "cold", n, evaporators, local.evaporating_temperatures
        ),
        tuple(_free.duty(owner, "hot", n, i) for i in condensers),
        subcooling=_subcooling(owner, n, condensers, local),
        superheat=_superheat(owner, n, evaporators, local),
    )
