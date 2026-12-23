"""A heat pump's local model, from finite differences of its evaluator.

Inside a network model the free heat pump's work, and each evaporator
level's draw, is each condenser level's duty times a value per unit of
heat that is first order in every level's temperature (review row 10.10,
the 2026-11-25 plan's row 6.2; each level free since W12 row 12.6). The
slopes are central differences of any design point
evaluator, so the model is the evaluator's own; the outer loop checks each
point the network reaches on the evaluator and rebuilds the model there.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ...contracts.hpr_design_point import (
    HeatPumpDesignLevel,
    HeatPumpDesignPoint,
    HeatPumpEvaluator,
)
from .design_point import evaluate_design_point, level_offsets, with_level_offsets

__all__ = [
    "DEFAULT_TEMPERATURE_RANGE",
    "VAPOUR_COMPRESSION_CASCADE_RANGE_SHARE",
    "LocalLevelsModel",
    "local_levels_model",
]

DEFAULT_TEMPERATURE_RANGE = 10.0
"""How far a pass may move each temperature (K). Measured 2026-12-09 on
``basic_pinch``, water 1x1 at 227 degC condensing and 116 degC evaporating:
the model is off the cycle's work per unit heat by at most 0.27 % over
+-10 K, 0.06 % over +-5 K and 0.02 % over +-2.5 K."""

VAPOUR_COMPRESSION_CASCADE_RANGE_SHARE = 0.5
"""The share of the temperature range a vapour compression cascade of more
than one stage moves a pass (R11 step 3). Measured 2026-12-22, each level
moved alone: over +-10 K the model is off the cycle's work by up to 1.6 %
on a water over n-butane 2x1 (150/110 over 60 degC, its link level moving
butane near its critical point) and 1.4 % on the air-source case's water
over ammonia 3x2 target; over +-5 K by at most 0.6 %. Same-fluid water
cascades (``basic_pinch``'s 2x1 and 3x2 targets) stay under 0.6 % at 10 K
and 0.1 % at 5 K. Each condenser level's duty alone is exact: the cycle is
linear in its duties."""

FINITE_DIFFERENCE_STEP = 0.5
"""The temperature step of the central differences (K)."""

DUTY_STEP = 1e-4
"""The relative duty step of the forward differences in a condenser
level's duty."""


class LocalLevelsModel(BaseModel):
    """A machine's work about its design point with each level free (W12
    row 12.6)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condensing_temperatures: tuple[float, ...]
    evaporating_temperatures: tuple[float, ...]
    work_per_heat: tuple[float, ...]
    d_condensing: tuple[float, ...]
    d_evaporating: tuple[float, ...]
    draw_per_heat: tuple[tuple[float, ...], ...]
    """Each evaporator level's draw per unit of each condenser level's heat,
    ``[evaporator][condenser]``."""
    draw_d_condensing: tuple[tuple[float, ...], ...]
    """Each evaporator level's draw per unit of the condensers' total heat,
    its slope with each condenser level's temperature,
    ``[evaporator][condenser]``."""
    draw_d_evaporating: tuple[tuple[float, ...], ...]
    """Likewise with each evaporator level's temperature,
    ``[evaporator][evaporator]``."""
    subcooling: tuple[float, ...] = ()
    """Each condenser level's subcooling at the point (K), for a vapour
    compression machine; none for a Carnot one (R12)."""
    d_subcooling: tuple[float, ...] = ()
    """The work per unit of the condensers' total heat, its slope with each
    condenser level's subcooling at its heat."""
    subcooled_capacity: tuple[float, ...] = ()
    """Each condenser level's subcooled liquid, its heat capacity flowrate
    per unit of the level's heat (kW/K per kW): its tail's heat over its
    subcooling, a level subcooled less than a step taken at a step."""
    draw_d_subcooling: tuple[tuple[float, ...], ...] = ()
    """Each evaporator level's draw per unit of the condensers' total heat,
    its slope with each condenser level's subcooling,
    ``[evaporator][condenser]``."""

    superheat: tuple[float, ...] = ()
    """Each evaporator level's superheat at the point (K), for a vapour
    compression machine; none for a Carnot one (R12)."""
    d_superheat: tuple[float, ...] = ()
    """The work per unit of the condensers' total heat, its slope with each
    evaporator level's superheat."""
    superheated_capacity: tuple[float, ...] = ()
    """Each evaporator level's superheated vapour, its heat capacity
    flowrate per unit of the level's draw (kW/K per kW), as for the
    subcooled liquid."""
    draw_d_superheat: tuple[tuple[float, ...], ...] = ()
    """Each evaporator level's draw per unit of the condensers' total heat,
    its slope with each evaporator level's superheat,
    ``[evaporator][evaporator]``."""

    def _subcooled(self, slopes, subcooling) -> float:
        """The sum of the slopes times each condenser level's change of
        subcooling; none without ``subcooling``."""
        return _offset_moves(slopes, subcooling, self.subcooling)

    def levels(
        self, condensers: tuple[int, ...], evaporators: tuple[int, ...]
    ) -> LocalLevelsModel:
        """The model of these condenser and evaporator levels alone: the
        machine's, the others unmoved and carrying no heat."""

        def pick(values, indices):
            return tuple(values[k] for k in indices)

        return LocalLevelsModel(
            condensing_temperatures=pick(self.condensing_temperatures, condensers),
            evaporating_temperatures=pick(self.evaporating_temperatures, evaporators),
            work_per_heat=pick(self.work_per_heat, condensers),
            d_condensing=pick(self.d_condensing, condensers),
            d_evaporating=pick(self.d_evaporating, evaporators),
            draw_per_heat=tuple(
                pick(row, condensers) for row in pick(self.draw_per_heat, evaporators)
            ),
            draw_d_condensing=tuple(
                pick(row, condensers)
                for row in pick(self.draw_d_condensing, evaporators)
            ),
            draw_d_evaporating=tuple(
                pick(row, evaporators)
                for row in pick(self.draw_d_evaporating, evaporators)
            ),
            **(
                {
                    "subcooling": pick(self.subcooling, condensers),
                    "d_subcooling": pick(self.d_subcooling, condensers),
                    "subcooled_capacity": pick(self.subcooled_capacity, condensers),
                    "draw_d_subcooling": tuple(
                        pick(row, condensers)
                        for row in pick(self.draw_d_subcooling, evaporators)
                    ),
                }
                if self.subcooling
                else {}
            ),
            **(
                {
                    "superheat": pick(self.superheat, evaporators),
                    "d_superheat": pick(self.d_superheat, evaporators),
                    "superheated_capacity": pick(
                        self.superheated_capacity, evaporators
                    ),
                    "draw_d_superheat": tuple(
                        pick(row, evaporators)
                        for row in pick(self.draw_d_superheat, evaporators)
                    ),
                }
                if self.superheat
                else {}
            ),
        )

    def _moved(self, slopes_c, slopes_e, condensing, evaporating) -> float:
        """The sum of the slopes times each level's move."""
        return sum(
            d * (T - T0)
            for d, T, T0 in zip(
                slopes_c, condensing, self.condensing_temperatures, strict=True
            )
        ) + sum(
            d * (T - T0)
            for d, T, T0 in zip(
                slopes_e, evaporating, self.evaporating_temperatures, strict=True
            )
        )

    def work(
        self,
        condensing_temperatures: tuple[float, ...],
        evaporating_temperatures: tuple[float, ...],
        condenser_duties: tuple[float, ...],
        *,
        subcooling: tuple[float, ...] | None = None,
        superheat: tuple[float, ...] | None = None,
    ) -> float:
        """The machine's work (kW) at each level's temperature and each
        condenser level's duty: sum_i Q_i (w_i + sum_m d_m dT_m), and with
        ``subcooling`` each condenser level's, sum_i Q_i sum_k s_k dS_k."""
        moved = self._moved(
            self.d_condensing,
            self.d_evaporating,
            condensing_temperatures,
            evaporating_temperatures,
        )
        moved += self._subcooled(self.d_subcooling, subcooling)
        moved += _offset_moves(self.d_superheat, superheat, self.superheat)
        return sum(
            duty * (w + moved)
            for duty, w in zip(condenser_duties, self.work_per_heat, strict=True)
        )

    def draws(
        self,
        condensing_temperatures: tuple[float, ...],
        evaporating_temperatures: tuple[float, ...],
        condenser_duties: tuple[float, ...],
        *,
        subcooling: tuple[float, ...] | None = None,
        superheat: tuple[float, ...] | None = None,
    ) -> tuple[float, ...]:
        """Each evaporator level's draw (kW): sum_i Q_i (u_ji + sum_m e_jm
        dT_m), and with ``subcooling`` sum_i Q_i sum_k g_jk dS_k (likewise
        each evaporator level's ``superheat``)."""
        slopes_s = self.draw_d_subcooling or ((),) * len(self.draw_per_heat)
        slopes_h = self.draw_d_superheat or ((),) * len(self.draw_per_heat)
        return tuple(
            sum(
                duty
                * (
                    u
                    + self._moved(
                        slopes_c,
                        slopes_e,
                        condensing_temperatures,
                        evaporating_temperatures,
                    )
                    + self._subcooled(slopes_sub, subcooling)
                    + _offset_moves(slopes_sup, superheat, self.superheat)
                )
                for duty, u in zip(condenser_duties, row, strict=True)
            )
            for row, slopes_c, slopes_e, slopes_sub, slopes_sup in zip(
                self.draw_per_heat,
                self.draw_d_condensing,
                self.draw_d_evaporating,
                slopes_s,
                slopes_h,
                strict=True,
            )
        )


def _offset_moves(slopes, values, origin) -> float:
    """The sum of the slopes times each level's change of offset from its
    saturation temperature; none without ``values``."""
    if values is None:
        return 0.0
    return sum(s * (S - S0) for s, S, S0 in zip(slopes, values, origin, strict=True))


def _duty_step(duty: float, duties) -> float:
    """A condenser level's duty step: ``DUTY_STEP`` of its duty, or of the
    condensers' total heat for a level with no duty (a machine shared over
    periods can run a level in one period and not another)."""
    return DUTY_STEP * (duty if duty > 0.0 else sum(duties))


def local_levels_model(
    point: HeatPumpDesignPoint,
    evaluator: HeatPumpEvaluator = evaluate_design_point,
    *,
    step: float = FINITE_DIFFERENCE_STEP,
) -> LocalLevelsModel:
    """The local model of a machine about ``point`` with each level free.

    Each condenser level's work per unit heat is a forward difference of
    the work in that level's duty, a step of ``DUTY_STEP`` of it. Each
    level's temperature slope, of the work per unit of the condensers'
    total heat, is a central difference ``step`` K either side, that level
    alone moved: one slope per level, shared by every condenser level's
    heat. Each evaporator level's draw per unit of each condenser level's
    heat is a forward difference likewise.

    Measured 2026-12-17, +-10 K on each level and +-25 % on each condenser
    level's duty:
    - a cascade Carnot 3x2 (160/140/120 degC over 90/70 degC): one level
      alone 0.19 %, one duty alone 0.008 %; a lift 20 K up or down 1.2 %
      and 2.3 %, the tied model's own first-order error; shared slopes add
      at most 0.67 %, under 1 %, so they stay shared;
    - a water machine of one condenser and one evaporator (``basic_pinch``,
      227 over 116 degC): 0.27 % at a 20 K lift change, as the tied model;
      one condenser's duty is exact;
    - a VC+MVR machine: its levels are coupled inside the cycle (the MVR
      level 5 K over the condenser), so a level moved 10 K alone is not a
      machine the evaluator solves; 0.05 % at +-5 K.

    A refrigerator is the same machine with its evaporators held, which
    the evaluator meets by moving its condensers' duty; the model is in the
    condensers' heat, so it is differenced as that machine run as a heat
    pump, its condensers given and its evaporators drawing (Codex on #813).
    """
    if point.duty == "refrigeration":
        refrigerator = evaluator

        def evaluator(one):
            return refrigerator(one.model_copy(update={"duty": "heat_pump"}))

    base = _moved(point, 0.0, 0.0)
    at_point = evaluator(base)

    def raised(i: int) -> HeatPumpDesignPoint:
        condensers = list(base.condensers)
        level = condensers[i]
        condensers[i] = level.model_copy(
            update={
                "duty": level.duty
                + _duty_step(level.duty, [one.duty for one in base.condensers])
            }
        )
        return base.model_copy(update={"condensers": tuple(condensers)})

    def outcome(performance) -> list[float]:
        """The work, then each evaporator level's draw."""
        return [performance.work, *(level.duty for level in performance.evaporators)]

    def per_heat(side: str, m: int, dT: float) -> list[float]:
        levels = list(getattr(base, side))
        levels[m] = levels[m].model_copy(
            update={"temperature": levels[m].temperature + dT}
        )
        performance = evaluator(base.model_copy(update={side: tuple(levels)}))
        heat = sum(level.duty for level in performance.condensers)
        return [value / heat for value in outcome(performance)]

    def slope(side: str, m: int) -> list[float]:
        """The work's and each draw's slope with level ``m``'s temperature."""
        up, down = per_heat(side, m, step), per_heat(side, m, -step)
        return [(u - d) / (2.0 * step) for u, d in zip(up, down, strict=True)]

    slopes_c = [slope("condensers", m) for m in range(len(base.condensers))]
    slopes_e = [slope("evaporators", m) for m in range(len(base.evaporators))]

    def offsets(key: str) -> tuple[float, ...]:
        """Each level's offset from its saturation temperature, a state
        ``key`` (``subcooling``, ``superheat``), however the state holds
        it; none for a Carnot point."""
        return level_offsets(base, key)

    def at_offset(key: str, k: int, dS: float):
        values = list(offsets(key))
        values[k] += dS
        return evaluator(with_level_offsets(base, key, tuple(values)))

    def offset_slope(key: str, k: int) -> list[float]:
        """The work's and each draw's slope with level ``k``'s offset, per
        unit of the condensers' heat: central, or forward from a level
        offset less than a step, an offset never being negative."""

        def per_heat(dS: float) -> list[float]:
            performance = at_offset(key, k, dS)
            heat = sum(level.duty for level in performance.condensers)
            return [value / heat for value in outcome(performance)]

        below = min(step, offsets(key)[k])
        up, down = per_heat(step), per_heat(-below)
        return [(u - d) / (step + below) for u, d in zip(up, down, strict=True)]

    subcooling = offsets("subcooling")
    superheat = offsets("superheat")

    def capacity(key: str, side: str, k: int) -> float:
        """Level ``k``'s tail past its phase change (``key`` its offset),
        its heat over its offset per unit of the level's duty: exact at the
        point, as the network starts there; a level offset less than
        ``TAIL_STEP`` taken there, where its tail is a segment of its own."""
        offset = offsets(key)[k]
        taken = max(offset, TAIL_STEP)
        performance = at_point if taken == offset else at_offset(key, k, taken - offset)
        level = getattr(performance, side)[k]
        if level.duty <= 0.0:
            return 0.0
        streams = getattr(performance, f"{side[:-1]}_streams")
        return _tail_heat(streams, level.temperature) / taken / level.duty

    slopes_s = [offset_slope("subcooling", k) for k in range(len(subcooling))]
    slopes_h = [offset_slope("superheat", k) for k in range(len(superheat))]

    duties = [level.duty for level in base.condensers]
    at = outcome(at_point)
    marginals = []
    for i, duty in enumerate(duties):
        up = outcome(evaluator(raised(i)))
        marginals.append([(u - a) / _duty_step(duty, duties) for u, a in zip(up, at)])
    # The differences' sum misses the work and draws at the point by their
    # truncation error; spread over the condensers' heat, it makes the model
    # exact there.
    missing = [
        (a - sum(q * row[k] for q, row in zip(duties, marginals, strict=True)))
        / sum(duties)
        for k, a in enumerate(at)
    ]
    corrected = [[v + gap for v, gap in zip(row, missing)] for row in marginals]
    return LocalLevelsModel(
        condensing_temperatures=tuple(level.temperature for level in base.condensers),
        evaporating_temperatures=tuple(level.temperature for level in base.evaporators),
        work_per_heat=tuple(row[0] for row in corrected),
        draw_per_heat=tuple(
            tuple(row[1 + j] for row in corrected) for j in range(len(base.evaporators))
        ),
        draw_d_condensing=tuple(
            tuple(s[1 + j] for s in slopes_c) for j in range(len(base.evaporators))
        ),
        draw_d_evaporating=tuple(
            tuple(s[1 + j] for s in slopes_e) for j in range(len(base.evaporators))
        ),
        d_condensing=tuple(s[0] for s in slopes_c),
        d_evaporating=tuple(s[0] for s in slopes_e),
        subcooling=subcooling,
        d_subcooling=tuple(s[0] for s in slopes_s),
        subcooled_capacity=tuple(
            capacity("subcooling", "condensers", k) for k in range(len(subcooling))
        ),
        superheat=superheat,
        d_superheat=tuple(s[0] for s in slopes_h),
        superheated_capacity=tuple(
            capacity("superheat", "evaporators", k) for k in range(len(superheat))
        ),
        draw_d_superheat=(
            tuple(
                tuple(s[1 + j] for s in slopes_h) for j in range(len(base.evaporators))
            )
            if slopes_h
            else ()
        ),
        draw_d_subcooling=(
            tuple(
                tuple(s[1 + j] for s in slopes_s) for j in range(len(base.evaporators))
            )
            if slopes_s
            else ()
        ),
    )


CONDENSING_SPAN = 0.05
"""The widest a condensing segment spans (K); a cycle writes 0.01 K."""

TAIL_STEP = 1.0
"""The least offset a tail's capacity is read at (K): twice the 0.5 K to
which a vapour compression cycle builds its streams (``dt_diff_max``), so a
tail is a segment of its own and not merged into its phase change."""


def _tail_heat(streams, temperature: float) -> float:
    """The heat past the phase change of the level changing phase at
    ``temperature``: the segments after its condensing (or evaporating)
    segment, in the stream that holds it; the subcooled liquid of a
    condenser, the superheated vapour of an evaporator."""
    for stream in streams:
        segments = stream.segments or (stream,)
        for place, segment in enumerate(segments):
            if (
                abs(segment.supply_temperature - temperature) <= CONDENSING_SPAN
                and abs(segment.supply_temperature - segment.target_temperature)
                <= CONDENSING_SPAN
            ):
                return sum(after.heat_flow for after in segments[place + 1 :])
    return 0.0


def _moved(point, dT_cond, dT_evap) -> HeatPumpDesignPoint:
    """``point`` with every level of each side moved. The evaporators may
    draw up to the condensers' duty in their own split, more than a heat
    pump ever draws, so no cap moves the condenser duty while the lift
    changes: each evaporator's cap is its duty times the condensers' total
    over the evaporators' (for one of each, the condenser's duty)."""
    condensing = sum(level.duty for level in point.condensers)
    evaporating = sum(level.duty for level in point.evaporators)
    raised = condensing / evaporating if evaporating > 0.0 else 1.0
    return point.model_copy(
        update={
            "condensers": tuple(
                HeatPumpDesignLevel(
                    temperature=level.temperature + dT_cond, duty=level.duty
                )
                for level in point.condensers
            ),
            "evaporators": tuple(
                HeatPumpDesignLevel(
                    temperature=level.temperature + dT_evap,
                    # One evaporator takes the condensers' duty itself, as
                    # before, not a product a rounding off it.
                    duty=(
                        level.duty * raised
                        if len(point.evaporators) > 1
                        else condensing
                    ),
                )
                for level in point.evaporators
            ),
        }
    )
