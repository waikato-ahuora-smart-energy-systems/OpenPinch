"""A heat pump's local model, from finite differences of its evaluator.

Inside a network model the free heat pump's work is its condenser duty
times a work per unit of condenser heat that is first order in the
condensing and evaporating temperatures (review row 10.10, the 2026-11-25
plan's row 6.2). The slopes are central differences of any design point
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
from .design_point import evaluate_design_point

__all__ = [
    "DEFAULT_TEMPERATURE_RANGE",
    "LocalHeatPumpModel",
    "LocalLevelsModel",
    "local_levels_model",
    "local_model",
]

DEFAULT_TEMPERATURE_RANGE = 10.0
"""How far a pass may move each temperature (K). Measured 2026-12-09 on
``basic_pinch``, water 1x1 at 227 degC condensing and 116 degC evaporating:
the model is off the cycle's work per unit heat by at most 0.27 % over
+-10 K, 0.06 % over +-5 K and 0.02 % over +-2.5 K."""

FINITE_DIFFERENCE_STEP = 0.5
"""The temperature step of the central differences (K)."""

DUTY_STEP = 1e-4
"""The relative duty step of the forward differences in a condenser
level's duty."""


class LocalHeatPumpModel(BaseModel):
    """Work per unit of condenser heat about one machine's design point:
    ``work_per_heat`` there, and its slope with the condensing and the
    evaporating temperature (per K). Temperatures in degC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condensing_temperature: float
    evaporating_temperature: float
    work_per_heat: float
    d_condensing: float
    d_evaporating: float

    def work(
        self,
        condensing_temperature: float,
        evaporating_temperature: float,
        condenser_duty: float,
    ) -> float:
        """The machine's work (kW) at the temperatures and condenser duty."""
        return condenser_duty * (
            self.work_per_heat
            + self.d_condensing * (condensing_temperature - self.condensing_temperature)
            + self.d_evaporating
            * (evaporating_temperature - self.evaporating_temperature)
        )


def local_model(
    point: HeatPumpDesignPoint,
    evaluator: HeatPumpEvaluator = evaluate_design_point,
    *,
    step: float = FINITE_DIFFERENCE_STEP,
) -> LocalHeatPumpModel:
    """The local model of a machine about ``point``, from five
    evaluations: the point and each temperature ``step`` K either side of
    it, at the point's condenser duties. A side of several levels moves as
    one (W12 row 12.4): each difference moves every level of its side, and
    the model's temperatures are each side's first level's; the work per
    heat is over the condensers' total."""

    def per_heat(dT_cond: float, dT_evap: float) -> float:
        performance = evaluator(_moved(point, dT_cond, dT_evap))
        return performance.work / sum(level.duty for level in performance.condensers)

    return LocalHeatPumpModel(
        condensing_temperature=point.condensers[0].temperature,
        evaporating_temperature=point.evaporators[0].temperature,
        work_per_heat=per_heat(0.0, 0.0),
        d_condensing=(per_heat(step, 0.0) - per_heat(-step, 0.0)) / (2.0 * step),
        d_evaporating=(per_heat(0.0, step) - per_heat(0.0, -step)) / (2.0 * step),
    )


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
    ) -> float:
        """The machine's work (kW) at each level's temperature and each
        condenser level's duty: sum_i Q_i (w_i + sum_m d_m dT_m)."""
        moved = self._moved(
            self.d_condensing,
            self.d_evaporating,
            condensing_temperatures,
            evaporating_temperatures,
        )
        return sum(
            duty * (w + moved)
            for duty, w in zip(condenser_duties, self.work_per_heat, strict=True)
        )

    def draws(
        self,
        condensing_temperatures: tuple[float, ...],
        evaporating_temperatures: tuple[float, ...],
        condenser_duties: tuple[float, ...],
    ) -> tuple[float, ...]:
        """Each evaporator level's draw (kW): sum_i Q_i (u_ji + sum_m e_jm
        dT_m)."""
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
                )
                for duty, u in zip(condenser_duties, row, strict=True)
            )
            for row, slopes_c, slopes_e in zip(
                self.draw_per_heat,
                self.draw_d_condensing,
                self.draw_d_evaporating,
                strict=True,
            )
        )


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
    )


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
